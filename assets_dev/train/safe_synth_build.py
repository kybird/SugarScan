"""Transactional synthetic builds with deterministic, jobs-independent shards.

No existing corpus is recursively removed. Interrupted attempts remain evidence;
only hash-verified completed shards may be reused by an explicit resume.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def source_hashes():
    files = [HERE / n for n in ("synth_panel.py", "synth_profiles.py", "synth_lcd.py",
             "synth_overrides.py", "synth_overrides.json", "lcd_layout.py", "device_scene.py",
             "photo_meter_scene.py", "profile_meter_scene.py",
             "real_baseline.json", "measure_panel_stats.py", "build_cache_v2.py",
             "build_synth_coco.py", "safe_synth_build.py")]
    files += sorted((HERE / "fonts/dseg").glob("*.ttf"))
    return {str(p.relative_to(HERE)): digest(p) for p in files if p.is_file()}


def environment_versions():
    import cv2
    import numpy
    import PIL
    return {"python": sys.version, "opencv": cv2.__version__,
            "numpy": numpy.__version__, "pillow": PIL.__version__,
            "render_environment": {k: v for k, v in sorted(os.environ.items())
                                   if k.startswith("SYNTH_")}}


def within(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"path must stay strictly inside output root: {path}")
    return path


def name_check(name):
    if not name or name in {".", ".."} or any(c in name for c in "/\\:"):
        raise ValueError(f"unsafe set name: {name!r}")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = int(path.read_text())
        if not process_alive(pid):
            path.unlink()
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        else:
            raise RuntimeError(f"active or unverifiable build lock: {path}, pid={pid}")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def process_alive(pid):
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # invalid PID is conclusively dead
        code = ctypes.c_ulong()
        try:
            if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
                return True  # unable to prove dead: never steal a live lock
            return code.value == 259
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def plan_shards(count, seed, jobs, shard_size=200, seed_policy="fixed-shards-v1"):
    if count <= 0 or jobs <= 0 or shard_size <= 0:
        raise ValueError("count, jobs and shard_size must be positive")
    if seed_policy == "fixed-shards-v1":
        chunks = [min(shard_size, count-i) for i in range(0, count, shard_size)]
        return [{"index": i, "count": c, "seed": int.from_bytes(hashlib.sha256(
            f"fixed-shards-v1:{seed}:{i}".encode()).digest()[:8], "big") & ((1<<63)-1)}
                for i, c in enumerate(chunks)]
    if seed_policy == "legacy-jobs-v0":
        # Retain old seed mapping for historically valid jobs<=count. Repair
        # count<jobs cardinality; the old extra-group bug is never reproduced.
        n = min(jobs, count)
        chunks = [count//n] * n
        chunks[-1] += count-sum(chunks)
        return [{"index": i, "count": c, "seed": seed if jobs == 1 else seed*100+i}
                for i, c in enumerate(chunks)]
    raise ValueError(f"unknown seed policy: {seed_policy}")


def hashes_under(directory):
    d = Path(directory)
    return {str(p.relative_to(d)).replace("\\", "/"): digest(p)
            for p in sorted(d.rglob("*")) if p.is_file()}


def reusable(marker):
    try:
        j = json.loads(Path(marker).read_text(encoding="utf-8"))
        d = Path(marker).parent / j["directory"]
        return d.is_dir() and hashes_under(d) == j["files"]
    except (OSError, ValueError, KeyError):
        return False


def render_shard(request):
    import synth_panel
    shard, options, workspace = request
    base = Path(workspace) / "shards" / str(shard["index"])
    base.mkdir(parents=True, exist_ok=True)
    marker = base / "complete.json"
    if reusable(marker):
        saved = json.loads(marker.read_text(encoding="utf-8"))
        return dict(saved, directory=str(base / saved["directory"]))
    attempt = base / ("attempt-" + uuid.uuid4().hex)
    # Render only into a new empty attempt. Never append to interrupted output.
    synth_panel.set_wide_share(synth_panel.DEFAULT_WIDE_SHARE)
    synth_panel.generate_scene_groups(shard["count"], shard["seed"], attempt,
                                      sheet_n=0, **options)
    saved = {"directory": attempt.name, "files": hashes_under(attempt), "shard": shard}
    atomic_json(marker, saved)
    return dict(saved, directory=str(attempt))


def _publish(root, name, workspace, payload, fresh):
    root = Path(root).resolve()
    final = within(root, root / name)
    workspace, payload = within(root, workspace), within(root, payload)
    if final.exists():
        if not fresh:
            raise FileExistsError(f"refusing existing corpus: {final}")
        backup = within(root, root / ".backups" / (name + "-" + uuid.uuid4().hex))
        backup.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(workspace / "publish.json", {"final": str(final), "backup": str(backup)})
        final.rename(backup)
        try:
            payload.rename(final)
        except BaseException:
            if not final.exists():
                backup.rename(final)
            raise
    else:
        payload.rename(final)
    return final


def build_scene(name, count, seed, out_root, options, jobs=1, shard_size=200,
                seed_policy="fixed-shards-v1", fresh=False, resume=False, plan_only=False):
    from synth_integrity import validate_corpus
    name_check(name)
    root = Path(out_root).resolve()
    final = within(root, root / name)
    shards = plan_shards(count, seed, jobs, shard_size, seed_policy)
    config = {"build_schema": 1, "name": name, "count": count, "seed": seed,
              "render_options": options, "seed_policy": seed_policy,
              "shard_size": shard_size, "shards": shards, "source_hashes": source_hashes(),
              "environment": environment_versions()}
    # Canonicalization also converts tuples to JSON lists before comparison.
    config = json.loads(canonical(config))
    if plan_only:
        plan = within(root, root / ".plans" / (name + "-" + hashlib.sha256(canonical(config).encode()).hexdigest()[:16] + ".json"))
        atomic_json(plan, config)
        print(f"[{name}] plan only: {plan}; no renderer or final-set mutation")
        return None
    if final.exists() and not fresh:
        if resume:
            meta_path = final / "gen_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            if meta.get("config") == config and all((final / p).is_file() and digest(final / p) == h
                                                   for p, h in meta.get("artifact_hashes", {}).items()):
                report = validate_corpus(final)
                if report["pass"] and meta.get("artifact_hashes"):
                    print(f"[{name}] completed corpus verified and reused")
                    return json.loads((final / "annotations/instances_train2017.json").read_text(encoding="utf-8"))
            raise ValueError("existing corpus is not a hash-verified completion of this config")
        raise FileExistsError(f"refusing existing corpus: {final}; use --fresh to preserve it as backup")
    root.mkdir(parents=True, exist_ok=True)
    workspace = within(root, root / ("." + name + ".build"))
    if workspace.exists():
        if not resume:
            raise FileExistsError(f"interrupted build exists: {workspace}; use --resume")
        old = json.loads((workspace / "config.json").read_text(encoding="utf-8"))
        if old != config:
            raise ValueError("resume config/source hashes differ; preserve old workspace and choose a new set name")
    else:
        workspace.mkdir()
        atomic_json(workspace / "config.json", config)
    with lock(workspace / "owner.lock"):
        requests = [(s, options, str(workspace)) for s in shards]
        if jobs == 1:
            results = [render_shard(r) for r in requests]
        else:
            with ProcessPoolExecutor(max_workers=min(jobs, len(shards))) as ex:
                results = list(ex.map(render_shard, requests))
        if source_hashes() != config["source_hashes"]:
            raise RuntimeError("renderer sources changed during build; refusing publish")
        if environment_versions() != config["environment"]:
            raise RuntimeError("render environment changed during build; refusing publish")
        payload = within(root, workspace / ("payload-" + uuid.uuid4().hex))
        (payload / "train2017").mkdir(parents=True)
        manifest, sidecars = [], {"diagnostics.jsonl": [], "targets_v2.jsonl": []}
        for result in results:
            d = Path(result["directory"])
            manifest.extend((d / "manifest.jsonl").read_text(encoding="utf-8").splitlines())
            for key in sidecars:
                dp = d / key
                if dp.exists():
                    sidecars[key].extend(dp.read_text(encoding="utf-8").splitlines())
            for p in (d / "images").iterdir():
                dest = payload / "train2017" / p.name
                if dest.exists():
                    raise ValueError(f"duplicate shard image: {p.name}")
                shutil.copy2(p, dest)
        (payload / "manifest.jsonl").write_text("\n".join(manifest)+"\n", encoding="utf-8")
        for key, lines in sidecars.items():
            if lines:
                ids = [json.loads(line)["id"] for line in lines if line.strip()]
                if len(ids) != len(set(ids)):
                    raise ValueError(f"duplicate {key} id")
                (payload / key).write_text("\n".join(lines)+"\n", encoding="utf-8")
        rows = [json.loads(l) for l in manifest if l.strip()]
        if len({r["scene_group_id"] for r in rows}) != count:
            raise ValueError("rendered group count differs from request")
        coco = {"info": {"description": "transactional scene group set", "set": name,
                         "seed": seed, "count": len(rows), "scene_groups": count},
                "licenses": [], "categories": [{"id": 1, "name": "band", "supercategory": "display"}],
                "images": [], "annotations": []}
        lcd_photos = options.get("scene") == "lcd_photo"
        if lcd_photos:
            from build_synth_coco import LCD_CATEGORY, quad_to_lcd_bbox

            coco["categories"].append(LCD_CATEGORY)
        for i, r in enumerate(rows):
            coco["images"].append({"id": i, "file_name": r["id"]+".png", "width": r["w"], "height": r["h"]})
            positive = r.get("detector_target") == "positive" if r.get("target_schema_version") == 2 else bool(r.get("has_band"))
            if positive:
                x0, y0, x1, y1 = r["box"]
                b = [x0, y0, round(x1-x0, 2), round(y1-y0, 2)]
                coco["annotations"].append({"id": len(coco["annotations"]), "image_id": i,
                                            "category_id": 1, "bbox": b, "area": round(b[2]*b[3], 2),
                                            "iscrowd": 0, "segmentation": []})
            if lcd_photos and r["lcd_present"]:
                bbox = quad_to_lcd_bbox(r["lcd_quad"], r["w"], r["h"], r["id"])
                coco["annotations"].append({"id": len(coco["annotations"]), "image_id": i,
                                            "category_id": LCD_CATEGORY["id"], "bbox": bbox,
                                            "area": round(bbox[2]*bbox[3], 2), "iscrowd": 0,
                                            "segmentation": []})
        atomic_json(payload / "annotations/instances_train2017.json", coco)
        report = validate_corpus(payload)
        if not report["pass"]:
            raise ValueError(f"independent validation failed: {report['errors'][:5]}")
        from synth_integrity import merge_diagnostics
        if sidecars["diagnostics.jsonl"]:
            merge_diagnostics(payload, rows, payload / "diagnostics.jsonl")
        if sidecars["targets_v2.jsonl"]:
            from synth_integrity import validate_rows
            original = {r["id"]: r for r in rows}
            targets = {}
            for line in sidecars["targets_v2.jsonl"]:
                target = json.loads(line)
                if target["id"] not in original:
                    raise ValueError("unknown target sidecar id")
                targets[target["id"]] = target
                evidence = target.get("target_evidence", {})
                if evidence.get("image_sha256") != digest(payload / "train2017" / (target["id"]+".png")):
                    raise ValueError("target sidecar image hash mismatch")
            if set(targets) != set(original):
                raise ValueError("target sidecar coverage differs from manifest")
            errors, _ = validate_rows([dict(row, **targets[rid]) for rid, row in original.items()])
            if errors:
                raise ValueError(f"invalid target sidecar: {errors[:3]}")
        atomic_json(payload / "gen_meta.json", {"config": config, "execution_jobs": jobs,
                                                "artifact_hashes": hashes_under(payload),
                                                "validation": {k: v for k, v in report.items() if k != "warnings"}})
        result = _publish(root, name, workspace, payload, fresh)
        # Retain completed workspace as recovery evidence. Resume is only for
        # unfinished builds; subsequent replacement needs a distinct workspace.
        archive = within(root, root / ".completed_builds" / (name + "-" + uuid.uuid4().hex))
        archive.parent.mkdir(parents=True, exist_ok=True)
    workspace.rename(archive)
    print(f"[{name}] published {len(rows)} images from {count} groups ({seed_policy})")
    return coco


def merge_seed_catalog(out_root, updates):
    root = Path(out_root).resolve()
    path = within(root, root / "seeds.json")
    with lock(within(root, root / ".seed-catalog.lock")):
        old = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
        if path.exists():
            backup = within(root, root / ".backups" / ("seeds-" + uuid.uuid4().hex + ".json"))
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        old.setdefault("sets", {}).update(updates)
        atomic_json(path, old)


def build_panel(name, count, seed, out_root, options, raw_build, fresh=False,
                resume=False, plan_only=False):
    """Safely wrap the legacy panel renderer without changing its RNG policy.

    Panel resume restarts the isolated attempt (old attempts are preserved).
    Scene-group builds support finer hash-verified shard reuse.
    """
    from synth_integrity import validate_corpus, merge_diagnostics
    name_check(name)
    if count <= 0:
        raise ValueError("count must be positive")
    root = Path(out_root).resolve()
    final = within(root, root / name)
    config = json.loads(canonical({"build_schema": 1, "kind": "legacy-panel-v1", "name": name,
                                   "count": count, "seed": seed, "options": options,
                                   "source_hashes": source_hashes(), "environment": environment_versions()}))
    if plan_only:
        plan = within(root, root / ".plans" / (name + "-" + hashlib.sha256(canonical(config).encode()).hexdigest()[:16] + ".json"))
        atomic_json(plan, config)
        print(f"[{name}] plan only: {plan}; no images")
        return None
    if final.exists() and not fresh:
        if resume:
            p = final / "gen_meta_transaction.json"
            meta = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
            if meta.get("config") == config and meta.get("artifact_hashes") and all(
                    (final / p).is_file() and digest(final / p) == h for p, h in meta["artifact_hashes"].items()):
                return json.loads((final / "annotations/instances_train2017.json").read_text(encoding="utf-8"))
        raise FileExistsError(f"refusing existing panel corpus: {final}")
    workspace = within(root, root / ("." + name + ".build"))
    if workspace.exists():
        if not resume or json.loads((workspace / "config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("interrupted panel build: explicit --resume with identical config/source is required")
    else:
        workspace.mkdir(parents=True)
        atomic_json(workspace / "config.json", config)
    with lock(workspace / "owner.lock"):
        attempt = within(root, workspace / ("attempt-" + uuid.uuid4().hex))
        attempt.mkdir()
        coco = raw_build(name, count, seed, attempt, **options)
        payload = within(root, attempt / name)
        report = validate_corpus(payload)
        if not report["pass"]:
            raise ValueError(f"panel validation failed: {report['errors'][:5]}")
        dp = payload / "diagnostics.jsonl"
        if dp.exists():
            rows = [json.loads(l) for l in (payload / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            merge_diagnostics(payload, rows, dp)
        if source_hashes() != config["source_hashes"]:
            raise RuntimeError("sources changed during panel build")
        atomic_json(payload / "gen_meta_transaction.json", {"config": config, "artifact_hashes": hashes_under(payload)})
        _publish(root, name, workspace, payload, fresh)
        archive = within(root, root / ".completed_builds" / (name + "-" + uuid.uuid4().hex))
        archive.parent.mkdir(parents=True, exist_ok=True)
    workspace.rename(archive)
    return coco
