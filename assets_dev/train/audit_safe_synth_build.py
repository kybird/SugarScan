"""Persist small transactional-build evidence. Creates a NEW output directory.

No input corpora/models are changed. Deliberate corruption touches only a newly
created interrupted-test shard under --out, whose failed attempt is preserved.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import safe_synth_build as safe
from build_synth_coco import build_scene_group_set


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name("build_synth_coco.py")
    common = ["--sets", "", "--shard-size", "1", "--plain-p", "0",
              "--degrade", "blur=1.25,noise=3,jpeg=65", "--gen5",
              "--code-p", "1", "--far-p", "1", "--zoom-min", ".4",
              "--target-mode", "experimental_v2"]
    calls = []
    def run(label, root, spec, jobs, extra=(), success=True):
        cmd = [sys.executable, "-B", str(script), "--out", str(root),
               "--scene-group", spec, "--jobs", str(jobs)] + common + list(extra)
        cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (out / (label + ".log")).write_text(cp.stdout + cp.stderr, encoding="utf-8")
        calls.append({"label": label, "command": cmd, "exit": cp.returncode})
        assert (cp.returncode == 0) == success, (label, cp.stdout, cp.stderr)
    run("serial", out / "serial", "PAIR:2:2026112101", 1)
    run("parallel", out / "parallel", "PAIR:2:2026112101", 4)
    a, b = out / "serial/PAIR", out / "parallel/PAIR"
    assert safe.hashes_under(a / "train2017") == safe.hashes_under(b / "train2017")
    for f in ("manifest.jsonl", "diagnostics.jsonl", "targets_v2.jsonl"):
        assert safe.digest(a / f) == safe.digest(b / f), f
    run("small", out / "small", "ONE:1:2026112102", 4)
    small = out / "small/ONE"
    before = safe.hashes_under(small)
    run("plan_only", out / "small", "ONE:1:2026112102", 4, ["--plan-only", "--fresh"])
    assert safe.hashes_under(small) == before
    run("refuse", out / "small", "ONE:1:2026112102", 4, success=False)
    assert safe.hashes_under(small) == before
    replace = ["--fresh", "--code-p", "0", "--far-p", "0"]
    run("fresh", out / "small", "ONE:1:2026112102", 4, replace)
    rows = [json.loads(l) for l in (small / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and {r["id"].rsplit("_", 1)[1] for r in rows} == {"pos", "off", "neg"}
    backups = list((out / "small/.backups").glob("ONE-*"))
    assert any(safe.hashes_under(p) == before for p in backups)
    run("resume_complete", out / "small", "ONE:1:2026112102", 2,
        ["--resume", "--code-p", "0", "--far-p", "0"])
    # Interruption after one completed shard; corrupt that newly created shard.
    real = safe.render_shard
    def interrupt(request):
        if request[0]["index"] == 1:
            raise RuntimeError("audit injected interruption")
        return real(request)
    restart = out / "restart"
    with patch.object(safe, "render_shard", side_effect=interrupt):
        try:
            build_scene_group_set("RECOVER", 2, 2026112103, restart, jobs=1,
                                  shard_size=1, plain_p=0, target_mode="experimental_v2")
        except RuntimeError as exc:
            assert str(exc) == "audit injected interruption"
        else:
            raise AssertionError("interruption was not injected")
    marker = restart / ".RECOVER.build/shards/0/complete.json"
    saved = json.loads(marker.read_text())
    damaged = safe.within(out, marker.parent / saved["directory"] / next(k for k in saved["files"] if k.endswith("_pos.png")))
    damaged.write_bytes(b"audit deliberate corruption; newly generated test output only")
    assert not safe.reusable(marker)
    build_scene_group_set("RECOVER", 2, 2026112103, restart, jobs=1, shard_size=1,
                          plain_p=0, target_mode="experimental_v2", resume=True)
    completed = next((restart / ".completed_builds").glob("RECOVER-*/shards/0"))
    assert len(list(completed.glob("attempt-*"))) == 2
    assert safe.reusable(completed / "complete.json")
    result = {"pass": True, "scope": "small real builds, not training or model accuracy",
              "calls": calls, "paired_png_hashes_equal": True,
              "paired_manifest_diagnostics_targets_equal": True,
              "count_one_jobs_four": True, "plan_only_kept_existing_set": True,
              "fresh_preserved_backup_and_removed_stale_variants": True,
              "resume_rebuilt_corrupted_completed_shard": True,
              "source_hashes": safe.source_hashes()}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("calls", "source_hashes")}, indent=2))


if __name__ == "__main__":
    main()
