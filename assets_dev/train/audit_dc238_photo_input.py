"""Compare full-photo and debug-import detector inputs on all frozen DC238 cases."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps

from audit_input_parity import ROOT, digest, predictor, stats
from eval_real_judge import IMG, LABELS
from eval_reject_stages import CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI
from train_band import letterbox

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "_diag/frozen_dc238_20261121/photo-lock.json"
DEVICE_REVIEW = ROOT / "docs/reports/dc238-rot90-device-review-20261121.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def prepare(out, chunk_size):
    lock = read(REFERENCE)
    photos = lock["photos"]
    labels = {row["id"]: row for row in (
        json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()
    )}
    if digest(LABELS) != lock["labels_sha256"] or set(labels) != {p["id"] for p in photos}:
        raise ValueError("DC238 labels differ from the frozen cohort")
    if len(photos) != len(labels) or len(photos) != 238:
        raise ValueError("expected 238 unique frozen photos")
    if Counter(p["source"] for p in photos) != {"human": 207, "skipped": 31}:
        raise ValueError("expected human=207 and skipped=31")
    cases = []
    for index, photo in enumerate(photos):
        stem = photo["id"].split("/", 1)[1]
        source = IMG / (stem + ".jpg")
        label = labels[photo["id"]]
        if (digest(source) != photo["image_sha256"] or label.get("source") != photo["source"]
                or label.get("value") != photo["gt"]):
            raise ValueError(f"frozen source or label changed: {photo['id']}")
        cases.append(dict(photo, photo_id=photo["id"], id=f"{index:03d}", path=str(source.resolve())))
    out.mkdir(parents=True, exist_ok=False)
    specs = []
    for offset in range(0, len(cases), chunk_size):
        chunk = out / f"chunk_{offset // chunk_size + 1:02d}"
        chunk.mkdir()
        spec = chunk / "spec.json"
        write(spec, dict(out=str(chunk), cases=cases[offset : offset + chunk_size]))
        specs.append(str(spec))
    write(out / "plan.json", dict(reference_sha256=digest(REFERENCE), specs=specs, n=len(cases)))
    print(f"{len(cases)} cases in {len(specs)} chunks", flush=True)


def outcome(record, case):
    confirmed = record["stage"] == "confirmed"
    if case["source"] != "human":
        return "unlabeled_confirmed" if confirmed else "unlabeled_unconfirmed"
    if not confirmed:
        return "unconfirmed"
    return "correct" if record["value"] == case["gt"] else "wrong"


def capture(out, executable, workers):
    specs = [Path(spec) for spec in read(out / "plan.json")["specs"]]

    def run(spec):
        with (spec.parent / "capture_aot.log").open("xb") as log:
            subprocess.run([str(executable), str(spec)], check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f"{spec.parent.name} captured", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(run, specs))


def cross_check(out, flutter_reference):
    reference_plan = read(flutter_reference / "plan.json")
    current_plan = read(out / "plan.json")
    if reference_plan["reference_sha256"] != current_plan["reference_sha256"]:
        raise ValueError("Flutter reference uses a different photo lock")
    aligned = set()
    for old_spec, new_spec in zip(reference_plan["specs"], current_plan["specs"]):
        a, b = Path(old_spec).parent, Path(new_spec).parent
        old_capture = a / "dart_capture.json"
        new_capture = b / "dart_capture.json"
        if not old_capture.is_file() or not new_capture.is_file():
            continue
        old, new = read(old_capture), read(new_capture)
        if old != new:
            raise ValueError(f"Dart AOT capture metadata differs in {a.name}")
        for id_, row in old.items():
            inputs = ["_gray.bin", "_detector.f32"]
            if row["slot_alignment"] != "fallback_original":
                inputs += ["_aligned_gray.bin", "_aligned_detector.f32"]
            if any(digest(a / (id_ + name)) != digest(b / (id_ + name)) for name in inputs):
                raise ValueError(f"Dart AOT capture pixels/tensors differ: {a.name}/{id_}")
        aligned.update(new)
    if not aligned:
        raise ValueError("no corresponding completed capture chunks")
    write(out / "flutter_cross_check.json", dict(n=len(aligned), ids=sorted(aligned), equality="exact"))
    print(f"Exact standalone/Flutter capture match on {len(aligned)} photos")


def capture_arrays(folder, tag, width, height):
    gray_path = folder / f"{tag}_gray.bin"
    tensor_path = folder / f"{tag}_detector.f32"
    if gray_path.stat().st_size != width * height or tensor_path.stat().st_size != 640 * 640 * 4:
        raise ValueError(f"invalid capture dimensions: {tag}")
    return (
        np.fromfile(gray_path, dtype=np.uint8).reshape(height, width),
        np.fromfile(tensor_path, dtype="<f4").reshape(640, 640),
        dict(gray=digest(gray_path), detector_tensor=digest(tensor_path)),
    )


def evaluate_case(case, capture, folder, predict):
    path = Path(case["path"])
    if digest(path) != case["image_sha256"]:
        raise ValueError(f"photo changed after prepare: {case['photo_id']}")
    gray, tensor, hashes = capture_arrays(folder, case["id"], capture["width"], capture["height"])
    raw = predict(gray, tensor)
    alignment = capture["slot_alignment"]
    aligned = alignment != "fallback_original"
    if aligned:
        w, h = capture["aligned_width"], capture["aligned_height"]
        if alignment != f"{w}x{h}":
            raise ValueError(f"unexpected slot size metadata for {case['id']}")
        gtensor, dtensor, selected_hashes = capture_arrays(folder, case["id"] + "_aligned", w, h)
        selected = predict(gtensor, dtensor)
    else:
        selected, selected_hashes = raw, hashes
    cv_gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if cv_gray is None:
        raise ValueError(f"OpenCV failed to decode {case['photo_id']}")
    with Image.open(path) as source:
        pil_gray = np.asarray(ImageOps.exif_transpose(source).convert("L"))
        exif = source.getexif().get(274, 1)
    cv_tensor = letterbox(cv_gray, 640)[0].astype(np.float32) / 255
    pil_tensor = letterbox(pil_gray, 640)[0].astype(np.float32) / 255
    return dict(
        case,
        slot_alignment=alignment,
        exif_orientation=exif,
        raw=raw,
        selected=selected,
        raw_outcome=outcome(raw, case),
        selected_outcome=outcome(selected, case),
        raw_hashes=hashes,
        selected_hashes=selected_hashes,
        dart_cv2_gray=stats(gray, cv_gray),
        dart_pillow_gray=stats(gray, pil_gray),
        dart_cv2_tensor=stats(tensor, cv_tensor),
        dart_pillow_tensor=stats(tensor, pil_tensor),
        raw_vs_aligned_detector_tensor=capture.get("raw_vs_aligned_detector_tensor"),
    )


def compare(out):
    plan = read(out / "plan.json")
    if digest(REFERENCE) != plan["reference_sha256"]:
        raise ValueError("photo lock changed after prepare")
    predict, model_sources = predictor()
    rows = []
    captures = {}
    for spec in map(Path, plan["specs"]):
        folder = spec.parent
        data = read(spec)
        capture = folder / "dart_capture.json"
        records = read(capture)
        if set(records) != {case["id"] for case in data["cases"]}:
            raise ValueError(f"capture coverage differs from its spec: {folder}")
        captures[folder.name] = dict(spec_sha256=digest(spec), capture_sha256=digest(capture), n=len(records))
        for case in data["cases"]:
            rows.append(evaluate_case(case, records[case["id"]], folder, predict))
        print(f"{len(rows)}/{plan['n']} compared", flush=True)
    expected = {photo["id"]: photo for photo in read(REFERENCE)["photos"]}
    if (len(rows) != plan["n"] or len(rows) != len(expected)
            or {r["photo_id"] for r in rows} != set(expected)):
        raise ValueError("comparison does not contain exactly the frozen DC238 IDs")
    for row in rows:
        photo = expected[row["photo_id"]]
        if any(row[key] != value for key, value in photo.items() if key != "id"):
            raise ValueError(f"photo metadata changed: {row['photo_id']}")

    groups = defaultdict(list)
    by_id = {r["photo_id"]: r for r in rows}
    for review in read(DEVICE_REVIEW)["cases"]:
        row = by_id[review["id"]]
        if row["image_sha256"] != review["source_sha256"] or row["gt"] != review["gt"]:
            raise ValueError(f"printed-device review no longer matches source: {row['photo_id']}")
        row["rot90_printed_device_group"] = review["device_family"]
    for row in rows:
        groups["all"].append(row)
        groups["source/" + row["source"]].append(row)
        groups["device/" + row["device"]].append(row)
        groups["alignment/" + row["slot_alignment"]].append(row)
        if "rot90_printed_device_group" in row:
            groups["rot90_printed_device/" + str(row["rot90_printed_device_group"])].append(row)
        for tag in row["human_tags"]:
            groups["human_tag/" + tag].append(row)

    summary = {}
    for group, items in groups.items():
        summary[group] = dict(
            n=len(items),
            slot_alignment=Counter(r["slot_alignment"] for r in items),
            raw_outcomes=Counter(r["raw_outcome"] for r in items),
            selected_outcomes=Counter(r["selected_outcome"] for r in items),
            raw_stages=Counter(r["raw"]["stage"] for r in items),
            selected_stages=Counter(r["selected"]["stage"] for r in items),
            transitions=Counter(f"{r['raw_outcome']}->{r['selected_outcome']}" for r in items),
            stage_transitions=Counter(f"{r['raw']['stage']}->{r['selected']['stage']}" for r in items),
            changed_text=sum(r["raw"]["text"] != r["selected"]["text"] for r in items),
        )
    pixel_stats = {}
    for name in ("dart_cv2_gray", "dart_pillow_gray", "dart_cv2_tensor", "dart_pillow_tensor",
                 "raw_vs_aligned_detector_tensor"):
        data = [r[name] for r in rows if r.get(name) and r[name].get("same_shape", True)]
        pixel_stats[name] = dict(
            n=len(data),
            mean_abs_min=min((r["mean_abs"] for r in data), default=None),
            mean_abs_max=max((r["mean_abs"] for r in data), default=None),
            max_abs=max((r["max_abs"] for r in data), default=None),
        )
    source_files = (
        Path(__file__), HERE / "audit_input_parity.py", HERE / "train_band.py", HERE / "reader_crnn.py",
        HERE / "eval_reject_stages.py", HERE / "band_net.py", HERE / "capture_dc238_photo_input.dart",
        ROOT / "pubspec.lock",
        ROOT / "test/ocr/input_parity_audit_test.dart",
        ROOT / "lib/features/scan/scan_screen.dart",
        ROOT / "lib/features/scan/photo_preprocessor.dart",
        ROOT / "lib/ocr/src/engines/bandnet_crnn/bandnet_crnn_engine.dart",
    )
    write(out / "rows.json", rows)
    write(out / "summary.json", dict(
        scope="Debug photo preprocessing and captured Dart detector tensors with the same desktop CPU B640/B-best inference.",
        reference_sha256=digest(REFERENCE),
        plan_sha256=digest(out / "plan.json"),
        rows_sha256=digest(out / "rows.json"),
        captures=captures,
        printed_device_review_sha256=digest(DEVICE_REVIEW),
        source_sha256={str(f.relative_to(ROOT)): digest(f) for f in source_files},
        model_sources=model_sources,
        thresholds=dict(detector=CONF_GATE, min_fraction=MIN_FRAC, reader=READ_CONF, value=[VLO, VHI]),
        pixel_stats=pixel_stats,
        summary=summary,
    ))
    print(json.dumps(summary["all"], ensure_ascii=False, indent=2))


def fallback_diagnostics(out, dart):
    result = read(out / "summary.json")
    rows_path = out / "rows.json"
    if digest(rows_path) != result["rows_sha256"]:
        raise ValueError("comparison rows changed")
    fallback = [r for r in read(rows_path) if r["slot_alignment"] == "fallback_original"]
    if not fallback:
        write(out / "fallback_diagnostics.json", dict(n=0, reasons={}, rows=[]))
        return

    source = ROOT / "lib/features/scan/photo_preprocessor.dart"
    key = str(source.relative_to(ROOT))
    if digest(source) != result["source_sha256"][key]:
        raise ValueError("preprocessing source changed since the capture")
    text = source.read_text(encoding="utf-8")
    replacements = (
        (
            "import '../../ocr/src/engine/ocr_frame.dart' show OcrFrame, OcrImageFormat;",
            "import 'package:sugarscan/ocr/src/engine/ocr_frame.dart' show OcrFrame, OcrImageFormat;",
        ),
        (
            "OcrFrame? preprocessPhotoForEngine(Uint8List pngBytes) {",
            "String? failure;\nString? boxFailure;\n"
            "OcrFrame? preprocessPhotoForEngine(Uint8List pngBytes) {\n"
            "  failure = null;\n  boxFailure = null;",
        ),
        (
            "decoded = img.decodeImage(pngBytes);\n  } catch (_) {\n    return null;",
            "decoded = img.decodeImage(pngBytes);\n  } catch (_) {\n"
            "    failure = 'decode_exception';\n    return null;",
        ),
        (
            "if (decoded == null || decoded.width < 16 || decoded.height < 8) return null;\n\n  var gray",
            "if (decoded == null || decoded.width < 16 || decoded.height < 8) {\n"
            "    failure = decoded == null ? 'decode_null' : 'decoded_image_too_small';\n"
            "    return null;\n  }\n\n  var gray",
        ),
        (
            "if (initial == null) return null;",
            "if (initial == null) { failure = 'initial_display_box:$boxFailure'; return null; }",
        ),
        (
            "if (next == null) return null;",
            "if (next == null) { failure = 'rotated_display_box:$boxFailure'; return null; }",
        ),
        (
            "if (glyphs.isEmpty || glyphs.length > 4) return null;\n\n  // 5",
            "if (glyphs.isEmpty || glyphs.length > 4) {\n"
            "    failure = 'glyph_column_count:' + glyphs.length.toString(); return null;\n  }\n\n  // 5",
        ),
        (
            "if (count < w * h * 0.005) return null;",
            "if (count < w * h * 0.005) { boxFailure = 'ink_too_sparse'; return null; }",
        ),
        (
            "if (count > w * h * 0.6) return null;",
            "if (count > w * h * 0.6) { boxFailure = 'ink_too_dense'; return null; }",
        ),
        (
            "if (box.w < 16 || box.h < 12) return null;",
            "if (box.w < 16 || box.h < 12) { boxFailure = 'box_too_small'; return null; }",
        ),
        (
            "if (hi - lo < 12) return null;",
            "if (hi - lo < 12) { failure = 'slot_crop_low_contrast'; return null; }",
        ),
    )
    for original, instrumented in replacements:
        if text.count(original) != 1:
            raise ValueError(f"unexpected preprocessing source near {original!r}")
        text = text.replace(original, instrumented)
    driver = """
void main(List<String> args) {
  final input = jsonDecode(File(args.single).readAsStringSync()) as List;
  for (final entry in input.cast<Map<String, dynamic>>()) {
    final path = entry['path'] as String;
    final frame = preprocessPhotoForEngine(File(path).readAsBytesSync());
    if (frame != null || failure == null) {
      throw StateError('shadow path failed to reproduce null: ' + (entry['photo_id'] as String));
    }
    print(jsonEncode({'photo_id': entry['photo_id'], 'reason': failure}));
  }
}
"""
    dart_script = out / "instrumented_photo_preprocessor.dart"
    with dart_script.open("x", encoding="utf-8") as file:
        file.write("import 'dart:convert';\nimport 'dart:io';\n" + text + driver)
    fallback_spec = out / "fallback_spec.json"
    for row in fallback:
        if digest(Path(row["path"])) != row["image_sha256"]:
            raise ValueError(f"fallback photo changed: {row['photo_id']}")
    write(fallback_spec, [
        {k: r[k] for k in ("photo_id", "path", "image_sha256")} for r in fallback
    ])
    config = ROOT / ".dart_tool/package_config.json"
    command = [dart, f"--packages={config}", str(dart_script), str(fallback_spec)]
    with (out / "fallback_trace.jsonl").open("x", encoding="utf-8") as trace:
        subprocess.run(command, check=True, stdout=trace)
    trace_rows = [
        json.loads(line) for line in (out / "fallback_trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if [r["photo_id"] for r in trace_rows] != [r["photo_id"] for r in fallback]:
        raise ValueError("instrumented fallback coverage differs")
    write(out / "fallback_diagnostics.json", dict(
        n=len(trace_rows),
        source_sha256=digest(source),
        instrumented_sha256=digest(dart_script),
        reasons=Counter(r["reason"] for r in trace_rows),
        rows=trace_rows,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "cross-check", "compare", "diagnose-fallbacks"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--dart", default="dart", help="Dart VM executable for the shadow fallback trace.")
    parser.add_argument("--capture-exe", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--flutter-reference", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.action == "prepare":
        prepare(args.out.resolve(), args.chunk_size)
    elif args.action == "capture":
        if args.capture_exe is None or args.workers < 1:
            parser.error("capture requires --capture-exe and positive --workers")
        capture(args.out.resolve(), args.capture_exe.resolve(), args.workers)
    elif args.action == "cross-check":
        if args.flutter_reference is None:
            parser.error("cross-check requires --flutter-reference")
        cross_check(args.out.resolve(), args.flutter_reference.resolve())
    elif args.action == "compare":
        compare(args.out.resolve())
    else:
        fallback_diagnostics(args.out.resolve(), args.dart)
