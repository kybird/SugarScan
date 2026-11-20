"""Read-only Python/Dart grayscale and detector-input audit.

prepare creates fixtures and a spec in a NEW directory; compare reads the Dart
capture written by test/ocr/input_parity_audit_test.dart. No models are trained.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    rgb = np.zeros((640, 640, 3), np.uint8)
    rng = np.random.default_rng(20261120)
    for y in range(0, 640, 40):
        for x in range(0, 640, 40):
            rgb[y:y+40, x:x+40] = rng.integers(0, 256, 3)
    chart = out / "rgb_chart.png"
    Image.fromarray(rgb).save(chart)
    jpg = out / "rgb_chart_exif6.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(rgb[:480]).save(jpg, quality=92, exif=exif)
    paths = [chart, jpg]
    dc = ROOT / "assets_dev/upstream/datacluster-glucometer-ocr/glucometer_images"
    files = sorted(dc.glob("*.jpg"))
    paths.extend(files[i] for i in (0, len(files)//2, len(files)-1))
    datumo = ROOT / "assets_dev/upstream/datumo"
    rows = [json.loads(s) for s in (datumo / "labels.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    paths.extend(datumo / r["image"] for r in rows[:2])
    cases = []
    for i, p in enumerate(paths):
        assert p.is_file(), p
        cases.append({"id": str(i), "path": str(p.resolve()), "sha256": digest(p)})
    (out / "spec.json").write_text(json.dumps({"out": str(out.resolve()), "cases": cases}, indent=2), encoding="utf-8")
    print(json.dumps({"spec": str(out / "spec.json"), "n": len(cases)}, indent=2))


def stats(a, b):
    if a.shape != b.shape:
        return {"same_shape": False, "a_shape": list(a.shape), "b_shape": list(b.shape)}
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"same_shape": True, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "different_fraction": float(np.mean(d != 0))}


def compare(out):
    from train_band import letterbox
    spec = json.loads((out / "spec.json").read_text(encoding="utf-8"))
    dart = json.loads((out / "dart_capture.json").read_text(encoding="utf-8"))
    from gt_corrections import load_corrections, resolve_reading
    dc_truth = {r["id"].split("/", 1)[-1]: r for r in
                [json.loads(s) for s in (ROOT / "assets_dev/train/dc238_labels.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]}
    datumo = ROOT / "assets_dev/upstream/datumo"
    datumo_rows = [json.loads(s) for s in (datumo / "labels.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    corrections = load_corrections()
    result = {"scope": "pixel/tensor audit and fixed-stack transitions; not a representative OCR benchmark or camera sensor validation",
              "cv2": cv2.__version__, "numpy": np.__version__, "cases": []}
    result["source_sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in [
        Path(__file__), ROOT / "test/ocr/input_parity_audit_test.dart",
        ROOT / "lib/ocr/src/engines/bandnet_crnn/bandnet_crnn_engine.dart",
        ROOT / "lib/features/scan/photo_preprocessor.dart"]}
    predict, model_sources = predictor()
    result["model_sources"] = model_sources
    for case in spec["cases"]:
        p = Path(case["path"])
        assert digest(p) == case["sha256"]
        truth = dc_truth.get(p.stem)
        for row in datumo_rows[:2]:
            if (datumo / row["image"]).resolve() == p.resolve():
                value = resolve_reading(row["id"], row["reading"], corrections, p)
                truth = {"id": row["id"], "value": int(value) if str(value).isdigit() else value,
                         "source": "datumo labels.jsonl via gt_corrections"}
        d = dart[case["id"]]
        gray = np.fromfile(out / (case["id"] + "_gray.bin"), np.uint8).reshape(d["height"], d["width"])
        tensor = np.fromfile(out / (case["id"] + "_detector.f32"), "<f4").reshape(640, 640)
        cv = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        with Image.open(p) as im:
            oriented = ImageOps.exif_transpose(im)
            pil = np.asarray(oriented.convert("L"))
            rgb = np.asarray(oriented.convert("RGB"), np.float64)
            orientation = im.getexif().get(274, 1)
        weighted = np.clip(np.floor(rgb @ np.array([.299, .587, .114]) + .5), 0, 255).astype(np.uint8)
        cv_tensor = letterbox(cv, 640)[0].astype(np.float32) / 255
        pil_tensor = letterbox(pil, 640)[0].astype(np.float32) / 255
        routes = {"cv2": predict(cv, cv_tensor), "pil": predict(pil, pil_tensor),
                  "dart": predict(gray, tensor)}
        if "aligned_width" in d:
            aligned = np.fromfile(out / (case["id"] + "_aligned_gray.bin"), np.uint8).reshape(d["aligned_height"], d["aligned_width"])
            aligned_tensor = np.fromfile(out / (case["id"] + "_aligned_detector.f32"), "<f4").reshape(640, 640)
            routes["app_slots"] = predict(aligned, aligned_tensor)
        result["cases"].append({**case, "ground_truth": truth, "exif_orientation": orientation,
            "dart_shape": list(gray.shape), "cv_pil": stats(cv, pil),
            "dart_cv_gray": stats(gray, cv), "dart_pil_gray": stats(gray, pil),
            "dart_pil_weighted_rgb": stats(gray, weighted),
            "dart_cv_detector_tensor": stats(tensor, cv_tensor),
            "dart_pil_detector_tensor": stats(tensor, pil_tensor),
            "slot_alignment": d["slot_alignment"],
            "raw_vs_aligned_detector_tensor": d.get("raw_vs_aligned_detector_tensor"),
            "fixed_stack_routes": routes})
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def predictor():
    """B checkpoint at 640, B best reader, CPU only. Fixed gates from the
    repository evaluator. Uses actual captured Dart detector tensors; common
    cv2 reader resizing isolates routes without claiming a full Dart runtime."""
    import torch
    from band_net import BandNet, decode
    from reader_crnn import CRNN, decode_greedy
    from eval_reject_stages import CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI, conf_of
    from train_band import letterbox
    torch.set_num_threads(1)
    dp = ROOT / "assets_dev/train/band_out/ps10b_det_neg25.pt"
    rp = ROOT / "assets_dev/train/reader_out/ps10b_rdr/best.pt"
    dc = torch.load(dp, map_location="cpu", weights_only=True)
    rc = torch.load(rp, map_location="cpu", weights_only=True)
    detector = BandNet(width=dc["width"], stride=dc["stride"]).eval()
    detector.load_state_dict(dc["model"])
    reader = CRNN().eval()
    reader.load_state_dict(rc["model"])

    def predict(gray, tensor):
        _, r, dx, dy = letterbox(gray, 640)
        with torch.no_grad():
            obj, reg = detector(torch.from_numpy(tensor.copy())[None, None])
            boxes, scores = decode(obj, reg, dc["stride"])
        box = boxes[0].numpy()
        p = [(box[0]-dx)/r, (box[1]-dy)/r, (box[2]-dx)/r, (box[3]-dy)/r]
        frac = (p[2]-p[0])*(p[3]-p[1])/(gray.shape[0]*gray.shape[1])
        record = {"score": float(scores[0]), "frac": float(frac),
                  "box": list(map(float, p)), "stage": "detector_gate", "text": "", "value": None, "conf": 0.0}
        if record["score"] < CONF_GATE or frac < MIN_FRAC:
            return record
        x0, y0 = max(0, int(p[0])), max(0, int(p[1]))
        x1, y1 = min(gray.shape[1], round(float(p[2]))), min(gray.shape[0], round(float(p[3])))
        if x1-x0 < 4 or y1-y0 < 4:
            record["stage"] = "invalid_crop"
            return record
        crop = cv2.resize(gray[y0:y1, x0:x1], (144, 96))
        with torch.no_grad():
            logits = reader(torch.from_numpy(crop.astype(np.float32)/255-.5)[None, None])
        text = decode_greedy(logits)[0]
        conf = conf_of(logits[0].numpy())
        record.update(text=text, conf=conf, stage="reader_blank")
        if text:
            record["stage"] = "value_gate"
            if text.isdigit() and VLO <= int(text) <= VHI:
                record["value"] = int(text)
                record["stage"] = "confirmed" if conf >= READ_CONF else "confidence_gate"
        return record

    return predict, {"detector": str(dp), "detector_sha256": digest(dp),
                     "reader": str(rp), "reader_sha256": digest(rp),
                     "detector_size_override": 640, "device": "cpu",
                     "reader_crop_resize": "cv2.INTER_LINEAR for every route"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("action", choices=("prepare", "compare"))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    (prepare if args.action == "prepare" else compare)(args.out.resolve())
