"""Freeze and verify blind B640 crops for one slot geometry change."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from controlled_reference import reference_plan, render
from controlled_reference_check import certify as certify_v1
from controlled_reference_check import pixel_crop_box
from controlled_reference_v2_check import certify

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "band_out/ps10b_det_neg25.pt"
VALUES = {
    "2_distinct": ("30", "41", "52", "63", "74", "85", "96"),
    "2_repeat": ("33", "44", "55", "66", "77", "88", "99"),
    "3_distinct": ("107", "218", "329", "430", "541", "562", "583"),
    "3_repeat": ("100", "122", "199", "330", "399", "551", "599"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plans():
    for polarity in ("dark_on_light", "light_on_dark"):
        for category, values in VALUES.items():
            for value in values:
                plan = reference_plan(value, polarity, 14, f"v2_{polarity}_{value}")
                right = 406
                x = right - 80 - 105 * (len(value)-1)
                plan.update(recipe="controlled_reference_v2", layer=f"{polarity}_{category}",
                            slots=[[x+105*j, 235, 80, 150] for j in range(len(value))])
                yield plan


def sources():
    return {name: sha(HERE/name) for name in ("controlled_reference_v2.py", "controlled_reference_v2_check.py",
            "controlled_reference.py", "controlled_reference_check.py", "band_net.py", "train_band.py",
            "eval_reject_stages.py")}


def prepare(out):
    import torch
    from band_net import BandNet, decode
    from train_band import letterbox
    from eval_reject_stages import CONF_GATE, MIN_FRAC

    out.mkdir(parents=True, exist_ok=False)
    for sub in ("sealed/images", "sealed/tensors", "sealed/baseline", "public/images"):
        (out/sub).mkdir(parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BandNet(width=ck["width"], stride=ck.get("stride", 16)).eval()
    model.load_state_dict(ck["model"])

    def crop_frame(plan):
        image = render(plan)
        lb, ratio, dx, dy = letterbox(image, 640)
        x = torch.from_numpy(lb).float().div(255)[None, None]
        with torch.inference_mode():
            objectness, regression = model(x)
            boxes, scores = decode(objectness.float(), regression.float(), model.stride)
        box = [(float(value) - origin) / ratio for value, origin in zip(boxes[0], (dx, dy, dx, dy))]
        score = float(scores[0])
        fraction = (box[2]-box[0])*(box[3]-box[1])/image.size
        x0,y0,x1,y1 = pixel_crop_box(box, image.shape[1], image.shape[0])
        crop = None
        failure = None
        if score < CONF_GATE or fraction < MIN_FRAC:
            failure = "detector_gate"
        elif x1 <= x0 or y1 <= y0:
            failure = "empty_crop"
        else:
            crop = cv2.resize(image[y0:y1, x0:x1], (144, 96))
        return image, crop, box, dict(score=score, fraction=fraction, failure=failure)

    public = []
    sealed = []
    for plan in plans():
        token = hashlib.sha256(("v2-blind:"+plan["id"]).encode()).hexdigest()[:20]
        image, crop, box, detector = crop_frame(plan)
        baseline_plan = reference_plan(plan["value"], plan["polarity"], 14, plan["id"])
        b_image, b_crop, b_box, b_det = crop_frame(baseline_plan)
        baseline = dict(detector=b_det, box=b_box, certified=False)
        if b_crop is not None:
            try:
                baseline["certificate"] = certify_v1(baseline_plan, b_image, b_crop, b_box)
                baseline["certified"] = True
            except ValueError as error:
                baseline["failure"] = str(error)
            cv2.imwrite(str(out/f"sealed/baseline/{token}.png"), b_crop)
        image_path = out/f"sealed/images/{token}.png"
        if not cv2.imwrite(str(image_path), image):
            raise OSError(image_path)
        row = dict(token=token, plan=plan, actual_box=box, detector=detector, baseline_v1=baseline,
                   image_sha256=sha(image_path), kind="ignore", certificate=None)
        if crop is not None:
            relative = f"images/{token}.png"
            crop_path = out/"public"/relative
            if not cv2.imwrite(str(crop_path), crop):
                raise OSError(crop_path)
            crop_hash = sha(crop_path)
            public.append(dict(token=token, path=relative, sha256=crop_hash))
            row["crop_sha256"] = crop_hash
            try:
                row["certificate"] = certify(plan, image, crop, box)
                tensor_path = out/f"sealed/tensors/{token}.npy"
                np.save(tensor_path, (crop.astype(np.float32)/255.0 - .5)[None,None], allow_pickle=False)
                row["tensor_file_sha256"] = sha(tensor_path)
            except ValueError as error:
                row["failure"] = str(error)
        sealed.append(row)
    write(out/"public/manifest.json", sorted(public, key=lambda row: row["token"]))
    write(out/"sealed/plan_and_key.json", sealed)
    by_layer = {}
    for row in sealed:
        count = by_layer.setdefault(row["plan"]["layer"], Counter())
        count.update({
            "planned": 1, "v1_reached": int(row["baseline_v1"]["detector"]["failure"] is None),
            "v1_certified": int(row["baseline_v1"]["certified"]),
            "v2_reached": int(row["detector"]["failure"] is None),
            "v2_certified": int(row["certificate"] is not None),
        })
    summary = dict(planned=len(sealed), anonymous_crops=len(public), by_layer=by_layer,
                   checkpoint_sha256=sha(CHECKPOINT), device="cpu", torch=str(torch.__version__),
                   cv2=cv2.__version__, source_sha256=sources(), size=640,
                   detector_score_threshold=CONF_GATE, detector_area_threshold=MIN_FRAC,
                   public_manifest_sha256=sha(out/"public/manifest.json"),
                   sealed_key_sha256=sha(out/"sealed/plan_and_key.json"))
    write(out/"summary.json", summary)
    print(json.dumps(summary, indent=2))


def verify(out):
    public_manifest = out/"public/manifest.json"
    sealed_path = out/"sealed/plan_and_key.json"
    summary = read(out/"summary.json")
    if (summary["public_manifest_sha256"] != sha(public_manifest) or
            summary["sealed_key_sha256"] != sha(sealed_path) or
            summary["source_sha256"] != sources() or summary["checkpoint_sha256"] != sha(CHECKPOINT)):
        raise ValueError("locked provenance changed")
    public = {r["token"]:r for r in read(public_manifest)}
    sealed = read(sealed_path)
    if [r["plan"] for r in sealed] != list(plans()):
        raise ValueError("planned coverage changed")
    tokens = {r["token"] for r in sealed if r["detector"]["failure"] is None}
    if set(public) != tokens:
        raise ValueError("anonymous coverage changed")
    numeric_certificates = 0
    for row in sealed:
        token = row["token"]
        image_path = out/f"sealed/images/{token}.png"
        if row["kind"] != "ignore" or sha(image_path) != row["image_sha256"]:
            raise ValueError("pending target or image changed")
        if token not in public:
            continue
        crop_path = out/"public"/public[token]["path"]
        if sha(crop_path) != public[token]["sha256"] or sha(crop_path) != row["crop_sha256"]:
            raise ValueError("exact visual evidence changed")
        image, crop = cv2.imread(str(image_path), 0), cv2.imread(str(crop_path), 0)
        result = None
        try:
            result = certify(row["plan"], image, crop, row["actual_box"])
        except ValueError as error:
            if row.get("failure") != str(error):
                raise
        if result != row["certificate"]:
            raise ValueError("certificate differs from recomputed evidence")
        if result:
            tensor_path = out/f"sealed/tensors/{token}.npy"
            tensor = np.load(tensor_path, allow_pickle=False)
            from controlled_reference_check import digest
            if sha(tensor_path) != row["tensor_file_sha256"] or digest(tensor) != result["tensor_sha256"]:
                raise ValueError("exact reader tensor changed")
            numeric_certificates += 1
    print(json.dumps(dict(status="PASS", planned=len(sealed), anonymous=len(public),
                          verified_certificates=numeric_certificates)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else verify)(args.out.resolve())
