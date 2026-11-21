"""Bind sealed blind review to a frozen controlled-reference cohort.

Does not rewrite the pending manifest or infer real-world readability. A reviewed
recipe layer AND a freshly recomputed complete-slot certificate are necessary.
Usage: python -B adjudicate_controlled_reference.py --canonical DIR --blind DIR
       --review B=FILE=SHA256 --out NEW_DIR
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import types

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows, field, name):
    require(isinstance(rows, list) and rows, f"{name}: nonempty list required")
    result = {}
    for row in rows:
        key = row.get(field)
        require(isinstance(key, str) and key and key not in result,
                f"{name}: absent or duplicate {field}")
        result[key] = row
    return result


def pixel_image(path):
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    require(pixels is not None and pixels.dtype == np.uint8 and pixels.ndim == 2,
            f"expected grayscale uint8 PNG: {path}")
    return pixels


def blind_index(root):
    rows = indexed(load(root / "blind_manifest.json"), "token", "blind manifest")
    for token, row in rows.items():
        require(re.fullmatch(r"[0-9a-f]{16}", token) is not None, "invalid blind token")
        path = root / "blind_reader_crops" / (token + ".png")
        require(Path(row["path"]).resolve() == path.resolve(), "blind path binding mismatch")
        require(sha(path) == row["sha256"], "blind image hash mismatch")
    return rows


def adjudicate(canonical, blind, reviews, source_root=HERE, detector_checkpoint=None):
    """Pure adjudication, with reviewed seals supplied out of band by the caller.

    Structural/binding errors abort the run. Review mismatch/ambiguity quarantines
    its whole layer. Individual certificate failures never become numeric.
    """
    canonical, blind, source_root = map(Path, (canonical, blind, source_root))
    pending_hash = sha(canonical / "manifest.jsonl")
    rows = indexed([json.loads(s) for s in (canonical / "manifest.jsonl").read_text(
        encoding="utf-8-sig").splitlines() if s.strip()], "id", "pending manifest")
    plans = indexed(load(canonical / "plan.json"), "id", "plans")
    key = indexed(load(canonical / "blind_key.json"), "token", "key")
    cb, bb = blind_index(canonical), blind_index(blind)
    require(set(cb) == set(bb) == set(key), "cohort token set mismatch")
    require({t: r["sha256"] for t, r in cb.items()} ==
            {t: r["sha256"] for t, r in bb.items()}, "canonical/blind crop mismatch")
    require(set(rows) == set(plans) == {r["id"] for r in key.values()} and
            len(rows) == len(key), "cohort row/plan/key coverage mismatch")
    require(set(rows) == {f"reference_v1_{i:03d}" for i in range(64)}, "fixed cohort must contain all 64 rows")
    expected_layers = {f"{p}_t{t}_digits{n}": set(values) for p in
        ("dark_on_light", "light_on_dark") for t in (14,20) for n,values in
        ((2,("30","41","52","63","74","85","96","99")),
         (3,("107","218","329","430","541","562","583","594")))}
    require({p["layer"] for p in plans.values()} == set(expected_layers) and all(
        len([p for p in plans.values() if p["layer"] == layer]) == 8 and
        {p["value"] for p in plans.values() if p["layer"] == layer} == values
        for layer,values in expected_layers.items()), "fixed stratified cohort coverage mismatch")
    summary = load(canonical / "summary.json")
    sources = summary["source_hashes"]
    require(set(sources) == {"controlled_reference.py", "controlled_reference_check.py",
                             "band_net.py", "train_band.py"}, "source provenance incomplete")
    require(all(sha(source_root / n) == h for n, h in sources.items()), "source hash drift")
    # Execute the hash-verified historical checker, rather than using a changed
    # current implementation while merely reporting the historical source hash.
    checker_path=source_root/"controlled_reference_check.py"
    checker_bytes=checker_path.read_bytes()
    require(hashlib.sha256(checker_bytes).hexdigest()==sources["controlled_reference_check.py"],
            "historical checker source changed before execution")
    checker=types.ModuleType("frozen_reference_checker")
    checker.__file__=str(checker_path.resolve())
    exec(compile(checker_bytes,str(checker_path),"exec"),checker.__dict__)
    checkpoint = Path(detector_checkpoint) if detector_checkpoint is not None else HERE/"band_out/ps10b_det_neg25.pt"
    require(sha(checkpoint) ==
            summary["detector_checkpoint_sha256"], "frozen detector checkpoint hash drift")
    require(reviews, "at least one sealed independent blind review required")
    seals, reviewer_maps = [], []
    for reviewer, path, sealed_hash in reviews:
        require(reviewer and reviewer not in [r["reviewer"] for r in seals], "duplicate reviewer")
        require(sha(path) == sealed_hash.lower(), "sealed transcription hash mismatch")
        require(sealed_hash.lower() not in [r["sha256"] for r in seals], "duplicate review content")
        review = indexed(load(path), "token", "review")
        require(set(review) == set(cb), "review token coverage mismatch")
        for token, entry in review.items():
            require(entry.get("crop_sha256") == cb[token]["sha256"], "review crop hash mismatch")
            text = entry.get("text")
            require(text == "ambiguous" or (isinstance(text, str) and text.isascii() and text.isdigit()),
                    "review text must be transcription or ambiguous")
        seals.append(dict(reviewer=reviewer, path=str(Path(path).resolve()), sha256=sealed_hash.lower()))
        reviewer_maps.append(review)
    layers, failures, records, tensors = {}, [], [], {}
    token_for_id = {entry["id"]: token for token, entry in key.items()}
    for identifier, row in rows.items():
        require(re.fullmatch(r"reference_v1_[0-9]{3}", identifier) is not None, "invalid row id")
        plan, token = plans[identifier], token_for_id[identifier]
        k = key[token]
        require(token == hashlib.sha256(("controlled-reference-blind-v1:"+identifier).encode()).hexdigest()[:16],
                "token/id binding mismatch")
        layer = f"{plan['polarity']}_t{plan['thickness']}_digits{len(plan['value'])}"
        expected_slots = [[406-(len(plan['value'])*88+(len(plan['value'])-1)*16)+j*104,
                           222,88,196] for j in range(len(plan['value']))]
        require(plan["recipe"] == row["recipe"] == "controlled_reference_v1" and
                plan["layer"] == row["layer"] == k["layer"] == layer and
                plan["slots"] == expected_slots and
                plan["value"] == row["source_value"] == k["expected_text"] and
                row["construction_status"] == k["construction_status"], "plan/key/row binding mismatch")
        require(row["reader_target_kind"] == "ignore" and row["reader_label"] is None and
                row["cohort_status"] == "pending", "input is not an untouched pending manifest")
        require(row["target_schema_version"] == 2 and row["w"] == 516 and row["h"] == 896 and
                row["box"] == [expected_slots[0][0],222,406,418] and
                row["content_kind"] == "glucose" and row["digit_band_present"] is True and
                row["detector_target"] == "positive", "pending target contract mismatch")
        require(row["detector"]["checkpoint_sha256"] == summary["detector_checkpoint_sha256"] and
                row["detector"]["inference_size"] == 640 and row["detector"]["score"] >= .25 and
                row["detector"]["fraction"] >= .02, "frozen detector gate mismatch")
        imagepath = canonical / "images" / (identifier + ".png")
        croppath = canonical / "reader_crops" / (identifier + ".png")
        imagehash, crophash = sha(imagepath), sha(croppath)
        require(row["target_evidence"]["image_sha256"] == imagehash and
                row["target_evidence"]["crop_state"] == "selected" and
                row["target_evidence"]["crop_sha256"] == crophash == cb[token]["sha256"],
                "row/image/crop hash binding mismatch")
        image, crop = pixel_image(imagepath), pixel_image(croppath)
        require(image.shape == (896,516) and crop.shape == (96,144), "image/crop shape mismatch")
        tensors[identifier] = np.ascontiguousarray((crop.astype(np.float32)/255-.5)[None,None])
        matches = all(review[token]["text"] == plan["value"] for review in reviewer_maps)
        layers.setdefault(layer, []).append(dict(id=identifier, token=token, matches=matches,
            expected_text=plan["value"], construction_status=row["construction_status"],
            transcriptions=[review[token]["text"] for review in reviewer_maps]))
        certpath = canonical / "certificates" / (identifier + ".json")
        valid, reason, certhash = False, None, None
        try:
            recomputed = checker.certify(plan, image, crop, row["actual_pred_box"])
            require(row["construction_status"] == "pass", "row was not construction-certified")
            cert = load(certpath)
            require(all(cert.get(n) == v for n, v in recomputed.items()), "certificate recomputation mismatch")
            require(cert.get("source_hashes") == sources and
                    cert.get("recipe_plan_sha256") == hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest() and
                    cert.get("glyph_family") == "self_authored_axis_aligned_rectangular_7segment_v1" and
                    cert.get("detector_checkpoint_sha256") == summary["detector_checkpoint_sha256"] and
                    cert.get("actual_detector_box") == row["actual_pred_box"] and
                    cert.get("image_file_sha256") == imagehash and cert.get("crop_file_sha256") == crophash and
                    cert.get("cohort_status") == "pending", "certificate provenance mismatch")
            require(digest(tensors[identifier]) == cert["tensor_sha256"], "actual tensor binding mismatch")
            certhash, valid = sha(certpath), True
        except (ValueError, KeyError, FileNotFoundError, TypeError) as exc:
            reason = str(exc)
            failures.append(dict(id=identifier, reason=reason))
        records.append(dict(id=identifier, token=token, layer=layer, source_value=plan["value"],
            certificate_valid=valid, certificate_failure=reason, certificate_sha256=certhash,
            image_sha256=imagehash, crop_sha256=crophash, tensor_sha256=digest(tensors[identifier]),
            image_path=str(imagepath.resolve()), crop_path=str(croppath.resolve())))
    approved = {layer: all(r["matches"] for r in cohort) for layer, cohort in layers.items()}
    targets = []
    for evidence in records:
        row = dict(rows[evidence["id"]])
        eligible = approved[evidence["layer"]] and evidence["certificate_valid"]
        row.update(reader_target_kind="numeric" if eligible else "ignore",
                   reader_label=evidence["source_value"] if eligible else None,
                   legibility="readable" if eligible else "unknown",
                   cohort_status="approved_layer" if approved[evidence["layer"]] else "quarantined_layer")
        row["target_evidence"] = dict(method="sealed_blind_layer_and_individual_certificate_v1",
            reason="both_required_checks_passed" if eligible else
                "certificate_failed" if not evidence["certificate_valid"] else "layer_blind_review_failed",
            crop_state="selected", **{k:v for k,v in evidence.items() if k not in ("source_value",)},
            review_seals=seals, pending_manifest_sha256=pending_hash,
            cohort_manifest_sha256=sha(canonical/"blind_manifest.json"),
            blind_manifest_sha256=sha(blind/"blind_manifest.json"),
            actual_detector_box=row["actual_pred_box"], tensor_shape=[1,1,96,144],
            tensor_dtype="float32", tensor_normalization="uint8/255 - 0.5",
            augmentation_contract="exact certified tensor only; recertify after any pixel/crop transform")
        targets.append(row)
    require(sha(canonical/"manifest.jsonl") == pending_hash, "pending manifest changed during adjudication")
    require(all(sha(source_root/n) == h for n,h in sources.items()), "source changed during adjudication")
    require(sha(checkpoint)==summary["detector_checkpoint_sha256"], "checkpoint changed during adjudication")
    require(all(sha(s["path"]) == s["sha256"] for s in seals), "review changed during adjudication")
    report = dict(schema_version=1, rows=len(rows), reviewer_count=len(seals), review_seals=seals,
        source_root=str(source_root.resolve()), source_hashes=sources,
        detector_checkpoint=str(checkpoint.resolve()), detector_checkpoint_sha256=sha(checkpoint),
        pending_manifest_sha256=pending_hash, canonical=str(canonical.resolve()), blind=str(blind.resolve()),
        input_hashes={n:sha(canonical/n) for n in ("plan.json","blind_key.json","blind_manifest.json","summary.json")},
        approved_layers=[k for k,v in approved.items() if v],
        quarantined_layers=[k for k,v in approved.items() if not v], layers=layers,
        blind_exact_matches=sum(r["matches"] for cohort in layers.values() for r in cohort),
        blind_ambiguous=sum(any(t=="ambiguous" for t in r["transcriptions"]) for cohort in layers.values() for r in cohort),
        blind_mismatches=sum(not r["matches"] for cohort in layers.values() for r in cohort),
        layer_summary={layer:dict(rows=len(cohort),blind_exact_matches=sum(r["matches"] for r in cohort),
            approved=approved[layer],certificate_valid=sum(r["certificate_valid"] for r in records if r["layer"]==layer),
            numeric=sum(r["reader_target_kind"]=="numeric" for r in targets if r["layer"]==layer))
            for layer,cohort in layers.items()},
        certificate_valid=sum(r["certificate_valid"] for r in records), certificate_failures=failures,
        numeric=sum(r["reader_target_kind"]=="numeric" for r in targets),
        ignored=sum(r["reader_target_kind"]=="ignore" for r in targets),
        scope="fixed recipe layers and certified exact tensors only; not noisy synthesis, real-photo accuracy, or deployment approval")
    return targets, report, tensors


def write_result(out, targets, report, tensors):
    out = Path(out).resolve()
    require(len(targets) == len({r["id"] for r in targets}) == len(tensors), "output tensor/target coverage mismatch")
    for row in targets:
        a=tensors[row["id"]]
        require(a.shape==(1,1,96,144) and a.dtype==np.float32 and
                digest(a)==row["target_evidence"]["tensor_sha256"], "output tensor binding mismatch")
    out.mkdir(parents=True, exist_ok=False)
    (out/"tensors").mkdir()
    for row in targets:
        path = out/"tensors"/(row["id"]+".npy")
        np.save(path, tensors[row["id"]], allow_pickle=False)
        row["target_evidence"].update(tensor_path=str(path), tensor_file_sha256=sha(path))
    (out/"bound_targets_v2.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in targets),encoding="utf-8")
    report["bound_targets_sha256"] = sha(out/"bound_targets_v2.jsonl")
    (out/"adjudication.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--canonical",type=Path,required=True)
    ap.add_argument("--blind",type=Path,required=True)
    ap.add_argument("--review",action="append",required=True,help="REVIEWER=FILE=SEALED_SHA256")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--source-root",type=Path,default=HERE,
                    help="hash-verified generation-time source archive; default current source")
    ap.add_argument("--detector-checkpoint",type=Path,default=None,
                    help="historical checkpoint file, still checked against cohort hash")
    args=ap.parse_args()
    reviews=[]
    for spec in args.review:
        reviewer,path,sealed_hash=spec.split("=",2)
        reviews.append((reviewer,Path(path),sealed_hash))
    targets,report,tensors=adjudicate(args.canonical,args.blind,reviews,args.source_root,args.detector_checkpoint)
    write_result(args.out,targets,report,tensors)
    print(json.dumps({k:report[k] for k in ("rows","reviewer_count","approved_layers","quarantined_layers","certificate_valid","numeric","ignored","bound_targets_sha256")},indent=2))


if __name__ == "__main__":
    main()
