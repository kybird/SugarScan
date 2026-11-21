"""Join sealed synthetic labels only AFTER independent blind transcription.

No model inference, original-label edits, or whole-image/corpus approval.
python -B assets_dev/train/adjudicate_blind_visibility.py <review-dir> --out <new-file>
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("review_dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.review_dir)
    public = json.loads((root/"blind_manifest.json").read_text(encoding="utf-8"))
    key = json.loads((root/"blind_key.json").read_text(encoding="utf-8"))
    review = json.loads((root/"blind_transcriptions.json").read_text(encoding="utf-8"))
    if isinstance(public, dict):
        public = public.get("crops", public.get("items", public.get("rows")))
    assert isinstance(public, list), "Unknown public manifest schema"
    p = {r["token"]:r for r in public}
    k = {r["token"]:r for r in key}
    t = {r["token"]:r for r in review["transcriptions"]}
    assert len(p)==len(public) and len(k)==len(key) and len(t)==len(review["transcriptions"])
    assert set(p)==set(k)==set(t)
    rows = []
    for token in sorted(p):
        a,b,c = p[token],k[token],t[token]
        path = a.get("path", a.get("crop_path"))
        digest = sha(path)
        assert digest == a.get("sha256", a.get("input_sha256")) == c["input_sha256"], token
        agreed = c["status"] == "readable" and c["text"] == b["expected_legacy"]
        status = "numeric_agreement" if agreed else "ambiguous" if c["status"] != "readable" else "readable_disagreement"
        rows.append(dict(token=token,corpus=b["corpus"],id=b["id"],model=b["model"],
                         status=status,blind_text=c["text"],expected_legacy=b["expected_legacy"],
                         exact_crop_path=path,exact_crop_sha256=digest,
                         image_source_sha256=b["image_source_sha256"],
                         reader_target_kind="numeric" if agreed else "ignore",
                         reader_label=c["text"] if agreed else None,
                         eligible_for_exact_reviewed_crop_only=agreed,
                         reason=c["reason"]))
    result = dict(scope="Approval applies only to the exact reviewed 144x96 crop; not random jitter, whole images, or the corpus.",
                  independent_images=len({r["id"] for r in rows}),crops=len(rows),
                  statuses=dict(Counter(r["status"] for r in rows)),
                  sources_sha256={n:sha(root/n) for n in ("blind_manifest.json","blind_key.json","blind_transcriptions.json")},
                  source_sha256=sha(__file__),rows=rows)
    with Path(args.out).open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
