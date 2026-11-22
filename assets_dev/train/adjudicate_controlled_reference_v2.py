"""Bind an independent v2 transcription to the actual B640 tensors."""
import argparse
from collections import Counter
from pathlib import Path

from controlled_reference_v2 import read, sha, verify
from prepare_gen9_blind_reader import write


def adjudicate(root, review_path, review_sha256):
    verify(root)
    if sha(review_path) != review_sha256:
        raise ValueError("blind transcript differs from its seal")
    transcriptions = read(review_path)
    by_token = {r["token"]: r for r in transcriptions}
    manifest = read(root/"public/manifest.json")
    public = {r["token"]:r for r in manifest}
    if len(by_token) != len(transcriptions) or set(by_token) != set(public):
        raise ValueError("blind token coverage differs from the frozen manifest")
    for token, row in by_token.items():
        if row["sha256"] != public[token]["sha256"]:
            raise ValueError("blind crop digest does not match")
        status, text = row.get("status"), row.get("text")
        if status == "numeric":
            if not (isinstance(text,str) and text.isascii() and text.isdigit()):
                raise ValueError("invalid numeric transcription")
        elif status != "ignore" or text is not None:
            raise ValueError("non-numeric crop must be ignored with null text")

    sealed_path = root/"sealed/plan_and_key.json"
    records = read(sealed_path)
    result = {}
    for row in records:
        plan = row["plan"]
        layer = result.setdefault(plan["layer"], Counter())
        answer = by_token.get(row["token"])
        layer.update({"planned":1, "transcript_matches":int(
            answer is not None and answer["status"] == "numeric" and answer["text"] == plan["value"]),
            "certified":int(row["certificate"] is not None)})
    approved = sorted(name for name, stats in result.items() if stats["transcript_matches"] == stats["planned"])
    targets = []
    for row in records:
        plan = row["plan"]
        passed = plan["layer"] in approved and row["certificate"] is not None
        result[plan["layer"]]["approved_numeric"] += int(passed)
        token = row["token"]
        answer = by_token.get(token)
        targets.append(dict(token=token,layer=plan["layer"],source_value=plan["value"],
                            blind_status=answer["status"] if answer is not None else "not_reached",
                            blind_text=answer["text"] if answer is not None else None,
                            certified=row["certificate"] is not None,
                            reader_target_kind="numeric" if passed else "ignore",
                            reader_label=plan["value"] if passed else None))
    return dict(method="v2_independent_layer_and_exact_crop",cohort=str(root.resolve()),
                summary_sha256=sha(root/"summary.json"),public_manifest_sha256=sha(root/"public/manifest.json"),
                sealed_key_sha256=sha(sealed_path),review_path=str(review_path.resolve()),review_sha256=review_sha256,
                planned=len(records),layers=result,approved_layers=approved,numeric=sum(
                    row["reader_target_kind"]=="numeric" for row in targets),targets=targets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = adjudicate(args.cohort, args.review, args.review_sha256)
    write(args.out, report)
    print(f"Approved layers: {report['approved_layers']}")
    print(f"Adjudicated numeric: {report['numeric']}/{report['planned']}")
