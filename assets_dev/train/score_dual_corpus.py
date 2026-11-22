"""양 코퍼스 끝단 채점 하니스 — 고정 체크포인트·DC238+Datumo (2026-11-22).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" AC#3. 동일 고정
체크포인트(candidate_paths_smoke v2 의 a_last/b_last)를 원본 DC238 238장과
Datumo 동결 양성 2,507장(groups_freeze corpus=datumo ∧ gt_status=human)에서
끝단 채점한다. 합산 점수는 내지 않는다 — 코퍼스별·기기군별·오류 ID·제외
사유를 각각 재현한다(2026-11-22 사용자 지시·선등록 문서 갱신분 참조).

- 경로: 원본 → EXIF 표시 방향(PIL) → 휘도 → 후보 실제 선택 영역(B 만).
- 값 라벨은 채점기에만 전달(사람 밴드/쿼드로 추론 크롭 금지).
- Datumo 보정(gt_corrections) 반영, 옛 --lab-extended 2,511 목록 재사용 금지
  — 동결 목록 ID·보정값·원본 SHA 일치 검증 후 사용.
- 성적은 경로 점검 기록(120 update 체크포인트) — 성능 해석·채택 판정 금지.

사용:
  python -B -u assets_dev/train/score_dual_corpus.py \
      --ckpt assets_dev/train/_diag/candidate_paths_smoke_20261122_v2 \
      --out assets_dev/train/_diag/dual_corpus_scores_20261123
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from candidate_paths_smoke import (CandidateA, CandidateBSelector, CandidateBReader,
                                   frame_tensor, crop_loader_path, ctc_conf, greedy,
                                   classify_v2, GATE_SCORE, GATE_AREA, IN_SIZE)
from eval_real_judge import IMG as DC_IMG

HERE = Path(__file__).resolve().parent
DATUMO = HERE.parent / "upstream" / "datumo"
VLO, VHI = 10, 600
READ_CONF = 0.85


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load_display(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def datumo_labels():
    rows = [json.loads(l) for l in (DATUMO / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = {r["id"]: r["reading"] for r in rows}
    for l in (HERE / "gt_corrections.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            j = json.loads(l)
            labels[j["id"]] = j["corrected"]
    return {k: (int(v) if str(v).isdigit() else None) for k, v in labels.items()}


def run_arm(arm, ckpt_dir, photos, device):
    """photos: [{id, path, gt(int|None), label_meta}] → 판정 행."""
    if arm == "A":
        model = CandidateA().to(device).eval()
        model.load_state_dict(torch.load(ckpt_dir / "a_last.pt", map_location=device)["model"])
        sel = rdr = None
    else:
        st = torch.load(ckpt_dir / "b_last.pt", map_location=device)["model"]
        sel = CandidateBSelector().to(device).eval()
        sel.load_state_dict(st["sel"])
        rdr = CandidateBReader().to(device).eval()
        rdr.load_state_dict(st["rdr"])
        model = None
    out = []
    for p in photos:
        im = load_display(p["path"])
        x, r, dx, dy = frame_tensor(im)
        with torch.no_grad():
            if arm == "A":
                seq, gate = model(x.unsqueeze(0).to(device))
                score = float(torch.sigmoid(gate))
                text = greedy(seq[0].cpu().numpy())
                conf = ctc_conf(seq[0])
                fraction = 1.0
            else:
                obj, size = sel(x.unsqueeze(0).to(device))
                heat = torch.sigmoid(obj[0, 0])
                score = float(heat.max())
                yi, xi = divmod(int(heat.argmax()), heat.shape[1])
                wh = torch.sigmoid(size[0, :, yi, xi]) * IN_SIZE
                G = heat.shape[0]
                cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
                lbx = [float(cx - wh[0] / 2), float(cy - wh[1] / 2),
                       float(cx + wh[0] / 2), float(cy + wh[1] / 2)]
                fraction = float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE))
                text, conf = "", 0.0
                if score >= GATE_SCORE and fraction >= GATE_AREA:
                    orig = [(v - d) / r for v, d in zip(lbx, (dx, dy, dx, dy))]
                    crop = crop_loader_path(im, orig)
                    if crop is not None:
                        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(device))
                        text = greedy(seq[0].cpu().numpy())
                        conf = ctc_conf(seq[0])
        label = dict(source="human" if p["gt"] is not None else "skipped",
                     value=p["gt"])
        v = classify_v2(score, fraction, text, conf, label)
        out.append(dict(id=p["id"], score=round(score, 4), fraction=round(fraction, 5),
                        text=text, confidence=round(conf, 4), gt=p["gt"], **v))
    return out


def summarize(rows, devices=None):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    s = dict(n=len(rows), positives=len(pos),
             outcomes=dict(Counter(r["outcome"] for r in rows)),
             stages=dict(Counter(r["stage"] for r in rows)),
             wrong_ids=[r["id"] for r in pos if r["outcome"] == "wrong"],
             unlabeled_confirmed=[r["id"] for r in neg if r["outcome"] == "unlabeled_confirmed"])
    if devices:
        by_dev = defaultdict(list)
        for r in pos:
            by_dev[devices.get(r["id"], "unknown")].append(r)
        s["device_groups"] = {d: dict(n=len(v), correct=sum(1 for r in v if r["outcome"] == "correct"),
                                      wrong=sum(1 for r in v if r["outcome"] == "wrong"),
                                      unconfirmed=sum(1 for r in v if r["outcome"] == "unconfirmed"))
                              for d, v in sorted(by_dev.items(), key=lambda kv: -len(kv[1]))}
        rates = [v["correct"] / v["n"] for v in s["device_groups"].values() if v["n"]]
        s["device_equalized_mean_correct"] = round(float(np.mean(rates)), 4) if rates else None
    return s


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # DC238 238장(동결 라벨)
    dc_labels = [json.loads(l) for l in (HERE / "dc238_labels.jsonl").read_bytes().decode("utf-8-sig").splitlines() if l.strip()]
    dc_photos = [dict(id=r["id"].split("/", 1)[1], path=str(DC_IMG / (r["id"].split("/", 1)[1] + ".jpg")),
                      gt=r["value"]) for r in dc_labels]
    # Datumo 동결 양성 2,507
    freeze = json.loads((HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json").read_text(encoding="utf-8"))
    lab = datumo_labels()
    dt_rows = [r for r in freeze["rows"] if r["corpus"] == "datumo" and r["gt_status"] == "human"]
    if len(dt_rows) != 2507:
        raise ValueError(f"datumo denominator {len(dt_rows)} != 2507")
    dt_photos = []
    for r in dt_rows:
        gt = lab.get(r["id"])
        if gt is None:
            raise ValueError(f"datumo reading missing: {r['id']}")
        dt_photos.append(dict(id=r["id"], path=str(DATUMO / "extracted" / "TILDE" / f"{r['id']}.jpg"), gt=gt))
    excluded = [dict(id=r["id"], reason=r["gt_status"]) for r in freeze["rows"]
                if r["corpus"] == "datumo" and r["gt_status"] != "human"]
    # 기기군(Datumo)
    dev_labels = {r["id"]: "|".join(p.strip() for p in (r["brand"], r["model"], r["variant"]) if p)
                  for r in [json.loads(l) for l in (HERE / "device_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}

    results = dict(checkpoints=dict(a_last_sha256=sha256(args.ckpt / "a_last.pt"),
                                     b_last_sha256=sha256(args.ckpt / "b_last.pt")),
                   denominators=dict(dc238=len(dc_photos), datumo=2507,
                                     datumo_excluded=excluded),
                   note="경로 점검 체크포인트(120 update)의 채점 기록 — 성능 해석·채택 판정 금지")
    for arm in ("A", "B"):
        dc_rows = run_arm(arm, args.ckpt, dc_photos, device)
        (args.out / f"{arm}_dc238.json").write_text(json.dumps(dc_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        dt_rows_out = run_arm(arm, args.ckpt, dt_photos, device)
        (args.out / f"{arm}_datumo.json").write_text(json.dumps(dt_rows_out, ensure_ascii=False, indent=2), encoding="utf-8")
        results[arm] = dict(dc238=summarize(dc_rows),
                            datumo=summarize(dt_rows_out, dev_labels))
    (args.out / "dual_scores.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {arm: dict(dc238={k: results[arm]["dc238"][k] for k in ("n", "outcomes")},
                         datumo={k: results[arm]["datumo"][k] for k in ("n", "outcomes", "device_equalized_mean_correct")})
               for arm in ("A", "B")}
    print(json.dumps(dict(checkpoints=results["checkpoints"], **compact), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
