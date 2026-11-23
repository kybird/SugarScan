"""회전 보정 후보 v2 — LCD 코너 제안 + 내부 증거 합치 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다"(2026-11-22 Codex 판정):
v1(최대 밝은 Otsu 성분+단일 Sobel 봉) 기각 반영.

- 후보 제안: 적응 문턱 최대 밝은 성분의 minAreaRect 코너(넉넉한 LCD 후보).
- 채택 조건(전부 일치 시만): ① 후보 내부 일렬 숫자 스트립의 세그먼트 방향
  (후보 내부 그래디언트 히스토그램 — 전체 프레임 아님) ② 후보 상변·하변
  (반대편 모서리) 각도 서로 ±5° 이내 ③ ①과 ②가 ±10° 이내 일치.
- 90/180 판정 금지 준수: 보정각은 스트로크 방향을 수평으로 만드는 최소각
  (±45° 이하)만 내고, 그 밖(대형 각도·모호)은 보류. 좌우/180 모호성은
  모듈로 180 한계로 보류 또는 부호오류로 기록.
- 검증 순서(판정): ①최소 보호 합성 벤치(통제 각도 {0,±30,±45,±60,±90,180}
  — 부호·절대오차·보류) ②DC238 짝비교 — A 시범 ckpt + **동결 스택**
  (ps10b_det_neg25×ps10b_rdr best, 진단 대조·채택 기준 아님) 병행.
  0→0 시범은 효능 결과 아님(기록 규약 유지). 근거 약하면 미적용 기록.

사용:
  python -B -u assets_dev/train/rotation_candidate_v2.py \
      --a-ckpt assets_dev/train/_diag/candidate_paths_smoke_20261122_v2 \
      --out assets_dev/train/_diag/rotation_v2_20261123
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

import candidate_paths_smoke as cps
from eval_real_judge import IMG as DC_IMG

HERE = Path(__file__).resolve().parent
DET = HERE / "band_out" / "ps10b_det_neg25.pt"
RDR = HERE / "reader_out" / "ps10b_rdr" / "best.pt"
BENCH_ANGLES = [0, 30, -30, 45, -45, 60, -60, 90, -90, 180]
BENCH_N = 20              # 통제 장면 수(인증 통과 seed 재사용)
EDGE_PARALLEL_TOL = 5.0
AGREE_TOL = 10.0
MAX_CORRECTION = 45.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_display(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def _hist_peak(ang, mag):
    hist, edges = np.histogram(ang, bins=180, range=(0, 180))
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    i = int(np.argmax(hist))
    p = edges[i] + 0.5
    return (p if p <= 90 else p - 180), float(hist.max() / max(1, hist.sum()))


def interior_stroke_dir(crop):
    g = crop.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    m = mag > np.percentile(mag, 90)
    if m.sum() < 200:
        return None
    return _hist_peak(ang[m], mag[m])


def estimate_rotation(gray):
    """(보정각 도, 상태). 상태: adopted | small_passthrough | held_back_* .
    정담 각도·GT·판독 확신은 전혀 쓰지 않는다(원본 픽셀 신호만)."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    n, lab, stats, _ = cv2.connectedComponentsWithStats((th > 0).astype(np.uint8), 8)
    H, W = gray.shape
    best, best_area = None, -1
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area > best_area and 0.05 * W < w and 0.05 * H < h:
            best, best_area = i, area
    if best is None:
        return None, "held_back_no_candidate"
    sel = (lab == best).astype(np.uint8)
    pts = cv2.findNonZero(sel)
    rect = cv2.minAreaRect(pts)
    corners = cv2.boxPoints(rect)
    top = corners[1] - corners[0]
    bottom = corners[2] - corners[3]
    a_top = np.degrees(np.arctan2(top[1], top[0]))
    a_bot = np.degrees(np.arctan2(bottom[1], bottom[0]))
    if abs((a_top - a_bot + 180) % 180 - 0) > EDGE_PARALLEL_TOL and \
       abs(((a_top - a_bot) % 180)) > EDGE_PARALLEL_TOL:
        return None, "held_back_edges_disagree"
    x, y, w, h, _ = stats[best]
    m = int(0.05 * max(w, h))
    interior = g[max(0, y + m):y + h - m, max(0, x + m):x + w - m]
    stroke_dir, peak_share = interior_stroke_dir(interior)
    if stroke_dir is None:
        return None, "held_back_no_interior_signal"
    quad_dir = (a_top + 180) % 180
    quad_dir = quad_dir - 180 if quad_dir > 90 else quad_dir
    if abs(((quad_dir - stroke_dir) + 90) % 180 - 90) > AGREE_TOL:
        return None, "held_back_interior_disagrees"
    corr = -stroke_dir                     # 스트로크 방향을 수평으로
    if abs(corr) < 2.0:
        return 0.0, "small_passthrough"
    if abs(corr) > MAX_CORRECTION:
        return None, "held_back_large_angle"   # ±45 초과 — 90/180 판정 금지
    return float(corr), "adopted"


def rotate_frame(gray, deg):
    if abs(deg) < 1e-6:
        return gray
    H, W = gray.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    return cv2.warpAffine(gray, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderValue=float(np.median(gray)))


def run_a(model, gray, device):
    x, r, dx, dy = cps.frame_tensor(gray)
    with torch.no_grad():
        seq, gate = model(x.unsqueeze(0).to(device))
        import torch.nn.functional as F
        score = float(torch.sigmoid(gate))
        text = cps.greedy(seq[0].cpu().numpy())
        conf = cps.ctc_conf(seq[0])
    return score, text, conf


@torch.inference_mode()
def run_frozen(frame, truth, detector, reader, device):
    from band_net import decode
    from train_band import letterbox
    from reader_crnn import decode_greedy
    from eval_reject_stages import conf_of
    from diagnose_transferred_stacks import classify
    padded, ratio, dx, dy = letterbox(frame, 640)
    obj, reg = detector(torch.from_numpy(padded).float().div(255)[None, None].to(device))
    boxes, scores = decode(obj.float(), reg.float(), detector.stride)
    if not len(boxes):
        return dict(stage="detector_gate", text="", confidence=0.0, score=0.0, fraction=0.0)
    box = boxes[0].cpu().tolist()
    x0, y0, x1, y1 = [(v - d) / ratio for v, d in zip(box, (dx, dy, dx, dy))]
    fraction = (x1 - x0) * (y1 - y0) / (frame.shape[0] * frame.shape[1])
    crop = frame[max(0, int(y0)):min(frame.shape[0], int(y1)),
                 max(0, int(x0)):min(frame.shape[1], int(x1))]
    text, confidence = "", 0.0
    if crop.size:
        pixels = cv2.resize(crop, (144, 96))
        t = torch.from_numpy(pixels.astype(np.float32) / 255 - .5)[None, None].to(device)
        logits = reader(t).float().cpu()
        text, confidence = decode_greedy(logits)[0], conf_of(logits[0].numpy())
    result = classify(truth, scores[0].item(), fraction, text, confidence, bool(crop.size))
    return result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--a-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a_model = cps.CandidateA().to(device).eval()
    a_model.load_state_dict(torch.load(args.a_ckpt / "a_last.pt", map_location=device)["model"])
    from band_net import BandNet
    from reader_crnn import CRNN
    det = BandNet(width=torch.load(DET, map_location="cpu", weights_only=True)["width"]).to(device).eval()
    det.load_state_dict(torch.load(DET, map_location="cpu", weights_only=True)["model"])
    rdr = CRNN().to(device).eval()
    rdr.load_state_dict(torch.load(RDR, map_location="cpu", weights_only=True)["model"])

    # ① 보호 합성 벤치 — 인증 통과 seed 재사용(값 알려진 통제 장면)
    cert = json.loads((HERE / "_diag" / "glyph_mask_cert_v2_20261123" / "cert.json").read_text(encoding="utf-8"))
    ok_seeds = [r["seed"] for r in cert["rows"] if r["certified"]][:BENCH_N]
    import synth_panel as synth
    bench = []
    for seed in ok_seeds:
        synth.STROKE_IDS = False
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        panel = synth.render_panel(value, rng, scene="panel")["panel"]
        gray = panel if panel.ndim == 2 else cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        for ang in BENCH_ANGLES:
            rotated = rotate_frame(gray, ang)
            est, state = estimate_rotation(rotated)
            err = None if est is None else round(((est + ang + 90) % 180) - 90, 2)
            bench.append(dict(seed=seed, true_deg=ang, est_deg=est, state=state, err=err))
    # modulo180 은 '뒤집힘 검증'이 아니라 '180° 모듈로 한계'로만 부른다(Codex)
    bench_summary = defaultdict(lambda: Counter())
    for b in bench:
        st = f"{b['true_deg']:+d}"
        bench_summary[st][b["state"]] += 1
        if b["err"] is not None:
            bench_summary[st]["abs_err_le5"] += int(abs(b["err"]) <= 5)
            bench_summary[st]["abs_err_le10"] += int(abs(b["err"]) <= 10)
    # ② DC238 짝비교 — A 시범 + 동결 스택 병행
    strata = json.loads((HERE / "_diag" / "real_orientation_strata_20261122.json").read_text(encoding="utf-8"))
    strat_of = {r["id"].split("/", 1)[1]: r["strata"][0] for r in strata["dc238_rows"]}
    dc_labels = [json.loads(l) for l in (HERE / "dc238_labels.jsonl").read_bytes().decode("utf-8-sig").splitlines() if l.strip()]
    pairs = []
    by = defaultdict(lambda: Counter())
    for r in dc_labels:
        stem = r["id"].split("/", 1)[1]
        gray = load_display(DC_IMG / f"{stem}.jpg")
        truth = dict(source=r["source"], value=r["value"])
        est, state = estimate_rotation(gray)
        corrected = gray if est is None else rotate_frame(gray, est)
        sa0, t0, c0 = run_a(a_model, gray, device)
        sa1, t1, c1 = run_a(a_model, corrected, device)
        f0 = run_frozen(gray, truth, det, rdr, device)
        f1 = run_frozen(corrected, truth, det, rdr, device)
        st = strat_of.get(stem, "unknown")
        by[st][f"a_orig_{cps.classify_v2(sa0, 1.0, t0, c0, truth)['outcome']}"] += 1
        by[st][f"a_corr_{cps.classify_v2(sa1, 1.0, t1, c1, truth)['outcome']}"] += 1
        by[st][f"fz_orig_{f0['outcome']}"] += 1
        by[st][f"fz_corr_{f1['outcome']}"] += 1
        # 2026-11-23 Codex 정정: '새 오확정'은 보정 후 전체가 아니라
        # 원본에서 오확정이 아니던 행만 센다(무라벨 확정은 명칭 분리).
        if f0["outcome"] == "correct" and f1["outcome"] != "correct":
            by[st]["fz_lost_correct"] += 1
        if f0["outcome"] != "correct" and f1["outcome"] == "correct":
            by[st]["fz_gained_correct"] += 1
        if f0["outcome"] not in ("wrong",) and f1["outcome"] == "wrong":
            by[st]["fz_new_wrong_confirmed"] += 1
        if f0["outcome"] == "wrong" and f1["outcome"] != "wrong":
            by[st]["fz_recovered_wrong"] += 1
        if (f0["outcome"] != "unlabeled_confirmed"
                and f1["outcome"] == "unlabeled_confirmed"):
            by[st]["fz_new_unlabeled_confirmed"] += 1
        by[st][f"est_{state}"] += 1
        pairs.append(dict(id=stem, stratum=st, est=est, state=state,
                          a_orig=dict(text=t0, conf=round(c0, 4)),
                          a_corr=dict(text=t1, conf=round(c1, 4)),
                          fz_orig=dict(stage=f0["stage"], outcome=f0["outcome"], text=f0.get("text", "")),
                          fz_corr=dict(stage=f1["stage"], outcome=f1["outcome"], text=f1.get("text", "")),
                          gt=r["value"]))
    summary = dict(bench=dict(n=len(bench), by_angle={k: dict(v) for k, v in bench_summary.items()},
                              note="통제 각도 벤치(패널 장면 회전) — 배경회전/무기기/정방형LCD 계층 미포함(기록)"),
                   dc238=dict(n=len(pairs), by_stratum={k: dict(v) for k, v in by.items()}),
                   rules="GT/확신 기반 방향 선택 금지·±45 초과 보류(90/180 판정 금지)·근거 약하면 미적용·0→0은 효능 아님",
                   checkpoints=dict(a_last_sha256=sha256(args.a_ckpt / "a_last.pt"),
                                    frozen_det_sha256=sha256(DET), frozen_rdr_sha256=sha256(RDR),
                                    frozen_note="동결 스택은 진단 대조 — 채택/기준선 아님"),
                   hash_bindings=dict(script_sha256=sha256(Path(__file__))))
    (args.out / "rotation_v2.json").write_text(
        json.dumps(dict(summary=summary, bench=bench, pairs=pairs), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
