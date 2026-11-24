"""순위 손실 A/B — 실촬 전량 채점 + 사람 밴드 346 score-bin×IoU + 짝·익명 (2026-11-25, 24차-C).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 02:39:20 판정의 채점 부분:
"같은 보호 280/277에서 actual top1 IoU=0/≥.5, 획 전체, score/area gate 단계와 288 음성(특히 CODE) 확정; 같은
Datumo 2,507·DC238 238 전량 실촬 실제 경로, 그중 사람 밴드 n에서 score-bin×IoU와 장면별 gain/loss, 위치/게이트
판정 회복과 신규 오답으로 결정. … 해시·재현명령·익명 짝 포함 handoff."

팔: A = train_rank_ab 의 SEL_rank_A_4000(aux×0, 15차 W 와 동치), B = SEL_rank_B_4000(aux×0.01). 리더 고정
RDR_j50_2000. 게이트·상수·decode 불변 — score_w_real.gate 의 기존 파일 단언을 그대로 통과하고 score_all 을
선택자 팔 {A, B} 로 부른다(20차 score_shift_ab 와 같은 방식). 합성 val/음성은 train_rank_ab 가 이미 냈다.

사용(assets_dev/train, melotts):
  python -B -u eval_rank_ab.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 \\
      --ab _diag/rank_ab_20261125 --out _diag/rank_ab_score_20261125
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch

import score_w_real as sw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
ARMS = ("A", "B")
DECIDED = 4000
BINS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25), (0.25, 0.35), (0.35, 1.01))
X_CUT = 0.40
HORIZONTAL_KEYS = ("OneTouch|UltraMini|", "이름모를 가로형모델||")


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def bin_of(score):
    for lo, hi in BINS:
        if lo <= score < hi:
            return f"[{lo:.2f},{hi:.2f})"
    return f"[{BINS[-1][0]:.2f},1]" if score >= BINS[-1][0] else "[0.00,0.05)"


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def score_bin_iou(rows):
    """사람 밴드가 있는 행만 — score bin × 사람 밴드 IoU × 판정."""
    band = [r for r in rows if r.get("band_diag")]
    out = {}
    for r in band:
        b = bin_of(r["detector_score"])
        iou = r["band_diag"]["iou"]
        c = "iou=0" if iou == 0 else ("iou>=0.5" if iou >= .5 else "0<iou<0.5")
        oc = r["outcome"] if r["outcome"] in ("correct", "wrong") else "unconfirmed"
        d = out.setdefault(b, Counter())
        d[c] += 1
        d[f"outcome:{oc}"] += 1
        d["n"] += 1
        if r["stage"] != "detector_gate":
            d["gate_pass"] += 1
    order = {bin_of(lo + 0.001): i for i, (lo, hi) in enumerate(BINS)}
    return dict(n=len(band), by_bin={k: dict(v) for k, v in sorted(out.items(), key=lambda kv: order[kv[0]])},
                iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0),
                iou_ge_05=sum(1 for r in band if r["band_diag"]["iou"] >= .5),
                gate_pass_iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0 and r["stage"] != "detector_gate"),
                gate_pass_iou_ge_05=sum(1 for r in band if r["band_diag"]["iou"] >= .5 and r["stage"] != "detector_gate"))


def paired_flags(ra, rb):
    fa = {r["id"]: r for r in ra}
    fb = {r["id"]: r for r in rb}
    keys = ("stage", "outcome", "verdict", "reader_text", "reader_input_sha256")
    changed = [i for i in fa if any(fa[i][k] != fb[i][k] for k in keys)]
    rec, reg, neww, reso = [], [], [], []
    for i in changed:
        if fb[i]["outcome"] == "correct" and fa[i]["outcome"] != "correct":
            rec.append(i)
        elif fa[i]["outcome"] == "correct" and fb[i]["outcome"] != "correct":
            reg.append(i)
        elif fb[i]["outcome"] == "wrong" and fa[i]["outcome"] != "wrong":
            neww.append(i)
        elif fa[i]["outcome"] == "wrong" and fb[i]["outcome"] != "wrong":
            reso.append(i)
    # 위치/게이트 판정 회복: 검출 게이트에서 벗어난(통과한) 사진 수 변화
    gate_move = dict(a_pass=sum(r["stage"] != "detector_gate" for r in ra), b_pass=sum(r["stage"] != "detector_gate" for r in rb),
                     a_pass_band_iou0=sum(1 for r in ra if r["stage"] != "detector_gate" and r.get("band_diag") and r["band_diag"]["iou"] == 0),
                     b_pass_band_iou0=sum(1 for r in rb if r["stage"] != "detector_gate" and r.get("band_diag") and r["band_diag"]["iou"] == 0))
    return dict(changed=changed, recovered=rec, regressed=reg, new_wrong_confirmed=neww, resolved_wrong_confirmed=reso, gate_move=gate_move)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ab", type=Path, required=True, help="train_rank_ab 실행 폴더")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--prev", type=Path, default=HERE / "_diag" / "w_real_score_20261124", help="16차 채점(A 동치 대상)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 코퍼스마다 앞 N장")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 16차 단언 + 두 팔 체크포인트 ──
    g, ctx = sw.gate(args)
    ab = json.loads((args.ab / "rank_ab.json").read_text(encoding="utf-8"))
    sel_paths = {a: args.ab / "ckpt" / f"SEL_rank_{a}_{DECIDED}.pt" for a in ARMS}
    gb = dict(parity_a_ok=bool(ab["parity"].get("identical_to_15th_w") in ({"2000": True, "3000": True, "4000": True},)),
              a_sha_ok=sha_file(sel_paths["A"]) == ab["arms"]["A"]["checkpoint_sha256"][str(DECIDED)],
              b_sha_ok=sha_file(sel_paths["B"]) == ab["arms"]["B"]["checkpoint_sha256"][str(DECIDED)],
              prereg_weights_ok=(ab["gate"]["prereg_weights"]["A"] == 0.0 and ab["gate"]["prereg_weights"]["B"] == 0.01),
              a_ckpt_sha256=sha_file(sel_paths["A"]), b_ckpt_sha256=sha_file(sel_paths["B"]))
    gb["passed"] = all(gb[k] for k in ("parity_a_ok", "a_sha_ok", "b_sha_ok", "prereg_weights_ok"))
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(dict(round16_assertions=g, arms=gb)), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate round16={g['passed']} arms={gb['passed']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], None)
    if missing or label_mismatch or lists["datumo_denominator"] != 2507:
        raise SystemExit("목록 문제 — 멈춘다.")
    sha_bad = [] if args.limit else sw.verify_images(photos)
    if sha_bad:
        raise SystemExit("원본 SHA 불일치 — 멈춘다.")
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    sels = {a: d3.load_sel(sel_paths[a]) for a in ARMS}
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(ctx["reader_ck"], map_location=dev)["state"])
    res = dict(scope="순위 손실 A/B 실촬 전량 채점 — 고정 RDR_j50_2000·게이트 불변 (24차)",
               device=dev, smoke=bool(args.limit), gate=dict(round16_assertions=g, arms=gb),
               model=dict(reader_sha256=sha_file(ctx["reader_ck"]), thresholds=g["thresholds"],
                          A="aux×0.00(15차 W 4K 와 동치)", B="aux×0.01",
                          a_ckpt_sha256=gb["a_ckpt_sha256"], b_ckpt_sha256=gb["b_ckpt_sha256"]),
               datumo={}, band_bins={}, paired={}, dc238={}, queue={}, not_claimed=["운영 문턱·임계 변경", "앱 채택", "실촬 학습", "가중치 0.1·후속 시드·5K/10K"])

    # ── 1) 전량 채점(score_w_real.score_all, 선택자 팔 {A,B}) ──
    sw.BUDGETS = ARMS
    rows, stage_disagree = sw.score_all(sels, rdr, photos if not args.limit else
                                        ([p for p in photos if p["corpus"] == "datumo"][:args.limit]
                                         + [p for p in photos if p["corpus"] == "dc238"][:args.limit]), bands)
    dt = {a: [r for r in rows[a] if r["corpus"] == "datumo"] for a in ARMS}
    dcp = {a: [r for r in rows[a] if r["corpus"] == "dc238"] for a in ARMS}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        for a in ARMS:
            with open(out / f"rows_{corpus}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in split[a]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    prev_rows = {c: {r["id"]: r for r in jsonl(args.prev / f"rows_{c}_{DECIDED}.jsonl")} for c in ("datumo", "dc238")}
    par = {}
    for corpus, split in (("datumo", dt), ("dc238", dcp)):
        keys = ("outcome", "verdict", "stage", "reader_text", "reader_input_sha256", "detector_score")
        diffs = [r["id"] for r in split["A"] if r["id"] not in prev_rows[corpus] or any(r[k] != prev_rows[corpus][r["id"]][k] for k in keys)]
        par[corpus] = dict(n=len(split["A"]), equal=len(split["A"]) - len(diffs), mismatched=diffs[:8])
    print(f"A parity vs round16 {par} | stage_disagree {stage_disagree}", flush=True)
    for a in ARMS:
        res["datumo"][a] = dict(**sw.summarize_pos(dt[a]), devices=sw.device_table(dt[a]), band=sw.band_summary(dt[a]),
                                score_bin_iou=score_bin_iou(dt[a]))
        pos, neg = [r for r in dcp[a] if r["positive"]], [r for r in dcp[a] if not r["positive"]]
        res["dc238"][a] = dict(positives=sw.summarize_pos(pos),
                               unlabeled=dict(n=len(neg), confirmed=sum(r["stage"] == "confirmed" for r in neg),
                                              confirmed_ids=[r["id"] for r in neg if r["stage"] == "confirmed"]))
        v = res["datumo"][a]
        print(f"[{a}] Datumo correct {v['correct']} wrong {v['wrong']} unconf {v['unconfirmed']} | band346 iou0 "
              f"{v['score_bin_iou']['iou0']} iou≥.5 {v['score_bin_iou']['iou_ge_05']} gateIoU0 {v['score_bin_iou']['gate_pass_iou0']} "
              f"gateIoU≥.5 {v['score_bin_iou']['gate_pass_iou_ge_05']} | DC238 {res['dc238'][a]['positives']['correct']}/"
              f"{res['dc238'][a]['positives']['n']} unlab conf {res['dc238'][a]['unlabeled']['confirmed']}", flush=True)
    res["band_bins"] = {a: res["datumo"][a].pop("score_bin_iou") for a in ARMS}
    res["paired"] = dict(datumo=paired_flags(dt["A"], dt["B"]), dc238=paired_flags(dcp["A"], dcp["B"]),
                         a_parity_vs_round16=par, stage_crosscheck_disagreements=stage_disagree)

    # ── 2) 익명 짝 큐 — 팔 간 바뀐 사진 [416 입력 | A top1 상자 | B top1 상자] ──
    by_id = {p["id"]: p for p in photos}
    fa, fb = {r["id"]: r for r in dt["A"] + dcp["A"]}, {r["id"]: r for r in dt["B"] + dcp["B"]}
    changed = [i for i in dict.fromkeys(res["paired"]["datumo"]["changed"] + res["paired"]["dc238"]["changed"])]
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    items = []
    with torch.no_grad():
        for i in changed:
            arr, _meta = sw.load_display(by_id[i]["path"])
            frame = panel(letterbox(arr, IN_SIZE)[0])
            H, W = arr.shape[:2]
            sc = frame.shape[1] / W
            for r, col in ((fa[i], (0, 0, 255)), (fb[i], (0, 200, 0))):
                bx = [int(round(v * sc)) for v in r["pred_box_display"]]
                cv2.rectangle(frame, (max(0, bx[0]), max(0, bx[1])), (min(frame.shape[1] - 1, bx[2]), min(frame.shape[0] - 1, bx[3])), col, 2)
            items.append(dict(img=frame, id=i))
    order = list(range(len(items)))
    random.Random(20261208).shuffle(order)
    for n, j in enumerate(order, 1):
        anon = f"r{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        i = items[j]["id"]
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, id=i, corpus=fa[i]["corpus"], gt_value=fa[i]["gt_value"],
                           device_key=fa[i]["device_key"], band_diag=fa[i]["band_diag"],
                           A=dict(stage=fa[i]["stage"], outcome=fa[i]["outcome"], text=fa[i]["reader_text"],
                                  score=fa[i]["detector_score"], fraction=fa[i]["detector_fraction"], box=fa[i]["pred_box_display"]),
                           B=dict(stage=fb[i]["stage"], outcome=fb[i]["outcome"], text=fb[i]["reader_text"],
                                  score=fb[i]["detector_score"], fraction=fb[i]["detector_fraction"], box=fb[i]["pred_box_display"])))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["queue"] = dict(public_rows=len(public), public_sha256=sha_file(q / "manifest_public.json"),
                        sealed_sha256=sha_file(q / "manifest_sealed.json"),
                        note="팔 간 판정·확정 글자·크롭이 달라진 사진 전부. [416 letterbox 입력 | 빨강=A(aux 0) top1 상자 | 초록=B(aux 0.01) top1 상자]")
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                train_rank_ab_sha256=sha_file(HERE / "train_rank_ab.py"), rank_ab_json_sha256=sha_file(args.ab / "rank_ab.json"),
                                prereg_sha256=sha_file(HERE / "_diag" / "rank_ab_prereg_20261125.json"),
                                rows={f"{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in ARMS})
    (out / "rank_ab_score.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1),
                          first_line={a: dict(datumo=f"{res['datumo'][a]['correct']}·{res['datumo'][a]['wrong']}·{res['datumo'][a]['unconfirmed']}",
                                              dc238=f"{res['dc238'][a]['positives']['correct']}/{res['dc238'][a]['positives']['n']}",
                                              band=f"iou0 {res['band_bins'][a]['iou0']} iou≥.5 {res['band_bins'][a]['iou_ge_05']} "
                                                   f"gateIoU0 {res['band_bins'][a]['gate_pass_iou0']} gateIoU≥.5 {res['band_bins'][a]['gate_pass_iou_ge_05']}") for a in ARMS},
                          paired={c: {k: (len(v) if isinstance(v, list) else v) for k, v in res["paired"][c].items() if k != "changed"} for c in ("datumo", "dc238")},
                          queue=res["queue"]["public_rows"], sha256=sha_file(out / "rank_ab_score.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
