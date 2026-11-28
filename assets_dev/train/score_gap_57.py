"""57차 — 검출기 25차 REF 의 합성→실촬 점수 격차 진단 (2026-11-26).

Codex 2026-11-26 22:36 RESUMED(요지): 47차 사람 밴드 553장의 전체 열지도와 원시 상자 저장 결과는 재사용. 같은 REF·416·IoU 기준의
기존 보호 합성 열지도/후보 통계가 있으면 재사용(없으면 학습 미노출 보호 합성 인증 양성 최대 120장 1회 추론). 본 지표는 같은 위치
IoU≥.50 셀의 최고 점수, 올바른 IoU 셀 없는 경우 별도 분모. 합성·실촬 짝은 416 표시 밴드 짧은 변·종횡비의 겹치는 구간을 점수를
읽기 전에 봉인해 미리 정함(47차·41차 자 우선). 점수/결과/기종/값으로 짝 고르지 않음. 사람 라벨은 IoU≥.50 겹침(완전 포함은 보조).
양 도메인 ①맞는 셀 존재 ②최고 유효 점수 ③0.25/0.02 관문 ④잘못된 위치 점수가 더 높은 경우 분리 — 원인 단정 없이 관측. 대표 실제
416 입력 + 정답/최고 상자 오버레이 ≤6판. 새 학습·리더 교체·임계 변경·사진 추가·앱 변경·커밋·푸시 없음.

재사용 판정(2026-11-26 22:39): combo_2x2 의 합성 B_r5k val280 요약에는 gt_cell_median 등 중앙값만 있고 행별 'IoU≥.50 셀 최고
점수' 데이터가 없다 → 재사용 불가, 보호 합성 120장 신규 추론.

사용(assets_dev/train, melotts python -B -u):
  score_gap_57.py --heat47 _diag/heatmap_47_b_20261126 --rank25 _diag/rank_ab_20261125 --pool _diag/scale_pool_20261123
      --oracle21 _diag/oracle_split_20261124 --out <새 폴더> [--n-synth 120]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
GATE_SCORE, GATE_AREA, IOU50 = 0.25, 0.02, 0.50      # 승인 임계·본 지표 IoU — 고정
SHORT_BINS = AR_BINS = None                          # 봉인 파일(prereg_pairs.json)에서 읽는다 — 이 자가 정하지 않는다
MAX_PANELS = 6


def sha_file(p):
    import diagnose_w_3seed as d3
    return d3.sha_file(p)


def write_json(path, value):
    import verify_path_contract_32 as vpc
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def bin_of(v, bins):
    for i in range(len(bins) - 1):
        if bins[i] <= v < bins[i + 1]:
            return f"[{bins[i]},{bins[i + 1] if bins[i + 1] < 10**9 else '∞'})"
    return None


def font(sz):
    try:
        return ImageFont.truetype("arial.ttf", sz)
    except OSError:
        return ImageFont.load_default()


def scene_metrics(heat, size, lb, hb):
    """본 지표 ①~④ — heatmap_map_47 의 셀 규칙(cell_maps)으로 계산."""
    import heatmap_map_47 as h47
    mp = h47.cell_maps(heat, size, lb, hb)
    G = heat.shape[0]
    hd, fd = heat.astype(np.float64), mp["frac"].astype(np.float64)
    s_pass, a_pass = hd >= GATE_SCORE, fd >= GATE_AREA
    gate = s_pass & a_pass
    m = mp["iou4"] >= IOU50
    contain = (mp["X0"] <= hb[0]) & (mp["Y0"] <= hb[1]) & (mp["X1"] >= hb[2]) & (mp["Y1"] >= hb[3])   # 완전 포함 — 보조
    flat = heat.ravel()
    best_valid = float(flat[m.ravel()].max()) if m.any() else None
    gate_valid = bool((gate & m).any())
    gb_i = int(flat.argmax())
    gy, gx = divmod(gb_i, G)
    gb_box = [float(mp["X0"][gy, gx]), float(mp["Y0"][gy, gx]), float(mp["X1"][gy, gx]), float(mp["Y1"][gy, gx])]
    gb_score = float(flat[gb_i])
    gb_iou = float(mp["iou4"][gy, gx])
    wrong_higher = bool(best_valid is not None and gb_iou < IOU50 and gb_score > best_valid)
    return dict(iou50_cells=int(m.sum()), best_valid_score=best_valid, gate_pass_valid=gate_valid,
                any_gate=bool(gate.any()), fully_contained_cells=int(contain.sum()),
                global_best=dict(score=gb_score, iou=gb_iou, cell=[gx, gy], box=gb_box),
                wrong_location_higher=wrong_higher,
                short416=float(min(hb[2] - hb[0], hb[3] - hb[1]) * lb["r"]), ar=float((hb[2] - hb[0]) / max(1e-9, hb[3] - hb[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("heat47", "rank25", "pool", "oracle21", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--n-synth", type=int, default=120)
    args = ap.parse_args()
    for a in ("heat47", "rank25", "pool", "oracle21", "out"):
        setattr(args, a, getattr(args, a).resolve())
    global SHORT_BINS, AR_BINS
    out = args.out
    # 출력 폴더는 봉인 파일을 먼저 받은 폴더다 — 봉인이 없으면 돌리지 않는다(봉인 뒤 점수를 읽는 순서가 계약).
    assert out.is_dir() and (out / "prereg_pairs.json").is_file(), "추론 전 봉인(prereg_pairs.json)이 있는 폴더를 --out 으로 준다"
    (out / "panels").mkdir(exist_ok=False)
    t0 = time.perf_counter()
    prereg = json.loads((out / "prereg_pairs.json").read_text(encoding="utf-8"))     # 추론 전에 봉인된 짝 구간
    assert prereg["synth_inference_done_before_seal"] is False
    SHORT_BINS, AR_BINS = tuple(prereg["short_edges_px"]), tuple(prereg["ar_edges"])
    paired_cells = set(prereg["paired_cells"])
    seeds_sealed = prereg["synth_selection"]["seeds"]

    import diagnose_w_3seed as d3
    import score_w_real as sw
    from candidate_paths_smoke import IN_SIZE, set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d3.DEVICE = dev

    # ── 0) 관문 ──
    h47j = json.loads((args.heat47 / "heatmap47.json").read_text(encoding="utf-8"))
    gate = dict(heat47_rows_sha_ok=sha_file(args.heat47 / "rows_raw.jsonl") == h47j["hash_bindings"]["rows_raw_sha256"],
                heat47_npz_sha_ok=sha_file(args.heat47 / "heat_raw.npz") == h47j["hash_bindings"]["raw_npz_sha256"],
                ref_ckpt_sha256=sha_file(args.rank25 / "ckpt" / "SEL_rank_B_4000.pt"),
                pool_json_sha=sha_file(args.pool / "pool.json"))
    gate["ref_ckpt_sha_ok"] = gate["ref_ckpt_sha256"].startswith("7310365c")
    gate["passed"] = gate["heat47_rows_sha_ok"] and gate["heat47_npz_sha_ok"] and gate["ref_ckpt_sha_ok"]
    write_json(out / "gate.json", gate)
    assert gate["passed"], gate

    # ── 1) 실촬 팔 — 47차 저장 재사용(추론 0) ──
    rows47 = [json.loads(l) for l in (args.heat47 / "rows_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows47) == 553
    # 47차 npz 멤버: heat=(sigmoid 점수), size=(셀 상자 px), obj/sz=(원시 logit·softplus 전) — 복원 경로(heatmap_map_47.restore)와 같은 인자.
    z = np.load(args.heat47 / "heat_raw.npz")
    assert [str(v) for v in z["ids"]] == [r["id"] for r in rows47], "47차 npz·행 순서 어긋남"
    real_rows = []
    for k, r in enumerate(rows47):
        lb = r["letterbox"]
        m = scene_metrics(z["heat"][k], z["size"][k], lb, r["hb"])
        assert abs(m["global_best"]["score"] - r["global_best"]["score"]) < 1e-9, ("47차 저장 최고 점수와 어긋남", r["id"])
        assert m["iou50_cells"] == r["iou50"]["n"], ("47차 저장 IoU≥.50 셀 수와 어긋남", r["id"], m["iou50_cells"], r["iou50"]["n"])
        if m["best_valid_score"] is not None:
            assert abs(m["best_valid_score"] - r["iou50"]["best_score"]) < 1e-12, ("47차 저장 유효 셀 최고 점수와 어긋남", r["id"])
            assert m["gate_pass_valid"] == (r["iou50"]["n_gate"] > 0), ("47차 저장 게이트와 어긋남", r["id"])
        real_rows.append(dict(id=r["id"], corpus=r["corpus"], **m))
    assert len(real_rows) == 553
    print("real 553 reuse ok | iou50-cell present", sum(1 for r in real_rows if r["iou50_cells"] > 0), flush=True)

    # ── 2) 합성 팔 — 보호(val) 인증 양성 중 seed 오름차순 120장, REF 1회 추론 ──
    import compare_scale_2k as cs
    from candidate_paths_smoke import frame_tensor
    pool = cs.Pool(args.pool)
    by_seed = {r["seed"]: r for r in pool.rows if r["split"] == "val"}
    chosen = [by_seed[s] for s in seeds_sealed]        # 봉인 파일의 seed 목록(점수·기종·값 미참조) 그대로
    assert len(chosen) == len(seeds_sealed) <= args.n_synth
    synth_rows, heat_s, size_s, lb_s, hb_s = [], [], [], [], []
    for r in chosen:
        x, rr, dx, dy = frame_tensor(pool.gray(r["i"]))       # letterbox 파라미터만(추론 아님)
        lb_s.append(dict(r=rr, dx=dx, dy=dy))
        hb_s.append([float(v) for v in r["gt_box_orig"]])
    heat_path = out / "heat_synth.npz"
    if heat_path.is_file():
        # 지시: 합성은 "한 번만 추론" — 앞선 실행(같은 봉인 seed·같은 REF)이 남긴 열지도를 재사용하고 모델을 부르지 않는다.
        z_s = np.load(heat_path)
        assert list(z_s["seeds"]) == list(seeds_sealed), "저장된 합성 열지도의 seed 목록이 봉인과 다르다"
        for k in range(len(chosen)):
            # npz 멤버 obj 는 torch.sigmoid(o[0,0]) 점수 그 자체다(저장 줄 참조) — 여기서 sigmoid 를 다시 씌우지 않는다.
            # (2026-11-26 첫 정본이 여기에 sigmoid 를 한 번 더 씌워 합성 점수를 0.50~0.62 로 눌러 놓았다 — 폐기.)
            heat = np.asarray(z_s["obj"][k], dtype=np.float32)
            size_px = z_s["sz"][k]
            heat_s.append(heat.astype(np.float32))
            size_s.append(size_px)
        synth_inference = dict(ran_this_execution=False, reused=str(heat_path.name), reason="같은 봉인 seed·같은 REF 의 앞선 1회 추론 결과 재사용",
                               sha256=sha_file(heat_path))
    else:
        sel = d3.load_sel(args.rank25 / "ckpt" / "SEL_rank_B_4000.pt")
        with torch.no_grad():
            for k, r in enumerate(chosen):
                x, rr, dx, dy = frame_tensor(pool.gray(r["i"]))
                o, s = sel(x.unsqueeze(0).to(dev))
                # 47차 원시 패스(heatmap_map_47.py:395~396)와 같은 식 — 점수 = sigmoid(obj), 상자 px = sigmoid(size)·416
                heat = torch.sigmoid(o[0, 0]).cpu().numpy().astype(np.float32)
                size_px = (torch.sigmoid(s[0]).cpu().numpy() * IN_SIZE).astype(np.float32)
                heat_s.append(heat)
                size_s.append(size_px)
                if (k + 1) % 30 == 0:
                    print(f"  synth {k + 1}/{len(chosen)}", flush=True)
        np.savez_compressed(heat_path, obj=np.stack(heat_s), sz=np.stack(size_s), seeds=np.array(list(seeds_sealed)))   # obj=점수(sigmoid), sz=상자 px
        synth_inference = dict(ran_this_execution=True, n=len(chosen), sha256=sha_file(heat_path))
    for k in range(len(chosen)):
        r = chosen[k]
        synth_rows.append(dict(i=r["i"], seed=r["seed"], value=r["value"], digit_n=r["digit_n"],
                               **scene_metrics(heat_s[k], size_s[k], lb_s[k], hb_s[k])))
    print("synth", len(synth_rows), "| iou50-cell present", sum(1 for r in synth_rows if r["iou50_cells"] > 0), flush=True)

    # ── 3) 짝 구간(봉인) — 점수를 읽기 전에 정한 구간으로만 짝 맺음 ──
    def paired_table(rows_r, rows_s):
        pairs = []
        for i in range(len(SHORT_BINS) - 1):
            for j in range(len(AR_BINS) - 1):
                sbin, abin = f"[{SHORT_BINS[i]},{SHORT_BINS[i + 1]})", f"[{AR_BINS[j]},{AR_BINS[j + 1]})"
                rs = [r for r in rows_r if bin_of(r["short416"], SHORT_BINS) == sbin and bin_of(r["ar"], AR_BINS) == abin]
                ss = [r for r in rows_s if bin_of(r["short416"], SHORT_BINS) == sbin and bin_of(r["ar"], AR_BINS) == abin]
                key = f"s{i}a{j}"
                pairs.append(dict(cell=key, bin=dict(short=sbin, ar=abin), n_real=len(rs), n_synth=len(ss),
                                 paired=bool(key in paired_cells), paired_in_seal=key in paired_cells))
        return pairs

    def cell_metrics(rows):
        has = [r for r in rows if r["iou50_cells"] > 0]
        sc = [r["best_valid_score"] for r in has]
        return dict(n=len(rows), has_valid_cell=len(has), best_valid_median=(float(np.median(sc)) if sc else None),
                    gate_pass_valid=sum(r["gate_pass_valid"] for r in has), wrong_location_higher=sum(r["wrong_location_higher"] for r in has))

    def domain_metrics(rows):
        has = [r for r in rows if r["iou50_cells"] > 0]
        scores = [r["best_valid_score"] for r in has]
        return dict(n=len(rows), has_valid_cell=len(has), no_valid_cell=len(rows) - len(has),
                    best_valid_median=float(np.median(scores)) if scores else None,
                    best_valid_p25_p75=([float(np.percentile(scores, 25)), float(np.percentile(scores, 75))] if scores else None),
                    gate_pass_valid=sum(r["gate_pass_valid"] for r in has), any_gate=sum(r["any_gate"] for r in rows),
                    wrong_location_higher=sum(r["wrong_location_higher"] for r in has),
                    global_best_iou_ge50=sum(1 for r in rows if r["global_best"]["iou"] >= IOU50))

    res = dict(scope="57차 — 25차 REF 검출기의 합성 대 실촬 점수 격차 관측(원인 단정 없음). 실촬 553 은 47차 저장 재사용(추론 0), 합성은 보호 val seed 오름차순 120장 1회 추론.",
               device=dev, gate=gate, thresholds=dict(gate_score=GATE_SCORE, gate_area=GATE_AREA, iou=IOU50), synth_inference=synth_inference,
               pairing=dict(prereg="prereg_pairs.json(추론 전 봉인)", prereg_sha256=sha_file(out / "prereg_pairs.json"), sealed_at=prereg["sealed_at"],
                            short_edges_px=list(SHORT_BINS), ar_edges=list(AR_BINS), paired_cells=sorted(paired_cells), rule=prereg["rule"]),
               synth_selection=dict(rule=f"split=='val' 인증 양성 중 seed 오름차순 앞 {args.n_synth}장(점수·기종·값 미참조)",
                                    n_val=sum(1 for r in pool.rows if r['split'] == 'val'), n_chosen=len(chosen), reuse_check="combo_2x2 B_r5k val280 요약에는 행별 IoU≥.50 셀 최고 점수 없음 → 재사용 불가"),
               real=domain_metrics(real_rows), synth=domain_metrics(synth_rows),
               pairs=paired_table(real_rows, synth_rows))
    # 칸별 지표(봉인된 짝 칸만 비교)와 빠진 범위
    def rows_in(rows, pr):
        return [r for r in rows if bin_of(r["short416"], SHORT_BINS) == pr["bin"]["short"] and bin_of(r["ar"], AR_BINS) == pr["bin"]["ar"]]
    cell_table = []
    for pr in res["pairs"]:
        if pr["paired"]:
            cell_table.append(dict(cell=pr["cell"], bin=pr["bin"], real=cell_metrics(rows_in(real_rows, pr)), synth=cell_metrics(rows_in(synth_rows, pr))))
    in_grid = lambda r, bins, key: bin_of(r[key], bins) is not None
    missing = dict(
        real_out_of_grid=dict(short_px=[round(min(r["short416"] for r in real_rows if not in_grid(r, SHORT_BINS, "short416")), 1), round(max(r["short416"] for r in real_rows if not in_grid(r, SHORT_BINS, "short416")), 1)] if any(not in_grid(r, SHORT_BINS, "short416") for r in real_rows) else None,
                              ar=[round(min(r["ar"] for r in real_rows if not in_grid(r, AR_BINS, "ar")), 2), round(max(r["ar"] for r in real_rows if not in_grid(r, AR_BINS, "ar")), 2)] if any(not in_grid(r, AR_BINS, "ar") for r in real_rows) else None,
                              n=sum(1 for r in real_rows if not (in_grid(r, SHORT_BINS, "short416") and in_grid(r, AR_BINS, "ar")))),
        synth_out_of_grid=dict(n=sum(1 for r in synth_rows if not (in_grid(r, SHORT_BINS, "short416") and in_grid(r, AR_BINS, "ar")))),
        grid_cells_without_pair=[p["cell"] for p in res["pairs"] if not p["paired"]],
        real_in_unpaired_cells=sum(p["n_real"] for p in res["pairs"] if not p["paired"]),
        synth_in_unpaired_cells=sum(p["n_synth"] for p in res["pairs"] if not p["paired"]))
    res["cell_table"] = cell_table
    res["missing_ranges"] = missing
    write_json(out / "rows_real.json", real_rows)
    write_json(out / "rows_synth.json", synth_rows)

    # ── 4) 판 ≤6 — 실제 416 입력(모델이 본 것) + 사람 밴드(정답)·최고 상자 오버레이 ──
    o21 = {r["id"]: r for r in (json.loads(l) for l in (args.oracle21 / "rows_oracle.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()) if r.get("limit")}
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, info, mism, missing = sw.build_lists(fz, None)
    by_id = {p["id"]: p for p in photos}
    ids553 = [r["id"] for r in real_rows]
    assert not sw.verify_images([by_id[i] for i in ids553]), "사진 SHA 불일치"

    def pick_panels():
        """층 a=유효 셀 없음 · b=유효 셀 있으나 관문 미통과 · c=잘못된 위치 점수가 더 높음(관문 통과) — a,b,c,a,b,c 순으로 채운다(눈 판단 아님)."""
        cands = {"a": [], "b": [], "c": []}
        for r in real_rows:
            if r["iou50_cells"] == 0:
                cands["a"].append(r)
            elif not r["gate_pass_valid"]:
                cands["b"].append(r)
            elif r["wrong_location_higher"]:
                cands["c"].append(r)
        sel_ = []
        for s in ("a", "b", "c", "a", "b", "c"):
            nxt = next((r for r in cands[s] if r["id"] not in {x["id"] for x in sel_}), None)
            if nxt is not None:
                sel_.append(nxt)
            if len(sel_) >= MAX_PANELS:
                break
        return sel_[:MAX_PANELS]

    picks = pick_panels()
    f_big, f_small = font(18), font(12)
    WHITE, GREY, CYAN, RED, YELLOW = (255, 255, 255), (170, 170, 170), (0, 230, 255), (255, 60, 60), (255, 230, 0)
    man = []
    for n, r in enumerate(picks, 1):
        p = by_id[r["id"]]
        arr, _m = sw.load_display(p["path"])
        x, rr, dx, dy = frame_tensor(arr)
        img416 = (x[0].numpy() * 255).astype(np.uint8)                      # 실제 416 입력(모델이 본 것)
        im = Image.fromarray(img416).convert("RGB")
        d = ImageDraw.Draw(im)
        group = "no_valid_cell" if r["iou50_cells"] == 0 else "valid_not_gated" if not r["gate_pass_valid"] else "wrong_location_higher"
        hb = o21[r["id"]]["verify"]["band_box"]
        bx = [hb[0] * rr + dx, hb[1] * rr + dy, hb[2] * rr + dx, hb[3] * rr + dy]
        d.rectangle(bx, outline=CYAN, width=2)                              # 정답(사람 밴드)
        gb = r["global_best"]["box"]
        lbx = [gb[0] * rr + dx, gb[1] * rr + dy, gb[2] * rr + dx, gb[3] * rr + dy]
        d.rectangle(lbx, outline=RED, width=2)                              # 최고 상자(원본→letterbox)
        big = im.resize((416 * 2, 416 * 2), Image.NEAREST)
        canvas = Image.new("RGB", (big.width, big.height + 96), (16, 16, 16))      # 머리글 띠 — 그림을 가리지 않는다
        canvas.paste(big, (0, 96))
        d = ImageDraw.Draw(canvas)
        bv = r["best_valid_score"]
        d.text((10, 6), f"57 p{n}  {r['corpus']}  id ...{r['id'][-28:]}  [{group}]", fill=WHITE, font=f_big)
        d.text((10, 34), "actual 416 input (what the detector saw) | cyan = human band (gold) | red = global-best box", fill=GREY, font=f_small)
        d.text((10, 54), f"best valid-cell (IoU>=.50) score: {'n/a' if bv is None else f'{bv:.4f}'} | global best score {r['global_best']['score']:.4f} IoU {r['global_best']['iou']:.2f} cell {r['global_best']['cell']} | gate on a valid cell: {r['gate_pass_valid']} | wrong location higher: {r['wrong_location_higher']}", fill=WHITE, font=f_small)
        d.text((10, 74), f"band short side {r['short416']:.1f}px (416 scale) | aspect {r['ar']:.2f} | IoU>=.50 cells {r['iou50_cells']} | fully-contained cells {r['fully_contained_cells']}", fill=YELLOW, font=f_small)
        Image.fromarray(img416).save(out / "panels" / f"p{n}_input_416.png")        # 주석 없는 실제 입력
        png = out / "panels" / f"p{n}_{r['corpus']}.png"
        canvas.save(png)
        man.append(dict(panel=png.name, png_sha256=sha_file(png), id=r["id"], corpus=r["corpus"],
                         group=group, input_416=f"p{n}_input_416.png", input_sha256=sha_file(out / "panels" / f"p{n}_input_416.png"),
                         best_valid_score=r["best_valid_score"], global_best=r["global_best"], gate_pass_valid=r["gate_pass_valid"],
                         wrong_location_higher=r["wrong_location_higher"]))
    res["panels"] = dict(n=len(man), manifest=man, selection="a(no valid cell) > b(valid, not gated) > c(wrong location higher, gated) > refill a,b,c; ASCII labels only — eye judgement is the reviewer's")

    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), prereg_sha256=sha_file(out / "prereg_pairs.json"), heat47_rows_sha256=sha_file(args.heat47 / "rows_raw.jsonl"),
                                heat47_npz_sha256=sha_file(args.heat47 / "heat_raw.npz"), ref_ckpt_sha256=gate["ref_ckpt_sha256"],
                                pool_json_sha256=gate["pool_json_sha"], heat_synth_sha256=synth_inference["sha256"])
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    # 자기 검사
    assert len(synth_rows) == len(chosen) and len(real_rows) == 553
    for dom in ("real", "synth"):
        m = res[dom]
        assert m["has_valid_cell"] + m["no_valid_cell"] == m["n"]
    assert sum(1 for p in res["pairs"] if p["paired"]) >= 1, "짝이 하나도 성립하지 않음 — 봉인 구간 재검토 대상"
    write_json(out / "scoregap57.json", res)
    print(json.dumps(dict(real=res["real"], synth=res["synth"], paired_bins=len(res["pairing"]["paired_cells"]), missing=missing,
                          cells=[(c["cell"], c["real"]["n"], c["real"]["best_valid_median"], c["synth"]["n"], c["synth"]["best_valid_median"]) for c in cell_table],
                          panels=[m["group"] for m in man]), ensure_ascii=False), flush=True)
    print("out", out / "scoregap57.json", sha_file(out / "scoregap57.json")[:16], "| seconds", res["seconds"], flush=True)


if __name__ == "__main__":
    main()
