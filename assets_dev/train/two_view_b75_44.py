"""44차 — 2-view 크롭 온전성 B75 무학습 파일럿 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 01:31 지시(요지):
"44차는 기존 §33~35의 2-view 크롭 온전성으로 돌아간다. 실촬 43차 새 오확정 Datumo 20·DC238 3 전건, 그리고 25차 REF에서 정상 확정한
고정 대조 최대 12건(코퍼스별 분리, 가능하면 2자리 대조 포함)을 합쳐 최대 35장만 무학습 파일럿. … 새 오확정은 43차 B 실제 bbox,
대조는 25차 REF 실제 bbox를 사용. A의 crop_pixel_range 및 리더 입력 SHA·텍스트가 저장 행과 같아야 한다. B75는 §33의 기존 x 각 변
0.75×폭·y 각 변 0.25×높이 규칙과 같은 crop_loader_path로만 만들고 r5k 고정. … B75 출력으로 값을 자동 대체하거나 확정/게이트/앱을
변경하지 않는다. … 결과를 대표할 원본·A/B75 실제 입력 최대 12쌍만 눈검 handoff."

규칙은 실행 전 카드 note(2026-11-26 03:33)에 적었다. 무학습 — 리더 r5k 추론만.

사용(assets_dev/train, melotts python -B -u): two_view_b75_44.py --eval _diag/zoom_43_eval_20261126 --three _diag/w_3seed_20261124
    --run _diag/scale_2k_20261123 --rb _diag/reader_budget_20261125 --out <새 폴더> [--panels 12] [--limit N]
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

import compare_ab_real_path as car
import pilot_two_view_xexp_33 as p33
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, crop_loader_path, crop_pixel_range, frame_tensor, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
FX, FY = 0.75, 0.25
sha_file = sw.sha_file
tensor_sha = sw.tensor_sha
T0 = time.perf_counter()


def dump(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def jrows(path):
    return {r["id"]: r for r in (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip())}


def h64(i):
    return hashlib.sha256(f"44:{i}".encode()).hexdigest()


def realized(box, clipped):
    w, h = box[2] - box[0], box[3] - box[1]
    return dict(left=round((box[0] - clipped[0]) / w, 4), right=round((clipped[2] - box[2]) / w, 4),
                top=round((box[1] - clipped[1]) / h, 4), bottom=round((clipped[3] - box[3]) / h, 4))


def read_crop(rdr, crop, dev):
    if crop is None:
        return "", 0.0, None
    seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(dev))
    return car.greedy(seq[0].cpu().numpy()), float(car.ctc_conf(seq[0])), seq


def one(photo, row, kind, rdr, dev, orow):
    """한 사진 — A 재현 관문 + B75. row = A 팔(새 오확정이면 Z43B, 대조면 REF)의 저장 행."""
    arr, meta = sw.load_display(photo["path"])
    H, W = arr.shape
    box = row["pred_box_display"]
    rng = crop_pixel_range(arr.shape, box)
    crop = crop_loader_path(arr, box)
    text, conf, _ = read_crop(rdr, crop, dev)
    repro = dict(crop_range_ok=bool(rng is not None and list(rng) == list(row["crop_range_display"] or [])),
                 reader_input_sha_ok=bool(crop is not None and tensor_sha(crop) == row["reader_input_sha256"]),
                 text_ok=bool(text == row["reader_text"]))
    repro["passed"] = all(repro.values())
    nominal, clipped = p33.expand_xy(box, FX, FY, arr.shape)
    rng75 = crop_pixel_range(arr.shape, clipped)
    crop75 = crop_loader_path(arr, clipped)
    text75, conf75, _ = read_crop(rdr, crop75, dev)
    gt = str(row["gt_value"])
    a_edge = bool(rng is not None and (rng[0] == 0 or rng[1] == 0 or rng[2] == W or rng[3] == H))
    b_clip = bool(nominal != clipped)
    r75 = realized(box, clipped)
    return dict(
        id=row["id"], corpus=row["corpus"], kind=kind, gt=gt, digit_n=len(gt),
        device_key=row.get("device_key"), exif_orientation=meta["exif_orientation"], disp_wh=[W, H],
        A=dict(box=[round(v, 2) for v in box], rng=list(rng) if rng else None, text=text, conf=round(conf, 5),
               sha=tensor_sha(crop) if crop is not None else None, score=row["detector_score"], outcome=row["outcome"]),
        A_repro=repro,
        B75=dict(nominal=[round(v, 2) for v in nominal], clipped=[round(v, 2) for v in clipped], rng=list(rng75) if rng75 else None,
                 realized=r75, clip_at_image=b_clip, text=text75, conf=round(conf75, 5),
                 sha=tensor_sha(crop75) if crop75 is not None else None, crop_ok=crop75 is not None),
        exact75=bool(text75 == gt), same_both=bool(text75 == text),
        pose_sideways=bool(orow.get(row["id"], {}).get("pose") == "sideways"), rotation_flag=bool(meta["exif_orientation"] in (6, 8) or orow.get(row["id"], {}).get("pose") == "sideways"),
        a_window_at_edge=a_edge, both_windows_clipped=bool(a_edge and b_clip),
        superset_inflow=bool(gt in text75 and len(text75) > len(gt) and text75 != gt)), dict(arr=arr, crop=crop, crop75=crop75, box=box, nominal=nominal)


def strip(text, w, h=20):
    s = np.full((h, int(w), 3), 40, np.uint8)
    cv2.putText(s, text, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    return s


def crop_tile(crop, label):
    if crop is None:
        t = np.full((96, 144, 3), 40, np.uint8)
        cv2.putText(t, "no crop", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
        return t
    a = (np.clip((crop + 0.5) * 255, 0, 255)).astype(np.uint8)
    t = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    t = cv2.resize(t, (576, 384), interpolation=cv2.INTER_NEAREST)     # 원본 픽셀 격자 유지 4×
    return np.vstack([strip(label, 576), t])


def panel(rec, aux):
    arr = aux["arr"]
    im = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = [int(round(v)) for v in aux["box"]]
    cv2.rectangle(im, (max(0, x0), max(0, y0)), (min(im.shape[1] - 1, x1), min(im.shape[0] - 1, y1)), (0, 0, 255), 12)
    n = aux["nominal"]
    cv2.rectangle(im, (max(0, int(n[0])), max(0, int(n[1]))), (min(im.shape[1] - 1, int(n[2])), min(im.shape[0] - 1, int(n[3]))), (0, 220, 255), 12)
    lab = f"{rec['id'][-26:]} {rec['corpus']} gt {rec['gt']} {rec['kind']} | A(out {rec['A']['outcome'][:4]}) '{rec['A']['text']}' {rec['A']['conf']:.2f} | B75 '{rec['B75']['text']}' {rec['B75']['conf']:.2f} exact {rec['exact75']}"
    head = np.vstack([strip(lab, im.shape[1]), strip(f"red = A bbox (stored {rec['kind'][:4]} arm), yellow = B75 nominal x{FX}/y{FY} clip {rec['B75']['clip_at_image']} | repro {rec['A_repro']['passed']} | rot {rec['rotation_flag']} bothclip {rec['both_windows_clipped']}", im.shape[1])])
    left = np.vstack([head, im])
    right = np.vstack([crop_tile(aux["crop"], "A reader input (stored arm)"), np.full((12, 576, 3), 40, np.uint8), crop_tile(aux["crop75"], "B75 reader input")])
    if right.shape[0] > left.shape[0]:
        left = np.vstack([left, np.full((right.shape[0] - left.shape[0], left.shape[1], 3), 40, np.uint8)])
    else:
        right = np.vstack([right, np.full((left.shape[0] - right.shape[0], 576, 3), 40, np.uint8)])
    return np.hstack([left, np.full((left.shape[0], 16, 3), 40, np.uint8), right])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rb", type=Path, required=True)
    ap.add_argument("--oracle", type=Path, default=HERE / "_diag" / "oracle_split_20261124")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    ev = json.loads((args.eval / "eval43.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    assert sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"], "r5k SHA 불일치"
    g16, ctx = sw.gate(args)
    assert g16["passed"], "16차 파일 단언 실패"
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    photos, lists, mismatch, missing = sw.build_lists(ctx["fz"], None)
    assert not (mismatch or missing) and lists["datumo_denominator"] == 2507 and lists["dc238_denominator"] == 238
    by_id = {p["id"]: p for p in photos}
    orow = {r["id"]: r for r in (json.loads(l) for l in (args.oracle / "rows_oracle.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()) if r.get("limit")}

    # 표본(사전 등록): 새 오확정 전건 + REF-correct 대조(코퍼스별, Datumo 10 — 2자리 최대 3 먼저, DC238 2)
    R = {c: {"Z43B": jrows(args.eval / f"rows_{c}_Z43B.jsonl"), "REF": jrows(args.eval / f"rows_{c}_REF.jsonl")} for c in ("datumo", "dc238")}
    nw = {c: ev["transitions"][f"{'datumo' if c == 'datumo' else 'dc238_positive'}:Z43B_vs_REF"]["new_wrong_ids"] for c in ("datumo", "dc238")}
    ctr = {}
    for c in ("datumo", "dc238"):
        ok_rows = [i for i, r in R[c]["REF"].items() if r["outcome"] == "correct"]
        ok_rows.sort(key=h64)
        two = [i for i in ok_rows if len(str(R[c]["REF"][i]["gt_value"])) == 2][:3 if c == "datumo" else 0]
        quota = 10 if c == "datumo" else 2
        ctr[c] = two + [i for i in ok_rows if i not in set(two)][:max(0, quota - len(two))]
    sel = ([("new_wrong", "datumo", i, R["datumo"]["Z43B"][i]) for i in nw["datumo"]]
           + [("new_wrong", "dc238", i, R["dc238"]["Z43B"][i]) for i in nw["dc238"]]
           + [("control", "datumo", i, R["datumo"]["REF"][i]) for i in ctr["datumo"]]
           + [("control", "dc238", i, R["dc238"]["REF"][i]) for i in ctr["dc238"]])
    if args.limit:
        sel = ([s for s in sel if s[1] == "datumo"][:args.limit] + [s for s in sel if s[1] == "dc238"][:args.limit])
    comp = dict(n_selected=len(sel), by_kind=dict(Counter(k for k, *_ in sel)), by_corpus=dict(Counter(c for _, c, *_ in sel)),
                new_wrong=dict(datumo=len(nw["datumo"]), dc238=len(nw["dc238"])),
                control=dict(datumo=len(ctr["datumo"]), dc238=len(ctr["dc238"])),
                control_two_digit=sum(1 for k, _c, _i, r in sel if k == "control" and len(str(r["gt_value"])) == 2))
    print("composition " + json.dumps(comp, ensure_ascii=False), flush=True)

    recs, aux_all, repro_bad = [], {}, []
    with torch.no_grad():
        for kind, c, i, row in sel:
            rec, aux = one(by_id[i], row, kind, rdr, dev, orow)
            recs.append(rec)
            aux_all[i] = aux
            if not rec["A_repro"]["passed"]:
                repro_bad.append(dict(id=i, kind=kind, **rec["A_repro"]))
    used = [r for r in recs if r["A_repro"]["passed"]]
    nwo = [r for r in used if r["kind"] == "new_wrong"]
    ctl = [r for r in used if r["kind"] == "control"]

    def summ(rs):
        if not rs:
            return dict(n=0)
        return dict(n=len(rs), exact75=sum(r["exact75"] for r in rs), same_both=sum(r["same_both"] for r in rs),
                    superset_inflow=sum(r["superset_inflow"] for r in rs), clip75=sum(r["B75"]["clip_at_image"] for r in rs),
                    both_clip=sum(r["both_windows_clipped"] for r in rs), rotation=sum(r["rotation_flag"] for r in rs),
                    by_corpus=dict(Counter(r["corpus"] for r in rs)),
                    conf75=[round(float(np.percentile([r["B75"]["conf"] for r in rs], p)), 3) for p in (5, 50, 95)],
                    conf_A=[round(float(np.percentile([r["A"]["conf"] for r in rs], p)), 3) for p in (5, 50, 95)])

    res = dict(scope="44차 — 2-view 크롭 온전성 B75 무학습 파일럿(새 오확정 전건 + REF-correct 대조)", fx=FX, fy=FY, device=dev, smoke=bool(args.limit),
               composition=comp, reader=rdr_path.name, rdr_sha256=sha_file(rdr_path),
               n_repro_failed=len(repro_bad), repro_failed=repro_bad,
               new_wrong=dict(**summ(nwo), exact_by_corpus=dict(Counter((r["corpus"], r["exact75"]) for r in nwo)),
                              recovered_ids=[r["id"] for r in nwo if r["exact75"]]),
               control=dict(**summ(ctl), exact_by_corpus=dict(Counter((r["corpus"], r["exact75"]) for r in ctl)),
                            broken_ids=[r["id"] for r in ctl if not r["exact75"]]),
               environment=dict(python=platform.python_version(), torch=torch.__version__, device=dev))
    # 판 — 해시 순 최대 12쌍(결과와 무관)
    order = sorted(used, key=lambda r: h64(r["id"]))[:args.panels]
    qd = out / "panels"
    qd.mkdir()
    pub, sealed = [], []
    for n, rec in enumerate(order, 1):
        img = panel(rec, aux_all[rec["id"]])
        png = qd / f"p{n:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        pub.append(dict(png=png.name, sha256=sha_file(png)))
        sealed.append(dict(png=png.name, **{k: rec[k] for k in ("id", "corpus", "kind", "gt")}, A=dict(text=rec["A"]["text"], conf=rec["A"]["conf"], outcome=rec["A"]["outcome"]),
                           B75=dict(text=rec["B75"]["text"], conf=rec["B75"]["conf"], realized=rec["B75"]["realized"], clip=rec["B75"]["clip_at_image"]),
                           exact75=rec["exact75"], same_both=rec["same_both"], superset_inflow=rec["superset_inflow"]))
    (qd / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qd / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["panels"] = dict(n=len(order), public_sha256=sha_file(qd / "manifest_public.json"), sealed_sha256=sha_file(qd / "manifest_sealed.json"))
    res["rows"] = recs
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(Path(sw.__file__)),
                                pilot_two_view_xexp_33_sha256=sha_file(Path(p33.__file__)), eval43_json_sha256=sha_file(args.eval / "eval43.json"),
                                independent_incidents_sha256=sha_file(args.eval / "independent_incidents.json"))
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "tv44.json", res)
    print(json.dumps(dict(n_selected=comp["n_selected"], repro_failed=res["n_repro_failed"], new_wrong=summ(nwo), control=summ(ctl),
                          recovered=len(res["new_wrong"]["recovered_ids"]), broken=len(res["control"]["broken_ids"]),
                          panels=res["panels"], seconds=res["seconds"], sha256=sha_file(out / "tv44.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
