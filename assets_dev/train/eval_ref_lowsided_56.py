"""56차 — 55차 판정의 평가 경로 정정: 25차 REF 저장 행으로 같은 Datumo 2,507/DC238 238장에 55차 B 를 채점 (2026-11-26).

Codex 2026-11-26 22:16 RESUMED(요지): 새 학습·재렌더 없음. 25차 REF 4K(7310365c…) 검출기·저장 점수/면적/크롭 SHA·승인 임계 그대로.
§36/43 의 같은 REF×r5k·같은 입력 저장 행을 A 로 사용하되 전량 사진 ID·서명·경로 확인. 검출기·A 재추론 없이 저장 REF 후보와 같은
크롭을 복원해 SHA/탐지 채점 계약 확인 후 B만 읽는다. A/B 양쪽에서 값 있음·함정 나눠 첫자리/끝자리, 값 정닷·오닷·미확정·함정 통과와
paired 새 오닷/회수/정닷 획득/상실. 정정 ①c3 분리 ②c4 함정 = unlabeled_confirmed/stage confirmed(+fixture) ③train 관문 or True
제거 ④26→5(방향 지표)과 31→6(양방향 전체) 별도 표기 ⑤§52 22장 재분리. W_4K 정본 보존·새 정본에 기록. 54차 요청 문구 정정 반영.

사용(assets_dev/train, melotts python -B -u):
  eval_ref_lowsided_56.py --ref43 _diag/zoom_43_eval_20261126 --audit36 _diag/codex_audit_36_20261125 --rank25 _diag/rank_ab_20261125
      --train55 _diag/lowsided55_20261126 --eval55 _diag/eval55_20261126 --roi52 _diag/roi52_20261126 --out <새 폴더>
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

HERE = Path(__file__).resolve().parent


def sha_file(p):
    import diagnose_w_3seed as d3
    return d3.sha_file(p)


def write_json(path, value):
    import verify_path_contract_32 as vpc
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def missing_cls(raw, gt):
    raw = "" if raw is None else str(raw)
    g = "" if gt is None else str(gt)
    if not raw or not g or raw == g:
        return None
    if len(raw) == len(g) - 1 and raw == g[1:]:
        return "first_missing"
    if len(raw) == len(g) - 1 and raw == g[:-1]:
        return "last_missing"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("ref43", "audit36", "rank25", "train55", "eval55", "roi52", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    args = ap.parse_args()
    for a in ("ref43", "audit36", "rank25", "train55", "eval55", "roi52", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()

    import score_w_real as sw
    import diagnose_selector_geometry as dsg
    from candidate_paths_smoke import CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dsg.DEVICE = dev

    # ── 0) 관문 ──
    audit = json.loads((args.audit36 / "audit.json").read_text(encoding="utf-8"))
    ref_rows = {}
    gate = dict(ref_ckpt_sha_ok=sha_file(args.rank25 / "ckpt" / "SEL_rank_B_4000.pt") == audit["inputs"]["selector_B_sha256"],
                b55_sha256=sha_file(args.train55 / "ckpt" / "RDR_ls55_5000.pt"))
    for c in ("datumo", "dc238"):
        p = args.ref43 / f"rows_{c}_REF.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        gate[f"rows_{c}_sha_ok"] = sha_file(p) == audit["inputs"][f"{c}_detector_B_rows_sha256"]
        ref_rows[c] = {r["id"]: r for r in rows}
    tr55 = json.loads((args.train55 / "lowsided55.json").read_text(encoding="utf-8"))
    gate["b55_provenance_ok"] = gate["b55_sha256"] == tr55["training"]["checkpoint_sha256"]["5000"]
    # 정정 ③: 관문의 or True 강제 통과 폐기 — 실제 기록 해시만 비교한다(학습 JSON 자기 SHA 비교는 무의미해 제거).
    rb_gate = json.loads((args.train55 / "gate.json").read_text(encoding="utf-8"))
    gate["train55_gate_record_ok"] = rb_gate.get("passed") is True
    gate["train55_r5k_provenance_ok"] = rb_gate.get("r5k_provenance_ok") is True
    gate["passed"] = all(v is True for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", gate)
    print("gate", json.dumps(gate), flush=True)
    assert gate["passed"], gate

    # ── 1) 사진 확인·크롭 복원 계약·B 추론 ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    ids_needed = [i for c in ("datumo", "dc238") for i in ref_rows[c]]
    assert not sw.verify_images([by_id[i] for i in ids_needed]), "사진 SHA 불일치"
    rdrB = CandidateBReader().to(dev).eval()
    rdrB.load_state_dict(torch.load(args.train55 / "ckpt" / "RDR_ls55_5000.pt", map_location=dev)["state"])
    rows_out = {c: [] for c in ("datumo", "dc238")}
    sha_fail = []
    with torch.no_grad():
        for c in ("datumo", "dc238"):
            for rid, r in ref_rows[c].items():
                p = by_id[rid]
                arr, meta = sw.load_display(p["path"])
                crop = None
                crop_sha_ok = None
                crop_status = "no_crop"
                if r.get("crop_ok"):
                    box = [float(v) for v in r["pred_box_display"]]
                    crop = crop_loader_path(arr, box)
                    sha = sw.tensor_sha(crop) if crop is not None else None
                    crop_sha_ok = sha == r["reader_input_sha256"]
                    crop_status = "same" if crop_sha_ok else "search"
                    if not crop_sha_ok:
                        # 50차 rebuild_crop 과 같은 조치 — 저장 상자가 2자리 반올림이라 복원 경계가 어긋난 경우
                        # 네 경계를 ±1px 움직인 81가지 중 저장 SHA 와 같은 영역을 찾는다(모델 추론 아님).
                        H, W = arr.shape[:2]
                        rng0 = crop_pixel_range(arr.shape, box)
                        if rng0 is not None:
                            PX0, PY0, PX1, PY1 = rng0
                            for d0 in (-1, 0, 1):
                                for d1 in (-1, 0, 1):
                                    for d2 in (-1, 0, 1):
                                        for d3 in (-1, 0, 1):
                                            P = (PX0 + d0, PY0 + d1, PX1 + d2, PY1 + d3)
                                            if not (0 <= P[0] < P[2] <= W and 0 <= P[1] < P[3] <= H):
                                                continue
                                            reg = arr[P[1]:P[3], P[0]:P[2]]
                                            cand = cv2.resize(reg, (144, 96)).astype(np.float32) / 255.0 - 0.5
                                            if sw.tensor_sha(cand) == r["reader_input_sha256"]:
                                                crop, crop_sha_ok, crop_status = cand, True, "recovered"
                                                break
                                        if crop_sha_ok:
                                            break
                                    if crop_sha_ok:
                                        break
                                if crop_sha_ok:
                                    break
                        if not crop_sha_ok:
                            sha_fail.append(dict(id=rid, stored=r["reader_input_sha256"], rebuilt=sha))
                b_text, b_conf = "", 0.0
                if crop is not None:
                    b_text, b_conf = dsg.read_one(rdrB, crop)
                rows_out[c].append(dict(id=rid, corpus=c, gt=r["gt_value"], source=r["label_source"], positive=r["positive"],
                                        detector_score=r["detector_score"], detector_fraction=r["detector_fraction"],
                                        A=dict(text=r["reader_text"], conf=r["reader_confidence"], stage=r.get("stage"), outcome=r.get("outcome")),
                                        B=dict(text=b_text, conf=round(float(b_conf), 5)),
                                        crop_sha_ok=crop_sha_ok, crop_status=crop_status, a_crop=r.get("crop_ok", False)))
    if sha_fail:
        write_json(out / "crop_sha_failed.json", sha_fail[:20])
        raise SystemExit(f"REF 크롭 복원 SHA 불일치 {len(sha_fail)}건 — B 판독 무효 (crop_sha_failed.json)")
    from collections import Counter as _C
    cs = _C(r["crop_status"] for c in rows_out for r in rows_out[c])
    res_crop_counts = dict(cs)
    print("crop contract", res_crop_counts, flush=True)

    # ── 2) 채점(classify_v2 계약) ──
    import candidate_paths_smoke as cps
    from collections import Counter

    def judge(row):
        """저장 REF 검출 점수/면적 + 리더 출력으로 classify_v2 를 그대로."""
        out = {}
        for arm in ("A", "B"):
            v = cps.classify_v2(row["detector_score"], row["detector_fraction"], row[arm]["text"], row[arm]["conf"],
                                dict(source=row["source"], value=row["gt"]))
            out[arm] = v
        return out

    agg = {}
    for c in ("datumo", "dc238"):
        pos = [r for r in rows_out[c] if r["positive"]]
        trap = [r for r in rows_out[c] if not r["positive"]]

        def arm_summary(sel, arm):
            cnt = Counter(judge(r)[arm]["outcome"] for r in sel)
            miss = Counter(x for r in sel for x in [missing_cls(r[arm]["text"], r["gt"])] if x)
            return dict(n=len(sel), outcome=dict(cnt), first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0),
                        blank=sum(1 for r in sel if not r[arm]["text"]))

        agg[c] = dict(positive={a: arm_summary(pos, a) for a in ("A", "B")},
                      trap={a: dict(n=len(trap), unlabeled_confirmed=sum(1 for r in trap if judge(r)[a]["outcome"] == "unlabeled_confirmed"),
                                    stage_confirmed=sum(1 for r in trap if judge(r)[a]["stage"] == "confirmed")) for a in ("A", "B")})
    res = dict(scope="56차 — 25차 REF 저장 행(REF×r5k) A 대 55차 B 같은 크롭 채점. 검출기·A 재추론 0.", device=dev, gate=gate,
               crop_contract=res_crop_counts, by_corpus=agg)
    # paired
    for c in ("datumo", "dc238"):
        rs = rows_out[c]
        ja = {r["id"]: judge(r) for r in rs}
        res.setdefault("paired", {})[c] = dict(
            new_wrong=[r["id"] for r in rs if ja[r["id"]]["B"]["outcome"] == "wrong" and ja[r["id"]]["A"]["outcome"] != "wrong"],
            recovered=[r["id"] for r in rs if ja[r["id"]]["A"]["outcome"] == "wrong" and ja[r["id"]]["B"]["outcome"] != "wrong"],
            gained_correct=[r["id"] for r in rs if ja[r["id"]]["B"]["outcome"] == "correct" and ja[r["id"]]["A"]["outcome"] != "correct"],
            lost_correct=[r["id"] for r in rs if ja[r["id"]]["A"]["outcome"] == "correct" and ja[r["id"]]["B"]["outcome"] != "correct"],
            trap_new_confirm=[r["id"] for r in rs if not r["positive"] and ja[r["id"]]["B"]["stage"] == "confirmed" and ja[r["id"]]["A"]["stage"] != "confirmed"])
    write_json(out / "rows_ref56.json", rows_out)

    # ── 3) 정정 ② unlabeled_confirmed fixture ──
    fx_label = dict(source="skipped", value=None)
    fx = cps.classify_v2(0.9, 0.05, "123", 0.99, fx_label)
    fixture = dict(input="score .9 / fraction .05 / text '123' / conf .99 / source skipped", stage=fx["stage"], outcome=fx["outcome"],
                   expect="unlabeled_confirmed", ok=fx["outcome"] == "unlabeled_confirmed")
    res["unlabeled_confirmed_fixture"] = fixture
    assert fixture["ok"], fixture

    # ── 4) 정정 ④ — 감쇠 누락 두 지표(저장 행) ──
    ev2 = json.loads((args.eval55 / "rows_attenuated.json").read_text(encoding="utf-8"))
    ind = {}
    for arm in ("A", "B"):
        L_first = sum(1 for r in ev2[arm] if r["dir"] == "L" and r["cls"] == "first_missing")
        R_last = sum(1 for r in ev2[arm] if r["dir"] == "R" and r["cls"] == "last_missing")
        all_ends = sum(1 for r in ev2[arm] if r["cls"] in ("first_missing", "last_missing"))
        ind[arm] = dict(directional=L_first + R_last, directional_detail=dict(L_first=L_first, R_last=R_last), both_direction_all_ends=all_ends)
    res["attenuated_missing_indicators"] = ind

    # ── 5) 정정 ⑤ — §52 22장 재분리 ──
    VLO, VHI, RC = 10, 600, 0.85
    s52 = {}
    rr55 = json.loads((args.eval55 / "rows_real.json").read_text(encoding="utf-8"))
    p52 = rr55["roi52"]
    for arm in ("A", "B"):
        raw_exact = sum(1 for x in p52 if x[arm]["raw"] == str(x["gt"]))
        pass_ok = sum(1 for x in p52 if x[arm]["raw"].isdigit() and VLO <= int(x[arm]["raw"]) <= VHI and x[arm]["conf"] >= RC)
        pass_correct = sum(1 for x in p52 if x[arm]["raw"] == str(x["gt"]) and x[arm]["raw"].isdigit() and VLO <= int(x[arm]["raw"]) <= VHI and x[arm]["conf"] >= RC)
        pass_wrong = pass_ok - pass_correct
        blank = sum(1 for x in p52 if not x[arm]["raw"])
        rejected = len(p52) - pass_ok
        s52[arm] = dict(n=22, raw_exact=raw_exact, pass_ok=pass_ok, pass_correct=pass_correct, pass_wrong=pass_wrong, rejected=rejected, blank=blank)
    res["roi52_resplit"] = s52

    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), ref_rows_datumo_sha=sha_file(args.ref43 / "rows_datumo_REF.jsonl"),
                                ref_rows_dc238_sha=sha_file(args.ref43 / "rows_dc238_REF.jsonl"), audit36_sha=sha_file(args.audit36 / "audit.json"),
                                b55_sha=gate["b55_sha256"], eval55_rows_real_sha=sha_file(args.eval55 / "rows_real.json"),
                                roi52_rows_sha=sha_file(args.roi52 / "rows.jsonl"))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "ref56.json", res)
    print(json.dumps(dict(agg=agg, paired={c: {k: len(v) for k, v in res["paired"][c].items()} for c in res["paired"]},
                          ind=ind, s52=s52, fixture=fixture), ensure_ascii=False), flush=True)
    print("out", out / "ref56.json", sha_file(out / "ref56.json")[:16], "| seconds", res["seconds"], flush=True)


if __name__ == "__main__":
    main()
