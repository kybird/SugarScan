"""43차 — A 재사용 관문(gate_a_reuse.json)이 표시한 synth_panel.py 차이의 정체 기록(읽기 전용, 무학습, 2026-11-26).

gate_a_reuse.json 의 판정(passed=false)과 관문 스크립트는 바꾸지 않는다(실행 뒤 고치면 해시 기록이 어긋난다).
기록 것:
  ① synth_panel.py 현재 SHA·mtime, 9차(풀 구축) 기록 SHA, HEAD SHA, HEAD 대비 변경 줄과 각 줄이 속한 최상위 노드(함수명)
  ② train_rank_ab 의 로컬 import 폐합에서 synth_panel 을 import 하는 모듈
  ③ train_rank_ab.py 안의 synth_panel 심볼 사용 줄 수
  ④ 수정 시각과 39차 재현 계약 실행 시각(train39.json mtime)의 선후, 계약 결과
  ⑤ 24차 학습 기록(rank_ab.json hash_bindings)이 synth_panel 을 묶었는가

사용(assets_dev/train, melotts python -B -u):
  zoom_a_gate_43_findings.py --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123
      --contract _diag/confuse_39_contract_20261125 --gate _diag/zoom_43_20261126/gate_a_reuse.json --out <json 경로>
"""
import argparse
import ast
import hashlib
import json
import subprocess
import time
from pathlib import Path

from zoom_a_gate_43 import local_closure

HERE = Path(__file__).resolve().parent
TARGET = "synth_panel"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def enclosing(text, lines):
    """줄 번호들 → 그 줄을 품는 최상위 노드의 이름(함수·클래스·그 밖)."""
    tree = ast.parse(text)
    names = []
    for ln in lines:
        hit = [n for n in tree.body if getattr(n, "lineno", 0) <= ln <= getattr(n, "end_lineno", 0)]
        if not hit:
            names.append("module(top-level, no node)")
        elif isinstance(hit[0], (ast.FunctionDef, ast.ClassDef)):
            names.append(hit[0].name)
        else:
            names.append(f"module(top-level {type(hit[0]).__name__})")
    return sorted(set(names))


def hunks(diff_text):
    out = []
    for ln in diff_text.splitlines():
        if ln.startswith("@@"):
            a, b = ln.split("@@")[1].strip().split(" ")
            ast_, bst = a[1:].split(","), b[1:].split(",")
            out.append((int(ast_[0]), int(ast_[1]) if len(ast_) > 1 else 1, int(bst[0]), int(bst[1]) if len(bst) > 1 else 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    rank, prev, con, gate = load(args.rank / "rank_ab.json"), load(args.run / "scale_2k.json"), load(args.contract / "train39.json"), load(args.gate)
    p = HERE / f"{TARGET}.py"
    cur = p.read_text(encoding="utf-8")
    head = subprocess.run(["git", "show", f"HEAD:assets_dev/train/{TARGET}.py"], capture_output=True, check=True).stdout.decode("utf-8")
    diff = subprocess.run(["git", "diff", "-U0", "HEAD", "--", f"{TARGET}.py"], capture_output=True, check=True).stdout.decode("utf-8")
    hs = hunks(diff)
    new_lines = [ln for _, _, c, d in hs if d > 0 for ln in range(c, c + d)]
    old_lines = [ln for a, b, _, _ in hs if b > 0 for ln in range(a, a + b)]
    imported_by = []
    for m in local_closure("train_rank_ab"):
        t = (HERE / f"{m}.py").read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(t)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            if any(n.split(".")[0] == TARGET for n in names):
                imported_by.append(m)
    tr = (HERE / "train_rank_ab.py").read_text(encoding="utf-8")
    sym_lines = [i + 1 for i, ln in enumerate(tr.splitlines()) if "synth_panel" in ln]
    mt, ct = p.stat().st_mtime, (args.contract / "train39.json").stat().st_mtime
    res = dict(
        scope="43차 — A 재사용 관문이 표시한 synth_panel.py 차이의 정체(읽기 전용). gate_a_reuse.json 의 passed=false 는 그대로 둔다",
        target=dict(file=f"{TARGET}.py", sha256_now=sha_file(p), mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)),
                    recorded_9th_pool_build=prev["hash_bindings"][f"{TARGET}_sha256"], equals_9th=bool(sha_file(p) == prev["hash_bindings"][f"{TARGET}_sha256"]),
                    head_sha256=sha_text(head), head_equals_9th=bool(sha_text(head) == prev["hash_bindings"][f"{TARGET}_sha256"])),
        diff_vs_head=dict(plus_lines=len(new_lines), minus_lines=len(old_lines), hunks=len(hs),
                          new_lines_inside_top_level_nodes=enclosing(cur, new_lines), removed_lines_inside_top_level_nodes=enclosing(head, old_lines)),
        imported_by_in_train_closure=sorted(set(imported_by)),
        synth_panel_symbol_lines_in_train_rank_ab=sym_lines,
        order=dict(synth_panel_mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)), contract_run=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ct)),
                   synth_panel_modified_before_contract=bool(mt < ct),
                   contract_passed_with_current_file=bool(mt < ct and con["contract"]["passed"] and con["contract"]["init_matches_24th"]
                                                         and all(v["tensor_identical"] and v["file_sha_match"] for v in con["contract"]["checkpoints"].values()))),
        bound_by_24th_training_record=f"{TARGET}_sha256" in rank["hash_bindings"],
        gate_verdict=dict(passed=gate["passed"], checks=gate["checks"], code_states=gate["code_states"], flagged=list(gate["code_flagged"])),
        script_sha256=sha_file(Path(__file__)))
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
