"""최종 독립 검증 — 사전 조건 잠금·판정 (2026-11-23).

카드 "고정 후보의 실촬 목표와 오확정을 독립 검증한다". 규약(카드 Notes):
결과를 열기 전 후보/임계값/사진 목록을 잠근다. 99% 미달이면 미달, 독립
샘플·지원 경로 미확보면 검증 불가. 분모 제외·재조정 금지.

사전 조건 상태(2026-11-23 시점·동결 자료에서):
- 고정 후보: **없음** — 카드 "같은 예산으로…" Codex 3·4차 판정에서
  "본 비교/채택/앱 변경 미승인" 유지. 경로 점검 체크포인트(120 update)
  는 후보가 아니라 경로 연결 기록.
- 독립 최종 평가 사진: **0건** — 카드 "평가 사진의 출처…" 에서
  실사진 2,750장 전량이 개발 반복 사용·Codex 가 새 실촬 촬영·봉인 경로
  확정(독립 0건이면 이 카드는 검증 불가 판정).
- 본 비교 개시 조건(독립 합성에서 글자 판독) 미충족.

판정: **검증 불가** — 고정 후보 부재·독립 사진 0건·본 비교 조건 미충족.
99% 달성·미달 어느 쪽도 주장하지 않는다. 분모 제외·재조정 없음.

사용:
  python -B assets_dev/train/final_independent_verdict.py \
      --out assets_dev/train/_diag/final_verdict_20261123.json
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    freeze = json.loads((HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" /
                         "groups_freeze.json").read_text(encoding="utf-8"))
    dev_rows = [r for r in freeze["rows"] if r["role"] == "dev"]
    contract = json.loads((HERE / "_diag" / "dc238_contract_freeze_20261122_v2" /
                           "contract_score.json").read_text(encoding="utf-8"))
    compare = json.loads((HERE / "_diag" / "structure_budget_compare_20261123" /
                          "compare.json").read_text(encoding="utf-8"))
    result = dict(
        verdict="검증 불가",
        reasons=[
            "고정 후보 부재 — 경로 점검 체크포인트(120 update)는 후보가 아님(Codex '본 비교/채택/앱 변경 미승인')",
            "독립 최종 평가 사진 0건 — 실사진 2,750장 전량 개발 반복 사용(Codex '독립 사진 0건이면 검증 불가')",
            "본 비교 개시 조건 미충족 — '더 넓은 보호 합성에서 글자 판독' 선행 필요",
        ],
        locked_pre_conditions=dict(
            candidate="없음(미선정)",
            threshold="99% = 지원 양성 207장 중 205장(채점 계약 동결)",
            independent_photo_list="비어 있음(0건)",
            denominator_rule="분모 제외·재조정 금지(카드 Notes 준수)",
        ),
        current_baseline=dict(
            scoring_contract=dict(
                positives=contract["denominator"]["positives"],
                required=contract["target"]["required_correct"],
                current_correct=contract["target"]["current_correct"],
                shortfall=contract["target"]["shortfall"]),
            path_check=dict(
                note="경로 점검 규모(120 update)의 기록 — 성능 아님",
                approved11_decode="0/11(3시드 전변형)",
                structure_winner="우열 확정 금지(실기기 측정 전)",
                device_cert="160/300(glyph-mask 인증·경계큐 검산 대기)"),
        ),
        dev_pool=dict(total_photos=len(freeze["rows"]),
                      role_dev=len(dev_rows),
                      note="전량 개발 반복 사용 — 독립 분모 없음"),
        not_claimed=["99% 달성", "99% 미달", "후보 우위", "앱 출시", "체크포인트 교체"],
        hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                           groups_freeze_sha256=sha256(
                               HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json"),
                           contract_score_sha256=sha256(
                               HERE / "_diag" / "dc238_contract_freeze_20261122_v2" / "contract_score.json"),
                           compare_sha256=sha256(
                               HERE / "_diag" / "structure_budget_compare_20261123" / "compare.json")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "hash_bindings"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
