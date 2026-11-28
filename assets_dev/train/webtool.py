# SugarScan 라벨링·학습 모니터 웹 서버 — 표준 라이브러리만 사용(의존성 0).
#
# 실행:  conda run -n sugartrain python webtool.py   (포트 8777)
# 브라우저: http://127.0.0.1:8777/
#
# 화면·API 지도의 정본은 WEBTOOL.md 다(2026-09-21 — 여기 적던 목록은 낡아서
# 갱신이 안 됐다). **새 화면을 만들기 전에 WEBTOOL.md 부터 읽고 거기에 먼저
# 한 줄을 적는다.** 기존 화면으로 커버되면 화면을 늘리지 않는다.
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote, quote

import cv2

# 배포 프레이밍 규약의 정본. **베껴 적지 않는다** — 두 곳이 갈리면
# 그 자체가 성능 저하라고 build_cache_v2 가 경고하고 있다.
from build_cache_v2 import BOX_MARGIN
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
DATUMO = HERE.parent / "upstream" / "datumo"
IMAGES = DATUMO / "extracted" / "TILDE"
# 다른 실촬 코퍼스도 같은 뷰어로 본다. id 앞머리가 코퍼스 이름이다
# ("datacluster/<파일이름>"). Datumo 만 보던 구판은 다른 코퍼스를 띄울 방법이
# 없었다 — 라이선스가 자유로운 코퍼스(CC0)에서 모델이 어떻게 하는지 보려면
# 필요하다(docs/LICENSES.md §3).
# 밴드 평가에 쓰는 **다른 실촬 코퍼스**들. id 앞머리로 가른다.
# 여기 없는 앞머리는 /photo 가 404 를 낸다 — 검수 화면이 통째로 깨져 보인다
# (2026-09-19 사람 보고: "bandreal 들어가면 모든 사진이 깨져있는데").
# 평가기에 새 코퍼스를 붙이면 **여기도 같이 붙인다.**
ALT_CORPORA = {
    "datacluster": (HERE.parent / "upstream" / "datacluster-glucometer-ocr"
                    / "glucometer_images"),
    # Roboflow 는 id 에 split 이 들어간다(rf/train/... · rf/valid/...)
    # 이라 rest 가 그대로 하위 경로가 된다.
    "rf": (HERE.parent / "upstream" / "roboflow-glucometer-images"
           / "extracted"),
}
CACHE = HERE / "cache"
SYNTH_HTML = HERE / "synth_view.html"   # 합성 코퍼스 열람 — 읽기 전용
PROFEDIT_HTML = HERE / "prof_edit.html"  # 프로파일 에디터 — 덮어쓰기만 쓴다
# 밴드 라벨은 **새 파일에 쌓는다.** 옛 `labeled.jsonl` 358장 중 300장이
# 프레임 검증(`ow`/`oh`, 2026-09-02) 이전에 저장돼 좌표를 신뢰할 수 없다 —
# 그 크롭으로 읽히면 14.6%(GM 화면 크롭은 96.6%). 같은 파일에 이어 쓰면 옛
# 라벨이 "라벨 있음"으로 떠서 **깨진 박스가 프리필**되고, 사람이 그걸 그대로
# 승인하기 쉽다(시범 79장 중 10장이 여기 걸린다).
# LCD 라벨도 같은 이유로 `screen_boxes.jsonl` 을 새로 팠다 — 그 선례를 따른다.
BAND_FILE = HERE / "band_boxes.jsonl"
# Roboflow 사진을 **우리 밴드 규약으로** 잰 라벨. 별도 파일이다 —
# band_boxes.jsonl 은 Datumo 전용이고 읽기 전용이다. 섞으면 두 코퍼스의
# 라벨 주체가 한 파일에 들어가 나중에 무엇이 무엇인지 못 가른다.
# 용도는 **측정 하나뿐**이다: Roboflow 의 READING 라벨과 우리 규약이 얼마나
# 다른지(좌-우 쏠림 +0.247, BAND_EXP_PLAN §18.6) 를 가른다.
# **학습에 쓰지 않는다** — Roboflow 는 CC BY 4.0 (docs/LICENSES.md §1.4).
RF_BAND_FILE = HERE / "rf_band_boxes.jsonl"
# Datacluster 238 재판 정답표 — 측정 전용(학습 미사용, 2026-11-16 사람 결정).
# rf_band_boxes 와 같은 축정렬 쿼드 규약 + 값(value) 이 추가된 형태.
DC238_FILE = HERE / "dc238_labels.jsonl"
RF_QUEUE = HERE / "rf_label_queue.json"
# 잉크 자(diag_ink_clip.py)가 낸 장별 결과. **자를 눈으로 검사하라고** 있는
# 파일이라 사람이 보는 것이 목적이다 — 수치만 믿지 말라는 요구(2026-09-20).
INK_CLIP = HERE / "_diag" / "ink_clip.jsonl"
BAND_LEGACY = HERE / "labeled.jsonl"   # 보존만. 읽지도 쓰지도 않는다.
LCD_FILE = HERE / "screen_boxes.jsonl"
GT_FIX = HERE / "gt_corrections.jsonl"
# 밴드 예측 오버레이. predict_band_quads.py 가 만든다(2026-09-23 현재 atone_s0).
# **예측**이지 라벨이 아니다 — 행마다 source·ckpt. 옛 datumo_quads_v2.jsonl
# 폴백은 폐기 계열 산물이라 2026-09-23 전수조사에서 지웠다(파일도 이미 없다).
_BAND_PRED = HERE / "band_quads_pred.jsonl"
BAND_QUADS = _BAND_PRED
# 라벨러 힌트 전용(점선 제안). 표시(EXIF 적용) 좌표계 — convert_quads_oriented.py
# 의 정정문 참조. **캐시 정본인 gmscreen_quads.jsonl 과 별개다** — 이 파일을
# 바꿔도 data_cache_v2.npz 는 영향받지 않는다(build_cache_v2.py:146 은 정본을 읽는다).
# 2026-09-12: ft3 가 정본으로 승격돼 별도 힌트 파일이 필요 없어졌다.
# gmscreen_quads.jsonl(정본) -> convert_quads_oriented.py -> 이 파일. 한 갈래다.
GM_QUADS = HERE / "gmscreen_quads_oriented.jsonl"
# 2026-09-23 전수조사: 옛 CTC 리더 예측(reader_preds.json) 을 읽던
# /api/preds_holdout · '판독 실패' 큐를 지웠다 — 폐기 계열 예측을 살아 있는
# 것처럼 보여 줬다. 파일은 디스크에 남아 있으나 아무 화면도 읽지 않는다.
HTML = HERE / "webtool.html"
DEVICES_HTML = HERE / "devices.html"
DEVICE_TAGS = HERE / "device_tags.jsonl"
# 사진 단위 라벨 — 라벨의 정본. 성분(dhash 연결요소)은 오염될 수 있어서
# "성분 하나에 기기 하나"로는 정답을 적을 수 없는 경우가 실제로 있다.
# device_tags.jsonl 은 여기서 파생되는 성분 요약으로 남는다.
DEVICE_LABELS = HERE / "device_labels.jsonl"
DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP

# ── 밴드 검출망(BandNet, docs/SPEC.md §5.3) 학습 로그 ──────────────────────
# 현행 학습은 터미널에서 train_band.py · run_*.sh 로 돌고 band_out/ 아래
# (하위 폴더 포함)에 로그를 남긴다. 화면은 그중 **가장 최근에 쓰인 로그**를
# 따라간다 — 옛 로그(band_det_*.log)를 함께 보면 죽은 파이프라인의 마지막
# 줄을 살아 있는 것처럼 보여 준다(2026-09-15 사고).
# 2026-09-23 전수조사: 훈련 탭의 학습 시작·중지 버튼(폐기 계열
# train_band_detector.py 를 띄웠다)과 DET_LOG·DET_PID 를 지웠다.
BAND_OUT = HERE / "band_out"
# 오버레이 — 기종 탭이 그리는 예측. predict_band_quads.py 가 채운다.
OVL_LOG = HERE / "band_quads_overlay.log"
OVL_PID = HERE / "band_quads_overlay.pid"


def _det_log():
    live = sorted(BAND_OUT.rglob("*.log")) if BAND_OUT.exists() else []
    return (max(live, key=lambda p: p.stat().st_mtime)
            if live else BAND_OUT / "(로그 없음)")

# 표시(EXIF 적용) 이미지 좌표계가 이 도구의 유일한 좌표 정본이다.
# 라벨 저장은 "클라이언트가 그린 프레임 크기(ow/oh)"를 함께 받아 서버가
# 실측 크기와 대조한 뒤에만 기록한다 — 낡은 JS 가 살아 있는 탭에서 온
# 어긋난 좌표가 파일에 닿지 못하게 막는 마지막 방어선.
FRAME_TOL = 1        # 표시 크기 허용 오차(px) — 반올림 외에는 허용하지 않는다
BOUNDS_TOL = 2.0     # 경계 초과 허용치(px)

ROUTES = {}


def route(path):
    def deco(fn):
        ROUTES[path] = fn
        return fn
    return deco


def read_jsonl(p: Path):
    if not p.exists():
        return {}
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            j = json.loads(l)
            out[j["id"]] = j
    return out


def write_jsonl(p: Path, rows: dict):
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for j in rows.values():
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp.replace(p)


def _label_file(mode):
    """라벨 모드 -> 파일. **모르는 모드를 기본값으로 떨어뜨리지 않는다** —
    떨어뜨리면 오타 하나가 엉뚱한 파일을 덮어쓴다."""
    return {"band": BAND_FILE, "lcd": LCD_FILE, "rfband": RF_BAND_FILE}[mode]


def load_readings():
    rows = read_jsonl(DATUMO / "labels.jsonl")
    return {k: v["reading"] for k, v in rows.items()}


def load_corrections():
    out = {}
    if GT_FIX.exists():
        for l in GT_FIX.read_text(encoding="utf-8").splitlines():
            if l.strip():
                j = json.loads(l)
                out[j["id"]] = j["corrected"]
    return out


@route("/api/meta")
def api_meta(qs):
    readings = load_readings()
    corrections = load_corrections()
    band = read_jsonl(BAND_FILE)
    lcd = read_jsonl(LCD_FILE)
    ids = sorted(readings)
    items = []
    for cid in ids:
        s = str(corrections.get(cid, readings[cid]))
        items.append({
            "id": cid,
            "gt": s,
            "fixed": cid in corrections,
            "band": "quad" in band.get(cid, {}) or band.get(cid, {}).get("source") == "skipped",
            "lcd": "quad" in lcd.get(cid, {}) or lcd.get(cid, {}).get("source") == "skipped",
        })
    return {"items": items,
            "band_count": sum(1 for i in items if i["band"]),
            "lcd_count": sum(1 for i in items if i["lcd"])}


@route("/api/labels")
def api_labels(qs):
    mode = qs.get("mode", ["band"])[0]
    p = _label_file(mode)
    rows = read_jsonl(p)
    out = {}
    for cid, j in rows.items():
        out[cid] = {"quad": j.get("quad"), "source": j.get("source"),
                    "convention": j.get("convention")}
    return {"labels": out}


def load_device_tags():
    """device_tags.jsonl — 행 순서가 곧 성분 정렬이므로 list 로 보존한다."""
    rows = []
    if DEVICE_TAGS.exists():
        for l in DEVICE_TAGS.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rows.append(json.loads(l))
    return rows


def save_device_tags(rows):
    tmp = DEVICE_TAGS.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for j in rows:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp.replace(DEVICE_TAGS)


def load_device_labels():
    """사진 id → {brand, model, status}. 없으면 빈 dict."""
    out = {}
    if DEVICE_LABELS.exists():
        for l in DEVICE_LABELS.read_text(encoding="utf-8").splitlines():
            if l.strip():
                j = json.loads(l)
                out[j["id"]] = j
    return out


def backup_device_labels():
    """덮어쓰기 전에 직전 상태를 남긴다.

    사람이 몇 시간 들여 붙인 라벨을 한 번의 잘못된 선택이 통째로 덮을 수 있다
    (실제로 782장이 그렇게 날아갔다). 파일은 작고(수백 KB) 백업은 싸다.
    """
    if not DEVICE_LABELS.exists():
        return
    d = HERE / "_diag" / "device_tags" / "backups"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / ("device_labels_" + time.strftime("%Y%m%d_%H%M%S") + ".jsonl")
    if not dst.exists():
        dst.write_bytes(DEVICE_LABELS.read_bytes())
    keep = sorted(d.glob("device_labels_*.jsonl"))[:-200]
    for old_file in keep:
        old_file.unlink()


def save_device_labels(labels):
    backup_device_labels()
    tmp = DEVICE_LABELS.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for _id in sorted(labels):
            f.write(json.dumps(labels[_id], ensure_ascii=False) + "\n")
    tmp.replace(DEVICE_LABELS)


def scene_members():
    mp = HERE / "_diag" / "scene_components.json"
    return json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}


def resummarize_components(labels):
    """사진 라벨에서 성분 요약을 다시 만든다 — 정본은 언제나 사진 쪽이다.

    한 성분의 사진이 전부 라벨되고 기기가 하나면 identified, 기기가 둘 이상이면
    mixed(성분이 오염됐다는 사실 자체가 결과다), 아직 남았으면 checked=False.
    """
    members = scene_members()
    rows = load_device_tags()
    for r in rows:
        ids = members.get(r["component"], [r["rep"]])
        got = [labels[i] for i in ids if i in labels]
        r["labeled"] = len(got)
        # G34 에이전트가 남긴 원래 추정을 한 번 보관해 둔다. 사람 라벨을 전부
        # 지웠을 때 돌아갈 자리가 없으면 그 추정이 영영 사라진다.
        if "agent_brand" not in r:
            r["agent_brand"] = r.get("brand", "")
            r["agent_model"] = r.get("model", "")
        if not got:
            r["brand"] = r.get("agent_brand", "")
            r["model"] = r.get("agent_model", "")
            r["status"] = ""
            r["checked"] = False
            r["by"] = "agent"
            r["confidence"] = "high" if r["brand"] else "low"
            continue
        devices = {(g.get("brand", ""), g.get("model", ""), g.get("variant", ""))
                   for g in got if g.get("status") == "identified"}
        unknown = any(g.get("status") == "unknown" for g in got)
        r["by"] = "human"
        r["checked"] = len(got) == len(ids)
        if len(devices) > 1:
            r["status"] = "mixed"
            r["brand"] = r["model"] = ""
        elif len(devices) == 1:
            r["status"] = "identified"
            (r["brand"], r["model"], r["variant"]) = list(devices)[0]
        else:
            r["status"] = "unknown" if unknown else ""
            r["brand"] = r["model"] = ""
        r["confidence"] = "high" if r["checked"] else "low"
    save_device_tags(rows)
    return rows


def label_vocab(labels):
    """이미 쓴 (브랜드, 모델) — 사진 수 기준 사용량 순."""
    tally = {}
    for j in labels.values():
        if j.get("status") != "identified":
            continue
        key = (j.get("brand", "").strip(), j.get("model", "").strip(),
               j.get("variant", "").strip())
        if not key[0] and not key[1]:
            continue
        agg = tally.setdefault(key, {"brand": key[0], "model": key[1],
                                     "variant": key[2], "images": 0})
        agg["images"] += 1
    return sorted(tally.values(), key=lambda a: -a["images"])


def device_vocab(rows):
    """이미 쓴 (브랜드, 모델) 목록 — 사용 빈도 순.

    자유 입력만 두면 같은 기기가 CareSens II / Caresens 2 / 케어센스 II 로
    갈려 없는 기종이 생기고, 기기 단절 평가(LODO)가 조용히 무효가 된다.
    그래서 화면의 기본 경로는 '이미 쓴 이름 고르기'이고, 이 목록이 그 원천이다.
    """
    tally = {}
    for r in rows:
        # 사람 라벨이 성분 요약을 덮어쓴 뒤에도 에이전트 추정이 팔레트에서
        # 사라지지 않도록, 보관해 둔 agent_* 를 우선 본다.
        b = (r.get("agent_brand") if "agent_brand" in r else r.get("brand", "")) or ""
        m = (r.get("agent_model") if "agent_brand" in r else r.get("model", "")) or ""
        if not b and not m:
            continue
        key = (b.strip(), m.strip())
        agg = tally.setdefault(key, {"brand": key[0], "model": key[1],
                                     "components": 0, "images": 0})
        agg["components"] += 1
        agg["images"] += int(r.get("size", 0))
    return sorted(tally.values(), key=lambda a: -a["images"])


def palette_vocab(rows, labels):
    """팔레트 = 사진 라벨 사용량 순 + G34 에이전트가 이미 알아낸 기기(0장).

    에이전트 추정을 남기지 않으면, 사람이 첫 라벨을 찍는 순간 팔레트가 그 하나로
    줄어든다. 예측이 지워진 것처럼 보일 뿐 아니라 같은 기기를 매번 다시
    타이핑하게 되어 표기가 갈린다 — 없는 기종이 생기는 바로 그 경로다.
    """
    vocab = label_vocab(labels)
    have = {(v["brand"], v["model"], v.get("variant", "")) for v in vocab}
    for v in device_vocab(rows):
        if (v["brand"], v["model"], "") not in have:
            vocab.append({"brand": v["brand"], "model": v["model"],
                          "variant": "", "images": 0})
    return vocab


def _disk_photo_count():
    """기종 탭 모집단의 참 분모 — 디스크의 Datumo 사진 전체 수.

    라벨이 성분 밖 사진까지 덮기 시작하면(2026-09-23, 2,512장) 성분 크기
    합계(2,494)를 분모로 쓰는 화면이 100% 를 넘는다. 분모는 디스크다.
    """
    if not IMAGES.is_dir():
        return 0
    return sum(1 for d in IMAGES.iterdir() if d.is_dir()
               for _ in d.glob("*.jpg"))


def _outside_unlabeled(members, labels):
    """디스크엔 있으나 성분도 라벨도 없는 Datumo 사진.

    기종 탭의 모집단은 성분(_diag/scene_components.json)이라 성분 밖 사진은
    UI 가 닿지 않았다 — 카드 '새로 검출된 8장에 기기 라벨을 붙인다'가 그
    8장(ft3 승격 예정) 때문에 REVIEW 에 막혀 있었다(2026-09-16 카드 Note).
    유사 성분으로 노출해 사람이 라벨링하게 한다. 라벨이 붙으면 이 목록에서
    스스로 빠진다 — 디스크-성분∪라벨 차집합이라 별도 상태가 없다.
    """
    if not IMAGES.is_dir():
        return []
    in_pool = set(labels)
    for ids in members.values():
        in_pool.update(ids)
    out = []
    for d in sorted(p for p in IMAGES.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")):
            cid = f"{d.name}/{f.stem}"
            if cid not in in_pool:
                out.append(cid)
    return out


_OUTSIDE_COMP = "_outside"


def _append_outside_row(rows, members, labels):
    """성분 밖 미라벨 사진을 유사 성분 행으로 붙인다(응답 시점 주입).

    device_tags.jsonl 정본에는 안 쓴다 — resummarize_components·save 경로는
    실제 성분만 다루므로 주입 행이 파일로 새어 나갈 길이 없다.
    """
    outside = _outside_unlabeled(members, labels)
    if not outside:
        return rows
    members[_OUTSIDE_COMP] = outside
    rows.append({"component": _OUTSIDE_COMP, "rep": outside[0],
                 "size": len(outside), "labeled": 0, "brand": "", "model": "",
                 "variant": "", "status": "", "by": "system",
                 "checked": False, "confidence": "",
                 "note": "성분 밖 미라벨 사진 — ft3 승격 8장 포함. "
                         "라벨을 붙이면 이 목록에서 사라진다(2026-09-23)."})
    return rows


@route("/api/devicetags")
def api_devicetags(qs):
    rows = load_device_tags()
    summary = {}
    sp = HERE / "_diag" / "device_tags" / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
    # 성분 구성원 — 대표 1장으로는 성분이 순수한지 알 수 없다. 723장짜리
    # 성분도 넘겨 볼 수 있게 전부 넘긴다(2,494개 문자열, 수십 KB).
    members = {}
    mp = HERE / "_diag" / "scene_components.json"
    if mp.exists():
        members = json.loads(mp.read_text(encoding="utf-8"))
    # 같은 기기 후보는 '제안'으로만 쓴다. 임계 9 에서도 11% 가 다른 기기를
    # 섞었다(docs/reports/premerge-device-components.md) — 절대 자동 적용하지 않는다.
    near = {}
    for pair in summary.get("near_pairs", []):
        if pair.get("dist", 99) <= 11:
            near.setdefault(pair["a"], []).append([pair["b"], pair["dist"]])
            near.setdefault(pair["b"], []).append([pair["a"], pair["dist"]])
    for k in near:
        near[k].sort(key=lambda x: x[1])
    labels = load_device_labels()
    rows = _append_outside_row(rows, members, labels)
    vocab = palette_vocab(rows, labels)
    return {"rows": rows,
            "members": members,
            "labels": labels,
            "vocab": vocab,
            "near": near,
            "disk_total": _disk_photo_count(),
            "review_priority": summary.get("review_priority", {})}


# ── 학습 증강 열람 ────────────────────────────────────────────────────
# 사람 요청(2026-09-20): "훈련에사용된 데이터 증강물을 웹툴에서 확인하게해줘".
#
# **재구현하지 않는다.** train_band.CocoBand 를 그대로 불러 쓴다 — 여기서
# 따로 그리면 학습이 보는 것과 다른 것을 보여 주게 되고, 그 차이는 눈으로
# 못 잡는다. 같은 인덱스를 aug 켠 것과 끈 것 두 벌로 만들어 나란히 준다.
#
# 반환은 **레터박스 416 입력 그대로**다. 모델이 받는 바로 그 텐서를 이미지로
# 되돌린 것이고, 상자도 그 좌표계의 것이다.
_AUGDS = {}


def _augds(aug):
    """(비)증강 CocoBand 를 만들어 캐시한다. torch 는 여기서만 부른다."""
    key = bool(aug)
    if key not in _AUGDS:
        import sys
        sys.path.insert(0, str(HERE))
        from train_band import CocoBand
        _AUGDS[key] = CocoBand(HERE / "synth_coco" / "TB",
                               "instances_curve_07998.json",
                               size=416, aug=key)
    return _AUGDS[key]


@route("/api/aug")
def api_aug(qs):
    """증강 표본 n장. 같은 장을 원본/증강 두 벌로 준다."""
    try:
        n = max(1, min(24, int(qs.get("n", ["8"])[0])))
        start = int(qs.get("start", ["0"])[0])
        draws = max(1, min(4, int(qs.get("draws", ["1"])[0])))
    except ValueError:
        return {"error": "bad args"}
    try:
        ds0, ds1 = _augds(False), _augds(True)
    except Exception as e:                       # torch 없음 등
        return {"error": f"{type(e).__name__}: {e}"}
    total = len(ds0.items)
    out = []
    for k in range(n):
        i = (start + k) % total
        name = Path(ds0.items[i][0]).stem
        row = {"i": i, "name": name, "plain": _aug_png(ds0, i),
               "aug": [_aug_png(ds1, i) for _ in range(draws)]}
        out.append(row)
    return {"n": total, "start": start, "rows": out,
            "note": "train_band.CocoBand 를 그대로 호출한다. 레터박스 416 입력."}


def _aug_png(ds, i):
    """CocoBand 한 장 -> (data URI, 상자). 상자는 레터박스 좌표다."""
    x, b, _has = ds[i]
    img = (x[0].numpy() * 255.0).clip(0, 255).astype("uint8")
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    q = [int(round(float(v))) for v in b.tolist()]
    cv2.rectangle(vis, (q[0], q[1]), (q[2], q[3]), (90, 220, 90), 2)
    ok, buf = cv2.imencode(".png", vis)
    return {"png": "data:image/png;base64," + base64.b64encode(buf).decode(),
            "box": [round(float(v), 1) for v in b.tolist()]}



@route("/api/quads")
def api_quads(qs):
    kind = qs.get("kind", ["band"])[0]
    p = BAND_QUADS if kind == "band" else GM_QUADS
    out = {}
    if p.exists():
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                j = json.loads(l)
                out[j["id"]] = j["quad"]
    return {"quads": out}


def pid_alive(pid):
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                         capture_output=True, text=True).stdout
    return str(pid) in out


def parse_det_log(path=None):
    """검출기 학습 로그 -> (스텝별 loss, 머리말, 저장 목록).

    로그 한 줄의 모양은 train_band.py 가 정한다:
      `  step 250/8000 loss 1.1684 (obj 0.1081 box 0.5301) iou 0.477 lr 2.00e-03 31s`
      `-> D:\\...\\band_out\\tone\\atone_s0.pt  (723s)`
    화면의 x축은 그대로 쓰고(에폭 칸에 스텝을 넣는다) val 자리에는 학습 IoU 를
    넣는다 — 이 학습에는 val 루프가 없고, 성적은 eval_band.py 가 따로 낸다.
    **이 정규식이 그 형식에 매여 있다** — 학습 스크립트의 print 를 바꾸면
    여기가 조용히 빈 그래프를 그린다. 옛 train_band_detector.py 의
    epoch/sanity-val 형식 파싱은 2026-09-23 전수조사에서 지웠다(폐기 계열).
    """
    rows, head, saved = [], "", []
    path = path or _det_log()
    if not path.exists():
        return rows, head, saved
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub("\x1b" + r"\[[0-9;]*m", "", raw)
    for m in re.finditer(
            r"step\s+(\d+)/\d+\s+loss\s+([0-9.eE+-]+).*?iou\s+([0-9.eE+-]+)",
            raw):
        rows.append({"epoch": int(m.group(1)),
                     "train": float(m.group(2)),
                     "val": float(m.group(3))})
    for ln in raw.splitlines():
        if ln.startswith("장수 ") or ln.startswith("-> "):
            head = (head + " · " if head else "") + ln.strip()
            if ln.startswith("-> "):
                saved.append(ln.strip())
    return rows, head, saved


@route("/api/det/status")
def api_det_status(qs):
    log = _det_log()
    fresh = log.exists() and (time.time() - log.stat().st_mtime) < 180
    rows, head, saved = parse_det_log(log)
    # 학습은 터미널(run_*.sh · train_band.py)에서 돌므로 pid 를 모른다 —
    # 로그가 최근에 쓰였는지로 '돌고 있는가'를 판정한다.
    return {"log_fresh": fresh,
            "rows": rows[-400:], "epoch": rows[-1]["epoch"] if rows else 0,
            "head": head, "saved": saved[-6:],
            "run": ({"external": log.name} if rows else {}),
            "log": log.name,
            "log_mtime": (log.stat().st_mtime if log.exists() else 0)}


@route("/api/det/logtail")
def api_det_logtail(qs):
    n = int(qs.get("lines", ["60"])[0])
    log = _det_log()
    if not log.exists():
        return {"text": "(로그 없음 — 아직 검출기를 돌린 적이 없다)"}
    lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {"text": chr(10).join(lines[-n:])}


def _overlay_ckpt():
    """지금 오버레이가 어느 체크포인트 것인가 — 행마다 박혀 있다."""
    if not _BAND_PRED.exists():
        return None
    try:
        with _BAND_PRED.open(encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    return json.loads(ln).get("ckpt")
    except Exception:                                # noqa: BLE001
        return None
    return None


@route("/api/det/overlay")
def api_det_overlay(qs):
    """오버레이 상태 — 어느 체크포인트인지, 지금 다시 뽑는 중인지."""
    pid = None
    if OVL_PID.exists():
        try:
            pid = int(OVL_PID.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            pid = None
    # **진행 줄만** 고른다. 로그 마지막 줄을 그대로 쓰면 하필 경고문의 꼬리가
    # 걸려 "오류난 것 같다"로 읽힌다(사람 보고 2026-09-16: tail 이
    # "warnings.warn(" 이었다). 진행은 predict_band_quads.py 가 내는
    # "  250/2511  27s" 모양이다.
    tail = ""
    if OVL_LOG.exists():
        for ln in OVL_LOG.read_text(encoding="utf-8",
                                    errors="ignore").splitlines():
            t = ln.strip()
            if re.match(r"^\d+/\d+\s", t) or "기록 ·" in t:
                tail = t
    return {"ckpt": _overlay_ckpt(), "running": pid_alive(pid), "pid": pid,
            "tail": tail,
            "n": (sum(1 for _ in _BAND_PRED.open(encoding="utf-8"))
                  if _BAND_PRED.exists() else 0)}


@route("/api/det/ckpts")
def api_det_ckpts(qs):
    """체크포인트(band_out/ 하위 전부) — 학습이 남긴 최종 .pt 만.

    _step* 중간 저장은 잡지 않는다(목록이 예측 데이터가 되어 노이즈다).
    옛 루트의 band_det*.pt 글롭은 폐기 계열이라 2026-09-23 전수조사에서
    지웠다. name 은 HERE 기준 상대 posix 경로(band_out/tone/atone_s0.pt).
    """
    out = []
    if BAND_OUT.exists():
        for f in sorted(BAND_OUT.rglob("*.pt")):
            if re.search(r"_step\d+\.pt$", f.name):
                continue
            out.append({"name": f.relative_to(HERE).as_posix(),
                        "overlay": (f.name == _overlay_ckpt()),
                        "mtime": f.stat().st_mtime,
                        "mb": round(f.stat().st_size / 1e6, 1)})
    out.sort(key=lambda r: -r["mtime"])
    return {"ckpts": out}


@route("/api/failures")
def api_failures(qs):
    # 실패 모아보기(라벨러 큐 필터용):
    #   gm_miss — GM 쿼드가 없는 장(gmscreen_quads 기준 — 라벨 힌트용 데이터)
    # 2026-09-23 전수조사: reader_* (옛 CTC 리더 판독 오답) 필터를 지웠다 —
    # 폐기 계열 예측을 살아 있는 큐처럼 보여 줬다.
    readings = load_readings()
    gm_ids = set(read_jsonl(GM_QUADS))
    all_ids = set(readings)
    gm_miss = sorted(all_ids - gm_ids)
    # band_pilot — make_band_pilot.py 가 만든 시범 라벨링 작업 목록.
    # 사람이 "어느 장을 라벨링할지" 고르지 않아도 되게 미리 층화해 둔 것이다
    # (가로 화면 / 위험군 오독 / 대조군). 없으면 빈 목록.
    def _queue(fname):
        ids, note = [], {}
        p = HERE / fname
        if p.exists():
            try:
                for r in json.loads(p.read_text(encoding="utf-8")):
                    ids.append(r["id"])
                    note[r["id"]] = f"{r['stratum']} · {r['note']}"
            except Exception:
                return [], {}
        return ids, note

    pilot, pilot_note = _queue("band_pilot.json")
    lcdfix, lcdfix_note = _queue("lcd_fix_queue.json")
    # 가로형 밴드 — make_wide_band_queue.py. 학습셋 먼저, 검증 나중 순서다.
    wideband, wideband_note = _queue("wide_band_queue.json")
    # 라벨 감사 — make_label_audit_queue.py. 라벨 안 빈 여백이 큰 순서다.
    audit, audit_note = _queue("label_audit_queue.json")
    # 밴드 씨앗 — band_queue.py build. 기기별로 번갈아 뽑은 순서다(2026-09-12).
    # 기존 밴드 라벨 97장이 세 기기에 몰려 있어(OneTouch UltraMini 30 ·
    # CareSens N 19 · 이름모를 가로형 14) 54종 중 39종이 0장이었다. 이 큐는
    # 0장 기기부터 한 장씩 돈다 — 중간에 멈춰도 기기 다양성이 유지된다.
    seed, seed_note = _queue("band_seed_queue.json")
    # 빈자리 누락 수정 — make_band_slot_queue.py. 2자리 값인데 상자가 두 자리만
    # 감싼 장이다(2026-09-14). 규약은 빈 앞자리까지 넣는 것이고 합성기도 그렇게
    # 그린다 — 그 15장에서 검출기는 맞게 내고도 IoU 0.6 에 갇힌다.
    slotfix, slotfix_note = _queue("band_slot_fix_queue.json")
    # 밴드 라벨 전수 검토 — 같은 스크립트. 자릿수별 중앙에서 벗어난 순이라
    # 중간에 멈춰도 이상한 것은 이미 다 본 상태가 된다.
    review, review_note = _queue("band_review_queue.json")
    # 가로형 밴드 전수 검토 — make_wide_review_queue.py. 그 기기 자신의 중앙값
    # 에서 벗어난 순이다(기기마다 밴드 폭이 다르므로 전체 분포로 재면 정상
    # 기기가 통체로 걸린다). 2026-09-15 밤샘: 세로형은 0.780->0.859 로 올랐는데
    # 가로형만 0.69 에서 안 움직였다 — 라벨을 의심할 차례다.
    wide2, wide2_note = _queue("band_wide_queue.json")
    # 밤 학습 결과 열람 — make_det_result_queue.py(2026-09-28). atone_s0 대비
    # IoU 변화로 잘됨(better)/못됨(worse)을 가른다. 웹툴 파란 예측은 현재
    # atone_tf640w15(band_quads_pred.jsonl 을 이 모델로 재생성).
    detbetter, detbetter_note = _queue("det_better_queue.json")
    # 끝단 오독 큐(2026-10-03) — eval_e2e_bandnet(atone_tg640w15×리더v2.1)
    # 의 wrong+det 장. 리더 인풋 뷰(우상단 청록 패널)와 함께 본다.
    e2emiss, e2emiss_note = _queue("e2e_miss_queue.json")
    # 끝단 자릿수 누락 큐(2026-10-03) — v8 오독 234 중 누락형 51장.
    # 리더 인풋 뷰와 함께 보며 '숫자가 안 보이는 크롭'의 실체를 가린다.
    e2edrop, e2edrop_note = _queue("e2e_drop_queue.json")
    detworse, detworse_note = _queue("det_worse_queue.json")
    # 단위 걸침 감사 — make_unit_clip_queue.py. 사람 선언(2026-09-27): 밴드
    # 라벨 규약은 '숫자줄만' 하나다. 단위가 라벨에 보이는 건 여백이 넉넉해
    # 가장자리에 걸친 것 — 이 큐는 그 걸침을 조여 없애는 순회다.
    unitclip, unitclip_note = _queue("band_unit_clip_queue.json")
    # 테스트 holdout — 라벨링하면 개선을 잴 데가 없어진다. 큐에서 빼는 것으로는
    # 부족하고(전체 큐로 들어올 수 있다) 화면에 경고를 띄운다.
    hold, _ = _queue("lcd_fix_holdout.json")
    # 리더 실촉 학습 재료 — 사람 검토용(2026-10-09). 리더 인풋 뷰(우측)가
    # 학습에 실제 들어간 크롭과 같다(오버레이 예측 = ftk5_g0.06).
    rftmat, rftmat_note = _queue("reader_ft_material.json")
    return {"gm_miss": gm_miss,
            "band_pilot": pilot, "band_pilot_note": pilot_note,
            "lcd_fix": lcdfix, "lcd_fix_note": lcdfix_note,
            "wide_band": wideband, "wide_band_note": wideband_note,
            "label_audit": audit, "label_audit_note": audit_note,
            "band_seed": seed, "band_seed_note": seed_note,
            "band_slot_fix": slotfix, "band_slot_fix_note": slotfix_note,
            "band_review": review, "band_review_note": review_note,
            "band_wide": wide2, "band_wide_note": wide2_note,
            "unit_clip": unitclip, "unit_clip_note": unitclip_note,
            "det_better": detbetter, "det_better_note": detbetter_note,
            "det_worse": detworse, "det_worse_note": detworse_note,
            "e2e_miss": e2emiss, "e2e_miss_note": e2emiss_note,
            "e2e_drop": e2edrop, "e2e_drop_note": e2edrop_note,
            "rftmat": rftmat, "rftmat_note": rftmat_note,
            "lcd_holdout": hold}


CACHE.mkdir(exist_ok=True)


_OSIZE_MEMO = {}


def _oriented_size(p: Path):
    """EXIF 회전이 적용된 표시 크기(헤더만 읽음). cv2.imread와 달리 PIL은
    EXIF를 무시하므로 orientation 5~8은 가로세로를 바꿔준다.
    장당 수백 번 불리므로 (경로, mtime, 크기) 키로 메모이즈한다."""
    try:
        st = p.stat()
    except OSError:
        raise
    key = (str(p), st.st_mtime_ns, st.st_size)
    hit = _OSIZE_MEMO.get(key)
    if hit:
        return hit
    with Image.open(p) as pil:
        w, h = pil.size
        if pil.getexif().get(274) in (5, 6, 7, 8):
            w, h = h, w
    if len(_OSIZE_MEMO) > 8000:
        _OSIZE_MEMO.clear()
    _OSIZE_MEMO[key] = (w, h)
    return w, h


# ===== 합성 코퍼스 열람 (읽기 전용) =====
# 합성에는 사람 라벨이 없다 — 생성기가 밴드 쿼드를 알고 manifest 에 적는다.
# 여기서 보는 것은 '모델이 무엇을 정답으로 보고 배우는가' 그 자체다.
# 라벨링 경로(/api/labels, /api/rect)와 완전히 분리해 둔다: 합성에 사람이
# 손대는 순간 정답의 출처가 둘이 되고, 그러면 무엇으로 배웠는지 알 수 없게 된다.

def _corpus_has_images(d):
    """이미지 파일이 하나라도 남았나 — 2026-09-20 폐기로 이미지를 지운
    코퍼스(manifest·README 만 남음)를 열람 목록에서 숨긴다. 폴더별로 따로
    보는 이유: S_scale 은 train2017 만 지우고 val2017 400장이 살아 있는
    부분 생존이라 코퍼스째 숨기면 안 된다(죽은 split 은 타일 onerror 안내).
    """
    for sub in ("images", "train2017", "val2017"):
        p = d / sub
        if not p.is_dir():
            continue
        for f in p.iterdir():
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                return True
    return False


def _keep_rows_with_images(name, rows):
    """이미지가 실제로 남아 있는 행만 — 2026-09-20 폐기로 split 통째로
    지운 코퍼스(S_scale 의 train 38,400장)의 manifest 행은 죽은 타일이 된다.
    폴더별 파일명 집합을 한 번 만들어 조회한다. 폴더·확장자는 /synthimg 의
    탐색 순서와 같은 규약 — 여기서 빼는 행이 곧 거기서 404 인 행이다.
    """
    d = HERE / name
    have = set()
    for sub in ("images", "train2017", "val2017"):
        p = d / sub
        if not p.is_dir():
            continue
        for f in p.iterdir():
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                have.add(f.stem)
    if not have:
        return []
    return [r for r in rows if Path(r["id"]).stem in have]


def _synth_dirs(patterns=("synth_*", "gmscreen*")):
    """합성 코퍼스 폴더 — 한 단계 아래까지 본다.

    구판은 `synth_*` 바로 아래만 봤다. 그런데 세트로 나눠 굽는 코퍼스는
    `synth_coco/A` 처럼 한 겹 더 들어간다(2026-09-17 마일스톤). 그러면
    사람이 웹툴에서 그 세트를 아예 못 본다 — 판정을 요구하면서 볼 화면을
    안 준 셈이 된다. 이미지가 통째로 지워진 폐기 코퍼스는 등록하지 않는다
    — 남으면 첫 페이지가 404 폭탄이 되고 기본 코퍼스(cs[0])조차 깨진다.
    """
    out = []
    for pat in patterns:
        for d in sorted(HERE.glob(pat)):
            if not d.is_dir():
                continue
            if _corpus_kind(d) and _corpus_has_images(d):
                out.append(d.name)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and _corpus_kind(sub) \
                        and _corpus_has_images(sub):
                    out.append(f"{d.name}/{sub.name}")
    return out


def _corpus_kind(d):
    """이 폴더를 열람할 수 있나 — manifest(합성)냐 COCO(실촬)냐.

    합성 코퍼스만 보던 구판은 Roboflow 같은 COCO 데이터셋을 못 띄웠다.
    사람이 "실제 라벨이 어떻게 돼 있는지 보고 싶다"고 했을 때 폴더를 열어
    .jpg 만 보이면 라벨이 없는 것처럼 보인다 — COCO 는 라벨을 annotations/
    한 파일에 몰아 두기 때문이다. 그 오해를 화면에서 푼다.
    """
    if (d / "manifest.jsonl").exists():
        return "manifest"
    if (d / "annotations").is_dir() and any(
            (d / "annotations").glob("instances_*.json")):
        return "coco"
    return None


def _coco_rows(d):
    """COCO 데이터셋을 합성 열람과 같은 행 모양으로 바꾼다.

    상자(bbox)를 네 점 쿼드로 펴서 같은 그리기 코드가 그대로 돌게 한다.
    숫자 라벨은 COCO 에 없으므로 클래스 이름을 대신 보여 준다.
    """
    rows = []
    for ann_f in sorted((d / "annotations").glob("instances_*.json")):
        split = ann_f.stem.replace("instances_", "")
        j = json.loads(ann_f.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in j.get("categories", [])}
        by_img = {}
        for a in j.get("annotations", []):
            by_img.setdefault(a["image_id"], []).append(a)
        for im in j.get("images", []):
            anns = by_img.get(im["id"], [])
            if not anns:
                continue
            a = anns[0]
            x, y, w, h = a["bbox"]
            rows.append({
                "id": Path(im["file_name"]).stem,
                "file": im["file_name"], "split": split,
                "profile": f"{d.name}/{split}",
                "label": cats.get(a["category_id"], "?"),
                "w": im["width"], "h": im["height"],
                "box": [x, y, x + w, y + h],
                "quad": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                "rects": [[x, y, x + w, y + h, cats.get(a["category_id"], "?")]],
                "inverted": False, "dropped": [],
                "n_boxes": len(anns),
            })
    return rows


_SYNTH_CACHE = {}


def _synth_rows(name):
    """manifest 를 캐시하되 **파일이 바뀌면 버린다**.

    이름만으로 캐시하던 구판은 같은 이름으로 다시 구우면 옛 쿼드를 계속
    내줬다. 이미지는 디스크에서 새로 읽으니 화면에는 새 그림 위에 옛 상자가
    그려졌다 — 고친 것이 안 보이는 정도가 아니라 **없는 결함이 보인다**
    (사람 확인 2026-09-15). mtime+크기로 무효화한다.
    """
    # 한 겹 아래까지 허용한다. `..` 와 절대경로는 여전히 막는다.
    if ".." in name or name.startswith("/") or name.count("/") > 1:
        return []
    d = HERE / name
    kind = _corpus_kind(d)
    if kind == "coco":
        st = max((f.stat().st_mtime_ns, f.stat().st_size)
                 for f in (d / "annotations").glob("instances_*.json"))
        hit = _SYNTH_CACHE.get(name)
        if hit and hit[0] == st:
            return hit[1]
        rows = _keep_rows_with_images(name, _coco_rows(d))
        _SYNTH_CACHE[name] = (st, rows)
        return rows
    m = d / "manifest.jsonl"
    if not m.exists():
        return []
    # 검출기 예측은 여기에 얹지 않는다 — 팔(atone/tone2te/…)이 여럿이라
    # 요청 시점에 선택 팔로 병합한다(_synth_pred_rows). 행은 manifest 만 담는다.
    st = m.stat()
    key = (st.st_mtime_ns, st.st_size)
    hit = _SYNTH_CACHE.get(name)
    if hit and hit[0] == key:
        return hit[1]
    rows = [json.loads(l) for l in
            m.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = _keep_rows_with_images(name, rows)
    _SYNTH_CACHE[name] = (key, rows)
    return rows


_ARM_DESC = {
    # 팔 id 접두사 → 드롭다운 설명. 학습 코퍼스가 곧 구도 분포다.
    "atone": "TC(구도선언 전) 학습",
    "tone2te": "TE(구도선언 후) 재학습",
    "v0": "폐기계보 옛 세트 열람용",
}


def _synth_arms(name):
    """세트에 붙은 검출기 팔별 예측 파일 — 있는 순서대로.

    atone(TC 학습, 2026-09-20 채택) → tone2te(TE 재학습, 2026-09-22 실험) →
    v0(_diag/synthband_v0, 2026-09-17 폐기 계보 — 옛 세트 열람용으로만 남음).
    같은 팔의 시드가 여럿이면 시드순. 화면의 '검출 팔' 드롭다운이 이 목록을
    그대로 받는다. 같은 행 형식(eval_band.py --out)이라 한 오버레이로 그린다.
    """
    leaf = name.split("/")[-1]
    out = []
    for sub, tag in (("reader_boxes", "atone"), ("tone2te", "tone2te")):
        d = HERE / "_diag" / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob(f"{leaf}_{tag}_s*.jsonl")):
            out.append((f"{tag}_s{p.stem.rsplit('_s', 1)[-1]}", p))
    v0 = HERE / "_diag" / "synthband_v0" / f"{leaf}.jsonl"
    if v0.exists():
        out.append(("v0", v0))
    # Windows 는 대소문자를 못 가려 소문자 파일명도 같이 걸린다 — id 첫 것만.
    seen = set()
    return [(a, p) for a, p in out if not (a in seen or seen.add(a))]


_SYNTH_PRED_CACHE = {}


def _synth_pred_rows(path):
    """예측 jsonl 을 file_name → 행 사전으로. 파일이 바뀌면 버린다."""
    st = path.stat()
    hit = _SYNTH_PRED_CACHE.get(str(path))
    if hit and hit[0] == (st.st_mtime_ns, st.st_size):
        return hit[1]
    by = {}
    for l in path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            j = json.loads(l)
            by[j["file_name"]] = j
    _SYNTH_PRED_CACHE[str(path)] = ((st.st_mtime_ns, st.st_size), by)
    return by


@route("/api/synth/corpora")
def api_synth_corpora(qs):
    out = []
    dirs = (_synth_dirs(("synth_review_local",)) if qs.get("group") == ["review"]
            else _synth_dirs())
    for n in dirs:
        rows = _synth_rows(n)
        profs = sorted({r.get("profile", "?") for r in rows})
        out.append({"name": n, "count": len(rows), "profiles": profs})
    return {"corpora": out}


@route("/api/synth/list")
def api_synth_list(qs):
    name = qs.get("dir", [""])[0]
    prof = qs.get("profile", [""])[0]
    arm = qs.get("arm", [""])[0]
    off = int(qs.get("offset", ["0"])[0])
    lim = min(400, int(qs.get("limit", ["60"])[0]))
    rows = _synth_rows(name)
    arms = dict(_synth_arms(name))
    if arm not in arms:
        arm = next(iter(arms), "")
    # 검출 팔 하나를 골라 예측을 얹는다(2026-09-22 다중 팔). eval_band 의
    # jsonl 은 det=false 행에도 문턱 아래 상자 좌표를 담는다 — 그대로 얹으면
    # "상자 없음"이 영영 안 뜬다. det 인 행만 예측으로 센다.
    preds = _synth_pred_rows(arms[arm]) if arm else {}
    def _pred(fn):
        j = preds.get(fn)
        return j if j and j.get("det") else None
    if prof:
        rows = [r for r in rows if r.get("profile") == prof]
    _neg = qs.get("neg", [""])[0]
    if _neg:
        rows = [r for r in rows if r.get("neg_reason") == _neg]
    _neg = qs.get("neg", [""])[0]
    if _neg:
        rows = [r for r in rows if r.get("neg_reason") == _neg]
    if qs.get("miss", [""])[0] == "1":
        # 검출기가 상자를 못 낸 장만. 1000장에서 한 장을 찾는 일이라
        # 페이지를 넘겨 가며 눈으로 뒤지게 두면 안 된다.
        rows = [r for r in rows if _pred(f"{r['id']}.png") is None]
    # 예측 파일이 있는 코퍼스에서만 "상자 없음"을 말할 수 있다. 없는 코퍼스
    # (Roboflow 같은 실촬 COCO)에서 그 문구를 띄우면 **정답 상자가 없다**는
    # 뜻으로 읽힌다 — 실제로는 검출기를 안 돌린 것뿐이다.
    has_pred = arm != ""
    # 리더 per-image 예측(2026-09-22 2팔 덤프) — 있으면 타일에 함께 보여준다.
    # 예측 상자원은 선택 팔을 따른다: atone→pred, tone2te→tepred(reader_dump
    # --extra-boxes 산출). 캡션의 '배포'가 곧 그 팔의 배포 조건이 된다.
    psrc = "tepred" if arm.startswith("tone2te") else "pred"
    # 리더 덤프는 s0 상자 기준이다(reader_dump.py 의 ARMS/BOXES 가 s0 고정).
    # 다른 시드 팔에서 리더 값을 얹으면 상자는 그 시드의 것인데 리더 판정은
    # s0 것 — 시드가 어긋난 나란히 보기가 된다. s0 팔에서만 얹는다.
    show_readers = arm.endswith("_s0") or arm in ("", "v0")
    readers = {}
    ddir = HERE / "_diag" / "reader_dump"
    if ddir.is_dir() and show_readers:
        for rarm in ("A", "B"):
            for src in ("gt", psrc):
                p = ddir / f"{name.split('/')[-1]}_{rarm}_{src}.jsonl"
                if not p.exists():
                    continue
                for l in p.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        j = json.loads(l)
                        readers.setdefault(
                            j["file_name"], {})[f"{rarm}_{src}"] = j["pred"]
    if qs.get("rmiss", [""])[0] == "1" and readers:
        # 배포 조건(B 팔·선택 팔 예측 상자) 오독만 — 프레이밍 병목 열람용.
        # 리더 값이 없는 팔(다른 시드)에서는 걸지 않는다 — 걸면 전량이
        # '오독'으로 분류돼 빈 화면이 된다.
        rows = [r for r in rows
                if (readers.get(r["id"] + ".png", {}).get(f"B_{psrc}")
                    != r.get("label"))]
    sl = rows[off:off + lim]

    def _item(r):
        fn = f"{r['id']}.png"
        j = _pred(fn)
        return {"id": r["id"], "profile": r.get("profile"), "label": r.get("label"),
                "w": r["w"], "h": r["h"], "box": r.get("box"), "quad": r.get("quad"),
                "glass_quad": r.get("glass_quad"), "inverted": r.get("inverted"),
                "dropped": r.get("dropped"), "rects": r.get("rects"),
                "review_note": r.get("review_note"),
                "pred": j.get("pred") if j else None,
                "pred_score": round(j["score"], 3) if j else None,
                "pred_iou": j.get("iou") if j else None,
                "readers": readers.get(fn)}
    return {"total": len(rows), "offset": off, "has_pred": has_pred,
            "arm": arm, "reader_src": psrc,
            "arms": [{"id": a, "label": f"{a} · {_ARM_DESC.get(a.rsplit('_s', 1)[0], '검출기')}"}
                     for a in arms],
            "items": [_item(r) for r in sl]}


# ── 프로파일 에디터 ────────────────────────────────────────────────────
# 값을 바꾸면 그 자리에서 합성 몇 장을 그려 보여 준다. 굽고 -> 보고 -> 고치는
# 왕복이 한 기기당 여러 번이라(2026-09-15 gmate 만 여덟 번) 그 고리를 줄인다.
#
# 저장은 synth_overrides.json 으로만 간다 — 코드를 기계가 고치지 않는다
# (synth_overrides.py 머리말). 미리보기도 같은 병합 경로를 쓰므로 화면에서
# 본 것과 구운 것이 같다.
_PROF_MOD = {}


def _prof_mods():
    """무거운 합성 모듈은 처음 쓸 때만 import 한다(웹툴 기동을 늦추지 않게).

    파일이 바뀌면 다시 읽는다(2026-09-15). 구판은 한 번 import 하고 캐시만
    돌려줘서, 프로파일을 고친 뒤에도 웹툴은 **기동 시점의 코드**를 계속 그렸다.
    화면이 안 바뀌니 "고쳐도 반응이 없다"로 읽히고, 사람이 다음 값을 헛짚는다.
    합성 캐시를 mtime 으로 무효화한 것과 같은 자리다. [[stale-cache-shows-
    the-old-world]]
    """
    import importlib, os
    # 의존 순서대로 — 아래 것을 먼저 읽어야 위가 새 정의를 집는다.
    # synth_panel 은 import 시점에 synth_profiles 의 이름을 당겨오므로
    # profiles 를 먼저 갈지 않으면 panel 이 옛 표를 그대로 안고 다시 선다.
    names = (("layout", "lcd_layout"), ("schema", "synth_schema"),
             ("ov", "synth_overrides"), ("profiles", "synth_profiles"),
             ("panel", "synth_panel"))
    stamp = []
    for _, mod in names:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), mod + ".py")
        try:
            st = os.stat(f)
            stamp.append((mod, st.st_mtime_ns, st.st_size))
        except OSError:
            stamp.append((mod, 0, 0))
    stamp = tuple(stamp)
    if not _PROF_MOD:
        for key, mod in names:
            _PROF_MOD[key] = importlib.import_module(mod)
        _PROF_MOD["_stamp"] = stamp
    elif _PROF_MOD.get("_stamp") != stamp:
        for key, mod in names:
            _PROF_MOD[key] = importlib.reload(_PROF_MOD[key])
        _PROF_MOD["_stamp"] = stamp
    return _PROF_MOD


def _jsonable(v):
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v


@route("/api/prof/schema")
def api_prof_schema(qs):
    """값의 모양(열거 후보·범위). 에디터가 위젯을 고르는 근거 — 파이썬 쪽에
    둔다(synth_schema.py). 후보 목록이 렌더러 분기와 갈라지면 안 되므로
    소비하는 코드 옆에 있어야 한다."""
    m = _prof_mods()
    import importlib
    sch = importlib.import_module("synth_schema").schema()
    sch["band_margin"] = m["layout"].BAND_MARGIN
    sch["layout_margin"] = m["layout"].LAYOUT_MARGIN
    return sch


@route("/api/prof/get")
def api_prof_get(qs):
    m = _prof_mods()
    P, ov = m["profiles"], m["ov"]
    pid = qs.get("pid", [""])[0]
    ids = [p.get("id") for p in P.PROFILES]
    if not pid:
        return {"ids": ids}
    base = next((p for p in P.PROFILES if p.get("id") == pid), None)
    if base is None:
        return {"error": "없는 프로파일", "ids": ids}
    data = ov.load()
    return {"ids": ids, "pid": pid,
            "profile": _jsonable(base),
            "regions": _jsonable(P.REGIONS.get(pid, {})),
            "override": _jsonable(data.get(pid, {})),
            "devices": _jsonable(P.PROFILE_DEVICES.get(pid, []))}


def _prof_render(pid, prof_ov, reg_ov, seed, n, band_margin=None):
    """덮어쓰기를 얹어 n 장 그린다. 반환 [(png bytes, box, tilt, label, …)].

    정답은 쿼드의 축정렬 외접 사각형 box 하나다(2026-09-17 사람 결정,
    SPEC §9.5 — synth_panel 매니페스트와 같은 정의). 회전 쿼드를 웹툴이
    '정답'으로 그리던 옛 세계관을 이 프리뷰에서도 걷어낸다. tilt(위·아래
    변 평균 기울기, 도)는 촬영 변인을 사람이 숫자로 보게 하는 캡션 재료로
    서버에서 계산해 낸다 — quad 를 통째로 내주면 화면이 다시 쿼드를
    그리게 되므로 수치만 내놓는다.
    """
    import random
    m = _prof_mods()
    P, panel, ov = m["profiles"], m["panel"], m["ov"]
    base = next((p for p in P.PROFILES if p.get("id") == pid), None)
    if base is None:
        raise ValueError("없는 프로파일")
    merged = ov._merge(base, prof_ov)
    saved = P.REGIONS.get(pid)
    out = []
    # 라벨 여백은 **그림이 아니라 정답 상자**를 바꾼다(2026-09-16 분리).
    # 눈으로 확인하라고 프리뷰에서만 잠깐 갈아끼운다 — 정본 파일은 안 건드린다.
    _lay = m["layout"]
    _saved_bm = _lay.BAND_MARGIN
    try:
        if band_margin is not None:
            _lay.BAND_MARGIN = float(band_margin)
        if reg_ov:
            # REGIONS 는 모듈 전역이라 잠깐 갈아끼운다 — 그려야 반영된다.
            P.REGIONS[pid] = ov._merge(saved or {}, reg_ov)
            panel.REGIONS[pid] = P.REGIONS[pid]
        for i in range(n):
            rng = random.Random(seed + i * 7919)
            val = panel.sample_value(rng)
            s = panel.render_panel(val, rng, profile=merged)
            okp, buf = cv2.imencode(".png", s["panel"])
            # dropped 를 같이 낸다 — 선언했는데 자리가 없어 빠진 요소가
            # 화면에 안 보이면 "고쳐도 안 바뀐다"로 읽힌다(사람 2026-09-15).
            q = np.asarray(s["quad"], dtype=float)
            box = [round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1),
                   round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)]
            tilt = round(float(np.degrees(
                (np.arctan2(q[1][1] - q[0][1], q[1][0] - q[0][0])
                 + np.arctan2(q[2][1] - q[3][1], q[2][0] - q[3][0])) / 2)), 2)
            out.append((buf.tobytes(), box, tilt,
                        s["label"], s["W"], s["H"],
                        [list(r) for r in s["rects"]],
                        sorted(set(s.get("dropped") or []))))
    finally:
        _lay.BAND_MARGIN = _saved_bm
        if reg_ov:
            if saved is None:
                P.REGIONS.pop(pid, None); panel.REGIONS.pop(pid, None)
            else:
                P.REGIONS[pid] = saved; panel.REGIONS[pid] = saved
    return out


@route("/api/synth/real")
def api_synth_real(qs):
    """프로파일 -> 그 기기의 실촬 사진 id 목록.

    합성을 고칠 때 실물을 옆에 두고 보기 위한 것이다(사람 요청 2026-09-15).
    **재는 것이 아니라 보는 것**이다 — 합성 설계값을 실사진에서 뽑지 않는다는
    규칙은 그대로다([[no-real-photo-ruler-for-synth]]). 눈으로 대조만 한다.

    순서: 사람 밴드 라벨이 있는 장을 앞에 둔다. 그 장들만이 게이트에 들어가고,
    무엇을 근거로 이 프로파일을 만들었는지도 대개 거기 있다. 그 다음이
    프로파일의 evidence, 나머지는 id 순이다.
    """
    prof = qs.get("profile", [""])[0]
    if not prof:
        return {"device": None, "ids": []}
    try:
        from synth_profiles import PROFILE_DEVICES, PROFILES
    except Exception as e:
        return {"error": str(e), "device": None, "ids": []}
    names = PROFILE_DEVICES.get(prof) or []
    devs = load_device_labels()
    ids = [i for i, d in devs.items()
           if d.get("status") == "identified"
           and (d.get("brand", "") + " " + d.get("model", "")).strip() in names]
    labeled = set()
    if BAND_FILE.exists():
        for l in BAND_FILE.read_text(encoding="utf-8").splitlines():
            if l.strip():
                j = json.loads(l)
                if "quad" in j:
                    labeled.add(j["id"])
    ev = []
    for pr in PROFILES:
        if pr.get("id") == prof:
            ev = list(pr.get("evidence") or [])
            break
    rank = {p: i for i, p in enumerate(ev)}
    ids.sort(key=lambda i: (0 if i in labeled else 1,
                            rank.get(i, len(ev)), i))
    return {"device": names[0] if names else None, "n": len(ids),
            "labeled": sorted(labeled & set(ids)), "ids": ids}


def resolve_photo(cid):
    """사진 id -> 실제 파일 경로. 없으면 None.

    api_image 와 _verify_frame 이 **같은 규칙**을 써야 한다. 갈라지면 화면에는
    보이는데 저장이 거부되거나(그 반대) 하는 상태가 생긴다.
    """
    if not cid or ".." in cid or cid.startswith("/"):
        return None
    src = IMAGES / f"{cid}.jpg"
    if "/" in cid:
        pre, rest = cid.split("/", 1)
        if pre in ALT_CORPORA:
            # **확장자를 하나로 가정하지 않는다.** Roboflow 는 .jpg 와 .jpeg 가
            # 섞여 있다(1,273장 중 123장). 2026-09-19 에 여기서 깨졌다.
            for _ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG"):
                cand = ALT_CORPORA[pre] / f"{rest}{_ext}"
                if cand.exists():
                    return cand
            return None
    return src if src.exists() else None


@route("/api/arms")
def api_arms(qs):
    """**팔끼리 맞대 눈으로 본다.** 2026-09-20 사람 규칙:
    "결과가나오면 앞으로 항상 웹툴에서 눈으로 검사하게하자".

    왜 이 화면이 필요한가: 같은 회차에서 다섯 팔을 '담음' 열만 보고 기각했다가
    게이트로 다시 재니 다섯 다 유의하게 이겼다(BAND_EXP_PLAN §22). 상자가
    **조여진 것**이었는데 숫자 한 열로는 안 보였다. 두 팔의 상자를 같은
    사진에 겹쳐 그리면 한눈에 보인다.

    판정을 **두 자로 함께** 낸다 — 담음과 게이트. 한 열만 내면 같은 실수를
    반복한다.
    """
    import importlib
    rfm = importlib.import_module("report_fail_mix")
    a = qs.get("a", [""])[0]
    b = qs.get("b", [""])[0]
    if not a:
        # 팔 목록 — _diag 아래에서 roboflow_*_s0.jsonl 을 찾는다.
        # 목록만 내면 "뭘 봐야 하는지"를 알 수 없다(2026-09-20 사람 지적).
        # arm_registry.json 이 회차·개입·판정을 적어 두고, 여기서 붙여 낸다.
        reg = {}
        rp = HERE / "arm_registry.json"
        if rp.exists():
            reg = json.loads(rp.read_text(encoding="utf-8"))
        meta = reg.get("arms", {})
        out = []
        for d in sorted((HERE / "_diag").glob("*/")):
            for f in sorted(d.glob("roboflow_*_s0.jsonl")):
                nm = f.name[len("roboflow_"):-len("_s0.jsonl")]
                m = meta.get(nm, {})
                out.append({"arm": nm, "dir": f"_diag/{d.name}",
                            "stage": m.get("stage"), "what": m.get("what", ""),
                            "verdict": m.get("verdict", "미등록"),
                            "note": m.get("note", "")})
        # 회차 순, 같은 회차면 이름 순. 사슬을 따라 읽히게 한다.
        out.sort(key=lambda x: (99 if x["stage"] is None else x["stage"],
                                x["arm"]))
        return {"arms": out, "pick": reg.get("지금_볼_것", {})}

    seeds = [int(x) for x in qs.get("seeds", ["0,1,2,3"])[0].split(",")]
    split = qs.get("split", ["dev"])[0]
    keep = None
    sp = HERE / "rf_split.json"
    if split != "all" and sp.exists():
        keep = set(json.loads(sp.read_text(encoding="utf-8"))[split])

    def load(spec):
        arm, d = spec.split("@")
        acc = {}
        for sd in seeds:
            for r in rfm.rows(HERE / d / f"roboflow_{arm}_s{sd}.jsonl"):
                if keep is not None and r["id"] not in keep:
                    continue
                if not r.get("gt"):
                    continue
                cls = rfm.classify(r)
                gate = False
                ar = float("nan")
                if r.get("det"):
                    e = rfm.pad(r["pred"])
                    g = r["gt"]
                    ga = max(1.0, (g[2]-g[0]) * (g[3]-g[1]))
                    ar = max(0.0, e[2]-e[0]) * max(0.0, e[3]-e[1]) / ga
                    gate = (cls == "통과") and ar <= 2.0
                x = acc.setdefault(r["id"], {"gt": r["gt"], "ow": r["ow"],
                                             "oh": r["oh"], "cls": [],
                                             "gate": [], "ar": [],
                                             "pred": None})
                x["cls"].append(cls); x["gate"].append(gate); x["ar"].append(ar)
                if sd == seeds[0]:
                    x["pred"] = r.get("pred")
        return acc

    A, B = load(a), load(b) if b else {}
    ids = sorted(set(A) & set(B)) if B else sorted(A)
    only = qs.get("only", ["gate_diff"])[0]

    def frac(x, k):
        v = x[k]
        return sum(1 for t in v if (t is True or t == "통과")) / max(1, len(v))

    items = []
    for i in ids:
        ga, gb = frac(A[i], "gate"), (frac(B[i], "gate") if B else 0.0)
        ca, cb = frac(A[i], "cls"), (frac(B[i], "cls") if B else 0.0)
        if only == "gate_diff" and B and abs(ga - gb) < 0.5:
            continue
        if only == "b_better" and not (B and gb - ga >= 0.5):
            continue
        if only == "a_better" and not (B and ga - gb >= 0.5):
            continue
        if only == "both_fail" and not (ca < 0.5 and (not B or cb < 0.5)):
            continue
        rr = min(416 / A[i]["ow"], 416 / A[i]["oh"])
        items.append({
            "id": i, "gt": A[i]["gt"],
            "cells": round((A[i]["gt"][3]-A[i]["gt"][1]) * rr / 16.0, 2),
            "digit": [round(v, 1) for v in rfm.digit_cell(A[i]["gt"])],
            "a": {"pred": A[i]["pred"],
                  "deploy": [round(v, 1) for v in rfm.pad(A[i]["pred"])]
                  if A[i]["pred"] else None,
                  "cont": round(100*ca), "gate": round(100*ga),
                  "ar": round(float(np.nanmedian(A[i]["ar"])), 2)},
            "b": ({"pred": B[i]["pred"],
                   "deploy": [round(v, 1) for v in rfm.pad(B[i]["pred"])]
                   if B[i]["pred"] else None,
                   "cont": round(100*cb), "gate": round(100*gb),
                   "ar": round(float(np.nanmedian(B[i]["ar"])), 2)}
                  if B else None)})
    items.sort(key=lambda t: (t["cells"], t["id"]))
    summ = {"n": len(ids),
            "a_cont": round(100*np.mean([frac(A[i], "cls") for i in ids]), 1),
            "a_gate": round(100*np.mean([frac(A[i], "gate") for i in ids]), 1)}
    if B:
        summ["b_cont"] = round(100*np.mean([frac(B[i], "cls") for i in ids]), 1)
        summ["b_gate"] = round(100*np.mean([frac(B[i], "gate") for i in ids]), 1)
    return {"items": items[:200], "shown": min(200, len(items)),
            "matched": len(items), "summary": summ}


# ── 라이브 팔 비교 — 요청 때마다 추론한다 (2026-09-21) ────────────────────
# 사람 지시: "매번 요청할때마다 새로 추론하게 하면 안되냐". 지금까지 화면은
# 전부 배치 산물을 렌더링했다(band_quads_pred.jsonl · _diag/*.jsonl). 그 방식은
# 두 번 사고를 냈다 — 라벨러 오버레이가 두 팔 뒤진 bg_s1 인 걸 아무도 몰랐고
# (2026-09-21), 화면이 죽은 파이프라인의 마지막 줄을 계속 보여 줬다(이 파일
# 머리말 71행). 라이브 추론은 **지금 고른 체크포인트가 방금 낸 상자**만 보여
# 준다. BandNet 이 0.6M 파라미터라 장당 밀리초다 — 배치할 이유가 없다.
# 모델 적재가 추론보다 느리니 캐시하고, torch 는 첫 요청에만 든다.
_LIVE_MODELS = {}
_LIVE_LOCK = threading.Lock()
_LIVE_CORPUS = {}
_LIVE_SCAN = {"key": None, "n": 0, "N": 0, "rows": [], "done": False,
              "err": None}
LIVE_CONF = 0.25        # 배포 문턱과 같은 값 — 미검출도 교환의 한쪽이다


def _live_cls(det, deploy, digit):
    """/api/arms·report_fail_mix.classify 와 같은 네 규칙 — 배포 상자 기준."""
    if not det:
        return "미검출"
    if (deploy[0] <= digit[0] and deploy[1] <= digit[1]
            and deploy[2] >= digit[2] and deploy[3] >= digit[3]):
        return "통과"
    ix = min(deploy[2], digit[2]) - max(deploy[0], digit[0])
    iy = min(deploy[3], digit[3]) - max(deploy[1], digit[1])
    return "일부만" if (ix > 0 and iy > 0) else "딴 데"


def _live_scan_run(a, b, ids, items, st):
    """코퍼스 전량을 두 모델로 라이브 추론해 실패 유형별로 묶는다.

    /bandreal 의 몫을 이쪽으로 옮겼다(2026-09-21 사람 지시: 하나로 합쳐라).
    배치 _diag 를 읽지 않는다 — 어떤 팔·시드든 그 자리에서 재고, 낡은 산물이
    화면에 뜨는 일이 원천적으로 없다. 사진 해독이 병목이라 586장에 1분 남짓
    걸린다 — (코퍼스, a, b) 키로 캐시하고 진행은 폴링으로 본다.
    """
    import torch
    import importlib
    rfm = importlib.import_module("report_fail_mix")
    from band_net import decode
    from train_band import letterbox
    try:
        got = {k: _live_model(rel) for k, rel in (("a", a), ("b", b)) if rel}
        for i in items:
            v = ids[i]
            with Image.open(v["path"]) as pil:
                img = ImageOps.exif_transpose(pil).convert("L")
            gray = np.asarray(img)
            ow, oh = img.size
            gt = v["gt"]
            digit = rfm.digit_cell(gt)
            ga = max(1.0, (gt[2]-gt[0]) * (gt[3]-gt[1]))
            row = {"id": i, "gt": gt, "digit": [round(x, 1) for x in digit],
                   "ow": ow, "oh": oh,
                   "cells": round((gt[3]-gt[1]) * min(416/ow, 416/oh) / 16.0, 2)}
            for k, rel in (("a", a), ("b", b)):
                if not rel:
                    continue
                m, c, dev = got[k]
                lb, r, dx, dy = letterbox(gray, c["size"])
                x = (torch.from_numpy(lb).float().div_(255.)
                     .unsqueeze(0).unsqueeze(0))
                with torch.no_grad(), _LIVE_LOCK:
                    o, g = m(x.to(dev))
                    bx, sc = decode(o.float(), g.float(), m.stride)
                bx = bx[0].cpu().numpy()
                sc = float(sc[0].cpu())
                if sc < LIVE_CONF:
                    row[k] = {"det": False, "score": round(sc, 4),
                              "cls": "미검출"}
                    continue
                p = [(float(bx[0])-dx)/r, (float(bx[1])-dy)/r,
                     (float(bx[2])-dx)/r, (float(bx[3])-dy)/r]
                e = rfm.pad(p)
                cov = (e[0] <= digit[0] and e[1] <= digit[1]
                       and e[2] >= digit[2] and e[3] >= digit[3])
                ar = (max(0.0, e[2]-e[0]) * max(0.0, e[3]-e[1])) / ga
                row[k] = {"det": True, "score": round(sc, 4),
                          "pred": [round(z, 1) for z in p],
                          "deploy": [round(z, 1) for z in e],
                          "contain": cov, "ar": round(ar, 2),
                          "gate": bool(cov and ar <= 2.0),
                          "cls": _live_cls(True, e, digit)}
            st["rows"].append(row)
            st["n"] += 1
        st["rows"].sort(key=lambda t: (t["cells"], t["id"]))
        st["done"] = True
    except Exception as ex:                           # noqa: BLE001
        st["err"] = str(ex)
        st["done"] = True


def _live_model(rel):
    """band_out 상대경로 -> (model, meta, dev). band_out 안의 .pt 만 연다."""
    rel = str(rel).replace("\\", "/").lstrip("./")
    p = (BAND_OUT / rel).resolve()
    if p.suffix != ".pt" or BAND_OUT.resolve() not in p.parents:
        return None
    with _LIVE_LOCK:
        if rel not in _LIVE_MODELS:
            import torch                                   # 첫 요청에만 적재
            from band_net import BandNet
            c = torch.load(p, map_location="cpu", weights_only=False)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = BandNet(width=c["width"], stride=c.get("stride", 16))
            m.load_state_dict(c["model"])
            _LIVE_MODELS[rel] = (m.to(dev).eval(), c, dev)
            if len(_LIVE_MODELS) > 8:                      # 오래된 것부터 비운다
                _LIVE_MODELS.pop(next(iter(_LIVE_MODELS)))
        return _LIVE_MODELS[rel]


def _live_corpus(name):
    """'rfdev'|'rftest'|'datumo' -> {id: {path, gt}}. gt 는 표시 좌표다."""
    if name in _LIVE_CORPUS:
        return _LIVE_CORPUS[name]
    out = {}
    if name.startswith("rf"):
        import eval_band_roboflow as ebr
        split = {"rfdev": "dev", "rftest": "test"}[name]
        keep = set(json.loads((HERE / "rf_split.json")
                              .read_text(encoding="utf-8"))[split])
        for i, (p, gt) in ebr.population().items():
            if i in keep:
                out[i] = {"path": p, "gt": gt}
    else:
        # Datumo — 사람 밴드 라벨이 있는 장만(라벨 277장). 사진 목록 정본은
        # labels.jsonl, 좌표 정본은 band_boxes.jsonl(읽기 전용).
        lab = {}
        for line in (DATUMO / "labels.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line)
                lab[j["id"]] = DATUMO / j["image"]
        for line in BAND_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            q = j.get("quad") or []
            if len(q) == 4 and lab.get(j["id"]):
                out[j["id"]] = {"path": lab[j["id"]],
                                "gt": [q[0][0], q[0][1], q[2][0], q[2][1]]}
    _LIVE_CORPUS[name] = out
    return out


def _live_pred(rel, path):
    """한 장을 한 모델로 추론. 좌표는 표시(EXIF 적용) 픽셀 — api_image 와
    같은 관례다([[frame-provenance-binding]]). cv2.imread 는 EXIF 를 무시하므로
    PIL exif_transpose 로 읽는다."""
    got = _live_model(rel)
    if got is None:
        return {"error": f"체크포인트를 못 연다: {rel}"}
    m, c, dev = got
    import torch
    from band_net import decode
    from train_band import letterbox
    try:
        with Image.open(path) as pil:
            img = ImageOps.exif_transpose(pil).convert("L")
    except OSError:
        return {"error": "이미지를 못 읽는다"}
    lb, r, dx, dy = letterbox(np.asarray(img), c["size"])
    x = torch.from_numpy(lb).float().div_(255.).unsqueeze(0).unsqueeze(0)
    with torch.no_grad(), _LIVE_LOCK:
        o, g = m(x.to(dev))
        bx, sc = decode(o.float(), g.float(), m.stride)
    bx = bx[0].cpu().numpy()
    sc = float(sc[0].cpu())
    if sc < LIVE_CONF:
        return {"det": False, "score": round(sc, 4)}
    p = [(float(bx[0])-dx)/r, (float(bx[1])-dy)/r,
         (float(bx[2])-dx)/r, (float(bx[3])-dy)/r]
    return {"det": True, "score": round(sc, 4),
            "pred": [round(v, 1) for v in p]}


@route("/api/livecmp")
def api_livecmp(qs):
    """라이브 비교 — a·b 체크포인트가 요청 때마다 직접 추론한다.

    담음·게이트·면적비는 /api/arms 와 같은 자로 함께 낸다 — 눈과 숫자를
    같은 판에서 보는 것이 이 화면의 목적이다.
    """
    import importlib
    rfm = importlib.import_module("report_fail_mix")
    a = qs.get("a", [""])[0]
    b = qs.get("b", [""])[0]
    corpus = qs.get("corpus", ["rfdev"])[0]
    if corpus not in ("rfdev", "rftest", "datumo"):
        return {"error": f"모르는 코퍼스: {corpus}"}
    if not a and not b and qs.get("list", [""])[0] != "1":
        # 체크포인트 목록 — band_out 의 최종 팔만(중간 step 은 뺀다).
        reg = json.loads((HERE / "arm_registry.json")
                         .read_text(encoding="utf-8"))
        meta = reg.get("arms", {})
        out = []
        for f in sorted((HERE / "band_out").glob("*/*.pt")):
            if "_step" in f.stem:
                continue
            arm, _, sd = f.stem.rpartition("_s")
            m = meta.get(arm, {})
            out.append({"rel": f"{f.parent.name}/{f.name}", "arm": arm,
                        "seed": int(sd) if sd.isdigit() else None,
                        "stage": m.get("stage"),
                        "what": m.get("what", ""),
                        "verdict": m.get("verdict", "미등록"),
                        "note": m.get("note", "")})
        out.sort(key=lambda x: (x["stage"] if x["stage"] is not None else 99,
                                x["arm"],
                                x["seed"] if x["seed"] is not None else -1))
        return {"ckpts": out, "pick": reg.get("지금_볼_것", {}),
                "corpora": [["rfdev", "Roboflow 개발 586"],
                            ["rftest", "Roboflow 봉인 시험 687"],
                            ["datumo", "Datumo 밴드 라벨 277"]]}
    ids = _live_corpus(corpus)
    if qs.get("scan", [""])[0] == "1":
        # 전량 스캔 — /bandreal 의 실패 목록을 라이브로 대신한다.
        if not a:
            return {"error": "스캔은 A 체크포인트가 필요하다"}
        key = (corpus, a, b)
        st = _LIVE_SCAN
        if st["key"] != key or st["err"]:
            items = sorted(i for i, v in ids.items()
                           if v["path"] and v.get("gt"))
            st.update(key=key, n=0, N=len(items), rows=[], done=False, err=None)
            threading.Thread(target=_live_scan_run,
                             args=(a, b, ids, items, st), daemon=True).start()
        if not st["done"]:
            return {"done": False, "progress": st["n"], "n_total": st["N"]}
        if st["err"]:
            return {"error": st["err"]}
        return {"done": True, "rows": st["rows"]}
    if qs.get("list", [""])[0] == "1":
        items = []
        for i, v in ids.items():
            if v["path"] is None or not v.get("gt"):
                continue
            ow, oh = _oriented_size(v["path"])
            rr = min(416 / ow, 416 / oh)
            items.append({"id": i,
                          "cells": round((v["gt"][3]-v["gt"][1]) * rr / 16.0,
                                         2)})
        items.sort(key=lambda t: (t["cells"], t["id"]))
        return {"ids": items, "n": len(items)}
    cid = qs.get("id", [""])[0]
    v = ids.get(cid)
    if v is None or v["path"] is None:
        return {"error": f"사진이 없다: {cid}"}
    ow, oh = _oriented_size(v["path"])
    res = {"id": cid, "corpus": corpus, "ow": ow, "oh": oh, "gt": v["gt"]}
    if v["gt"]:
        rr = min(416 / ow, 416 / oh)
        res["cells"] = round((v["gt"][3]-v["gt"][1]) * rr / 16.0, 2)
        res["digit"] = [round(x, 1) for x in rfm.digit_cell(v["gt"])]
    for k, rel in (("a", a), ("b", b)):
        if not rel:
            continue
        pr = _live_pred(rel, v["path"])
        ent = dict(pr)
        if v["gt"] and pr.get("det"):
            e = rfm.pad(pr["pred"])
            g = v["gt"]
            d = rfm.digit_cell(g)
            cov = (e[0] <= d[0] and e[1] <= d[1]
                   and e[2] >= d[2] and e[3] >= d[3])
            ga = max(1.0, (g[2]-g[0]) * (g[3]-g[1]))
            ar = (max(0.0, e[2]-e[0]) * max(0.0, e[3]-e[1])) / ga
            ent.update(deploy=[round(x, 1) for x in e],
                       contain=cov, ar=round(ar, 2),
                       gate=bool(cov and ar <= 2.0))
        res[k] = ent
    return res


@route("/api/inkclip")
def api_inkclip(qs):
    """잉크 자가 **잘렸다**고 판정한 장들. 상자 네 개를 다 넘긴다.

    사람이 검사하는 대상은 사진이 아니라 **자**다. 그래서 잉크 상자를
    반드시 같이 보내고, 판정이 통과인데 잘렸다고 나온 장(거짓양성 후보)도
    같이 낸다 — 자가 틀리는 자리를 숨기면 검사가 아니다.
    """
    if not INK_CLIP.exists():
        return {"error": "결과 없음 — diag_ink_clip.py --dump _diag/ink_clip.jsonl"}
    rows_ = [json.loads(l) for l in
             INK_CLIP.read_text(encoding="utf-8").splitlines() if l.strip()]
    only = qs.get("only", ["cut"])[0]
    if only == "cut":
        sel = [r for r in rows_ if r["cut"]]
    elif only == "fp":                 # 통과인데 잘렸다 -> 자가 틀렸을 후보
        sel = [r for r in rows_ if r["cut"] and r["cls"] == "통과"]
    elif only == "insane":             # 잉크가 READING 밖으로 나간 장
        sel = [r for r in rows_ if not r.get("sane", True)]
    elif only in ("일부만", "딴 데"):
        # **원인이 다를 수 있으니 섞어 놓지 않는다.** 딴 데는 정의상 다른
        # 물체를 잡은 것이라, 같이 보면 일부만의 실제 어긋남이 가려진다.
        sel = [r for r in rows_ if r["cut"] and r["cls"] == only]
    else:
        sel = rows_
    # 모자란 폭이 큰 것부터 — 애매한 것보다 명백한 것을 먼저 보여 줘야
    # 자가 맞는지 틀리는지 빨리 판단할 수 있다.
    sel.sort(key=lambda r: -max(r.get("short", {}).values() or [0]))
    return {"items": sel, "total": len(rows_),
            "counts": {"잘림": sum(1 for r in rows_ if r["cut"]),
                       "통과인데잘림": sum(1 for r in rows_ if r["cut"]
                                      and r["cls"] == "통과"),
                       "자벗어남": sum(1 for r in rows_
                                   if not r.get("sane", True))}}


@route("/api/rfqueue")
def api_rfqueue(qs):
    """Roboflow 라벨 대기열 — build_rf_label_queue.py 가 만든다.

    대기열에는 **모델 예측도 Roboflow 라벨도 담지 않는다.** 화면에 미리
    보여 주면 사람이 그것을 따라 그리게 되고, 그러면 '규약 차이'를 재려던
    측정이 '모델과의 일치도' 측정으로 바뀐다.
    """
    if not RF_QUEUE.exists():
        return {"error": "대기열 없음 — build_rf_label_queue.py 를 먼저 돌릴 것"}
    q = json.loads(RF_QUEUE.read_text(encoding="utf-8"))
    done = read_jsonl(RF_BAND_FILE)
    for it in q["items"]:
        r = done.get(it["id"]) or {}
        it["done"] = bool(r.get("quad")) or r.get("source") == "skipped"
    return {"items": q["items"], "note": q.get("note", ""),
            "done_count": sum(1 for i in q["items"] if i["done"])}


def _dc238_backup():
    """정답표 직전 상태 스냅샷 — 저장 경로마다 돌린다. rm 으로 살아진
    2026-11-16 사고의 재발 방지(그날은 브라우저 메모리가 유일한 원본이었다)."""
    import shutil
    if DC238_FILE.exists():
        shutil.copyfile(DC238_FILE, DC238_FILE.with_name("dc238_labels.bak.jsonl"))


@route("/api/dc238queue")
def api_dc238queue(qs):
    """Datacluster 238 재판 정답표 대기열 — 디렉터리에서 즉석 구성.

    rfqueue 와 달리 큐 파일이 없다: 238장 전량이 항상 대기열이다(선택의
    여지가 없는 전수 재판). 완료 판정은 dc238_labels.jsonl 의 source.
    """
    d = ALT_CORPORA["datacluster"]
    items = []
    done_rows = read_jsonl(DC238_FILE)
    for p in sorted(d.glob("*.jpg")):
        cid = f"datacluster/{p.stem}"
        r = done_rows.get(cid) or {}
        it = {"id": cid, "done": bool(r.get("source"))}
        if r.get("value") is not None:
            it["value"] = r["value"]
        if r.get("quad"):
            it["quad"] = r["quad"]
        if r.get("source") == "skipped":
            it["skipped"] = True
        if r.get("rot45"):
            it["rot45"] = True
        if r.get("rot90"):
            it["rot90"] = True
        if r.get("faint"):
            it["faint"] = True
        items.append(it)
    return {"items": items,
            "done_count": sum(1 for i in items if i["done"]),
            "note": "측정(재판) 전용 — 학습 미사용"}


_DC238_PRED_MEMO = {}


def _dc238_models():
    """PS 계보(출하후보) 검출기·리더 지연 적재 — webtool 시작을 느리게 않게."""
    if "m" not in _DC238_PRED_MEMO:
        from eval_reject_stages import load_detector, load_reader
        _DC238_PRED_MEMO["m"] = (
            load_detector(str(HERE / "band_out" / "ps_det_neg25.pt"))[0],
            load_reader(str(HERE / "reader_out" / "ps_rdr_neg" / "best.pt")))
    return _DC238_PRED_MEMO["m"]


@route("/api/dc238pred")
def api_dc238pred(qs):
    """DC238 사진 1장을 PS 계보 전 파이프라인으로 재현 — 앱 확정 규칙 그대로.
    좌표는 EXIF 지향 원본 픽셀(라벨러 캔버스와 같은 좌표계)."""
    from eval_reject_stages import CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI
    cid = qs.get("id", [""])[0]
    if not cid.startswith("datacluster/"):
        return {"error": "bad id"}
    if cid in _DC238_PRED_MEMO:
        return _DC238_PRED_MEMO[cid]
    stem = cid.split("/", 1)[1]
    src = ALT_CORPORA["datacluster"] / f"{stem}.jpg"
    from PIL import Image, ImageOps
    import numpy as np
    with Image.open(src) as im:
        g = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    det_run, read = _dc238_models()
    b, score, (r, dx, dy) = det_run(g)
    H, W = g.shape
    p = [(b[0] - dx) / r, (b[1] - dy) / r, (b[2] - dx) / r, (b[3] - dy) / r]
    frac = ((p[2] - p[0]) * (p[3] - p[1])) / (H * W)
    out = {"box": [round(v, 1) for v in p], "score": round(float(score), 3),
           "frac": round(frac, 4)}
    stage, text, conf, val = "검출게이트", "", 0.0, None
    if score >= CONF_GATE and frac >= MIN_FRAC:
        crop = g[max(0, int(p[1])):min(H, int(p[3])),
                 max(0, int(p[0])):min(W, int(p[2]))]
        text, conf = read(crop)
        stage = "판독"
        if text:
            stage = "값검증"
            if text.isdigit() and VLO <= int(text) <= VHI:
                val = int(text)
                stage = "확신도"
                if conf >= READ_CONF:
                    stage = "확정"
    out.update(stage=stage, text=text, conf=round(float(conf), 3), val=val)
    _DC238_PRED_MEMO[cid] = out
    return out


@route("/api/readercrop")
def api_readercrop(qs):
    """리더가 실제 받는 인풋(144x96 크롭)을 PNG 로 내준다(2026-10-03 사람 요청).

    상자는 band_quads_pred.jsonl(현재 검출기 예측 — 지금 atone_tg640w15)
    의 것을 그대로 쓰고, 리더 학습 규약(reader_crnn.BandCrops)대로
    grayscale → crop → resize(144, 96) 한다. 끝단 오독 장의 '리더가 본
    것'을 눈으로 보는 용도 — 7→1 치환의 근원(글리프인지 크롭인지)을
    가린다."""
    from io import BytesIO
    cid = qs.get("id", [""])[0]
    if not cid or ".." in cid or cid.startswith("/"):
        return {"error": "bad id"}
    box = _pred_band_box(cid)
    if box is None:
        return {"error": "no box"}
    src = resolve_photo(cid)
    if src is None:
        return {"error": "not found"}
    from PIL import ImageOps
    cache = CACHE / f"rc_{cid.replace('/', '__')}.png"
    CACHE.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("L")
            x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
            x1 = min(im.width, int(round(box[2])))
            y1 = min(im.height, int(round(box[3])))
            if x1 - x0 < 4 or y1 - y0 < 4:
                return {"error": "tiny box"}
            im = im.crop((x0, y0, x1, y1)).resize((144, 96))
            im.save(cache)
    return {"url": f"/cache/{cache.name}"}


_PRED_BAND_MEMO = {}


def _pred_band_box(cid):
    """band_quads_pred.jsonl 의 예측 상자(id -> [x0,y0,x1,y1]). 로드 1회."""
    if not _PRED_BAND_MEMO:
        p = HERE / "band_quads_pred.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    j = json.loads(line)
                    q = j.get("quad")
                    if q:
                        xs = [pt[0] for pt in q]
                        ys = [pt[1] for pt in q]
                        _PRED_BAND_MEMO[j["id"]] = [min(xs), min(ys),
                                                    max(xs), max(ys)]
    return _PRED_BAND_MEMO.get(cid)


@route("/api/image")
def api_image(qs):
    cid = qs.get("id", [""])[0]
    w = int(qs.get("w", ["1600"])[0])
    # id 는 하위폴더 포함 경로명(glucose_batch1/1) — .. 만 차단
    if not cid or ".." in cid or cid.startswith("/"):
        return {"error": "bad id"}
    src = resolve_photo(cid)
    if src is None:
        return {"error": "not found"}
    # 박스 좌표계는 EXIF 적용(표시) 이미지 기준 — 라벨러·검수·캐시 전부 동일 관례
    ow, oh = _oriented_size(src)
    cache = CACHE / f"{cid.replace('/', '__')}_{w}.jpg"
    # **쓰기 직전에 폴더를 확인한다.** 모듈 적재 때 한 번만 만들면, 도는
    # 중에 누가 캐시를 지웠을 때(디스크 정리 등) 이 경로가 통째로 죽고
    # 검수 화면의 모든 사진이 깨진다 — 2026-09-20 에 실제로 그랬다.
    # 캐시는 언제든 지워도 되는 물건이어야 한다.
    CACHE.mkdir(parents=True, exist_ok=True)
    # 디스크 캐시 자가치유: 예전 파이프라인(EXIF 무시 등)이 남긴 캐시는
    # 종횡비가 표시 크기와 어긋난다. 그 상태로 서빙하면 캔버스가 이미지를
    # 늘려 그려 라벨 좌표가 통째로 틀어지므로 발견 즉시 다시 만든다.
    if cache.exists():
        try:
            with Image.open(cache) as ci:
                cw, ch = ci.size
            if ch <= 0 or abs((cw / ch) - (ow / oh)) > 0.01 * (ow / oh):
                cache.unlink()
        except Exception:
            cache.unlink(missing_ok=True)
    if not cache.exists():
        try:
            with Image.open(src) as pil:
                pil.load()
                pil = ImageOps.exif_transpose(pil)
        except Exception as e:
            return {"error": f"decode fail: {e}"}
        if pil.width != ow or pil.height != oh:
            # exif_transpose 결과와 헤더 계산이 갈리면 좌표 정본이 무너진다.
            return {"error": f"orientation 불일치: transpose {pil.size} vs 헤더 {(ow, oh)}"}
        if pil.width > w:
            pil = pil.resize((w, int(round(pil.height * w / pil.width))),
                             Image.BILINEAR)
        pil.convert("RGB").save(str(cache), "JPEG", quality=88)
    return {"url": "/cache/" + cache.name, "ow": ow, "oh": oh,
            "frame": f"{cid}@{ow}x{oh}"}


# ===== 펼치기(원근 펴기) 검수 — 라벨 박스 안에서 유리 쿼드를 찾아 워프 =====

def _load_gray(cid):
    src = IMAGES / f"{cid}.jpg"
    if not src.exists():
        return None
    with Image.open(src) as pil:
        pil.load()
        pil = ImageOps.exif_transpose(pil)  # 라벨 좌표계(표시 이미지)와 정합
        return cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2GRAY)


def _order_quad(q):
    """4점을 TL,TR,BR,BL 시계순서로 재정렬 — 중심각 정렬이라 강한 기울기에서도
    사각형이 꼬이지 않는다(min/max 방식은 45° 부근에서 순서가 뒤집혀 워프가 접힘)."""
    ctr = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0])
    q = q[np.argsort(-ang)]
    s = q[:, 0] + q[:, 1]
    q = np.roll(q, -int(np.argmin(s)), axis=0)
    if q[1, 1] > q[3, 1]:
        q = q[[0, 3, 2, 1]]
    return q.astype(np.float32)


def _refine_corners(c, quad):
    """approx 쿼드의 각 모서리를 윤곽점 두 변의 직선 교점으로 정밀화.
    픽셀 스냅 오차数px가 긴 변에서 수도~십도 회전 오차로 커지는 것을 억제."""
    pts = c.reshape(-1, 2).astype(np.float32)
    out = quad.copy()
    edges = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = float(np.linalg.norm(ab))
        if L < 1e-3:
            edges.append(None)
            continue
        da = np.linalg.norm(pts - a, axis=1)
        db = np.linalg.norm(pts - b, axis=1)
        t = np.clip(((pts - a) @ ab) / (L * L), 0, 1)
        dist = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        m = (da > 0.12 * L) & (db > 0.12 * L) & (dist < 0.22 * L)
        edges.append(pts[m] if int(m.sum()) >= 8 else None)
    for i in range(4):
        e_prev, e_this = edges[(i - 1) % 4], edges[i]
        if e_prev is None or e_this is None:
            continue
        l1 = cv2.fitLine(e_prev, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        l2 = cv2.fitLine(e_this, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        v1 = np.array([l1[0], l1[1]], np.float32)
        p1 = np.array([l1[2], l1[3]], np.float32)
        v2 = np.array([l2[0], l2[1]], np.float32)
        p2 = np.array([l2[2], l2[3]], np.float32)
        A = np.array([v1, -v2]).T
        if abs(float(np.linalg.det(A))) < 1e-4:
            continue
        tt = np.linalg.solve(A, p1 - p2)
        inter = p1 + v1 * tt[0]
        if np.linalg.norm(inter - quad[i]) < 0.3 * float(
                np.linalg.norm(quad[(i + 1) % 4] - quad[(i - 1) % 4])):
            out[i] = inter
    return out


def _find_glass_quad(g, box):
    """박스 내부에서 LCD 유리 사각형 탐색 → 원본 좌표 TL,TR,BR,BL. 실패 시 None.
    반사광으로 마스크가 갈라지는 걸 대비해 close 커널을 단계별로 시험."""
    H, W = g.shape
    x0, y0, x1, y1 = box
    mx = int((x1 - x0) * 0.06) + 2
    my = int((y1 - y0) * 0.06) + 2
    cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
    cx1, cy1 = min(W, x1 + mx), min(H, y1 + my)
    if cx1 - cx0 < 24 or cy1 - cy0 < 24:
        return None
    crop = g[cy0:cy1, cx0:cx1]
    scale = 800.0 / max(crop.shape)
    es = min(1.0, scale)  # 실제 적용 배율(scale≥1이면 리사이즈 안 함)
    cs = (cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
          if scale < 1.0 else crop)
    blur = cv2.GaussianBlur(cs, (5, 5), 0)
    _, mpos = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    area_s = float(cs.shape[0] * cs.shape[1])
    ch, cw = cs.shape
    best, best_score = None, 0.0
    for ksz in (9, 17, 29):  # 클수록 반사광 갈라짐을 메운다
        for m in (mpos, cv2.bitwise_not(mpos)):  # 양극성 모두 시험(반전형 화면)
            m2 = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                                  np.ones((ksz, ksz), np.uint8))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m2, 8)
            for k in range(1, n):
                x, y, w, h, a = stats[k]
                if a < area_s * 0.15 or a > area_s * 0.98:
                    continue
                ccx, ccy = x + w / 2.0, y + h / 2.0
                if not (cw * 0.15 < ccx < cw * 0.85 and ch * 0.15 < ccy < ch * 0.85):
                    continue
                fill = a / float(w * h)
                if fill < 0.55:
                    continue
                score = a * fill
                if score > best_score:
                    best_score = score
                    best = (lab == k).astype(np.uint8)
    if best is None:
        return None
    cnts, _ = cv2.findContours(best, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    # box_area 도 작업스케일로 환산 — 원본 좌표계와 섞으면 정상 쿼드가 전부 기각됨
    box_area = float((x1 - x0) * (y1 - y0)) * es * es
    for eps in (0.02, 0.035, 0.05, 0.07):
        ap = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True)
        if len(ap) != 4 or not cv2.isContourConvex(ap):
            continue
        qa = float(cv2.contourArea(ap))
        if qa < box_area * 0.35 or qa > box_area * 1.5:
            continue
        quad = ap.reshape(4, 2).astype(np.float32)
        quad = _refine_corners(c, quad)
        quad = quad / es
        quad[:, 0] += cx0
        quad[:, 1] += cy0
        return _order_quad(quad)
    return None


def _warp_quad(g, quad, max_side=640):
    tl, tr, br, bl = quad
    w = max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))
    h = max(float(np.linalg.norm(tr - br)), float(np.linalg.norm(tl - bl)))
    s = min(1.0, max_side / max(w, h, 1.0))
    Wc = max(32, int(round(w * s)))
    Hc = max(32, int(round(h * s)))
    M = cv2.getPerspectiveTransform(
        quad.astype(np.float32),
        np.array([[0, 0], [Wc - 1, 0], [Wc - 1, Hc - 1], [0, Hc - 1]],
                 dtype=np.float32))
    return cv2.warpPerspective(g, M, (Wc, Hc))


def _auto_upright(img):
    """펼친 rect를 0/90/180/270 중 가장 '바로 선' 방향으로 회전.
    판정 근거(7세그 관례): 숫자는 세로로 길고 한 행에 나란히 늘어서고,
    큰 숫자 줄은 작은 시간 줄보다 위에 있다. 0↔180·90↔270 중 형상만으로
    안 갈리는 건 큰-작은 줄 위치 선호로 대부분 결정, 나머지는 사람/판독기 몫."""
    best, best_k, best_score = img, 0, -1e9
    for k in (0, 90, 180, 270):
        r = img if k == 0 else np.rot90(img, k // 90).copy()
        s = 400.0 / max(r.shape)
        rs = (cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
              if s < 1.0 else r)
        _, mb = cv2.threshold(rs, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if mb.mean() > 127:  # 잉크 = 면적 작은 쪽
            mb = cv2.bitwise_not(mb)
        n, lab, stats, cen = cv2.connectedComponentsWithStats(mb, 8)
        H, W = rs.shape
        tall, big_y, small_y = [], [], []
        for k2 in range(1, n):
            x, y, w, h, a = stats[k2]
            if a < H * W * 0.004 or h < H * 0.10:
                continue
            ar = h / max(w, 1.0)
            if 1.05 <= ar <= 4.5:
                tall.append(cen[k2])
                (big_y if a >= H * W * 0.015 else small_y).append(cen[k2][1])
        row_bonus = 0.0
        if len(tall) >= 2:
            yy = [p[1] for p in tall]
            xx = [p[0] for p in tall]
            row_bonus = (np.std(xx) - np.std(yy)) / max(H, 1)
        prior = 0
        if big_y and small_y:
            prior = 1 if (np.mean(big_y) < np.mean(small_y)) else -1
        score = len(tall) + 2.0 * row_bonus + 0.7 * prior
        if score > best_score:
            best, best_k, best_score = r, k, score
    return np.ascontiguousarray(best), best_k


@route("/api/rect")
def api_rect(qs):
    cid = qs.get("id", [""])[0]
    if ".." in cid or cid.startswith("/"):
        return {"error": "bad id"}
    mode = qs.get("mode", ["lcd"])[0]
    src_file = BAND_FILE if mode == "band" else LCD_FILE
    stored = read_jsonl(src_file).get(cid)
    chosen = stored.get("upright") if stored else None
    qparam = qs.get("q", [None])[0]
    if qparam:  # 저장 전 편집 중인 박스로 바로 검수
        v = [float(t) for t in qparam.split(",")]
        x0, y0, x1, y1 = v
    elif stored and stored.get("quad"):
        q = np.array(stored["quad"], dtype=np.float64)
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
    else:
        return {"error": "라벨 없는 장 — 박스를 그린 뒤 E(또는 Space로 저장)"}
    g = _load_gray(cid)
    if g is None:
        return {"error": "이미지 없음"}
    H, W = g.shape
    oob = x0 < 0 or y0 < 0 or x1 > W - 1 or y1 > H - 1
    bx0, by0 = int(max(0, x0)), int(max(0, y0))
    bx1, by1 = int(min(W - 1, x1)), int(min(H - 1, y1))
    if bx1 - bx0 < 16 or by1 - by0 < 16:
        return {"error": "박스가 이미지 밖 — 라벨 좌표 파손"}
    # 왼쪽: 현재 방식(박스 스트레치 2:1) / 오른쪽: 유리 쿼드 펼치기
    now = cv2.resize(g[by0:by1, bx0:bx1], (480, 240),
                     interpolation=cv2.INTER_AREA)
    quad = _find_glass_quad(g, (bx0, by0, bx1, by1))
    quad_ok = quad is not None
    auto_k = 0
    if quad_ok:
        unw = _warp_quad(g, quad, max_side=640)
        _, auto_k = _auto_upright(unw)
        # 상하 부호(0↔180·90↔270)는 형상만으론 기기마다 틀려 자동 단정 불가(실측)
        # → 검수용으로 4방향을 나란히 제시하고 사람이 고른다
        cells = []
        for kk in range(4):
            r = np.ascontiguousarray(unw if kk == 0 else np.rot90(unw, kk))
            sc = 230.0 / r.shape[0]
            cell = cv2.resize(r, (max(1, int(r.shape[1] * sc)), 230),
                              interpolation=cv2.INTER_AREA)
            cv2.putText(cell, f"{kk * 90}", (6, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2,
                        cv2.LINE_AA)
            cells.append(cell)
        wl = max(cells[0].shape[1], cells[2].shape[1])
        wr = max(cells[1].shape[1], cells[3].shape[1])
        grid = np.full((466, wl + wr + 6, 3), 40, np.uint8)
        pos = []
        for idx, cell in enumerate(cells):
            rr, cc = divmod(idx, 2)
            x = 0 if cc == 0 else wl + 6
            y = rr * 236
            pos.append((x, y))
            grid[y:y + 230, x:x + cell.shape[1]] = \
                cv2.cvtColor(cell, cv2.COLOR_GRAY2BGR)
        if chosen is not None:
            ci = int(chosen) // 90
            cx, cy = pos[ci]
            cv2.rectangle(grid, (cx - 2, cy - 2),
                          (cx + cells[ci].shape[1] + 2, cy + 232),
                          (90, 255, 130), 5)
    else:
        unw = _warp_quad(g, np.array([[bx0, by0], [bx1, by0],
                                      [bx1, by1], [bx0, by1]], np.float32))
        grid = cv2.cvtColor(unw, cv2.COLOR_GRAY2BGR)

    # 좌측 상: 원본 박스 크롭(종횡비 유지) + 검출 쿼드 오버레이 — 신뢰 가능한 기준면
    src = g[by0:by1, bx0:bx1]
    sh, sw = src.shape
    sc = min(480.0 / sw, 240.0 / sh)
    sr = cv2.resize(src, (max(1, int(sw * sc)), max(1, int(sh * sc))),
                    interpolation=cv2.INTER_AREA)
    srcp = np.full((240, 480), 40, np.uint8)
    oxp, oyp = (480 - sr.shape[1]) // 2, (240 - sr.shape[0]) // 2
    srcp[oyp:oyp + sr.shape[0], oxp:oxp + sr.shape[1]] = sr
    srcp = cv2.cvtColor(srcp, cv2.COLOR_GRAY2BGR)
    if quad_ok:
        pts = (quad - np.array([bx0, by0], np.float32)) * sc
        pts = pts.astype(np.int32) + np.array([oxp, oyp], np.int32)
        cv2.polylines(srcp, [pts], True, (90, 255, 130), 2)
    if stored and stored.get("quad"):  # 저장 라벨 청색선 — 그린 박스와 즉시 비교
        sq = np.array(stored["quad"], np.float32)
        spts = ((sq - np.array([bx0, by0], np.float32)) * sc).astype(np.int32)
        spts += np.array([oxp, oyp], np.int32)
        cv2.polylines(srcp, [spts], True, (255, 170, 60), 2)
    cv2.putText(srcp, "SRC: label box (no warp) + quad", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 200, 255), 1, cv2.LINE_AA)
    # 좌측 하: 현재 방식(2:1 스트레치)
    nowp = cv2.cvtColor(now, cv2.COLOR_GRAY2BGR)
    cv2.putText(nowp, "NOW: stretch 2:1", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 200, 255), 1, cv2.LINE_AA)
    left = np.full((488, 480, 3), 22, np.uint8)
    left[0:240] = srcp
    left[248:488] = nowp
    tw = max(660, 480 + 12 + grid.shape[1])
    th = 30 + max(488, grid.shape[0])
    strip = np.full((th, tw, 3), 22, np.uint8)
    strip[30:30 + 488, 6:486] = left
    strip[30:30 + grid.shape[0], 492:492 + grid.shape[1]] = grid
    cap = "UNWARP 4-way (auto %ddeg)" % auto_k if quad_ok \
        else "QUAD FAIL -> box aspect"
    if chosen is not None:
        cap += "  chosen %ddeg" % chosen
    if oob:
        cap += "  + BOX OVERFLOW!"
    cv2.putText(strip, cap, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (90, 200, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"img": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
            "quad_ok": quad_ok, "oob": oob, "upright_k": auto_k,
            "chosen": chosen,
            "quad": quad.tolist() if quad_ok else None}


def _verify_frame(cid, quad, body):
    """​저장 요청의 좌표계를 서버가 검증한다.

    라벨 좌표는 '표시(EXIF 적용) 이미지의 원본 픽셀'이 정본이다. 클라이언트가
    그때 실제로 그렸던 프레임 크기(ow/oh)를 함께 보내게 하고, 서버가 파일에서
    직접 재는 크기와 대조한다. 어긋나면 저장하지 않는다 — 브라우저에 난은 JS 가
    살아 있어도 파일은 오염되지 않는다(2026-09-02 사고: 프레임이 한 장
    밀려 이전 장 크기로 저장되어 3건이 파손됐다).

    반환: (에러문자열 또는 None, ow, oh)
    """
    src = resolve_photo(cid)
    if src is None:
        return f"원본 이미지 없음: {cid}", 0, 0
    try:
        ow, oh = _oriented_size(src)
    except Exception as e:
        return f"크기 판독 실패: {e}", 0, 0
    cow, coh = body.get("ow"), body.get("oh")
    if not isinstance(cow, (int, float)) or not isinstance(coh, (int, float)):
        return ("좌표계 정보(ow/oh) 없이 저장 요청 — 낡은 탭이다. "
                "Ctrl+Shift+R 로 새로고침할 것", ow, oh)
    if abs(cow - ow) > FRAME_TOL or abs(coh - oh) > FRAME_TOL:
        return (f"좌표계 불일치 — 브라우저는 {cow:.0f}x{coh:.0f} 프레임으로 그렸는데 "
                f"{cid} 의 실제 표시 크기는 {ow}x{oh} 다. 저장 거부(이 상태로 "
                f"저장하면 박스가 {ow / max(cow, 1):.3f}배 어긋난다). "
                "Ctrl+Shift+R 후 다시 그릴 것", ow, oh)
    xs = [float(pt[0]) for pt in quad]
    ys = [float(pt[1]) for pt in quad]
    if min(xs) < -BOUNDS_TOL or min(ys) < -BOUNDS_TOL or \
       max(xs) > ow + BOUNDS_TOL or max(ys) > oh + BOUNDS_TOL:
        return (f"박스가 이미지 밖 — x {min(xs):.0f}~{max(xs):.0f}, "
                f"y {min(ys):.0f}~{max(ys):.0f} vs {ow}x{oh}", ow, oh)
    if max(xs) - min(xs) < 8 or max(ys) - min(ys) < 8:
        return "박스가 너무 작다(8px 미만) — 오조작으로 보고 거부", ow, oh
    return None, ow, oh


def _build_stamp():
    """webtool.html 의 지문. 브라우저가 난은 JS 를 돌리고 있는지 UI 가
    스스로 알아채게 하는 값 — '고쳤는데 왜 그대로냐'의 절반은 이것이었다."""
    try:
        st = HTML.stat()
        h = hashlib.sha1(HTML.read_bytes()).hexdigest()[:8]
        return {"sha": h, "mtime": int(st.st_mtime), "bytes": st.st_size}
    except OSError:
        return {"sha": "?", "mtime": 0, "bytes": 0}


@route("/api/build")
def api_build(qs):
    return _build_stamp()


# ── 실험 회차(작업대 '실험 회차' 탭, 2026-11-28) ──────────────────────────
# 사람이 "매회차 실험의 목적과 결과를 프론트엔드에서 조회하고 싶다"고 했다.
# 새 페이지가 아니라 작업대 탭으로 넣었다(사람 지시: 기존 프론트엔드를 재활용).
# **읽기 전용** — 보고서의 `## N차 — ` 절과 칸반 카드(Goal·Handoff)를 글자
# 그대로 보여 준다. 숫자를 다시 계산하지 않는다: 판정 문구는 제목·본문·
# handoff 에서 찾은 글자고, 없으면 '판정 없음'이다. 회차 절 형식은 시기마다
# 달라서(지시/Codex 판정/첫 문단) 목적은 첫 문단 글자 그대로다.
REPO = HERE.parent.parent
ROUND_REPORT = REPO / "docs" / "reports" / "budget-comparison-20261123.md"
ROUND_KANBAN = REPO / "docs" / "kanban"
_ROUND_HEAD = re.compile(r"^## (\d+)차 — (.*)$")
_ROUND_DATE = re.compile(r"(20\d\d-\d\d(?:-\d\d)?)")
_ROUND_CARD = re.compile(r"(\d+)차 결과")
_ROUND_DIAG = re.compile(r"_diag/([A-Za-z0-9_\-]+)")
# 제목·handoff 의 판정 문구 — 통과·미달 수가 있는 것부터. 셋째는 미달 수만 있다.
_ROUND_VERDICT = (
    re.compile(r"판정 조건 (\d+)개 중 (\d+)개 통과·(\d+)개 미달"),
    re.compile(r"조건 (\d+)개 중 (\d+)개 통과·(\d+)개 미달"),
    re.compile(r"조건 (\d+)개 중 (\d+)개 미달(?!\d)"),
)


def _round_plain(s):
    """마크다운 강조·코드표만 걷어낸 한 줄 글자(표시용). 내용은 바꾸지 않는다."""
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s).replace("`", "")
    return re.sub(r"\s+", " ", s).strip()


def _round_drop_parens(s):
    """괄호 날개(날짜·판정 메모)를 떼어 제목의 '주제'만 남긴다. 한 겹까지만 겹친다.
    마지막 ': ' 뒤가 판정 문구(통과·미달 수)면 그날개도 떼고, 공백은 한 칸으로 모은다."""
    out, depth = [], 0
    for ch in s:
        if ch == "(":
            depth += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            continue
        if not depth:
            out.append(ch)
    topic = re.sub(r"\s+", " ", "".join(out)).strip(" —-:")
    head, sep, tail = topic.rpartition(": ")
    if sep and re.search(r"판정|통과|미달", tail):
        topic = head
    return topic.strip(" —-:")


def _round_heads(lines):
    out, cur = [], None
    for i, l in enumerate(lines):
        m = _ROUND_HEAD.match(l)
        if m:
            if cur:
                cur["end"] = i
            cur = dict(n=int(m.group(1)), start=i, title=m.group(2).strip())
            out.append(cur)
    if cur:
        cur["end"] = len(lines)
    return out


def _round_section(text, name):
    """카드의 `## name` 절 본문(다음 `## ` 까지). 없으면 빈 문자열. 칸반 표식 주석
    (`<!-- kanban:goal:begin -->` 류)은 사람이 읽는 글이 아니라 걷어낸다."""
    m = re.search(r"^## " + name + r"[ \t]*\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return re.sub(r"<!--.*?-->", "", m.group(1)).strip() if m else ""


def _round_cards():
    """칸반 카드(진행·완료)에서 회차 번호 → 카드. Handoff·Result 에 'N차 결과'가
    있는 카드만 이어 준다 — 회차 번호가 없는 옛 카드는 보고서만 보인다."""
    out = {}
    for sub in ("cards", "done"):
        d = ROUND_KANBAN / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.md")):
            try:
                t = p.read_text(encoding="utf-8")
            except OSError:
                continue
            fm = {}
            if t.startswith("---"):
                for l in t.split("\n")[1:]:
                    if l.strip() == "---":
                        break
                    m = re.match(r"^([A-Za-z_]+):\s*(.*)$", l)
                    if m:
                        fm[m.group(1)] = m.group(2).strip()
            hand, res = _round_section(t, "Handoff"), _round_section(t, "Result")
            nums = {int(x) for x in _ROUND_CARD.findall(hand + "\n" + res)}
            if not nums:
                continue
            card = dict(title=fm.get("title", p.stem), status=fm.get("status", "?"),
                        claimed_by=fm.get("claimed_by", ""), where=sub, path=str(p),
                        goal=_round_section(t, "Goal"), handoff=hand, result=res)
            for n in sorted(nums):
                out.setdefault(n, card)
    return out


def _round_verdict_lines(body):
    """본문의 판정 문구 후보 — 글자 그대로(표시용으로 강조·머리 기호만 걷는다). 숫자를 세지 않는다.
    ① 판정 소제목 중 결과 단어(미충족·충족·기각·채택·insufficient)가 들어 있는 것 ② 첫 문단(지시) 뒤의 '판정:' 로 시작하는
    줄 ③ '채택하지 않는다·기각' 줄. '판정 아님'·'판정문'·'유효 판정' 같은 소제목과 지시의 근거('Codex … 판정("…")')는 뺀다."""
    skip = next((i for i, l in enumerate(body) if not l.strip()), len(body))    # 첫 문단(지시)까지는 결과가 아니다
    head, line, adopt = [], [], []
    for i, l in enumerate(body):
        s = l.strip()
        if not s or s.startswith("|") or s.startswith("```"):
            continue
        if re.match(r"^#{2,4} ", s):
            h = _round_plain(s.lstrip("# "))
            if (re.match(r"^[\d.]*\s*판정\b", h) and re.search(r"미충족|충족|통과|기각|채택|insufficient|보류", h)
                    and not re.search(r"아님|미검증|판정문", h)):
                head.append(h[:90])
            continue
        t = re.sub(r"^([①-⑩]|\(\d\)|\d+\.)\s*", "", _round_plain(re.sub(r"^[-*]\s+", "", s)))
        instruct = i < skip or re.match(r"(지시|Codex)", t)          # 지시 문단·'Codex …' 줄 = 이 회차 결과가 아니다
        if not instruct and re.match(r"^판정\s*(?:조건\s*)?(?:[:：(]|미충족|충족)", t) \
                and re.search(r"미충족|충족|통과|미달|실패|기각|채택|보류|insufficient", t) \
                and not re.match(r"^판정\(Codex [\d:]+[^)]*\)\s*$", t):
            line.append(t[:90])
        if not instruct and re.search(r"(채택|기각)하지 않|미채택|채택 보류|채택 유보", t):
            adopt.append(t[:90])
    return (head + line + adopt)[:3]


def _round_state(v):
    """표시색만 가른다 — 조건 수가 있으면 미달 0 이면 통과, 아니면 미충족. 문구만 있으면 부정 문구(미충족·실패·
    기각·채택하지 않음·insufficient)일 때만 '미충족'으로 세고, 그 밖은 '판정 없음'(집계하지 않는다)."""
    if v["total"]:
        return "pass" if v["failed"] == 0 else "fail"
    if re.search(r"미충족|실패|미달|기각|채택하지|insufficient|보류", v["text"]):
        return "fail"
    return "none"


def _round_verdict(title, body, card):
    """제목 → 소제목/본문 문구 → handoff/본문의 통과·미달 수 순으로 찾는다. 못 찾으면 '판정 없음'."""
    for i, rx in enumerate(_ROUND_VERDICT):
        m = rx.search(title)
        if m:
            g = [int(x) for x in m.groups()]
            if i == 2:                                   # 미달 수만 있다 — 통과는 나머지
                total, b, a = g[0], g[1], g[0] - g[1]
            else:
                total, a, b = g
            return dict(total=total, passed=a, failed=b, text=f"{a}통과·{b}미달", src="제목")
    m = re.search(r"판정 (?:조건 )?(미충족|충족)", title)
    if m:
        return dict(total=None, passed=None, failed=None, text=m.group(1), src="제목")
    text = (card["handoff"] if card else "") + "\n" + "\n".join(body)
    for i, rx in enumerate(_ROUND_VERDICT):
        m = rx.search(text)
        if m:
            g = [int(x) for x in m.groups()]
            if i == 2:
                total, b, a = g[0], g[1], g[0] - g[1]
            else:
                total, a, b = g
            return dict(total=total, passed=a, failed=b, text=f"{a}통과·{b}미달", src="handoff/본문")
    for t in _round_verdict_lines(body):
        return dict(total=None, passed=None, failed=None, text=t[:90], src="본문 문구")
    return dict(total=None, passed=None, failed=None, text="판정 없음", src=None)


def _round_purpose(body):
    """절의 첫 문단들 — '지시'/'Codex' 로 시작하는 것이 앞쪽에 있으면 그것, 아니면 첫 문단."""
    paras, cur = [], []
    for l in body[:40]:
        if not l.strip() or l.startswith("#") or l.startswith("|") or l.startswith("```"):
            if cur:
                paras.append(" ".join(cur))
            cur = []
            continue
        cur.append(l.strip())
    if cur:
        paras.append(" ".join(cur))
    if not paras:
        return ""
    pick = next((p for p in paras[:6] if re.match(r"(지시|Codex)", _round_plain(p))), paras[0])
    return _round_plain(pick)


# 사람 지시(2026-11-28): "목적은 간단하게 표시해도 된다. 내가 진짜 보고 싶은 건 자세한 결론과 그 결론의 근거가 되는
# 실험 결과다. 숫자가 아닌 사진 — 이 사진의 어떤 점을 제대로 인식 못해서 기각이다. 글은 많을수록 오히려 안 읽어".
# 절 머리에 `**목적**`·`**결론**`·`**근거 사진**` 표식이 있는 회차(71차~)는 그것을 먼저 주고, 없는 옛 회차는
# 절이 가리키는 정본 폴더의 판(panels/) 을 찾아 준다. 숫자는 다시 세지 않고 글자 그대로다.
_ROUND_KIND_KO = dict(neg_blank="음성이 빈 판독으로 바뀐 장면", neg_recovered="음성 확정이 해소된 장면",
                      neg_new="새로 확정된 음성", loss_real="실촬에서 정답을 잃은 장면",
                      gain="정답으로 바뀐 장면", loss="오답으로 바뀐 장면", new_wrong="새로 확정된 오답",
                      new_wrong_labeled="새로 확정된 오답(라벨 있는 장면)", dc238_lost_correct="DC238 에서 정답을 잃은 장면",
                      control="대조 장면")
_ROUND_IMG_CACHE = {}                                   # (경로, 수정 시각, 폭) → JPEG 바이트


def _round_lead(body):
    """절의 `**목적**` 문단(한 줄)과 `**결론**` 문단(이어지는 번호 줄까지)을 글자 그대로. 표식이 없으면 빈 문자열."""
    def block(name, multi):
        for i, l in enumerate(body):
            if l.strip().startswith(f"**{name}**"):
                out = [body[i].strip()]
                for q in body[i + 1:]:
                    s = q.strip()
                    if s.startswith("**") or re.match(r"^#{1,6} ", s) or s.startswith("|") or s.startswith("```"):
                        break
                    if not s:
                        if not multi:
                            break
                        out.append("")
                        continue
                    if multi and not re.match(r"\d+\.\s", s):
                        break
                    out.append(s)
                return "\n".join(out).strip()
        return ""
    return dict(purpose=block("목적", False), conclusion=block("결론", True))


_ROUND_PANEL_SUBS = ("eval/panels", "panels", "eval/queue", "queue")     # 판 폴더 이름 — 시기마다 다르다(44차~ panels, 앞은 queue)


def _round_diag_owners(lines):
    """_diag 폴더 이름 → 그 폴더를 **처음** 언급한 회차 번호. 어떤 회차의 산출인지 가르는 데 쓴다 —
    남의 회차 판을 이 회차의 근거로 보이지 않게 한다."""
    own = {}
    for h in _round_heads(lines):
        for name in _ROUND_DIAG.findall("\n".join(lines[h["start"] + 1:h["end"]])):
            own.setdefault(name, h["n"])
    return own


def _round_photos(n, body, own):
    """근거 사진(최대 6장) — ① 절의 `**근거 사진**` 밑 `- `file.png` — 캡션` 줄(폴더는 머리글의 `assets_dev/train/_diag/…/`)
    ② 없으면 이 회차 절이 언급한 _diag 폴더 가운데 **이 회차가 처음 언급한 것**이나 이름에 회차 번호가 든 것의
    판 폴더(eval/panels·panels·eval/queue·queue). 캡션은 매니페스트의 kind, 없으면 파일 이름. img 는 줄인 본문(/roundimg),
    full 은 원본(/img)이다. 파일이 없는 줄은 뺀다."""
    rows, base, pairs = [], "", []
    for i, l in enumerate(body):
        if l.strip().startswith("**근거 사진**"):
            m = re.search(r"`assets_dev/train/(_diag/[A-Za-z0-9_\-/]+)/`", l)
            base = m.group(1) if m else ""
            for q in body[i + 1:]:
                t = q.strip()
                if not t:
                    continue
                pm = re.match(r"^- `([^`/\\]+\.png)` — (.+)$", t)
                if not pm:
                    break
                pairs.append((pm.group(1), pm.group(2)))
            break
    if base and pairs:
        for f, cap in pairs[:6]:
            rel = f"{base}/{f}"
            if not (HERE / rel).is_file():
                continue
            fr = rel[:-len("_crops.png")] + "_frame.png"
            native = f.endswith("_crops.png") and (HERE / fr).is_file()
            rows.append(dict(file=f, caption=cap, img=f"/roundimg?f={quote(rel, safe='/')}&w=720",
                             full=f"/img/{quote(fr if native else rel, safe='/')}", native=native))
        return dict(rows=rows, src="보고서 절")
    # 옛 회차 — 이 회차의 산출인 폴더의 판. 이 회차가 처음 언급한 폴더를 먼저, 그다음 이름에 회차 번호가 든 폴더.
    # 연기·실패·무효 실행 폴더(smoke·failed·invalid·_run)는 정본이 아니라 뺀다.
    ms = []
    for x in _ROUND_DIAG.findall("\n".join(body)):
        if x not in ms:
            ms.append(x)
    num = re.compile(r"(?<!\d)%d(?!\d)" % n)
    names = sorted((x for x in ms if own.get(x) == n or num.search(x)), key=lambda x: (own.get(x) != n, ms.index(x)))
    for name in names:
        if re.search(r"smoke|failed|invalid|_run", name):
            continue
        for sub in _ROUND_PANEL_SUBS:
            d = HERE / "_diag" / name / sub
            if not d.is_dir():
                continue
            man = {}
            for mj in ("manifest_public.json", "manifest.json"):
                if (d / mj).is_file():
                    try:
                        j = json.loads((d / mj).read_text(encoding="utf-8"))
                        man = {r.get("png"): r for r in (j.get("rows") or []) if isinstance(r, dict) and r.get("png")}
                    except (OSError, ValueError):
                        man = {}
                    break
            for p in sorted(d.glob("*.png"))[:6]:
                kind = str((man.get(p.name) or {}).get("kind", ""))
                rel = f"_diag/{name}/{sub}/{p.name}"
                rows.append(dict(file=p.name, caption=_ROUND_KIND_KO.get(kind, kind or p.stem),
                                 img=f"/roundimg?f={quote(rel, safe='/')}&w=1400", full=f"/img/{quote(rel, safe='/')}", native=False))
            if rows:
                return dict(rows=rows, src=f"_diag/{name}/{sub}")
    return dict(rows=[], src=None)


def _round_img(qs):
    """회차 탭 근거 사진 — _diag 안의 PNG 를 화면 폭(w, 최대 2400)으로 줄인 JPEG. 원본은 /img/ 으로 직접 연다.
    _diag 밖과 .png 가 아닌 것은 내주지 않는다."""
    f = unquote(qs.get("f", [""])[0]).replace("\\", "/")
    w_ = qs.get("w", ["1400"])[0]
    w = min(2400, max(200, int(w_) if w_.isdigit() else 1400))
    p = (HERE / f).resolve()
    ok = f.startswith("_diag/") and ".." not in f and f.lower().endswith(".png")
    try:
        p.relative_to((HERE / "_diag").resolve())
    except ValueError:
        ok = False
    if not ok or not p.is_file():
        return None
    key = (str(p), p.stat().st_mtime_ns, w)
    if key not in _ROUND_IMG_CACHE:
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.width > w:
                im = im.resize((w, max(1, round(im.height * w / im.width))), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=88)
        _ROUND_IMG_CACHE[key] = buf.getvalue()
        if len(_ROUND_IMG_CACHE) > 60:
            _ROUND_IMG_CACHE.pop(next(iter(_ROUND_IMG_CACHE)))
    return _ROUND_IMG_CACHE[key]


def _round_index():
    """보고서 회차 절 전부의 목록(본문 없음 — 상세는 /api/round)."""
    lines = ROUND_REPORT.read_text(encoding="utf-8").split("\n")
    cards = _round_cards()
    rounds = []
    for h in _round_heads(lines):
        body = lines[h["start"] + 1:h["end"]]
        v = _round_verdict(h["title"], body, cards.get(h["n"]))
        v["state"] = _round_state(v)
        diag = []
        for name in _ROUND_DIAG.findall("\n".join(body[:60])):
            if name not in diag:
                diag.append(name)
        m = _ROUND_DATE.search(h["title"])
        rounds.append(dict(
            n=h["n"], line=h["start"] + 1, n_lines=h["end"] - h["start"], title=_round_plain(h["title"]),
            topic=_round_drop_parens(h["title"]), date=(m.group(1) if m else ""), verdict=v,
            purpose=_round_purpose(body), diag=diag[:4],
            subsections=[_round_plain(l.lstrip("# ")) for l in body if re.match(r"^### ", l)][:14],
            card=({k: cards[h["n"]][k] for k in ("title", "status", "claimed_by", "where", "path")} if h["n"] in cards else None)))
    rounds.sort(key=lambda r: r["n"])
    return rounds


@route("/api/rounds")
def api_rounds(qs):
    if not ROUND_REPORT.exists():
        return {"error": f"보고서가 없다: {ROUND_REPORT}"}
    rounds = _round_index()
    return dict(report=str(ROUND_REPORT), rounds=rounds,
                counts=dict(n=len(rounds), passed=sum(r["verdict"]["state"] == "pass" for r in rounds),
                            failed=sum(r["verdict"]["state"] == "fail" for r in rounds),
                            none=sum(r["verdict"]["state"] == "none" for r in rounds),
                            with_card=sum(1 for r in rounds if r["card"]),
                            note="통과·미달 수는 제목/handoff/본문의 문구에서 찾은 글자 그대로다. 수가 없는 회차는 본문의 판정 문구를 보이고, "
                                 "부정 문구(미충족·실패·기각·채택하지 않음)만 '미충족'으로 센다 — 나머지는 판정 없음(진단)이다."))


@route("/api/round")
def api_round(qs):
    """한 회차의 상세 — 먼저 볼 것(lead: 절의 목적·결론 문단, photos: 근거 사진)과 보고서 절 원문(마크다운 그대로)·
    카드(Goal·Handoff·Result) 원문."""
    try:
        n = int(qs.get("n", ["0"])[0])
    except ValueError:
        return {"error": "n 은 정수"}
    if not ROUND_REPORT.exists():
        return {"error": f"보고서가 없다: {ROUND_REPORT}"}
    lines = ROUND_REPORT.read_text(encoding="utf-8").split("\n")
    h = next((x for x in _round_heads(lines) if x["n"] == n), None)
    if h is None:
        return {"error": f"{n}차 절이 없다"}
    rounds = {r["n"]: r for r in _round_index()}
    card = _round_cards().get(n)
    body = lines[h["start"] + 1:h["end"]]
    return dict(round=rounds[n], body="\n".join(lines[h["start"]:h["end"]]),
                lead=_round_lead(body), photos=_round_photos(n, body, _round_diag_owners(lines)),
                card=({k: card[k] for k in ("title", "status", "claimed_by", "where", "path", "goal", "handoff", "result")} if card else None))


@route("/api/selftest")
def api_selftest(qs):
    """좌표 파이프라인 전수 점검 — 저장된 라벨 전부를 원본 파일과 대조한다.
    라벨러에서 버튼 한 번으로 부르는 것이 목적이라 무거운 디코드는 하지 않고
    헤더만 읽는다."""
    report = {"build": _build_stamp(), "modes": {}}
    for mode, path in (("band", BAND_FILE), ("lcd", LCD_FILE)):
        rows = read_jsonl(path)
        checked = ok = skipped = legacy = 0
        problems = []
        for cid, r in rows.items():
            if not r.get("quad"):
                skipped += 1
                continue
            checked += 1
            src = IMAGES / f"{cid}.jpg"
            if not src.exists():
                problems.append({"id": cid, "why": "원본 없음"})
                continue
            ow, oh = _oriented_size(src)
            xs = [p[0] for p in r["quad"]]
            ys = [p[1] for p in r["quad"]]
            bad = []
            if min(xs) < -BOUNDS_TOL or min(ys) < -BOUNDS_TOL or \
               max(xs) > ow + BOUNDS_TOL or max(ys) > oh + BOUNDS_TOL:
                bad.append("경계 초과")
            rec = r.get("ow")
            if rec is None:
                # 구버전 저장분은 프레임 기록이 없어 "검증 불가"일 뿐 결함이 아니다.
                # 문제로 세면 매번 수백 건이 떠서 자가검증이 무의미해진다.
                legacy += 1
            elif abs(rec - ow) > FRAME_TOL or abs(r.get("oh", 0) - oh) > FRAME_TOL:
                bad.append(f"기록 프레임 {rec}x{r.get('oh')} != 실제 {ow}x{oh}")
            if bad:
                problems.append({"id": cid, "why": " / ".join(bad),
                                 "size": [ow, oh],
                                 "box": [round(min(xs)), round(min(ys)),
                                         round(max(xs)), round(max(ys))]})
            else:
                ok += 1
        report["modes"][mode] = {"rows": len(rows), "checked": checked,
                                 "skipped": skipped, "ok": ok,
                                 "legacy": legacy,
                                 "problems": problems[:50],
                                 "problem_count": len(problems)}
    cache_bad = []
    files = sorted(CACHE.glob("*.jpg"))
    for c in files:
        stem = c.stem
        if "_" not in stem:
            continue
        cid = stem.rsplit("_", 1)[0].replace("__", "/")
        src = IMAGES / f"{cid}.jpg"
        if not src.exists():
            continue
        try:
            ow, oh = _oriented_size(src)
            with Image.open(c) as ci:
                cw, ch = ci.size
        except Exception as e:
            cache_bad.append({"file": c.name, "why": str(e)})
            continue
        if abs((cw / ch) - (ow / oh)) > 0.01 * (ow / oh):
            cache_bad.append({"file": c.name, "cache": [cw, ch],
                              "oriented": [ow, oh]})
    report["cache_bad"] = cache_bad
    report["cache_files"] = len(files)
    return report


# ── 공유 상단 메뉴 — 모든 페이지가 같은 것을 쓴다 (2026-09-21) ─────────────
# 사람 지시: "상위메뉴는 모든 페이지가 공유하게 하자.. 존나헤깔린다. 상단메뉴는
# 모든 페이지가 공유하게하라 패널간 전환할수있도록".
# 여기 한 곳에 정의하고 페이지를 내줄 때 <body> 바로 뒤에 주입한다 — 8개
# 화면에 각자 복사하면 다시 흩어진다. 작업대(/)는 자체 탭+버튼 머리글이
# 같은 역할을 하므로 주입하지 않고, 대신 /#탭 해시로 탭이 열리게 했다.
# 기종은 2026-09-21 카드로 작업대 탭(iframe 이중 진입)을 없애고 독립 화면
# 하나로 통합했다 — '작업대' 줄이 아니라 '화면' 줄에만 있다.
# 2026-09-23 전수조사: /atlas(판독 실패 아틀라스)를 지웠다 — 옛 CTC 리더
# 스택(reader_model·reader_preds·data_cache_v2)에 매여 2026-09-22 부터
# 준비 실패로 서 있던 폐기 계열 화면이다. 새 리더의 실패 아틀라스가 필요해
# 지면 새 짝으로 다시 만든다.
_NAV_TABS = (("labeler", "라벨러"), ("monitor", "모니터"), ("train", "훈련"))
_NAV_PAGES = (("/livecmp", "실촬 검수"), ("/devices", "기종"),
              ("/synth", "합성 코퍼스"),
              ("/profedit", "프로파일"), ("/aug", "증강"),
              ("/inkclip", "잉크 검사"), ("/rfband", "Roboflow 라벨"),
              ("/dc238", "DC238 재판표"))
_NAV_CSS = (
    "<style>#topnav{display:flex;flex-wrap:wrap;gap:6px;align-items:center;"
    "padding:6px 12px;background:#14161a;border-bottom:1px solid #333;"
    "font:12.5px system-ui,sans-serif;}"
    "#topnav a{color:#9aa3ad;background:#23262c;border:1px solid #3a3e46;"
    "padding:4px 12px;border-radius:6px;text-decoration:none;white-space:nowrap;}"
    "#topnav a:hover{color:#fff;border-color:#5b8dbf;}"
    "#topnav a.cur{color:#06121f;background:#5b8dbf;border-color:#5b8dbf;"
    "font-weight:700;}"
    "#topnav .sep{width:1px;height:18px;background:#3a3e46;margin:0 4px;}"
    "#topnav .cap{color:#666;margin-right:2px;}</style>")


def _topnav(cur):
    h = [_NAV_CSS, '<nav id="topnav">']
    h.append('<span class="cap">작업대</span>')
    h += [f'<a href="/#{t}">{L}</a>' for t, L in _NAV_TABS]
    h.append('<span class="sep"></span><span class="cap">화면</span>')
    for p, L in _NAV_PAGES:
        k = ' class="cur"' if p == cur else ""
        h.append(f'<a href="{p}"{k}>{L}</a>')
    h.append("</nav>")
    return "".join(h)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 요청 로그 조용히 (콘솔에 학습 로그만)

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _send_page(self, fname, cur):
        """페이지 HTML 에 공유 상단 메뉴(_topnav)를 주입해 내준다.

        <body> 가 없는 페이지(암묵 body — 대부분 그렇다)는 첫 <header> 앞에
        넣는다. doctype 앞에 넣으면 quirks mode 로 떨어진다.

        iframe 안(작업대 탭)에서는 주입하지 않는다 — 바깥 작업대 머리글과
        두 겹이 된다. 판별의 정본은 Sec-Fetch-Dest: iframe 요청 헤더이고,
        그 헤더를 안 보내는 옛 브라우저 폴백으로 iframe 을 싣는 작업대가
        ?embed=1 을 함께 붙인다(둘 중 하나만으로도 주입이 멈는다).
        """
        f = HERE / fname
        if not f.exists():
            self._send(404, f"{fname} 없음".encode(), "text/plain")
            return
        html = f.read_text(encoding="utf-8")
        q = parse_qs(urlparse(self.path).query)
        embedded = (self.headers.get("Sec-Fetch-Dest") == "iframe"
                    or q.get("embed", [""])[0] == "1")
        if not embedded:
            bar = _topnav(cur)
            m = re.search(r"<body[^>]*>", html)
            at = m.end() if m else None
            if at is None:
                m = re.search(r"<header", html)
                # 둘 다 없으면 doctype 다음 줄 — doctype 앞에 넣으면 quirks mode
                at = m.start() if m else html.find("\n") + 1
            html = html[:at] + bar + html[at:]
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if u.path == "/" or u.path == "/index.html":
            if HTML.exists():
                self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, "webtool.html 없음 — 서버 옆에 만들 것".encode(), "text/plain")
            return
        if u.path == "/synth":
            self._send_page("synth_view.html", "/synth")
            return
        if u.path == "/review":
            self._send_page("synth_view.html", "/synth")
            return
        if u.path == "/profedit":
            self._send_page("prof_edit.html", "/profedit")
            return
        if u.path == "/synthimg":
            # 합성 PNG 를 그대로 낸다. 리사이즈하지 않는다 — 좌표가 manifest
            # 원본 화소 기준이고, 화면에서 캔버스가 비율대로 맞춘다.
            d = qs.get("dir", [""])[0]
            cid = qs.get("id", [""])[0]
            # 코퍼스 이름은 한 겹까지 허용한다(synth_coco/B). id 에는 구분자를
            # 허용하지 않는다. `..` 와 절대경로는 둘 다 막는다.
            if (".." in d or ".." in cid or "/" in cid
                    or d.startswith("/") or d.count("/") > 1):
                self._send(400, b"bad id", "text/plain")
                return
            # 이미지 폴더 이름이 코퍼스마다 다르다 — synth_panel 은 images/,
            # COCO 로 내보낸 세트는 train2017/ 이다(build_synth_coco.py).
            # 폴더 이름도 확장자도 코퍼스마다 다르다 — synth_panel 은
            # images/*.png, COCO 로 내보낸 세트는 train2017/*.png,
            # Roboflow 실촬은 train2017·val2017/*.jpg 다.
            f = None
            for sub in ("images", "train2017", "val2017"):
                for ext in (".png", ".jpg", ".jpeg"):
                    c = HERE / d / sub / (cid + ext)
                    if c.exists():
                        f = c
                        break
                if f:
                    break
            if f is None:
                self._send(404, b"not found", "text/plain")
                return
            mime = "image/png" if f.suffix == ".png" else "image/jpeg"
            self._send(200, f.read_bytes(), mime)
            return
        if u.path == "/arms":
            # 2026-09-21 사람 지시("정리해")로 /livecmp 의 집약 모드로
            # 흡수됐다. /api/arms 는 그 모드가 읽는 데이터원으로 남는다.
            self.send_response(302)
            self.send_header("Location", "/livecmp")
            self.end_headers()
            return
        if u.path == "/livecmp":
            self._send_page("live_view.html", "/livecmp")
            return
        if u.path == "/inkclip":
            self._send_page("ink_clip_view.html", "/inkclip")
            return
        if u.path == "/rfband":
            self._send_page("rf_band_label.html", "/rfband")
            return
        if u.path == "/dc238":
            self._send_page("dc238_label.html", "/dc238")
            return
        if u.path == "/aug":
            self._send_page("aug_view.html", "/aug")
            return
        if u.path == "/bandreal":
            # 2026-09-21 사람 지시로 /livecmp 에 흡수됐다(라이브 추론으로
            # 실패 목록을 낸다). 옛 링크는 끊지 않고 보낸다.
            self.send_response(302)
            self.send_header("Location", "/livecmp")
            self.end_headers()
            return
        if u.path == "/devices":
            self._send_page("devices.html", "/devices")
            return
        if u.path == "/photo":
            # <img src> 가 한 번에 쓸 수 있는 이진 응답. /api/image 는 JSON 으로
            # {url: /cache/...} 를 주는 라우트라 img 태그에 직접 물리면 깨진다
            # (G34 devices.html 이 그렇게 깨져 있었다). 캐시 생성 로직은
            # api_image 를 그대로 재사용한다 — 리사이즈 규약이 갈리면 안 된다.
            meta = api_image(qs)
            if "error" in meta:
                self._send(404, str(meta["error"]).encode(), "text/plain; charset=utf-8")
                return
            f = CACHE / Path(meta["url"]).name
            if not f.exists():
                self._send(404, b"cache miss", "text/plain")
                return
            self._send(200, f.read_bytes(), "image/jpeg")
            return
        if u.path == "/roundimg":
            # 회차 탭 근거 사진(줄인 본문) — 원본은 /img/ 로 직접 연다.
            b = _round_img(qs)
            if b is None:
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, b, "image/jpeg")
            return
        if u.path.startswith("/api/"):
            fn = ROUTES.get(u.path)
            if fn is None:
                self._json({"error": "unknown api"}, 404)
                return
            try:
                self._json(fn(qs))
            except Exception as e:
                self._json({"error": str(e)}, 500)
            return
        if u.path.startswith("/img/"):
            rel = u.path[len("/img/"):]
            p = (HERE / rel).resolve()
            try:
                p.relative_to(HERE.resolve())
            except ValueError:
                self._send(403, b"forbidden", "text/plain")
                return
            if p.exists():
                ctype = "image/png" if p.suffix == ".png" else "image/jpeg"
                self._send(200, p.read_bytes(), ctype)
            else:
                self._send(404, b"not found", "text/plain")
            return
        if u.path.startswith("/cache/"):
            # 브라우저는 파일명의 공백을 %20 으로 보낸다. 디코딩하지 않으면
            # "WhatsApp Image ..." 123장(파일명에 공백)만 404 로 떨어져 화면이
            # 검게 나온다(2026-09-21 사람 보고).
            p = CACHE / Path(unquote(u.path)).name
            if p.exists():
                self._send(200, p.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"", "image/jpeg")
            return
        self._send(404, b"not found", "text/plain")

    def _pid_alive(self, pid):
        if not pid:
            return False
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, text=True).stdout
        return str(pid) in out

    def do_POST(self):
        u = urlparse(self.path)
        ln = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(ln) or b"{}"
        body = json.loads(raw)
        if u.path == "/api/prof/preview":
            # 덮어쓰기를 얹어 몇 장 그려 돌려준다. 저장하지 않는다 —
            # 눈으로 보고 마음에 들면 그때 /api/prof/save 다.
            try:
                _bm = body.get("band_margin")
                shots = _prof_render(body.get("pid", ""),
                                     body.get("profile") or {},
                                     body.get("regions") or {},
                                     int(body.get("seed", 9150)),
                                     min(6, max(1, int(body.get("n", 3)))),
                                     band_margin=(float(_bm) if _bm is not None
                                                  else None))
            except Exception as e:                       # noqa: BLE001
                self._json({"error": f"{type(e).__name__}: {e}"}, 400)
                return
            self._json({"shots": [
                {"png": "data:image/png;base64," + base64.b64encode(b).decode(),
                 "box": bx, "tilt": tl, "label": lb, "w": w, "h": h,
                 "rects": rc, "dropped": dr}
                for b, bx, tl, lb, w, h, rc, dr in shots]})
            return
        if u.path == "/api/prof/save":
            # 정본(synth_profiles.py)은 건드리지 않는다. 덮어쓰기 JSON 만 쓴다.
            pid = body.get("pid", "")
            if not pid:
                self._json({"error": "pid 없음"}, 400)
                return
            m = _prof_mods()
            data = m["ov"].load()
            ent = {}
            if body.get("profile"):
                ent["profile"] = body["profile"]
            if body.get("regions"):
                ent["regions"] = body["regions"]
            if ent:
                data[pid] = ent
            else:
                data.pop(pid, None)      # 빈 덮어쓰기는 '정본 그대로'다
            m["ov"].save(data)
            self._json({"ok": True, "n": len(data),
                        "path": str(m["ov"].PATH.name)})
            return
        if u.path == "/api/label":
            mode = body.get("mode", "band")
            p = _label_file(mode)
            rows = read_jsonl(p)
            cid = body.get("id", "")
            src = body.get("source", "human")
            if src not in ("human", "skipped", "pred-accepted"):
                src = "human"  # 모르는 출처 값은 화이트리스트로 못박는다
            if not cid or ".." in cid or cid.startswith("/"):
                self._json({"error": "bad id"}, 400)
                return
            if src == "skipped":
                rows[cid] = {"id": cid, "quad": None, "source": "skipped"}
            else:
                quad = body.get("quad")
                if not quad or len(quad) != 4:
                    self._json({"error": "bad quad"}, 400)
                    return
                err, ow, oh = _verify_frame(cid, quad, body)
                if err:
                    self._json({"error": err}, 409)
                    return
                # A키(acceptPred)가 보내는 "pred-accepted" 를 살린다 —
                # "human" 으로 못박으면 예측 수락장이 평가 정답으로 섞여
                # 검출기가 자기 예측을 채점한다(2026-09-27 실측 89장).
                row = {"id": cid, "quad": quad, "source": src,
                       "ow": ow, "oh": oh}
                uk = body.get("upright_k")
                if uk in (0, 90, 180, 270):
                    row["upright"] = int(uk)
                prev = rows.get(cid) or {}
                if prev.get("upright") is not None and "upright" not in row:
                    row["upright"] = prev["upright"]
                # 규약 확인 마크(I키) — 사람 선언(2026-09-27): 밴드 라벨 규약은
                # '숫자줄만' 하나다. 확인 마크만 저장하고 일반 저장(Space)은
                # 기존 마크를 유지한다.
                cv = body.get("convention")
                if cv == "digits":
                    row["convention"] = cv
                elif prev.get("convention"):
                    row["convention"] = prev["convention"]
                rows[cid] = row
            write_jsonl(p, rows)
            self._json({"ok": True})
            return
        if u.path == "/api/dc238rebuild":
            # 브라우저 메모리(Q 배열)에서 정답표를 재구축한다 — 2026-11-16
            # rm 사고로 dc238_labels.jsonl 을 잃었을 때 열려 있던 탭이 원본이다.
            items = body.get("items") or []
            rows = {}
            for it in items:
                cid = it.get("id", "")
                if not cid.startswith("datacluster/") or ".." in cid:
                    continue
                if not it.get("done"):
                    continue
                src = "skipped" if it.get("skipped") else "human"
                row = {"id": cid, "value": it.get("value"), "source": src}
                if it.get("quad") and src == "human":
                    row["quad"] = it["quad"]
                if it.get("rot90"):
                    row["rot90"] = True
                if it.get("faint"):
                    row["faint"] = True
                rows[cid] = row
            _dc238_backup()
            write_jsonl(DC238_FILE, rows)
            self._json({"ok": True, "recovered": len(rows)})
            return
        if u.path == "/api/dc238":
            # Datacluster 238 재판 정답표 — 값+밴드박스. **측정 전용**(학습
            # 미사용, LICENSES §4 2026-11-16). rf 화면과 같은 축정렬 쿼드.
            cid = body.get("id", "")
            if not cid.startswith("datacluster/") or ".." in cid:
                self._json({"error": "bad id"}, 400)
                return
            src = body.get("source", "human")
            if src not in ("human", "skipped"):
                src = "human"
            value = body.get("value")
            if value is not None and not (isinstance(value, int) and 0 <= value <= 999):
                self._json({"error": "bad value"}, 400)
                return
            row = {"id": cid, "value": value, "source": src}
            if body.get("rot45"):
                row["rot45"] = True
            if body.get("rot90"):
                row["rot90"] = True
            if body.get("faint"):
                row["faint"] = True
            if src == "human":
                quad = body.get("quad")
                if not quad or len(quad) != 4:
                    self._json({"error": "bad quad"}, 400)
                    return
                row["quad"] = quad
                row["ow"] = body.get("ow")
                row["oh"] = body.get("oh")
            rows = read_jsonl(DC238_FILE)
            rows[cid] = row
            _dc238_backup()
            write_jsonl(DC238_FILE, rows)
            self._json({"ok": True, "done": sum(
                1 for r in rows.values() if r.get("source"))})
            return
        if u.path == "/api/gtfix":
            cid = body.get("id", "")
            if body.get("revert"):
                rows = {}
                if GT_FIX.exists():
                    for l in GT_FIX.read_text(encoding="utf-8").splitlines():
                        if l.strip():
                            j = json.loads(l)
                            rows[j["id"]] = j
                rec = rows.pop(cid, None)
                write_jsonl(GT_FIX, rows)
                readings = load_readings()
                self._json({"ok": True,
                            "gt": str(readings.get(cid, "")),
                            "removed": bool(rec)})
                return
            corrected = str(body.get("corrected", "")).strip()
            readings = load_readings()
            orig = readings.get(cid)
            if not cid or not corrected:
                self._json({"error": "bad body"}, 400)
                return
            rows = {}
            if GT_FIX.exists():
                for l in GT_FIX.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        j = json.loads(l)
                        rows[j["id"]] = j
            rows[cid] = {"id": cid, "original": orig, "corrected": corrected}
            write_jsonl(GT_FIX, rows)
            self._json({"ok": True})
            return
        if u.path == "/api/devicerotation":
            # 사진 속 숫자가 향하는 방향. up 이 기본이고 예외만 기록한다.
            # 기기 정체성과 무관한 축이라 지정 경로를 따로 둔다.
            ids = body.get("ids") or []
            rot = str(body.get("rotation", "up"))
            if rot not in ("up", "right", "left", "down"):
                self._json({"error": "bad rotation"}, 400)
                return
            if not isinstance(ids, list) or not ids:
                self._json({"error": "ids 가 비었다"}, 400)
                return
            labels = load_device_labels()
            missing = [i for i in ids if i not in labels]
            if missing:
                self._json({"error": "라벨이 없는 사진: %d장" % len(missing)}, 400)
                return
            for i in ids:
                if rot == "up":
                    labels[i].pop("rotation", None)
                else:
                    labels[i]["rotation"] = rot
            save_device_labels(labels)
            self._json({"ok": True, "n": len(ids), "rotation": rot,
                        "labels": {i: labels[i] for i in ids}})
            return
        if u.path == "/api/devicelabel":
            # 사진 단위 라벨 — 여러 장을 한 번에 찍는다(성분 전체 선택이 기본).
            ids = body.get("ids") or []
            if not isinstance(ids, list) or not ids:
                self._json({"error": "ids 가 비었다"}, 400)
                return
            status = str(body.get("status", "identified"))
            if status not in ("identified", "unknown", "reset"):
                self._json({"error": "bad status"}, 400)
                return
            brand = str(body.get("brand", "")).strip()
            model = str(body.get("model", "")).strip()
            # 같은 모델명으로 팔리는 다른 외형이 실제로 있다(ACCU-CHEK Performa
            # 은색 각진 버튼 / 빨강 둥근 버튼). 기기 단절 평가는 개체가 갈려야
            # 성립하므로 외형을 정체성의 일부로 저장한다.
            variant = str(body.get("variant", "")).strip()
            if status == "identified" and not brand and not model:
                self._json({"error": "브랜드가 비었다"}, 400)
                return
            labels = load_device_labels()
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            for i in ids:
                i = str(i)
                if ".." in i or i.startswith("/"):
                    self._json({"error": "bad id"}, 400)
                    return
                if status == "reset":
                    labels.pop(i, None)
                else:
                    # 인쇄 언어(print)는 기기 정체성이 아니라 관찰 기록이다.
                    # 같은 기기를 다시 지정해도 지워지면 안 된다.
                    prev = labels.get(i, {})
                    row = {"id": i,
                           "brand": brand if status == "identified" else "",
                           "model": model if status == "identified" else "",
                           "variant": variant if status == "identified" else "",
                           "status": status, "by": "human", "ts": stamp}
                    keep = body.get("print", prev.get("print"))
                    if keep:
                        row["print"] = str(keep)
                    # 회전도 기기 정체성이 아니다 — 촬영 사실이라 기기를 다시
                    # 지정해도 남아야 한다.
                    rot = prev.get("rotation")
                    if rot and rot != "up":
                        row["rotation"] = rot
                    labels[i] = row
            save_device_labels(labels)
            rows = resummarize_components(labels)
            # 응답에도 성분 밖 유사 성분을 붙인다 — 저장 뒤 남은 미라벨 사진이
            # 클라이언트 ROWS 에서 사라져 다음 장에 닿지 못하는 일을 막는다.
            rows = _append_outside_row(rows, scene_members(), labels)
            self._json({"ok": True, "n": len(ids),
                        "labels": {i: labels[i] for i in ids if i in labels},
                        "removed": [i for i in ids if i not in labels],
                        "rows": rows, "vocab": palette_vocab(rows, labels)})
            return
        if u.path == "/api/devicetag":
            comp = str(body.get("component", ""))
            if not (comp.startswith("c") and comp[1:].isdigit()):
                self._json({"error": "bad component"}, 400)
                return
            # status: identified(기종 확정) · unknown(확인했지만 식별 불가)
            #         · mixed(성분 안에 여러 기기) · reset(확인 되돌리기)
            status = str(body.get("status", "identified"))
            if status not in ("identified", "unknown", "mixed", "reset"):
                self._json({"error": "bad status"}, 400)
                return
            rows = load_device_tags()
            for r in rows:
                if r["component"] == comp:
                    if status == "reset":
                        # 잘못 저장한 것을 되돌린다. 라벨은 지우고 미확인으로.
                        r["brand"] = ""
                        r["model"] = ""
                        r["status"] = ""
                        r["confidence"] = "low"
                        r["by"] = "human"
                        r["checked"] = False
                        r["note"] = "사람이 확인 취소 " + time.strftime("%Y-%m-%d")
                    else:
                        # 사람이 저장하는 순간 판정 주체는 human(아틀라스 규약).
                        # identified 가 아니면 브랜드를 비워 둔다 — 억지로 한
                        # 기종을 고르게 만들면 그 순간 라벨이 거짓이 된다.
                        if status == "identified":
                            r["brand"] = str(body.get("brand", "")).strip()
                            r["model"] = str(body.get("model", "")).strip()
                        else:
                            r["brand"] = ""
                            r["model"] = ""
                        r["status"] = status
                        r["confidence"] = "high"
                        r["by"] = "human"
                        r["checked"] = True
                        if body.get("note") is not None:
                            r["note"] = str(body["note"])
                    save_device_tags(rows)
                    self._json({"ok": True, "row": r,
                                "vocab": device_vocab(rows)})
                    return
            self._json({"error": "no such component"}, 404)
            return
        if u.path == "/api/det/overlay":
            # 기종 탭 오버레이를 이 체크포인트로 갈아끼운다. 2,512장이라
            # 5분쯤 걸리므로 **떼어 놓고** 돌린다 — 브라우저가 기다리지 않게.
            # 2026-09-23 전수조사: ckpt 를 HERE 안의 상대 경로(band_out/…)로
            # 받게 고쳤다 — 옛 검사는 슬래시를 금지해 band_out/ 밑의 현행
            # 체크포인트를 아예 못 골랐다. 같은 이유로 학습 시작·중지 버튼은
            # 지웠다(폐기 계열 train_band_detector.py 를 띄웠다).
            ck = str(body.get("ckpt") or "").strip().replace("\\", "/")
            if not ck.endswith(".pt"):
                self._json({"ok": False, "error": f".pt 가 아니다: {ck}"})
                return
            p = (HERE / ck).resolve()
            try:
                p.relative_to(HERE.resolve())
            except ValueError:
                self._json({"ok": False, "error": "프로젝트 밖 경로다"})
                return
            if not p.exists():
                self._json({"ok": False, "error": f"체크포인트가 없다: {ck}"})
                return
            if self._pid_alive(int(OVL_PID.read_text(encoding="utf-8").strip())
                               if OVL_PID.exists()
                               and OVL_PID.read_text(encoding="utf-8").strip()
                               .isdigit() else None):
                self._json({"ok": False, "error": "이미 뽑는 중"})
                return
            logf = open(OVL_LOG, "wb")
            proc = subprocess.Popen(
                [sys.executable, str(HERE / "predict_band_quads.py"),
                 "--ckpt", ck],
                stdout=logf, stderr=subprocess.STDOUT,
                creationflags=DETACHED,
                env=dict(os.environ, PYTHONUNBUFFERED="1"), cwd=str(HERE))
            OVL_PID.write_text(str(proc.pid), encoding="utf-8")
            self._json({"ok": True, "pid": proc.pid, "ckpt": ck})
            return
        self._json({"error": "unknown api"}, 404)


class SynthReviewHandler(Handler):
    """Serve only the prepared synthetic gallery on the review listener."""

    def do_GET(self):
        url = urlparse(self.path)
        qs = parse_qs(url.query)
        if url.path == "/":
            self.send_response(302)
            self.send_header("Location", "/review")
            self.end_headers()
            return
        if url.path == "/review":
            self._send(200, SYNTH_HTML.read_bytes(), "text/html; charset=utf-8")
            return
        if url.path == "/api/synth/corpora":
            self._json(api_synth_corpora({"group": ["review"]}))
            return
        if url.path in ("/api/synth/list", "/synthimg"):
            corpus = qs.get("dir", [""])[0]
            if corpus.startswith("synth_review_local/") and corpus in _synth_dirs(("synth_review_local",)):
                if url.path == "/api/synth/list":
                    return super().do_GET()
                image_id = qs.get("id", [""])[0]
                if re.fullmatch(r"[a-z0-9-]+", image_id):
                    return super().do_GET()
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        self._send(405, b"read only", "text/plain")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    port = 8777
    if argv:  # webtool.py 8778 — 돌아가는 인스턴스를 죽이지 않고 검증용으로 띄운다
        try:
            port = int(argv[0])
        except ValueError:
            print(f"포트 값이 이상하다: {argv[0]}")
            return 2
    host = "127.0.0.1"
    handler = Handler
    if len(argv) == 3 and argv[1] == "--review-host":
        host = argv[2]
        handler = SynthReviewHandler
    elif len(argv) > 1:
        print("사용법: webtool.py [포트 [--review-host 주소]]")
        return 2
    srv = ThreadingHTTPServer((host, port), handler)
    print(f"webtool: http://{host}:{port}/  (Ctrl+C 중지)")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
