"""51차 — 앱 번들 ONNX 에서 ROI 우회 경로(후보 브랜치)가 전체 프레임 경로(현재)보다 나아지는지 보는 오프라인 비교 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 19:32 RESUMED(원문):
"51차 단일 축은 고정된 앱 번들 ONNX에서 ROI 우회 경로가 기존 전체 프레임 경로보다 나아지는지 확인하는 오프라인 경로 비교다.
§50 연구용 r5k의 수치만으로 별도 ROI 브랜치의 제품 동작을 판단할 수 없다. 현재 체크아웃과 codex/camera-roi-reader의 실제 소스를
read-only로 비교하고, 별도 브랜치가 담은 roi 픽셀 경계/검증, deploy 전처리와 모델 해시, 판독 후 처리 계약을 각각 줄 번호로 먼저 확인한다.
별도 브랜치 체크아웃·머지·파일 덮어쓰기 금지. 동일 번들 assets/models의 두 ONNX를 고정한다. 49/50차 24장 고정 ID·표시 프레임·정답을
같은 순서로 사용한다. A: 현재 번들 전체 프레임→BandNet→CRNN. B: 후보 브랜치와 같은 OcrFrame.roi 좌표 검증/정수 자르기→동일 번들 CRNN.
해당 브랜치가 49차와 다른 정수 경계를 쓰면 B에는 브랜치 규약을 적용하고 다름을 기록한다. 실행 전에 실제 경로와 동일 테스트 경로(기존
audit_input_parity, capture_dc238_photo_input 또는 기존 테스트 하네스 활용)로 최소 1장 detector/crop 입력·reader 텐서 계약을 대조한다.
분기·정규화·디코드·범위가 동치임을 입증할 수 없으면 임의로 대신 구현하지 말고 실제 차이를 handoff 한다. 같은 번들·같은 입력으로 이미 저장
결과가 있으면 재실행하지 않고 저장 행과 해시를 쓴다. 기록: ID·모델 두 해시·A 검출 상자/검출 게이트·B 실제 ROI 픽셀 경계/해시·두 팔
raw/conf·검출과 독립된 공통 판독 이전/이후 분류·실제 단일 프레임 판독 결과(값/거절, 가능하면 거절 이유)·저장 행 exact/wrong/rejected·결합
가능한 A/B 차이. 실제 스캐너 프레임 합의가 경로에 없으면 운영 '확정'이라고 쓰지 않는다. ROI는 기존 사진에 소급 적용한 진단이고 실제 앱
가이드 촬영은 별도다. 정답 정보는 채점에만 사용. 문턱 튜닝·표본 추가·학습·앱 변경·커밋·푸시 없음. 필요한 경우 정본에서 결과 차이 최대 4판을
제출하면 눈 판단은 리뷰어 담당. §50의 정정 2건은 같은 보고서 절에 수정하고 51차는 착수 note 후 최종 handoff 한 번으로 보고한다."

하는 일:
  1. 자산 고정 — 번들 ONNX 두 개의 sha256, HEAD·후보 브랜치·작업 트리의 소스 blob, 공유 파일이 같은 blob 인지.
  2. 표시 프레임 — 49차 수정 산출(rows_fixed.jsonl) 24행을 같은 순서로, 사진 SHA 를 verify_images 로 확인하고
     score_w_real.load_display(EXIF 적용 회색) 로 프레임을 다시 읽는다.
  3. 후보 브랜치 엔진 사본 — git show 로 받은 소스의 import 줄 8개만 package: 경로로 바꿔 저장소 밖 임시 폴더에 두고,
     본문이 한 글자도 다르지 않음을 자가로 확인한다(체크아웃·머지·덮어쓰기가 아니다).
  4. 기존 하네스 capture_dc238_photo_input.dart — 표시 프레임 PNG 로 실제 엔진의 검출기 입력을 캡처(대조용 최소 장 수).
  5. 캡처 하네스 roi_route_capture_51.dart — 실제 현재 엔진(A)·후보 브랜치 엔진 사본(B)에 같은 grayscale8+roi 프레임을 넣는다.
     모델 추론은 --ort-worker 모드의 이 스크립트가 같은 번들 파일로 대행하고, 디코드·글자 보정·값 검증·안정화기는 실제 Dart 코드가 한다.
  6. 계약 대조 — 엔진이 실제로 만든 검출기 입력·리더 입력 텐서를 학습 파이프라인의 cv2 규약(train_band.letterbox·cv2.resize)과
     대조하고, 디코드·CTC greedy·값 범위·단일 프레임 결과를 Dart 결과와 맞춘다.
  7. 두 팔 분류·집계·결합 차이·판(≤4).

값 기준 두 가지를 따로 적는다 — 앱(glucose_validator.dart 10~900 mg/dL, 안정화기 3연속·평균 확신 0.85) 과 연구 자
(eval_reject_stages.py 10~600·확신 0.85). 단일 프레임만으로 앱은 확정하지 않는다.
사진 가져오기와 같은 '같은 프레임 3회 재투입' 결과도 기록하지만 실제 스캐너 프레임 합의가 아니므로 운영 확정이라고 쓰지 않는다.

사용(assets_dev/train, melotts python -B -u):
  roi_route_51.py run --src _diag/roi49_fix_20261126 --out <새 폴더> [--frames N] [--old-harness-frames 1,2,9,14] [--skip-old-harness]
  roi_route_51.py --ort-worker <텐서 폴더>   (캡처 하네스가 띄운다 — 직접 쓰지 않는다)
"""
import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ROOT / "assets" / "models"
DET = MODELS / "band_detector.onnx"
RDR = MODELS / "reader_crnn.onnx"
BRANCH = "codex/camera-roi-reader"
ENGINE_PATH = "lib/ocr/src/engines/bandnet_crnn/bandnet_crnn_engine.dart"
HARNESS = HERE / "roi_route_capture_51.dart"
OLD_HARNESS = HERE / "capture_dc238_photo_input.dart"
PACKAGE_CONFIG = ROOT / ".dart_tool" / "package_config.json"
# 후보 브랜치 엔진의 상대 import → 같은 파일의 package: 경로. 본문은 건드리지 않는다.
IMPORT_MAP = {
    "../../../../domain/models/glucose_unit.dart": "package:sugarscan/domain/models/glucose_unit.dart",
    "../../engine/ocr_engine.dart": "package:sugarscan/ocr/src/engine/ocr_engine.dart",
    "../../engine/ocr_frame.dart": "package:sugarscan/ocr/src/engine/ocr_frame.dart",
    "../../engine/ocr_result.dart": "package:sugarscan/ocr/src/engine/ocr_result.dart",
    "band_detector.dart": "package:sugarscan/ocr/src/engines/bandnet_crnn/band_detector.dart",
    "crnn_ctc.dart": "package:sugarscan/ocr/src/engines/bandnet_crnn/crnn_ctc.dart",
    "deploy_model.dart": "package:sugarscan/ocr/src/engines/bandnet_crnn/deploy_model.dart",
    "deploy_preprocess.dart": "package:sugarscan/ocr/src/engines/bandnet_crnn/deploy_preprocess.dart",
}
# 후보 브랜치와 현재 체크아웃이 같은 blob 이어야 하는 파일(다르면 비교 전제가 무너진다).
SHARED_SOURCES = [
    "lib/ocr/src/engines/bandnet_crnn/band_detector.dart",
    "lib/ocr/src/engines/bandnet_crnn/crnn_ctc.dart",
    "lib/ocr/src/engines/bandnet_crnn/deploy_model.dart",
    "lib/ocr/src/engines/bandnet_crnn/deploy_preprocess.dart",
    "lib/ocr/src/engines/bandnet_crnn/onnx_runtime_deploy_model.dart",
    "lib/ocr/src/engine/ocr_frame.dart",
    "lib/ocr/src/engine/ocr_engine.dart",
    "lib/ocr/src/engine/ocr_result.dart",
    "lib/ocr/src/engine/ocr_engine_registry.dart",
    "lib/ocr/src/correction/reading_normalizer.dart",
    "lib/ocr/src/correction/reading_stabilizer.dart",
    "lib/ocr/src/scanner/glucose_scanner.dart",
    "lib/ocr/src/scanner/scan_outcome.dart",
    "lib/ocr/src/pipeline/frame_throttler.dart",
    "lib/domain/services/glucose_validator.dart",
    "lib/features/scan/camera_frame_converter.dart",
    "lib/features/scan/scan_screen.dart",
    "assets/models/band_detector.onnx",
    "assets/models/reader_crnn.onnx",
]
CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI = 0.25, 0.02, 0.85, 10, 600   # 연구 자 eval_reject_stages.py 값 — 비교용
APP_MIN, APP_MAX = 10, 900                                              # glucose_validator.dart:29~30 (mg/dL)
APP_SHAPE = re.compile(r"^\d{1,3}(\.\d{1,2})?$")                        # glucose_validator.dart:34
IN_W, IN_H, GRID, STRIDE = 144, 96, 40, 16
MAX_PANELS = 4


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _say(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()


def stats(a, b):
    """audit_input_parity.stats 와 같은 항목 — 모양·최대·평균 절대차·다른 원소 비율."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {"same_shape": False, "a_shape": list(a.shape), "b_shape": list(b.shape)}
    d = np.abs(a - b)
    return {"same_shape": True, "max_abs": float(d.max()), "mean_abs": float(d.mean()), "different_fraction": float(np.mean(d != 0))}


# ── ORT 워커 — 캡처 하네스가 띄운다. 모델은 번들 파일 그대로, CPU. ──────────────────────
def ort_worker(tensors):
    import onnxruntime as ort
    tensors = Path(tensors)
    det = ort.InferenceSession(str(DET), providers=["CPUExecutionProvider"])
    rdr = ort.InferenceSession(str(RDR), providers=["CPUExecutionProvider"])
    _say(dict(ready=True, ort=ort.__version__, numpy=np.__version__, detector_sha256=sha_file(DET), reader_sha256=sha_file(RDR),
              onnxruntime_providers=det.get_providers()))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            if req.get("cmd") == "sha256":
                _say(dict(ok=True, sha256=sha_file(req["path"])))
                continue
            x = np.fromfile(req["input"], "<f4")
            if req["model"] == "det":
                assert x.size == 640 * 640, x.size
                obj, reg = det.run(None, {"image": x.reshape(1, 1, 640, 640).astype(np.float32)})
                out = np.concatenate([obj.reshape(-1), reg.reshape(-1)]).astype("<f4")
            elif req["model"] == "rdr":
                assert x.size == IN_W * IN_H, x.size
                out = rdr.run(None, {"crop": x.reshape(1, 1, IN_H, IN_W).astype(np.float32)})[0].reshape(-1).astype("<f4")
            else:
                raise ValueError(f"unknown model {req['model']}")
            path = tensors / f"{req['tag']}_out.f32"
            out.tofile(path)
            _say(dict(ok=True, tag=req["tag"], out=str(path), n_out=int(out.size), in_sha256=sha_file(req["input"]), out_sha256=sha_file(path)))
        except Exception as e:  # 워커는 죽지 않고 실패를 알린다
            _say(dict(ok=False, error=repr(e)))


# ── 자산 고정·재료 준비 ─────────────────────────────────────────────────────────────
def dart_exe():
    """dart 실행 파일 경로 — Windows 에서 'dart' 는 dart.bat 이라 CreateProcess 가 이름만으로는 못 찾는다."""
    path = shutil.which("dart")
    assert path, "dart 를 PATH 에서 찾지 못했다"
    return path


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def git_sources():
    """번들·소스를 blob 으로 고정한다 — HEAD·후보 브랜치·작업 트리 세 벌. 공유 파일은 셋이 같아야 한다."""
    head, branch, base = git("rev-parse", "HEAD").strip(), git("rev-parse", BRANCH).strip(), git("merge-base", "HEAD", BRANCH).strip()
    files = {}
    for f in SHARED_SOURCES + [ENGINE_PATH]:
        h, b, w = git("rev-parse", f"HEAD:{f}").strip(), git("rev-parse", f"{BRANCH}:{f}").strip(), git("hash-object", f).strip()
        files[f] = dict(head=h[:12], branch=b[:12], worktree=w[:12], same=h == b == w)
    return dict(head=head, branch_commit=branch, merge_base=base,
                branch_commits_over_merge_base=git("log", "--oneline", f"{base}..{BRANCH}").strip().splitlines(),
                files=files,
                shared_all_same=all(v["same"] for f, v in files.items() if f != ENGINE_PATH),
                engine_head_is_worktree=files[ENGINE_PATH]["head"] == files[ENGINE_PATH]["worktree"],
                engine_branch_differs=files[ENGINE_PATH]["head"] != files[ENGINE_PATH]["branch"])


def prepare_frames(args, out, tmp):
    """49차 수정 산출의 24행을 같은 순서로 — 사진 SHA 확인 뒤 표시 프레임(EXIF 적용 회색)을 다시 읽는다."""
    import score_w_real as sw
    from roi_pair_49 import guide_roi, rnd
    rows = [json.loads(l) for l in (args.src / "rows_fixed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 24, len(rows)
    if args.frames:
        rows = rows[:args.frames]
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    by_id = {p["id"]: p for p in photos}
    assert not sw.verify_images([by_id[r["id"]] for r in rows]), "사진 SHA 가 기록과 다른 것이 있다"
    old = set(args.old_frames)
    frames = []
    for k, r in enumerate(rows, 1):
        p = by_id[r["id"]]
        arr, meta = sw.load_display(p["path"])
        H, W = arr.shape[:2]
        assert [W, H] == r["disp"], (r["id"], [W, H], r["disp"])
        g = tmp / f"{k:02d}_gray.bin"
        arr.tofile(g)
        roi49 = guide_roi(W, H)
        left, top = roi49["normalized"]["left"], roi49["normalized"]["top"]
        width, height = roi49["normalized"]["width"], roi49["normalized"]["height"]
        # 후보 브랜치 _roiRect(엔진 231~234행): 네 변을 따로 round().
        rb = dict(x0=rnd(left * W), y0=rnd(top * H), x1=rnd((left + width) * W), y1=rnd((top + height) * H))
        rb["valid"] = bool(0 <= left and 0 <= top and 0 < width and 0 < height and left + width <= 1 and top + height <= 1
                           and rb["x1"] - rb["x0"] >= 4 and rb["y1"] - rb["y0"] >= 4)
        png, png_gray = None, None
        if k in old and not args.skip_old_harness:
            rgb = np.repeat(arr[:, :, None], 3, axis=2)            # 기존 하네스는 색 이미지로 decoding 한다(R=G=B)
            png = tmp / f"{k:02d}_frame.png"
            Image.fromarray(rgb, "RGB").save(png)
            if not any(f["png_gray"] for f in frames):              # 첫 장만: 회색조 PNG 도 한 번 먹여 본다(발견 기록용)
                png_gray = tmp / f"{k:02d}_frame_gray.png"
                Image.fromarray(np.ascontiguousarray(arr), "L").save(png_gray)
        frames.append(dict(k=k, id=r["id"], corpus=r["corpus"], gt=r["gt"], label_source=r["label_source"], stratum_49=r["stratum"],
                           disp=[int(W), int(H)], photo_path=p["path"], photo_sha256=p["sha256"], exif_orientation=meta["exif_orientation"],
                           gray_file=str(g), gray_sha256=sha_file(g), png=str(png) if png else None, png_gray=str(png_gray) if png_gray else None,
                           roi49={q: roi49[q] for q in ("x0", "y0", "x1", "y1", "w", "h")},
                           roi_py=dict(left=left, top=top, width=width, height=height), roi_branch_py=rb,
                           human_band=r["human_band"], band_frac_in_roi_49=r["band_area_fraction_in_roi"]))
    gate = dict(n=len(frames), n_rows_49=len(rows), photos=len(photos), freeze=str(sw.FREEZE), freeze_sha256=sha_file(sw.FREEZE),
                src_rows_fixed_sha256=sha_file(args.src / "rows_fixed.jsonl"), images_verified=True,
                corpus=dict(Counter(f["corpus"] for f in frames)), strata=dict(Counter(f["stratum_49"] for f in frames)))
    return frames, gate


def branch_copy(dst):
    """후보 브랜치 엔진 소스를 git show 로 받아 import 줄만 package: 경로로 바꿔 저장소 밖에 둔다. 본문은 한 글자도 바꾸지 않는다."""
    dst.mkdir(parents=True)
    src = git("show", f"{BRANCH}:{ENGINE_PATH}")
    out, changed = [], {}
    for line in src.split("\n"):
        if line.startswith("import '"):
            rel = line[len("import '"):line.index("'", len("import '"))]
            if not rel.startswith(("package:", "dart:")):
                assert rel in IMPORT_MAP, rel
                changed[rel] = IMPORT_MAP[rel]
                line = f"import '{IMPORT_MAP[rel]}';"
        out.append(line)
    copy = "\n".join(out)
    path = dst / "branch_engine_copy.dart"
    path.write_text(copy, encoding="utf-8", newline="\n")
    body = lambda t: [l for l in t.split("\n") if not l.startswith("import '")]
    again = path.read_bytes().decode("utf-8")
    assert body(again) == body(src), "브랜치 엔진 사본의 본문이 원본과 다르다"
    return dict(path=str(path), source=f"{BRANCH}:{ENGINE_PATH}", source_text_sha256=sha_bytes(src.encode("utf-8")), copy_sha256=sha_file(path),
                import_lines_changed=len(changed), imports=changed, body_identical_to_branch_source=True, outside_repository=True)


def write_entry(dst):
    """진입 파일(저장소 밖) — 후보 브랜치 엔진 사본과 캡처 하네스를 잇는다."""
    path = dst / "entry.dart"
    text = ("// roi_route_51.py 가 만든 진입 파일(저장소 밖 임시 폴더) — 후보 브랜치 엔진 사본과 캡처 하네스를 잇는다.\n"
            "import 'branch_engine_copy.dart' as br;\n"
            f"import '{HARNESS.as_uri()}' as h;\n\n"
            "void main(List<String> args) {\n"
            "  h.run(args, (d, r) => br.BandNetCrnnEngine(detectorLoader: d, readerLoader: r));\n"
            "}\n")
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def run_old_harness(frames, tmp, out):
    """기존 하네스 capture_dc238_photo_input.dart — 실제 엔진에 가짜 검출기를 넣어 검출기 입력을 캡처한다(있는 그대로 실행)."""
    cases = [f for f in frames if f["png"]]
    if not cases:
        return dict(run=False, reason="지정한 k 가 없다")
    od = tmp / "old_harness"
    od.mkdir()
    spec = tmp / "old_harness_spec.json"
    spec.write_text(json.dumps(dict(out=str(od), cases=[dict(id=str(f["k"]), path=f["png"], sha256=sha_file(f["png"])) for f in cases]), indent=2), encoding="utf-8")
    t0 = time.perf_counter()
    cmd = [dart_exe(), "run", str(OLD_HARNESS), str(spec)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    assert (od / "dart_capture.json").is_file(), p.stdout[-3000:] + p.stderr[-3000:]
    shutil.copyfile(od / "dart_capture.json", out / "old_harness_dart_capture.json")
    shutil.copyfile(spec, out / "old_harness_spec.json")
    (out / "old_harness_log.txt").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
    # 기존 하네스가 디코드한 회색이 표시 프레임과 글자까지 같은지 — 큰 .bin 은 여기서만 보고 결과만 남긴다.
    gray_check = {}
    for f in cases:
        k = f["k"]
        g_old = np.fromfile(od / f"{k}_gray.bin", np.uint8)
        g_new = np.fromfile(f["gray_file"], np.uint8)
        gray_check[str(k)] = dict(gray_same_as_display=bool(np.array_equal(g_old, g_new)), old_gray_sha256=sha_file(od / f"{k}_gray.bin"),
                                  display_gray_sha256=sha_file(f["gray_file"]), shape=list(g_old.shape))
    # 회색조(채널 1) PNG 를 같은 하네스에 넣으면 엔진의 _decodeToGray 가 어떻게 읽는지 — 발견 기록용, 한 장.
    probe = None
    gray_cases = [f for f in cases if f["png_gray"]][:1]
    if gray_cases:
        gd = tmp / "old_harness_gray_png"
        gd.mkdir()
        gspec = tmp / "old_harness_gray_spec.json"
        f0 = gray_cases[0]
        gspec.write_text(json.dumps(dict(out=str(gd), cases=[dict(id=str(f0["k"]), path=f0["png_gray"], sha256=sha_file(f0["png_gray"]))]), indent=2), encoding="utf-8")
        pg = subprocess.run([dart_exe(), "run", str(OLD_HARNESS), str(gspec)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
        g_gray = np.fromfile(gd / f"{f0['k']}_gray.bin", np.uint8)
        disp = np.fromfile(f0["gray_file"], np.uint8)
        nz = disp[disp > 0]
        probe = dict(k=f0["k"], png_gray_sha256=sha_file(f0["png_gray"]), rc=pg.returncode,
                     gray_same_as_display=bool(np.array_equal(g_gray, disp)), gray_vs_display=stats(g_gray, disp),
                     decoded_over_display_median=float(np.median(g_gray[disp > 0].astype(np.float64) / nz)),
                     display_max=int(disp.max()), decoded_max=int(g_gray.max()))
    return dict(run=True, rc=p.returncode, command="dart run assets_dev/train/capture_dc238_photo_input.dart <spec>",
                dart=dart_version(), harness=str(OLD_HARNESS.relative_to(ROOT)).replace("\\", "/"), harness_sha256=sha_file(OLD_HARNESS),
                gray_check=gray_check, grayscale_png_probe=probe,
                ids=[f["k"] for f in cases], seconds=round(time.perf_counter() - t0, 1), dir=str(od))


def run_capture_harness(work_path, entry, tmp, out):
    """roi_route_capture_51.dart — 실제 현재 엔진(A)·후보 브랜치 엔진 사본(B). 모델은 --ort-worker 가 대행한다."""
    t0 = time.perf_counter()
    cmd = [dart_exe(), f"--packages={PACKAGE_CONFIG}", "run", str(entry), str(work_path)]
    p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    (out / "dart" / "harness_log.txt").write_text(" ".join(cmd) + "\n\n" + p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
    assert p.returncode == 0 and (out / "dart" / "dart_rows.jsonl").is_file(), p.stdout[-3000:] + p.stderr[-3000:]
    return dict(command="dart --packages=<repo>/.dart_tool/package_config.json run <entry.dart> <work.json>", rc=p.returncode, dart=dart_version(),
                seconds=round(time.perf_counter() - t0, 1))


def dart_version():
    p = subprocess.run([dart_exe(), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    return dict(exe=dart_exe(), version=(p.stdout + p.stderr).strip())

# ── 계약 대조·분류 ────────────────────────────────────────────────────────────────
def f32(path, shape):
    a = np.fromfile(path, "<f4")
    assert a.size == int(np.prod(shape)), (str(path), a.size, shape)
    return a.reshape(shape)


def app_rect(p, W, H):
    """BandDetector.cropRect(band_detector.dart:75~86) — 좌·위는 truncate, 오른쪽·아래는 python round, 너무 작으면 None."""
    rect = [max(0, int(p[0])), max(0, int(p[1])), min(W, int(round(p[2]))), min(H, int(round(p[3])))]
    return None if rect[2] - rect[0] < 4 or rect[3] - rect[1] < 4 else rect


def py_path(gray, det_run, rdr_run, decode_np, greedy_np, conf_of, letterbox, rect=None):
    """파이썬만으로 같은 경로를 돌린다(학습 파이프라인의 cv2 규약) — rect 가 주어지면 검출기를 건너뛴다(B)."""
    H, W = gray.shape[:2]
    o = dict(box=None, score=None, area_fraction=None, gate_pass=None, rect=rect, stage=None, text="", conf=0.0)
    if rect is None:
        lb, r, dx, dy = letterbox(gray, 640)
        t = lb.astype(np.float32) / 255
        z = det_run(t)
        box_lb, score = decode_np(z[:GRID * GRID].reshape(GRID, GRID), z[GRID * GRID:].reshape(4, GRID, GRID), STRIDE)
        p = [(box_lb[0] - dx) / r, (box_lb[1] - dy) / r, (box_lb[2] - dx) / r, (box_lb[3] - dy) / r]
        frac = (p[2] - p[0]) * (p[3] - p[1]) / (W * H)
        gate = bool(score >= CONF_GATE and frac >= MIN_FRAC)
        o.update(box_lb=box_lb, box=p, score=float(score), area_fraction=frac, gate_pass=gate, letterbox=dict(r=r, dx=dx, dy=dy),
                 detector_input=t, detector_output=z)
        if not gate:
            o["stage"] = "detector_gate"
            return o
        rect = app_rect(p, W, H)
        o["rect"] = rect
        if rect is None:
            o["stage"] = "tiny_crop"
            return o
    x0, y0, x1, y1 = rect
    crop = gray[y0:y1, x0:x1]
    u8 = cv2.resize(crop, (IN_W, IN_H))
    t = u8.astype(np.float32) / 255.0 - 0.5
    logits = rdr_run(t)
    text = greedy_np(logits)
    o.update(crop=crop, resize_u8=u8, reader_input=t, logits=logits, text=text, conf=conf_of(logits),
             stage="read" if text else "reader_blank")
    return o


def reader_contract(tag, tens, py, arm, conf_of, greedy_np, F, prefix):
    """리더 입력·출력·greedy 계약 — cv2 규약(파이썬) 대 엔진이 실제로 만든 것(Dart)."""
    in_path = tens / f"{tag}_rdr_1_in.f32"
    if not in_path.exists():
        return dict(reached=False)
    t_dart = f32(in_path, (IN_H, IN_W))
    u8_dart = np.clip(np.rint((t_dart.astype(np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    du = int(np.abs(u8_dart.astype(np.int16) - py["resize_u8"].astype(np.int16)).max())
    crop_sha = sha_bytes(np.ascontiguousarray(py["crop"]).tobytes())
    e = arm["engine"]
    raw_d = e["raw"] or ""
    F[f"{prefix}_crop_resize_within_1_level"] = bool(du <= 1)
    F[f"{prefix}_crop_sha_same"] = crop_sha == e.get("crop_sha256")
    lg_dart = f32(tens / f"{tag}_rdr_1_out.f32", (36, 11))
    t_py, cf_py = greedy_np(py["logits"]), conf_of(py["logits"])
    t_d, cf_d = greedy_np(lg_dart), conf_of(lg_dart)
    F[f"{prefix}_text_same_dart_vs_cv2_tensor"] = bool(t_py == raw_d)
    F[f"{prefix}_greedy_same_on_same_logits"] = bool(t_d == raw_d and (abs(cf_d - e["confidence"]) < 1e-6 if raw_d else True))
    return dict(reached=True,
                reader_input=dict(crop_shape=list(py["crop"].shape), crop_sha256_py=crop_sha, crop_sha256_dart=e.get("crop_sha256"),
                                  dart_file=in_path.name, dart_sha256=sha_file(in_path),
                                  cv2_sha256=sha_bytes(py["reader_input"].astype("<f4").tobytes()), uint8_max_abs_diff=du, **stats(t_dart, py["reader_input"])),
                reader_output=dict(logits_file=f"{tag}_rdr_1_out.f32", logits_sha256=sha_file(tens / f"{tag}_rdr_1_out.f32"),
                                   dart_vs_cv2_logits_max_abs=float(np.abs(py["logits"] - lg_dart).max()),
                                   text_cv2_tensor=t_py, text_dart=raw_d, conf_cv2_tensor=cf_py, conf_dart=e["confidence"],
                                   conf_diff=abs(cf_py - (e["confidence"] or 0.0)), same_logits_conf_diff=abs(cf_d - (e["confidence"] or 0.0))))


def reject_reason(arm, score=None, frac=None):
    """스캐너는 거절 사유를 밖으로 내지 않으므로 엔진 결과·판독 후 처리 기록에서 사유를 모은다(가능한 경우만).
    검출 점수·면적은 게이트를 통과하지 못한 프레임에서 Dart decode 가 돌려주지 않아 밖에서 받는다."""
    e = arm["engine"]
    if e["failure_kind"]:
        if e["failure_kind"] != "noTextFound":
            return "engine_failure:" + e["failure_kind"]
        if "roi_route" in arm:
            return "invalid_roi" if arm["roi_route"]["rect_copy_is_null"] else "reader_blank"
        d = arm.get("decode")
        if d and d["gate_pass"]:
            return "reader_blank"
        if d:
            why = []
            if score is not None and score < CONF_GATE:
                why.append("score_lt_0.25")
            if frac is not None and frac < MIN_FRAC:
                why.append("area_lt_0.02")
            return ("detector_gate:" + "+".join(why)) if why else "detector_gate:tiny_crop"
        return "no_text_found"
    post = arm.get("post_reading") or {}
    if post.get("normalized") == "unreadable":
        return "unreadable"
    if post.get("normalized") == "meter_range":
        return "meter_range:" + str(post.get("kind"))
    if post.get("validator") == "rejected":
        return "value_gate:" + str(post.get("validator_failure"))
    return "no_candidate"


def dart_classes(arm, gt, score=None, frac=None):
    """실제 스캐너 결과로 저장 행 분류 — 단일 프레임(미리보기 값 기준)과 같은 프레임 3회 재투입(확정 도달 기준)."""
    sc = arm["scanner"]
    one, three = sc["single"], sc["same_frame_x3"]
    why = reject_reason(arm, score, frac)
    if one["type"] == "ScanScanning" and one["preview_value"] is not None:
        v = int(one["preview_value"])
        single = dict(cls="exact" if v == gt else "wrong", value=v, reason=None)
    else:
        single = dict(cls="rejected", value=None, reason=why)
    if three["type"] == "ScanConfirmed":
        v = int(three["value"])
        x3 = dict(cls="exact" if v == gt else "wrong", value=v, reason=None)
    else:
        x3 = dict(cls="rejected", value=None,
                  reason=why if single["cls"] == "rejected" else ("confidence_below_0.85" if (arm["engine"]["confidence"] or 0) < READ_CONF else "no_consensus"))
    return dict(single=single, x3=x3)


def app_chain_py(o):
    """앱 체인(글자 보정 → 값 검증 → 안정화기)을 베낀 파이썬 분류 — Dart 결과와 맞추는 대조용.
    리더가 숫자만 내므로 글자 보정은 선행 0 제거뿐이고(reading_normalizer.dart:112), 값 검증은 10~900·1~3 자리, 안정화기는 3연속·평균 0.85."""
    if o is None:
        return dict(single_value=None, x3_confirmed=False, reason="not_reached")
    stage = o["stage"]
    if stage in ("detector_gate", "tiny_crop", "reader_blank"):
        return dict(single_value=None, x3_confirmed=False, reason=stage)
    text = re.sub(r"^0+(?=\d)", "", o["text"])
    if not text or not APP_SHAPE.match(text) or not (APP_MIN <= float(text) <= APP_MAX):
        return dict(single_value=None, x3_confirmed=False, reason="value_gate")
    ok = bool(o["conf"] >= READ_CONF)
    return dict(single_value=int(text), x3_confirmed=ok, reason=None if ok else "confidence_below_0.85")


def research_rule(text, conf, gt):
    """연구 자 고정값(eval_reject_stages.py: 값 10~600 정수·확신 0.85) — §49/50차 수치와 견주기용."""
    digits = bool(text) and text.isdigit()
    v = int(text) if digits else None
    inr = bool(digits and VLO <= v <= VHI)
    return dict(nonempty=bool(text), digits=digits, in_range=inr, conf_ge_threshold=bool(conf >= READ_CONF),
                value_and_conf_pass=bool(inr and conf >= READ_CONF), pass_and_equals_gt=bool(inr and conf >= READ_CONF and v == gt))


def build_row(fr, drow, tens, old, ctx):
    """한 프레임의 저장 행 — 계약 대조·두 팔 기록·분류."""
    k, (W, H), gt = fr["k"], fr["disp"], fr["gt"]
    det_run, rdr_run, decode_np, greedy_np, conf_of, letterbox = ctx
    gray = np.fromfile(fr["gray_file"], np.uint8).reshape(H, W)
    assert sha_file(fr["gray_file"]) == fr["gray_sha256"]
    A, B = drow["A_head"], drow.get("B_branch")
    F = {}
    con = dict(k=k, flags=F)
    # ── A: 전체 프레임 ──
    pa_own = py_path(gray, det_run, rdr_run, decode_np, greedy_np, conf_of, letterbox)     # cv2 경로 전부(외부 기준)
    t_dart = f32(tens / f"f{k}_A_det_1_in.f32", (640, 640))
    s = stats(t_dart, pa_own["detector_input"])
    F["detector_input_within_1_255"] = bool(s["max_abs"] <= 1 / 255 + 1e-6)
    con["A_detector_input"] = dict(dart_file=f"f{k}_A_det_1_in.f32", dart_sha256=sha_file(tens / f"f{k}_A_det_1_in.f32"),
                                   cv2_sha256=sha_bytes(pa_own["detector_input"].astype("<f4").tobytes()), **s)
    d = A.get("decode")
    F["detector_input_equals_letterbox_dart"] = bool(d and d["detector_input_equals_letterbox"])
    # 엔진이 형태 오류(unknown) 로 끝나면 하네스·연결 결함이다 — 계약 실패로 센다.
    F["A_engine_failure_only_no_text_found_or_none"] = A["engine"]["failure_kind"] in (None, "noTextFound")
    F["B_engine_failure_only_no_text_found_or_none"] = B["engine"]["failure_kind"] in (None, "noTextFound")
    F["head_detector_input_same_without_roi"] = bool(drow["head_detector_input_same_without_roi"])
    F["head_reader_input_same_without_roi"] = bool(drow["head_reader_input_same_without_roi"])
    z_dart = np.fromfile(tens / f"f{k}_A_det_1_out.f32", "<f4")
    con["A_detector_output"] = dict(dart_sha256=sha_file(tens / f"f{k}_A_det_1_out.f32"), cv2_sha256=sha_bytes(pa_own["detector_output"].astype("<f4").tobytes()),
                                    obj_max_abs=float(np.abs(z_dart[:GRID * GRID] - pa_own["detector_output"][:GRID * GRID]).max()),
                                    reg_max_abs=float(np.abs(z_dart[GRID * GRID:] - pa_own["detector_output"][GRID * GRID:]).max()),
                                    argmax_cell_same=int(z_dart[:GRID * GRID].argmax()) == int(pa_own["detector_output"][:GRID * GRID].argmax()))
    # 디코드 동치 — 같은 모델 출력(Dart 입력 텐서로 낸 것)을 Dart BandDetector.decode 와 파이썬 decode_np 가 같게 읽는가.
    lb = pa_own["letterbox"]
    box_d, score_d = decode_np(z_dart[:GRID * GRID].reshape(GRID, GRID), z_dart[GRID * GRID:].reshape(4, GRID, GRID), STRIDE)
    p_d = [(box_d[0] - lb["dx"]) / lb["r"], (box_d[1] - lb["dy"]) / lb["r"], (box_d[2] - lb["dx"]) / lb["r"], (box_d[3] - lb["dy"]) / lb["r"]]
    frac_d = (p_d[2] - p_d[0]) * (p_d[3] - p_d[1]) / (W * H)
    gate_d = bool(score_d >= CONF_GATE and frac_d >= MIN_FRAC)
    rect_d = app_rect(p_d, W, H) if gate_d else None
    same = bool(d) and gate_d == d["gate_pass"]
    if same and gate_d:      # 게이트를 통과한 경우에만 Dart decode 가 상자·점수를 갖는다(탈락하면 null).
        # 점수 허용치 1e-6: 기존 자 decode_np 의 sigmoid 는 np.exp 가 float32 로 계산되어 Dart(배정밀도)와 최대 약 2e-8 다르다.
        # 상자 좌표는 float64 로 계산되어 1e-9 안에서 같다.
        same = bool(abs(score_d - d["score"]) <= 1e-6 and max(abs(a - b) for a, b in zip(p_d, d["box"])) <= 1e-9 and rect_d == d["rect"])
    F["decode_same_on_same_outputs"] = bool(same)
    # 저장 행의 A 검출 상자·점수·면적 — 통과한 프레임은 Dart decode 값, 탈락한 프레임은 같은 모델 출력으로 파이썬 decode_np 가 낸 값.
    a_box, a_score, a_frac = ((d["box"], d["score"], d["area_fraction"]) if (d and d["gate_pass"]) else (p_d, score_d, frac_d))
    con["A_decode"] = dict(dart=d, py_same_outputs=dict(box=p_d, score=score_d, area_fraction=frac_d, gate_pass=gate_d, rect=rect_d, letterbox=lb),
                           score_abs_diff=(abs(score_d - d["score"]) if (d and d["gate_pass"]) else None),
                           box_max_abs_diff=(max(abs(a - b) for a, b in zip(p_d, d["box"])) if (d and d["gate_pass"]) else None),
                           py_cv2_tensor={q: pa_own[q] for q in ("box", "score", "area_fraction", "gate_pass", "rect")})
    if old:
        t_old = f32(Path(old["dir"]) / f"{k}_detector.f32", (640, 640))
        F["old_harness_detector_input_same"] = bool(np.array_equal(t_old, t_dart))
        F["old_harness_gray_same_as_display"] = bool(old["gray_same_as_display"])
        con["old_harness"] = dict(dir=old["dir"], detector_tensor_same_as_capture_harness=F["old_harness_detector_input_same"],
                                  gray_same_as_display=F["old_harness_gray_same_as_display"], vs_cv2=stats(t_old, pa_own["detector_input"]))
    # Dart 가 실제로 자른 경계로 파이썬을 다시 돈다 — 같은 입력에서 보는 리더 입력·출력·greedy 계약.
    dart_reached = bool(d and d["gate_pass"])
    pa = py_path(gray, det_run, rdr_run, decode_np, greedy_np, conf_of, letterbox, rect=list(d["rect"])) if dart_reached else None
    con["A_reader"] = reader_contract(f"f{k}_A", tens, pa, A, conf_of, greedy_np, F, "A") if pa else dict(reached=False)
    F["A_reader_reached_same"] = bool(con["A_reader"]["reached"] == dart_reached)
    both_gate = bool(gate_d and pa_own["gate_pass"])
    con["A_dart_vs_cv2_path"] = dict(
        detector_input_max_abs=s["max_abs"], box_max_abs_diff=max(abs(a - b) for a, b in zip(p_d, pa_own["box"])) if both_gate else None,
        rect_dart=rect_d, rect_cv2=pa_own["rect"], rect_same=(rect_d == pa_own["rect"]) if both_gate else None, gate_same=gate_d == pa_own["gate_pass"],
        text_same=(A["engine"]["raw"] or "") == pa_own["text"], conf_dart=A["engine"]["confidence"], conf_cv2=pa_own["conf"],
        conf_diff=abs((A["engine"]["confidence"] or 0.0) - pa_own["conf"]))
    # ── B: 가이드 ROI ──
    rb = fr["roi_branch_py"]
    pb = (py_path(gray, det_run, rdr_run, decode_np, greedy_np, conf_of, letterbox, rect=[rb["x0"], rb["y0"], rb["x1"], rb["y1"]])
          if rb["valid"] else None)
    rr_ = B["roi_route"]
    F["dart_guide_equals_python"] = bool(drow["dart_guide_equals_python_guide"])
    F["B_rect_same_py_vs_dart_copy"] = [rb["x0"], rb["y0"], rb["x1"], rb["y1"]] == rr_["rect_copy"] and rb["valid"] == (not rr_["rect_copy_is_null"])
    F["B_engine_crop_equals_rect"] = bool(rr_["engine_crop_equals_rect_copy_region"])
    F["B_detector_never_called"] = bool(rr_["detector_never_called"])
    con["B_roi"] = dict(py=rb, dart_rect_copy=rr_["rect_copy"], rect_49=[fr["roi49"][q] for q in ("x0", "y0", "x1", "y1")])
    con["B_reader"] = reader_contract(f"f{k}_B", tens, pb, B, conf_of, greedy_np, F, "B") if pb else dict(reached=False)
    con["B_dart_vs_cv2_path"] = dict(text_same=(B["engine"]["raw"] or "") == (pb["text"] if pb else ""), conf_dart=B["engine"]["confidence"],
                                     conf_cv2=pb["conf"] if pb else None, conf_diff=abs((B["engine"]["confidence"] or 0.0) - (pb["conf"] if pb else 0.0)))
    # ── 분류(Dart 실제 결과)와 파이썬 대조 ──
    ca, cb = dart_classes(A, gt, a_score, a_frac), dart_classes(B, gt)
    ach, bch = app_chain_py(pa_own), app_chain_py(pb)
    con["A_dart_vs_cv2_path"].update(single_value_same=ca["single"]["value"] == ach["single_value"], x3_same=(ca["x3"]["cls"] != "rejected") == ach["x3_confirmed"])
    con["B_dart_vs_cv2_path"].update(single_value_same=cb["single"]["value"] == bch["single_value"], x3_same=(cb["x3"]["cls"] != "rejected") == bch["x3_confirmed"])
    ea, eb = A["engine"], B["engine"]
    raw_a, raw_b = ea["raw"] or "", eb["raw"] or ""
    conf_a, conf_b = ea["confidence"] or 0.0, eb["confidence"] or 0.0
    gate_reason = None
    if not (d and d["gate_pass"]):
        gate_reason = "+".join(w for w, ok in (("score_lt_0.25", a_score < CONF_GATE), ("area_lt_0.02", a_frac < MIN_FRAC)) if ok)
    elif d and d["gate_pass"] and d["rect"] is None:
        gate_reason = "tiny_crop"
    r49 = fr["roi49"]
    row = dict(k=k, id=fr["id"], corpus=fr["corpus"], gt=gt, label_source=fr["label_source"], stratum_49=fr["stratum_49"], disp=[W, H],
               photo_sha256=fr["photo_sha256"], frame_gray_sha256=fr["gray_sha256"],
               roi=dict(normalized=fr["roi_py"], rect_branch=[rb["x0"], rb["y0"], rb["x1"], rb["y1"]], rect_49=[r49["x0"], r49["y0"], r49["x1"], r49["y1"]],
                        branch_differs_from_49=[rb["x0"], rb["y0"], rb["x1"], rb["y1"]] != [r49["x0"], r49["y0"], r49["x1"], r49["y1"]]),
               human_band=fr["human_band"], band_frac_in_roi_49=fr["band_frac_in_roi_49"],
               A=dict(box=a_box, score=a_score, area_fraction=a_frac, gate_pass=bool(d and d["gate_pass"]), gate_reason=gate_reason, rect=d["rect"] if d else None,
                      py_box_cv2_tensor=pa_own["box"], py_rect_cv2_tensor=pa_own["rect"], py_gate_pass_cv2_tensor=pa_own["gate_pass"],
                      crop_w=ea["crop_w"], crop_h=ea["crop_h"], crop_sha256=ea.get("crop_sha256"),
                      detector_input_sha256=con["A_detector_input"]["dart_sha256"], detector_output_sha256=con["A_detector_output"]["dart_sha256"],
                      reader_input_sha256=con["A_reader"].get("reader_input", {}).get("dart_sha256"), logits_sha256=con["A_reader"].get("reader_output", {}).get("logits_sha256"),
                      detector_calls=A["detector_model"]["calls"], raw=raw_a, conf=ea["confidence"], per_char_confidence=ea["per_char_confidence"],
                      engine_failure_kind=ea["failure_kind"], single=ca["single"], x3=ca["x3"], research_rule=research_rule(raw_a, conf_a, gt)),
               B=dict(roi_valid=rb["valid"], rect=[rb["x0"], rb["y0"], rb["x1"], rb["y1"]], crop_w=eb["crop_w"], crop_h=eb["crop_h"], crop_sha256=eb.get("crop_sha256"),
                      reader_input_sha256=con["B_reader"].get("reader_input", {}).get("dart_sha256"), logits_sha256=con["B_reader"].get("reader_output", {}).get("logits_sha256"),
                      detector_calls=B["detector_model"]["calls"], raw=raw_b, conf=eb["confidence"], per_char_confidence=eb["per_char_confidence"],
                      engine_failure_kind=eb["failure_kind"], single=cb["single"], x3=cb["x3"], research_rule=research_rule(raw_b, conf_b, gt)),
               py_cv2_path=dict(A=dict(stage=pa_own["stage"], text=pa_own["text"], conf=pa_own["conf"], box=pa_own["box"], rect=pa_own["rect"], gate_pass=pa_own["gate_pass"]),
                                B=dict(stage=pb["stage"], text=pb["text"], conf=pb["conf"]) if pb else None),
               contract=con)
    row["diff"] = dict(raw_differs=raw_a != raw_b, single_cls=[ca["single"]["cls"], cb["single"]["cls"]], x3_cls=[ca["x3"]["cls"], cb["x3"]["cls"]],
                       differs=raw_a != raw_b or ca["single"]["cls"] != cb["single"]["cls"] or ca["x3"]["cls"] != cb["x3"]["cls"])
    row["contract_ok"] = all(F.values())
    return row

def stored_bundle_check(frames, rows):
    """10-10 저장 행 deploy_onnx/parity_full.jsonl(번들 ONNX e2e 파리티, Datumo 2,504장) 과의 대조. 저장 행의 입력은 cv2 회색이라
    49/50차 표시 프레임과 같은 입력은 아니어서 재실행을 대신할 수 없다 — A 의 판정·raw·검출 점수가 저장 행과 같은지와
    두 회색 변환의 차이만 기록한다(같은 번들로 읽은 외부 기준)."""
    path = HERE / "deploy_onnx" / "parity_full.jsonl"
    if not path.is_file():
        return dict(run=False, reason=f"{path.name} 이 없다")
    stored = {j["id"]: j for j in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}
    gray_of = {f["k"]: f for f in frames}
    out_rows, matched, agree, verdict_agree = [], 0, 0, 0
    for r in rows:
        f = gray_of[r["k"]]
        s = stored.get(f["id"])
        if not s:
            continue
        matched += 1
        verdict, pred, score = s["ort"]
        mine_verdict = "det" if not r["A"]["gate_pass"] else ("blank" if not r["A"]["raw"] else "read")
        g_cv = cv2.imread(f["photo_path"], cv2.IMREAD_GRAYSCALE)
        g_pil = np.fromfile(f["gray_file"], np.uint8).reshape(f["disp"][1], f["disp"][0])
        same_shape = g_cv is not None and g_cv.shape == g_pil.shape
        out_rows.append(dict(k=r["k"], id=f["id"], exif_orientation=f["exif_orientation"], stored_ort=s["ort"], stored_torch=s["torch"],
                             A_raw=r["A"]["raw"], A_gate_pass=r["A"]["gate_pass"], A_score=r["A"]["score"], A_verdict=mine_verdict,
                             verdict_same=verdict == mine_verdict, text_same=pred == (r["A"]["raw"] or ""),
                             score_diff=None if r["A"]["score"] is None else abs(score - r["A"]["score"]),
                             gray_cv2_vs_pil=stats(g_cv, g_pil) if same_shape else dict(same_shape=False, cv2_shape=None if g_cv is None else list(g_cv.shape))))
        agree += int(pred == (r["A"]["raw"] or ""))
        verdict_agree += int(verdict == mine_verdict)
    return dict(run=True, path=str(path.relative_to(ROOT)).replace("\\", "/"), sha256=sha_file(path), n_stored=len(stored), n_matched=matched,
                text_agree=agree, verdict_agree=verdict_agree, rows=out_rows)


# ── 집계·판·자기 검사 ────────────────────────────────────────────────────────────
CLS = ("exact", "wrong", "rejected")
CRITERIA = ("single", "x3")


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def agg(rows, crit):
    """한 분류 기준(single| x3)의 두 팔 결과·A→B 전이·거절 사유."""
    out = dict(n=len(rows))
    for arm in ("A", "B"):
        c = Counter(r[arm][crit]["cls"] for r in rows)
        out[arm] = {q: int(c.get(q, 0)) for q in CLS}
    tr = Counter(f"{r['A'][crit]['cls']}->{r['B'][crit]['cls']}" for r in rows)
    out["transition_A_to_B"] = dict(sorted(tr.items()))
    out["raw_differs"] = int(sum(r["diff"]["raw_differs"] for r in rows))
    out["research_rule_pass_and_equals_gt"] = {arm: int(sum(r[arm]["research_rule"]["pass_and_equals_gt"] for r in rows)) for arm in ("A", "B")}
    out["reasons"] = {arm: dict(sorted(Counter(r[arm][crit]["reason"] for r in rows if r[arm][crit]["reason"]).items())) for arm in ("A", "B")}
    out["values"] = [dict(k=r["k"], gt=r["gt"], A=r["A"][crit]["cls"] if r["A"][crit]["value"] is None else r["A"][crit]["value"],
                          B=r["B"][crit]["cls"] if r["B"][crit]["value"] is None else r["B"][crit]["value"]) for r in rows]
    return out


def differences(rows):
    """결합 가능한 A/B 차이 — 두 팔의 raw 또는 분류가 다른 행."""
    return [dict(k=r["k"], id=r["id"], corpus=r["corpus"], gt=r["gt"],
                 A=dict(raw=r["A"]["raw"], conf=r["A"]["conf"], gate_pass=r["A"]["gate_pass"], gate_reason=r["A"]["gate_reason"], single=r["A"]["single"], x3=r["A"]["x3"], box=r["A"]["box"]),
                 B=dict(raw=r["B"]["raw"], conf=r["B"]["conf"], single=r["B"]["single"], x3=r["B"]["x3"]),
                 rect_A=r["A"]["rect"], rect_B=r["B"]["rect"], band_frac_in_roi_49=r["band_frac_in_roi_49"])
            for r in rows if r["diff"]["differs"]]


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def make_panels(rows, out, tens, frames):
    """결과 차이 판(≤4). 한 판 = 원본(주석 없음) · 주석 원본(노랑=가이드 ROI, 빨강=A 검출 상자) · A 실제 입력 · B 실제 입력
    (엔진이 만든 리더 입력 텐서를 uint8 로 되돌림). 무엇이 날짜·시간인지는 이름 붙이지 않는다 — 눈 판단은 리뷰어 몫."""
    dif = [r for r in rows if r["diff"]["differs"]]

    def rank(r):
        a, b = r["A"]["single"]["cls"], r["B"]["single"]["cls"]
        if b == "exact":                                   # ① 후보 경로가 맞춘 행
            return (0, 0, r["k"])
        if a != "rejected" and b == "rejected":            # ② 현재 경로는 값을 내고 후보 경로는 거절한 행
            return (1, 0, r["k"])
        if b == "wrong":                                   # ③ 후보 경로 오답 — 확신이 높은 것부터
            return (2, -(r["B"]["conf"] or 0.0), r["k"])
        return (3, r["k"], r["k"])
    pick = sorted(dif, key=rank)[:MAX_PANELS]
    pd = out / "panels"
    (pd / "inputs").mkdir(parents=True)
    gray_of = {f["k"]: f for f in frames}
    f_big, f_mid, f_small = _font(20), _font(14), _font(12)
    WHITE, GREY, YELLOW, RED = (255, 255, 255), (170, 170, 170), (255, 230, 0), (255, 60, 60)
    man = []

    def show(c):
        text = c["cls"] if c["value"] is None else f"{c['cls']} value {c['value']}"
        return text + (f" (reason: {c['reason']})" if c["reason"] else "")

    def cf(v):
        return "n/a" if v is None else f"{v:.4f}"
    for n, r in enumerate(pick, 1):
        k = r["k"]
        W, H = r["disp"]
        gray = np.fromfile(gray_of[k]["gray_file"], np.uint8).reshape(H, W)
        s = min(520 / W, 640 / H)
        small = Image.fromarray(gray).convert("RGB").resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)
        anno = small.copy()
        d = ImageDraw.Draw(anno)

        def box(b, col, w):
            if b:
                d.rectangle([b[0] * s, b[1] * s, b[2] * s, b[3] * s], outline=col, width=w)
        box(r["roi"]["rect_branch"], YELLOW, 3)
        box(r["A"]["box"], RED, 2)
        tiles, inputs = {}, {}
        for arm in ("A", "B"):
            p = tens / f"f{k}_{arm}_rdr_1_in.f32"
            if p.exists():
                t = f32(p, (IN_H, IN_W))
                u8 = np.clip(np.rint((t.astype(np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
                name = f"p{n}_{arm}_input_144x96.png"
                Image.fromarray(u8).save(pd / "inputs" / name)
                inputs[name] = sha_file(pd / "inputs" / name)
                tiles[arm] = Image.fromarray(u8).convert("RGB").resize((IN_W * 3, IN_H * 3), Image.NEAREST)
            else:
                tiles[arm] = Image.new("RGB", (IN_W * 3, IN_H * 3), (60, 60, 60))
        for name, im in ((f"p{n}_original_unannotated.png", small), (f"p{n}_original_annotated.png", anno)):
            im.save(pd / "inputs" / name)
            inputs[name] = sha_file(pd / "inputs" / name)
        A, B = r["A"], r["B"]
        rb = r["roi"]["rect_branch"]
        gate = f" ({A['gate_reason']})" if A["gate_reason"] else ""
        lines = [
            f"51 p{n}  {r['corpus']}  k={k}  id ...{r['id'][-28:]}",
            f"display frame {W}x{H} | gt {r['gt']} | human band fully inside guide: {r['band_frac_in_roi_49'] == 1.0}",
            "below: same frame, yellow = guide ROI, red = A detector box",
            f"guide ROI x {rb[0]}..{rb[2]}  y {rb[1]}..{rb[3]}",
            "A  current engine: full frame -> detector -> gate -> reader",
            f"   score {A['score']:.4f}  area {A['area_fraction']:.4f}  gate {A['gate_pass']}{gate}",
            f"   box {[round(v, 1) for v in A['box']]}   crop {A['crop_w']}x{A['crop_h']}",
            f"   raw '{A['raw']}'  conf {cf(A['conf'])}",
            f"   single frame: {show(A['single'])}",
            f"   same frame x3: {show(A['x3'])}",
            "B  candidate branch: guide ROI -> reader (no detector)",
            f"   rect x {B['rect'][0]}..{B['rect'][2]}  y {B['rect'][1]}..{B['rect'][3]}   crop {B['crop_w']}x{B['crop_h']}",
            f"   raw '{B['raw']}'  conf {cf(B['conf'])}",
            f"   single frame: {show(B['single'])}",
            f"   same frame x3: {show(B['x3'])}",
        ]
        tw = IN_W * 3 + 20 + 640
        y0 = 60
        canvas = Image.new("RGB", (small.width + 20 + tw + 20, y0 + small.height * 2 + 60), (24, 24, 24))
        dc = ImageDraw.Draw(canvas)
        dc.text((12, 10), lines[0], fill=WHITE, font=f_big)
        dc.text((12, 38), lines[1], fill=GREY, font=f_small)
        canvas.paste(small, (10, y0))
        canvas.paste(anno, (10, y0 + small.height + 24))
        dc.text((10, y0 + small.height + 6), lines[2], fill=GREY, font=f_small)
        x1 = small.width + 30
        dc.text((x1, y0), "top left: original (unannotated)", fill=GREY, font=f_small)
        dc.text((x1, y0 + 20), lines[3], fill=YELLOW, font=f_mid)
        ya, yb = y0 + 72, y0 + 72 + IN_H * 3 + 40
        dc.text((x1, ya - 18), "A input (reader input tensor, x3)", fill=RED, font=f_mid)
        canvas.paste(tiles["A"], (x1, ya))
        dc.text((x1, yb - 18), "B input (reader input tensor, x3)", fill=YELLOW, font=f_mid)
        canvas.paste(tiles["B"], (x1, yb))
        for j, line in enumerate(lines[4:]):
            dc.text((x1, yb + IN_H * 3 + 30 + j * 22), line, fill=WHITE, font=f_mid)
        name = f"p{n}_k{k:02d}_{r['corpus']}.png"
        canvas.save(pd / name)
        man.append(dict(panel=name, png_sha256=sha_file(pd / name), k=k, id=r["id"], corpus=r["corpus"], gt=r["gt"], inputs=inputs,
                        A_single=A["single"]["cls"], B_single=B["single"]["cls"], A_x3=A["x3"]["cls"], B_x3=B["x3"]["cls"]))
    return dict(n=len(man), manifest=man,
                selection="difference frames; priority B exact > A value & B rejected > B wrong by descending B confidence > rest by k")


def selftest_flags(st):
    """셀프테스트(모델 없음, 고정 출력)에서 참이어야 하는 것들."""
    head, br, inv = st["head_ignores_roi"], st["branch_roi_route"], st["branch_invalid_roi"]
    noroi = st["branch_without_roi_uses_detector"]
    return dict(
        head_calls_detector_with_roi=head["detector_calls_with_roi"] > 0,
        head_detector_input_same_with_and_without_roi=head["detector_input_same_with_and_without_roi"],
        head_reader_input_same_with_and_without_roi=head["reader_input_same_with_and_without_roi"],
        head_crop_is_detector_box_not_guide=head["crop_is_detector_box_not_guide"],
        head_detector_input_equals_letterbox=st["head_detector_input_equals_letterbox"]["detector_input_equals_letterbox"],
        roi_rect_copy_verbatim_in_branch_source=st.get("roi_rect_copy_verbatim_in_branch_source") is True,
        branch_detector_never_called_with_roi=br["detector_never_called"],
        branch_crop_equals_guide_region=br["engine_crop_equals_guide_region"],
        branch_reader_input_equals_expected=br["reader_input_equals_expected_guide_region"],
        branch_without_roi_calls_detector=noroi["detector_called"],
        branch_without_roi_detector_input_equals_head=noroi["detector_input_equals_head"],
        branch_without_roi_reader_input_equals_head=noroi["reader_input_equals_head"],
        branch_invalid_roi_all_no_text_found=inv["all_no_text_found"],
        branch_invalid_roi_no_model_calls=all(c["detector_calls"] == 0 and c["reader_calls"] == 0 for c in inv["cases"].values()),
        branch_invalid_roi_scanner_no_preview=all(c["scanner_single_preview"] is None for c in inv["cases"].values()),
    )


def selfcheck(res, rows):
    """올리기 전에 자기 표를 다시 읽는다 — 합계·전이·차이 수·판 수가 서로 맞아야 한다."""
    n = res["n"]
    assert len(rows) == n, (len(rows), n)
    for crit in CRITERIA:
        o = res["overall"][crit]
        for arm in ("A", "B"):
            assert sum(o[arm].values()) == n, (crit, arm, o[arm])
        assert sum(o["transition_A_to_B"].values()) == n, (crit, o["transition_A_to_B"])
        for cls in CLS:
            assert sum(v for key, v in o["transition_A_to_B"].items() if key.startswith(cls + "->")) == o["A"][cls], (crit, cls)
            assert sum(v for key, v in o["transition_A_to_B"].items() if key.endswith("->" + cls)) == o["B"][cls], (crit, cls)
    assert len(res["differences"]) == sum(r["diff"]["differs"] for r in rows)
    assert len(res["panels"]["manifest"]) <= MAX_PANELS and len(res["panels"]["manifest"]) <= len(res["differences"])
    assert all(c["k"] in {d["k"] for d in res["differences"]} for c in res["panels"]["manifest"])
    assert sum(t["single"]["n"] for t in res["by_corpus"].values()) == n
    assert sum(t["single"]["n"] for t in res["by_stratum"].values()) == n
    for crit in CRITERIA:                       # 층별 합계가 전체 합계와 같다
        for cls in CLS:
            assert sum(t[crit]["A"][cls] for t in res["by_corpus"].values()) == res["overall"][crit]["A"][cls]
            assert sum(t[crit]["B"][cls] for t in res["by_corpus"].values()) == res["overall"][crit]["B"][cls]
            assert sum(t[crit]["A"][cls] for t in res["by_stratum"].values()) == res["overall"][crit]["A"][cls]
            assert sum(t[crit]["B"][cls] for t in res["by_stratum"].values()) == res["overall"][crit]["B"][cls]
    return dict(ok=True, n=n)


def run(args):
    t0 = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "dart").mkdir()
    (out / "work").mkdir()
    tens = out / "work" / "tensors"
    tens.mkdir()
    tmp = Path(tempfile.mkdtemp(prefix="roi51_"))
    print("out", out, "| tmp", tmp, flush=True)
    src = git_sources()
    assert src["shared_all_same"] and src["engine_head_is_worktree"] and src["engine_branch_differs"], src
    models = {name: dict(path=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=sha_file(p), bytes=p.stat().st_size)
              for name, p in (("detector", DET), ("reader", RDR))}
    frames, fg = prepare_frames(args, out, tmp)
    br = branch_copy(tmp / "dart")
    entry = write_entry(tmp / "dart")
    old = None if args.skip_old_harness else run_old_harness(frames, tmp, out)
    work = dict(out=str(out / "dart"), tensors=str(tens), python=[sys.executable, "-B", "-u", str(Path(__file__).resolve())],
                harness_source=str(HARNESS), branch_source=br["path"],
                frames=[dict(k=f["k"], gray=f["gray_file"], width=f["disp"][0], height=f["disp"][1], roi_py=f["roi_py"], tensors=str(tens), keep_crop=False)
                        for f in frames])
    work_path = out / "work" / "work.json"
    work_path.write_text(json.dumps(work, indent=2), encoding="utf-8")
    cap = run_capture_harness(work_path, entry, tmp, out)
    drows = {r["k"]: r for r in (json.loads(l) for l in (out / "dart" / "dart_rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    assert [r["k"] for r in drows.values()] == [f["k"] for f in frames]
    selftest = json.loads((out / "dart" / "dart_selftest.json").read_text(encoding="utf-8"))
    dart_run = json.loads((out / "dart" / "dart_run.json").read_text(encoding="utf-8"))
    shutil.copyfile(br["path"], out / "dart" / "branch_engine_copy.dart.txt")
    shutil.copyfile(entry, out / "dart" / "entry.dart.txt")
    if old:
        od = out / "old_harness"
        od.mkdir()
        keep = {}
        for p in sorted(Path(old["dir"]).iterdir()):
            if p.suffix in (".f32", ".json"):
                shutil.copyfile(p, od / p.name)
            keep[p.name] = dict(sha256=sha_file(p), bytes=p.stat().st_size, kept=p.suffix in (".f32", ".json"))
        old["files"] = keep
        old["dir"] = str(od)
    import onnxruntime as ort
    from eval_reject_stages import conf_of
    from export_deploy_onnx import decode_np, greedy_np
    from train_band import letterbox
    det = ort.InferenceSession(str(DET), providers=["CPUExecutionProvider"])
    rdr = ort.InferenceSession(str(RDR), providers=["CPUExecutionProvider"])
    det_run = lambda t: np.concatenate([a.reshape(-1) for a in det.run(None, {"image": t[None, None].astype(np.float32)})])
    rdr_run = lambda t: rdr.run(None, {"crop": t[None, None].astype(np.float32)})[0][0]
    ctx = (det_run, rdr_run, decode_np, greedy_np, conf_of, letterbox)
    old_of = (lambda k: None if not old or k not in old["ids"] else
              dict(dir=old["dir"], gray_same_as_display=old["gray_check"][str(k)]["gray_same_as_display"]))
    rows = [build_row(f, drows[f["k"]], tens, old_of(f["k"]), ctx) for f in frames]
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(jsonable(r), ensure_ascii=False) + "\n")
    st_flags = selftest_flags(selftest)
    corpuses = sorted({r["corpus"] for r in rows})
    strata = sorted({r["stratum_49"] for r in rows})
    diffs = differences(rows)
    res = jsonable(dict(
        scope="51차 — 앱 번들 ONNX(고정)에서 현재 전체 프레임 경로(A) 와 후보 브랜치 ROI 우회 경로(B) 의 오프라인 비교. 학습·앱 변경·문턱 변경 없음.",
        design=dict(A="현재 체크아웃 BandNetCrnnEngine: 전체 프레임 letterbox 640 → 번들 검출기 → 게이트(0.25·0.02) → 크롭 → 144×96 → 번들 리더 → CTC greedy",
                    B="후보 브랜치(8b17b4a) 엔진 사본: frame.roi 검증 → _roiRect 네 변 반올림 → 크롭 → 144×96 → 같은 번들 리더 → CTC greedy (검출기 호출 없음)",
                    frames="49차 수정 산출 rows_fixed.jsonl 24행 같은 순서·표시 프레임(EXIF 적용 회색)·정답 — 정답은 채점에만 썼다",
                    roi="표시 프레임 W/H 로 NormalizedRect.guideBoxFor 을 부른 것(기존 사진에 소급 적용한 진단) — 실제 앱 가이드 촬영이 아니다",
                    single="실제 GlucoseScanner 에 같은 프레임을 1회 넣은 결과(미리보기 값/거절) — 앱은 단일 프레임으로 확정하지 않는다",
                    x3="같은 정지 프레임을 3회 넣은 결과(사진 가져오기와 같은 재투입) — 실제 스캐너 프레임 합의가 아니므로 운영 확정이 아니다",
                    value_rules="앱: 10~900 mg/dL·1~3 자리(glucose_validator.dart) · 연구 자: 10~600·확신 0.85(eval_reject_stages.py)"),
        models=models, sources=src, frames=fg, branch_copy=br, dart=dict(capture=cap, run=dart_run, harness_sha256=sha_file(HARNESS)),
        old_harness=old, ort=dict(version=ort.__version__, providers=det.get_providers(), numpy=np.__version__, cv2=cv2.__version__, python=platform.python_version()),
        selftest=dict(flags=st_flags, passed=all(st_flags.values()), result=selftest),
        contract=dict(ok=all(r["contract_ok"] for r in rows) and all(st_flags.values()), rows_ok=sum(r["contract_ok"] for r in rows), n=len(rows),
                      failed_flags={f"{r['k']}:{name}": False for r in rows for name, v in r["contract"]["flags"].items() if not v},
                      n_flags_per_frame=len(rows[0]["contract"]["flags"])),
        n=len(rows), overall={crit: agg(rows, crit) for crit in CRITERIA},
        by_corpus={c: {crit: agg([r for r in rows if r["corpus"] == c], crit) for crit in CRITERIA} for c in corpuses},
        by_stratum={s: {crit: agg([r for r in rows if r["stratum_49"] == s], crit) for crit in CRITERIA} for s in strata},
        roi_rect=dict(branch_differs_from_49=[r["k"] for r in rows if r["roi"]["branch_differs_from_49"]],
                      values=[dict(k=r["k"], disp=r["disp"], branch=r["roi"]["rect_branch"], r49=r["roi"]["rect_49"]) for r in rows]),
        differences=diffs, panels=make_panels(rows, out, tens, frames),
        stored_bundle_parity=stored_bundle_check(frames, rows),
        dart_vs_cv2_path=dict(
            note="실제 경로(Dart 텐서) 와 cv2 규약 경로가 각자의 전처리로 낸 결과의 차이 — 계약 실패가 아니라 기록이다",
            A=dict(rect_same=[r["k"] for r in rows if r["contract"]["A_dart_vs_cv2_path"]["rect_same"] is True],
                   rect_differs=[r["k"] for r in rows if r["contract"]["A_dart_vs_cv2_path"]["rect_same"] is False],
                   gate_differs=[r["k"] for r in rows if not r["contract"]["A_dart_vs_cv2_path"]["gate_same"]],
                   text_same=sum(bool(r["contract"]["A_dart_vs_cv2_path"]["text_same"]) for r in rows),
                   text_differs=[r["k"] for r in rows if not r["contract"]["A_dart_vs_cv2_path"]["text_same"]],
                   box_max_abs_diff_max=max((r["contract"]["A_dart_vs_cv2_path"]["box_max_abs_diff"] or 0.0) for r in rows),
                   conf_diff_max=max(r["contract"]["A_dart_vs_cv2_path"]["conf_diff"] for r in rows),
                   conf_diff_gt_0_01=[r["k"] for r in rows if r["contract"]["A_dart_vs_cv2_path"]["conf_diff"] > 0.01],
                   single_value_differs=[r["k"] for r in rows if not r["contract"]["A_dart_vs_cv2_path"]["single_value_same"]],
                   x3_differs=[r["k"] for r in rows if not r["contract"]["A_dart_vs_cv2_path"]["x3_same"]]),
            B=dict(text_same=sum(bool(r["contract"]["B_dart_vs_cv2_path"]["text_same"]) for r in rows),
                   text_differs=[r["k"] for r in rows if not r["contract"]["B_dart_vs_cv2_path"]["text_same"]],
                   conf_diff_max=max(r["contract"]["B_dart_vs_cv2_path"]["conf_diff"] for r in rows),
                   conf_diff_gt_0_01=[r["k"] for r in rows if r["contract"]["B_dart_vs_cv2_path"]["conf_diff"] > 0.01],
                   single_value_differs=[r["k"] for r in rows if not r["contract"]["B_dart_vs_cv2_path"]["single_value_same"]],
                   x3_differs=[r["k"] for r in rows if not r["contract"]["B_dart_vs_cv2_path"]["x3_same"]])),
        limits=["24장(코퍼스별 최대 12)이라 짝 비교일 뿐 통계적 성적이 아니다.",
                "ROI 는 정지 사진의 표시 프레임에 가이드를 소급 적용한 진단이다 — 실제 앱 가이드 촬영·실제 카메라 종횡비와 다르다.",
                "단일 프레임 결과는 미리보기 값이며, 같은 프레임 3회 재투입은 실제 프레임 합의가 아니다 — 운영 확정으로 쓰지 않는다.",
                "모델은 호스트 onnxruntime CPU 로 돌렸다 — 단말 ONNX Runtime 의 부동소수 차이는 재지 않았다.",
                "기존 하네스는 지정한 k 의 검출기 입력만 캡처한다(전체 프레임 아님)."],
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), harness_sha256=sha_file(HARNESS), old_harness_sha256=sha_file(OLD_HARNESS),
                           rows_sha256=sha_file(out / "rows.jsonl"), work_json_sha256=sha_file(work_path),
                           dart_rows_sha256=sha_file(out / "dart" / "dart_rows.jsonl"), dart_selftest_sha256=sha_file(out / "dart" / "dart_selftest.json")),
        environment=dict(python=platform.python_version(), dart=dart_run.get("dart_version"), machine=platform.machine(), tmp=str(tmp)),
        seconds=None))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    chk = selfcheck(res, rows)
    res["selfcheck"] = chk
    (out / "roi51.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print("gate | models", {k: v["sha256"][:12] for k, v in models.items()}, "| frames", fg["n"], "| seconds", res["seconds"], flush=True)
    print("selftest", st_flags, flush=True)
    print("contract ok", res["contract"]["ok"], "rows_ok", res["contract"]["rows_ok"], "/", res["contract"]["n"], "failed", res["contract"]["failed_flags"], flush=True)
    print("contract failed flags by name", dict(Counter(n.split(":", 1)[1] for n in res["contract"]["failed_flags"])), flush=True)
    print("dart vs cv2 path A", json.dumps(res["dart_vs_cv2_path"]["A"], ensure_ascii=False), flush=True)
    print("dart vs cv2 path B", json.dumps(res["dart_vs_cv2_path"]["B"], ensure_ascii=False), flush=True)
    oh = res["old_harness"] or {}
    print("old harness", {q: oh[q] for q in ("rc", "seconds", "ids", "gray_check", "grayscale_png_probe") if q in oh}, flush=True)
    for crit in CRITERIA:
        o = res["overall"][crit]
        print(crit, "A", o["A"], "B", o["B"], "transition", o["transition_A_to_B"], "raw_differs", o["raw_differs"], flush=True)
        print("   reasons A", o["reasons"]["A"], "| B", o["reasons"]["B"], flush=True)
        print("   values", [(v["k"], v["gt"], v["A"], v["B"]) for v in o["values"]], flush=True)
    print("differences", [d["k"] for d in diffs], "| panels", [p["k"] for p in res["panels"]["manifest"]], flush=True)
    print("roi rect branch != 49 at k", res["roi_rect"]["branch_differs_from_49"], flush=True)
    sb = res["stored_bundle_parity"]
    if sb.get("run"):
        print("stored parity_full.jsonl: matched", sb["n_matched"], "text agree", sb["text_agree"], "verdict agree", sb["verdict_agree"], flush=True)
        for x in sb["rows"]:
            print("   k", x["k"], "exif", x["exif_orientation"], "stored", x["stored_ort"], "A", x["A_raw"], x["A_score"], "gray cv2 vs pil", x["gray_cv2_vs_pil"], flush=True)
    print("out", out / "roi51.json", sha_file(out / "roi51.json")[:16], flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--ort-worker":
        ort_worker(sys.argv[2])
    else:
        ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        ap.add_argument("action", choices=["run"])
        ap.add_argument("--src", type=Path, required=True, help="49차 수정 산출 폴더(rows_fixed.jsonl)")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--frames", type=int, default=0, help="앞에서부터 N 장만(스모크·0 은 전부)")
        ap.add_argument("--old-harness-frames", default="1,2,9,14", help="기존 하네스로 검출기 입력을 캡처할 k(쉼표 목록)")
        ap.add_argument("--skip-old-harness", action="store_true")
        a = ap.parse_args()
        a.src, a.out = a.src.resolve(), a.out.resolve()
        a.old_frames = [int(v) for v in a.old_harness_frames.split(",") if v.strip()]
        run(a)
