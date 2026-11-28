# 끝단 측정 — BandNet 검출기 × CRNN 리더를 실촬 전사진으로 잰다.
#
# 사람 지시(2026-10-03): "끝단 측정해보자". 옛 eval_e2e_real.py 는 폐기된
# YOLOX 계열 + GM 화면 크롭(배포에 없는 오라클) 전제라 못 쓴다 — 이 자는
# **배포 경로 그대로** 잰다: 원본 사진 → BandNet(전체사진 입력) → 상자
# (conf·스케일 게이트) → 리더 크롭 규약(reader_crnn.BandCrops 와 동일:
# grayscale → resize 144×96 → /255−0.5) → CTC greedy → 값.
#
# 채점 정답은 labels.jsonl 의 reading(값)이다 — 밴드 박스 라벨이 필요
# 없어 2,512장 전량에서 잰다(사람 질문 "왜 223장만"의 답이 이 경로).
#
# 실패 분류: det(검출 실패: conf/게이트) / blank(리더 빈 출력) /
# wrong(오독) / right. 비숫자 GT(HI/LO 등)는 skip 으로 센다.
#
# 사용:
#   python eval_e2e_bandnet.py                       # tg 기본
#   python eval_e2e_bandnet.py --ckpt_det band_out/tone/atone_tf640w15 --tag tf
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from band_net import BandNet, decode
from reader_crnn import CRNN, IN_H, IN_W, NUM_CLASSES, decode_greedy, decode_beam
from train_band import letterbox
from gt_corrections import REGISTRY, load_corrections, resolve_reading

HERE = Path(__file__).resolve().parent
DATUMO = HERE.parent / "upstream" / "datumo"

# 90° 회전 사진 — 사람 선언(2026-10-04 "애당초 모델에 90도돌아간건
# 보여주지도않았잖아")으로 평가에서 제외한다. 2026-10-05 시각 재확인
# (_diag/rot5_check.png, 5장 전부 90°) + 같은 날 사람 지적으로 283 추가
# (B판 감안 — 어두운 노출이라 1차 시각 검증이 정방향으로 오판했다.
# ±90° 회전본 병치 시험 _diag/rot_ab_283_1709.png 로 확정: 정방향은
# 시계 90° 회전본). 리뷰 몽타주에서만 빼고 e2e 에는 남아 있던 것을
# 이날 정식화했다. 2431(두 자리만 촬영, 라벨 오염)은 코퍼스 자체에서
# 이미 제외된 별건이다.
ROTATED_90 = {"1213", "1226", "1564", "1565", "940", "283", "2411"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_det", default=str(HERE / "band_out" / "tone" / "atone_tg640w15"))
    ap.add_argument("--ckpt_reader", default=str(HERE / "reader_crnn_v2_1" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-frac", type=float, default=0.02,
                    help="스케일 게이트 — 예측 면적/화면 하한(eval·predict 와 동일)")
    ap.add_argument("--tag", default=None, help="결과 파일 접두(기본: 검출 ckpt 이름)")
    ap.add_argument("--beam", type=int, default=0,
                    help="0=greedy(구동작), N>=1 은 CTC prefix 빔(2026-10-03 재작성)")
    ap.add_argument("--boxes-file", default=None,
                    help="검출기를 돌리지 않고 이 상자 jsonl(band_quads_pred 규약)을"
                         " 쓴다 — 상자 후처리(예: 오른쪽 패드) 실험용")
    ap.add_argument("--lab-extended", action="store_true",
                    help="Audit local Datumo value labels and evaluate all six synthetic lab readers with confirmation gates")
    ap.add_argument("--inventory-only", action="store_true",
                    help="With --lab-extended, only validate and normalize the additional answer sheet")
    a = ap.parse_args()
    if a.lab_extended:
        return extended_lab(a.inventory_only)
    if a.inventory_only:
        ap.error('--inventory-only requires --lab-extended')
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cd = torch.load(a.ckpt_det, map_location="cpu", weights_only=False)
    det = BandNet(width=cd["width"], stride=cd.get("stride", 16)).to(dev).eval()
    det.load_state_dict(cd["model"])
    cr = torch.load(a.ckpt_reader, map_location="cpu", weights_only=False)
    reader = CRNN(NUM_CLASSES).to(dev).eval()
    reader.load_state_dict(cr.get("model", cr))

    gts = {}
    imgs = {}
    corrections = load_corrections()
    for line in (DATUMO / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            gts[j["id"]] = resolve_reading(j['id'], j['reading'], corrections,
                                            DATUMO / j['image'])
            imgs[j["id"]] = j["image"]

    tag = a.tag or Path(a.ckpt_det).stem
    ext_boxes = None
    if a.boxes_file:
        ext_boxes = {}
        for line in Path(a.boxes_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line)
                if j.get("quad"):
                    xs = [p[0] for p in j["quad"]]
                    ys = [p[1] for p in j["quad"]]
                    ext_boxes[j["id"]] = [min(xs), min(ys), max(xs), max(ys)]
        if a.tag:
            tag = a.tag
    if a.beam:
        tag += f"_beam{a.beam}"
    out_p = HERE / "_diag" / "e2e_bandnet" / f"{tag}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    stats = {"right": 0, "wrong": 0, "blank": 0, "det": 0, "skip": 0}
    wrong_rows = []
    t0 = time.time()
    with out_p.open("w", encoding="utf-8") as f, torch.no_grad():
        for k, (cid, gt) in enumerate(sorted(gts.items())):
            if cid.split("/", 1)[-1] in ROTATED_90:
                stats["skip"] += 1
                f.write(json.dumps({"id": cid, "verdict": "skip",
                                    "why": "rotated_90"},
                                   ensure_ascii=False) + "\n")
                continue
            if not str(gt).lstrip("-").isdigit():
                stats["skip"] += 1
                continue
            img = cv2.imread(str(DATUMO / imgs[cid]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                stats["skip"] += 1
                continue
            if ext_boxes is not None:
                eb = ext_boxes.get(cid)
                if eb is None:
                    stats["det"] += 1
                    f.write(json.dumps({"id": cid, "verdict": "det",
                                        "gt": gt}, ensure_ascii=False) + chr(10))
                    continue
                p = list(eb)
                sc = 1.0
            else:
                lb, r, dx, dy = letterbox(img, cd["size"])
                x = torch.from_numpy(lb).float().div_(255.).unsqueeze(0).unsqueeze(0)
                obj, reg = det(x.to(dev))
                b, s = decode(obj.float(), reg.float(), det.stride)
                b = b[0].cpu().numpy()
                sc = float(s[0].cpu())
                p = [(b[0]-dx)/r, (b[1]-dy)/r, (b[2]-dx)/r, (b[3]-dy)/r]
            frac = ((p[2]-p[0]) * (p[3]-p[1])) / max(1.0, img.shape[1] * img.shape[0])
            row = {"id": cid, "gt": gt, "score": round(sc, 3)}
            if sc < a.conf or frac < a.min_frac:
                stats["det"] += 1
                row.update(verdict="det", score=round(sc, 2),
                           frac=round(frac, 4))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            x0, y0 = max(0, int(p[0])), max(0, int(p[1]))
            x1 = min(img.shape[1], int(round(p[2])))
            y1 = min(img.shape[0], int(round(p[3])))
            if x1 - x0 < 4 or y1 - y0 < 4:
                stats["det"] += 1
                f.write(json.dumps({**row, "verdict": "det",
                                    "why": "tiny_box"}, ensure_ascii=False) + "\n")
                continue
            crop = cv2.resize(img[y0:y1, x0:x1], (IN_W, IN_H))
            t = torch.from_numpy(crop).float().div_(255.).sub_(0.5).unsqueeze(0).unsqueeze(0)
            logits = reader(t.to(dev))
            if a.beam:
                pred = decode_beam(logits[0].cpu().unsqueeze(0),
                                   beam_width=a.beam)[0]
            else:
                pred = decode_greedy(logits[0].cpu().unsqueeze(0))[0]
            row["pred"] = pred
            if not pred:
                stats["blank"] += 1
                row["verdict"] = "blank"
            elif pred == str(int(gt)):
                stats["right"] += 1
                row["verdict"] = "right"
            else:
                stats["wrong"] += 1
                row["verdict"] = "wrong"
                if len(wrong_rows) < 30:
                    wrong_rows.append((cid, gt, pred))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 250 == 0:
                print(f"  {k}/{len(gts)} · {time.time()-t0:.0f}s", flush=True)

    n = stats["right"] + stats["wrong"] + stats["blank"]
    print(f"[{tag}] 전량 {len(gts)} · skip {stats['skip']} · 검출실패 {stats['det']}")
    print(f"  채점 {n}장: 정답 {stats['right']} ({100*stats['right']/max(1,n):.1f}%)"
          f" · 오독 {stats['wrong']} · 빈출력 {stats['blank']}")
    print(f"  전량 기준 판독률 {100*stats['right']/len(gts):.1f}%  -> {out_p}")
    for cid, gt, pr in wrong_rows[:10]:
        print(f"    오독 {cid.split('/')[-1]:<7} GT {gt:>3} pred {pr or '(빈)'}")


def extended_lab(inventory_only=False):
    """Keep the legacy metric unchanged; add an explicitly gated evaluation mode.

    Delivered value labels are checked against source annotation files, then
    combined with registered reviewed corrections. Human boxes are metadata only:
    inference always starts from the full EXIF-oriented photo.
    No threshold fitting, label guessing, training, or checkpoint selection.
    """
    import hashlib
    import importlib.util
    from collections import Counter, defaultdict
    from statistics import mean
    from PIL import Image, ImageOps
    from run_reader_weight_lab import RUN, evaluate, sha, write
    from eval_reject_stages import load_detector

    # Preserve prior outputs when the shared correction registry changes.
    out = RUN / 'additional_real_20261120' / ('gt_' + sha(REGISTRY)[:12])
    out.mkdir(parents=True, exist_ok=True)
    answer_path = out / 'answers.jsonl'
    inventory_path = out / 'inventory.json'
    source_paths = [DATUMO/'labels.jsonl', HERE/'gt_corrections.jsonl',
                    HERE/'device_labels.jsonl', HERE/'band_boxes.jsonl',
                    HERE/'band_label_excluded.jsonl', HERE/'dc238_labels.jsonl']
    identities = {str(p.relative_to(HERE.parent.parent)): sha(p) for p in source_paths if p.exists()}

    def jsonl(path):
        return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()
                if s.strip()] if path.exists() else []

    if not inventory_path.exists():
        spec = importlib.util.spec_from_file_location('datumo_source_labels', DATUMO/'_make_labels.py')
        vendor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vendor)
        corrections = load_corrections()
        devices = {r['id']:r for r in jsonl(HERE/'device_labels.jsonl')}
        bands = {r['id']:r for r in jsonl(HERE/'band_boxes.jsonl')}
        excluded = {r['id']:r.get('reason') for r in jsonl(HERE/'band_label_excluded.jsonl')}
        delivered = jsonl(DATUMO/'labels.jsonl')
        assert len({r['id'] for r in delivered}) == len(delivered), 'Duplicate label IDs'
        answers=[];problems=[];pixel_groups=defaultdict(list);recovered=0
        for i,r in enumerate(delivered):
            cid=r['id']; image=DATUMO/Path(r['image'].replace('\\','/'))
            annotation=image.with_suffix('.json')
            if not image.exists() or not annotation.exists():
                problems.append(dict(id=cid,reason='missing_image_or_source_annotation'));continue
            text=annotation.read_text(encoding='utf-8',errors='strict')
            try: json.loads(text)
            except json.JSONDecodeError: recovered+=1
            source=vendor.glucose_of(text)
            value=source.get('Glucose') if source else None
            source_value=int(str(value).strip()) if str(value).strip().isdigit() else value
            try:
                gt = resolve_reading(cid, r['reading'], corrections, image,
                                     source_value=source_value)
            except ValueError as error:
                problems.append(dict(id=cid,reason='ground_truth_integrity',
                                     source=source_value,label=r['reading'],error=str(error)))
                continue
            reason=None
            if not str(gt).isdigit():reason='unsupported_non_integer_gt'
            elif not 10<=int(gt)<=600:reason='outside_engine_value_range'
            with Image.open(image) as im:
                oriented=ImageOps.exif_transpose(im).convert('L')
                width,height=oriented.size
                pixel=hashlib.sha256(str(oriented.size).encode()+oriented.tobytes()).hexdigest()
            pixel_groups[pixel].append(cid)
            d=devices.get(cid,{})
            device=' / '.join(str(d.get(k,'')) for k in ('brand','model','variant')).strip(' /') or 'unknown'
            answers.append(dict(id='datumo/'+cid,source_id=cid,image=r['image'].replace('\\','/'),
                value=int(gt) if str(gt).isdigit() else gt,source='reviewed_correction' if cid in corrections else 'delivered_annotation',
                eligible=reason is None,skip_reason=reason,width=width,height=height,
                image_sha256=sha(image),source_annotation_sha256=sha(annotation),pixel_sha256=pixel,
                device=device,device_status=d.get('status','unknown'),
                human_band_label=bands.get(cid,{}).get('source')=='human',
                band_exclusion=excluded.get(cid),historical_rotated_90=cid.split('/')[-1] in ROTATED_90))
            if i%250==0: print('inventory',i,len(delivered),flush=True)
        dc_pixels=set()
        from eval_real_judge import load_oriented
        for r in jsonl(HERE/'dc238_labels.jsonl'):
            a=load_oriented(r['id'].split('/',1)[1])
            dc_pixels.add(hashlib.sha256(str((a.shape[1],a.shape[0])).encode()+a.tobytes()).hexdigest())
        inv=dict(source_hashes=identities,delivered_rows=len(delivered),normalized_rows=len(answers),
                 problems=problems,strict_json_failures_recovered=recovered,
                 eligible=sum(r['eligible'] for r in answers),
                 skip_reasons=dict(Counter(r['skip_reason'] for r in answers if not r['eligible'])),
                 corrections=len(corrections),human_band_labels=sum(r['human_band_label'] for r in answers),
                 device_counts=dict(Counter(r['device'] for r in answers)),
                 duplicate_pixel_groups=[ids for ids in pixel_groups.values() if len(ids)>1],
                 dc238_pixel_overlap=[r['id'] for r in answers if r['pixel_sha256'] in dc_pixels],
                 label_provenance='delivered Glucose annotations; gt_corrections.jsonl reviewed overrides with image hash verification',
                 training_overlap='new six synthetic-only lab models saw zero real photos; deployed FT model is not a holdout comparator')
        answer_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in answers),encoding='utf-8')
        write(inventory_path,inv)
    inv=json.loads(inventory_path.read_text(encoding='utf-8'))
    assert inv['source_hashes']==identities,'Label sources changed; preserve old run and choose a new output'
    if inv['problems']:
        raise RuntimeError(f"Unresolved label integrity errors preserved in {inventory_path}")
    print('INVENTORY',json.dumps({k:v for k,v in inv.items() if k not in ('device_counts','duplicate_pixel_groups','source_hashes')},ensure_ascii=False),flush=True)
    # Coverage metadata is separate from the preserved first-pass inventory.
    effective=jsonl(answer_path)
    source_ids={r['id'] for r in jsonl(DATUMO/'labels.jsonl')}
    all_images={p.parent.name+'/'+p.stem:str(p.relative_to(DATUMO))
                for folder in (DATUMO/'extracted/TILDE').glob('glucose_batch*')
                for p in folder.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
    pixels=defaultdict(list)
    for r in effective:pixels[r['pixel_sha256']].append(r)
    overlap=list(inv['dc238_pixel_overlap'])
    coverage=dict(physical_image_ids=len(all_images),value_label_ids=len(source_ids),
                  images_without_value_labels={k:v for k,v in all_images.items() if k not in source_ids},
                  labels_without_images=sorted(source_ids-set(all_images)),
                  effective_answer_rows=len(effective),unique_oriented_pixels=len(pixels),
                  conflicting_pixel_labels=[[r['id'] for r in rows] for rows in pixels.values()
                                            if len({r['value'] for r in rows})>1],
                  category_counts=dict(Counter(r.get('category') for r in jsonl(DATUMO/'labels.jsonl'))),
                  human_band_label_rows=sum(r['human_band_label'] for r in effective),
                  device_groups=len({r['device'] for r in effective}),
                  unknown_device_rows=sum(r['device']=='unknown' for r in effective),
                  dc238_pixel_overlap=overlap,
                  evaluator_sha256=sha(Path(__file__)),effective_answers_sha256=sha(answer_path))
    write(out/'answer_coverage.json',coverage)
    assert not coverage['conflicting_pixel_labels'], 'Conflicting truth on duplicate images'
    if inventory_only:return
    if (out/'summary.json').exists():
        print((out/'summary.json').read_text(encoding='utf-8'));return

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    answers=jsonl(answer_path)
    eligible=[r for r in answers if r['eligible']]
    det,_=load_detector(str(RUN/'detector640.pt'))
    tensors=[]; records=[]
    for i,r in enumerate(eligible):
        with Image.open(DATUMO/r['image']) as im:
            image=np.asarray(ImageOps.exif_transpose(im).convert('L'))
        b,score,(scale,dx,dy)=det(image)
        p=[(b[0]-dx)/scale,(b[1]-dy)/scale,(b[2]-dx)/scale,(b[3]-dy)/scale]
        frac=(p[2]-p[0])*(p[3]-p[1])/image.size
        gate=bool(score>=.25 and frac>=.02)
        rec=dict(r,gt=r['value'],gate=gate,det_score=float(score),box=list(map(float,p)),fraction=float(frac))
        if gate:
            # Same crop convention as the frozen DC238 lab evaluation.
            crop=image[max(0,int(p[1])):min(image.shape[0],int(p[3])),
                       max(0,int(p[0])):min(image.shape[1],int(p[2]))]
            if not crop.size:raise RuntimeError(f"Empty predicted crop: {r['id']}")
            rec['tensor_index']=len(tensors)
            rec['crop_sha256']=hashlib.sha256(crop.tobytes()).hexdigest()
            tensors.append(torch.from_numpy(cv2.resize(crop,(144,96)).astype(np.float32)/255-.5).unsqueeze(0))
        records.append(rec)
        if i%250==0:print('detector',i,len(eligible),flush=True)
    write(out/'fixed_crop_provenance.json',records)
    xs=torch.stack(tensors).cuda()
    models=json.loads((RUN/'results.json').read_text(encoding='utf-8'))
    summaries=[]
    for original in models:
        folder=RUN/original['arm'];assert sha(folder/'final.pt')==original['checkpoint_sha256']
        model=CRNN().cuda().eval()
        model.load_state_dict(torch.load(folder/'final.pt',map_location='cpu',weights_only=False)['model'])
        pred=evaluate(model,xs,['']*len(xs));details=[]
        for r in records:
            rec=dict(r)
            if r['gate']:rec.update(pred[r['tensor_index']])
            rec['gt']=r['value'];details.append(rec)
        def counts(selected):
            c=Counter(n=len(selected))
            for r in selected:
                same=r.get('text','').isdigit() and int(r['text'])==r['gt']
                if not r['gate']:c['detector_rejected']+=1
                elif r.get('confirmed'):c['correct' if same else 'wrong']+=1
                else:
                    c['unconfirmed']+=1
                    c['blocked_correct']+=bool(same)
            return dict(c)
        # Keep every numeric photo in the primary denominator, including rotations.
        unique={}
        for r in details:unique.setdefault(r['pixel_sha256'],r)
        grouped=defaultdict(list)
        for r in details:grouped[r['device']].append(r)
        rec=dict(arm=original['arm'],seed=original['seed'],weight=original['weight'],
                 primary=counts(details),unique_pixels=counts(list(unique.values())),
                 historical_upright=counts([r for r in details if not r['historical_rotated_90']]),
                 by_device={d:counts(v) for d,v in grouped.items()})
        write(out/(original['arm']+'_predictions.json'),details)
        summaries.append(rec)
        print('MODEL',original['arm'],rec['primary'],flush=True)
        del model;torch.cuda.empty_cache()
    aggregate={}
    for weight in (1.,.5):
        rr=[r for r in summaries if r['weight']==weight]
        aggregate[str(weight)]={k:mean(r['primary'].get(k,0) for r in rr)
                               for k in ('n','correct','wrong','blocked_correct','detector_rejected','unconfirmed')}
    result=dict(inventory=inv,models=summaries,mean_by_weight=aggregate,
                gates=dict(score=.25,area=.02,worst_digit=.85,value_range=[10,600]),
                caution='Datumo is a positive value corpus; no trap rejection rate can be inferred. No model selected or trained on these results.')
    write(out/'summary.json',result)
    print('MEAN',json.dumps(aggregate),flush=True)


if __name__ == "__main__":
    main()
