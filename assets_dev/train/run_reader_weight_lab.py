"""Isolated synthetic-only paired experiment; no deployment changes.

Run from repository root with the existing melotts Python:
  python -u assets_dev/train/run_reader_weight_lab.py run
  python assets_dev/train/run_reader_weight_lab.py status
  python assets_dev/train/run_reader_weight_lab.py selftest
All outputs are isolated under _diag/reader_weight_lab_20261119.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE / "_diag" / "reader_weight_lab_20261119"
SEEDS = (2026111901, 2026111902, 2026111903)
CONFIG = dict(groups=dict(TRAIN=12000, READER=4000, VAL=800),
              shard_groups=200, workers=8, seed_base=202611190000,
              scene="device", plain_p=0., roll_max=45., lowc_grain=True,
              wrinkle_glare_p=.15, zoom_min=.40,
              detector=dict(size=416, infer_size=640, width=1.5, batch=128,
                            steps=2250, lr=.008, neg_ratio=.25, grow=.06),
              reader=dict(seeds=list(SEEDS), steps=3800, batch=128, lr=.001,
                          weights=[1., .5], jitter=0., aug=False,
                          selection="final fixed update; no real-set selection"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def status(stage, **kwargs):
    write(RUN / "status.json", dict(stage=stage, pid=os.getpid(),
          time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kwargs))
    print(stage, kwargs, flush=True)


@contextlib.contextmanager
def lock():
    import msvcrt
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0"); f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def generate_shard(task):
    split, k, count, seed = task
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from build_synth_coco import build_scene_group_set
    path = RUN / "shards" / f"{split}_{k:03}"
    marker = path / "complete.json"
    identity = dict(split=split, k=k, count=count, seed=seed)
    if marker.exists():
        assert json.loads(marker.read_text()) == identity
        return identity
    # The legacy builder deletes an existing directory. Never let it do so.
    if path.exists():
        raise RuntimeError(f"Incomplete shard preserved; choose a fresh run path: {path}")
    build_scene_group_set(path.name, count, seed, path.parent,
                          scene=CONFIG['scene'], plain_p=CONFIG['plain_p'],
                          roll_max=CONFIG['roll_max'], lowc_grain=True,
                          wrinkle_glare_p=CONFIG['wrinkle_glare_p'],
                          zoom_min=CONFIG['zoom_min'])
    write(marker, identity)
    return identity


def prepare():
    tasks = []
    shard_n = CONFIG['shard_groups']
    for si, (split, count) in enumerate(CONFIG['groups'].items()):
        for k, start in enumerate(range(0, count, shard_n)):
            tasks.append((split, k, min(shard_n, count-start),
                          CONFIG['seed_base'] + si*1000 + k))
    with ProcessPoolExecutor(max_workers=CONFIG['workers']) as pool:
        futures = [pool.submit(generate_shard, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            rec = f.result()
            status("generation", complete_shards=i, total_shards=len(tasks), last=rec)
    for split in CONFIG['groups']:
        dest = RUN / "corpora" / split
        marker = dest / "complete.json"
        if marker.exists():
            continue
        if dest.exists():
            raise RuntimeError(f"Incomplete merged corpus preserved: {dest}")
        (dest / "train2017").mkdir(parents=True)
        ims, anns, manifest = [], [], []
        for shard in sorted((RUN / "shards").glob(split + "_*")):
            co = json.loads((shard / "annotations/instances_train2017.json").read_text())
            offset = len(ims)
            for im in co['images']:
                image = dict(im, id=offset+im['id'])
                os.link(shard / "train2017" / im['file_name'], dest / "train2017" / im['file_name'])
                ims.append(image)
            for a in co['annotations']:
                anns.append(dict(a, id=len(anns), image_id=offset+a['image_id']))
            manifest.extend((shard / "manifest.jsonl").read_text(encoding='utf-8').splitlines())
        split_index = list(CONFIG['groups']).index(split)
        write(dest / "annotations/instances_train2017.json",
              dict(info=dict(seed=CONFIG['seed_base']+split_index*1000),
                   images=ims, annotations=anns, categories=[dict(id=1,name='glucose_band')]))
        (dest / "manifest.jsonl").write_text('\n'.join(manifest)+'\n', encoding='utf-8')
        assert len(anns) == CONFIG['groups'][split]
        write(marker, dict(images=len(ims), positives=len(anns),
              manifest_sha256=sha(dest / "manifest.jsonl")))
    marker = RUN / "verified.json"
    if not marker.exists():
        from build_synth_coco import verify
        write(RUN/'corpora/seeds.json',dict(sets={name:dict(seed=CONFIG['seed_base']+i*1000)
              for i,name in enumerate(CONFIG['groups'])}))
        if verify(RUN / "corpora", list(CONFIG['groups'])) != 0:
            raise RuntimeError("Corpus verification failed")
        write(marker, dict(verified=True))


def command(stage, args, output):
    marker = RUN / (stage + '.complete.json')
    if marker.exists():
        assert sha(output) == json.loads(marker.read_text())['sha256']
        return
    if output.exists():
        raise RuntimeError(f"Unmarked prior output preserved: {output}")
    status(stage, command=[str(x) for x in args])
    with (RUN / (stage + '.log')).open('x', encoding='utf-8') as f:
        subprocess.run([sys.executable, '-u', *map(str,args)], cwd=HERE,
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    write(marker, dict(sha256=sha(output)))


def detector_and_crops():
    d = CONFIG['detector']
    det = RUN / 'detector.pt'
    command('detector', [HERE/'train_band.py','--data',RUN/'corpora/TRAIN',
            '--out',det,'--size',d['size'],'--width',d['width'],'--batch',d['batch'],
            '--steps',d['steps'],'--lr',d['lr'],'--neg-ratio',d['neg_ratio'],
            '--grow',d['grow'],'--aug','--workers',4,'--log',250], det)
    det640 = RUN / 'detector640.pt'
    if not det640.exists():
        ck = torch.load(det,map_location='cpu',weights_only=False)
        ck['size'] = d['infer_size']
        torch.save(ck, det640)
    for split in ('READER','VAL'):
        command('crops_'+split,[HERE/'infer_bandnet_crops.py',
                '--set',RUN/'corpora'/split,'--ckpt',det640,
                '--out',RUN/(split+'_crops.jsonl')],RUN/(split+'_crops.jsonl'))


def tensor_crops(split):
    from reader_crnn import BandCrops
    ds = BandCrops(RUN/'corpora'/split, boxes=RUN/(split+'_crops.jsonl'))
    items = [ds[i] for i in range(len(ds))]
    xs = torch.stack([r[0] for r in items])
    labels = [r[3] for r in items]
    print('tensor_crops',split,len(labels),sum(bool(s) for s in labels),flush=True)
    if not any(labels) or all(labels):
        raise RuntimeError(f"Need both positive and detector false-positive crops: {split}")
    write(RUN/(split+'_tensor_provenance.json'),dict(n=len(labels),
          positive=sum(bool(s) for s in labels),negative=sum(not s for s in labels),
          tensor_sha256=hashlib.sha256(xs.numpy().tobytes()).hexdigest(),
          items=[dict(file=f,box=b,label=s) for f,b,s in ds.items]))
    return xs.cuda(), labels


def loss_parts(logits, labels, criterion):
    lp = logits.log_softmax(-1).permute(1,0,2)
    parts = []
    for positive in (True,False):
        ix = [i for i,s in enumerate(labels) if bool(s)==positive]
        if not ix:
            parts.append(logits.sum()*0.)
            continue
        targets = torch.tensor([int(c) for i in ix for c in labels[i]],dtype=torch.long)
        lengths = torch.tensor([len(labels[i]) for i in ix],dtype=torch.long)
        times = torch.full((len(ix),),logits.shape[1],dtype=torch.long)
        parts.append(criterion(lp[:,ix],targets,times,lengths))
    return parts


def evaluate(model, xs, labels):
    from reader_crnn import decode_greedy
    from eval_reject_stages import conf_of
    model.eval()
    rows=[]
    with torch.no_grad():
        for start in range(0,len(labels),128):
            logits=model(xs[start:start+128]).cpu()
            text=decode_greedy(logits)
            for i,s in enumerate(text):
                conf=conf_of(logits[i].numpy())
                valid=s.isdigit() and 10<=int(s)<=600
                rows.append(dict(gt=labels[start+i],text=s,confidence=conf,
                                 confirmed=bool(valid and conf>=.85)))
    return rows


def real_crops():
    from eval_reject_stages import load_detector
    from eval_real_judge import LABELS,load_oriented
    run,_=load_detector(str(RUN/'detector640.pt'))
    records=[];images=[]
    for line in LABELS.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        r=json.loads(line);stem=r['id'].split('/',1)[1]
        image=load_oriented(stem)
        b,score,(scale,dx,dy)=run(image)
        p=[(b[0]-dx)/scale,(b[1]-dy)/scale,(b[2]-dx)/scale,(b[3]-dy)/scale]
        frac=(p[2]-p[0])*(p[3]-p[1])/image.size
        gate=bool(score>=.25 and frac>=.02)
        rec=dict(id=stem,gt=r.get('value') if r.get('source')=='human' else None,
                 score=float(score),box=list(map(float,p)),fraction=float(frac),gate=gate)
        if gate:
            crop=image[max(0,int(p[1])):min(image.shape[0],int(p[3])),
                       max(0,int(p[0])):min(image.shape[1],int(p[2]))]
            if crop.size==0:raise RuntimeError('Empty real crop')
            rec['tensor_index']=len(images)
            rec['crop_sha256']=hashlib.sha256(crop.tobytes()).hexdigest()
            images.append(torch.from_numpy(cv2.resize(crop,(144,96)).astype(np.float32)/255-.5).unsqueeze(0))
        records.append(rec)
    write(RUN/'real_crop_provenance.json',records)
    return torch.stack(images).cuda(),records


def summarize(real, records):
    counts=dict(correct=0,wrong=0,blocked_correct=0,unconfirmed=0,
                traps=0,value_n=0,trap_n=0)
    details=[]
    for r in records:
        out=dict(r)
        if r['gate']:out.update(real[r['tensor_index']])
        # evaluate's gt is a placeholder; restore the human label.
        out['gt']=r['gt']
        if r['gt'] is None:
            counts['trap_n']+=1
            counts['traps']+=bool(out.get('confirmed'))
        else:
            counts['value_n']+=1
            same=out.get('text','').isdigit() and int(out['text'])==r['gt']
            if out.get('confirmed'):counts['correct' if same else 'wrong']+=1
            else:
                counts['unconfirmed']+=1
                counts['blocked_correct']+=bool(same)
        details.append(out)
    return counts,details


def train():
    from reader_crnn import CRNN
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    x,labels=tensor_crops('READER')
    vx,vl=tensor_crops('VAL')
    rx,records=real_crops()
    cfg=CONFIG['reader'];steps=cfg['steps'];batch=cfg['batch']
    all_results=[]
    for seed in SEEDS:
        # Precompute each batch once; both arms receive byte-identical samples.
        rng=np.random.default_rng(seed)
        batches=[]
        while len(batches)<steps:
            perm=rng.permutation(len(labels))
            batches.extend(perm[i:i+batch] for i in range(0,len(perm),batch))
        batches=batches[:steps]
        batch_hash=hashlib.sha256(b''.join(b.astype(np.int64).tobytes() for b in batches)).hexdigest()
        for weight in cfg['weights']:
            tag=f'seed{seed}_w{weight:g}'
            folder=RUN/tag
            if (folder/'result.json').exists():
                all_results.append(json.loads((folder/'result.json').read_text()));continue
            if folder.exists():raise RuntimeError(f'Partial arm preserved: {folder}')
            folder.mkdir()
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=CRNN().cuda()
            initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
            opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
            crit=torch.nn.CTCLoss(blank=10,zero_infinity=True)
            start=time.time();npos=nneg=0
            with (folder/'training.jsonl').open('x') as log:
                for step,ix in enumerate(batches,1):
                    model.train()
                    targets=[labels[i] for i in ix]
                    npos+=sum(bool(s) for s in targets);nneg+=sum(not s for s in targets)
                    logits=model(x[torch.as_tensor(ix,device='cuda')])
                    pos,neg=loss_parts(logits,targets,crit)
                    loss=pos+weight*neg
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                    opt.step();scheduler.step()
                    if step==1 or step%100==0 or step==steps:
                        rec=dict(step=step,pos_loss=float(pos.detach()),neg_loss=float(neg.detach()),
                                 loss=float(loss.detach()),lr=opt.param_groups[0]['lr'],
                                 elapsed_s=time.time()-start)
                        log.write(json.dumps(rec)+'\n');log.flush()
                        status('reader',arm=tag,**rec)
            torch.save(dict(model=model.state_dict(),step=steps,opt=opt.state_dict(),
                       sched=scheduler.state_dict(),config=cfg,seed=seed,neg_weight=weight,
                       initial_hash=initial_hash,batch_hash=batch_hash,
                       positive_exposures=npos,negative_exposures=nneg),folder/'final.pt')
            # No real-set selection: only the predeclared final update is evaluated.
            val=evaluate(model,vx,vl)
            real=evaluate(model,rx,['']*len(rx))
            counts,details=summarize(real,records)
            result=dict(arm=tag,seed=seed,weight=weight,real=counts,
                        val=dict(n=len(val),exact=sum(r['text']==r['gt'] for r in val),
                                 false_confirm=sum(not r['gt'] and r['confirmed'] for r in val)),
                        initial_hash=initial_hash,batch_hash=batch_hash,
                        positive_exposures=npos,negative_exposures=nneg,
                        checkpoint_sha256=sha(folder/'final.pt'))
            write(folder/'val_predictions.json',val);write(folder/'real_predictions.json',details)
            write(folder/'result.json',result);all_results.append(result)
            del model,opt,scheduler;torch.cuda.empty_cache()
    write(RUN/'results.json',all_results)
    for seed in SEEDS:
        pair=[r for r in all_results if r['seed']==seed]
        assert len(pair)==2
        for field in ('initial_hash','batch_hash','positive_exposures','negative_exposures'):
            assert pair[0][field]==pair[1][field],field
    status('complete',results=str(RUN/'results.json'))


def selftest():
    torch.manual_seed(1)
    x=torch.randn(4,36,11,requires_grad=True)
    pos,neg=loss_parts(x,['127','','99',''],torch.nn.CTCLoss(blank=10,zero_infinity=True))
    assert torch.isfinite(pos+neg) and neg>0
    assert torch.allclose((pos+neg)-(pos+.5*neg),.5*neg)
    (pos+.5*neg).backward();assert torch.isfinite(x.grad).all()
    print('selftest passed: positive/negative CTC and weighted gradients')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd',choices=['run','status','selftest'])
    a=ap.parse_args()
    if a.cmd=='selftest':selftest();return
    if a.cmd=='status':
        print((RUN/'status.json').read_text(encoding='utf-8') if (RUN/'status.json').exists() else 'not started');return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    with lock():
        config=RUN/'config.json'
        hashes={p.name:sha(p) for p in [Path(__file__),HERE/'synth_panel.py',HERE/'lcd_layout.py',
                                      HERE/'train_band.py',HERE/'reader_crnn.py',HERE/'band_net.py']}
        provenance=dict(config=CONFIG,sources=hashes,torch=torch.__version__,
                        numpy=np.__version__,opencv=cv2.__version__,gpu=torch.cuda.get_device_name(0),
                        git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip())
        if config.exists():assert json.loads(config.read_text(encoding='utf-8'))==provenance,'Source/config changed'
        else:write(config,provenance)
        try:
            prepare();detector_and_crops();train()
        except BaseException as e:
            status('failed',error=repr(e));raise


if __name__=='__main__':
    main()
