"""Persistent CPU-only end-to-end detector input audit on a fresh tiny corpus.

python -B assets_dev/train/audit_detector_v2_inputs.py --out NEW_DIRECTORY
No optimizer step, model training, original relabeling, or GPU inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from build_synth_coco import build_scene_group_set
from train_band import CocoBand, NegRatioBatchSampler, assign

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    canonical=HERE/"_diag/controlled_reference_20261121"
    original_hash=sha(canonical/"manifest.jsonl")
    reference=next(json.loads(s) for s in (canonical/"manifest.jsonl").read_text().splitlines()
                   if json.loads(s)["id"]=="reference_v1_008")
    # The reference detector target is already explicitly positive; reader ignore
    # is preserved. No new semantic supervision is invented for the generated rows.
    build_scene_group_set("input",1,2026112109,out,code_p=1.,far_p=1.,target_mode="experimental_v2")
    root=out/"input"
    shutil.copyfile(canonical/"images/reference_v1_008.png",root/"train2017/reference_v1_008.png")
    with (root/"targets_v2.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(reference)+"\n")
    with (root/"manifest.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(reference)+"\n")
    copath=root/"annotations/instances_train2017.json"
    coco=json.loads(copath.read_text());new_id=max(r["id"] for r in coco["images"])+1
    coco["images"].append(dict(id=new_id,file_name="reference_v1_008.png",width=516,height=896))
    # Deliberate stale COCO box demonstrates that the bound positive wins.
    coco["annotations"].append(dict(id=max(r["id"] for r in coco["annotations"])+1,
        image_id=new_id,category_id=1,bbox=[1,1,2,2],area=4,iscrowd=0))
    copath.write_text(json.dumps(coco),encoding="utf-8")
    ds=CocoBand(root,"instances_train2017.json",size=416,include_neg=True)
    assert (len(ds.pos_idx),len(ds.neg_idx),ds.ignored_count)==(1,2,3)
    assert ds.items[ds.pos_idx[0]][1]==reference["box"]
    sampler=NegRatioBatchSampler(ds.pos_idx,ds.neg_idx,4,.5,1,seed=2026112001)
    indices=next(iter(sampler));x,b,has=next(iter(DataLoader(ds,batch_sampler=sampler,num_workers=0)))
    pos,_=assign(b,26,26,16,1.5,force=has.view(-1).bool())
    assert tuple(x.shape)==(6,1,416,416) and has.view(-1).tolist()==[1.,1.,1.,1.,0.,0.]
    assert pos[:4].any() and not pos[4:].any()
    loss=torch.nn.functional.binary_cross_entropy_with_logits(torch.zeros_like(pos,dtype=torch.float32),pos.float())
    assert torch.isfinite(loss)
    np.save(out/"batch.npy",x.numpy(),allow_pickle=False)
    assert sha(canonical/"manifest.jsonl")==original_hash
    report=dict(source_hashes={n:sha(HERE/n) for n in ("train_band.py","detector_v2_inputs.py","audit_detector_v2_inputs.py")},
        source_reference_manifest_sha256=original_hash,source_reference_row_id=reference["id"],
        images=len(coco["images"]),positive=len(ds.pos_idx),negative=len(ds.neg_idx),ignored=ds.ignored_count,
        positive_bound_box=ds.items[ds.pos_idx[0]][1],batch_indices=indices,
        batch_shape=list(x.shape),batch_tensor_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
        batch_file_sha256=sha(out/"batch.npy"),has_target=has.view(-1).tolist(),
        negative_assignment_cells=int(pos[4:].sum()),finite_assignment_loss=bool(torch.isfinite(loss)),
        targets_sha256=sha(root/"targets_v2.jsonl"),scope="input/assignment audit only; no optimizer or training")
    (out/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
