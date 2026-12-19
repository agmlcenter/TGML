from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.loader import DataLoader

from scgnn.clrs import BridgeEdgeClassifier, CLRSBridgeDataset
from scgnn.utils import seed_everything


def atomic_json(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True); temporary = Path(handle.name)
    os.replace(temporary, path)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval(); truth=[]; probability=[]; attention=[]
    for data in loader:
        data=data.to(device); logits,marginal=model(data)
        truth.append(data.y_edge.cpu()); probability.append(logits.sigmoid().cpu())
        if marginal is not None: attention.append(marginal.cpu())
    y=torch.cat(truth).numpy(); p=torch.cat(probability).numpy(); prediction=p>=0.5
    result={"f1":float(f1_score(y,prediction,zero_division=0)),"average_precision":float(average_precision_score(y,p)),"roc_auc":float(roc_auc_score(y,p))}
    if attention:
        score=torch.cat(attention).numpy(); result.update({"attention_average_precision":float(average_precision_score(y,score)),"attention_roc_auc":float(roc_auc_score(y,score))})
    return result


def main() -> None:
    parser=argparse.ArgumentParser(description="CLRS out-of-distribution bridge detection")
    parser.add_argument("--data-root",default="data/CLRS-Bridges");parser.add_argument("--output-root",default="results_v2/clrs_bridges")
    parser.add_argument("--models",default="gcn,gat,local_gate,fixed_er,st_a,st_d");parser.add_argument("--seeds",default="42,43,44")
    parser.add_argument("--epochs",type=int,default=100);parser.add_argument("--patience",type=int,default=20);parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--hidden",type=int,default=64);parser.add_argument("--layers",type=int,default=4);parser.add_argument("--projections",type=int,default=64);parser.add_argument("--cg-iterations",type=int,default=24)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu");parser.add_argument("--resume",action="store_true")
    args=parser.parse_args();device=torch.device(args.device);root=Path(args.data_root);out=Path(args.output_root);out.mkdir(parents=True,exist_ok=True)
    train,val,test=(CLRSBridgeDataset(root/f"{split}.npz") for split in ("train","val","test"))
    positives=sum(float(train[i].y_edge.sum()) for i in range(len(train)));total=sum(train[i].y_edge.numel() for i in range(len(train)))
    pos_weight=torch.tensor((total-positives)/max(positives,1),device=device)
    result_path=out/"clrs_bridges.json";checkpoint_path=out/"current_checkpoint.pt"
    payload={"config":vars(args),"dataset":{"train":len(train),"val":len(val),"test":len(test),"train_nodes":16,"test_nodes":64,"positive_rate":positives/total},"results":{}}
    if args.resume and result_path.exists():payload["results"]=json.loads(result_path.read_text()).get("results",{})
    for model_name in args.models.split(','):
      payload["results"].setdefault(model_name,{})
      for seed in map(int,args.seeds.split(',')):
        key=str(seed)
        if key in payload["results"][model_name]:print('Resume complete',model_name,seed,flush=True);continue
        seed_everything(seed);generator=torch.Generator().manual_seed(seed)
        loaders={"train":DataLoader(train,args.batch_size,shuffle=True,generator=generator),"val":DataLoader(val,args.batch_size),"test":DataLoader(test,args.batch_size)}
        model=BridgeEdgeClassifier(model=model_name,hidden=args.hidden,layers=args.layers,projections=args.projections,cg_iterations=args.cg_iterations).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);start_epoch=1;best_ap=-1.;best_epoch=0;stale=0;best_state=None
        if args.resume and checkpoint_path.exists():
          checkpoint=torch.load(checkpoint_path,map_location=device,weights_only=False)
          if checkpoint.get('model_name')==model_name and checkpoint.get('seed')==seed:
            model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer']);start_epoch=checkpoint['epoch']+1;best_ap=checkpoint['best_ap'];best_epoch=checkpoint['best_epoch'];stale=checkpoint['stale'];best_state=checkpoint['best_state']
        started=time.perf_counter()
        for epoch in range(start_epoch,args.epochs+1):
          model.train()
          for data in loaders['train']:
            data=data.to(device);optimizer.zero_grad(set_to_none=True);logits,_=model(data);loss=F.binary_cross_entropy_with_logits(logits,data.y_edge,pos_weight=pos_weight);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
          metrics=evaluate(model,loaders['val'],device)
          if metrics['average_precision']>best_ap+1e-5:best_ap=metrics['average_precision'];best_epoch=epoch;stale=0;best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
          else:stale+=1
          torch.save({"model_name":model_name,"seed":seed,"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"best_ap":best_ap,"best_epoch":best_epoch,"stale":stale,"best_state":best_state},checkpoint_path)
          print(model_name,seed,epoch,metrics,flush=True)
          if stale>=args.patience:break
        model.load_state_dict(best_state);metrics=evaluate(model,loaders['test'],device);metrics.update({"best_epoch":best_epoch,"val_average_precision":best_ap,"seconds":time.perf_counter()-started})
        payload['results'][model_name][key]=metrics;atomic_json(result_path,payload);checkpoint_path.unlink(missing_ok=True);print('Completed',model_name,seed,metrics,flush=True)


if __name__=='__main__':main()
