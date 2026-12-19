from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from scgnn.centrality import canonical_undirected_edges
from scgnn.layers import SpanningTreeConv
from scgnn.models import GraphClassifier
from scgnn.same_color import cached_cycle_barrier
from scgnn.utils import resolve_device, save_json, seed_everything


MODELS = ("st_a", "st_d", "st_r")


@torch.no_grad()
def evaluate(model, dataset, args):
    model.eval(); loss = correct = count = 0
    for batch in DataLoader(dataset, batch_size=args.batch_size, pin_memory=args.device_obj.type == "cuda"):
        batch=batch.to(args.device_obj,non_blocking=True); output=model(batch); target=batch.y.view(-1)
        loss += float(F.cross_entropy(output,target,reduction="sum")); correct += int((output.argmax(-1)==target).sum()); count += batch.num_graphs
    return {"loss":loss/count,"accuracy":correct/count}


def structural_snapshot(model, graph_batch):
    model.eval()
    with torch.no_grad(): model(graph_batch)
    unique,inverse=canonical_undirected_edges(graph_batch.edge_index,graph_batch.x.size(0))
    real_directed=graph_batch.edge_real[graph_batch.edge_index[0]!=graph_batch.edge_index[1]].float()
    unique_real=torch.zeros(unique.size(1),device=graph_batch.x.device)
    unique_real.scatter_reduce_(0,inverse,real_directed,reduce="amax",include_self=True)
    snapshots=[]
    for index,layer in enumerate(model.layers):
        if not isinstance(layer,SpanningTreeConv): continue
        weight,marginal=layer.last_conductance,layer.last_marginal
        rho=float(weight[unique_real<.5].mean()/weight[unique_real>.5].mean().clamp_min(1e-12))
        snapshots.append({"layer":index,"rho":rho,"conductance_min":float(weight.min()),
                          "conductance_max":float(weight.max()),"marginal_min":float(marginal.min()),
                          "marginal_max":float(marginal.max()),"marginal_mean":float(marginal.mean())})
    return snapshots


def gradient_snapshot(model):
    output=[]
    for index,layer in enumerate(model.layers):
        if not isinstance(layer,SpanningTreeConv): continue
        squares=[]
        for parameter in layer.edge_mlp.parameters():
            if parameter.grad is not None: squares.append(parameter.grad.detach().square().sum())
        norm=float(torch.sqrt(torch.stack(squares).sum())) if squares else 0.0
        output.append({"layer":index,"edge_mlp_grad_norm":norm})
    return output


def run(name,seed,train,val,test,args):
    seed_everything(seed); model=GraphClassifier(2,2,model=name,hidden_channels=64,num_layers=4,dropout=.1,readout="mean_max").to(args.device_obj)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    checkpoint_dir=args.output.parent/"checkpoints"; checkpoint_dir.mkdir(parents=True,exist_ok=True)
    checkpoint=checkpoint_dir/f"cycle_diag_n{args.n}_{name}_seed{seed}.pt"
    first_epoch,best_loss,best_state,best_epoch,stale,history=1,float("inf"),None,0,0,[]
    elapsed=0.0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=False); model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        first_epoch=state["epoch"]+1; best_loss,best_state,best_epoch,stale=state["best_loss"],state["best_state"],state["best_epoch"],state["stale"]
        history,elapsed=state["history"],state["elapsed"]
    diagnostic_batch=next(iter(DataLoader(test,batch_size=args.batch_size))).to(args.device_obj)
    started=time.perf_counter()
    for epoch in range(first_epoch,121):
        model.train(); epoch_started=time.perf_counter()
        loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed*1000+epoch),pin_memory=args.device_obj.type=="cuda")
        for batch in loader:
            batch=batch.to(args.device_obj,non_blocking=True); optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(batch),batch.y.view(-1)); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
        gradients=gradient_snapshot(model); validation=evaluate(model,val,args); structure=structural_snapshot(model,diagnostic_batch)
        history.append({"epoch":epoch,"seconds":time.perf_counter()-epoch_started,"val":validation,"gradients":gradients,"structure":structure})
        if validation["loss"]<best_loss-1e-8: best_loss,best_state,best_epoch,stale=validation["loss"],copy.deepcopy(model.state_dict()),epoch,0
        else: stale+=1
        state={"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"best_loss":best_loss,
               "best_state":best_state,"best_epoch":best_epoch,"stale":stale,"history":history,
               "elapsed":elapsed+time.perf_counter()-started}
        temporary=checkpoint.with_suffix(".pt.tmp"); torch.save(state,temporary); temporary.replace(checkpoint)
        print(f"CYCLE_DIAG n={args.n} {name} seed={seed} epoch={epoch} val={validation['accuracy']:.4f} rho={[round(x['rho'],4) for x in structure]}",flush=True)
        if stale>=20: break
    model.load_state_dict(best_state); testing=evaluate(model,test,args); final_structure=structural_snapshot(model,diagnostic_batch)
    total=elapsed+time.perf_counter()-started; checkpoint.unlink(missing_ok=True)
    return {"seed":seed,"best_epoch":best_epoch,"test":testing,"final_structure":final_structure,"history":history,
            "seconds":total,"parameters":sum(p.numel() for p in model.parameters()),
            "factorizations_per_forward":sum(isinstance(layer,SpanningTreeConv) for layer in model.layers)}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--n",type=int,choices=(40,64),required=True); parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,default=Path("data/cycle_v5")); parser.add_argument("--models",default=",".join(MODELS)); parser.add_argument("--seeds",default="0,1,2")
    parser.add_argument("--batch-size",type=int,default=50); parser.add_argument("--device",default="cuda"); parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(); args.device_obj=resolve_device(args.device); requested=args.models.split(",")
    unknown=set(requested)-set(MODELS)
    if unknown: raise ValueError(f"Unknown models: {sorted(unknown)}")
    dataset=cached_cycle_barrier(args.data_root,args.n,3000,5000+args.n); train,val,test=dataset[:2000],dataset[2000:2500],dataset[2500:]
    if args.resume and args.output.exists(): payload=json.loads(args.output.read_text(encoding="utf-8"))
    else: payload={"config":{"n":args.n,"models":requested,"seeds":args.seeds,"restarts":1,"epochs":120,"patience":20},"runs":{}}; save_json(args.output,payload)
    for name in requested:
        records=payload["runs"].setdefault(name,[]); done={int(item["seed"]) for item in records}
        for seed in map(int,args.seeds.split(",")):
            if seed in done: continue
            result=run(name,seed,train,val,test,args); records.append(result); save_json(args.output,payload)
            print(f"COMPLETED CYCLE_DIAG n={args.n} {name} seed={seed} acc={result['test']['accuracy']:.4f}",flush=True)


if __name__=="__main__": main()
