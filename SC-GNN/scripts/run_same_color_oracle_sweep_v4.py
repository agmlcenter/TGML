from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from scgnn.same_color import OracleGateClassifier, cached_matched_same_color
from scgnn.utils import resolve_device, save_json, seed_everything


def paired_parts(dataset, train_count, val_count, test_count):
    pairs = {}
    for graph in dataset:
        adjacency = torch.zeros((graph.num_nodes, graph.num_nodes), dtype=torch.uint8)
        adjacency[graph.edge_index[0], graph.edge_index[1]] = 1
        pairs.setdefault(adjacency.numpy().tobytes(), []).append(graph)
    if not all(sorted(int(graph.y) for graph in pair) == [0, 1] for pair in pairs.values()):
        raise RuntimeError("oracle sweep requires exact opposite-label adjacency pairs")
    ordered, output, offset = list(pairs.values()), [], 0
    for count in (train_count, val_count, test_count):
        chosen = ordered[offset:offset + count // 2]
        output.append([graph for pair in chosen for graph in pair]); offset += count // 2
    return output


@torch.no_grad()
def evaluate(model, dataset, batch_size, device):
    model.eval(); loss = correct = count = 0
    for batch in DataLoader(dataset, batch_size=batch_size, pin_memory=device.type == "cuda"):
        batch = batch.to(device, non_blocking=True); output = model(batch)
        loss += float(F.cross_entropy(output, batch.y.view(-1), reduction="sum"))
        correct += int((output.argmax(-1) == batch.y.view(-1)).sum()); count += batch.num_graphs
    return loss / count, correct / count


def train_restart(spanning, depth, seed, restart, train, val, args):
    run_seed = seed * 100 + restart; seed_everything(run_seed)
    model = OracleGateClassifier(4, spanning=spanning, hidden=args.hidden, layers=depth, dropout=args.dropout).to(args.device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    best_loss, best_accuracy, best_epoch, best_state, stale = float("inf"), 0.0, 0, None, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(run_seed * 1000 + epoch),
                            pin_memory=args.device_obj.type == "cuda")
        model.train()
        for batch in loader:
            batch = batch.to(args.device_obj, non_blocking=True); optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y.view(-1)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        val_loss, val_accuracy = evaluate(model, val, args.batch_size, args.device_obj)
        if val_loss < best_loss - 1e-8:
            best_loss, best_accuracy, best_epoch = val_loss, val_accuracy, epoch
            best_state, stale = copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        if stale >= args.patience: break
    model.load_state_dict(best_state)
    return model, {"restart": restart, "val_loss": best_loss, "val_accuracy": best_accuracy,
                   "best_epoch": best_epoch, "seconds": time.perf_counter() - started}


def run_seed(key, spanning, depth, seed, train, val, test, args):
    checkpoint_dir = args.output.parent / "checkpoints"; checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"oracle_sweep_{key}_seed{seed}.pt"
    attempts, best_info, best_model = [], None, None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device_obj, weights_only=False)
        attempts, best_info = state["attempts"], state["best_info"]
        best_model = OracleGateClassifier(4, spanning=spanning, hidden=args.hidden, layers=depth,
                                          dropout=args.dropout).to(args.device_obj)
        best_model.load_state_dict(state["best_state"])
    for restart in range(len(attempts), args.restarts):
        model, info = train_restart(spanning, depth, seed, restart, train, val, args); attempts.append(info)
        if best_info is None or info["val_loss"] < best_info["val_loss"]:
            best_model, best_info = model, info
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"attempts": attempts, "best_info": best_info, "best_state": best_model.state_dict()}, temporary)
        temporary.replace(checkpoint)
    test_loss, test_accuracy = evaluate(best_model, test, args.batch_size, args.device_obj)
    return {"seed": seed, "selected_restart": best_info["restart"], "validation": best_info,
            "restarts": attempts, "test_loss": test_loss, "test_accuracy": test_accuracy,
            "parameters": sum(parameter.numel() for parameter in best_model.parameters())}


def write_plot(payload, path):
    sizes = sorted(int(key[1:]) for key in payload["oracle_sweep"])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    rng = np.random.default_rng(4)
    for model, label, color in (("oracle_local", "Oracle local", "#e67e22"),
                                ("oracle_st", "Oracle ST", "#2e7d32")):
        means = []
        for index, n in enumerate(sizes):
            values = np.asarray([run["test_accuracy"] for run in payload["oracle_sweep"][f"n{n}"][model]])
            means.append(values.mean())
            ax.scatter(np.full(len(values), n) + rng.normal(0, n * .004, len(values)), values,
                       color=color, s=18, alpha=.7)
        ax.plot(sizes, means, marker="o", linewidth=2, color=color, label=label)
    ax.axhline(.60, color="#b3261e", linestyle="--", linewidth=1, label="Local threshold")
    ax.axhline(.99, color="#2f75b5", linestyle=":", linewidth=1, label="ST threshold")
    ax.set(xlabel="Graph size n (k=n/2)", ylabel="Test accuracy", ylim=(.42, 1.025),
           title="V4 oracle sweep: fixed depth L=4")
    ax.grid(alpha=.22); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results_v4/same_color_oracle_sweep.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/same_color_v4"))
    parser.add_argument("--sizes", default="24,40,64,96,128"); parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--graphs", type=int, default=3000); parser.add_argument("--train-graphs", type=int, default=2000)
    parser.add_argument("--val-graphs", type=int, default=500); parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4); parser.add_argument("--depths-n40", default="2,3,4,6,8")
    parser.add_argument("--epochs", type=int, default=120); parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=3); parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--dropout", type=float, default=.2); parser.add_argument("--learning-rate", type=float, default=.01)
    parser.add_argument("--device", default="cuda"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); args.device_obj = resolve_device(args.device)
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        payload = {"config": {key: str(value) if isinstance(value, (Path, torch.device)) else value
                              for key, value in vars(args).items() if key != "resume"},
                   "oracle_sweep": {}, "depth_sweep_n40": {}, "chosen_n": None}
        save_json(args.output, payload)
    sizes = list(map(int, args.sizes.split(",")))
    seeds = list(map(int, args.seeds.split(",")))
    while True:
        for n in sizes:
            k = n // 2; dataset = cached_matched_same_color(args.data_root, n, k, args.graphs, 1000 + n)
            train, val, test = paired_parts(dataset, args.train_graphs, args.val_graphs,
                                             args.graphs - args.train_graphs - args.val_graphs)
            condition = payload["oracle_sweep"].setdefault(f"n{n}", {"k": k, "oracle_local": [], "oracle_st": []})
            for model, spanning in (("oracle_local", False), ("oracle_st", True)):
                done = {int(run["seed"]) for run in condition[model]}
                for seed in seeds:
                    if seed in done: continue
                    result = run_seed(f"n{n}_{model}_L{args.depth}", spanning, args.depth, seed,
                                      train, val, test, args)
                    condition[model].append(result); save_json(args.output, payload)
                    print(f"ORACLE n={n} {model} seed={seed} acc={result['test_accuracy']:.3f}", flush=True)
            write_plot(payload, args.output.with_suffix(".png"))
        qualifying = []
        for n in sizes:
            condition = payload["oracle_sweep"][f"n{n}"]
            local = np.mean([run["test_accuracy"] for run in condition["oracle_local"]])
            spanning = np.mean([run["test_accuracy"] for run in condition["oracle_st"]])
            if local <= .60 and spanning >= .99: qualifying.append(n)
        if qualifying:
            payload["chosen_n"] = min(qualifying); save_json(args.output, payload); break
        extension = 192 if 192 not in sizes else 256 if 256 not in sizes else None
        if extension is None:
            payload["chosen_n"] = None; save_json(args.output, payload); break
        sizes.append(extension)

    dataset = cached_matched_same_color(args.data_root, 40, 20, args.graphs, 1040)
    train, val, test = paired_parts(dataset, args.train_graphs, args.val_graphs,
                                     args.graphs - args.train_graphs - args.val_graphs)
    for depth in map(int, args.depths_n40.split(",")):
        runs = payload["depth_sweep_n40"].setdefault(f"L{depth}", []); done = {int(run["seed"]) for run in runs}
        for seed in seeds:
            if seed in done: continue
            result = run_seed(f"n40_oracle_local_L{depth}", False, depth, seed, train, val, test, args)
            runs.append(result); save_json(args.output, payload)
            print(f"DEPTH n=40 L={depth} seed={seed} acc={result['test_accuracy']:.3f}", flush=True)
    write_plot(payload, args.output.with_suffix(".png"))
    print("CHOSEN_N", payload["chosen_n"], flush=True)


if __name__ == "__main__":
    main()
