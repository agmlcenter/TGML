from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool

from scgnn.models import _native_global_max_pool
from scgnn.same_color import cached_matched_same_color
from scgnn.utils import save_json, seed_everything


def graph_statistics(graph) -> torch.Tensor:
    network = nx.Graph(); network.add_nodes_from(range(graph.num_nodes)); network.add_edges_from(graph.edge_index.t().tolist())
    degree = np.asarray([value for _, value in network.degree()], dtype=np.float64)
    adjacency = nx.to_numpy_array(network)
    squared = adjacency @ adjacency
    laplacian = np.diag(degree) - adjacency
    eigen = np.linalg.eigvalsh(laplacian)
    histogram = np.bincount(degree.astype(int), minlength=12)[:12]
    values = np.concatenate(([
        network.number_of_edges(), nx.diameter(network), sum(nx.triangles(network).values()) / 3,
        eigen[1], eigen[-1], ((squared * (squared - 1)) / 2).sum() / 4,
        degree.mean(), degree.std(), degree.max(),
    ], histogram))
    return torch.tensor(values, dtype=torch.float32)


class GINStats(nn.Module):
    def __init__(self, stats_channels: int, hidden: int = 64, layers: int = 4) -> None:
        super().__init__()
        dims = [1] + [hidden] * layers
        self.layers = nn.ModuleList([
            GINConv(nn.Sequential(nn.Linear(dims[i], hidden), nn.ReLU(), nn.Linear(hidden, hidden)))
            for i in range(layers)
        ])
        self.head = nn.Sequential(nn.Linear(2 * hidden + stats_channels, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, data):
        x = data.x
        for layer in self.layers: x = F.relu(layer(x, data.edge_index))
        pooled = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch), data.graph_stats), dim=-1)
        return self.head(pooled)


def prepare(dataset, train_idx):
    raw = torch.stack([graph_statistics(graph) for graph in dataset])
    mean, std = raw[train_idx].mean(0), raw[train_idx].std(0).clamp_min(1e-6)
    output = []
    for index, source in enumerate(dataset):
        graph = source.clone(); graph.x = torch.ones(graph.num_nodes, 1); graph.graph_stats = ((raw[index] - mean) / std).view(1, -1)
        output.append(graph)
    return output


def paired_split(dataset, seed):
    groups = {}
    for index, graph in enumerate(dataset):
        adjacency = torch.zeros((graph.num_nodes, graph.num_nodes), dtype=torch.uint8)
        adjacency[graph.edge_index[0], graph.edge_index[1]] = 1
        groups.setdefault(adjacency.numpy().tobytes(), []).append(index)
    pairs = list(groups.values())
    if not all(sorted(int(dataset[index].y) for index in pair) == [0, 1] for pair in pairs):
        raise RuntimeError("G1 dataset is not composed of exact opposite-label adjacency pairs")
    rng = np.random.default_rng(seed); rng.shuffle(pairs)
    train_end, val_end = int(.8 * len(pairs)), int(.9 * len(pairs))
    flatten = lambda selected: np.asarray([index for pair in selected for index in pair], dtype=np.int64)
    return flatten(pairs[:train_end]), flatten(pairs[train_end:val_end]), flatten(pairs[val_end:])


@torch.no_grad()
def accuracy(model, dataset, indices, batch_size):
    model.eval(); correct = total = 0
    for batch in DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch_size):
        prediction = model(batch).argmax(-1); correct += int((prediction == batch.y.view(-1)).sum()); total += batch.num_graphs
    return correct / total


def run(dataset, seed, args):
    train, val, test = paired_split(dataset, seed)
    prepared = prepare(dataset, train); seed_everything(seed)
    model = GINStats(prepared[0].graph_stats.size(1), args.hidden, args.layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loader = DataLoader(torch.utils.data.Subset(prepared, train), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best, state, stale = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True); loss = F.cross_entropy(model(batch), batch.y.view(-1)); loss.backward(); optimizer.step()
        score = accuracy(model, prepared, val, args.batch_size)
        if score > best:
            best, state, stale = score, copy.deepcopy(model.state_dict()), 0
        else: stale += 1
        if stale >= args.patience: break
    model.load_state_dict(state)
    return {"seed": seed, "best_val_accuracy": best, "test_accuracy": accuracy(model, prepared, test, args.batch_size)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results_v3/same_color_leakage.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/same_color_v3"))
    parser.add_argument("--sizes", default="24,40,64"); parser.add_argument("--k-values", default="10,20,32")
    parser.add_argument("--graphs", type=int, default=2000); parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=50); parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64); parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4); parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); sizes = list(map(int, args.sizes.split(","))); ks = list(map(int, args.k_values.split(",")))
    if len(sizes) != len(ks): raise ValueError("sizes and k-values must have equal length")
    if args.resume and args.output.exists(): payload = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
        config["split_rule"] = "exact opposite-label adjacency twins remain in the same 80/10/10 split"
        payload = {"config": config, "runs": {}, "pass": None}
        save_json(args.output, payload)
    for n, k in zip(sizes, ks):
        print(f"Loading matched uncolored leakage dataset n={n} k={k}", flush=True)
        dataset = cached_matched_same_color(args.data_root, n, k, args.graphs, 11)
        runs = payload["runs"].setdefault(f"n{n}_k{k}", []); done = {int(item["seed"]) for item in runs}
        for seed in map(int, args.seeds.split(",")):
            if seed in done: continue
            result = run(dataset, seed, args); runs.append(result); save_json(args.output, payload)
            print(f"n={n} seed={seed}: {result}", flush=True)
    payload["pass"] = all(item["test_accuracy"] < .55 for runs in payload["runs"].values() for item in runs)
    save_json(args.output, payload); print(json.dumps({"pass": payload["pass"], "runs": payload["runs"]}, indent=2), flush=True)


if __name__ == "__main__": main()
