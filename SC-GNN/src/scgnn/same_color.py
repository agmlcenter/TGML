from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from .centrality import canonical_undirected_edges, expand_undirected_values, spanning_centrality
from .layers import StructuralGateConv
from .models import _native_global_max_pool


EPS_TRUE = 1e-4
SPAN = 3


def _generate_edges(n: int, k: int, label: int, rng: np.random.Generator) -> dict[tuple[int, int], bool]:
    half = n // 2
    broken = int(rng.integers(0, 2))
    cut = int(rng.integers(4, half - 3)) if label == 0 else None
    paths, chords = [], []
    for colour in (0, 1):
        base = colour * half
        for position in range(half - 1):
            if label == 0 and colour == broken and position + 1 == cut:
                continue
            paths.append((base + position, base + position + 1))
        for position in range(half - SPAN):
            if label == 0 and colour == broken and position < cut <= position + SPAN:
                continue
            chords.append((base + position, base + position + SPAN))
    number_chords = (half - SPAN) + (1 if label == 0 else 0)
    selected = rng.choice(len(chords), number_chords, replace=False)
    edges = {edge: True for edge in paths + [chords[index] for index in selected]}
    decoys = 0
    while decoys < k:
        left, right = int(rng.integers(0, half)), int(rng.integers(half, n))
        if (left, right) not in edges:
            edges[(left, right)] = False
            decoys += 1
    return edges


def _components(n: int, edges: dict[tuple[int, int], bool], real_only: bool) -> int:
    parent = list(range(n))
    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]; node = parent[node]
        return node
    for (left, right), real in edges.items():
        if real or not real_only:
            parent[find(left)] = find(right)
    return len({find(node) for node in range(n)})


def _dense_dataset(n: int, k: int, count: int, seed: int, noise: int = 2):
    rng, half = np.random.default_rng(seed), n // 2
    x = np.zeros((count, n, 2 + noise), dtype=np.float32)
    adjacency = np.zeros((count, n, n), dtype=np.float32)
    weights = np.zeros_like(adjacency)
    labels = np.zeros(count, dtype=np.int64)
    index = 0
    while index < count:
        label = index % 2
        edges = _generate_edges(n, k, label, rng)
        if _components(n, edges, False) != 1 or _components(n, edges, True) != (2 if label == 1 else 3):
            continue
        for (left, right), real in edges.items():
            adjacency[index, left, right] = adjacency[index, right, left] = 1
            weights[index, left, right] = weights[index, right, left] = 1.0 if real else EPS_TRUE
        x[index, :half, 0] = 1; x[index, half:, 1] = 1
        x[index, :, 2:] = rng.normal(size=(n, noise))
        labels[index] = label; index += 1
    permutation = rng.permutation(count)
    return x[permutation], adjacency[permutation], weights[permutation], labels[permutation]


def _structure_key(adjacency: np.ndarray) -> tuple[int, int, int, int, int, int]:
    n = adjacency.shape[0]
    squared = adjacency @ adjacency
    cycles4 = int(((squared * (squared - 1)) / 2).sum() / 4)
    degree = adjacency.sum(1)
    laplacian = np.diag(degree) - adjacency
    lambda2 = float(np.sort(np.linalg.eigvalsh(laplacian))[1])
    distance = np.where(adjacency > 0, 1.0, np.inf); np.fill_diagonal(distance, 0)
    for pivot in range(n):
        distance = np.minimum(distance, distance[:, [pivot]] + distance[[pivot], :])
    diameter = int(distance.max())
    triangles = int(np.trace(squared @ adjacency) / 6)
    leaves, maximum = int((degree == 1).sum()), int(degree.max())
    return cycles4 // 8, int(lambda2 * 5), diameter, triangles // 3, leaves, maximum


def make_matched_same_color(
    n: int, k: int, count: int, seed: int, *, noise: int = 2, pool_multiplier: int = 10,
) -> list[Data]:
    if count % 2:
        raise ValueError("count must be even so the matched dataset is exactly balanced")

    # G1-safe paired construction.  Every adjacency occurs once in each class;
    # only the balanced node colouring changes.  Consequently a classifier that
    # cannot see colour has exactly the same uncoloured-graph distribution in
    # both classes, rather than merely matched coarse graph statistics.
    rng = np.random.default_rng(seed)
    half = n // 2
    selected_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    attempts = 0
    while len(selected_items) < count:
        attempts += 1
        if attempts > max(10_000, count * pool_multiplier * 20):
            raise RuntimeError(f"Could not construct {count // 2} exact matched pairs after {attempts} attempts")
        edge_map = _generate_edges(n, k, 1, rng)
        edges = list(edge_map)
        colour_one = np.r_[np.zeros(half, dtype=np.int64), np.ones(half, dtype=np.int64)]
        colour_zero = None
        candidates = [(left, right) for left in range(half) for right in range(half, n)]
        rng.shuffle(candidates)
        for left, right in candidates:
            proposal = colour_one.copy(); proposal[left] = 1; proposal[right] = 0
            cross = sum(proposal[u] != proposal[v] for u, v in edges)
            real_map = {edge: proposal[edge[0]] == proposal[edge[1]] for edge in edges}
            if cross == k and _components(n, real_map, True) == 3:
                colour_zero = proposal
                break
        if colour_zero is None:
            continue

        # Apply a shared random relabelling so absolute node indices carry no
        # information.  The adjacency remains identical within each label pair.
        permutation = rng.permutation(n)
        adjacency = np.zeros((n, n), dtype=np.float32)
        for left, right in edges:
            u, v = int(permutation[left]), int(permutation[right])
            adjacency[u, v] = adjacency[v, u] = 1
        for label, original_colour in ((0, colour_zero), (1, colour_one)):
            colour = np.empty(n, dtype=np.int64)
            colour[permutation] = original_colour
            features = np.zeros((n, 2 + noise), dtype=np.float32)
            features[np.arange(n), colour] = 1
            features[:, 2:] = rng.normal(size=(n, noise))
            weights = np.zeros_like(adjacency)
            row, col = np.nonzero(adjacency)
            weights[row, col] = np.where(colour[row] == colour[col], 1.0, EPS_TRUE)
            selected_items.append((features, adjacency.copy(), weights, label))

    output = []
    for selected in rng.permutation(count):
        features, adjacency, weights, label = selected_items[int(selected)]
        row, col = np.nonzero(adjacency)
        edge_index = torch.tensor(np.stack((row, col)), dtype=torch.long)
        oracle = torch.tensor(weights[row, col], dtype=torch.float32)
        output.append(Data(
            x=torch.tensor(features), edge_index=edge_index,
            oracle_weight=oracle, edge_real=oracle > 0.5,
            y=torch.tensor([label], dtype=torch.long),
        ))
    return output


def make_unmatched_same_color(count: int, n: int, k: int, seed: int, noise: int = 2) -> list[Data]:
    """Fast non-matched form used only for smoke tests and diagnostics."""
    x, adjacency, weights, labels = _dense_dataset(n, k, count, seed, noise)
    output = []
    for index in range(count):
        row, col = np.nonzero(adjacency[index])
        oracle = torch.tensor(weights[index, row, col], dtype=torch.float32)
        output.append(Data(
            x=torch.tensor(x[index]),
            edge_index=torch.tensor(np.stack((row, col)), dtype=torch.long),
            oracle_weight=oracle,
            edge_real=oracle > 0.5,
            y=torch.tensor([labels[index]], dtype=torch.long),
        ))
    return output


def cached_matched_same_color(root: Path, n: int, k: int, count: int, seed: int) -> list[Data]:
    path = Path(root) / f"same_color_exact_pair_v2_n{n}_k{k}_N{count}_s{seed}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    dataset = make_matched_same_color(n, k, count, seed)
    path.parent.mkdir(parents=True, exist_ok=True); torch.save(dataset, path)
    return dataset


def _cycle_edges(nodes: np.ndarray) -> list[tuple[int, int]]:
    return [(int(nodes[index]), int(nodes[(index + 1) % len(nodes)])) for index in range(len(nodes))]


def make_cycle_barrier(n: int, count: int, seed: int) -> list[Data]:
    """Generate the V5 coloured-cycle task with a 1-WL local barrier."""
    if n % 4:
        raise ValueError("n must be divisible by four")
    if count % 2:
        raise ValueError("count must be even so the dataset is exactly balanced")
    rng = np.random.default_rng(seed); half = n // 2; quarter = n // 4
    output: list[Data] = []
    for index in range(count):
        label = index % 2
        colour = np.r_[np.zeros(half, dtype=np.int64), np.ones(half, dtype=np.int64)]
        left, right = np.arange(half), np.arange(half, n)
        real_edges: list[tuple[int, int]] = []
        if label == 0:
            real_edges.extend(_cycle_edges(left)); real_edges.extend(_cycle_edges(right))
        else:
            split_colour = int(rng.integers(0, 2))
            split_nodes, intact_nodes = (left, right) if split_colour == 0 else (right, left)
            real_edges.extend(_cycle_edges(split_nodes[:quarter]))
            real_edges.extend(_cycle_edges(split_nodes[quarter:]))
            real_edges.extend(_cycle_edges(intact_nodes))

        # A perfect cross-colour matching. Resampling is retained explicitly as
        # part of the generator contract, although this construction is connected
        # for every matching because every real component touches the matching.
        while True:
            matching = list(zip(left.tolist(), rng.permutation(right).tolist()))
            edge_map = {tuple(sorted(edge)): True for edge in real_edges}
            edge_map.update({tuple(sorted(edge)): False for edge in matching})
            if _components(n, edge_map, real_only=False) == 1:
                break

        permutation = rng.permutation(n)
        permuted_colour = np.empty(n, dtype=np.int64); permuted_colour[permutation] = colour
        features = np.zeros((n, 2), dtype=np.float32)
        features[np.arange(n), permuted_colour] = 1.0
        directed, weights, real_flags = [], [], []
        for (source, target), real in edge_map.items():
            u, v = int(permutation[source]), int(permutation[target])
            directed.extend(((u, v), (v, u)))
            weights.extend((1.0 if real else EPS_TRUE,) * 2)
            real_flags.extend((real, real))
        edge_index = torch.tensor(directed, dtype=torch.long).t().contiguous()
        output.append(Data(
            x=torch.tensor(features), edge_index=edge_index,
            oracle_weight=torch.tensor(weights, dtype=torch.float32),
            edge_real=torch.tensor(real_flags, dtype=torch.bool),
            y=torch.tensor([label], dtype=torch.long),
        ))
    order = rng.permutation(count)
    return [output[int(index)] for index in order]


def cached_cycle_barrier(root: Path, n: int, count: int, seed: int) -> list[Data]:
    path = Path(root) / f"cycle_barrier_v1_n{n}_N{count}_s{seed}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    dataset = make_cycle_barrier(n, count, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp"); torch.save(dataset, temporary); temporary.replace(path)
    return dataset


class OracleGateClassifier(nn.Module):
    """Same SC-GNN message/readout architecture with supplied oracle edge gates."""

    def __init__(self, in_channels: int, *, spanning: bool, hidden: int = 16, layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.spanning, self.dropout = spanning, dropout
        dims = [in_channels] + [hidden] * layers
        self.layers = nn.ModuleList(StructuralGateConv(dims[i], dims[i + 1]) for i in range(layers))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(layers))
        self.classifier = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, data) -> Tensor:
        unique, inverse = canonical_undirected_edges(data.edge_index, data.x.size(0))
        non_loop_weight = data.oracle_weight[data.edge_index[0] != data.edge_index[1]]
        weight = torch.zeros(unique.size(1), dtype=data.x.dtype, device=data.x.device)
        count = torch.zeros_like(weight)
        weight.index_add_(0, inverse, non_loop_weight); count.index_add_(0, inverse, torch.ones_like(non_loop_weight))
        weight = weight / count.clamp_min(1)
        gate = spanning_centrality(unique, weight, data.x.size(0), compute_dtype=weight.dtype).marginal if self.spanning else weight
        directed = data.edge_index[:, data.edge_index[0] != data.edge_index[1]]
        directed_gate = expand_undirected_values(directed, unique, gate, data.x.size(0))
        shared = (directed, directed_gate)
        x = data.x
        for layer, norm in zip(self.layers, self.norms):
            x = F.dropout(F.relu(norm(layer(x, shared))), p=self.dropout, training=self.training)
        pooled = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch)), dim=-1)
        return self.classifier(pooled)
