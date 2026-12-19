from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.nn import GATConv

from .centrality import spanning_centrality


@dataclass(frozen=True)
class TrafficData:
    values: Tensor
    raw_speed: Tensor
    edge_index: Tensor
    edge_weight: Tensor
    mean: Tensor
    std: Tensor
    split_bounds: dict[str, tuple[int, int]]


class TrafficWindowDataset(Dataset):
    def __init__(self, values: Tensor, start: int, end: int, history: int = 12, horizon: int = 12, raw_speed: Tensor | None = None) -> None:
        if end - start < history + horizon:
            raise ValueError("split is too short for the requested history and horizon")
        self.values, self.start = values, start
        self.raw_speed = values[..., 0] if raw_speed is None else raw_speed
        self.history, self.horizon = history, horizon
        self.length = end - start - history - horizon + 1

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        offset = self.start + index
        x = self.values[offset : offset + self.history]
        raw_y = self.raw_speed[offset + self.history : offset + self.history + self.horizon]
        return x, raw_y, raw_y != 0


def load_traffic_data(
    root: str | Path,
    *,
    values_filename: str,
    adjacency_filename: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> TrafficData:
    root = Path(root)
    raw = np.load(root / values_filename).astype(np.float32)
    directed_adjacency = np.load(root / adjacency_filename).astype(np.float32)
    if raw.ndim != 3 or raw.shape[1] != directed_adjacency.shape[0]:
        raise ValueError("incompatible METR-LA value and adjacency arrays")
    total = raw.shape[0]
    train_end, val_end = int(total * train_ratio), int(total * (train_ratio + val_ratio))

    # Fit normalization only on the chronological training segment. Zero speed
    # denotes a missing sensor reading and is excluded from speed statistics.
    train = raw[:train_end]
    mean, std = train.mean(axis=(0, 1)), train.std(axis=(0, 1))
    valid_speed = train[..., 0] != 0
    mean[0], std[0] = train[..., 0][valid_speed].mean(), train[..., 0][valid_speed].std()
    std = np.maximum(std, 1e-6)
    normalized = (raw - mean[None, None, :]) / std[None, None, :]
    normalized[raw[..., 0] == 0, 0] = 0.0

    # Centrality requires an undirected graph. All spatial models use the same
    # symmetrized union, retaining the strongest road distance-kernel weight.
    adjacency = np.maximum(directed_adjacency, directed_adjacency.T)
    np.fill_diagonal(adjacency, 0.0)
    src, dst = np.nonzero(np.triu(adjacency, k=1))
    return TrafficData(
        values=torch.from_numpy(normalized),
        raw_speed=torch.from_numpy(raw[..., 0].copy()),
        edge_index=torch.from_numpy(np.stack((src, dst))).long(),
        edge_weight=torch.from_numpy(adjacency[src, dst]).float(),
        mean=torch.from_numpy(mean).float(), std=torch.from_numpy(std).float(),
        split_bounds={"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, total)},
    )


def load_metr_la(root: str | Path, train_ratio: float = 0.7, val_ratio: float = 0.1) -> TrafficData:
    return load_traffic_data(
        root,
        values_filename="node_values.npy",
        adjacency_filename="adj_mat.npy",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )


def load_pems_bay(root: str | Path, train_ratio: float = 0.7, val_ratio: float = 0.1) -> TrafficData:
    return load_traffic_data(
        root,
        values_filename="pems_node_values.npy",
        adjacency_filename="pems_adj_mat.npy",
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )


class WeightedGCNBlock(nn.Module):
    def __init__(self, hidden: int, num_nodes: int, edge_index: Tensor, edge_weight: Tensor) -> None:
        super().__init__()
        adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        src, dst = edge_index
        adjacency[src, dst], adjacency[dst, src] = edge_weight, edge_weight
        adjacency += torch.eye(num_nodes)
        degree = adjacency.sum(dim=1).clamp_min(1e-8)
        self.register_buffer("adjacency", degree.rsqrt()[:, None] * adjacency * degree.rsqrt()[None, :])
        self.linear = nn.Linear(hidden, hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(torch.einsum("ij,bjh->bih", self.adjacency, x))


class GATBlock(nn.Module):
    def __init__(self, hidden: int, num_nodes: int, edge_index: Tensor, heads: int, dropout: float) -> None:
        super().__init__()
        src, dst = edge_index
        self.register_buffer("base_edges", torch.cat((torch.stack((src, dst)), torch.stack((dst, src))), dim=1))
        self.num_nodes = num_nodes
        self.conv = GATConv(hidden, hidden, heads=heads, concat=False, dropout=dropout, add_self_loops=True)

    def forward(self, x: Tensor) -> Tensor:
        batch_size = x.size(0)
        offsets = torch.arange(batch_size, device=x.device)[:, None, None] * self.num_nodes
        edges = (self.base_edges[None] + offsets).permute(1, 0, 2).reshape(2, -1)
        return self.conv(x.reshape(batch_size * self.num_nodes, -1), edges).view(batch_size, self.num_nodes, -1)


class SpanningTrafficBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_nodes: int,
        edge_index: Tensor,
        edge_weight: Tensor,
        *,
        fixed: bool = False,
        local: bool = False,
    ) -> None:
        super().__init__()
        if fixed and local:
            raise ValueError("a traffic gate cannot be both fixed and local")
        self.num_nodes, self.fixed, self.local = num_nodes, fixed, local
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_weight", edge_weight.clamp_min(1e-4))
        self.edge_mlp = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.self_linear = nn.Linear(hidden, hidden)
        self.message_linear = nn.Linear(hidden, hidden, bias=False)
        self.last_conductance: Tensor | None = None
        self.last_marginal: Tensor | None = None

    def compute_gate(self, sensor_state: Tensor) -> Tensor:
        src, dst = self.edge_index
        if self.fixed:
            conductance = self.edge_weight
        else:
            features = torch.cat((sensor_state[src] + sensor_state[dst], (sensor_state[src] - sensor_state[dst]).abs(), self.edge_weight[:, None]), dim=-1)
            conductance = self.edge_weight * (F.softplus(self.edge_mlp(features).squeeze(-1)) + 1e-4)
        # Local-gate is the exact mechanism control used by the graph models:
        # it retains the same learned symmetric edge MLP and road prior but
        # removes the globally coupled effective-resistance calculation.
        marginal = conductance if self.local else spanning_centrality(self.edge_index, conductance, self.num_nodes).marginal
        self.last_conductance, self.last_marginal = conductance.detach(), marginal.detach()
        return marginal

    def forward(self, x: Tensor, gate: Tensor | None = None) -> Tensor:
        gate = self.compute_gate(x.mean(dim=0)) if gate is None else gate
        src, dst = self.edge_index
        transformed, output = self.message_linear(x), self.self_linear(x)
        output.index_add_(1, src, gate[None, :, None] * transformed[:, dst])
        output.index_add_(1, dst, gate[None, :, None] * transformed[:, src])
        return output


class MultiHeadSpanningTrafficBlock(nn.Module):
    def __init__(self, hidden: int, num_nodes: int, edge_index: Tensor, edge_weight: Tensor, heads: int) -> None:
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden size must be divisible by number of heads")
        self.heads = nn.ModuleList(SpanningTrafficBlock(hidden, num_nodes, edge_index, edge_weight) for _ in range(heads))
        self.projections = nn.ModuleList(nn.Linear(hidden, hidden // heads) for _ in range(heads))

    def forward(self, x: Tensor, sensor_state: Tensor) -> Tensor:
        return torch.cat([projection(head(x, head.compute_gate(sensor_state))) for head, projection in zip(self.heads, self.projections)], dim=-1)


class TrafficForecaster(nn.Module):
    def __init__(self, num_nodes: int, input_features: int, horizon: int, edge_index: Tensor, edge_weight: Tensor, *, model: str, hidden: int = 64, layers: int = 2, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        valid = {"gru", "gcn", "gat", "local_gate", "fixed_er", "st_a", "st_c", "st_d"}
        if model not in valid:
            raise ValueError(f"model must be one of {sorted(valid)}")
        self.model_name, self.num_nodes, self.hidden = model, num_nodes, hidden
        self.gru = nn.GRU(input_features, hidden, batch_first=True)
        self.sensor_embedding = nn.Parameter(torch.randn(num_nodes, hidden) * 0.02)
        blocks: list[nn.Module] = []
        if model != "gru":
            for _ in range(layers):
                if model == "gcn": block = WeightedGCNBlock(hidden, num_nodes, edge_index, edge_weight)
                elif model == "gat": block = GATBlock(hidden, num_nodes, edge_index, heads, dropout)
                elif model == "st_c": block = MultiHeadSpanningTrafficBlock(hidden, num_nodes, edge_index, edge_weight, heads)
                else:
                    block = SpanningTrafficBlock(
                        hidden, num_nodes, edge_index, edge_weight,
                        fixed=model == "fixed_er", local=model == "local_gate",
                    )
                blocks.append(block)
        self.blocks = nn.ModuleList(blocks)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in blocks)
        self.dropout, self.output = dropout, nn.Linear(hidden, horizon)

    def forward(self, x: Tensor) -> Tensor:
        batch, history, nodes, features = x.shape
        sequence = x.permute(0, 2, 1, 3).reshape(batch * nodes, history, features)
        _, encoded = self.gru(sequence)
        state = encoded[-1].view(batch, nodes, self.hidden) + self.sensor_embedding[None]
        shared_gate = None
        for index, (block, norm) in enumerate(zip(self.blocks, self.norms)):
            residual = state
            if self.model_name == "st_d":
                if index == 0: shared_gate = block.compute_gate(self.sensor_embedding)
                state = block(state, shared_gate)
            elif self.model_name == "st_c":
                state = block(state, self.sensor_embedding)
            elif self.model_name in {"st_a", "fixed_er", "local_gate"}:
                state = block(state, block.compute_gate(self.sensor_embedding))
            else:
                state = block(state)
            state = F.dropout(norm(F.relu(state) + residual), p=self.dropout, training=self.training)
        return self.output(state).permute(0, 2, 1)
