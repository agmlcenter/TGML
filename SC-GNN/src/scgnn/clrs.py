from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv

from .scalable import ApproxSpanningConv


class CLRSBridgeDataset(torch.utils.data.Dataset):
    def __init__(self, path: str | Path) -> None:
        archive = np.load(path)
        self.pos = archive["pos"]
        self.weights = archive["A"]
        self.adjacency = archive["adj"]
        self.bridge = archive["is_bridge"]

    def __len__(self) -> int:
        return self.pos.shape[0]

    def __getitem__(self, index: int) -> Data:
        adjacency = self.adjacency[index]
        src, dst = np.nonzero(np.triu(adjacency, k=1))
        unique = torch.from_numpy(np.stack((src, dst))).long()
        directed = torch.cat((unique, unique.flip(0)), dim=1)
        unique_weight = torch.from_numpy(self.weights[index, src, dst]).float()[:, None]
        edge_attr = torch.cat((unique_weight, unique_weight), dim=0)
        target = torch.from_numpy(self.bridge[index, src, dst]).float()
        position = torch.from_numpy(self.pos[index]).float()[:, None]
        # Source-free bridge detection should depend on topology, not arbitrary
        # node IDs. Position remains available as the official CLRS input.
        x = torch.cat((position, torch.ones_like(position)), dim=-1)
        return Data(x=x, edge_index=directed, edge_attr=edge_attr, y_edge=target)


class BridgeEdgeClassifier(nn.Module):
    def __init__(
        self,
        *,
        model: str,
        hidden: int = 64,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        projections: int = 64,
        cg_iterations: int = 24,
    ) -> None:
        super().__init__()
        valid = {"gcn", "gat", "local_gate", "fixed_er", "st_a", "st_d"}
        if model not in valid:
            raise ValueError(f"model must be one of {sorted(valid)}")
        self.model_name, self.dropout = model, dropout
        self.input = nn.Linear(2, hidden)
        blocks: list[nn.Module] = []
        for _ in range(layers):
            if model == "gcn":
                block = GCNConv(hidden, hidden)
            elif model == "gat":
                block = GATConv(hidden, hidden, heads=heads, concat=False, edge_dim=1, dropout=dropout)
            else:
                mode = {"local_gate": "local", "fixed_er": "fixed_er"}.get(model, "learned")
                block = ApproxSpanningConv(hidden, hidden, 1, mode=mode, num_projections=projections, cg_iterations=cg_iterations)
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in blocks)
        self.decoder = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data) -> tuple[Tensor, Tensor | None]:
        x = F.relu(self.input(data.x))
        shared_gate = None
        last_marginal = None
        for index, (block, norm) in enumerate(zip(self.blocks, self.norms)):
            residual = x
            if self.model_name == "gcn":
                x = block(x, data.edge_index)
            elif self.model_name == "gat":
                x = block(x, data.edge_index, data.edge_attr)
            elif self.model_name == "st_d":
                if index == 0:
                    shared_gate = block.compute_gate(x, data.edge_index, data.edge_attr, data.batch)
                    last_marginal = block.last_marginal
                x = block(x, data.edge_index, data.edge_attr, data.batch, shared_gate)
            else:
                x = block(x, data.edge_index, data.edge_attr, data.batch)
                last_marginal = block.last_marginal
            x = F.dropout(norm(F.relu(x) + residual), p=self.dropout, training=self.training)
        unique, unique_attr = ApproxSpanningConv._unique_edge_attributes(data.edge_index, data.edge_attr, x.size(0))
        src, dst = unique
        edge_features = torch.cat((x[src] + x[dst], (x[src] - x[dst]).abs(), unique_attr), dim=-1)
        return self.decoder(edge_features).squeeze(-1), last_marginal
