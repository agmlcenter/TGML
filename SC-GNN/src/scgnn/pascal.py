from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GINEConv

from .scalable import ApproxSpanningConv, MultiHeadApproxSpanningConv


class PascalNodeClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        edge_channels: int,
        num_classes: int,
        *,
        model: str,
        hidden: int = 96,
        layers: int = 6,
        heads: int = 4,
        dropout: float = 0.1,
        num_projections: int = 16,
        cg_iterations: int = 32,
    ) -> None:
        super().__init__()
        valid = {"gcn", "gat", "gine", "local_gate", "fixed_er", "st_a", "st_c", "st_d"}
        if model not in valid:
            raise ValueError(f"model must be one of {sorted(valid)}")
        self.model_name, self.dropout = model, dropout
        self.input = nn.Linear(in_channels, hidden)
        blocks: list[nn.Module] = []
        for _ in range(layers):
            if model == "gcn":
                block = GCNConv(hidden, hidden)
            elif model == "gat":
                block = GATConv(hidden, hidden, heads=heads, concat=False, edge_dim=edge_channels, dropout=dropout)
            elif model == "gine":
                network = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
                block = GINEConv(network, edge_dim=edge_channels)
            elif model == "st_c":
                block = MultiHeadApproxSpanningConv(hidden, edge_channels, heads, num_projections, cg_iterations)
            else:
                mode = {"local_gate": "local", "fixed_er": "fixed_er"}.get(model, "learned")
                block = ApproxSpanningConv(hidden, hidden, edge_channels, mode=mode, num_projections=num_projections, cg_iterations=cg_iterations)
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in blocks)
        self.output = nn.Linear(hidden, num_classes)

    def forward(self, data) -> Tensor:
        x = F.relu(self.input(data.x))
        shared_gate = None
        for index, (block, norm) in enumerate(zip(self.blocks, self.norms)):
            residual = x
            if self.model_name in {"gcn", "gine"}:
                x = block(x, data.edge_index, data.edge_attr) if self.model_name == "gine" else block(x, data.edge_index)
            elif self.model_name == "gat":
                x = block(x, data.edge_index, data.edge_attr)
            elif self.model_name == "st_c":
                x = block(x, data.edge_index, data.edge_attr, data.batch)
            elif self.model_name == "st_d":
                if index == 0:
                    shared_gate = block.compute_gate(x, data.edge_index, data.edge_attr, data.batch)
                x = block(x, data.edge_index, data.edge_attr, data.batch, shared_gate)
            else:
                x = block(x, data.edge_index, data.edge_attr, data.batch)
            x = F.dropout(F.relu(norm(x) + residual), p=self.dropout, training=self.training)
        return self.output(x)
