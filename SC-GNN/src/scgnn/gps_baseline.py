"""GraphGPS reference baseline (GCN local branch + global attention, RWSE-8) for graph-level tasks."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv, GPSConv, global_add_pool, global_mean_pool

from .models import _native_global_max_pool


class GPSNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden: int = 64, layers: int = 4,
                 dropout: float = 0.1, pe: int = 8, heads: int = 4) -> None:
        super().__init__()
        self.input = nn.Linear(in_channels + pe, hidden)
        self.layers = nn.ModuleList(
            GPSConv(hidden, GCNConv(hidden, hidden), heads=heads, dropout=dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, out_channels))

    def forward(self, data) -> Tensor:
        x = self.input(torch.cat((data.x, data.pe), dim=-1))
        for layer in self.layers:
            x = layer(x, data.edge_index, batch=data.batch)
        pooled = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch),
                            global_add_pool(x, data.batch)), dim=-1)
        return self.head(pooled)
