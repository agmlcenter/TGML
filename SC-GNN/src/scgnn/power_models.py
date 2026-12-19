from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GINEConv, GPSConv, global_mean_pool

from .centrality import canonical_undirected_edges, expand_undirected_values, spanning_centrality
from .layers import CachedGateConv, EdgeFeatureGateConv, SpanningTreeConv, StructuralGateConv
from .models import _native_global_max_pool


class PowerModel(nn.Module):
    """Edge-aware homogeneous model shared by PowerGraph and OPFData v3."""

    def __init__(
        self, in_channels: int, out_channels: int, *, model: str, edge_channels: int,
        hidden_channels: int = 64, num_layers: int = 3, dropout: float = 0.1,
        graph_level: bool = True,
        spanning_compute_dtype: torch.dtype | None = None,
        spanning_compute_device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.model_name, self.dropout, self.graph_level = model, dropout, graph_level
        dims = [in_channels] + [hidden_channels] * num_layers
        layers = []
        for index in range(num_layers):
            d_in, d_out = dims[index], dims[index + 1]
            if model == "gcn":
                layer = GCNConv(d_in, d_out)
            elif model in {"gat", "deep_gat"}:
                layer = GATConv(d_in, d_out, heads=4, concat=False, dropout=dropout, edge_dim=edge_channels)
            elif model in {"local_gate", "deep_local_gate"}:
                layer = EdgeFeatureGateConv(d_in, d_out, edge_channels)
            elif model in {"physical_er_feature", "deep_physical_er_feature", "physical_er_feature_clipped"}:
                layer = EdgeFeatureGateConv(d_in, d_out, edge_channels + 1)
            elif model in {"fixed_er", "physical_er_gate"}:
                layer = CachedGateConv(d_in, d_out)
            elif model in {"st_a", "deep_st_a"}:
                layer = SpanningTreeConv(d_in, d_out, mode="spanning", compute_dtype=spanning_compute_dtype,
                                         compute_device=spanning_compute_device)
            elif model in {"st_d", "deep_st_d"}:
                layer = SpanningTreeConv(d_in, d_out, mode="spanning", compute_dtype=spanning_compute_dtype,
                                         compute_device=spanning_compute_device) if index == 0 else StructuralGateConv(d_in, d_out)
            elif model in {"st_r", "deep_st_r"}:
                refresh_layers = {0, num_layers // 2}
                layer = (SpanningTreeConv(d_in, d_out, mode="spanning", compute_dtype=spanning_compute_dtype,
                                          compute_device=spanning_compute_device)
                         if index in refresh_layers else StructuralGateConv(d_in, d_out))
            else:
                raise ValueError(f"Unknown power model: {model}")
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_channels) for _ in layers)
        head_in = 2 * hidden_channels if graph_level else hidden_channels
        self.head = nn.Sequential(nn.Linear(head_in, hidden_channels), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_channels, out_channels))

    def encode(self, data) -> Tensor:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        shared = None
        for index, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            if self.model_name in {"st_d", "deep_st_d", "st_r", "deep_st_r"}:
                refresh = self.model_name in {"st_d", "deep_st_d"} and index == 0
                refresh = refresh or self.model_name in {"st_r", "deep_st_r"} and index in {0, len(self.layers) // 2}
                if refresh:
                    shared = layer.compute_directed_gate(x, edge_index)
                    x = layer(x, edge_index, precomputed_gate=shared)
                else:
                    x = layer(x, shared)
            elif self.model_name in {"gat", "deep_gat"}:
                x = layer(x, edge_index, edge_attr)
            elif self.model_name in {"local_gate", "deep_local_gate"}:
                x = layer(x, edge_index, edge_attr)
            elif self.model_name in {"physical_er_feature", "deep_physical_er_feature", "physical_er_feature_clipped"}:
                physical_gate = (data.physical_er_gate_clipped if self.model_name == "physical_er_feature_clipped"
                                 else data.physical_er_gate)
                x = layer(x, edge_index, torch.cat((edge_attr, physical_gate[:, None]), dim=-1))
            elif self.model_name == "fixed_er":
                x = layer(x, edge_index, data.fixed_er_gate)
            elif self.model_name == "physical_er_gate":
                x = layer(x, edge_index, data.physical_er_gate)
            else:
                x = layer(x, edge_index)
            x = F.dropout(F.relu(norm(x)), p=self.dropout, training=self.training)
        return x

    def forward(self, data) -> Tensor:
        x = self.encode(data)
        if self.graph_level:
            x = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch)), dim=-1)
        return self.head(x)


class LearnedSpanningMarginal(nn.Module):
    """One differentiable node-feature conductance scorer returning directed c=wR."""

    def __init__(self, in_channels: int, eps: float = 1e-4) -> None:
        super().__init__()
        hidden = max(16, in_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * in_channels, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.eps = eps

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        non_loop = edge_index[0] != edge_index[1]
        directed = edge_index[:, non_loop]
        unique, _ = canonical_undirected_edges(directed, x.size(0))
        src, dst = unique
        pair = torch.cat((x[src] + x[dst], (x[src] - x[dst]).abs()), dim=-1)
        conductance = F.softplus(self.edge_mlp(pair).squeeze(-1)) + self.eps
        marginal = spanning_centrality(
            unique, conductance, x.size(0), compute_dtype=conductance.dtype
        ).marginal
        directed_marginal = expand_undirected_values(directed, unique, marginal, x.size(0))
        if bool(non_loop.all()):
            return directed_marginal
        output = x.new_zeros(edge_index.size(1)); output[non_loop] = directed_marginal
        return output


class PowerHybridModel(nn.Module):
    """Deep local gating with one learned differentiable spanning marginal feature."""

    def __init__(
        self, in_channels: int, out_channels: int, *, edge_channels: int,
        hidden_channels: int = 64, num_layers: int = 7, dropout: float = 0.1,
        graph_level: bool = True,
    ) -> None:
        super().__init__()
        self.graph_level, self.dropout = graph_level, dropout
        self.structural = LearnedSpanningMarginal(in_channels)
        dims = [in_channels] + [hidden_channels] * num_layers
        self.layers = nn.ModuleList([
            EdgeFeatureGateConv(dims[index], dims[index + 1], edge_channels + 1)
            for index in range(num_layers)
        ])
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_channels) for _ in self.layers)
        head_in = 2 * hidden_channels if graph_level else hidden_channels
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_channels), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, data) -> Tensor:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        learned_c = self.structural(x, edge_index)
        augmented = torch.cat((edge_attr, learned_c[:, None]), dim=-1)
        for layer, norm in zip(self.layers, self.norms):
            x = F.dropout(F.relu(norm(layer(x, edge_index, augmented))), p=self.dropout, training=self.training)
        if self.graph_level:
            x = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch)), dim=-1)
        return self.head(x)


class PowerGPSModel(nn.Module):
    """GraphGPS with RWSE and GINE local message passing over edge features."""

    def __init__(
        self, in_channels: int, out_channels: int, *, edge_channels: int, pe_channels: int = 8,
        hidden_channels: int = 48, num_layers: int = 3, dropout: float = 0.1, heads: int = 4,
        graph_level: bool = True,
    ) -> None:
        super().__init__()
        self.graph_level, self.dropout = graph_level, dropout
        self.node_encoder = nn.Linear(in_channels + pe_channels, hidden_channels)
        self.edge_encoder = nn.Linear(edge_channels, hidden_channels)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            local = GINEConv(
                nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, hidden_channels)),
                edge_dim=hidden_channels,
            )
            self.layers.append(GPSConv(hidden_channels, local, heads=heads, dropout=dropout))
        head_in = 2 * hidden_channels if graph_level else hidden_channels
        self.head = nn.Sequential(nn.Linear(head_in, hidden_channels), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_channels, out_channels))

    def forward(self, data) -> Tensor:
        x = self.node_encoder(torch.cat((data.x, data.pe), dim=-1))
        edge_attr = self.edge_encoder(data.edge_attr)
        for layer in self.layers:
            x = layer(x, data.edge_index, batch=data.batch, edge_attr=edge_attr)
        if self.graph_level:
            x = torch.cat((global_mean_pool(x, data.batch), _native_global_max_pool(x, data.batch)), dim=-1)
        return self.head(x)
