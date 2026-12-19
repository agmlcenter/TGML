from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GINConv, global_add_pool, global_mean_pool

from .layers import DiffWireCTConv, MultiHeadSpanningTreeConv, SpanningTreeConv, StructuralGateConv


def _native_global_max_pool(x: Tensor, batch: Tensor) -> Tensor:
    """Max readout using native PyTorch, without an optional torch-scatter dependency."""
    num_graphs = int(batch.max().item()) + 1
    index = batch[:, None].expand_as(x)
    initial = x.new_full((num_graphs, x.size(1)), -torch.inf)
    return initial.scatter_reduce(0, index, x, reduce="amax", include_self=True)


class GraphClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        *,
        model: str = "st_a",
        hidden_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
        heads: int = 4,
        auxiliary_weight: float = 0.1,
        readout: str = "mean",
    ) -> None:
        super().__init__()
        if readout not in {"mean", "mean_max", "add_mean_max"}:
            raise ValueError("readout must be 'mean', 'mean_max' or 'add_mean_max'")
        # "*_stable" models are the V7 Gate-1 variants: zero-initialised, log-domain
        # conductance MLP in every spanning layer that computes a structure.
        stable = model.endswith("_stable")
        model = model[: -len("_stable")] if stable else model
        st_kwargs = dict(log_domain=True, zero_init=True, compute_dtype=torch.float64) if stable else {}
        self.dropout = dropout
        self.model_name = model
        self.auxiliary_weight = auxiliary_weight
        self.readout = readout
        dims = [in_channels] + [hidden_channels] * num_layers
        layers: list[nn.Module] = []
        for layer_idx in range(num_layers):
            d_in, d_out = dims[layer_idx], dims[layer_idx + 1]
            if model in {"gcn", "fosr", "sdrf"}:
                layer = GCNConv(d_in, d_out)
            elif model == "gat":
                layer = GATConv(d_in, d_out, heads=4, concat=False, dropout=dropout)
            elif model == "gin":
                layer = GINConv(nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out)))
            elif model == "st_c":
                layer = MultiHeadSpanningTreeConv(d_in, d_out, heads=heads)
            elif model == "st_d":
                layer = (SpanningTreeConv(d_in, d_out, mode="spanning", **st_kwargs)
                         if layer_idx == 0 else StructuralGateConv(d_in, d_out))
            elif model == "st_r":
                # Periodic-refresh ST: factorize at the input and once again
                # halfway through the network, reusing each gate in between.
                # This interpolates between D-ST (one factorization) and A-ST
                # (one factorization per layer) without changing the readout.
                refresh_layers = {0, num_layers // 2}
                layer = (SpanningTreeConv(d_in, d_out, mode="spanning", **st_kwargs)
                         if layer_idx in refresh_layers else StructuralGateConv(d_in, d_out))
            elif model == "diffwire":
                layer = DiffWireCTConv(d_in, d_out)
            else:
                mode = {
                    "st_a": "spanning",
                    "st_b": "hybrid",
                    "local_gate": "local",
                    "fixed_er": "fixed_er",
                    "fixed_feature": "fixed_feature",
                    "degree_gate": "degree",
                    "random_er": "random_er",
                    "stopgrad": "spanning_stopgrad",
                }.get(model)
                if mode is None:
                    raise ValueError(f"Unknown model: {model}")
                layer = SpanningTreeConv(d_in, d_out, mode=mode, **(st_kwargs if mode == "spanning" else {}))
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_channels) for _ in range(num_layers))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * {"mean": 1, "mean_max": 2, "add_mean_max": 3}[readout], hidden_channels),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_channels, num_classes)
        )

    def encode(self, x: Tensor, edge_index: Tensor) -> Tensor:
        shared_gate = None
        for layer_index, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            if self.model_name in {"st_d", "st_r"}:
                refresh = self.model_name == "st_d" and layer_index == 0
                refresh = refresh or self.model_name == "st_r" and layer_index in {0, len(self.layers) // 2}
                if refresh:
                    shared_gate = layer.compute_directed_gate(x, edge_index)
                    x = layer(x, edge_index, precomputed_gate=shared_gate)
                else:
                    x = layer(x, shared_gate)
            else:
                x = layer(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def auxiliary_loss(self) -> Tensor:
        losses = [layer.last_aux_loss for layer in self.layers if isinstance(layer, DiffWireCTConv)]
        if not losses:
            return next(self.parameters()).new_zeros(())
        return self.auxiliary_weight * torch.stack(losses).sum()

    def forward(self, data) -> Tensor:
        x = self.encode(data.x, data.edge_index)
        pooled = global_mean_pool(x, data.batch)
        if self.readout in {"mean_max", "add_mean_max"}:
            pooled = torch.cat((pooled, _native_global_max_pool(x, data.batch)), dim=-1)
        if self.readout == "add_mean_max":
            pooled = torch.cat((pooled, global_add_pool(x, data.batch)), dim=-1)
        return self.classifier(pooled)


class GraphRegressor(GraphClassifier):
    """Graph-level scalar regressor sharing the exact classification backbone."""

    def __init__(self, in_channels: int, **kwargs) -> None:
        super().__init__(in_channels, 1, **kwargs)

    def forward(self, data) -> Tensor:
        return super().forward(data).view(-1)


class NodeRegressor(GraphClassifier):
    """Node-level regressor used for homogeneous bus targets in OPFData."""

    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        super().__init__(in_channels, out_channels, **kwargs)

    def forward(self, data) -> Tensor:
        return self.classifier(self.encode(data.x, data.edge_index))


class AnchorClassifier(GraphClassifier):
    """Synthetic-task model that reads only the designated left anchor."""

    def forward(self, data) -> Tensor:
        x = self.encode(data.x, data.edge_index)
        anchor_mask = data.anchor.view(-1).bool()
        return self.classifier(x[anchor_mask])

