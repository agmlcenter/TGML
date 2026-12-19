from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

from .centrality import _component_labels, canonical_undirected_edges, expand_undirected_values, spanning_centrality


class SpanningTreeConv(nn.Module):
    """Message passing gated by learnable weighted spanning-tree marginals."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        mode: str = "spanning",
        normalize: bool = False,
        eps: float = 1e-4,
        compute_dtype: torch.dtype | None = None,
        compute_device: torch.device | str | None = None,
        log_domain: bool = False,
        zero_init: bool = False,
        logit_clip: float = 8.0,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        valid = {
            "spanning", "spanning_stopgrad", "fixed_er", "fixed_feature",
            "random_er", "degree", "local", "hybrid",
        }
        if mode not in valid:
            raise ValueError(f"mode must be one of {sorted(valid)}")
        self.mode = mode
        self.normalize = normalize
        self.eps = eps
        # V7 Gate-1 stabilisers (all off by default, so V1-V6 behaviour is unchanged):
        #  log_domain  conductance = exp(C*tanh(logit / (temperature*C))).  The spanning
        #              measure is scale invariant, so only log-conductance ratios matter.
        #              Here d log w / d logit ~ 1 over the whole range, whereas for
        #              softplus it decays like 1/logit once an edge is "on", so real
        #              edges cannot be amplified as fast as decoys are suppressed.
        #  zero_init   zero the last edge-MLP layer, so training starts from uniform
        #              conductances (Fixed-ER) and gradients through R_eff are
        #              immediately informative instead of depending on a random start.
        self.log_domain = log_domain
        self.logit_clip = logit_clip
        self.temperature = temperature
        self.compute_dtype = compute_dtype
        self.compute_device = torch.device(compute_device) if compute_device is not None else None
        hidden = max(16, in_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * in_channels, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        if zero_init:
            nn.init.zeros_(self.edge_mlp[-1].weight)
            nn.init.zeros_(self.edge_mlp[-1].bias)
        if mode == "fixed_feature":
            self.feature_gate = nn.Sequential(
                nn.Linear(2 * in_channels + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.message_linear = nn.Linear(in_channels, out_channels, bias=False)
        if mode == "hybrid":
            self.local_score = nn.Sequential(
                nn.Linear(2 * in_channels, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1)
            )
            self.mix_logit = nn.Parameter(torch.tensor(0.0))
        self.last_marginal: Tensor | None = None
        self.last_conductance: Tensor | None = None
        self.last_unique_edges: Tensor | None = None
        self.last_num_nodes: int | None = None

    @staticmethod
    def _symmetric_features(x: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        return torch.cat((x[src] + x[dst], (x[src] - x[dst]).abs()), dim=-1)

    def _unique_gates(self, x: Tensor, unique_edges: Tensor) -> tuple[Tensor, Tensor]:
        features = self._symmetric_features(x, unique_edges)
        def structural(weight: Tensor) -> Tensor:
            if self.compute_device is None or self.compute_device == weight.device:
                return spanning_centrality(
                    unique_edges, weight, x.size(0), compute_dtype=self.compute_dtype or weight.dtype
                ).marginal
            return spanning_centrality(
                unique_edges.to(self.compute_device), weight.to(self.compute_device), x.size(0),
                compute_dtype=self.compute_dtype or weight.dtype,
            ).marginal.to(weight.device)
        if self.mode == "fixed_er":
            conductance = torch.ones(unique_edges.size(1), dtype=x.dtype, device=x.device)
            marginal = structural(conductance)
        elif self.mode == "fixed_feature":
            fixed = torch.ones(unique_edges.size(1), dtype=x.dtype, device=x.device)
            fixed_marginal = structural(fixed)
            conductance = F.softplus(self.feature_gate(torch.cat((features, fixed_marginal[:, None]), dim=-1)).squeeze(-1)) + self.eps
            marginal = conductance
        elif self.mode == "degree":
            src, dst = unique_edges
            degree = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
            degree.index_add_(0, src, torch.ones_like(src, dtype=x.dtype))
            degree.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
            conductance = torch.rsqrt((degree[src] * degree[dst]).clamp_min(1.0))
            marginal = conductance
        elif self.mode == "random_er":
            # A deterministic pseudo-random conductance ablation. Subtracting the
            # batch offset keeps a graph's values stable when its batch changes.
            src, dst = unique_edges
            component = _component_labels(x.size(0), unique_edges)
            node_ids = torch.arange(x.size(0), device=x.device)
            minima = torch.full((int(component.max()) + 1,), x.size(0), dtype=torch.long, device=x.device)
            minima.scatter_reduce_(0, component, node_ids, reduce="amin", include_self=True)
            local_src = src - minima[component[src]]
            local_dst = dst - minima[component[dst]]
            key = (local_src + 1).to(x.dtype) * 12.9898 + (local_dst + 1).to(x.dtype) * 78.233
            conductance = 0.2 + torch.frac(torch.sin(key).abs() * 43758.5453)
            marginal = structural(conductance)
        elif self.mode == "local":
            conductance = F.softplus(self.edge_mlp(features).squeeze(-1)) + self.eps
            marginal = conductance
        else:
            logit = self.edge_mlp(features).squeeze(-1)
            if self.log_domain:
                scaled = logit / self.temperature
                # Smooth bound C*tanh(z/C): |log w| <= C keeps the float64 Cholesky well
                # conditioned, and unlike a hard clamp the gradient never reaches zero.
                conductance = torch.exp(self.logit_clip * torch.tanh(scaled / self.logit_clip))
            else:
                conductance = F.softplus(logit) + self.eps
            marginal = structural(conductance)
            if self.mode == "spanning_stopgrad":
                marginal = marginal.detach()
        self.last_conductance = conductance.detach()
        self.last_marginal = marginal.detach()
        return conductance, marginal

    def compute_directed_gate(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        num_nodes = x.size(0)
        non_loop = edge_index[0] != edge_index[1]
        directed_edges = edge_index[:, non_loop]
        unique_edges, _ = canonical_undirected_edges(directed_edges, num_nodes)
        _, unique_gate = self._unique_gates(x, unique_edges)
        gate = expand_undirected_values(directed_edges, unique_edges, unique_gate, num_nodes)
        self.last_unique_edges = unique_edges.detach()
        self.last_num_nodes = num_nodes
        return directed_edges, gate

    def aggregate(self, x: Tensor, directed_edges: Tensor, gate: Tensor) -> Tensor:
        num_nodes = x.size(0)
        row, col = directed_edges

        if self.mode == "hybrid":
            directed_features = torch.cat((x[row], x[col]), dim=-1)
            local = softmax(self.local_score(directed_features).squeeze(-1), row, num_nodes=num_nodes)
            structural = gate
            structural = structural / torch.zeros(num_nodes, dtype=x.dtype, device=x.device).index_add_(0, row, structural).clamp_min(self.eps)[row]
            mix = torch.sigmoid(self.mix_logit)
            gate = mix * structural + (1.0 - mix) * local
        elif self.normalize:
            denominator = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
            denominator.index_add_(0, row, gate)
            gate = gate / denominator.clamp_min(self.eps)[row]

        messages = gate.unsqueeze(-1) * self.message_linear(x)[col]
        aggregated = torch.zeros((num_nodes, messages.size(-1)), dtype=messages.dtype, device=x.device)
        aggregated.index_add_(0, row, messages)
        return self.self_linear(x) + aggregated

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        precomputed_gate: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        directed_edges, gate = precomputed_gate or self.compute_directed_gate(x, edge_index)
        return self.aggregate(x, directed_edges, gate)


class StructuralGateConv(nn.Module):
    """A cheap message layer that reuses a gate computed by an earlier layer."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.message_linear = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: Tensor, shared_gate: tuple[Tensor, Tensor]) -> Tensor:
        edge_index, gate = shared_gate
        row, col = edge_index
        # Spanning marginals are already probabilities.  Preserve their
        # absolute mass: neighbour-wise softmax normalization would erase the
        # structural signal whenever neighbouring features are identical.
        messages = gate.unsqueeze(-1) * self.message_linear(x)[col]
        aggregated = torch.zeros((x.size(0), messages.size(-1)), dtype=x.dtype, device=x.device)
        aggregated.index_add_(0, row, messages)
        return self.self_linear(x) + aggregated


class CachedGateConv(nn.Module):
    """Message layer driven by a precomputed directed structural gate."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.message_linear = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor, gate: Tensor) -> Tensor:
        non_loop = edge_index[0] != edge_index[1]
        row, col = edge_index[:, non_loop]
        gate = gate[non_loop]
        messages = gate.unsqueeze(-1) * self.message_linear(x)[col]
        aggregated = torch.zeros((x.size(0), messages.size(-1)), dtype=x.dtype, device=x.device)
        aggregated.index_add_(0, row, messages)
        return self.self_linear(x) + aggregated


class EdgeFeatureGateConv(nn.Module):
    """Local feature gate using node-pair features and supplied edge features."""

    def __init__(self, in_channels: int, out_channels: int, edge_channels: int, eps: float = 1e-4) -> None:
        super().__init__()
        hidden = max(16, in_channels, edge_channels)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * in_channels + edge_channels, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.message_linear = nn.Linear(in_channels, out_channels, bias=False)
        self.eps = eps

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        non_loop = edge_index[0] != edge_index[1]
        row, col = edge_index[:, non_loop]
        attr = edge_attr[non_loop]
        pair = torch.cat((x[row] + x[col], (x[row] - x[col]).abs(), attr), dim=-1)
        gate = F.softplus(self.gate_mlp(pair).squeeze(-1)) + self.eps
        messages = gate.unsqueeze(-1) * self.message_linear(x)[col]
        aggregated = torch.zeros((x.size(0), messages.size(-1)), dtype=x.dtype, device=x.device)
        aggregated.index_add_(0, row, messages)
        return self.self_linear(x) + aggregated


class MultiHeadSpanningTreeConv(nn.Module):
    """Independent spanning-tree distributions analogous to multi-head attention."""

    def __init__(self, in_channels: int, out_channels: int, heads: int = 4) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError("heads must be positive")
        self.num_heads = heads
        head_channels = (out_channels + heads - 1) // heads
        self.heads = nn.ModuleList(
            SpanningTreeConv(in_channels, head_channels, mode="spanning") for _ in range(heads)
        )
        concatenated = heads * head_channels
        self.projection = nn.Identity() if concatenated == out_channels else nn.Linear(concatenated, out_channels)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        return self.projection(torch.cat([head(x, edge_index) for head in self.heads], dim=-1))


class DiffWireCTConv(nn.Module):
    """Sparse adaptation of DiffWire's differentiable CT-Layer.

    The official CT-Layer learns an embedding ``s`` and weights existing edges
    by pairwise distances in that embedding. We retain its commute-time and
    orthogonality regularizers while avoiding padded dense batches.
    """

    def __init__(self, in_channels: int, out_channels: int, embedding_channels: int = 16, eps: float = 1e-8) -> None:
        super().__init__()
        self.assignment = nn.Linear(in_channels, embedding_channels)
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.message_linear = nn.Linear(in_channels, out_channels, bias=False)
        self.eps = eps
        self.last_aux_loss = torch.tensor(0.0)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        non_loop = edge_index[0] != edge_index[1]
        directed = edge_index[:, non_loop]
        unique, _ = canonical_undirected_edges(directed, x.size(0))
        src, dst = unique
        s = torch.tanh(self.assignment(x))
        distance = torch.linalg.vector_norm(s[src] - s[dst], dim=-1).clamp_min(self.eps)
        directed_distance = expand_undirected_values(directed, unique, distance, x.size(0))
        row, col = directed
        denominator = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        denominator.index_add_(0, row, directed_distance)
        gate = directed_distance / denominator.clamp_min(self.eps)[row]
        messages = gate.unsqueeze(-1) * self.message_linear(x)[col]
        aggregated = torch.zeros((x.size(0), messages.size(-1)), dtype=x.dtype, device=x.device)
        aggregated.index_add_(0, row, messages)

        degree = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        degree.index_add_(0, src, torch.ones_like(src, dtype=x.dtype))
        degree.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        ct_num = ((s[src] - s[dst]) ** 2).sum()
        ct_den = (degree[:, None] * s.square()).sum().clamp_min(self.eps)
        component = _component_labels(x.size(0), unique)
        orthogonality = x.new_zeros(())
        for component_id in torch.unique(component).tolist():
            sc = s[component == component_id]
            gram = sc.T @ sc
            gram = gram / torch.linalg.matrix_norm(gram).clamp_min(self.eps)
            identity = torch.eye(gram.size(0), dtype=x.dtype, device=x.device)
            identity = identity / torch.linalg.matrix_norm(identity)
            orthogonality = orthogonality + torch.linalg.matrix_norm(gram - identity)
        orthogonality = orthogonality / max(1, int(component.max().item()) + 1)
        self.last_aux_loss = ct_num / ct_den + orthogonality
        return self.self_linear(x) + aggregated

