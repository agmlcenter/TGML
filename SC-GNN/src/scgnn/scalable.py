from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .centrality import canonical_undirected_edges, expand_undirected_values


def _laplacian_matvec(edge_index: Tensor, conductance: Tensor, value: Tensor, ridge: float) -> Tensor:
    """Multiply one or more vectors by a sparse weighted Laplacian."""
    src, dst = edge_index
    difference = value[src] - value[dst]
    weighted = conductance[:, None] * difference
    output = value.new_zeros(value.shape)
    output.index_add_(0, src, weighted)
    output.index_add_(0, dst, -weighted)
    if ridge:
        output = output + ridge * value
    return output


def _stable_rademacher(edge_index: Tensor, node_batch: Tensor, projections: int, dtype: torch.dtype) -> Tensor:
    """Deterministic per-graph signs, invariant to PyG batch composition."""
    src, dst = edge_index
    graph = node_batch[src]
    node_ids = torch.arange(node_batch.numel(), device=edge_index.device)
    num_graphs = int(node_batch.max().item()) + 1 if node_batch.numel() else 0
    starts = torch.full((num_graphs,), node_batch.numel(), dtype=torch.long, device=edge_index.device)
    starts.scatter_reduce_(0, node_batch, node_ids, reduce="amin", include_self=True)
    local_src = src - starts[graph]
    local_dst = dst - starts[graph]
    projection = torch.arange(1, projections + 1, device=edge_index.device, dtype=torch.long)[None, :]
    # Integer avalanche hashing avoids the strong cross-edge correlations
    # produced by trigonometric pseudo-random formulas on regular graphs.
    key = (local_src[:, None] + 1) * 73_856_093
    key = torch.bitwise_xor(key, (local_dst[:, None] + 1) * 19_349_663)
    key = torch.bitwise_xor(key, projection * 83_492_791)
    key = torch.bitwise_xor(key, key >> 13)
    key = key * 1_274_126_177
    key = torch.bitwise_xor(key, key >> 16)
    return torch.where(((key >> 32) & 1).eq(0), 1.0, -1.0).to(dtype) / math.sqrt(projections)


def approximate_spanning_marginals(
    edge_index: Tensor,
    conductance: Tensor,
    num_nodes: int,
    *,
    node_batch: Tensor | None = None,
    num_projections: int = 16,
    cg_iterations: int = 32,
    ridge: float = 1e-5,
    calibrate_foster: bool = True,
) -> Tensor:
    """Approximate weighted spanning-tree marginals in sparse near-linear steps.

    This implements the random-projection effective-resistance estimator. Each
    projection requires a Laplacian solve, performed with differentiable
    Jacobi-preconditioned conjugate gradients. Complexity is
    ``O(projections * iterations * (nodes + edges))`` and no dense Laplacian is
    constructed. ``edge_index`` contains every undirected edge exactly once.
    """
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    if conductance.numel() != edge_index.size(1):
        raise ValueError("conductance must contain one value per undirected edge")
    if num_projections < 1 or cg_iterations < 1:
        raise ValueError("num_projections and cg_iterations must be positive")
    if conductance.numel() == 0:
        return conductance.clone()
    if node_batch is None:
        node_batch = torch.zeros(num_nodes, dtype=torch.long, device=edge_index.device)
    else:
        node_batch = node_batch.to(device=edge_index.device, dtype=torch.long)

    dtype = conductance.dtype
    src, dst = edge_index
    signs = _stable_rademacher(edge_index, node_batch, num_projections, dtype)
    incidence_projection = conductance.clamp_min(1e-12).sqrt()[:, None] * signs
    rhs = conductance.new_zeros((num_nodes, num_projections))
    rhs.index_add_(0, src, incidence_projection)
    rhs.index_add_(0, dst, -incidence_projection)

    degree = conductance.new_zeros(num_nodes)
    degree.index_add_(0, src, conductance)
    degree.index_add_(0, dst, conductance)
    inverse_diagonal = (degree + ridge).clamp_min(1e-8).reciprocal()[:, None]

    solution = torch.zeros_like(rhs)
    residual = rhs
    preconditioned = inverse_diagonal * residual
    direction = preconditioned
    residual_dot = (residual * preconditioned).sum(dim=0)
    for _ in range(cg_iterations):
        product = _laplacian_matvec(edge_index, conductance, direction, ridge)
        denominator = (direction * product).sum(dim=0).clamp_min(1e-20)
        step = residual_dot / denominator
        solution = solution + direction * step[None, :]
        residual = residual - product * step[None, :]
        next_preconditioned = inverse_diagonal * residual
        next_dot = (residual * next_preconditioned).sum(dim=0)
        beta = next_dot / residual_dot.clamp_min(1e-20)
        direction = next_preconditioned + direction * beta[None, :]
        preconditioned, residual_dot = next_preconditioned, next_dot

    resistance = (solution[src] - solution[dst]).square().sum(dim=-1)
    marginal = conductance * resistance
    if calibrate_foster:
        edge_graph = node_batch[src]
        num_graphs = int(node_batch.max().item()) + 1
        mass = conductance.new_zeros(num_graphs).index_add_(0, edge_graph, marginal)
        node_count = torch.bincount(node_batch, minlength=num_graphs).to(dtype)
        target = (node_count - 1.0).clamp_min(0.0)
        marginal = marginal * (target / mass.clamp_min(1e-12))[edge_graph]
    return marginal.clamp(min=0.0, max=1.0)


class ApproxSpanningConv(nn.Module):
    """Message passing with sparse approximate spanning-tree marginals."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_channels: int,
        *,
        mode: str = "learned",
        num_projections: int = 16,
        cg_iterations: int = 32,
    ) -> None:
        super().__init__()
        if mode not in {"learned", "fixed_er", "local"}:
            raise ValueError("mode must be learned, fixed_er, or local")
        self.mode, self.num_projections, self.cg_iterations = mode, num_projections, cg_iterations
        hidden = max(32, in_channels)
        self.edge_mlp = None if mode == "fixed_er" else nn.Sequential(
            nn.Linear(2 * in_channels + edge_channels, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.message_linear = nn.Linear(in_channels, out_channels, bias=False)
        self.last_conductance: Tensor | None = None
        self.last_marginal: Tensor | None = None

    @staticmethod
    def _unique_edge_attributes(edge_index: Tensor, edge_attr: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
        non_loop = edge_index[0] != edge_index[1]
        directed = edge_index[:, non_loop]
        unique, inverse = canonical_undirected_edges(directed, num_nodes)
        attributes = edge_attr[non_loop]
        if attributes.ndim == 1:
            attributes = attributes[:, None]
        combined = attributes.new_zeros((unique.size(1), attributes.size(1)))
        combined.index_add_(0, inverse, attributes)
        count = attributes.new_zeros(unique.size(1))
        count.index_add_(0, inverse, torch.ones_like(inverse, dtype=attributes.dtype))
        return unique, combined / count.clamp_min(1.0)[:, None]

    def compute_gate(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, node_batch: Tensor) -> tuple[Tensor, Tensor]:
        unique, unique_attr = self._unique_edge_attributes(edge_index, edge_attr, x.size(0))
        src, dst = unique
        features = torch.cat((x[src] + x[dst], (x[src] - x[dst]).abs(), unique_attr), dim=-1)
        if self.mode == "fixed_er":
            conductance = torch.ones(unique.size(1), dtype=x.dtype, device=x.device)
        else:
            assert self.edge_mlp is not None
            conductance = F.softplus(self.edge_mlp(features).squeeze(-1)) + 1e-4
        if self.mode == "local":
            marginal = conductance
        else:
            marginal = approximate_spanning_marginals(
                unique, conductance, x.size(0), node_batch=node_batch,
                num_projections=self.num_projections, cg_iterations=self.cg_iterations,
            )
        non_loop = edge_index[0] != edge_index[1]
        directed = edge_index[:, non_loop]
        gate = expand_undirected_values(directed, unique, marginal, x.size(0))
        self.last_conductance, self.last_marginal = conductance.detach(), marginal.detach()
        return directed, gate

    def aggregate(self, x: Tensor, directed: Tensor, gate: Tensor) -> Tensor:
        row, col = directed
        messages = gate[:, None] * self.message_linear(x)[col]
        output = self.self_linear(x)
        output.index_add_(0, row, messages)
        return output

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        node_batch: Tensor,
        precomputed_gate: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        directed, gate = precomputed_gate or self.compute_gate(x, edge_index, edge_attr, node_batch)
        return self.aggregate(x, directed, gate)


class MultiHeadApproxSpanningConv(nn.Module):
    def __init__(self, channels: int, edge_channels: int, heads: int = 4, num_projections: int = 16, cg_iterations: int = 32) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.heads = nn.ModuleList(
            ApproxSpanningConv(channels, channels // heads, edge_channels, num_projections=num_projections, cg_iterations=cg_iterations)
            for _ in range(heads)
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, node_batch: Tensor) -> Tensor:
        return torch.cat([head(x, edge_index, edge_attr, node_batch) for head in self.heads], dim=-1)
