from __future__ import annotations

import os

from dataclasses import dataclass
from collections import OrderedDict

import torch
from torch import Tensor


_COMPONENT_CACHE: OrderedDict[tuple, tuple[Tensor, Tensor]] = OrderedDict()
_COMPONENT_CACHE_SIZE = 16


@dataclass(frozen=True)
class CentralityResult:
    conductance: Tensor
    resistance: Tensor
    marginal: Tensor
    component: Tensor


def canonical_undirected_edges(edge_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
    """Return each non-loop undirected edge once and an inverse map.

    The inverse map corresponds only to non-loop columns in the original edge list.
    """
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    src, dst = edge_index.long()
    mask = src != dst
    src, dst = src[mask], dst[mask]
    lo, hi = torch.minimum(src, dst), torch.maximum(src, dst)
    key = lo * num_nodes + hi
    unique_key, inverse = torch.unique(key, sorted=True, return_inverse=True)
    return torch.stack((unique_key // num_nodes, unique_key % num_nodes)), inverse


def _component_labels(num_nodes: int, edge_index: Tensor) -> Tensor:
    """Topology-only union-find; labels are returned on edge_index.device."""
    # Multi-head/layer models repeatedly request components for the exact same
    # sorted topology. Verify equality before reuse so this is an exact cache,
    # not a probabilistic graph hash.
    if edge_index.numel():
        encoded = edge_index[0].to(torch.int64) * num_nodes + edge_index[1]
        checksum = int(encoded.sum().item())
    else:
        checksum = 0
    key = (str(edge_index.device), num_nodes, edge_index.size(1), checksum)
    cached = _COMPONENT_CACHE.get(key)
    if cached is not None and torch.equal(cached[0], edge_index):
        _COMPONENT_CACHE.move_to_end(key)
        return cached[1]
    parent = list(range(num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edge_index.detach().cpu().t().tolist():
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
    roots: dict[int, int] = {}
    labels = []
    for node in range(num_nodes):
        root = find(node)
        roots.setdefault(root, len(roots))
        labels.append(roots[root])
    result = torch.tensor(labels, dtype=torch.long, device=edge_index.device)
    _COMPONENT_CACHE[key] = (edge_index.detach().clone(), result)
    _COMPONENT_CACHE.move_to_end(key)
    while len(_COMPONENT_CACHE) > _COMPONENT_CACHE_SIZE:
        _COMPONENT_CACHE.popitem(last=False)
    return result


def _spd_inverse_from_cholesky(chol: Tensor) -> Tensor:
    """Inverse of L L^T.  ``SCGNN_SAFE_INVERSE=1`` swaps the batched MAGMA ``potrs`` call
    (which raised ``illegal memory access`` on Kaggle torch 2.11+cu130) for two triangular
    solves.  Both are differentiable and agree to rounding; the default is unchanged so
    V1-V6 results remain reproducible.
    """
    if os.environ.get("SCGNN_SAFE_INVERSE") == "1":
        identity = torch.eye(chol.size(-1), dtype=chol.dtype, device=chol.device).expand_as(chol)
        linv = torch.linalg.solve_triangular(chol, identity, upper=False)
        return linv.transpose(-1, -2) @ linv
    return torch.cholesky_inverse(chol)


def spanning_centrality(
    edge_index: Tensor,
    conductance: Tensor,
    num_nodes: int,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> CentralityResult:
    """Exact weighted spanning-tree edge marginals using effective resistance.

    ``edge_index`` must contain each undirected, non-loop edge exactly once.
    Disconnected graphs are supported component-wise. Gradients flow through the
    Cholesky solve to ``conductance``.
    """
    if edge_index.size(1) != conductance.numel():
        raise ValueError("conductance must contain one value per undirected edge")
    if conductance.numel() and torch.any(conductance <= 0):
        raise ValueError("conductances must be strictly positive")
    device = conductance.device
    edges = edge_index.to(device=device, dtype=torch.long)
    component = _component_labels(num_nodes, edges)
    if conductance.numel() == 0:
        empty = conductance.clone()
        return CentralityResult(conductance, empty, empty, component)

    # Solve components separately by size. A PyG batch is block diagonal;
    # factoring one padded matrix would turn sum O(n_g^3) into
    # O((sum n_g)^3).  All components of a size are assembled and solved with
    # vectorized indexed operations -- no Python loop over individual graphs.
    src, dst = edges
    component_count = int(component.max().item()) + 1
    component_sizes = torch.bincount(component, minlength=component_count)
    sorted_nodes = torch.argsort(component, stable=True)
    offsets = component_sizes.cumsum(0) - component_sizes
    local_index = torch.empty(num_nodes, dtype=torch.long, device=device)
    local_index[sorted_nodes] = torch.arange(num_nodes, device=device) - torch.repeat_interleave(offsets, component_sizes)
    edge_component = component[src]

    edge_parts: list[Tensor] = []
    resistance_parts: list[Tensor] = []
    active_sizes = torch.unique(component_sizes[edge_component])
    for size_tensor in active_sizes:
        size = int(size_tensor.item())
        edge_ids = torch.where(component_sizes[edge_component] == size)[0]
        active_components = torch.unique(edge_component[edge_ids], sorted=True)
        component_to_batch = torch.full((component_count,), -1, dtype=torch.long, device=device)
        component_to_batch[active_components] = torch.arange(active_components.numel(), device=device)
        batch_index = component_to_batch[edge_component[edge_ids]]
        local_src, local_dst = local_index[src[edge_ids]], local_index[dst[edge_ids]]
        weight = conductance[edge_ids].to(compute_dtype)
        matrices = torch.zeros((active_components.numel(), size, size), dtype=compute_dtype, device=device)
        matrices.index_put_((batch_index, local_src, local_dst), -weight, accumulate=True)
        matrices.index_put_((batch_index, local_dst, local_src), -weight, accumulate=True)
        degree = torch.zeros((active_components.numel(), size), dtype=compute_dtype, device=device)
        degree.index_put_((batch_index, local_src), weight, accumulate=True)
        degree.index_put_((batch_index, local_dst), weight, accumulate=True)
        matrices = matrices + torch.diag_embed(degree)
        regularizer = torch.full_like(matrices, 1.0 / size)
        try:
            chol = torch.linalg.cholesky(matrices + regularizer)
        except RuntimeError:
            if matrices.dtype == torch.float64:
                raise
            # A very wide learned-conductance range can make this theoretically
            # SPD matrix fail FP32 factorization. Rebuild it from the original
            # weights in FP64; casting the rounded FP32 matrix is insufficient.
            weight = conductance[edge_ids].to(torch.float64)
            matrices = torch.zeros((active_components.numel(), size, size), dtype=torch.float64, device=device)
            matrices.index_put_((batch_index, local_src, local_dst), -weight, accumulate=True)
            matrices.index_put_((batch_index, local_dst, local_src), -weight, accumulate=True)
            degree = torch.zeros((active_components.numel(), size), dtype=torch.float64, device=device)
            degree.index_put_((batch_index, local_src), weight, accumulate=True)
            degree.index_put_((batch_index, local_dst), weight, accumulate=True)
            matrices = matrices + torch.diag_embed(degree)
            regularizer = torch.full_like(matrices, 1.0 / size)
            chol = torch.linalg.cholesky(matrices + regularizer)
        inverses = _spd_inverse_from_cholesky(chol)
        diagonal = inverses.diagonal(dim1=-2, dim2=-1)
        resistance = (
            diagonal[batch_index, local_src] + diagonal[batch_index, local_dst]
            - 2.0 * inverses[batch_index, local_src, local_dst]
        )
        edge_parts.append(edge_ids)
        resistance_parts.append(resistance)
    order = torch.cat(edge_parts)
    resistance_unsorted = torch.cat(resistance_parts)
    resistance = resistance_unsorted[torch.argsort(order)]
    marginal = conductance.to(compute_dtype) * resistance
    return CentralityResult(
        conductance=conductance,
        resistance=resistance.to(conductance.dtype),
        marginal=marginal.to(conductance.dtype),
        component=component,
    )


def expand_undirected_values(edge_index: Tensor, unique_edges: Tensor, values: Tensor, num_nodes: int) -> Tensor:
    """Map values on canonical edges back to an arbitrary directed edge list."""
    src, dst = edge_index.long()
    lo, hi = torch.minimum(src, dst), torch.maximum(src, dst)
    keys = lo * num_nodes + hi
    unique_keys = unique_edges[0] * num_nodes + unique_edges[1]
    positions = torch.searchsorted(unique_keys, keys)
    if unique_keys.numel() == 0 or torch.any(positions >= unique_keys.numel()) or torch.any(unique_keys[positions] != keys):
        raise ValueError("edge_index contains an edge absent from unique_edges")
    return values[positions]

