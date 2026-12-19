"""V9: graph transformer (GPS-style) with an all-pairs effective-resistance attention bias.

bias_mode = "none"     plain GPS layer (local GCN + global attention), RWSE input
            "fixed"    attention bias from unit-conductance resistance distance (Graphormer-GD-style prior art)
            "learned"  conductances w_e = exp(C tanh(MLP(h_i, h_j)/C)) learned per layer, gradient through R_eff

The learned conductance head is zero-initialised, so "learned" starts exactly at "fixed" (w = 1).
All graphs of a batch are padded to one dense [B, N, N] system: padded nodes are isolated with a unit
diagonal, and every connected component gets its own J/|c| regulariser, so within-component resistances
are exact and padding never changes a real graph's values.  Cholesky is float64.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GCNConv, global_add_pool, global_mean_pool
from torch_geometric.utils import to_dense_batch

from .centrality import _component_labels, canonical_undirected_edges
from .models import _native_global_max_pool


def dense_resistance(edge_index: Tensor, weight: Tensor, batch: Tensor, num_graphs: int,
                     max_nodes: int) -> tuple[Tensor, Tensor, Tensor]:
    """All-pairs effective resistance per graph.

    edge_index: canonical undirected edges (each once, no loops), weight: positive conductance per edge.
    Returns (R [B,N,N] float64, same_component [B,N,N] bool, real_node [B,N] bool).
    """
    device = weight.device
    num_nodes = batch.numel()
    ptr = torch.zeros(num_graphs + 1, dtype=torch.long, device=device)
    ptr[1:] = torch.bincount(batch, minlength=num_graphs).cumsum(0)
    local = torch.arange(num_nodes, device=device) - ptr[batch]
    real = torch.zeros((num_graphs, max_nodes), dtype=torch.bool, device=device)
    real[batch, local] = True

    w = weight.to(torch.float64)
    src, dst = edge_index
    g = batch[src]; ls, ld = local[src], local[dst]
    lap = torch.zeros((num_graphs, max_nodes, max_nodes), dtype=torch.float64, device=device)
    lap.index_put_((g, ls, ld), -w, accumulate=True)
    lap.index_put_((g, ld, ls), -w, accumulate=True)
    lap.index_put_((g, ls, ls), w, accumulate=True)
    lap.index_put_((g, ld, ld), w, accumulate=True)

    comp = _component_labels(num_nodes, edge_index)
    comp_size = torch.bincount(comp).to(torch.float64)
    comp_dense = torch.full((num_graphs, max_nodes), -1, dtype=torch.long, device=device)
    comp_dense[batch, local] = comp
    size_dense = torch.ones((num_graphs, max_nodes), dtype=torch.float64, device=device)
    size_dense[batch, local] = comp_size[comp]
    same = (comp_dense[:, :, None] == comp_dense[:, None, :]) & real[:, :, None] & real[:, None, :]
    system = lap + same.to(torch.float64) / size_dense[:, :, None]
    system = system + torch.diag_embed((~real).to(torch.float64))          # isolated padding nodes
    chol = torch.linalg.cholesky(system)
    eye = torch.eye(max_nodes, dtype=torch.float64, device=device).expand_as(chol)
    linv = torch.linalg.solve_triangular(chol, eye, upper=False)             # no batched-MAGMA potrs
    gamma = linv.transpose(-1, -2) @ linv
    diag = gamma.diagonal(dim1=-2, dim2=-1)
    resistance = (diag[:, :, None] + diag[:, None, :] - 2.0 * gamma).clamp_min(0.0)
    return torch.where(same, resistance, torch.zeros_like(resistance)), same, real


class ResistanceBias(nn.Module):
    """Maps all-pairs resistance to a per-head additive attention bias."""

    def __init__(self, hidden: int, heads: int, learned: bool, log_clip: float = 8.0) -> None:
        super().__init__()
        self.learned, self.log_clip = learned, log_clip
        if learned:
            self.conductance = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.conductance[-1].weight); nn.init.zeros_(self.conductance[-1].bias)
        # Linear map from 4 resistance features to the heads: an MLP over [B, N, N] pairs costs too much memory
        # on Peptides-sized graphs (N up to ~450).
        self.to_heads = nn.Linear(4, heads)

    def resistance(self, h: Tensor, edges: Tensor, batch: Tensor, num_graphs: int, max_nodes: int):
        if self.learned:
            feats = torch.cat((h[edges[0]] + h[edges[1]], (h[edges[0]] - h[edges[1]]).abs()), dim=-1)
            logit = self.conductance(feats).squeeze(-1)
            weight = torch.exp(self.log_clip * torch.tanh(logit / self.log_clip))
        else:
            weight = torch.ones(edges.size(1), dtype=h.dtype, device=h.device)
        return dense_resistance(edges, weight, batch, num_graphs, max_nodes)

    def bias(self, resistance: Tensor, same: Tensor, real: Tensor) -> Tensor:
        r = resistance.to(self.to_heads.weight.dtype)
        lr = torch.log1p(r)
        feats = torch.stack((lr, lr.square(), 1.0 / (1.0 + r), (~same).to(r.dtype)), dim=-1)
        out = self.to_heads(feats).permute(0, 3, 1, 2)                       # [B, H, N, N]
        key_pad = (~real)[:, None, None, :]
        return out.masked_fill(key_pad, float("-inf"))


class RDGPSLayer(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.local = GCNConv(hidden, hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden); self.out = nn.Linear(hidden, hidden)
        self.norm_local, self.norm_attn, self.norm_out = (nn.BatchNorm1d(hidden) for _ in range(3))
        self.ffn = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * hidden, hidden))

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor, bias: Tensor, real: Tensor) -> Tensor:
        h_local = self.norm_local(x + F.dropout(self.local(x, edge_index), self.dropout, self.training))
        dense, _ = to_dense_batch(x, batch, max_num_nodes=real.size(1))
        b, n, d = dense.shape
        q, k, v = self.qkv(dense).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                              dropout_p=self.dropout if self.training else 0.0)
        attn = self.out(attn.transpose(1, 2).reshape(b, n, d))[real]
        h_attn = self.norm_attn(x + F.dropout(attn, self.dropout, self.training))
        h = h_local + h_attn
        return self.norm_out(h + self.ffn(h))


class ResistanceGPS(nn.Module):
    """Graph-level GPS-style model with an optional resistance attention bias."""

    def __init__(self, in_channels: int, out_channels: int, *, bias_mode: str = "learned", hidden: int = 64,
                 layers: int = 4, heads: int = 4, dropout: float = 0.1, pe: int = 8) -> None:
        super().__init__()
        if bias_mode not in {"none", "fixed", "learned"}:
            raise ValueError("bias_mode must be none, fixed or learned")
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.bias_mode, self.heads = bias_mode, heads
        self.input = nn.Linear(in_channels + pe, hidden)
        self.layers = nn.ModuleList(RDGPSLayer(hidden, heads, dropout) for _ in range(layers))
        # "fixed": one resistance per graph shared by all layers, each layer with its own head mapping.
        # "learned": each layer learns its own conductances from its input features (A-ST style).
        self.biases = nn.ModuleList(ResistanceBias(hidden, heads, learned=bias_mode == "learned")
                                    for _ in range(layers)) if bias_mode != "none" else None
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out_channels))

    def forward(self, data) -> Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        num_graphs = int(batch.max().item()) + 1
        max_nodes = int(torch.bincount(batch).max().item())
        h = self.input(torch.cat((x, data.pe), dim=-1))
        edges, _ = canonical_undirected_edges(edge_index, h.size(0))
        _, real = to_dense_batch(h, batch, max_num_nodes=max_nodes)
        fixed = None
        if self.bias_mode == "fixed":
            with torch.no_grad():
                fixed = self.biases[0].resistance(h, edges, batch, num_graphs, max_nodes)
        for i, layer in enumerate(self.layers):
            if self.bias_mode == "none":
                bias = torch.zeros((num_graphs, self.heads, max_nodes, max_nodes), dtype=h.dtype, device=h.device)
                bias = bias.masked_fill((~real)[:, None, None, :], float("-inf"))
            elif self.bias_mode == "fixed":
                bias = self.biases[i].bias(*fixed)
            else:
                bias = self.biases[i].bias(*self.biases[i].resistance(h, edges, batch, num_graphs, max_nodes))
            h = layer(h, edge_index, batch, bias, real)
        pooled = torch.cat((global_mean_pool(h, batch), _native_global_max_pool(h, batch), global_add_pool(h, batch)), dim=-1)
        return self.head(pooled)
