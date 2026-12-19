"""V13: dependency-free port of GRIT (Ma et al., ICML 2023) for ZINC, plus effective-resistance channels.

Ported from https://github.com/LiamMa/GRIT @ 6c988ea600a606fbb49a2246c64a2d37396b3ab5
(grit/layer/grit_layer.py, grit/network/grit_model.py, grit/encoder/rrwp_encoder.py,
grit/transform/rrwp.py, configs/GRIT/zinc-GRIT-RRWP.yaml).  torch_scatter / torch_sparse / graphgym
are replaced by plain PyTorch; the computation is the same:

* full attention over all ordered node pairs of a graph (self pairs included);
* pair attribute = bond-type embedding (bonds only; zero otherwise) + Linear_noBias(RRWP_ij), with
  RRWP_ij = [I, P, P^2, ..., P^20]_ij, P = D^-1 A, for the pair (query i, key j);
* node input = atom embedding + Linear_noBias(RRWP_ii);
* GRIT attention (signed-sqrt edge gating, clamp 5, attn dropout 0.2, edge-enhanced values,
  degree scaler, O_h / O_e, BatchNorm, FFN), 10 layers, hidden 64, 8 heads, sum pooling,
  SAN graph head 64-32-16-8-1.

bias modes
  "grit"      the reproduction
  "grit_rd"   pair input additionally gets [R, 1/(1+R), log(1+R)] (unit-conductance effective resistance =
              spanning edge centrality for bonds) and node input gets [L+_ii, log(L+_ii + 1e-3)]
  "grit_rdl"  as grit_rd, and every layer adds W_l (feat(R_l) - feat(R_fixed)) to the pair state, where R_l
              comes from conductances learned from that layer's node states (zero-initialised: the model
              starts exactly at grit_rd); gradient flows through the float64 Cholesky.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import to_dense_adj, to_dense_batch

from .resistance_transformer import dense_resistance

MODES = ("grit", "grit_rd", "grit_rdl")
KSTEPS = 21
RES_DIM = 3


def _scatter_add(src: Tensor, index: Tensor, size: int) -> Tensor:
    out = src.new_zeros((size,) + src.shape[1:])
    return out.index_add_(0, index, src)


def _segment_softmax(score: Tensor, index: Tensor, size: int) -> Tensor:
    """pyg_softmax of GRIT: softmax over all entries sharing `index` (dim 0)."""
    expanded = index.view(-1, *([1] * (score.dim() - 1))).expand_as(score)
    maxima = score.new_full((size,) + score.shape[1:], -math.inf).scatter_reduce(0, expanded, score, "amax", include_self=True)
    out = (score - maxima[index]).exp()
    return out / (_scatter_add(out, index, size)[index] + 1e-16)


def resistance_features(r: Tensor) -> Tensor:
    return torch.stack((r, 1.0 / (1.0 + r), torch.log1p(r)), dim=-1)


def lplus_diagonal(r: Tensor, same: Tensor) -> Tensor:
    """L^+_ii from resistances: L+_ii = (1/s) sum_j R_ij - (1/(2 s^2)) sum_{j,k} R_jk within i's component."""
    rs = (r * same).sum(-1)                                    # [B, N]
    size = same.sum(-1).clamp_min(1).to(r.dtype)
    total = (same.to(r.dtype) @ rs.unsqueeze(-1)).squeeze(-1)  # sum over i's component of row sums
    return rs / size - total / (2.0 * size * size)


class PairStructure:
    """Dense per-batch structure: all ordered pairs, RRWP, (optional) resistance."""

    def __init__(self, batch, need_resistance: bool) -> None:
        b = batch.batch
        self.num_graphs = int(batch.num_graphs)
        counts = torch.bincount(b, minlength=self.num_graphs)
        self.max_nodes = int(counts.max())
        _, real = to_dense_batch(torch.zeros_like(b), b, max_num_nodes=self.max_nodes)
        self.real = real
        ptr = torch.zeros(self.num_graphs + 1, dtype=torch.long, device=b.device); ptr[1:] = counts.cumsum(0)
        self.ptr = ptr
        pair_mask = real[:, :, None] & real[:, None, :]
        g, i, j = pair_mask.nonzero(as_tuple=True)                 # query i (destination), key j (source)
        self.g, self.i, self.j = g, i, j
        self.dst, self.src = ptr[g] + i, ptr[g] + j
        adj = to_dense_adj(batch.edge_index, b, max_num_nodes=self.max_nodes)     # [B, N, N]
        adj = (adj > 0).to(torch.float)
        deg = adj.sum(-1)
        self.log_deg = torch.log(deg[real] + 1.0).unsqueeze(-1)
        p = adj / deg.clamp_min(1.0).unsqueeze(-1)                 # D^-1 A, isolated rows zero
        eye = torch.eye(self.max_nodes, device=adj.device).expand_as(adj)
        powers, out = [eye, p], p
        for _ in range(KSTEPS - 2):
            out = out @ p
            powers.append(out)
        pe = torch.stack(powers, dim=-1)                           # [B, N, N, K]
        self.rrwp_rel = pe[g, i, j]                                # [P, K]
        self.rrwp_abs = pe.diagonal(dim1=1, dim2=2).transpose(1, 2)[real]   # [n, K]
        bond = to_dense_adj(batch.edge_index, b, edge_attr=batch.edge_attr.view(-1).float(), max_num_nodes=self.max_nodes)
        self.bond = bond[g, i, j].round().long()                   # 0 = no bond (and self pairs)
        src, dst = batch.edge_index
        keep = src < dst
        self.undirected = batch.edge_index[:, keep]
        self.resistance = None
        if need_resistance:
            with torch.no_grad():
                w = torch.ones(self.undirected.size(1), device=b.device)
                r, same, _ = dense_resistance(self.undirected, w, b, self.num_graphs, self.max_nodes)
            self.same = same
            self.resistance = r
            self.res_pair = resistance_features(r[g, i, j]).float()
            d = lplus_diagonal(r, same)[real]
            self.res_node = torch.stack((d, torch.log(d.clamp_min(0) + 1e-3)), -1).float()

    def pair_resistance(self, r: Tensor) -> Tensor:
        return resistance_features(r[self.g, self.i, self.j]).float()


class GritAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, attn_dropout: float, clamp: float = 5.0) -> None:
        super().__init__()
        self.heads, self.dim, self.clamp = heads, hidden // heads, clamp
        d = self.dim
        self.Q = nn.Linear(hidden, d * heads, bias=True)
        self.K = nn.Linear(hidden, d * heads, bias=False)
        self.E = nn.Linear(hidden, d * heads * 2, bias=True)
        self.V = nn.Linear(hidden, d * heads, bias=False)
        for lin in (self.Q, self.K, self.E, self.V):
            nn.init.xavier_normal_(lin.weight)
        self.Aw = nn.Parameter(torch.zeros(d, heads, 1)); nn.init.xavier_normal_(self.Aw)
        self.VeRow = nn.Parameter(torch.zeros(d, heads, d)); nn.init.xavier_normal_(self.VeRow)
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, x: Tensor, e: Tensor, src: Tensor, dst: Tensor) -> tuple[Tensor, Tensor]:
        n, h, d = x.size(0), self.heads, self.dim
        q, k, v = self.Q(x).view(n, h, d), self.K(x).view(n, h, d), self.V(x).view(n, h, d)
        ee = self.E(e).view(-1, h, 2 * d)
        e_w, e_b = ee[:, :, :d], ee[:, :, d:]
        score = (k[src] + q[dst]) * e_w
        score = torch.sqrt(torch.relu(score)) - torch.sqrt(torch.relu(-score))
        score = torch.relu(score + e_b)                         # act = relu
        e_t = score
        w_e = score.flatten(1)
        att = torch.einsum("ehd,dhc->ehc", score, self.Aw).clamp(-self.clamp, self.clamp)
        att = self.dropout(_segment_softmax(att, dst, n))
        w_v = _scatter_add(v[src] * att, dst, n)
        row_v = torch.einsum("nhd,dhc->nhc", _scatter_add(e_t * att, dst, n), self.VeRow)
        return (w_v + row_v).flatten(1), w_e


class GritLayer(nn.Module):
    def __init__(self, hidden: int, heads: int, attn_dropout: float, bn_momentum: float = 0.1) -> None:
        super().__init__()
        self.attention = GritAttention(hidden, heads, attn_dropout)
        self.O_h, self.O_e = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.deg_coef = nn.Parameter(torch.zeros(1, hidden, 2)); nn.init.xavier_normal_(self.deg_coef)
        self.bn1_h = nn.BatchNorm1d(hidden, momentum=bn_momentum)
        self.bn1_e = nn.BatchNorm1d(hidden, momentum=bn_momentum)
        self.ffn1, self.ffn2 = nn.Linear(hidden, 2 * hidden), nn.Linear(2 * hidden, hidden)
        self.bn2_h = nn.BatchNorm1d(hidden, momentum=bn_momentum)

    def forward(self, x: Tensor, e: Tensor, src: Tensor, dst: Tensor, log_deg: Tensor) -> tuple[Tensor, Tensor]:
        h, w_e = self.attention(x, e, src, dst)
        h = (torch.stack((h, h * log_deg), -1) * self.deg_coef).sum(-1)
        h = self.bn1_h(x + self.O_h(h))
        e = self.bn1_e(e + self.O_e(w_e))
        h = self.bn2_h(h + self.ffn2(torch.relu(self.ffn1(h))))
        return h, e


class GritNet(nn.Module):
    def __init__(self, mode: str = "grit", *, hidden: int = 64, layers: int = 10, heads: int = 8,
                 attn_dropout: float = 0.2, atom_types: int = 28, bond_types: int = 4, cond_hidden: int = 16) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        res = mode != "grit"
        self.atom = nn.Embedding(atom_types, hidden)
        self.bond = nn.Embedding(bond_types, hidden)
        self.abs_fc = nn.Linear(KSTEPS + (2 if res else 0), hidden, bias=False)
        self.rel_fc = nn.Linear(KSTEPS + (RES_DIM if res else 0), hidden, bias=False)
        nn.init.xavier_uniform_(self.abs_fc.weight); nn.init.xavier_uniform_(self.rel_fc.weight)
        self.layers = nn.ModuleList(GritLayer(hidden, heads, attn_dropout) for _ in range(layers))
        if mode == "grit_rdl":
            self.conductance = nn.ModuleList(
                nn.Sequential(nn.Linear(2 * hidden, cond_hidden), nn.ReLU(), nn.Linear(cond_hidden, 1)) for _ in range(layers))
            for m in self.conductance:
                nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
            self.delta = nn.ModuleList(nn.Linear(RES_DIM, hidden, bias=False) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, hidden // 4), nn.ReLU(),
                                  nn.Linear(hidden // 4, hidden // 8), nn.ReLU(), nn.Linear(hidden // 8, 1))

    def forward(self, batch) -> Tensor:
        s = PairStructure(batch, need_resistance=self.mode != "grit")
        atom = batch.x.view(-1).long()
        abs_in = s.rrwp_abs if self.mode == "grit" else torch.cat((s.rrwp_abs, s.res_node), -1)
        rel_in = s.rrwp_rel if self.mode == "grit" else torch.cat((s.rrwp_rel, s.res_pair), -1)
        x = self.atom(atom) + self.abs_fc(abs_in)
        e = self.rel_fc(rel_in) + self.bond(s.bond) * (s.bond > 0).unsqueeze(-1).to(x.dtype)
        for li, layer in enumerate(self.layers):
            if self.mode == "grit_rdl":
                u = s.undirected
                logit = self.conductance[li](torch.cat((x[u[0]] + x[u[1]], (x[u[0]] - x[u[1]]).abs()), -1)).squeeze(-1)
                w = torch.exp(8.0 * torch.tanh(logit / 8.0))
                r, _, _ = dense_resistance(u, w, batch.batch, s.num_graphs, s.max_nodes)
                e = e + self.delta[li](s.pair_resistance(r) - s.res_pair)
            x, e = layer(x, e, s.src, s.dst, s.log_deg)
        return self.head(global_add_pool(x, batch.batch)).squeeze(-1)
