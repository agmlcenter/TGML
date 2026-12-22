"""CPU analyses that accompany paper/Manuscript_v2.tex.  No training; exact linear algebra on public data.

Writes results_paper_v2/analysis.json.  Sections:
  synthetic   decoy-centrality signal E[X] on the coloured cycle task as a function of the decoy conductance
  counting    one-step linear probes for k-cycle counts with and without resistance features
  response    statistics of the response operator T on the benchmark graphs
  rrwp        how well 21-step RRWP determines effective resistance on ZINC-12k test molecules
  intervals   paired-difference confidence intervals for the comparisons reported as non-significant
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.stats as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scgnn.same_color import make_cycle_barrier  # noqa: E402

OUT = ROOT / "results_paper_v2"


# ----------------------------------------------------------------------------------------------- helpers
def component_pinv(adj: np.ndarray):
    """(Gamma, labels): pseudo-inverse of the Laplacian per connected component (zero across components)."""
    n = len(adj); _, lab = csgraph.connected_components(sp.csr_matrix(adj), directed=False)
    gamma = np.zeros((n, n))
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        if len(idx) == 1:
            continue
        sub = adj[np.ix_(idx, idx)]; k = len(idx)
        gamma[np.ix_(idx, idx)] = np.linalg.inv(np.diag(sub.sum(1)) - sub + np.ones((k, k)) / k) - np.ones((k, k)) / k
    return gamma, lab


def resistance(adj: np.ndarray):
    gamma, lab = component_pinv(adj); d = np.diag(gamma)
    r = d[:, None] + d[None, :] - 2 * gamma
    return np.where(lab[:, None] == lab[None, :], r, np.nan), gamma, lab


def response_operator(adj: np.ndarray):
    """T for unit conductances, edges of the upper triangle; also returns the edge list."""
    iu, iv = np.where(np.triu(adj) > 0); gamma, _ = component_pinv(adj)
    b = np.zeros((len(iu), len(adj))); b[np.arange(len(iu)), iu] = 1; b[np.arange(len(iu)), iv] = -1
    pi = b @ gamma @ b.T
    return (pi * pi) / np.diag(pi)[:, None], list(zip(iu.tolist(), iv.tolist()))


def r2(y, pred):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ridge_fit(x, y, lam=1e-6):
    mu, sd = x.mean(0), x.std(0) + 1e-12; z = np.c_[(x - mu) / sd, np.ones(len(x))]
    beta = np.linalg.solve(z.T @ z + lam * len(x) * np.eye(z.shape[1]), z.T @ y)
    return lambda q: np.c_[(q - mu) / sd, np.ones(len(q))] @ beta


def tinterval(d):
    d = np.asarray(d, float); n = len(d); half = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return {"n": n, "mean": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)]}


# ------------------------------------------------------------------------------------------- 1 synthetic
def synthetic():
    out = {}
    eps_grid = [1.0, 0.6, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4]
    for n in (64, 128):
        data = make_cycle_barrier(n, 3000, 5000 + n)                 # the V7 dataset (same seed convention)
        n_train, n_val = round(3000 * 2 / 3), round(3000 / 6); test = data[n_train + n_val:]
        freq0 = float(np.mean([int(g.y) == 0 for g in test]))
        rows = {e: {0: [], 1: []} for e in eps_grid}
        for g in test[:300]:
            ei = g.edge_index.numpy(); keep = ei[0] < ei[1]; u, v = ei[0][keep], ei[1][keep]
            real = g.edge_real.numpy()[keep]
            for e in eps_grid:
                w = np.where(real, 1.0, e); lap = np.zeros((n, n))
                np.add.at(lap, (u, u), w); np.add.at(lap, (v, v), w); np.add.at(lap, (u, v), -w); np.add.at(lap, (v, u), -w)
                gamma = np.linalg.inv(lap + np.ones((n, n)) / n)
                c = w * (gamma[u, u] + gamma[v, v] - 2 * gamma[u, v])
                rows[e][int(g.y)].append(float(c[~real].sum()))
        table = []
        for e in eps_grid:
            a, b = np.array(rows[e][0]), np.array(rows[e][1])
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            thr = np.sort(np.r_[a, b]); mids = (thr[1:] + thr[:-1]) / 2
            best = max(0.5 * ((a < t).mean() + (b >= t).mean()) for t in mids)
            table.append({"eps": e, "class0_mean": float(a.mean()), "class0_sd": float(a.std(ddof=1)),
                          "class1_mean": float(b.mean()), "class1_sd": float(b.std(ddof=1)),
                          "gap": float(b.mean() - a.mean()), "dprime": float((b.mean() - a.mean()) / max(pooled, 1e-300)),
                          "best_threshold_balanced_accuracy": float(best)})
        out[f"n{n}"] = {"test_class0_frequency": freq0, "graphs_used": 300, "signal": table}
    out["n96_test_class0_frequency"] = float(np.mean([int(g.y) == 0 for g in make_cycle_barrier(96, 3000, 5096)[2500:]]))
    return out


# -------------------------------------------------------------------------------------------- 2 counting
def node_features(adj: np.ndarray):
    r, gamma, _ = resistance(adj); n = len(adj); deg = adj.sum(1)
    dist = csgraph.shortest_path(sp.csr_matrix(adj), unweighted=True)
    one, two = adj > 0, dist == 2
    base = np.c_[deg, deg ** 2, two.sum(1), adj @ deg, (two * deg[None, :]).sum(1)]
    rr = np.nan_to_num(r)
    def agg(mask):
        return np.c_[(rr * mask).sum(1), (mask / (1 + rr)).sum(1), (np.log1p(rr) * mask).sum(1)]
    res = np.c_[agg(one), agg(two), np.diag(gamma), np.log(np.diag(gamma) + 1e-3)]
    return base, res


def counting():
    raw = sio.loadmat(str(ROOT / "data/count_v10/cycle.mat"))
    adjs, feats = raw["A"][0], raw["F"][0]
    tr, te = raw["train_idx"][0].astype(int)[:1500], raw["test_idx"][0].astype(int)[:1000]
    def collect(idx):
        b, r, y = [], [], []
        for i in idx:
            a = np.asarray(adjs[i].todense() if sp.issparse(adjs[i]) else adjs[i], dtype=float)
            bb, rr = node_features(a); b.append(bb); r.append(rr); y.append(np.asarray(feats[i], float))
        return np.concatenate(b), np.concatenate(r), np.concatenate(y)
    btr, rtr, ytr = collect(tr); bte, rte, yte = collect(te)
    out = {"train_graphs": len(tr), "test_graphs": len(te), "test_nodes": int(len(yte)), "tasks": {}}
    for col, name in enumerate(["cycle3", "cycle4", "cycle5", "cycle6"]):
        base = r2(yte[:, col], ridge_fit(btr, ytr[:, col])(bte))
        full = r2(yte[:, col], ridge_fit(np.c_[btr, rtr], ytr[:, col])(np.c_[bte, rte]))
        out["tasks"][name] = {"r2_local": base, "r2_local_plus_resistance": full,
                              "unexplained_variance_removed": float(1 - (1 - full) / (1 - base))}
    return out


# -------------------------------------------------------------------------------------------- 3 response
def zinc_graphs():
    data, slices, *_ = torch.load(ROOT / "data/real_v8/zinc/subset/processed/test.pt", weights_only=False)
    ei, xs, es = data["edge_index"].numpy(), slices["x"].numpy(), slices["edge_index"].numpy()
    for i in range(len(xs) - 1):
        n = int(xs[i + 1] - xs[i]); e = ei[:, es[i]:es[i + 1]]; adj = np.zeros((n, n)); adj[e[0], e[1]] = 1
        yield np.maximum(adj, adj.T)


def response():
    out = {}
    raw = sio.loadmat(str(ROOT / "data/count_v10/graphlet.mat")); adjs = raw["A"][0]
    stats = {"own_gain_mean": [], "frac_eig_below_half": [], "n_minus_k_over_m": []}; low = []
    in_clique, in_no_triangle = [], []
    for i in raw["test_idx"][0].astype(int)[:500]:
        a = np.asarray(adjs[i].todense() if sp.issparse(adjs[i]) else adjs[i], dtype=float)
        if a.sum() == 0:
            continue
        t, edges = response_operator(a); eig = np.linalg.eigvals(t).real
        stats["own_gain_mean"].append(np.diag(t).mean()); stats["frac_eig_below_half"].append((eig < 0.5).mean())
        stats["n_minus_k_over_m"].append(np.trace(t) / len(edges)); low.append(eig.min())
        a2 = a @ a
        for j, (u, v) in enumerate(edges):
            common = np.where((a[u] > 0) & (a[v] > 0))[0]
            clique = any(a[x, y] > 0 for k, x in enumerate(common) for y in common[k + 1:])
            if clique:
                in_clique.append(t[j, j])
            elif a2[u, v] == 0:
                in_no_triangle.append(t[j, j])
    out["counting"] = {k: float(np.mean(v)) for k, v in stats.items()}
    out["counting"].update(own_gain_edges_in_4clique=float(np.mean(in_clique)), edges_in_4clique=len(in_clique),
                           own_gain_edges_in_no_triangle=float(np.mean(in_no_triangle)),
                           edges_in_no_triangle=len(in_no_triangle))
    out["counting"].update(min_eig_median=float(np.median(low)), min_eig_min=float(min(low)))
    stats = {"own_gain_mean": [], "frac_eig_below_half": []}; low = []
    for a in zinc_graphs():
        t, _ = response_operator(a); eig = np.linalg.eigvals(t).real
        stats["own_gain_mean"].append(np.diag(t).mean()); stats["frac_eig_below_half"].append((eig < 0.5).mean())
        low.append(eig.min())
    out["zinc_test"] = {k: float(np.mean(v)) for k, v in stats.items()}
    out["zinc_test"].update(min_eig_median=float(np.median(low)), min_eig_min=float(min(low)))
    return out


# ------------------------------------------------------------------------------------------------ 4 rrwp
def rrwp():
    steps = 21; ks = [4, 8, 12, 16, 20]
    rel = {k: {"all": [], "within2": []} for k in ks}; bound = {k: [] for k in ks}
    feats, target, graph_id, bip = [], [], [], 0
    for gi, a in enumerate(zinc_graphs()):
        n = len(a); d = a.sum(1); p = a / d[:, None]; r, _, _ = resistance(a)
        dist = csgraph.shortest_path(sp.csr_matrix(a), unweighted=True)
        pt = np.eye(n); powers = []; rho = []
        for _ in range(steps):
            powers.append(pt); q = pt / d[None, :]
            rho.append(np.diag(q)[:, None] + np.diag(q)[None, :] - 2 * q); pt = pt @ p
        rho = np.stack(rho); off = ~np.eye(n, dtype=bool)
        mu = np.linalg.eigvalsh(a / np.sqrt(np.outer(d, d)))
        bip += int(abs(mu.min() + 1) < 1e-9)
        mu_t = max(abs(x) for x in mu if abs(abs(x) - 1) > 1e-9)
        for k in ks:
            r_hat = 0.5 * (rho[:k].sum(0) + rho[:k + 1].sum(0)); e = np.abs(r - r_hat) / r
            rel[k]["all"].append(e[off]); rel[k]["within2"].append(e[off & (dist <= 2)]); bound[k].append(mu_t ** k * (1 + mu_t) / 2)
        pw = np.stack(powers)                                        # [t, u, v]
        iu, iv = np.where(off)
        feats.append(np.concatenate([pw[:, iu, iv].T, pw[:, iv, iu].T, pw[:, iu, iu].T, pw[:, iv, iv].T], 1))
        target.append(r[iu, iv]); graph_id.append(np.full(len(iu), gi))
    out = {"graphs": gi + 1, "bipartite_fraction": bip / (gi + 1), "reconstruction": {}}
    for k in ks:
        a_, w_ = np.concatenate(rel[k]["all"]), np.concatenate(rel[k]["within2"])
        out["reconstruction"][f"K{k}"] = {
            "median_rel_error_all_pairs": float(np.median(a_)), "p90_rel_error_all_pairs": float(np.quantile(a_, .9)),
            "median_rel_error_within2": float(np.median(w_)), "p90_rel_error_within2": float(np.quantile(w_, .9)),
            "median_walk_bound": float(np.median(bound[k]))}
    x, y, g = np.concatenate(feats), np.concatenate(target), np.concatenate(graph_id)
    train, test = g < 700, g >= 700; out["probe"] = {}
    for k in ks:                                                    # same walk steps t = 0..K as R_hat_K
        cols = np.concatenate([np.arange(k + 1) + off_ * steps for off_ in range(4)])
        pred = ridge_fit(x[train][:, cols], y[train])(x[test][:, cols])
        out["probe"][f"K{k}"] = {"r2": r2(y[test], pred),
                                     "median_rel_error": float(np.median(np.abs(pred - y[test]) / y[test]))}
    out["probe_pairs"] = {"train": int(train.sum()), "test": int(test.sum())}
    return out


# ------------------------------------------------------------------------------------------- 5 intervals
def intervals():
    out = {}
    text = (ROOT / "results_v11/SUMMARY.md").read_text(); seeds = {}
    for sec in re.split(r"\n## ", text):
        name = sec.split("\n")[0]
        for line in sec.split("\n"):
            m = re.match(r"\| (\w+) \| (\d+) \|.*\| ([\d: .,]+) \|$", line)
            if m:
                seeds[(name, m.group(1))] = {int(a): float(b) for a, b in re.findall(r"(\d+): ([\d.]+)", m.group(3))}
    def paired(task, a, b):
        ks = sorted(set(seeds[(task, a)]) & set(seeds[(task, b)]))
        return tinterval([seeds[(task, a)][k] - seeds[(task, b)][k] for k in ks])
    for task in ("cycle3", "cycle4", "cycle6", "clique4"):
        out[f"v11_{task}_learned_minus_rd"] = paired(task, "rd_learned", "rd")
        out[f"v11_{task}_learned_minus_local"] = paired(task, "rd_learned", "rd_local")
        out[f"v11_{task}_local_minus_rd"] = paired(task, "rd_local", "rd")
    runs = json.loads((ROOT / "results_v10/clique4.json").read_text())["runs"]
    get = lambda m: {int(k.split("seed")[1]): v["test_score"] for k, v in runs.items() if k.startswith(m + "/")}
    a, b = get("rd"), get("spd"); out["v10_clique4_rd_minus_spd"] = tinterval([a[k] - b[k] for k in sorted(a)])
    rd = [0.73795, 0.73952, 0.75834, 0.72080, 0.73492, 0.71611, 0.73535, 0.65887, 0.74098, 0.75220]
    spd = [0.69794, 0.69242, 0.68951, 0.72148, 0.72097, 0.67210, 0.71771, 0.71193, 0.70134, 0.69311]
    mp = [0.72957, 0.72324, 0.72296, 0.74319, 0.74993, 0.75777, 0.75872, 0.74949, 0.75226, 0.75084]
    out["v18_molhiv_rd_minus_spd_auc"] = tinterval(np.array(rd) - np.array(spd))
    out["v18_molhiv_rd_minus_mpnn_auc"] = tinterval(np.array(rd) - np.array(mp))
    out["v13_grit_rd_minus_grit"] = tinterval([0.000341308, -0.000699625, 0.005704534, -0.005632797])
    return out


def main():
    OUT.mkdir(exist_ok=True); result = {}
    for name, fn in (("synthetic", synthetic), ("counting", counting), ("response", response), ("rrwp", rrwp),
                     ("intervals", intervals)):
        result[name] = fn(); print("done", name, flush=True)
        (OUT / "analysis.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
