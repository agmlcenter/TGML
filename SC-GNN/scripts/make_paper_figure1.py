"""Figure 1 of paper/Manuscript.tex from the saved V17 examples (CPU, seconds).

Rows: I2-GNN counting graph (cycle4 task), ZINC molecule. Columns: trained conductance w (initial w = 1
everywhere), resistance R at initialisation, resistance R after training. Final message-passing layer.
Bridges (R = 1 at unit conductance) are dashed.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results_v17"
OUT = ROOT / "paper" / "figures"
ROWS = [("cycle4_example.json", "(a) I$^2$-GNN graph"), ("zinc_example.json", "(b) ZINC molecule")]


def edges_of(rec):
    layer = rec["layers"][-1]
    return [(int(u), int(v), float(w), float(r)) for u, v, w, r in layer["edges"]]


def draw(ax, g, pos, values, norm, cmap, bridges, title):
    ax.set_title(title, fontsize=10)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=28, node_color="#1f2933", linewidths=0)
    for (u, v), val in values.items():
        ax.plot(*zip(pos[u], pos[v]), color=cmap(norm(val)), lw=3.2, solid_capstyle="round",
                ls=(0, (2.2, 1.2)) if (u, v) in bridges else "-", zorder=1)
    ax.set_axis_off(); ax.set_aspect("equal")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.45, 0.75]})
    for row, (name, label) in enumerate(ROWS):
        data = json.loads((SRC / name).read_text())
        before, after = edges_of(data["before"]), edges_of(data["after"])
        g = nx.Graph([(u, v) for u, v, _, _ in before])
        pos = nx.kamada_kawai_layout(g)
        xy = np.array(list(pos.values()))
        if np.ptp(xy[:, 1]) > np.ptp(xy[:, 0]):                      # lay long molecules out horizontally
            pos = {k: np.array([v[1], -v[0]]) for k, v in pos.items()}
        bridges = {(u, v) for u, v in nx.bridges(g)} | {(v, u) for u, v in nx.bridges(g)}
        w_after = {(u, v): w for u, v, w, _ in after}
        r_before = {(u, v): r for u, v, _, r in before}
        r_after = {(u, v): r for u, v, _, r in after}
        assert all(abs(w - 1.0) < 1e-9 for _, _, w, _ in before), "initial conductance must be 1"
        wn = LogNorm(min(w_after.values()), max(w_after.values()))
        rv = list(r_before.values()) + list(r_after.values())
        rn = LogNorm(max(min(rv), 1e-4), max(rv))
        draw(axes[row, 0], g, pos, w_after, wn, plt.cm.viridis, bridges, f"{label}: trained conductance $w_{{ij}}$")
        draw(axes[row, 1], g, pos, r_before, rn, plt.cm.plasma, bridges, "resistance $R_{ij}$, initial ($w\\equiv1$)")
        draw(axes[row, 2], g, pos, r_after, rn, plt.cm.plasma, bridges, "resistance $R_{ij}$, trained")
        fig.colorbar(plt.cm.ScalarMappable(wn, plt.cm.viridis), ax=axes[row, 0], location="bottom",
                     shrink=0.8, aspect=30, label="$w_{ij}$ (log scale)")
        fig.colorbar(plt.cm.ScalarMappable(rn, plt.cm.plasma), ax=axes[row, 1:], location="bottom",
                     shrink=0.6, aspect=45, label="$R_{ij}$ (log scale, shared by both panels)")
        print(name, "MAE before/after", round(data["before"]["mae"], 4), round(data["after"]["mae"], 4),
              "bridges", len(bridges) // 2, "w range", f"{min(w_after.values()):.3g}-{max(w_after.values()):.3g}",
              "median R before/after", f"{np.median(list(r_before.values())):.3f}/{np.median(list(r_after.values())):.3f}",
              "bridge R after", [round(r_after[e], 3) for e in r_after if e in bridges])
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figure1.{ext}", dpi=300)


if __name__ == "__main__":
    main()
