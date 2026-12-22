"""Fig1 and Fig2 of the Computing submission (CPU, seconds). Writes EPS and PDF to Paper/Computing.

Artwork rules of the journal: 119 mm wide, Arial 8 pt, lines of at least 0.3 pt, lower-case panel letters,
no titles inside the artwork, line width used in addition to colour, fonts embedded.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "results_v17", ROOT / "Paper" / "Computing"
WIDTH = 119 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
DARK = "#1f2933"


def letter(ax, s):
    ax.text(0.0, 1.0, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="top", ha="left")


def save(fig, name):
    for ext, folder in (("eps", "figures_eps"), ("pdf", "latex_source")):
        (OUT / folder).mkdir(parents=True, exist_ok=True); fig.savefig(OUT / folder / f"{name}.{ext}")
    plt.close(fig)


def resistance(g):
    nodes = list(g); k = {v: i for i, v in enumerate(nodes)}
    p = np.linalg.pinv(nx.laplacian_matrix(g, nodes).toarray().astype(float))
    return {(u, v): p[k[u], k[u]] + p[k[v], k[v]] - 2 * p[k[u], k[v]] for u, v in g.edges}


def ring(k, centre, radius, start):
    a = start + 2 * np.pi * np.arange(k) / k
    return [np.array([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)]) for t in a]


def molecule(ax, g, pos, label_off):
    r = resistance(g)
    assert abs(sum(r.values()) - (len(g) - 1)) < 1e-9                       # Foster's theorem
    for (u, v), c in r.items():
        ax.plot(*zip(pos[u], pos[v]), color=DARK, lw=0.8 + 3.2 * max(c - 0.65, 0) / 0.35, zorder=1)
    for v in g:
        ax.plot(*pos[v], "o", ms=4.5, mfc="white", mec=DARK, mew=0.8, zorder=2, clip_on=False)
    for (u, v), (dx, dy) in label_off.items():
        c = r[(u, v)] if (u, v) in r else r[(v, u)]
        m = (pos[u] + pos[v]) / 2
        ax.text(m[0] + dx, m[1] + dy, f"{c:.2f}", ha="center", va="center", clip_on=False)
    ax.set_aspect("equal"); ax.axis("off"); ax.margins(0.08)


def task(ax, inner_edges):
    outer, inner = ring(6, (0, 0), 1.0, np.pi / 2), ring(6, (0, 0), 0.55, np.pi / 2)
    line = lambda p, q, **kw: ax.plot([p[0], q[0]], [p[1], q[1]], zorder=1, **kw)
    for i in range(6):
        line(outer[i], outer[(i + 1) % 6], color=DARK, lw=1.4)
        line(outer[i], inner[i], color="#6b7280", lw=0.8, ls=(0, (2.2, 1.6)))
    for i, j in inner_edges:
        line(inner[i], inner[j], color=DARK, lw=1.4)
    for p in outer:
        ax.plot(*p, "o", ms=5, mfc=DARK, mec=DARK, mew=0.8, zorder=2)
    for p in inner:
        ax.plot(*p, "s", ms=4.6, mfc="white", mec=DARK, mew=0.9, zorder=2)
    ax.set_aspect("equal"); ax.axis("off")


def fig1():
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.32), gridspec_kw={"width_ratios": [1.45, 1.35, 1, 1]})
    # a: bicyclopentyl (two 5-cycles and a bridge); b: decalin (two 6-cycles sharing an edge)
    L, R = ring(5, (-1.45, 0), 0.85, 0.0), ring(5, (1.45, 0), 0.85, np.pi)
    pos = {**{i: L[i] for i in range(5)}, **{5 + i: R[i] for i in range(5)}}
    g = nx.Graph([(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 1) % 5) for i in range(5)] + [(0, 5)])
    molecule(ax[0], g, pos, {(0, 5): (0, 0.32), (1, 2): (-0.12, 0.40), (6, 7): (0.12, -0.40)})
    h = np.sqrt(3) / 2
    A, B = ring(6, (-h, 0), 1.0, np.pi / 6), ring(6, (h, 0), 1.0, np.pi / 6)
    pts, idx = [], {}
    for name, rr in (("A", A), ("B", B)):
        for i, p in enumerate(rr):
            j = next((k for k, q in enumerate(pts) if np.linalg.norm(p - q) < 1e-6), None)
            if j is None:
                pts.append(p); j = len(pts) - 1
            idx[name, i] = j
    g = nx.Graph([(idx[s, i], idx[s, (i + 1) % 6]) for s in "AB" for i in range(6)])
    assert g.number_of_nodes() == 10 and g.number_of_edges() == 11
    molecule(ax[1], g, dict(enumerate(pts)),
             {(idx["A", 0], idx["A", 5]): (0.46, 0), (idx["A", 2], idx["A", 3]): (0.46, 0)})
    task(ax[2], [(i, (i + 1) % 6) for i in range(6)])
    task(ax[3], [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.10)
    for a, s in zip(ax, "abcd"):
        a.text(a.get_position().x0, 0.985, s, transform=fig.transFigure, fontweight="bold", fontsize=9, va="top")
    save(fig, "Fig1")


def cut(name):
    """Drop the lightest part of a colour map, so that no edge is faint on white."""
    return LinearSegmentedColormap.from_list(name + "_cut", plt.get_cmap(name)(np.linspace(0.0, 0.82, 256)))


def edges_of(rec):
    return [(int(u), int(v), float(w), float(r)) for u, v, w, r in rec["layers"][-1]["edges"]]


def draw(ax, g, pos, values, norm, cmap, bridges, scale):
    for (u, v), val in values.items():
        ax.plot(*zip(pos[u], pos[v]), color=cmap(norm(val)), lw=scale * (0.7 + 2.0 * float(norm(val))),
                solid_capstyle="butt", dash_capstyle="butt", zorder=1,
                ls=(0, (0.7, 0.45)) if (u, v) in bridges else "-")
    xy = np.array([pos[v] for v in g]); ax.plot(xy[:, 0], xy[:, 1], "o", ms=2.4 * scale, color=DARK, mew=0, zorder=2)
    ax.set_axis_off(); ax.set_aspect("equal"); ax.margins(0.06)


def bar(fig, norm, cmap, ax, label, **kw):
    b = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, location="bottom", label=label, **kw)
    b.solids.set_rasterized(False); b.solids.set_edgecolor("face"); b.solids.set_linewidth(0.3)   # vector colour bar
    long = np.log10(norm.vmax / norm.vmin) > 2.6
    b.ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,) if long else (1.0, 3.0)))
    b.ax.xaxis.set_minor_locator(NullLocator())
    b.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.ax.tick_params(length=2.5, width=0.6); b.outline.set_linewidth(0.6)


def fig2():
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 2.6), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.45, 0.62]})
    wm, rm = cut("viridis"), cut("plasma")
    for row, name in enumerate(("cycle4_example.json", "zinc_example.json")):
        data = json.loads((SRC / name).read_text())
        before, after = edges_of(data["before"]), edges_of(data["after"])
        g = nx.Graph([(u, v) for u, v, _, _ in before]); pos = nx.kamada_kawai_layout(g)
        xy = np.array(list(pos.values()))
        if np.ptp(xy[:, 1]) > np.ptp(xy[:, 0]):
            pos = {k: np.array([v[1], -v[0]]) for k, v in pos.items()}
        bridges = {(u, v) for u, v in nx.bridges(g)} | {(v, u) for u, v in nx.bridges(g)}
        w = {(u, v): x for u, v, x, _ in after}
        r0, r1 = {(u, v): r for u, v, _, r in before}, {(u, v): r for u, v, _, r in after}
        assert all(abs(x - 1.0) < 1e-9 for _, _, x, _ in before)
        wn, rv = LogNorm(min(w.values()), max(w.values())), [*r0.values(), *r1.values()]
        rn = LogNorm(max(min(rv), 1e-4), max(rv))
        for a, vals, nrm, cm in zip(axes[row], (w, r0, r1), (wn, rn, rn), (wm, rm, rm)):
            draw(a, g, pos, vals, nrm, cm, bridges, (1.0, 0.72)[row])
        bar(fig, wn, wm, axes[row, 0], "Conductance", shrink=0.86, aspect=22)
        bar(fig, rn, rm, axes[row, 1:], "Resistance", shrink=0.62, aspect=34)
        for a, s in zip(axes[row], "abcdef"[3 * row:]):
            letter(a, s)
    save(fig, "Fig2")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); fig1(); fig2()
