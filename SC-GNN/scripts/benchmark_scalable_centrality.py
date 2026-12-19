from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from scgnn.centrality import spanning_centrality
from scgnn.scalable import approximate_spanning_marginals


def graph(size: int, degree: int, device: torch.device) -> torch.Tensor:
    edges = set()
    for node in range(size):
        edges.add(tuple(sorted((node, (node + 1) % size))))
        for step in range(2, degree // 2 + 1):
            edges.add(tuple(sorted((node, (node + step) % size))))
    return torch.tensor(sorted(edges), dtype=torch.long, device=device).t().contiguous()


def timed(function, device: torch.device):
    if device.type == "cuda": torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = function()
    if device.type == "cuda": torch.cuda.synchronize(device)
    return value, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="64,128,256,512")
    parser.add_argument("--projections", default="8,16,32")
    parser.add_argument("--cg-iterations", type=int, default=32)
    parser.add_argument("--degree", type=int, default=6)
    parser.add_argument("--output", default="results_v2/scalable_centrality_benchmark.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    rows = []
    for size in [int(value) for value in args.sizes.split(",")]:
        edges = graph(size, args.degree, device)
        generator = torch.Generator(device=device).manual_seed(1000 + size)
        weights = (0.2 + torch.rand(edges.size(1), generator=generator, device=device)).float()
        exact, exact_seconds = timed(lambda: spanning_centrality(edges, weights, size).marginal, device)
        for projections in [int(value) for value in args.projections.split(",")]:
            approximate, approximate_seconds = timed(
                lambda: approximate_spanning_marginals(edges, weights, size, num_projections=projections, cg_iterations=args.cg_iterations),
                device,
            )
            error = approximate - exact
            row = {
                "nodes": size, "edges": edges.size(1), "projections": projections,
                "cg_iterations": args.cg_iterations, "exact_seconds": exact_seconds,
                "approximate_seconds": approximate_seconds, "speedup": exact_seconds / approximate_seconds,
                "mae": float(error.abs().mean()),
                "relative_l1": float(error.abs().sum() / exact.abs().sum().clamp_min(1e-12)),
                "max_error": float(error.abs().max()),
                "foster_error": float((approximate.sum() - (size - 1)).abs()),
            }
            rows.append(row); print(row, flush=True)
    payload = {"config": vars(args), "rows": rows}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
