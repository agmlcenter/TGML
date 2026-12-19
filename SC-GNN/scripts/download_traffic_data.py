from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


DATASETS = {
    "METR-LA": {
        "url": "https://anl.app.box.com/shared/static/plgsv3te0akmqluiuqva34su60nn93c2",
        "archive": "METR-LA.zip", "values": "node_values.npy", "adjacency": "adj_mat.npy", "nodes": 207,
    },
    "PEMS-BAY": {
        "url": "https://anl.app.box.com/shared/static/7ealcaw862pm12sglyt5g71743eu7s5l",
        "archive": "PEMS-BAY.zip", "values": "pems_node_values.npy", "adjacency": "pems_adj_mat.npy", "nodes": 325,
    },
}


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "sc-gnn-research/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
        while chunk := response.read(8 * 1024 * 1024):
            handle.write(chunk)
            print(f"Downloaded {handle.tell() / 1024**2:.1f} MiB", flush=True)
    os.replace(temporary, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    spec = DATASETS[args.dataset]
    root = Path(args.data_root) / args.dataset
    root.mkdir(parents=True, exist_ok=True)
    archive = root / spec["archive"]
    required = [root / spec["values"], root / spec["adjacency"]]
    if not all(path.exists() for path in required):
        if not archive.exists() or not zipfile.is_zipfile(archive):
            download(spec["url"], archive)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
    values, adjacency = np.load(required[0], mmap_mode="r"), np.load(required[1], mmap_mode="r")
    if values.ndim != 3 or values.shape[1] != spec["nodes"] or adjacency.shape != (spec["nodes"], spec["nodes"]):
        raise RuntimeError(f"Unexpected {args.dataset} array shapes: {values.shape}, {adjacency.shape}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    metadata = {
        "dataset": args.dataset, "source": spec["url"], "sha256": digest,
        "values_shape": list(values.shape), "adjacency_shape": list(adjacency.shape),
    }
    (root / "source.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
