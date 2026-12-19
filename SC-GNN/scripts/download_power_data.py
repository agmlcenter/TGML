from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path


POWERGRAPH_URL = "https://ndownloader.figshare.com/files/50083479"
POWERGRAPH_BYTES = 58_056_908
POWERGRAPH_NODE_URL = "https://ndownloader.figshare.com/files/50081700"
POWERGRAPH_NODE_BYTES = 827_932_845
OPF_MIRROR = "https://huggingface.co/datasets/aigrids/OPFData_raw/resolve/main"


def download(url: str, destination: Path, expected_bytes: int | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and (expected_bytes is None or destination.stat().st_size == expected_bytes):
        print(f"Using existing {destination} ({destination.stat().st_size:,} bytes)")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url) as response, partial.open("wb") as target:
        shutil.copyfileobj(response, target, length=1024 * 1024)
    if expected_bytes is not None and partial.stat().st_size != expected_bytes:
        raise RuntimeError(f"Incomplete download: expected {expected_bytes}, got {partial.stat().st_size}")
    partial.replace(destination)


def prepare_powergraph(root: Path) -> None:
    archive = root / "dataset_cascades.zip"
    download(POWERGRAPH_URL, archive, POWERGRAPH_BYTES)
    extract_root = root / "cascades"
    marker = extract_root / ".complete"
    if not marker.exists():
        extract_root.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive} -> {extract_root}")
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(extract_root)
        marker.write_text("PowerGraph cascades archive extracted\n", encoding="utf-8")


def prepare_powergraph_node(root: Path) -> None:
    archive = root / "dataset_pf_opf.zip"
    download(POWERGRAPH_NODE_URL, archive, POWERGRAPH_NODE_BYTES)
    extract_root = root / "pf_opf"
    marker = extract_root / ".complete"
    if not marker.exists():
        extract_root.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive} -> {extract_root}")
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(extract_root)
        marker.write_text("PowerGraph PF/OPF archive extracted\n", encoding="utf-8")


def prepare_opf(root: Path, case_name: str, num_groups: int, topology: bool) -> None:
    from torch_geometric.datasets import OPFDataset

    release = "dataset_release_1_nminusone" if topology else "dataset_release_1"
    raw_dir = root / release / case_name / "raw"
    for group in range(num_groups):
        name = f"{case_name}_{group}.tar.gz"
        url = f"{OPF_MIRROR}/{release}/{case_name}/{name}?download=true"
        archive = raw_dir / name
        download(url, archive)
        expected_group = raw_dir / "gridopt-dataset-tmp" / release / case_name / f"group_{group}"
        if not expected_group.is_dir():
            print(f"Extracting {archive} -> {raw_dir}")
            with tarfile.open(archive, "r:gz") as handle:
                handle.extractall(raw_dir, filter="data")
    for split in ("train", "val", "test"):
        dataset = OPFDataset(
            str(root), split=split, case_name=case_name,
            num_groups=num_groups, topological_perturbations=topology,
        )
        print(dataset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--case", default="pglib_opf_case14_ieee")
    parser.add_argument("--num-groups", type=int, default=1)
    parser.add_argument("--no-topology", action="store_true")
    parser.add_argument("--skip-powergraph", action="store_true")
    parser.add_argument("--include-powergraph-node", action="store_true")
    parser.add_argument("--skip-opf", action="store_true")
    args = parser.parse_args()
    if not args.skip_powergraph:
        prepare_powergraph(args.data_root / "PowerGraph")
        if args.include_powergraph_node:
            prepare_powergraph_node(args.data_root / "PowerGraph")
    if not args.skip_opf:
        prepare_opf(args.data_root / "OPFData", args.case, args.num_groups, not args.no_topology)


if __name__ == "__main__":
    main()
