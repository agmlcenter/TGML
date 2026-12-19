from pathlib import Path

from torch_geometric.datasets import LRGBDataset


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "LRGB"
    for split in ("train", "val", "test"):
        dataset = LRGBDataset(str(root), name="PascalVOC-SP", split=split)
        first = dataset[0]
        print(
            split, len(dataset), first.num_nodes, first.num_edges,
            tuple(first.x.shape), tuple(first.edge_attr.shape), tuple(first.y.shape),
            flush=True,
        )


if __name__ == "__main__":
    main()
