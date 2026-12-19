from __future__ import annotations

import random
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import OneHotDegree


SUPPORTED_DATASETS = ("PROTEINS", "ENZYMES", "IMDB-BINARY", "MUTAG")


def csl_splits(labels: np.ndarray, seed: int = 41) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Five stratified CSL folds: three train, one validation, one test."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [test for _, test in splitter.split(np.zeros(len(labels)), labels)]
    output = []
    for test_fold in range(5):
        validation_fold = (test_fold + 1) % 5
        test = folds[test_fold]
        validation = folds[validation_fold]
        train = np.concatenate([folds[index] for index in range(5) if index not in {test_fold, validation_fold}])
        output.append((train, validation, test))
    return output


def load_tu_dataset(root: str | Path, name: str):
    name = name.upper()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Supported datasets: {', '.join(SUPPORTED_DATASETS)}")
    path = Path(root) / name
    dataset = TUDataset(str(path), name=name, use_node_attr=True)
    if dataset.num_node_features == 0:
        max_degree = 0
        for graph in dataset:
            degree = torch.bincount(graph.edge_index[0], minlength=graph.num_nodes)
            max_degree = max(max_degree, int(degree.max().item()))
        dataset = TUDataset(str(path), name=name, transform=OneHotDegree(max_degree=max_degree))
    return dataset


def _connected_erdos_renyi(nodes: int, probability: float, rng: random.Random) -> nx.Graph:
    while True:
        graph = nx.gnp_random_graph(nodes, probability, seed=rng.randint(0, 2**31 - 1))
        if nx.is_connected(graph):
            return graph


def make_bottleneck_dataset(
    num_graphs: int,
    *,
    community_size: int = 12,
    cross_edges: int = 2,
    intra_probability: float = 0.45,
    seed: int = 0,
) -> list[Data]:
    """Two dense communities; the left anchor predicts a bit stored on the right.

    Readout is restricted to node 0, so information must cross the bottleneck.
    """
    rng = random.Random(seed)
    output: list[Data] = []
    for _ in range(num_graphs):
        left = _connected_erdos_renyi(community_size, intra_probability, rng)
        right = _connected_erdos_renyi(community_size, intra_probability, rng)
        graph = nx.disjoint_union(left, right)
        possible = [(u, v) for u in range(community_size) for v in range(community_size, 2 * community_size)]
        for edge in rng.sample(possible, cross_edges):
            graph.add_edge(*edge)
        edges = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
        edge_index = torch.cat((edges, edges.flip(0)), dim=1)
        label = rng.randrange(2)
        x = 0.15 * torch.randn((2 * community_size, 8), generator=torch.Generator().manual_seed(rng.randrange(2**31)))
        x[community_size:, 0] += 1.0 if label else -1.0
        x[:community_size, 1] += torch.randn((), generator=torch.Generator().manual_seed(rng.randrange(2**31))).item()
        anchor = torch.zeros(2 * community_size, dtype=torch.bool)
        anchor[0] = True
        output.append(Data(x=x, edge_index=edge_index, y=torch.tensor([label]), anchor=anchor))
    return output


def _connected_small_world(nodes: int, degree: int, rewiring: float, rng: random.Random) -> nx.Graph:
    while True:
        graph = nx.watts_strogatz_graph(nodes, degree, rewiring, seed=rng.randrange(2**31))
        if nx.is_connected(graph):
            return graph


def make_hard_bottleneck_dataset(
    num_graphs: int,
    *,
    community_size: int = 24,
    cross_edges: int = 2,
    signal_nodes: int = 5,
    signal_strength: float = 0.6,
    noise: float = 1.0,
    seed: int = 0,
) -> list[Data]:
    """A non-saturating long-range majority task.

    Sparse small-world communities replace dense ER clusters. Cross edges are
    attached far from the anchor, and the target is the majority of several
    weak, distant signals rather than a bit copied to every remote node.
    """
    if signal_nodes % 2 == 0:
        raise ValueError("signal_nodes must be odd so the majority has no ties")
    rng = random.Random(seed)
    output: list[Data] = []
    for graph_index in range(num_graphs):
        left = _connected_small_world(community_size, 4, 0.15, rng)
        right = _connected_small_world(community_size, 4, 0.15, rng)
        graph = nx.disjoint_union(left, right)
        left_distances = nx.single_source_shortest_path_length(left, 0)
        left_ports = sorted(left.nodes, key=lambda node: (-left_distances[node], node))[:cross_edges]
        right_ports_local = rng.sample(list(right.nodes), cross_edges)
        right_ports = [community_size + node for node in right_ports_local]
        for u, v in zip(left_ports, right_ports):
            graph.add_edge(u, v)

        distance_to_port = {
            node: min(nx.shortest_path_length(right, node, port) for port in right_ports_local)
            for node in right.nodes
        }
        remote_local = sorted(right.nodes, key=lambda node: (-distance_to_port[node], node))[:signal_nodes]
        remote = [community_size + node for node in remote_local]
        bits = [1 if rng.random() < 0.5 else -1 for _ in range(signal_nodes)]
        label = int(sum(bits) > 0)
        generator = torch.Generator().manual_seed(seed * 100_003 + graph_index)
        x = noise * torch.randn((2 * community_size, 10), generator=generator)
        x[:, 0] = 0.0
        for node, bit in zip(remote, bits):
            x[node, 0] = signal_strength * bit
        # A nuisance signal in the local community prevents trivial reliance on
        # feature magnitude while remaining independent of the target.
        x[:community_size, 1] += torch.randn((), generator=generator)
        edges = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
        edge_index = torch.cat((edges, edges.flip(0)), dim=1)
        anchor = torch.zeros(2 * community_size, dtype=torch.bool)
        anchor[0] = True
        output.append(Data(x=x, edge_index=edge_index, y=torch.tensor([label]), anchor=anchor))
    return output


def _cubic_bridge_graph() -> nx.Graph:
    """A connected 3-regular graph on 10 nodes containing one bridge."""
    graph = nx.Graph()
    for offset, port in ((0, 4), (5, 9)):
        clique = list(range(offset, offset + 4))
        graph.add_edges_from((u, v) for index, u in enumerate(clique) for v in clique[index + 1:])
        graph.remove_edge(offset, offset + 1)
        graph.add_edge(offset, port)
        graph.add_edge(offset + 1, port)
    graph.add_edge(4, 9)
    return graph


def make_c3_expressivity_dataset(num_graphs: int = 400, seed: int = 0) -> list[Data]:
    """1-WL-indistinguishable cubic graphs with different biconnectivity.

    Class 0 is the bridgeless Petersen graph; class 1 is a cubic graph with a
    bridge. Constant node features make standard 1-WL MPNNs provably unable to
    distinguish the two graph classes.
    """
    if num_graphs % 2:
        raise ValueError("num_graphs must be even")
    rng = random.Random(seed)
    bases = [nx.petersen_graph(), _cubic_bridge_graph()]
    output: list[Data] = []
    for index in range(num_graphs):
        label = index % 2
        permutation = list(range(10))
        rng.shuffle(permutation)
        graph = nx.relabel_nodes(bases[label], {old: permutation[old] for old in range(10)})
        edges = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
        edge_index = torch.cat((edges, edges.flip(0)), dim=1)
        output.append(Data(x=torch.ones((10, 1)), edge_index=edge_index, y=torch.tensor([label])))
    rng.shuffle(output)
    return output

