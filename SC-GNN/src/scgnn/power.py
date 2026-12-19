from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mat73
import numpy as np
import scipy.io
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.transforms import AddRandomWalkPE

from .centrality import canonical_undirected_edges, expand_undirected_values, spanning_centrality


POWERGRAPH_FILES = ("Bf.mat", "blist.mat", "Ef.mat", "exp.mat", "of_bi.mat", "of_mc.mat", "of_reg.mat")
_RWPE = AddRandomWalkPE(walk_length=8, attr_name="pe")


def precompute_er_gates(edge_index: Tensor, num_nodes: int, directed_physical_weight: Tensor) -> tuple[Tensor, Tensor]:
    """Compute fixed and physical ER gates aligned to a loop-free directed edge list."""
    if torch.any(edge_index[0] == edge_index[1]):
        raise ValueError("precompute_er_gates expects no self-loops")
    if directed_physical_weight.numel() != edge_index.size(1):
        raise ValueError("one physical weight is required per directed edge")
    unique, inverse = canonical_undirected_edges(edge_index, num_nodes)
    weight = torch.zeros(unique.size(1), dtype=directed_physical_weight.dtype)
    count = torch.zeros_like(weight)
    weight.index_add_(0, inverse, directed_physical_weight)
    count.index_add_(0, inverse, torch.ones_like(directed_physical_weight))
    weight = weight / count.clamp_min(1)
    fixed = spanning_centrality(unique, torch.ones_like(weight), num_nodes).marginal.float()
    physical = spanning_centrality(unique, weight, num_nodes).marginal.float()
    return (
        expand_undirected_values(edge_index, unique, fixed, num_nodes),
        expand_undirected_values(edge_index, unique, physical, num_nodes),
    )


def _array(value, width: int | None = None) -> np.ndarray:
    """Convert mat73's cell-array values to a numeric two-dimensional array."""
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    array = np.asarray(value)
    while array.dtype == object and array.size == 1:
        array = np.asarray(array.reshape(-1)[0])
    array = np.asarray(array, dtype=np.float32)
    if width is not None:
        array = array.reshape(-1, width)
    return array


def find_powergraph_raw(root: Path, grid: str) -> Path:
    grid = grid.lower()
    candidates = [path.parent for path in root.rglob("Bf.mat") if grid in str(path.parent).lower()]
    for candidate in candidates:
        if all((candidate / name).is_file() for name in POWERGRAPH_FILES):
            return candidate
    raise FileNotFoundError(f"Could not locate the seven PowerGraph .mat files for {grid} below {root}")


def find_powergraph_node_raw(root: Path, grid: str) -> Path:
    grid = grid.lower()
    candidates = [path.parent for path in root.rglob("X.mat") if grid in str(path.parent).lower()]
    required = ("X.mat", "Y_polar.mat", "edge_index.mat", "Xopf.mat", "Y_polar_opf.mat", "edge_index_opf.mat")
    for candidate in candidates:
        if all((candidate / name).is_file() for name in required):
            return candidate
    raise FileNotFoundError(f"Could not locate PowerGraph PF/OPF files for {grid} below {root}")


class PowerGraphDataset(Dataset):
    """Lazy adapter for the official PowerGraph cascading-failure MATLAB files."""

    def __init__(
        self,
        raw_dir: Path,
        task: str,
        indices: Sequence[int] | None = None,
        x_mean: Tensor | None = None,
        x_std: Tensor | None = None,
        y_mean: float = 0.0,
        y_std: float = 1.0,
    ) -> None:
        if task not in {"binary", "regression"}:
            raise ValueError("task must be binary or regression")
        self.raw_dir = Path(raw_dir)
        self.task = task
        self.node_features = mat73.loadmat(self.raw_dir / "Bf.mat")["B_f_tot"]
        self.edge_features = mat73.loadmat(self.raw_dir / "Ef.mat")["E_f_post"]
        self.edge_order = torch.as_tensor(
            np.asarray(mat73.loadmat(self.raw_dir / "blist.mat")["bList"], dtype=np.int64) - 1,
            dtype=torch.long,
        ).reshape(-1, 2)
        label_file, label_key = ("of_bi.mat", "output_features") if task == "binary" else ("of_reg.mat", "dns_MW")
        self.labels_raw = mat73.loadmat(self.raw_dir / label_file)[label_key]
        total = len(self.node_features)
        self.indices = np.arange(total, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
        self.x_mean = torch.zeros(3) if x_mean is None else x_mean.float()
        self.x_std = torch.ones(3) if x_std is None else x_std.float().clamp_min(1e-6)
        self.y_mean = float(y_mean)
        self.y_std = max(float(y_std), 1e-6)
        self._raw_x_cache: dict[int, Tensor] = {}
        self._structural_cache: dict[tuple[int, ...], tuple[Tensor, Tensor, Tensor]] = {}
        self._pe_cache: dict[tuple[int, ...], Tensor] = {}
        # MATLAB v7.3 cell conversion is much slower than the tiny GNN itself.
        # Cache invariant raw tensors, but apply x_mean/x_std on every access
        # because those statistics intentionally change with each seeded split.
        self._raw_graph_cache: dict[int, tuple[Tensor, Tensor, Tensor, tuple[int, ...], float]] = {}

    def __len__(self) -> int:
        return int(self.indices.size)

    def raw_label(self, raw_index: int) -> float:
        value = _array(self.labels_raw[int(raw_index)]).reshape(-1)[0]
        return float(value)

    @property
    def labels(self) -> np.ndarray:
        dtype = np.int64 if self.task == "binary" else np.float64
        return np.asarray([self.raw_label(int(i)) for i in self.indices], dtype=dtype)

    def raw_x(self, raw_index: int) -> Tensor:
        raw_index = int(raw_index)
        cached = self._raw_x_cache.get(raw_index)
        if cached is None:
            cached = torch.as_tensor(_array(self.node_features[raw_index], 3), dtype=torch.float32)
            self._raw_x_cache[raw_index] = cached
        return cached

    def __getitem__(self, item: int) -> Data:
        raw_index = int(self.indices[item])
        raw = self._raw_graph_cache.get(raw_index)
        if raw is None:
            raw_x = self.raw_x(raw_index)
            raw_edge_attr = torch.as_tensor(_array(self.edge_features[raw_index], 4), dtype=torch.float32)
            keep = raw_edge_attr.abs().sum(dim=-1) > 0
            edge = self.edge_order[keep]
            attr = raw_edge_attr[keep]
            edge_index = torch.cat((edge, edge.flip(1)), dim=0).t().contiguous()
            edge_attr = torch.cat((attr, attr), dim=0)
            topology_key = tuple(torch.where(keep)[0].tolist())
            label = self.raw_label(raw_index)
            raw = (raw_x, edge_index, edge_attr, topology_key, label)
            self._raw_graph_cache[raw_index] = raw
        raw_x, edge_index, edge_attr, topology_key, label = raw
        x = (raw_x - self.x_mean) / self.x_std
        edge = edge_index[:, :edge_index.size(1) // 2].t().contiguous()
        attr = edge_attr[:edge.size(0)]
        cached = self._structural_cache.get(topology_key)
        if cached is None:
            # PowerGraph documents released edge_attr column 2 (zero-based) as
            # line reactance X. Its released values appear standardized and no
            # inverse transform is shipped, so this is explicitly a proxy.
            absolute_reactance = attr[:, 2].abs()
            physical_weight = absolute_reactance.clamp_min(1e-6).reciprocal()
            clipped_weight = absolute_reactance.clamp_min(0.05).reciprocal()
            fixed = spanning_centrality(edge.t(), torch.ones(edge.size(0)), x.size(0)).marginal.float()
            physical = spanning_centrality(edge.t(), physical_weight, x.size(0)).marginal.float()
            physical_clipped = spanning_centrality(edge.t(), clipped_weight, x.size(0)).marginal.float()
            cached = (
                torch.cat((fixed, fixed)), torch.cat((physical, physical)),
                torch.cat((physical_clipped, physical_clipped)),
            )
            self._structural_cache[topology_key] = cached
        fixed_er_gate, physical_er_gate, physical_er_gate_clipped = cached
        if self.task == "binary":
            y = torch.tensor(label, dtype=torch.long)
        else:
            y = torch.tensor((label - self.y_mean) / self.y_std, dtype=torch.float32)
        graph = Data(
            x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, raw_index=raw_index,
            fixed_er_gate=fixed_er_gate, physical_er_gate=physical_er_gate,
            physical_er_gate_clipped=physical_er_gate_clipped,
        )
        if topology_key not in self._pe_cache:
            self._pe_cache[topology_key] = _RWPE(graph.clone()).pe
        graph.pe = self._pe_cache[topology_key]
        return graph


class PowerGraphNodeDataset(Dataset):
    """Lazy PF/OPF node-regression adapter following the authors' feature selection."""

    def __init__(self, raw_dir: Path, task: str, indices: Sequence[int] | None = None) -> None:
        if task not in {"pf", "opf"}:
            raise ValueError("task must be pf or opf")
        self.raw_dir, self.task = Path(raw_dir), task
        if task == "pf":
            self.features = mat73.loadmat(self.raw_dir / "X.mat")["Xpf"]
            self.targets = mat73.loadmat(self.raw_dir / "Y_polar.mat")["Y_polarpf"]
            edge = scipy.io.loadmat(self.raw_dir / "edge_index.mat")["edge_index"]
        else:
            self.features = mat73.loadmat(self.raw_dir / "Xopf.mat")["X"]
            self.targets = mat73.loadmat(self.raw_dir / "Y_polar_opf.mat")["Y_polar"]
            edge = scipy.io.loadmat(self.raw_dir / "edge_index_opf.mat")["edge_index"]
        self.edge_index = torch.as_tensor(np.asarray(edge, dtype=np.int64) - 1, dtype=torch.long).t().contiguous()
        total = len(self.features)
        self.indices = np.arange(total, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
        sample_x, sample_y = self.raw_xy(0)
        self.x_mean, self.x_std = torch.zeros(sample_x.size(1)), torch.ones(sample_x.size(1))
        self.y_mean, self.y_std = torch.zeros(sample_y.size(1)), torch.ones(sample_y.size(1))

    def __len__(self) -> int:
        return int(self.indices.size)

    def raw_xy(self, raw_index: int) -> tuple[Tensor, Tensor]:
        x = torch.as_tensor(_array(self.features[int(raw_index)]), dtype=torch.float32)
        if self.task == "opf":
            x = x[:, [0, 1, 3]]
        y = torch.as_tensor(_array(self.targets[int(raw_index)]), dtype=torch.float32)
        return x, y

    def __getitem__(self, item: int) -> Data:
        raw_index = int(self.indices[item])
        x, y_raw = self.raw_xy(raw_index)
        return Data(
            x=(x - self.x_mean) / self.x_std,
            y=(y_raw - self.y_mean) / self.y_std,
            target_mask=y_raw != 0,
            edge_index=self.edge_index,
            raw_index=raw_index,
        )


def node_feature_statistics(dataset: PowerGraphNodeDataset, raw_indices: Sequence[int], cap: int = 3000) -> None:
    indices = np.asarray(raw_indices, dtype=np.int64)
    if indices.size > cap:
        indices = indices[np.linspace(0, indices.size - 1, cap, dtype=np.int64)]
    xs, ys = [], []
    for index in indices:
        x, y = dataset.raw_xy(int(index))
        xs.append(x); ys.append(y)
    x, y = torch.cat(xs), torch.cat(ys)
    dataset.x_mean, dataset.x_std = x.mean(0), x.std(0).clamp_min(1e-6)
    dataset.y_mean, dataset.y_std = y.mean(0), y.std(0).clamp_min(1e-6)


def feature_statistics(dataset: PowerGraphDataset, raw_indices: Sequence[int], cap: int = 5000) -> tuple[Tensor, Tensor]:
    indices = np.asarray(raw_indices, dtype=np.int64)
    if indices.size > cap:
        indices = indices[np.linspace(0, indices.size - 1, cap, dtype=np.int64)]
    count = 0
    total = torch.zeros(3, dtype=torch.float64)
    squared = torch.zeros(3, dtype=torch.float64)
    for index in indices:
        x = dataset.raw_x(int(index)).double()
        count += x.size(0)
        total += x.sum(dim=0)
        squared += x.square().sum(dim=0)
    mean = total / count
    variance = (squared / count - mean.square()).clamp_min(1e-12)
    return mean.float(), variance.sqrt().float()


OPF_EDGE_FEATURES = (
    "angle_min", "angle_max", "r", "x", "rate_a", "tap", "shift",
    "b_from", "b_to", "is_ac_line", "is_transformer",
)


def hetero_to_bus_graph(data) -> Data:
    """Keep the physical bus network from an OPFDataset heterogeneous sample."""
    line = data[("bus", "ac_line", "bus")]
    transformer = data[("bus", "transformer", "bus")]
    line_attr = line.edge_attr.float()
    transformer_attr = transformer.edge_attr.float()
    # Unified schema: angle limits, series r/x, rating, transformer tap/shift,
    # charging susceptances, and a two-way type indicator.
    line_common = torch.stack((
        line_attr[:, 0], line_attr[:, 1], line_attr[:, 4], line_attr[:, 5], line_attr[:, 6],
        torch.ones_like(line_attr[:, 0]), torch.zeros_like(line_attr[:, 0]),
        line_attr[:, 2], line_attr[:, 3], torch.ones_like(line_attr[:, 0]), torch.zeros_like(line_attr[:, 0]),
    ), dim=-1)
    transformer_common = torch.stack((
        transformer_attr[:, 0], transformer_attr[:, 1], transformer_attr[:, 2], transformer_attr[:, 3],
        transformer_attr[:, 4], transformer_attr[:, 7], transformer_attr[:, 8], transformer_attr[:, 9],
        transformer_attr[:, 10], torch.zeros_like(transformer_attr[:, 0]), torch.ones_like(transformer_attr[:, 0]),
    ), dim=-1)
    unique_edges = torch.cat((line.edge_index.long(), transformer.edge_index.long()), dim=1)
    unique_attr = torch.cat((line_common, transformer_common), dim=0)
    edge_index = torch.cat((unique_edges, unique_edges.flip(0)), dim=1)
    edge_attr = torch.cat((unique_attr, unique_attr), dim=0)
    line_weight = line_attr[:, 5].abs().clamp_min(1e-8).reciprocal()
    transformer_weight = (
        transformer_attr[:, 3].abs() * transformer_attr[:, 7].abs().clamp_min(1e-8)
    ).clamp_min(1e-8).reciprocal()
    physical_weight = torch.cat((line_weight, transformer_weight))
    return Data(
        x=data["bus"].x.float(),
        y=data["bus"].y.float(),
        edge_index=edge_index,
        edge_attr=edge_attr,
        physical_weight=physical_weight,
    )


@dataclass(frozen=True)
class Standardizer:
    mean: Tensor
    std: Tensor

    def apply(self, value: Tensor) -> Tensor:
        return (value - self.mean) / self.std

    def invert(self, value: Tensor) -> Tensor:
        return value * self.std + self.mean


class OPFBusDataset(Dataset):
    def __init__(self, dataset, x_stats: Standardizer, y_stats: Standardizer) -> None:
        self.dataset = dataset
        self.x_stats = x_stats
        self.y_stats = y_stats
        self._structural_cache: dict[tuple[int, ...], tuple[Tensor, Tensor]] = {}
        self._pe_cache: dict[tuple[int, ...], Tensor] = {}
        # OPF samples are immutable after standardization.  Materializing each
        # tiny homogeneous graph once avoids rebuilding it during every epoch.
        # The cache is process-local and does not alter sample order or values.
        self._data_cache: list[Data | None] = [None] * len(dataset)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Data:
        index = int(index)
        cached_graph = self._data_cache[index]
        if cached_graph is not None:
            return cached_graph
        graph = hetero_to_bus_graph(self.dataset[index])
        unique, _ = canonical_undirected_edges(graph.edge_index, graph.num_nodes)
        # Preserve parallel-edge multiplicity in the cache key. Larger PGLib
        # cases can share the same set of bus pairs while differing in how many
        # parallel branches survive an N-1 perturbation; their directed gate
        # tensors consequently have different lengths.
        branch_count = graph.physical_weight.numel()
        base_edges_for_key = graph.edge_index[:, :branch_count]
        branch_keys = (
            torch.minimum(base_edges_for_key[0], base_edges_for_key[1]) * graph.num_nodes
            + torch.maximum(base_edges_for_key[0], base_edges_for_key[1])
        )
        topology_key = tuple(torch.sort(branch_keys).values.tolist())
        cached = self._structural_cache.get(topology_key)
        if cached is None:
            base_edges = graph.edge_index[:, :branch_count]
            base_keys = torch.minimum(base_edges[0], base_edges[1]) * graph.num_nodes + torch.maximum(base_edges[0], base_edges[1])
            unique_keys = unique[0] * graph.num_nodes + unique[1]
            positions = torch.searchsorted(unique_keys, base_keys)
            # Parallel branches are a single graph edge whose conductances add.
            physical_sorted = torch.zeros(unique.size(1), dtype=graph.physical_weight.dtype)
            physical_sorted.index_add_(0, positions, graph.physical_weight)
            fixed = spanning_centrality(unique, torch.ones(unique.size(1)), graph.num_nodes).marginal.float()
            physical = spanning_centrality(unique, physical_sorted, graph.num_nodes).marginal.float()
            directed_fixed = expand_undirected_values(graph.edge_index, unique, fixed, graph.num_nodes)
            directed_physical = expand_undirected_values(graph.edge_index, unique, physical, graph.num_nodes)
            cached = (directed_fixed, directed_physical)
            self._structural_cache[topology_key] = cached
        graph.fixed_er_gate, graph.physical_er_gate = cached
        del graph.physical_weight
        if topology_key not in self._pe_cache:
            self._pe_cache[topology_key] = _RWPE(graph.clone()).pe
        graph.pe = self._pe_cache[topology_key]
        graph.x = self.x_stats.apply(graph.x)
        graph.y = self.y_stats.apply(graph.y)
        self._data_cache[index] = graph
        return graph


def opf_statistics(dataset, cap: int = 3000) -> tuple[Standardizer, Standardizer]:
    indices = np.linspace(0, len(dataset) - 1, min(cap, len(dataset)), dtype=np.int64)
    x_values, y_values = [], []
    for index in indices:
        graph = hetero_to_bus_graph(dataset[int(index)])
        x_values.append(graph.x)
        y_values.append(graph.y)
    x, y = torch.cat(x_values), torch.cat(y_values)
    return (
        Standardizer(x.mean(0), x.std(0).clamp_min(1e-6)),
        Standardizer(y.mean(0), y.std(0).clamp_min(1e-6)),
    )
