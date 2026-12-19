from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader

from .centrality import _component_labels, spanning_centrality
from .layers import SpanningTreeConv
from .utils import seed_everything


@dataclass
class FitResult:
    best_epoch: int
    val_accuracy: float
    test_accuracy: float
    test_macro_f1: float
    seconds: float
    peak_memory_mb: float
    structural_diagnostics: dict[str, dict[str, float]] | None


def stratified_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    train, remainder = train_test_split(indices, test_size=0.2, stratify=labels, random_state=seed)
    val, test = train_test_split(remainder, test_size=0.5, stratify=labels[remainder], random_state=seed)
    return train, val, test


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, float]:
    model.eval()
    truth, prediction = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        truth.extend(batch.y.view(-1).cpu().tolist())
        prediction.extend(logits.argmax(dim=-1).cpu().tolist())
    return accuracy_score(truth, prediction), f1_score(truth, prediction, average="macro", zero_division=0)


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2 or np.ptp(left) < 1e-12 or np.ptp(right) < 1e-12:
        return None
    return float(spearmanr(left, right).statistic)


@torch.no_grad()
def collect_structural_diagnostics(model, loader, device) -> dict[str, dict[str, float]] | None:
    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, SpanningTreeConv)]
    if not layers:
        return None
    collected = {
        name: {"w": [], "c": [], "fixed": [], "degree": [], "entropy": []}
        for name, _ in layers
    }
    model.eval()
    for batch in loader:
        batch = batch.to(device)
        model(batch)
        for name, layer in layers:
            if layer.last_unique_edges is None or layer.last_marginal is None or layer.last_conductance is None:
                continue
            edges = layer.last_unique_edges
            c = layer.last_marginal.double()
            w = layer.last_conductance.double()
            fixed = spanning_centrality(edges, torch.ones_like(c), int(layer.last_num_nodes)).marginal.double()
            src, dst = edges
            degree = torch.zeros(int(layer.last_num_nodes), dtype=torch.float64, device=device)
            degree.index_add_(0, src, torch.ones_like(src, dtype=torch.float64))
            degree.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float64))
            inverse_degree = torch.rsqrt((degree[src] * degree[dst]).clamp_min(1.0))
            component = _component_labels(int(layer.last_num_nodes), edges)
            entropies = []
            for component_id in torch.unique(component).tolist():
                values = c[component[src] == component_id]
                if values.numel() > 1:
                    probability = values / values.sum().clamp_min(1e-12)
                    entropy = -(probability * probability.clamp_min(1e-12).log()).sum() / np.log(values.numel())
                    entropies.append(float(entropy.cpu()))
            target = collected[name]
            target["w"].append(w.cpu().numpy())
            target["c"].append(c.cpu().numpy())
            target["fixed"].append(fixed.cpu().numpy())
            target["degree"].append(inverse_degree.cpu().numpy())
            target["entropy"].extend(entropies)
    output: dict[str, dict[str, float]] = {}
    for name, values in collected.items():
        if not values["c"]:
            continue
        w = np.concatenate(values["w"])
        c = np.concatenate(values["c"])
        fixed = np.concatenate(values["fixed"])
        degree = np.concatenate(values["degree"])
        output[name] = {
            "num_edges": float(c.size),
            "conductance_mean": float(w.mean()),
            "conductance_std": float(w.std()),
            "conductance_cv": float(w.std() / max(abs(w.mean()), 1e-12)),
            "marginal_mean": float(c.mean()),
            "marginal_std": float(c.std()),
            "marginal_min": float(c.min()),
            "marginal_max": float(c.max()),
            "marginal_entropy": float(np.mean(values["entropy"])) if values["entropy"] else None,
            "marginal_fixed_spearman": _safe_spearman(c, fixed),
            "marginal_inverse_degree_spearman": _safe_spearman(c, degree),
            "conductance_fixed_spearman": _safe_spearman(w, fixed),
        }
    return output or None


def fit_classifier(
    model,
    dataset,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    device,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 30,
    collect_diagnostics: bool = True,
) -> FitResult:
    seed_everything(seed)
    train_idx, val_idx, test_idx = split
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader([dataset[i] for i in train_idx], batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader([dataset[i] for i in val_idx], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader([dataset[i] for i in test_idx], batch_size=batch_size, shuffle=False)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    best_val, best_epoch, stale, best_state = -1.0, 0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), batch.y.view(-1))
            if hasattr(model, "auxiliary_loss"):
                loss = loss + model.auxiliary_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        val_accuracy, _ = evaluate(model, val_loader, device)
        if val_accuracy > best_val + 1e-12:
            best_val, best_epoch, stale = val_accuracy, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    test_accuracy, test_macro_f1 = evaluate(model, test_loader, device)
    diagnostics = collect_structural_diagnostics(model, test_loader, device) if collect_diagnostics else None
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    return FitResult(best_epoch, best_val, test_accuracy, test_macro_f1, elapsed, peak, diagnostics)

