from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.datasets import LRGBDataset
from torch_geometric.loader import DataLoader

from scgnn.pascal import PascalNodeClassifier
from scgnn.utils import seed_everything


class StandardizeGraphFeatures:
    def __init__(self, node_mean, node_std, edge_mean, edge_std):
        self.node_mean, self.node_std = node_mean, node_std
        self.edge_mean, self.edge_std = edge_mean, edge_std

    def __call__(self, data):
        data.x = (data.x.float() - self.node_mean) / self.node_std
        data.edge_attr = (data.edge_attr.float() - self.edge_mean) / self.edge_std
        return data


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PascalVOC-SP long-range node classification")
    parser.add_argument("--data-root", default="data/LRGB")
    parser.add_argument("--output-root", default="results_v2/pascal_voc_sp")
    parser.add_argument("--models", default="gcn,gat,gine,local_gate,fixed_er,st_d")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--projections", type=int, default=64)
    parser.add_argument("--cg-iterations", type=int, default=24)
    parser.add_argument("--max-train-graphs", type=int)
    parser.add_argument("--max-eval-graphs", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def subset(dataset, maximum: int | None):
    return dataset if maximum is None else dataset[: min(maximum, len(dataset))]


def feature_statistics(dataset):
    node_sum = node_square = edge_sum = edge_square = None
    node_count = edge_count = 0
    for graph in dataset:
        x, edge = graph.x.double(), graph.edge_attr.double()
        node_sum = x.sum(0) if node_sum is None else node_sum + x.sum(0)
        node_square = x.square().sum(0) if node_square is None else node_square + x.square().sum(0)
        edge_sum = edge.sum(0) if edge_sum is None else edge_sum + edge.sum(0)
        edge_square = edge.square().sum(0) if edge_square is None else edge_square + edge.square().sum(0)
        node_count += x.size(0); edge_count += edge.size(0)
    node_mean, edge_mean = node_sum / node_count, edge_sum / edge_count
    node_std = (node_square / node_count - node_mean.square()).clamp_min(1e-12).sqrt()
    edge_std = (edge_square / edge_count - edge_mean.square()).clamp_min(1e-12).sqrt()
    return node_mean.float(), node_std.float(), edge_mean.float(), edge_std.float()


@torch.no_grad()
def evaluate(model, loader, device, class_weight) -> dict[str, float]:
    model.eval()
    truth, prediction, weighted_loss, nodes = [], [], 0.0, 0
    for data in loader:
        data = data.to(device)
        logits = model(data)
        loss = F.cross_entropy(logits, data.y, weight=class_weight)
        count = data.y.numel()
        weighted_loss += float(loss) * count
        nodes += count
        truth.append(data.y.cpu())
        prediction.append(logits.argmax(dim=-1).cpu())
    y, p = torch.cat(truth).numpy(), torch.cat(prediction).numpy()
    return {
        "loss": weighted_loss / nodes,
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }


def summarize(results: dict) -> dict:
    output = {}
    for model, runs in results.items():
        values = [run["test_macro_f1"] for run in runs.values()]
        if not values:
            continue
        array = np.asarray(values)
        std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
        output[model] = {
            "num_seeds": len(values), "macro_f1_mean": float(array.mean()), "macro_f1_std": std,
            "macro_f1_ci95": float(1.96 * std / np.sqrt(len(array))) if len(array) > 1 else 0.0,
            "seconds_mean": float(np.mean([run["seconds"] for run in runs.values()])),
        }
    return output


def diagnostics(model) -> dict | None:
    output = {}
    for name, module in model.named_modules():
        marginal = getattr(module, "last_marginal", None)
        conductance = getattr(module, "last_conductance", None)
        if marginal is None or conductance is None:
            continue
        marginal, conductance = marginal.double().cpu(), conductance.double().cpu()
        output[name] = {
            "conductance_cv": float(conductance.std() / conductance.mean().abs().clamp_min(1e-12)),
            "marginal_mean": float(marginal.mean()), "marginal_std": float(marginal.std()),
            "marginal_min": float(marginal.min()), "marginal_max": float(marginal.max()),
        }
    return output or None


def main() -> None:
    args = arguments()
    device = torch.device(args.device)
    train = subset(LRGBDataset(args.data_root, name="PascalVOC-SP", split="train"), args.max_train_graphs)
    val = subset(LRGBDataset(args.data_root, name="PascalVOC-SP", split="val"), args.max_eval_graphs)
    test = subset(LRGBDataset(args.data_root, name="PascalVOC-SP", split="test"), args.max_eval_graphs)
    labels = torch.cat([graph.y for graph in train])
    statistics = feature_statistics(train)
    normalizer = StandardizeGraphFeatures(*statistics)
    train.transform = val.transform = test.transform = normalizer
    sample = train[0]
    num_classes = int(labels.max()) + 1
    counts = torch.bincount(labels, minlength=num_classes).float().clamp_min(1)
    class_weight = (labels.numel() / (num_classes * counts)).to(device)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    result_path, current_path = output_root / "pascal_voc_sp.json", output_root / "current_checkpoint.pt"
    artifact_root = output_root / "checkpoints"
    artifact_root.mkdir(exist_ok=True)
    payload = {
        "config": vars(args),
        "dataset": {"train_graphs": len(train), "val_graphs": len(val), "test_graphs": len(test), "node_features": sample.num_node_features, "edge_features": sample.edge_attr.size(-1), "classes": num_classes, "node_mean": statistics[0].tolist(), "node_std": statistics[1].tolist(), "edge_mean": statistics[2].tolist(), "edge_std": statistics[3].tolist()},
        "results": {}, "summary": {},
    }
    if args.resume and result_path.exists():
        payload["results"] = json.loads(result_path.read_text(encoding="utf-8")).get("results", {})
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",")]
    print(json.dumps(payload["dataset"], indent=2), flush=True)
    for model_name in models:
        payload["results"].setdefault(model_name, {})
        for seed in seeds:
            key = str(seed)
            if key in payload["results"][model_name]:
                print(f"Resume: {model_name} seed={seed} complete", flush=True)
                continue
            seed_everything(seed)
            generator = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
            val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)
            model = PascalNodeClassifier(
                sample.num_node_features, sample.edge_attr.size(-1), num_classes, model=model_name,
                hidden=args.hidden, layers=args.layers, heads=args.heads, dropout=args.dropout,
                num_projections=args.projections, cg_iterations=args.cg_iterations,
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=8, min_lr=1e-5)
            start_epoch, best_epoch, best_f1, stale, best_state = 1, 0, -1.0, 0, None
            if args.resume and current_path.exists():
                checkpoint = torch.load(current_path, map_location=device, weights_only=False)
                if checkpoint.get("model_name") == model_name and checkpoint.get("seed") == seed:
                    model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
                    scheduler.load_state_dict(checkpoint["scheduler"])
                    start_epoch, best_epoch, best_f1, stale, best_state = checkpoint["epoch"] + 1, checkpoint["best_epoch"], checkpoint["best_f1"], checkpoint["stale"], checkpoint["best_state"]
                    print(f"Resume: {model_name} seed={seed} epoch={start_epoch}", flush=True)
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            for epoch in range(start_epoch, args.epochs + 1):
                model.train(); total_loss = 0.0; total_nodes = 0
                for data in train_loader:
                    data = data.to(device); optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(data), data.y, weight=class_weight)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                    total_loss += float(loss.detach()) * data.y.numel(); total_nodes += data.y.numel()
                validation = evaluate(model, val_loader, device, class_weight)
                scheduler.step(validation["macro_f1"])
                if validation["macro_f1"] > best_f1 + 1e-5:
                    best_f1, best_epoch, stale = validation["macro_f1"], epoch, 0
                    best_state = copy.deepcopy({name: value.detach().cpu() for name, value in model.state_dict().items()})
                else:
                    stale += 1
                torch.save({"model_name": model_name, "seed": seed, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "best_epoch": best_epoch, "best_f1": best_f1, "stale": stale, "best_state": best_state}, current_path)
                print(f"{model_name} seed={seed} epoch={epoch} train_loss={total_loss/total_nodes:.4f} val_f1={validation['macro_f1']:.4f} best={best_f1:.4f}", flush=True)
                if stale >= args.patience: break
            if best_state is None: raise RuntimeError("training produced no checkpoint")
            model.load_state_dict(best_state)
            testing = evaluate(model, test_loader, device, class_weight)
            result = {"best_epoch": best_epoch, "val_macro_f1": best_f1, "test_macro_f1": testing["macro_f1"], "test_accuracy": testing["accuracy"], "test_loss": testing["loss"], "seconds": time.perf_counter() - started, "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0, "structural_diagnostics": diagnostics(model)}
            payload["results"][model_name][key] = result
            payload["summary"] = summarize(payload["results"])
            torch.save({"model_name": model_name, "seed": seed, "config": vars(args), "model": best_state, "result": result}, artifact_root / f"{model_name}_seed{seed}.pt")
            atomic_json(result_path, payload); current_path.unlink(missing_ok=True)
            print(f"Completed {model_name} seed={seed}: macro_f1={testing['macro_f1']:.4f}", flush=True)
    payload["summary"] = summarize(payload["results"]); atomic_json(result_path, payload)


if __name__ == "__main__":
    main()
