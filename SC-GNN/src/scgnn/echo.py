"""ECHO-Synth loader (Miglior et al., ICLR 2026; MIT licence).

The official ``.pt`` files are pickles of PyG ``Data`` objects.  Unpickling an
arbitrary file executes code, so we load them through an unpickler that only
resolves the globals the files were audited to contain (PyG data classes,
torch tensor rebuilders, numpy array reconstruction and ``_codecs.encode``).
Anything else raises instead of executing.
"""
from __future__ import annotations

import pickle
import types
import urllib.request
import warnings
from pathlib import Path

import torch

HF_ROOT = "https://huggingface.co/datasets/lucamiglior/echo-benchmark/resolve/main/echo-synth"
ZENODO_ROOT = "https://zenodo.org/records/19185560/files"
TARGET_SCALE = 40.0  # ECHO divides sssp / ecc / diam targets by 40 for training

_ALLOWED = {
    ("_codecs", "encode"), ("collections", "OrderedDict"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("torch", "FloatStorage"), ("torch", "LongStorage"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch_geometric.data.data", "Data"), ("torch_geometric.data.data", "DataEdgeAttr"),
    ("torch_geometric.data.data", "DataTensorAttr"), ("torch_geometric.data.storage", "GlobalStorage"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED or (module.startswith("numpy") and name.endswith("DType")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


_restricted_pickle = types.ModuleType("restricted_pickle")
vars(_restricted_pickle).update(dict(
    Unpickler=_RestrictedUnpickler, load=pickle.load, loads=pickle.loads, dump=pickle.dump,
    dumps=pickle.dumps, UnpicklingError=pickle.UnpicklingError,
    HIGHEST_PROTOCOL=pickle.HIGHEST_PROTOCOL, DEFAULT_PROTOCOL=pickle.DEFAULT_PROTOCOL,
))


def load_pt(path: str | Path) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.load(path, weights_only=False, pickle_module=_restricted_pickle)


def download_echo_synth(root: str | Path) -> Path:
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        target = root / f"synth_{split}.pt"
        if target.exists():
            continue
        for url in (f"{HF_ROOT}/{split}_data.pt", f"{ZENODO_ROOT}/synth-{split}.pt"):
            try:
                urllib.request.urlretrieve(url, target.with_suffix(".tmp")); target.with_suffix(".tmp").replace(target); break
            except Exception as error:  # noqa: BLE001 - fall through to the mirror
                print(f"download failed {url}: {error}")
        else:
            raise RuntimeError(f"could not download ECHO-Synth {split}")
    return root


def load_echo_synth(root: str | Path) -> tuple[list, list, list]:
    root = Path(root)
    return tuple(load_pt(root / f"synth_{split}.pt") for split in ("train", "val", "test"))
