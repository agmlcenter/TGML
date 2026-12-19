from pathlib import Path
import tarfile

import requests

from torch_geometric.datasets import OPFDataset


ROOT = Path("data/OPFData")
CASES = (
    "pglib_opf_case30_ieee", "pglib_opf_case57_ieee",
    "pglib_opf_case118_ieee", "pglib_opf_case500_goc",
)

def mirror_archive(case: str, release: str) -> None:
    raw = ROOT / release / case / "raw"
    archive = raw / f"{case}_0.tar.gz"
    expected = raw / "gridopt-dataset-tmp" / release / case / "group_0"
    if expected.exists(): return
    raw.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        url = f"https://huggingface.co/datasets/aigrids/OPFData_raw/resolve/main/{release}/{case}/{case}_0.tar.gz"
        temporary = archive.with_suffix(".tar.gz.tmp")
        print(f"MIRROR DOWNLOAD {url}", flush=True)
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(8 * 1024 * 1024):
                    if chunk: handle.write(chunk)
        temporary.replace(archive)
    print(f"EXTRACT {archive}", flush=True)
    with tarfile.open(archive, "r:gz") as bundle:
        root = raw.resolve()
        for member in bundle.getmembers():
            target = (raw / member.name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe archive member: {member.name}")
        bundle.extractall(raw, filter="data")


for case in CASES:
    print(f"PREPARE perturbed {case}", flush=True)
    mirror_archive(case, "dataset_release_1_nminusone")
    for split in ("train", "val", "test"):
        dataset = OPFDataset(str(ROOT), split=split, case_name=case, num_groups=1,
                             topological_perturbations=True)
        print(f"READY {case} perturbed {split} n={len(dataset)}", flush=True)

case = "pglib_opf_case118_ieee"
print(f"PREPARE unperturbed {case}", flush=True)
mirror_archive(case, "dataset_release_1")
for split in ("train", "val", "test"):
    dataset = OPFDataset(str(ROOT), split=split, case_name=case, num_groups=1,
                         topological_perturbations=False)
    print(f"READY {case} unperturbed {split} n={len(dataset)}", flush=True)

