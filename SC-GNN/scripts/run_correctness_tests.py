from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import test_centrality
import test_phase2
import test_scalable
import test_temporal
import test_mechanism_synthetic
import test_critical_synthetic
import test_same_color
import test_power_v3


def main() -> None:
    tests = []
    for module in (test_centrality, test_phase2, test_scalable, test_temporal, test_mechanism_synthetic, test_critical_synthetic, test_same_color, test_power_v3):
        tests.extend(
            (f"{module.__name__}.{name}", function)
            for name, function in inspect.getmembers(module, inspect.isfunction)
            if name.startswith("test_")
        )
    failures: list[tuple[str, BaseException]] = []
    for name, function in tests:
        start = time.perf_counter()
        try:
            function()
            print(f"PASS {name} ({time.perf_counter() - start:.2f}s)")
        except BaseException as error:
            failures.append((name, error))
            print(f"FAIL {name}: {type(error).__name__}: {error}")
    print(f"{len(tests) - len(failures)}/{len(tests)} tests passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
