"""Measure, per patched operation, the row count where the native route starts
beating the original pandas/PyArrow path, and record it as the routing threshold.

    PYTHONPATH=python python3 -B -m bench.pandas_dropin.sweep [--write]

Each case is timed with an empty residency cache (the conservative,
first-use cost). --write stores the thresholds for this machine in
python/metal_arrow/pandas/thresholds.json, which metal_arrow.pandas reads at import.
"""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import metal_arrow.pandas as mp
from metal_arrow import _residency

THRESHOLDS = Path(__file__).resolve().parents[2] / "python" / "metal_arrow" / "pandas" / "thresholds.json"
SIZES = [1 << k for k in range(10, 23)]


def cases(n):
    rng = np.random.default_rng(n)
    a = pd.Series(pd.array(rng.integers(-1000, 1000, n), dtype="int64[pyarrow]"))
    b = pd.Series(pd.array(rng.integers(0, 50, n), dtype="int32[pyarrow]"))
    frame = pd.DataFrame({"a": a, "b": b, "f": pd.array(rng.standard_normal(n), dtype="float64[pyarrow]")})
    positions = rng.integers(0, n, n)
    mask = (rng.random(n) < 0.5)
    return {
        "take": lambda: frame.iloc[positions],
        "filter": lambda: a[mask],
        "argsort": lambda: a.argsort(),
        "lexsort": lambda: frame.sort_values(["b", "a"]),
    }


def median_ms(fn, repeat, before=None):
    fn()
    samples = []
    for _ in range(repeat):
        if before:
            before()
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    mp.enable(min_rows=0)
    rows = {}
    for n in SIZES:
        for op, fn in cases(n).items():
            with mp.disabled():
                original = median_ms(fn, args.repeat)
            native = median_ms(fn, args.repeat, before=_residency.clear)
            rows.setdefault(op, []).append((n, original, native))
            print(f"{op:8s} {n:>9d}: pandas {original:9.3f} ms  native {native:9.3f} ms  {original / native:5.2f}×",
                  flush=True)
    thresholds = {}
    for op, measured in rows.items():
        # Smallest size from which the native route wins at every larger size.
        threshold = None
        for n, original, native in reversed(measured):
            if native < original:
                threshold = n
            else:
                break
        thresholds[op] = threshold if threshold is not None else 1 << 62
    print(json.dumps(thresholds))
    if args.write:
        machine = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True).stdout.strip()
        existing = json.loads(THRESHOLDS.read_text()) if THRESHOLDS.exists() else {}
        existing[machine] = thresholds
        THRESHOLDS.write_text(json.dumps(existing, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
