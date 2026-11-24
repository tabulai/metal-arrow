"""Measure, per patched operation, the row count where the native route starts
beating the original pandas/PyArrow path, and record it as the routing threshold.

    PYTHONPATH=python python3 -B -m bench.pandas_dropin.sweep [--operations OP ...] [--busy-ms MS] [--write]

Each case is timed with an empty residency cache (the conservative,
first-use cost). With --busy-ms the main thread computes for that long before
every timed call. That is a program between two routed calls: the GPU and the
helper threads have gone idle while pandas' own path is warm, which is the
least favourable moment for the native route. --write stores the thresholds for this machine in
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
import pandas.core.reshape.merge as merge
import pandas.core.sorting as sorting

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
    # The same sorts on what pandas builds by default: NumPy-backed columns.
    numpy_frame = pd.DataFrame({"a": a.to_numpy(dtype=np.int64), "b": b.to_numpy(dtype=np.int32),
                                "c": rng.integers(0, 20000, n), "f": frame["f"].to_numpy(dtype=np.float64)})
    single = numpy_frame[["f"]]
    # A fact table and a dimension an eighth of its size, n rows between them:
    # the merge threshold counts the rows of both sides. pandas joins sorted
    # keys by walking both sides once, far faster than it matches unsorted
    # ones, so sorted keys are its best routed case. Half the fact rows match.
    dimension = np.arange(max(n // 8, 1))
    fact = np.sort(rng.integers(0, 2 * len(dimension), n - len(dimension)))
    store = numpy_frame["b"].to_numpy()
    return {
        "take": lambda: frame.iloc[positions],
        "filter": lambda: a[mask],
        "argsort": lambda: a.argsort(),
        "lexsort": lambda: frame.sort_values(["b", "a"]),
        "numpy_argsort": lambda: numpy_frame["a"].argsort(),
        # Sorts whose keys all have few distinct values stay on pandas, which is
        # fast at them. A key of 20,000 distinct values is about the fewest the
        # routing still sends to the native sort, so it is pandas' best routed
        # case. The gather that follows is pandas' own on both routes and would
        # hide the difference, so this case times the routed indexer alone.
        "numpy_lexsort": lambda: sorting.lexsort_indexer([numpy_frame["b"], numpy_frame["c"]]),
        # One column, so that the rows are the gathered elements its threshold counts.
        "numpy_take": lambda: single.iloc[positions],
        # The matching alone. The gathers after it are routed on their own.
        "numpy_join": lambda: merge.get_join_indexers([fact], [dimension], how="inner"),
        # pandas hashes a key of few distinct values fastest, so 50 values are
        # its best case. Keys with many distinct values cross over far lower.
        "numpy_factorize": lambda: pd.factorize(store, sort=True),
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
    parser.add_argument("--operations", nargs="+", help="measure only these operations and keep the other thresholds")
    parser.add_argument("--busy-ms", type=float, default=0,
                        help="main-thread computation before each timed call, outside the timer")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    mp.install(min_rows=0)  # accelerator mode, so that its hooks are in place as well

    scratch = np.arange(1 << 17, dtype=np.float64)

    def busy():
        end = time.perf_counter() + args.busy_ms / 1e3
        while time.perf_counter() < end:
            scratch.sum()

    def before_native():
        _residency.clear()
        busy()

    rows = {}
    for n in SIZES:
        for op, fn in cases(n).items():
            if args.operations and op not in args.operations:
                continue
            with mp.disabled():
                original = median_ms(fn, args.repeat, before=busy)
            native = median_ms(fn, args.repeat, before=before_native)
            rows.setdefault(op, []).append((n, original, native))
            print(f"{op:15s} {n:>9d}: pandas {original:9.3f} ms  native {native:9.3f} ms  {original / native:5.2f}×",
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
        existing[machine] = {**existing.get(machine, {}), **thresholds} if args.operations else thresholds
        THRESHOLDS.write_text(json.dumps(existing, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
