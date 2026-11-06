"""End-to-end eager Polars vs explicit Metal Arrow selection.

    PYTHONPATH=python python3 -B -m bench.polars_poc.selection \
        --rows 1M,4M,16M --repeat 7 --out bench/results/polars-poc/<host>-<date>

Inputs, indices and masks are created before timing. Each timed call includes
index validation, Arrow conversion, input snapshots, selection, export and
construction of the resulting Polars object. All routes use the same inputs.
Native buffers and the GPU are warmed, but inputs are snapshotted on every
adapter call. Data generation, equality checks and result destruction are not
timed. The results are eager, fully materialized Series/DataFrames.
"""
import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal
import pyarrow as pa

import metal_arrow.polars as mp
from metal_arrow._context import get_context
from metal_arrow._ffi import library_path


ROOT = Path(__file__).resolve().parents[2]


def sh(*command):
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def size(value):
    if value.endswith("M"):
        value = str(int(value[:-1]) * (1 << 20))
    n = int(value)
    if not 1 < n < 2**32:
        raise ValueError("sizes must be between 2 and 2^32-1 rows")
    return n


def make_inputs(n, seed):
    rng = np.random.default_rng(seed + n)
    missing = rng.integers(0, 20, n, dtype=np.uint8) == 0
    arrays = {
        "i64": pa.array(rng.integers(-1_000_000, 1_000_000, n, dtype=np.int64), mask=missing),
        "f64": pa.array(rng.standard_normal(n), mask=missing),
        "i32": pa.array(rng.integers(-1_000_000, 1_000_000, n, dtype=np.int32), mask=missing),
        "u32": pa.array(rng.integers(0, 1_000_000, n, dtype=np.uint32), mask=missing),
    }
    frame = pl.from_arrow(pa.table(arrays), rechunk=False)
    index = pl.Series("index", rng.integers(0, n, n // 2, dtype=np.uint32))
    selected = rng.integers(0, 2, n, dtype=np.uint8).astype(np.bool_)
    mask_nulls = rng.integers(0, 50, n, dtype=np.uint8) == 0
    mask = pl.from_arrow(pa.array(selected, mask=mask_nulls)).rename("mask")
    return frame, index, mask


def check_equal(actual, expected):
    if isinstance(expected, pl.Series):
        assert_series_equal(actual, expected, check_exact=True)
    else:
        assert_frame_equal(actual, expected, check_exact=True)


def measure(values, selector, op, repeat, warmup, seed):
    if op == "take":
        polars = (lambda: values.gather(selector)) if isinstance(values, pl.Series) else (lambda: values[selector])
        adapter = lambda route: mp.take(values, selector, execution=route)
    else:
        polars = lambda: values.filter(selector)
        adapter = lambda route: mp.filter(values, selector, execution=route)
    calls = {"polars": polars, "adapter_cpu": lambda: adapter("cpu"),
             "adapter_gpu": lambda: adapter("gpu")}

    expected = polars()
    check_equal(calls["adapter_cpu"](), expected)
    context = get_context()
    before = context.counters()
    check_equal(calls["adapter_gpu"](), expected)
    after = context.counters()
    dispatched = after["gpu_dispatches"] - before["gpu_dispatches"]
    operations = after["gpu_operations"] - before["gpu_operations"]
    if not dispatched or not operations:
        raise RuntimeError("the forced-GPU correctness call did not dispatch GPU work")
    del expected

    for _ in range(warmup):
        for call in calls.values():
            result = call()
            del result
    samples = {key: [] for key in calls}
    rng = random.Random(seed)
    for _ in range(repeat):
        order = list(calls)
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            result = calls[key]()
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            samples[key].append(elapsed)
            del result
    times = {key: {"median_ms": statistics.median(raw), "samples_ms": raw} for key, raw in samples.items()}
    return {"operation": op, "kind": "series" if isinstance(values, pl.Series) else "dataframe",
            "rows": len(values), "columns": 1 if isinstance(values, pl.Series) else values.width,
            "selector_rows": len(selector), "mask_nulls": selector.null_count() if op == "filter" else None,
            "output_rows": len(polars()), "times": times,
            "gpu_operations_checked": operations, "gpu_dispatches_checked": dispatched}


def provenance():
    lib = library_path().resolve()
    return {"utc": datetime.now(timezone.utc).isoformat(), "machine": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_bytes": int(sh("sysctl", "-n", "hw.memsize") or 0), "macos": platform.mac_ver()[0],
            "python": platform.python_version(), "polars": pl.__version__, "pyarrow": pa.__version__,
            "numpy": np.__version__, "polars_threads": pl.thread_pool_size(),
            "git_head": sh("git", "rev-parse", "HEAD"), "git_dirty": bool(sh("git", "status", "--porcelain")),
            "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in
                              (ROOT / "python/metal_arrow/polars.py", ROOT / "src/column/column.cpp",
                               ROOT / "src/runtime/gpu_columns.cpp", ROOT / "src/kernels/columns.metal",
                               ROOT / "src/kernels/select.metal", ROOT / "src/kernels/ma_kernels.h",
                               ROOT / "CMakeLists.txt", ROOT / "include/ma/detail/cpu.hpp", Path(__file__).resolve())
                              if path.exists()},
            "library": str(lib), "library_sha256": digest(lib), "metal_storage": get_context().metal}


def markdown(report):
    p = report["provenance"]
    lines = [f"# Polars selection proof of concept — {p['machine']}", "",
             "Median end-to-end wall time in milliseconds; lower is better. Inputs and selectors are prepared "
             "before timing. Each adapter call snapshots the foreign inputs, performs the operation, and "
             "returns a Polars result. GPU, native allocation caches, and Python are warm. There is no "
             "native input residency across calls. Result destruction is outside the timed interval.", "",
             "Random take uses half as many indices as input rows (with replacement). Filter masks are "
             "roughly 50% true with 2% null; values are 5% null. The single Series is Int64; the DataFrame "
             "has Int64, Float64, Int32 and UInt32 columns. All routes receive the same inputs. "
             "Outputs are compared exactly before timing and forced GPU dispatch is checked.", "",
             "| Rows | Input | Operation | Polars ms | Adapter CPU ms | Adapter Metal ms | Metal / Polars |",
             "|---:|---|---|---:|---:|---:|---:|"]
    for row in report["results"]:
        ts = row["times"]
        pms, cpu, gpu = (ts[key]["median_ms"] for key in ("polars", "adapter_cpu", "adapter_gpu"))
        lines.append(f"| {row['rows']:,} | {row['kind']} ({row['columns']} col) | {row['operation']} | "
                     f"{pms:.2f} | {cpu:.2f} | {gpu:.2f} | {gpu / pms:.2f}× |")
    lines += ["", f"{report['repeat']} measured calls per route after {report['warmup']} warmups; "
              "measurement order is shuffled per repetition. The ratio is adapter time divided by Polars time; "
              "values above 1 mean the adapter is slower.", "",
              f"Polars {p['polars']}, PyArrow {p['pyarrow']}, NumPy {p['numpy']}, Python {p['python']}, "
              f"macOS {p['macos']}; Polars thread pool {p['polars_threads']}; git {p['git_head'][:12]} "
              f"{'(working tree modified)' if p['git_dirty'] else '(clean)'}. "
              "The JSON record includes individual timings, native library and source hashes, and dispatch counts.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1M,4M,16M", help="comma-separated counts; M means 2^20")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 1:
        parser.error("repeat and warmup must both be positive")
    context = get_context()
    if not context.metal:
        parser.error("a Metal-enabled native library and device are required for this benchmark")
    results = []
    for n in (size(x) for x in args.rows.split(",")):
        frame, indices, mask = make_inputs(n, args.seed)
        for values in (frame["i64"], frame):
            for op, selector in (("take", indices), ("filter", mask)):
                row = measure(values, selector, op, args.repeat, args.warmup, args.seed)
                results.append(row)
                ts = row["times"]
                print(f"{n:,} rows {row['kind']} {op}: Polars {ts['polars']['median_ms']:.2f} ms, "
                      f"adapter CPU {ts['adapter_cpu']['median_ms']:.2f} ms, "
                      f"Metal {ts['adapter_gpu']['median_ms']:.2f} ms", flush=True)
    report = {"provenance": provenance(), "seed": args.seed, "repeat": args.repeat, "warmup": args.warmup,
              "method": "inputs prebuilt; eager outputs checked; snapshots each call; shuffled route order",
              "results": results}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.out / "README.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
