"""Compare Polars' cum_sum with the native prefix-sum scan on a UInt64 column.

    PYTHONPATH=python .build/polars-venv/bin/python -B -m bench.polars_poc.cum_sum \
        --rows 262144,1M,4M,16M,64M --out .build/cum-sum.json

Every route returns the running sums of one UInt64 column without nulls, and
every result is compared with Polars' before timing. Polars and NumPy run on
their own. The Series-to-Series routes call
``metal_arrow.primitives.exclusive_scan_u64``, which copies the column into a
native buffer, scans it and copies the sums out. The scan-alone routes call the
C ABI on a buffer the context already holds.

Each route is timed back to back, and again with the main thread kept busy
before every call, so that the GPU has gone idle as it does between the steps
of a CPU program. Dropping a result and releasing its buffers are not timed.
The whole set runs in several passes, in a new order each time. The summary
keeps each route's slowest pass and its smallest speedup over Polars. A
separate block times Polars' own cum_sum on each numeric type.
"""
import argparse
import collections
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa

from bench.polars_poc.selection import ROOT, digest, provenance, size
from bench.s1 import gpu_primitives as abi
from metal_arrow import primitives
from metal_arrow._context import get_context
from metal_arrow._ffi import library_path

LABELS = {"polars": "Polars `cum_sum`", "numpy": "NumPy `cumsum`",
          "series_gpu": "Series to Series, GPU scan", "series_cpu": "Series to Series, CPU scan",
          "scan_gpu_recycled": "Scan alone, GPU, recycled buffers", "scan_gpu_new": "Scan alone, GPU, new buffers",
          "scan_cpu": "Scan alone, CPU"}
GPU_ROUTES = {"series_gpu", "scan_gpu_recycled", "scan_gpu_new"}
REGIMES = ("back_to_back", "after_busy")
COUNTERS = ("gpu_operations", "gpu_command_buffers", "gpu_dispatches", "gpu_time_ns", "native_allocations",
            "cached_reuses")
TYPES = ("UInt64", "Int64", "Float64", "UInt32", "Int32", "Float32")
WAYS = {"series": "`Series.cum_sum()`", "select": "`DataFrame.select`", "streaming": "Streaming engine"}
FLOAT_TOLERANCE = 1e-5  # between two of Polars' own float results, relative to the sum
SOURCES = ("bench/polars_poc/cum_sum.py", "bench/s1/gpu_primitives.py", "include/ma_runtime.h",
           "python/metal_arrow/primitives.py", "src/cpu/primitives.cpp", "src/kernels/scan.metal",
           "src/runtime/gpu_primitives.cpp")

# call() returns a result, release(result) frees what it holds outside the timer, counters() reads the
# native counters of the context the route runs on, and sums(result) is the result as a NumPy array.
Route = collections.namedtuple("Route", "call release counters sums")


def keep_busy(milliseconds):
    """Compute on the main thread for this long, as a CPU program does between two calls."""
    end = time.perf_counter() + milliseconds / 1000
    while time.perf_counter() < end:
        pass


def timed(route, repeat, warmup, busy_ms=0):
    """Wall times of `repeat` calls in milliseconds, and the native counters they moved per call."""
    for _ in range(warmup):
        route.release(route.call())
    before = route.counters()
    samples = []
    for _ in range(repeat):
        if busy_ms:
            keep_busy(busy_ms)
        start = time.perf_counter_ns()
        result = route.call()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        route.release(result)
        result = None  # no route still holds its last result when its next call starts
    after = route.counters()
    return samples, {name: (after[name] - before[name]) / repeat for name in COUNTERS}


def check_counters(name, counters):
    """A route's label must hold: where it ran, and whether its buffers were new."""
    if (counters["gpu_dispatches"] > 0) != (name in GPU_ROUTES):
        raise RuntimeError(f"{name}: unexpected GPU work, {counters}")
    if name == "scan_gpu_new" and (counters["cached_reuses"] or counters["native_allocations"] < 1):
        raise RuntimeError(f"{name}: every buffer should be newly allocated, {counters}")
    if name == "scan_gpu_recycled" and (counters["native_allocations"] or counters["cached_reuses"] < 1):
        raise RuntimeError(f"{name}: every buffer should come from the cache, {counters}")


def shared_counters():
    counters = get_context().counters()
    return {name: counters[name] for name in COUNTERS}


def drop(result):
    """Nothing to release: the caller lets go of the result."""


def routes(values, series, recycled, fresh, host):
    """Every route for one column. The three contexts hold their own copy of it."""
    case = {"values": values}

    def through(execution):
        def call():
            scanned = primitives.exclusive_scan_u64(series.to_numpy(allow_copy=False), include_total=True,
                                                    execution=execution)
            return pl.from_arrow(pa.array(scanned[1:]))  # without the leading zero; neither step copies
        return Route(call, drop, shared_counters, pl.Series.to_numpy)

    def alone(native, execution):
        def counters():
            info = native.counters()
            return {name: getattr(info, name) for name in COUNTERS}

        def sums(handles):
            scanned = np.frombuffer(native.raw(handles[0]), dtype=np.uint64)
            if len(scanned) != len(values) + 1 or scanned[0]:
                raise RuntimeError("the scan must start at zero and end with the total")
            return scanned[1:]
        return Route(abi.native_call(native, "scan_u64", case, execution), native.release, counters, sums)

    return {"polars": Route(series.cum_sum, drop, shared_counters, pl.Series.to_numpy),
            "numpy": Route(lambda: np.cumsum(values), drop, shared_counters, lambda result: result),
            "series_gpu": through("gpu"), "series_cpu": through("cpu"),
            "scan_gpu_recycled": alone(recycled, abi.GPU), "scan_gpu_new": alone(fresh, abi.GPU),
            "scan_cpu": alone(host, abi.CPU)}


def summarize(passes):
    """Per regime and route: each pass's median, the slowest of them, and the smallest speedup over Polars."""
    summary = {}
    for regime in REGIMES:
        medians = {name: [statistics.median(run["routes"][name][regime]["wall_ms"]) for run in passes]
                   for name in LABELS}
        summary[regime] = {name: {"pass_median_ms": values, "slowest_ms": max(values),
                                  "speedup": min(base / value for base, value in zip(medians["polars"], values))}
                           for name, values in medians.items()}
    return summary


def measure(rows, args, lib):
    values = np.random.default_rng(args.seed + rows).integers(0, 1 << 32, rows, dtype=np.uint64)
    series = pl.Series("v", values)
    contexts = []
    try:
        # Metal storage with the buffer cache on, Metal storage with it off, and host memory.
        for storage, cache_limit in ((abi.METAL_STORAGE, None), (abi.METAL_STORAGE, 0), (abi.CPU_STORAGE, None)):
            contexts.append(abi.Native(lib, storage, cache_limit))
        table = routes(values, series, *contexts)
        expected = series.cum_sum()
        if expected.dtype != pl.UInt64 or series.null_count() or series.n_chunks() != 1:
            raise RuntimeError("expected one UInt64 chunk without nulls")
        expected = expected.to_numpy()
        for name, route in table.items():
            result = route.call()
            if isinstance(result, pl.Series) and result.dtype != pl.UInt64:
                raise RuntimeError(f"{name} returned {result.dtype}")
            if not np.array_equal(route.sums(result), expected):
                raise RuntimeError(f"{name} disagrees with Polars at {rows} rows")
            route.release(result)
            result = None

        order_rng = random.Random(args.seed + rows)
        passes = []
        for _ in range(args.passes):
            order = list(table)
            order_rng.shuffle(order)
            timings = {}
            for name in order:
                timings[name] = {}
                for regime, repeat, busy_ms in (("back_to_back", args.repeat, 0),
                                                ("after_busy", args.busy_repeat, args.busy_ms)):
                    samples, counters = timed(table[name], repeat, args.warmup, busy_ms)
                    check_counters(name, counters)
                    timings[name][regime] = {"wall_ms": samples, "counters_per_call": counters}
            passes.append({"order": order, "routes": timings})
        return {"rows": rows, "passes": passes, "summary": summarize(passes)}
    finally:
        for native in contexts:
            native.close()


def relative_difference(result, expected):
    """The largest difference between two results, relative to the expected sum (absolute below one)."""
    if result.equals(expected):
        return 0.0
    got, want = result.to_numpy().astype(np.float64), expected.to_numpy().astype(np.float64)
    return float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1.0)))


def polars_types(rows, args):
    """Polars' own cum_sum on each numeric type, called three ways.

    Integer results must be identical. Float results may differ in rounding,
    because the streaming engine does not add Float32 values the way
    Series.cum_sum does. The largest difference is recorded.
    """
    small = np.random.default_rng(args.seed).integers(0, 100, rows)
    expression = pl.col("v").cum_sum()
    wall, apart = {}, {}
    for name in TYPES:
        series = pl.Series("v", small).cast(getattr(pl, name))
        frame = series.to_frame()
        ways = {"series": series.cum_sum, "select": lambda: frame.select(expression).to_series(),
                "streaming": lambda: frame.lazy().select(expression).collect(engine="streaming").to_series()}
        expected = series.cum_sum()
        allowed = FLOAT_TOLERANCE if expected.dtype.is_float() else 0
        wall[name], apart[name] = {}, {}
        for way, call in ways.items():
            result = call()
            if result.dtype != expected.dtype or len(result) != rows:
                raise RuntimeError(f"Polars {way} returned {len(result)} {result.dtype} rows for {name}")
            apart[name][way] = relative_difference(result, expected)
            if apart[name][way] > allowed:
                raise RuntimeError(f"Polars {way} disagrees with Series.cum_sum on {name} by {apart[name][way]:.3g}")
            result = None
            wall[name][way] = timed(Route(call, drop, shared_counters, None), args.repeat, args.warmup)[0]
    return {"rows": rows, "wall_ms": wall, "largest_relative_difference": apart,
            "median_ms": {name: {way: statistics.median(samples) for way, samples in ways.items()}
                          for name, ways in wall.items()}}


def ms(value):
    """Three significant digits from 0.1 ms up."""
    return f"{value:.{3 if value < 1 else 2 if value < 10 else 1 if value < 100 else 0}f}"


def times(speedup):
    return f"{speedup:.{2 if speedup < 1 else 1}f}"


def table(report, regime):
    lines = ["| Rows | " + " | ".join(LABELS.values()) + " |", "|" + "---:|" * (1 + len(LABELS))]
    for case in report["results"]:
        cells = case["summary"][regime]
        row = [ms(cells["polars"]["slowest_ms"])] + [f"{ms(cell['slowest_ms'])} ({times(cell['speedup'])}×)"
                                                     for name, cell in cells.items() if name != "polars"]
        lines.append(f"| {case['rows']:,} | " + " | ".join(row) + " |")
    return lines


def markdown(report):
    p = report["provenance"]
    # The headline is the 16,777,216-row case when the run has one, otherwise the largest.
    lead = next((case for case in report["results"] if case["rows"] == 1 << 24), report["results"][-1])
    cells = lead["summary"]["back_to_back"]
    took = {name: ms(cell["slowest_ms"]) for name, cell in cells.items()}
    lines = [f"# Polars `cum_sum` and the native prefix-sum scan on {p['machine']}", "",
             f"At {lead['rows']:,} rows Polars' `cum_sum` took {took['polars']} ms on a UInt64 column. The same sums "
             f"through metal-arrow, from a Polars Series to a Polars Series, took {took['series_gpu']} ms with the "
             f"GPU scan ({times(cells['series_gpu']['speedup'])} times as fast) and {took['series_cpu']} ms with the "
             f"CPU scan ({times(cells['series_cpu']['speedup'])} times). The scan alone, on a buffer the context "
             f"already held, took {took['scan_gpu_recycled']} ms on the GPU with recycled buffers, "
             f"{took['scan_gpu_new']} ms with new buffers and {took['scan_cpu']} ms on the CPU.", "",
             "No native route here goes through the Polars engine or pandas accelerator mode. Each calls the scan "
             "primitive directly, so these numbers show what routing `cum_sum` could gain, not what unchanged "
             "Polars or pandas code gets.", "",
             "## Back to back", "",
             "Times are in milliseconds, with the speedup over Polars in parentheses. Each call directly follows "
             "a call of the same route.", "", *table(report, "back_to_back"), "",
             f"## After {report['busy_ms']:g} ms of work on the main thread", "",
             f"The main thread computes for {report['busy_ms']:g} ms before every timed call, as a CPU program does "
             "between two steps, so the GPU has been idle for that long when the call starts. Polars is timed the "
             "same way.", "", *table(report, "after_busy"), ""]
    types = report["polars_types"]
    lines += ["## Polars across numeric types", "",
              f"Polars' own `cum_sum` at {types['rows']:,} rows, as the median of {report['repeat']} calls in "
              "milliseconds. The columns hold random values below 100. The native scan handles only UInt64, so "
              "the other types have nothing to compare with.", "",
              "| Type | " + " | ".join(WAYS.values()) + " |", "|---|" + "---:|" * len(WAYS)]
    lines += [f"| {name} | " + " | ".join(ms(median[way]) for way in WAYS) + " |"
              for name, median in types["median_ms"].items()]
    apart = [f"{name} through {'the streaming engine' if way == 'streaming' else WAYS[way]} (by up to {value:.1e} "
             "of the sum)" for name, ways in types["largest_relative_difference"].items()
             for way, value in ways.items() if value]
    lines += ["", "The three ways returned identical results for every type." if not apart else
              "The three ways returned identical results, except for " + " and ".join(apart) + ". There the sums "
              "differ from `Series.cum_sum()` in rounding."]
    lines += ["", "## Method", "",
              "The column holds random values below 2^32 in one chunk without nulls. Before timing, the result of "
              "every route at every size is compared exactly with Polars'. The native scan is exclusive: each "
              "entry is the sum of the values before it, and the total is appended. Without its leading zero that "
              "is Polars' inclusive result. The native scan also fails on overflow, where Polars wraps around.", "",
              "- **Polars and NumPy** run `series.cum_sum()` and `numpy.cumsum(values)`, including the allocation "
              "of their result.",
              "- **Series to Series** takes the Series' values as a NumPy array without a copy and calls "
              "`metal_arrow.primitives.exclusive_scan_u64`. That copies the values into a native buffer, scans "
              "them, copies the sums into a new NumPy array and releases the native buffers. The array becomes a "
              "Polars Series without a copy.",
              "- **Scan alone** calls `ma_cpu_exclusive_scan_u64` through the C ABI on a buffer uploaded before "
              "timing. It allocates its output inside the timed call. With recycled buffers, the context's buffer "
              "cache supplies the output and the scan's two work buffers from earlier calls. With new buffers the "
              f"cache is off and all three are allocated on every call. The CPU scan runs on up to {report['cpus']} "
              "threads and writes to host memory, which the cache does not manage.", "",
              f"Each size runs {report['passes']} passes, with the routes in a new order each time. In a pass a "
              f"route makes {report['warmup']} untimed calls and {report['repeat']} timed ones back to back, then "
              f"{report['warmup']} untimed calls and {report['busy_repeat']} timed ones that each follow the "
              "main-thread work. A table cell is the slowest pass's median. Its speedup is the smallest of the "
              "passes' speedups, each taken against Polars' median in the same pass and regime.", "",
              "Native counters are read around every timed block, outside the timer. The run fails unless the GPU "
              "routes dispatched GPU work and the others none, the recycled-buffer route allocated nothing new, "
              "and the new-buffer route reused nothing.", "",
              f"Polars {p['polars']} with {p['polars_threads']} threads, NumPy {p['numpy']}, PyArrow {p['pyarrow']}, "
              f"Python {p['python']}, macOS {p['macos']}. The JSON has every sample and counter, the order of each "
              "pass, the seed, and the source and library hashes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="262144,1M,4M,16M,64M", help="comma-separated sizes, M = 2^20")
    parser.add_argument("--types-rows", type=size, default=1 << 24, help="size of the Polars-only type comparison")
    parser.add_argument("--repeat", type=int, default=20, help="back-to-back calls per route and pass")
    parser.add_argument("--busy-repeat", type=int, default=10, help="calls that follow main-thread work")
    parser.add_argument("--busy-ms", type=float, default=200, help="main-thread work before each of those calls")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--out", type=Path, help="write JSON and companion Markdown")
    args = parser.parse_args()
    try:
        sizes = [size(n) for n in args.rows.split(",")]
    except ValueError as error:
        parser.error(str(error))
    if min(args.repeat, args.busy_repeat, args.warmup, args.passes) < 1 or args.busy_ms <= 0 or args.seed < 0:
        parser.error("repeat, busy-repeat, warmup, passes and busy-ms must be positive and seed nonnegative")
    if args.out and args.out.suffix != ".json":
        parser.error("--out must end in .json")
    if not get_context().metal:
        parser.error("a Metal-enabled library and GPU are required")
    if not os.path.samefile(abi.LIBRARY, library_path()):
        parser.error(f"MA_S1_LIBRARY and MA_LIBRARY must name one library, not {abi.LIBRARY} and {library_path()}")
    lib = abi.load()
    types = polars_types(args.types_rows, args)  # first: it is short, and a failure here should not cost the run
    results = [measure(rows, args, lib) for rows in sizes]
    env = provenance()
    for path in SOURCES:
        env["source_sha256"][path] = digest(ROOT / path)
    report = {"seed": args.seed, "repeat": args.repeat, "busy_repeat": args.busy_repeat, "busy_ms": args.busy_ms,
              "warmup": args.warmup, "passes": args.passes, "cpus": min(os.cpu_count(), 32), "provenance": env,
              "results": results, "polars_types": types}
    summary = markdown(report)
    print(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        args.out.with_suffix(".md").write_text(summary)


if __name__ == "__main__":
    main()
