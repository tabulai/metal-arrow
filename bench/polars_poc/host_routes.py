"""The fused host routes (ADR 0022) against the routes they replace: cum_sum, where and rank.

    PYTHONPATH=python .build/polars-venv/bin/python -B -m bench.polars_poc.host_routes \
        --family cum_sum,where,rank --out .build/host-routes.json

Each case times Polars (and NumPy, for the where family), the route in use
before the host routes, and the host route, from a Polars Series or DataFrame
to a Polars result:

- cum_sum: before, ``primitives.exclusive_scan_u64`` copied the column into a
  native buffer, scanned it on the GPU or the CPU and copied the sums out.
- where: before, ``count_where``, ``filter_where`` and ``project`` snapshotted
  every column they read and ran on the GPU or the CPU. The GPU route still
  does; the CPU route is timed with the host routes switched off.
- rank: before, there was no rank. The reference composes one from the raw
  primitives through the C ABI: sort, run boundaries, histograms, scans,
  gathers and a permutation inverse, with a threaded pass on the host for the
  result type.

Every result is compared with Polars' before timing. Each route is timed back
to back and again after main-thread work that lets the GPU go idle, in several
passes with the routes in a new order each time. A summary keeps each route's
slowest pass, and each gain is the smallest of the passes' gains.
"""
import argparse
import concurrent.futures
import ctypes as c
import json
import random
import statistics
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pyarrow as pa

import metal_arrow as ma
import metal_arrow.polars as mp
from bench.polars_poc.selection import ROOT, digest, provenance, size
from bench.s1 import gpu_primitives as abi
from metal_arrow import primitives
from metal_arrow._context import get_context
from metal_arrow._ffi import library_path

METHODS = ("average", "min", "max", "dense", "ordinal")
REGIMES = {"back_to_back": "back to back", "after_busy": "after main-thread work"}
SOURCES = ("bench/polars_poc/host_routes.py", "bench/s1/gpu_primitives.py", "include/ma_arrow.h",
           "python/metal_arrow/_host.py", "python/metal_arrow/polars.py", "python/metal_arrow/primitives.py",
           "src/column/host_rank.cpp", "src/column/host_scan.cpp", "src/column/host_view.hpp",
           "src/column/predicate.cpp")
try:
    WORKERS = int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True,
                                 check=True).stdout)
except (OSError, ValueError, subprocess.CalledProcessError):
    WORKERS = 4
POOL = concurrent.futures.ThreadPoolExecutor(WORKERS)


def keep_busy(milliseconds):
    end = time.perf_counter() + milliseconds / 1000
    while time.perf_counter() < end:
        pass


def timed(call, repeat, warmup, busy_ms=0):
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repeat):
        if busy_ms:
            keep_busy(busy_ms)
        start = time.perf_counter_ns()
        result = call()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        del result  # no route still holds its last result when its next call starts
    return samples


def measure(routes, args, seed):
    """{route: call} -> the samples of every pass and their summary."""
    order_rng = random.Random(seed)
    passes = []
    for _ in range(args.passes):
        order = list(routes)
        order_rng.shuffle(order)
        passes.append({name: {"back_to_back": timed(routes[name], args.repeat, args.warmup),
                              "after_busy": timed(routes[name], args.busy_repeat, args.warmup, args.busy_ms)}
                       for name in order})
    return {"passes": passes, "summary": summarize(passes)}


def summarize(passes):
    """Per regime and route: the medians of the passes and the slowest of them. For the route
    named after, also the smallest gain over every other route, pass by pass."""
    summary = {}
    for regime in REGIMES:
        medians = {name: [statistics.median(run[name][regime]) for run in passes] for name in passes[0]}
        cells = {name: {"pass_median_ms": values, "slowest_ms": max(values)} for name, values in medians.items()}
        for name, values in medians.items():
            if name != "after":
                cells[name]["gain"] = min(old / new for old, new in zip(values, medians["after"]))
        summary[regime] = cells
    return summary


# ---- cum_sum ----
def cum_sum_case(rows, args):
    values = np.random.default_rng(args.seed + rows).integers(0, 1 << 32, rows, dtype=np.uint64)
    series = pl.Series("v", values)

    def before(execution):
        def call():
            scanned = primitives.exclusive_scan_u64(series.to_numpy(allow_copy=False), include_total=True,
                                                    execution=execution)
            return pl.from_arrow(pa.array(scanned[1:]))
        return call
    routes = {"polars": series.cum_sum, "before_gpu": before("gpu"), "before_cpu": before("cpu"),
              "after": lambda: mp.cum_sum(series)}
    expected = series.cum_sum()
    for name, call in routes.items():
        result = call()
        if result.dtype != expected.dtype or not result.equals(expected):
            raise RuntimeError(f"cum_sum: {name} disagrees with Polars at {rows} rows")
    return {"rows": rows, **measure(routes, args, args.seed + rows)}


# ---- where ----
def where_case(rows, density, args):
    rng = np.random.default_rng(args.seed + rows)
    frame = pl.DataFrame({name: rng.integers(-1_000_000, 1_000_000, rows, dtype=np.int64) for name in "kabc"})
    threshold = 1_000_000 - round(2_000_000 * density)
    series, names = frame["k"], frame.columns
    arrays = {name: frame[name].to_numpy(allow_copy=False) for name in names}
    k, a, b = arrays["k"], arrays["a"], arrays["b"]
    at_least = pl.col("k") >= threshold
    choose = pl.when(at_least).then(pl.col("a")).otherwise(pl.col("b")).alias("out")
    native_choice = ma.if_else(ma.col("k") >= threshold, ma.col("a"), ma.col("b"))

    def snapshot_cpu(call):
        """The CPU route as it was: with the host routes switched off."""
        def run():
            with patch.object(mp, "_host_route", lambda execution: False):
                return call("cpu")
        return run
    native = {
        "count": lambda mode: mp.count_where(series, None, ">=", threshold, execution=mode),
        "filter": lambda mode: mp.filter_where(series, None, ">=", threshold, execution=mode),
        "frame": lambda mode: mp.filter_where(frame, "k", ">=", threshold, execution=mode),
        "select": lambda mode: mp.project(frame, out=native_choice, execution=mode),
    }
    others = {
        "count": {"numpy": lambda: int(np.count_nonzero(k >= threshold)),
                  "polars": lambda: int((series >= threshold).sum())},
        "filter": {"numpy": lambda: k[k >= threshold], "polars": lambda: series.filter(series >= threshold)},
        "frame": {"numpy": lambda: (lambda keep: [arrays[name][keep] for name in names])(k >= threshold),
                  "polars": lambda: frame.filter(at_least)},
        "select": {"numpy": lambda: np.where(k >= threshold, a, b), "polars": lambda: frame.select(choose)},
    }

    def plain(result):
        if isinstance(result, pl.DataFrame):
            return [result[name].to_numpy() for name in result.columns]
        if isinstance(result, pl.Series):
            return [result.to_numpy()]
        return list(result) if isinstance(result, list) else [np.asarray(result)]
    operations = {}
    for operation, call in native.items():
        routes = {**others[operation], "before_gpu": lambda call=call: call("gpu"),
                  "before_cpu": snapshot_cpu(call), "after": lambda call=call: call("auto")}
        expected = plain(routes["numpy"]())
        for name, route in routes.items():
            got = plain(route())
            if len(got) != len(expected) or any(x.dtype != y.dtype or not np.array_equal(x, y)
                                                for x, y in zip(got, expected)):
                raise RuntimeError(f"{operation}: {name} disagrees with NumPy at {rows} rows")
        operations[operation] = measure(routes, args, args.seed + rows)
    return {"rows": rows, "density": density, "matches": int(np.count_nonzero(k >= threshold)),
            "operations": operations}


# ---- rank: the reference composed from the raw primitives ----
def spread(work, count, least=1 << 17):
    step = max(-(-count // WORKERS), least)
    spans = [(start, min(start + step, count)) for start in range(0, count, step)]
    if len(spans) <= 1:
        for span in spans:
            work(*span)
    else:
        list(POOL.map(lambda span: work(*span), spans))


def load_abi():
    lib = abi.load()
    p, v = c.POINTER, c.c_void_p
    signatures = {"ma_cpu_histogram": [v, p(abi.View), c.c_uint64, c.c_uint32, c.c_int, p(v)],
                  "ma_cpu_sort_positions": [v, p(abi.View), c.c_uint32, c.c_uint32, c.c_uint32, c.c_int, p(v)],
                  "ma_cpu_gather": [v, p(abi.View), p(abi.View), c.c_int, p(v)],
                  "ma_cpu_segment_boundaries": [v, p(abi.View), c.c_int, p(v)]}
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, c.c_int
    return lib


class Chain:
    """Raw primitive calls on one context; every buffer a call makes is kept until release()."""

    def __init__(self, native):
        self.native, self.lib, self.context, self.made = native, native.lib, native.context, []

    @staticmethod
    def view(handle, length, width, offset=0):
        return abi.View(c.sizeof(abi.View), 1, handle, None, offset, 0, length, width, 0)

    def data(self, handle, dtype):
        """The buffer's bytes as an array sharing its memory, once the GPU has written them."""
        pointer, nbytes = c.c_void_p(), c.c_uint64()
        self.native.check(self.lib.ma_buffer_data(handle, c.byref(pointer), c.byref(nbytes)))
        return np.frombuffer((c.c_char * nbytes.value).from_address(pointer.value), dtype=dtype)

    def _keep(self, status, *handles):
        self.native.check(status)
        self.made.extend(handle for handle in handles if handle)
        return handles[0] if len(handles) == 1 else handles

    def upload(self, array):
        handle = c.c_void_p()
        return self._keep(self.lib.ma_buffer_copy_from_host(self.context, array.ctypes.data, array.nbytes,
                                                            c.byref(handle)), handle.value)

    def _one(self, function, *arguments):
        out = c.c_void_p()
        return self._keep(function(self.context, *arguments, abi.GPU, c.byref(out)), out.value)

    def sort_pairs(self, keys, bits):
        out = abi.SortPairsResult()
        return self._keep(self.lib.ma_cpu_sort_pairs(self.context, c.byref(keys), None, bits, abi.GPU, c.byref(out)),
                          out.keys, out.values)

    def sort_positions(self, keys, bits):
        return self._one(self.lib.ma_cpu_sort_positions, c.byref(keys), bits, 0, 4)

    def boundaries(self, keys):
        return self._one(self.lib.ma_cpu_segment_boundaries, c.byref(keys))

    def histogram(self, keys, bins):
        return self._one(self.lib.ma_cpu_histogram, c.byref(keys), bins, 8)

    def scan(self, handle, length):
        return self._one(self.lib.ma_cpu_exclusive_scan_u64, handle, 0, length, 0)

    def gather(self, values, indices):
        return self._one(self.lib.ma_cpu_gather, c.byref(values), c.byref(indices))

    def invert(self, permutation):
        return self._one(self.lib.ma_cpu_invert_permutation, c.byref(permutation))

    def release(self):
        self.native.release(self.made)
        self.made = []


def composed_rank(chain, host_keys, method):
    """A Polars Series of ranks of uint64 keys, composed from the raw GPU primitives."""
    rows, view = len(host_keys), chain.view
    keys = view(chain.upload(host_keys), rows, 8)
    if method == "ordinal":
        places = chain.data(chain.invert(view(chain.sort_positions(keys, 64), rows, 4)), np.uint32)
        out = np.empty(rows, dtype=np.uint32)
        spread(lambda start, stop: np.add(places[start:stop], 1, out=out[start:stop]), rows)
        return pl.from_arrow(pa.array(out))
    sorted_keys, positions = chain.sort_pairs(keys, 64)
    starts = chain.boundaries(view(sorted_keys, rows, 8))            # start of every run, then `rows`
    runs = len(chain.data(starts, np.uint64)) - 1
    counts = chain.scan(chain.histogram(view(starts, runs + 1, 8), rows + 1), rows + 1)
    dense = view(counts, rows, 8, 8)                                 # the dense rank of every sorted row
    inverse = view(chain.invert(view(positions, rows, 8)), rows, 8)  # the sorted place of every row
    if method == "dense":
        result = chain.gather(dense, inverse)
    elif method == "max":                                            # starts[d] ends the run of dense rank d
        result = chain.gather(view(chain.gather(view(starts, runs + 1, 8), dense), rows, 8), inverse)
    else:
        firsts = chain.scan(chain.histogram(view(counts, rows + 1, 8), runs + 1), runs + 1)
        table = firsts                                               # firsts[d]: the min rank at dense rank d
        if method == "average":
            low, high = chain.data(firsts, np.uint64), chain.data(starts, np.uint64)
            mean = np.empty(runs + 1, dtype=np.float64)
            spread(lambda start, stop: np.multiply(np.add(low[start:stop], high[start:stop]), 0.5,
                                                   out=mean[start:stop]), runs + 1)
            table = chain.upload(mean)
        result = chain.gather(view(chain.gather(view(table, runs + 1, 8), dense), rows, 8), inverse)
    if method == "average":
        source, out = chain.data(result, np.float64), np.empty(rows, dtype=np.float64)
        spread(lambda start, stop: np.copyto(out[start:stop], source[start:stop]), rows)
    else:
        source, out = chain.data(result, np.uint64), np.empty(rows, dtype=np.uint32)
        spread(lambda start, stop: np.copyto(out[start:stop], source[start:stop], casting="unsafe"), rows)
    return pl.from_arrow(pa.array(out))


def rank_case(kind, rows, args, lib):
    rng = np.random.default_rng(args.seed + rows)
    values = (rng.integers(0, 1 << 64, rows, dtype=np.uint64) if kind == "distinct"
              else rng.integers(0, 1000, rows, dtype=np.uint64))
    series = pl.Series("v", values)
    host_keys = series.to_numpy(allow_copy=False)
    native = abi.Native(lib, abi.METAL_STORAGE)
    chain = Chain(native)
    try:
        methods = {}
        for method in METHODS:
            def before(method=method):
                try:
                    return composed_rank(chain, host_keys, method)
                finally:
                    chain.release()
            routes = {"polars": lambda method=method: series.rank(method), "before_gpu": before,
                      "gpu_sort": lambda method=method: mp.rank(series, method, execution="gpu"),
                      "after": lambda method=method: mp.rank(series, method)}
            expected = series.rank(method)
            for name, call in routes.items():
                result = call()
                if result.dtype != expected.dtype or not result.equals(expected):
                    raise RuntimeError(f"rank {method}: {name} disagrees with Polars at {rows} {kind} rows")
            methods[method] = measure(routes, args, args.seed + rows)
        return {"keys": kind, "rows": rows, "methods": methods}
    finally:
        chain.release()
        native.close()


# ---- report ----
def ms(value):
    return f"{value:.{3 if value < 1 else 2 if value < 10 else 1 if value < 100 else 0}f}"


def gain(value):
    return f"{value:.{2 if value < 1 else 1}f}×"


def row(label, cells, baselines, also=()):
    """One table row: baselines, the faster earlier route, any routes named in `also`, the host
    route and the gain over the earlier route."""
    before = min((name for name in cells if name.startswith("before")), key=lambda name: cells[name]["slowest_ms"])
    return (f"| {label} | " + " | ".join(ms(cells[name]["slowest_ms"]) for name in baselines)
            + f" | {ms(cells[before]['slowest_ms'])} ({before[7:].upper()})"
            + "".join(f" | {ms(cells[name]['slowest_ms'])}" for name in also)
            + f" | {ms(cells['after']['slowest_ms'])}"
            + f" | {gain(cells[before]['gain'])} | {gain(cells[baselines[-1]]['gain'])} |")


def markdown(report):
    p = report["provenance"]
    lines = [f"# Host routes for cum_sum, where and rank on {p['machine']}", "",
             "Times are milliseconds from a Polars Series or DataFrame to a Polars result. Before is the faster of "
             "the routes in use before the host routes (ADR 0022), named in parentheses. Gain is before over "
             "after. The last column is the baseline library over after.", ""]
    for regime, label in REGIMES.items():
        lines += [f"## {label.capitalize()}", ""]
        if report.get("cum_sum"):
            lines += ["`cum_sum` of a UInt64 column:", "", "| Rows | Polars | Before | After | Gain | Over Polars |",
                      "|---:|---:|---:|---:|---:|---:|"]
            lines += [row(f"{case['rows']:,}", case["summary"][regime], ("polars",)) for case in report["cum_sum"]]
            lines.append("")
        for case in report.get("where", []):
            lines += [f"Where on Int64 columns, {case['rows']:,} rows, {case['matches']:,} matching "
                      f"({case['density']:.0%}):", "",
                      "| Operation | NumPy | Polars | Before | After | Gain | Over Polars |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            names = {"count": "`count_where`", "filter": "`filter_where`, one column",
                     "frame": "`filter_where`, four columns", "select": "`if_else` select"}
            lines += [row(names[operation], cells["summary"][regime], ("numpy", "polars"))
                      for operation, cells in case["operations"].items()]
            lines.append("")
        for case in report.get("rank", []):
            keys = "distinct 64-bit keys" if case["keys"] == "distinct" else "keys with 1,000 distinct values"
            lines += [f"`rank` of {case['rows']:,} UInt64 {keys}:", "",
                      "| Method | Polars | Before | GPU sort | After | Gain | Over Polars |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            lines += [row(f"`{method}`", cells["summary"][regime], ("polars",), ("gpu_sort",))
                      for method, cells in case["methods"].items()]
            lines.append("")
    lines += ["## Method", "",
              "Before, `cum_sum` went through `primitives.exclusive_scan_u64`, which copies the column into a native "
              "buffer, scans it and copies the sums out. The where operations snapshotted every column they read; "
              "their GPU route still does, and their earlier CPU route is timed with the host routes switched off. "
              "There was no rank: its before route composes one from the raw GPU primitives through the C ABI, "
              "with a threaded host pass for the result type.", "",
              "The host routes read the Polars buffers in place during one native call and return native buffers "
              "that Polars takes without a copy. `cum_sum`, `count_where`, `filter_where` and the select run on the "
              "CPU. So does `rank`: it counts keys that span at most 65,536 values and sorts other keys in "
              "buckets that fit a core's cache. GPU sort is the same call with `execution=\"gpu\"`, which sorts "
              "with the library's radix sort on the GPU instead.", "",
              f"Every result is compared exactly with Polars' or NumPy's before timing. A case runs {report['passes']} "
              f"passes with its routes in a new order each time. In a pass a route makes {report['warmup']} untimed "
              f"calls and {report['repeat']} timed ones back to back, then {report['warmup']} untimed calls and "
              f"{report['busy_repeat']} timed ones that each follow {report['busy_ms']:g} ms of main-thread work, "
              "which lets the GPU go idle. A time is the slowest pass's median. A gain is the smallest of the "
              "passes' gains, each from the two routes' medians in the same pass.", "",
              f"Polars {p['polars']} with {p['polars_threads']} threads, NumPy {p['numpy']}, PyArrow {p['pyarrow']}, "
              f"Python {p['python']}, macOS {p['macos']}. The JSON has every sample, the seed, and the source and "
              "library hashes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="cum_sum,where,rank")
    parser.add_argument("--cum-sum-rows", default="262144,1M,4M,16M,64M")
    parser.add_argument("--rows", default="1M,4M,16M", help="sizes of the where and rank cases")
    parser.add_argument("--density", default="0.5", help="match rates of the where cases")
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--busy-repeat", type=int, default=5)
    parser.add_argument("--busy-ms", type=float, default=200)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--out", type=Path, help="write JSON and companion Markdown")
    parser.add_argument("--merge", type=Path, nargs="+", metavar="JSON",
                        help="combine the reports of earlier runs into --out instead of measuring")
    args = parser.parse_args()
    families = args.family.split(",")
    if args.out and args.out.suffix != ".json":
        parser.error("--out must end in .json")
    if args.merge:
        if not args.out:
            parser.error("--merge needs --out")
        reports = [json.loads(path.read_text()) for path in args.merge]
        report = dict(reports[0])
        for other in reports[1:]:
            settings = ("seed", "repeat", "busy_repeat", "busy_ms", "warmup", "passes")
            if any(other[key] != report[key] for key in settings):
                parser.error("the reports were not measured with the same settings")
            for family in ("cum_sum", "where", "rank"):
                if family in other:
                    report[family] = report.get(family, []) + other[family]
        report["provenance"] = reports[-1]["provenance"]
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        args.out.with_suffix(".md").write_text(markdown(report))
        print(markdown(report))
        return
    if not get_context().metal or not hasattr(get_context().lib, "ma_host_rank"):
        parser.error("a Metal-enabled library with host routes and a GPU are required")
    if not Path(abi.LIBRARY).samefile(library_path()):
        parser.error(f"MA_S1_LIBRARY and MA_LIBRARY must name one library, not {abi.LIBRARY} and {library_path()}")
    report = {"seed": args.seed, "repeat": args.repeat, "busy_repeat": args.busy_repeat, "busy_ms": args.busy_ms,
              "warmup": args.warmup, "passes": args.passes}
    if "cum_sum" in families:
        report["cum_sum"] = [cum_sum_case(size(rows), args) for rows in args.cum_sum_rows.split(",")]
    if "where" in families:
        report["where"] = [where_case(size(rows), float(density), args)
                           for density in args.density.split(",") for rows in args.rows.split(",")]
    if "rank" in families:
        lib = load_abi()
        report["rank"] = [rank_case(kind, size(rows), args, lib)
                          for kind in ("distinct", "thousand") for rows in args.rows.split(",")]
    env = provenance()
    for path in SOURCES:
        env["source_sha256"][path] = digest(ROOT / path)
    report["provenance"] = env
    summary = markdown(report)
    print(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        args.out.with_suffix(".md").write_text(summary)


if __name__ == "__main__":
    main()
