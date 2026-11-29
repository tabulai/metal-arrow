"""Replay resident H2O Q2 with packed Metal, direct two-key Metal, and PyArrow.

Each cycle runs every permutation of the three arms once (six paired rounds).
Input preparation and full-output verification are outside query timings. Pass
the cf9a585 dylib for --baseline-library and the experimental build for --library.
"""
import argparse
from contextlib import ExitStack
import ctypes as c
import gc
import itertools
import json
from pathlib import Path
import platform
import random
import statistics

from metal_arrow import _ffi as f
from metal_arrow._context import Context
import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import GroupSum, loaded_library, memory, require_symbols
from bench.h2o_input import sha256
from bench.h2o_peers import prepare_peer
from bench.h2o_run import timed, verify


ARMS = ("packed", "direct", "pyarrow")
COLUMNS = ("id1", "id2", "v1")


class DirectGroupSum:
    def __init__(self, table, context, resources):
        self.context = context
        self.dictionaries = {}
        self.handles = {}
        self.snapshot_bytes = 0
        for name in COLUMNS:
            chunks = table[name]
            if chunks.null_count:
                raise ValueError("The Q2 fixture must be the no-NA variant")
            # Match the old packed adapter's one contiguous native chunk per
            # input. Keep the source int32 widths on the direct-code route.
            col = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
            if name != "v1":
                categories = col.dictionary_encode()
                self.dictionaries[name] = categories.dictionary
                col = categories.indices
            if col.type != pa.int32():
                raise TypeError(f"Expected int32 codes or values, got {col.type} for {name}")
            handle, copied = context.import_chunked(pa.chunked_array([col]))
            resources.callback(context.release, "chunked", handle)
            self.handles[name] = handle
            self.snapshot_bytes += copied

    def run(self):
        k0, k1, sums = c.c_void_p(), c.c_void_p(), c.c_void_p()
        self.context.check(self.context.lib.ma_chunked_group_sum_codes2_i32(
            self.context.handle, self.handles["id1"], self.handles["id2"], self.handles["v1"],
            len(self.dictionaries["id1"]), len(self.dictionaries["id2"]), f.GPU,
            c.byref(k0), c.byref(k1), c.byref(sums)))
        try:
            out0, out1, values = (self.context.export_column(p.value) for p in (k0, k1, sums))
            return pa.table({
                "id1": pa.DictionaryArray.from_arrays(out0, self.dictionaries["id1"]),
                "id2": pa.DictionaryArray.from_arrays(out1, self.dictionaries["id2"]),
                "v1": values,
            })
        finally:
            for handle in (k0, k1, sums):
                self.context.release("column", handle.value)


def open_context(path, symbol, resources):
    path = path.resolve(strict=True)
    lib = f.load(path)
    require_symbols(lib, [symbol])
    function = getattr(lib, symbol)
    if not function.argtypes:
        raise RuntimeError(f"The selected Python bindings lack a signature for {symbol}")
    image = loaded_library(function)
    if image != path:
        raise RuntimeError(f"{symbol} mapped to {image}, expected {path}")
    ctx = Context(lib=lib, storage=f.METAL_STORAGE, memory_limit=96 << 30)
    resources.callback(ctx.close)
    return ctx, {"library": str(image), "symbol": symbol, "library_sha256": sha256(image)}


def orders(cycles, seed, arms=ARMS):
    rng = random.Random(seed)
    for _ in range(cycles):
        all_orders = list(itertools.permutations(arms))
        rng.shuffle(all_orders)
        yield from all_orders


def sample(name, run, contexts, packed, reference):
    gc.collect()
    ctx = contexts.get(name)
    before = ctx.counters() if ctx else {}
    elapsed, result = timed(run)
    row = {"ms": elapsed}
    if ctx:
        delta = {k: v - before[k] for k, v in ctx.counters().items()}
        if delta["gpu_operations"] != 1 or delta["gpu_dispatches"] < 1:
            raise AssertionError(f"{name} did not issue one native GPU grouped sum: {delta}")
        row["counters"] = delta
        row["query_input_snapshot_bytes"] = packed.packed_snapshot_bytes if name == "packed" else 0
    if not all(pa.types.is_dictionary(result[k].type) and pa.types.is_string(result[k].type.value_type)
               for k in ("id1", "id2")) or result["v1"].type != pa.int64():
        raise AssertionError(f"Expected labeled dictionary keys and an int64 sum: {result.schema}")
    row["validation"] = verify(result, "q2", reference, False)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Canonical Feather fixture")
    parser.add_argument("--scratch", type=Path, required=True, help="Existing Polars full-output references")
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="New library exporting the two-key symbol")
    parser.add_argument("--cycles", type=int, default=2, help="Six paired rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--threads", type=int, default=20, help="PyArrow compute threads; original M1 replay used 20")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1 or args.threads < 1:
        parser.error("--cycles and --threads must be positive")
    pa.set_cpu_count(args.threads)
    reference = args.scratch / f"{args.input.stem}-q2-polars.feather"
    table = feather.read_table(args.input, columns=list(COLUMNS), memory_map=True)
    report = {
        "query": "H2O Q2: sum v1 by id1,id2", "input": str(args.input.resolve()),
        "input_rows": table.num_rows, "input_sha256": sha256(args.input),
        "polars_oracle_sha256": sha256(reference), "benchmark_sha256": sha256(Path(__file__)),
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pyarrow": pa.__version__, "pyarrow_threads": pa.cpu_count(),
        "cycles": args.cycles, "seed": args.seed, "warmups": {}, "rounds": [],
    }
    with ExitStack() as resources:
        packed_ctx, packed_info = open_context(args.baseline_library, "ma_chunked_group_sum_i64", resources)
        direct_ctx, direct_info = open_context(args.library, "ma_chunked_group_sum_codes2_i32", resources)
        contexts = {"packed": packed_ctx, "direct": direct_ctx}
        packed_ms, packed = timed(lambda: GroupSum(table, packed_ctx, resources, f.GPU))
        direct_ms, direct = timed(lambda: DirectGroupSum(table, direct_ctx, resources))
        arrow_ms, arrow = timed(lambda: prepare_peer("pyarrow", table, "q2"))
        report["setup"] = {
            "packed": {**packed_info, "ms": packed_ms, "input_snapshot_bytes": packed.snapshot_bytes,
                       "native_memory": memory(packed_ctx)},
            "direct": {**direct_info, "ms": direct_ms, "input_snapshot_bytes": direct.snapshot_bytes,
                       "native_memory": memory(direct_ctx)},
            "pyarrow": {"ms": arrow_ms},
        }
        for arm, info in report["setup"].items():
            print(f"{arm:8s} input setup: {info['ms']:.1f} ms", flush=True)
        calls = {"packed": lambda: packed.run("q2"), "direct": direct.run, "pyarrow": arrow}
        for arm in ARMS:
            report["warmups"][arm] = sample(arm, calls[arm], contexts, packed, reference)
        for order in orders(args.cycles, args.seed):
            samples = {arm: sample(arm, calls[arm], contexts, packed, reference) for arm in order}
            report["rounds"].append({"order": list(order), "arms": samples})
        report["median_ms"] = {
            arm: statistics.median(r["arms"][arm]["ms"] for r in report["rounds"]) for arm in ARMS
        }
        report["median_paired_direct_speedup_vs"] = {
            arm: statistics.median(r["arms"][arm]["ms"] / r["arms"]["direct"]["ms"]
                                   for r in report["rounds"]) for arm in ("packed", "pyarrow")
        }
        report["native_memory_after"] = {arm: memory(ctx) for arm, ctx in contexts.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_suffix(".partial")
    staging.write_text(json.dumps(report, indent=2) + "\n")
    staging.replace(args.out)
    print(json.dumps(report["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
