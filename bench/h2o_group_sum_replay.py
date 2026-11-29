"""Run H2O Q1 and Q2 as grouped sums over resident int64 inputs (ABI v1).

The inputs match the archived ma_chunked_group_sum_i64 replay: int64 category
codes for id1 and id2 plus int64 v1, imported once into a resident ma.Table.
Each timed call runs ma.group_aggregate on that table, which lowers onto
ma_table_group_aggregate. Q2 groups both code columns natively; the removed
entry point needed a packed int64 key built on every call, so
timed_snapshot_bytes_per_call is now zero for both queries.

Invoke as python -m bench.h2o_group_sum_replay with the built checkout's
python directory in PYTHONPATH. Pass the matching dylib with --library.
Use the Polars full-result reference files produced by bench.h2o_run.
"""
import argparse
from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import metal_arrow as ma
from metal_arrow import _ffi as f
from metal_arrow._context import Context
import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_input import sha256
from bench.h2o_run import measure, timed, verify


class DlInfo(c.Structure):
    _fields_ = [("dli_fname", c.c_char_p), ("dli_fbase", c.c_void_p),
                ("dli_sname", c.c_char_p), ("dli_saddr", c.c_void_p)]


# Native entry points that f578b4e removed, with the ABI v1 call that replaces each.
# See docs/adr/0023-abi-v1-relational-consolidation.md.
REMOVED_IN_ABI_V1 = {
    "ma_chunked_group_sum_i64": "ma.group_sum / ma_table_group_aggregate",
    "ma_chunked_group_sum_codes_i32": "ma.group_sum / ma_table_group_aggregate",
    "ma_chunked_group_sum_codes2_i32": "ma.group_sum / ma_table_group_aggregate",
    "ma_chunked_group_top2_positions_f64": "ma.group_top_two / ma_table_top_k",
    "ma_chunked_group_max_minus_min_i32": "ma.group_max_minus_min / ma_table_group_aggregate",
    "ma_group_reduce_i32x2_f64": "ma.group_aggregate / ma_table_group_aggregate",
    "ma_group_layout_codes2": "ma.group_aggregate / ma_table_group_aggregate",
    "ma_cpu_segment_median_stddev": "ma.group_aggregate median/std / ma_table_group_aggregate",
    "ma_group_corr_squared_i32": "ma.group_corr_squared / ma_table_group_aggregate",
    "ma_cpu_segment_corr_squared_i32": "ma.group_corr_squared / ma_table_group_aggregate",
    "ma_chunked_left_lookup_i32": "ma.join / ma_table_join_indexers",
    "ma_chunked_left_lookup_i64": "ma.left_join_unique / ma_table_join_indexers",
    "ma_chunked_left_gather_i64": "ma.left_join_unique / ma_table_join",
    "ma_chunked_inner_gather_i32": "ma.join_unique / ma_table_join",
    "ma_chunked_inner_gather_i32_writable": "ma.join_unique / ma_table_join_writable",
    "ma_chunked_count_where_many": "none (see PreparedCountWhere.count_where)",
}
LAST_COMMIT_WITH_REMOVED_ABI = "5035ed0"


def require_symbols(lib, symbols, harness=None):
    """Exit with a clear message when a harness needs an entry point that ABI v1 removed.

    A symbol must be exported by the loaded library and declared by the loaded
    Python bindings; current bindings no longer declare the removed entry points.
    """
    missing = [name for name in symbols if not hasattr(lib, name) or not getattr(lib, name).argtypes]
    if missing:
        if harness is None:
            spec = getattr(sys.modules.get("__main__"), "__spec__", None)
            harness = spec.name if spec else Path(sys.argv[0]).name
        detail = "; ".join(f"{name} (ABI v1: {REMOVED_IN_ABI_V1.get(name, 'no replacement recorded')})"
                           for name in missing)
        raise SystemExit(
            f"{harness} needs native entry points that the loaded library or Python bindings do not provide: "
            f"{detail}. f578b4e removed them. Replay this experiment from a checkout of "
            f"{LAST_COMMIT_WITH_REMOVED_ABI} or earlier, with that checkout's Python package and library. "
            "To measure current code, run python -m bench.h2o_suite_pandas.")


def loaded_library(function):
    """Resolve the actual image exporting this C function in the running process."""
    info = DlInfo()
    dladdr = c.CDLL(None).dladdr
    dladdr.argtypes, dladdr.restype = [c.c_void_p, c.POINTER(DlInfo)], c.c_int
    if not dladdr(c.cast(function, c.c_void_p), c.byref(info)):
        raise RuntimeError("dladdr could not resolve the native symbol")
    return Path(info.dli_fname.decode()).resolve(strict=True)


def memory(context):
    info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
    context.check(context.lib.ma_context_memory_info(context.handle, c.byref(info)))
    return {key: getattr(info, key) for key in ("owned_bytes", "cached_bytes", "total_bytes", "peak_bytes")}


class GroupSum:
    def __init__(self, table, context, resources, execution):
        self.context, self.execution = context, execution
        self.dictionaries, arrays = {}, {}
        for name in ("id1", "id2", "v1"):
            chunks = table[name]
            if chunks.null_count:
                raise ValueError("this adapter requires the null-free H2O benchmark input")
            col = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
            if name != "v1":
                categories = col.dictionary_encode()
                self.dictionaries[name] = categories.dictionary
                col = categories.indices
            # Same int64 operands as the archived ma_chunked_group_sum_i64 replay.
            arrays[name] = col.cast(pa.int64())
        source = pa.table(arrays)
        self.snapshot_bytes = source.nbytes
        # One import into the selected context; every timed call reads the resident copy.
        self.resident = ma.table(source, context=context)
        resources.callback(self.resident._finalizer)  # release before the context closes
        self.packed_snapshot_bytes = 0

    def run(self, query):
        by = "id1" if query == "q1" else ["id1", "id2"]
        result = ma.group_aggregate(self.resident, by, {"v1": ("v1", "sum")}, execution=self.execution)
        keys = [by] if query == "q1" else by
        arrays = [pa.DictionaryArray.from_arrays(result[name].combine_chunks(), self.dictionaries[name])
                  for name in keys]
        return pa.table([*arrays, result["v1"]], names=[*keys, "v1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path, help="directory containing Polars references")
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--execution", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--queries", nargs="+", choices=("q1", "q2"), default=["q1", "q2"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    table = feather.read_table(args.input, columns=["id1", "id2", "v1"], memory_map=True)
    library = args.library.resolve(strict=True)
    lib = f.load(library)
    image = loaded_library(lib.ma_table_group_aggregate)
    if library != image:
        raise RuntimeError(f"requested {library}, but ma_table_group_aggregate is in {image}")
    ffi_path = Path(f.__file__).resolve()
    record = {
        "engine": f"metal-group-aggregate-i64-{args.execution}", "dataset": args.input.name, "input_rows": len(table),
        "python": platform.python_version(), "packages": {"pyarrow": pa.__version__, "numpy": np.__version__},
        "symbol": "ma_table_group_aggregate", "library": str(image), "library_sha256": sha256(image),
        "python_bindings": str(ffi_path),
        "bindings_checkout_commit": subprocess.check_output(
            ["git", "-C", str(ffi_path.parent), "rev-parse", "HEAD"], text=True).strip(),
        "benchmark_sha256": sha256(Path(__file__)),
        "results": {},
    }
    gpu = args.execution == "gpu"
    with ExitStack() as resources:
        context = Context(lib=lib, storage=f.METAL_STORAGE if gpu else f.CPU_STORAGE, memory_limit=96 << 30)
        resources.callback(context.close)
        record["adapter_setup_ms"], adapter = timed(lambda: GroupSum(table, context, resources, args.execution))
        record["resident_snapshot_bytes"] = adapter.snapshot_bytes
        record["context_memory_after_setup"] = memory(context)
        for query in args.queries:
            row, result = measure(lambda: adapter.run(query), args.repeat, context.counters if gpu else None)
            if gpu and any(counters["gpu_operations"] < 1 for counters in row["metal_counters_per_sample"]):
                raise RuntimeError("expected native GPU work in every grouped-sum sample")
            reference = args.scratch / f"{args.input.stem}-{query}-polars.feather"
            row["validation"] = verify(result, query, reference, False)
            row["median_ms"] = statistics.median(row["samples_ms"])
            row["timed_snapshot_bytes_per_call"] = adapter.packed_snapshot_bytes if query == "q2" else 0
            row["context_memory_after_query"] = memory(context)
            record["results"][query] = row
            args.out.parent.mkdir(parents=True, exist_ok=True)
            staging = args.out.with_suffix(".partial")
            staging.write_text(json.dumps(record, indent=2) + "\n")
            staging.replace(args.out)
            print(f"group-sum {query} {row['median_ms']:.2f} ms   {len(result):,} rows", flush=True)
            del result


if __name__ == "__main__":
    main()
