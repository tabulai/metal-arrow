"""Run H2O Q1 and Q2 with main's ma_chunked_group_sum_i64 on resident inputs.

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


def loaded_library(function):
    """Resolve the actual image exporting this C function in the running process."""
    info = DlInfo()
    dladdr = c.CDLL(None).dladdr
    dladdr.argtypes, dladdr.restype = [c.c_void_p, c.POINTER(DlInfo)], c.c_int
    if not dladdr(c.cast(function, c.c_void_p), c.byref(info)):
        raise RuntimeError("dladdr could not resolve the grouped-sum symbol")
    return Path(info.dli_fname.decode()).resolve(strict=True)


def memory(context):
    info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
    context.check(context.lib.ma_context_memory_info(context.handle, c.byref(info)))
    return {key: getattr(info, key) for key in ("owned_bytes", "cached_bytes", "total_bytes", "peak_bytes")}


class GroupSum:
    def __init__(self, table, context, resources, mode):
        self.context, self.mode = context, mode
        self.handles, self.dictionaries, self.codes = {}, {}, {}
        self.snapshot_bytes = 0
        self.packed_snapshot_bytes = 0
        for name in ("id1", "id2", "v1"):
            chunks = table[name]
            if chunks.null_count:
                raise ValueError("this adapter requires the null-free H2O benchmark input")
            col = chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()
            if name != "v1":
                categories = col.dictionary_encode()
                self.dictionaries[name] = categories.dictionary
                col = categories.indices
            # The grouped-sum ABI accepts only plain int64, including the keys.
            handle, copied = context.import_chunked(pa.chunked_array([col.cast(pa.int64())]))
            resources.callback(context.release, "chunked", handle)
            self.snapshot_bytes += copied
            self.handles[name] = handle
            if name != "v1":
                # An immutable zero-copy host view of the SAME native input. Only the
                # one-column codes are resident. The combined Q2 key is rebuilt below.
                self.codes[name] = context.export_chunked(handle).chunk(0).to_numpy(zero_copy_only=True)

    def group(self, key_handle):
        opts = f.GroupSumOptions(c.sizeof(f.GroupSumOptions), f.ARROW_ABI_VERSION, f.OVERFLOW_CHECKED, 0)
        keys, sums = c.c_void_p(), c.c_void_p()
        self.context.check(self.context.lib.ma_chunked_group_sum_i64(
            self.context.handle, key_handle, self.handles["v1"], c.byref(opts), self.mode,
            c.byref(keys), c.byref(sums)))
        try:
            return self.context.export_column(keys.value), self.context.export_column(sums.value)
        finally:
            self.context.release("column", keys.value)
            self.context.release("column", sums.value)

    def run(self, query):
        if query == "q1":
            keys, sums = self.group(self.handles["id1"])
            return pa.table({"id1": pa.DictionaryArray.from_arrays(keys, self.dictionaries["id1"]), "v1": sums})

        # The dictionary cardinalities bound both input codes. Compute in signed
        # int64 only after checking the largest possible packed value in Python.
        stride = max(1, len(self.dictionaries["id2"]))
        if len(self.dictionaries["id1"]) * stride - 1 > np.iinfo(np.int64).max:
            raise OverflowError("composite category codes exceed the int64 grouped-sum key")
        packed = np.multiply(self.codes["id1"], stride)
        np.add(packed, self.codes["id2"], out=packed)
        handle, self.packed_snapshot_bytes = self.context.import_chunked(pa.chunked_array([pa.array(packed)]))
        del packed
        try:
            keys, sums = self.group(handle)
        finally:
            self.context.release("chunked", handle)
        first, second = np.divmod(keys.to_numpy(zero_copy_only=True), stride)
        return pa.table({"id1": pa.DictionaryArray.from_arrays(first, self.dictionaries["id1"]),
                         "id2": pa.DictionaryArray.from_arrays(second, self.dictionaries["id2"]), "v1": sums})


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
    image = loaded_library(lib.ma_chunked_group_sum_i64)
    if library != image:
        raise RuntimeError(f"requested {library}, but grouped-sum symbol is in {image}")
    ffi_path = Path(f.__file__).resolve()
    record = {
        "engine": f"metal-group-sum-i64-{args.execution}", "dataset": args.input.name, "input_rows": len(table),
        "python": platform.python_version(), "packages": {"pyarrow": pa.__version__, "numpy": np.__version__},
        "symbol": "ma_chunked_group_sum_i64", "library": str(image), "library_sha256": sha256(image),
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
        record["adapter_setup_ms"], adapter = timed(lambda: GroupSum(table, context, resources, f.GPU if gpu else f.CPU))
        record["resident_snapshot_bytes"] = adapter.snapshot_bytes
        record["context_memory_after_setup"] = memory(context)
        for query in args.queries:
            row, result = measure(lambda: adapter.run(query), args.repeat, context.counters if gpu else None)
            if gpu and any(counters["gpu_operations"] != 1 for counters in row["metal_counters_per_sample"]):
                raise RuntimeError("expected exactly one native GPU grouped sum per sample")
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
