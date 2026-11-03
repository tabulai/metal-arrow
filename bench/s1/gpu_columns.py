"""S1 column, chunk and table GPU routes: forced GPU against the native CPU
route and PyArrow, through the Arrow C API.

    python3 bench/s1/gpu_columns.py [--sizes 1M,16M,64M] [--reps 20] [--out DIR]
        [--cases a,b] [--skip-baselines]

Inputs are PyArrow arrays imported (snapshotted) into one Metal-storage and
one CPU-storage context. Every case first checks that the GPU output equals the
native CPU output (values, nulls, chunk lengths and accounting; floats compared
by bits) and records whether PyArrow's result agrees, then times each route:
warm-ups, then at least --reps measured calls, reporting median and p95 wall
time. Native outputs are created inside the timed region and released outside
it, so the context buffer cache serves later calls. GPU command-buffer time
comes from the execution counters and supplements wall time. Cold first use
runs in a fresh process per case at the smallest size. AUTO still selects the
CPU: these numbers are inputs to future routing constants, not release claims.
"""
import argparse
import ctypes as c
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(os.environ.get("MA_S1_LIBRARY", ROOT / ".build/s1/libmetalarrow.dylib"))
CPU, GPU = 1, 2
CPU_STORAGE, METAL_STORAGE = 1, 2
DROP, EMIT_NULL = 0, 1
ASCENDING, DESCENDING = 0, 1
AT_END, AT_START = 0, 1
SIZES = {"1M": 1 << 20, "16M": 1 << 24, "64M": 1 << 26}


class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("storage_kind", c.c_uint32),
                ("flags", c.c_uint32), ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class ExecutionInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("gpu_operations", c.c_uint64),
                ("gpu_command_buffers", c.c_uint64), ("gpu_dispatches", c.c_uint64), ("gpu_time_ns", c.c_uint64),
                ("native_allocations", c.c_uint64), ("cached_reuses", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class ColumnInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("length", c.c_int64),
                ("null_count", c.c_int64), ("offset", c.c_int64), ("copied_bytes", c.c_uint64),
                ("owned_capacity_bytes", c.c_uint64), ("normalized_empty_arrays", c.c_uint64)]


class ChunkedInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("length", c.c_int64),
                ("num_chunks", c.c_int64)]


class TableInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("num_rows", c.c_int64),
                ("num_columns", c.c_int64), ("num_ranges", c.c_int64)]


class SortKey(c.Structure):
    _fields_ = [("column", c.c_int64), ("order", c.c_uint32), ("reserved", c.c_uint32)]


class ArrowSchema(c.Structure):
    pass


class ArrowArray(c.Structure):
    pass


ArrowSchema._fields_ = [("format", c.c_char_p), ("name", c.c_char_p), ("metadata", c.c_void_p), ("flags", c.c_int64),
                        ("n_children", c.c_int64), ("children", c.POINTER(c.POINTER(ArrowSchema))),
                        ("dictionary", c.POINTER(ArrowSchema)), ("release", c.c_void_p), ("private_data", c.c_void_p)]
ArrowArray._fields_ = [("length", c.c_int64), ("null_count", c.c_int64), ("offset", c.c_int64),
                       ("n_buffers", c.c_int64), ("n_children", c.c_int64), ("buffers", c.POINTER(c.c_void_p)),
                       ("children", c.POINTER(c.POINTER(ArrowArray))), ("dictionary", c.POINTER(ArrowArray)),
                       ("release", c.c_void_p), ("private_data", c.c_void_p)]


def release_export(value):
    if value.release:
        c.CFUNCTYPE(None, c.POINTER(type(value)))(value.release)(c.byref(value))


def load():
    lib = c.CDLL(str(LIBRARY))
    p, v = c.POINTER, c.c_void_p
    signatures = {
        "ma_context_create": [p(Options), p(v)],
        "ma_context_execution_info": [v, p(ExecutionInfo)],
        "ma_context_error_copy": [v, c.c_char_p, c.c_uint64],
        "ma_column_import": [v, p(ArrowArray), p(ArrowSchema), v, p(v)],
        "ma_column_export": [v, p(ArrowArray), p(ArrowSchema)],
        "ma_column_get_info": [v, p(ColumnInfo)],
        "ma_chunked_create": [v, p(ArrowSchema), p(v), c.c_int64, p(v)],
        "ma_chunked_get_info": [v, p(ChunkedInfo)],
        "ma_chunked_get_chunk": [v, c.c_int64, p(v)],
        "ma_table_create": [v, p(ArrowSchema), p(v), c.c_int64, c.c_int64, p(v)],
        "ma_table_get_info": [v, p(TableInfo)],
        "ma_table_get_column": [v, c.c_int64, p(v)],
        "ma_column_take": [v, v, v, c.c_int, p(v)],
        "ma_column_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_take": [v, v, v, c.c_int, p(v)],
        "ma_chunked_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_combine": [v, v, c.c_int, p(v)],
        "ma_table_take": [v, v, v, c.c_int, p(v)],
        "ma_table_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
        "ma_table_combine": [v, v, c.c_int, p(v)],
        "ma_column_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
        "ma_table_sort_indices": [v, v, p(SortKey), c.c_int64, c.c_uint32, c.c_int, p(v)],
        "ma_chunked_invert_permutation": [v, v, c.c_int, p(v)],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, c.c_int
    for name in ("ma_context_release", "ma_column_release", "ma_chunked_release", "ma_table_release"):
        function = getattr(lib, name)
        function.argtypes, function.restype = [v], None
    return lib


class Native:
    """One context, its imported inputs and typed handles ("column", "chunked", "table")."""

    def __init__(self, lib, storage):
        self.lib, self.inputs = lib, []
        options = Options(c.sizeof(Options), 1, storage, 0, 96 << 30, 0)
        handle = c.c_void_p()
        self.check(lib.ma_context_create(c.byref(options), c.byref(handle)))
        self.context = handle.value

    def check(self, status):
        if status:
            text = c.create_string_buffer(512)
            self.lib.ma_context_error_copy(self.context, text, len(text))
            raise RuntimeError(f"status {status}: {text.value.decode()}")

    def column(self, array, field=None):
        exported, schema = ArrowArray(), ArrowSchema()
        array._export_to_c(c.addressof(exported))
        (field or pa.field("", array.type))._export_to_c(c.addressof(schema))
        handle = c.c_void_p()
        try:
            self.check(self.lib.ma_column_import(self.context, c.byref(exported), c.byref(schema), None, c.byref(handle)))
        finally:
            release_export(exported)
            release_export(schema)
        self.inputs.append(("column", handle.value))
        return handle.value

    def chunked(self, chunked, field=None):
        field = field or pa.field("", chunked.type)
        chunks = [self.column(chunk, field) for chunk in chunked.chunks]
        schema = ArrowSchema()
        field._export_to_c(c.addressof(schema))
        handle = c.c_void_p()
        try:
            self.check(self.lib.ma_chunked_create(self.context, c.byref(schema), (c.c_void_p * len(chunks))(*chunks),
                                                  len(chunks), c.byref(handle)))
        finally:
            release_export(schema)
        self.inputs.append(("chunked", handle.value))
        return handle.value

    def table(self, table):
        columns = [self.chunked(column, field) for column, field in zip(table.columns, table.schema)]
        schema = ArrowSchema()
        table.schema._export_to_c(c.addressof(schema))
        handle = c.c_void_p()
        try:
            self.check(self.lib.ma_table_create(self.context, c.byref(schema), (c.c_void_p * len(columns))(*columns),
                                                len(columns), table.num_rows, c.byref(handle)))
        finally:
            release_export(schema)
        self.inputs.append(("table", handle.value))
        return handle.value

    def release(self, kind, handle):
        if handle:
            getattr(self.lib, f"ma_{kind}_release")(handle)

    def counters(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.check(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info

    # Results as PyArrow values plus native accounting, for the exactness check.
    def export_column(self, handle):
        array, schema = ArrowArray(), ArrowSchema()
        self.check(self.lib.ma_column_export(handle, c.byref(array), c.byref(schema)))
        try:
            field = pa.Field._import_from_c(c.addressof(schema))
            value = pa.Array._import_from_c(c.addressof(array), field.type)
        finally:
            release_export(array)
            release_export(schema)
        info = ColumnInfo(c.sizeof(ColumnInfo), 1)
        self.check(self.lib.ma_column_get_info(handle, c.byref(info)))
        accounting = (info.copied_bytes, info.owned_capacity_bytes, info.normalized_empty_arrays)
        return value, accounting

    def export_chunked(self, handle):
        info = ChunkedInfo(c.sizeof(ChunkedInfo), 1)
        self.check(self.lib.ma_chunked_get_info(handle, c.byref(info)))
        chunks = []
        for index in range(info.num_chunks):
            chunk = c.c_void_p()
            self.check(self.lib.ma_chunked_get_chunk(handle, index, c.byref(chunk)))
            try:
                chunks.append(self.export_column(chunk.value))
            finally:
                self.lib.ma_column_release(chunk.value)
        return chunks

    def export_table(self, handle):
        info = TableInfo(c.sizeof(TableInfo), 1)
        self.check(self.lib.ma_table_get_info(handle, c.byref(info)))
        columns = []
        for index in range(info.num_columns):
            column = c.c_void_p()
            self.check(self.lib.ma_table_get_column(handle, index, c.byref(column)))
            try:
                columns.append(self.export_chunked(column.value))
            finally:
                self.lib.ma_chunked_release(column.value)
        return columns

    def export(self, kind, handle):
        if kind == "column":
            return [[self.export_column(handle)]]
        if kind == "chunked":
            return [self.export_chunked(handle)]
        return self.export_table(handle)

    def close(self):
        for kind, handle in reversed(self.inputs):
            self.release(kind, handle)
        self.lib.ma_context_release(self.context)


def _cuts(rng, n, count):
    """count chunks with random interior boundaries (the same rows, new chunking)."""
    edges = np.sort(rng.integers(0, n + 1, count - 1))
    return list(zip([0, *edges], [*edges, n]))


def _chunked(array, rng, count):
    return pa.chunked_array([array.slice(start, stop - start) for start, stop in _cuts(rng, len(array), count)],
                            array.type)


def _mask(rng, n, valid):
    return ~(rng.random(n) < valid)


def make_inputs(n, seed=20261021):
    """The PyArrow inputs every case draws on (generated once per size)."""
    rng = np.random.default_rng(seed)
    integers = pa.array(rng.integers(-(1 << 62), 1 << 62, n, dtype=np.int64), mask=_mask(rng, n, 0.9))
    reals = rng.standard_normal(n)
    reals[rng.random(n) < 0.01] = np.nan
    reals[rng.random(n) < 0.01] = -0.0
    reals = pa.array(reals, mask=_mask(rng, n, 0.9))
    flags = pa.array(rng.random(n) < 0.5, mask=_mask(rng, n, 0.9))
    words = pa.array([f"k{value:04d}" for value in rng.permutation(1000)])
    codes = pa.DictionaryArray.from_arrays(pa.array(rng.integers(0, 1000, n, dtype=np.int32), mask=_mask(rng, n, 0.95)),
                                           words)
    groups = pa.array(rng.integers(0, 1000, n, dtype=np.int32))
    indices = pa.array(rng.integers(0, n, n, dtype=np.int64))
    selection = pa.array(rng.random(n) < 0.5, mask=_mask(rng, n, 0.98))
    permutation = pa.array(rng.permutation(n).astype(np.int64))
    table = pa.table({"i64": _chunked(integers, rng, 8), "f64": _chunked(reals, rng, 5),
                      "flag": _chunked(flags, rng, 3), "code": _chunked(codes, rng, 8)})
    return {"integers": integers, "reals": reals, "flags": flags, "codes": codes, "groups": groups,
            "indices": indices, "selection": selection, "permutation": permutation, "table": table,
            "chunked_reals": _chunked(reals, rng, 8), "chunked_flags": _chunked(flags, rng, 8),
            "chunked_codes": _chunked(codes, rng, 8), "chunked_indices": _chunked(indices, rng, 4),
            "chunked_selection": _chunked(selection, rng, 6), "chunked_permutation": _chunked(permutation, rng, 8),
            "sort_table": pa.table({"group": _chunked(groups, rng, 4), "f64": _chunked(reals, rng, 7)})}


# name: (output kind, native call factory, PyArrow baseline, description)
CASES = {
    "column_take_i64": "column take, int64 values (10% null), int64 indices",
    "chunked_take_f64": "chunked take, float64 values in 8 chunks, indices in 4 chunks",
    "column_filter_i64": "column filter, int64 values, 50% selection with 2% null, drop",
    "chunked_filter_bool": "chunked filter, Boolean values in 8 chunks, selection in 6 chunks, emit null",
    "chunked_combine_dictionary": "chunked combine, dictionary<int32, string> codes in 8 chunks",
    "table_take": "table take, 4 columns (int64, float64, Boolean, dictionary), indices in 4 chunks",
    "table_filter": "table filter, the same table, drop",
    "table_combine": "table combine, the same table",
    "column_sort_i64": "column sort_indices, int64 with nulls, ascending, nulls at end",
    "chunked_sort_f64_desc": "chunked sort_indices, float64 with NaN, -0 and nulls, descending, nulls at start",
    "chunked_sort_dictionary": "chunked sort_indices, dictionary<int32, string> (1000 entries) in 8 chunks",
    "table_sort_2key": "table sort_indices, int32 (1000 groups) ascending then float64 descending",
    "chunked_invert_i64": "chunked invert_permutation, int64 permutation in 8 chunks",
}


def native_call(native, name, inputs, execution):
    """Imports this case's inputs into native's context; returns (output kind, thunk)."""
    lib, context, check = native.lib, native.context, native.check

    def call(function, kind, *arguments):
        def run():
            out = c.c_void_p()
            check(function(context, *arguments, execution, c.byref(out)))
            return out.value
        return kind, run

    if name == "column_take_i64":
        return call(lib.ma_column_take, "column", native.column(inputs["integers"]), native.column(inputs["indices"]))
    if name == "chunked_take_f64":
        return call(lib.ma_chunked_take, "chunked", native.chunked(inputs["chunked_reals"]),
                    native.chunked(inputs["chunked_indices"]))
    if name == "column_filter_i64":
        return call(lib.ma_column_filter, "column", native.column(inputs["integers"]), native.column(inputs["selection"]),
                    DROP)
    if name == "chunked_filter_bool":
        return call(lib.ma_chunked_filter, "chunked", native.chunked(inputs["chunked_flags"]),
                    native.chunked(inputs["chunked_selection"]), EMIT_NULL)
    if name == "chunked_combine_dictionary":
        return call(lib.ma_chunked_combine, "column", native.chunked(inputs["chunked_codes"]))
    if name == "table_take":
        return call(lib.ma_table_take, "table", native.table(inputs["table"]), native.chunked(inputs["chunked_indices"]))
    if name == "table_filter":
        return call(lib.ma_table_filter, "table", native.table(inputs["table"]),
                    native.chunked(inputs["chunked_selection"]), DROP)
    if name == "table_combine":
        return call(lib.ma_table_combine, "table", native.table(inputs["table"]))
    if name == "column_sort_i64":
        return call(lib.ma_column_sort_indices, "column", native.column(inputs["integers"]), ASCENDING, AT_END)
    if name == "chunked_sort_f64_desc":
        return call(lib.ma_chunked_sort_indices, "column", native.chunked(inputs["chunked_reals"]), DESCENDING, AT_START)
    if name == "chunked_sort_dictionary":
        return call(lib.ma_chunked_sort_indices, "column", native.chunked(inputs["chunked_codes"]), ASCENDING, AT_END)
    if name == "table_sort_2key":
        keys = (SortKey * 2)(SortKey(0, ASCENDING, 0), SortKey(1, DESCENDING, 0))
        return call(lib.ma_table_sort_indices, "column", native.table(inputs["sort_table"]), keys, 2, AT_END)
    if name == "chunked_invert_i64":
        return call(lib.ma_chunked_invert_permutation, "column", native.chunked(inputs["chunked_permutation"]))
    raise ValueError(name)


def baseline(name, inputs):
    """PyArrow's route for the same work; None where PyArrow 20 has none."""
    if name == "column_take_i64":
        return lambda: pc.take(inputs["integers"], inputs["indices"])
    if name == "chunked_take_f64":
        return lambda: pc.take(inputs["chunked_reals"], inputs["chunked_indices"])
    if name == "column_filter_i64":
        return lambda: pc.filter(inputs["integers"], inputs["selection"], null_selection_behavior="drop")
    if name == "chunked_filter_bool":
        return lambda: pc.filter(inputs["chunked_flags"], inputs["chunked_selection"], null_selection_behavior="emit_null")
    if name == "chunked_combine_dictionary":
        return lambda: inputs["chunked_codes"].combine_chunks()
    if name == "table_take":
        return lambda: inputs["table"].take(inputs["chunked_indices"])
    if name == "table_filter":
        return lambda: inputs["table"].filter(inputs["chunked_selection"], null_selection_behavior="drop")
    if name == "table_combine":
        return lambda: inputs["table"].combine_chunks()
    if name == "column_sort_i64":
        return lambda: pc.array_sort_indices(inputs["integers"], order="ascending", null_placement="at_end")
    if name == "chunked_sort_f64_desc":
        return lambda: pc.sort_indices(inputs["chunked_reals"], sort_keys=[("", "descending")], null_placement="at_start")
    if name == "chunked_sort_dictionary":
        return None  # PyArrow 20: sort_indices is not implemented for dictionary chunked arrays
    if name == "table_sort_2key":
        return lambda: pc.sort_indices(inputs["sort_table"], sort_keys=[("group", "ascending"), ("f64", "descending")],
                                       null_placement="at_end")
    if name == "chunked_invert_i64":
        return lambda: pc.inverse_permutation(inputs["chunked_permutation"])
    raise ValueError(name)


def canonical(value):
    """Arrays compared by bits: floats as same-width integers (NaN payloads and -0 included)."""
    if pa.types.is_floating(value.type):
        return value.view({16: pa.int16(), 32: pa.int32(), 64: pa.int64()}[value.type.bit_width])
    return value


def same(columns_a, columns_b, capacity=True):
    """Equal native results: per column, per chunk values, nulls, lengths and accounting.
    Capacities include storage padding (Metal rounds to pages), so they compare
    only within one storage kind."""
    if len(columns_a) != len(columns_b):
        return False
    for chunks_a, chunks_b in zip(columns_a, columns_b):
        if [len(array) for array, _ in chunks_a] != [len(array) for array, _ in chunks_b]:
            return False
        for (array_a, accounting_a), (array_b, accounting_b) in zip(chunks_a, chunks_b):
            if not capacity:
                accounting_a, accounting_b = accounting_a[::2], accounting_b[::2]
            if accounting_a != accounting_b or array_a.null_count != array_b.null_count:
                return False
            if not canonical(array_a).equals(canonical(array_b)):
                return False
    return True


def agrees_with_pyarrow(columns, expected):
    """Logical agreement after combining chunks (PyArrow chunks its outputs differently)."""
    if isinstance(expected, pa.Table):
        expected = expected.columns
    elif isinstance(expected, (pa.Array, pa.ChunkedArray)):
        expected = [expected]
    for chunks, reference in zip(columns, expected, strict=True):
        ours = pa.chunked_array([array for array, _ in chunks], reference.type).combine_chunks()
        if isinstance(reference, pa.ChunkedArray):
            reference = reference.combine_chunks()
        if not canonical(ours).equals(canonical(reference)):
            return False
    return True


def summary(samples_ns):
    ordered = sorted(samples_ns)
    p95 = ordered[min(len(ordered) - 1, max(0, int(np.ceil(0.95 * len(ordered))) - 1))]
    return {"median_ms": statistics.median(ordered) / 1e6, "p95_ms": p95 / 1e6, "min_ms": ordered[0] / 1e6,
            "reps": len(ordered), "samples_ms": [value / 1e6 for value in samples_ns]}


def time_native(native, kind, run, warmups, reps):
    for _ in range(warmups):
        native.release(kind, run())
    before = native.counters()
    samples = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        output = run()
        samples.append(time.perf_counter_ns() - start)
        native.release(kind, output)
    after = native.counters()
    result = summary(samples)
    result["native_allocations_per_call"] = (after.native_allocations - before.native_allocations) / reps
    result["cached_reuses_per_call"] = (after.cached_reuses - before.cached_reuses) / reps
    calls = after.gpu_operations - before.gpu_operations
    if calls:
        result["gpu_ms_per_call"] = (after.gpu_time_ns - before.gpu_time_ns) / calls / 1e6
        result["command_buffers_per_call"] = (after.gpu_command_buffers - before.gpu_command_buffers) / calls
        result["dispatches_per_call"] = (after.gpu_dispatches - before.gpu_dispatches) / calls
    return result


def time_baseline(function, warmups, reps):
    for _ in range(warmups):
        function()
    samples = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        function()
        samples.append(time.perf_counter_ns() - start)
    return summary(samples)


def measure(lib, name, size_label, inputs, reps, warmups, skip_baselines):
    metal, host = Native(lib, METAL_STORAGE), Native(lib, CPU_STORAGE)
    try:
        routes = {"gpu (metal storage)": (metal, *native_call(metal, name, inputs, GPU)),
                  "native cpu (metal storage)": (metal, *native_call(metal, name, inputs, CPU)),
                  "native cpu (cpu storage)": (host, *native_call(host, name, inputs, CPU))}
        # Exactness first: every native route returns the same result.
        results = {}
        for label, (native, kind, run) in routes.items():
            output = run()
            try:
                results[label] = native.export(kind, output)
            finally:
                native.release(kind, output)
        reference = results["native cpu (metal storage)"]
        for label, result in results.items():
            if not same(result, reference, capacity=label.endswith("(metal storage)")):
                raise AssertionError(f"{name} {size_label}: {label} differs from the native CPU route")
        function = None if skip_baselines else baseline(name, inputs)
        record = {"case": name, "size": size_label, "rows": len(inputs["indices"]), "description": CASES[name],
                  "output_chunks": [len(chunks) for chunks in reference],
                  "output_rows": sum(len(array) for array, _ in reference[0]), "routes": {}}
        if function is not None:
            record["pyarrow_agrees"] = agrees_with_pyarrow(reference, function())
        for label, (native, kind, run) in routes.items():
            record["routes"][label] = time_native(native, kind, run, warmups, reps)
            print(f"  {name:27} {size_label:>4} {label:28} median {record['routes'][label]['median_ms']:9.3f} ms",
                  flush=True)
        if function is not None:
            record["routes"]["pyarrow"] = time_baseline(function, 1, reps)
            print(f"  {name:27} {size_label:>4} {'pyarrow':28} median {record['routes']['pyarrow']['median_ms']:9.3f} ms",
                  flush=True)
        return record
    finally:
        metal.close()
        host.close()


def cold(name, n):
    """First and second forced-GPU calls in this fresh process."""
    inputs = make_inputs(n, seed=7)
    lib = load()
    native = Native(lib, METAL_STORAGE)
    kind, run = native_call(native, name, inputs, GPU)
    samples = []
    for _ in range(2):
        start = time.perf_counter_ns()
        output = run()
        samples.append(time.perf_counter_ns() - start)
        native.release(kind, output)
    native.close()
    return {"first_ms": samples[0] / 1e6, "second_ms": samples[1] / 1e6}


def source_hashes():
    paths = [ROOT / "CMakeLists.txt", ROOT / "cmake/EmbedMetallib.cmake", Path(__file__).resolve()]
    for directory in ("include", "src"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file())
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    return {"files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def environment():
    text = lambda command: subprocess.check_output(command, text=True).strip()  # noqa: E731
    gpu = [line.strip() for line in text(["system_profiler", "SPDisplaysDataType"]).splitlines()
           if line.strip().startswith(("Chipset Model", "Total Number of Cores", "Metal Support"))]
    return {"python": sys.version.split()[0], "platform": platform.platform(), "os": text(["sw_vers", "-productVersion"]),
            "hardware": text(["sysctl", "-n", "machdep.cpu.brand_string"]), "gpu": gpu,
            "physical_memory_bytes": int(text(["sysctl", "-n", "hw.memsize"])),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pyarrow")},
            "library": str(LIBRARY), "library_sha256": hashlib.sha256(LIBRARY.read_bytes()).hexdigest()}


def markdown(report):
    lines = [f"# S1 GPU column routes: {report['environment']['hardware']}", "",
             f"Measured {report['created_at'][:10]} with `bench/s1/gpu_columns.py`; source digest "
             f"`{report['source']['sha256'][:16]}`, library `{report['environment']['library_sha256'][:16]}`. "
             f"Library-default buffer cache. Medians of {report['reps']} warm calls after {report['warmups']} "
             "warm-ups (PyArrow: 1 warm-up)"
             + ("; PyArrow baselines skipped" if report["options"]["skip_baselines"] else "")
             + ". Before timing, every GPU result equalled the native CPU result (values and nulls, floats by "
             "bits, chunk lengths and accounting; capacities within one storage kind). AUTO still selects the CPU; this is routing input, not a "
             "release claim.", "",
             "| Case | Rows | GPU median (p95) ms | GPU busy ms | Buffers new/reused | Native CPU, Metal storage | "
             "Native CPU, CPU storage | PyArrow | CPU/GPU | PyArrow agrees |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for record in report["cases"]:
        routes = record["routes"]
        gpu, cpu = routes["gpu (metal storage)"], routes["native cpu (cpu storage)"]
        cell = lambda value: "n/a" if value is None else f"{value['median_ms']:.2f}"  # noqa: E731
        agrees = {True: "yes", False: "no"}.get(record.get("pyarrow_agrees"), "n/a")
        lines.append(f"| {record['case']} | {record['size']} | {gpu['median_ms']:.2f} ({gpu['p95_ms']:.2f}) | "
                     f"{gpu.get('gpu_ms_per_call', 0):.2f} | {gpu['native_allocations_per_call']:.1f}/"
                     f"{gpu['cached_reuses_per_call']:.1f} | {cell(routes['native cpu (metal storage)'])} | "
                     f"{cell(cpu)} | {cell(routes.get('pyarrow'))} | {cpu['median_ms'] / gpu['median_ms']:.2f}x | "
                     f"{agrees} |")
    lines += ["", "## Cases", ""]
    lines += [f"- `{name}`: {description}." for name, description in CASES.items()
              if any(record["case"] == name for record in report["cases"])]
    lines += ["", "## Cold first use (fresh process, smallest size)", "", "| Case | First call ms | Second call ms |",
              "|---|---|---|"]
    for name, sample in report["cold"].items():
        lines.append(f"| {name} | {sample['first_ms']:.2f} | {sample['second_ms']:.2f} |")
    lines += ["", "CPU/GPU is the native CPU route on CPU storage over the GPU route, by median wall time. The "
              "native CPU routes are single-threaded references; PyArrow uses its default thread pool where its "
              "kernels are parallel. PyArrow chunks its outputs differently, so agreement is checked after "
              "combining chunks. PyArrow 20 has no sort_indices for dictionary chunked arrays. Polars, the plan's "
              "binding CPU baseline, is not measured here.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="1M,16M,64M")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--cold", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.cold:
        name, size = arguments.cold.split(":")
        print(json.dumps(cold(name, SIZES[size])))
        return
    if arguments.reps < 20:
        print("note: fewer than 20 measured calls is a smoke run, not a measurement", flush=True)
    sizes = arguments.sizes.split(",")
    names = arguments.cases.split(",")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "reps": arguments.reps,
              "warmups": arguments.warmups, "options": {"skip_baselines": arguments.skip_baselines},
              "environment": environment(), "source": source_hashes(), "cases": [], "cold": {}}
    for name in names:
        output = subprocess.check_output([sys.executable, "-B", __file__, "--cold", f"{name}:{sizes[0]}"], text=True)
        report["cold"][name] = json.loads(output.strip().splitlines()[-1])
        print(f"  {name:27} cold first call {report['cold'][name]['first_ms']:.2f} ms", flush=True)
    lib = load()
    for size in sizes:
        inputs = make_inputs(SIZES[size])
        for name in names:
            report["cases"].append(measure(lib, name, size, inputs, arguments.reps, arguments.warmups,
                                           arguments.skip_baselines))
        del inputs
    order = {name: index for index, name in enumerate(names)}
    report["cases"].sort(key=lambda record: (order[record["case"]], SIZES[record["size"]]))
    report["source_after"] = source_hashes()["sha256"]
    if report["source_after"] != report["source"]["sha256"]:
        raise SystemExit("source changed during measurement")
    if arguments.out:
        arguments.out.mkdir(parents=True, exist_ok=True)
        (arguments.out / "gpu-columns.json").write_text(json.dumps(report, indent=2) + "\n")
        (arguments.out / "gpu-columns.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
