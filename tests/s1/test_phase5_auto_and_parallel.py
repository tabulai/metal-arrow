"""Phase 5 verification tests: multi-core GCD/NEON CPU engine parity and the MA_EXECUTION_AUTO policy.

The AUTO policy uses fixed row thresholds, not per-chip calibration; see
docs/s1/gpu-execution.md, "AUTO routing".
"""

import contextlib
import ctypes as c
import math
import os
from pathlib import Path
import struct
import sys
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import metal_arrow as ma  # noqa: E402
from metal_arrow import _context as _context_mod, _ffi as f, _residency, primitives, relational  # noqa: E402
from metal_arrow._context import Context, NativeError  # noqa: E402


def _default_poison_flag():
    return f.POISON_UNWRITTEN if os.environ.get("MA_S1_POISON") == "1" else 0


class _ScopedContext(Context):
    """Isolated native context supporting explicit storage, memory_limit and MA_CONTEXT_POISON_UNWRITTEN."""

    def __init__(self, *, storage=None, memory_limit=None, poison=False):
        self.lib = f.load()
        self.lock = _context_mod.threading.RLock()
        self.pid = os.getpid()
        self.handle = None
        limit = memory_limit or _context_mod._default_memory_limit()
        flags = f.POISON_UNWRITTEN if poison else _default_poison_flag()
        if storage is not None:
            kinds = [storage]
        elif os.environ.get("MA_S1_ARROW_STORAGE") == "cpu":
            kinds = [f.CPU_STORAGE]
        elif os.environ.get("MA_S1_ARROW_STORAGE") == "metal":
            kinds = [f.METAL_STORAGE, f.CPU_STORAGE]
        else:
            kinds = [f.METAL_STORAGE, f.CPU_STORAGE]

        for kind in kinds:
            if storage is None and kind == f.METAL_STORAGE and not self._metal_allocates(limit):
                continue
            opts = f.Options(c.sizeof(f.Options), f.RUNTIME_ABI_VERSION, kind, flags, limit, 0)
            handle = c.c_void_p()
            if self.lib.ma_context_create(c.byref(opts), c.byref(handle)) == 0:
                self.handle, self.storage = handle.value, kind
                break
        if self.handle is None:
            raise NativeError(-1, "ma_context_create failed")
        self.metal = self.storage == f.METAL_STORAGE

    def memory_info(self):
        info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
        self.check(self.lib.ma_context_memory_info(self.handle, c.byref(info)))
        return info

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextlib.contextmanager
def _override_global_context(ctx):
    prev = _context_mod._context
    _context_mod._context = ctx
    try:
        yield ctx
    finally:
        _residency.clear()
        _context_mod._context = prev


def _partition_array(arr, lengths):
    assert sum(lengths) == len(arr)
    chunks = []
    pos = 0
    for ln in lengths:
        chunks.append(arr.slice(pos, ln))
        pos += ln
    return pa.chunked_array(chunks, type=arr.type)


def _float_bits(arr):
    """Return (valid_bool_array, raw_uint_bits_array) for a combined float32/float64 pa.Array."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    assert arr.offset == 0
    n = len(arr)
    valid = np.ones(n, dtype=bool)
    if arr.null_count > 0 and arr.buffers()[0] is not None:
        raw_bm = np.frombuffer(arr.buffers()[0], dtype=np.uint8)
        valid = np.unpackbits(raw_bm, count=n, bitorder="little").astype(bool)
    uint_dt = np.uint32 if arr.type == pa.float32() else np.uint64
    if n == 0 or arr.buffers()[1] is None:
        return valid, np.zeros(n, dtype=uint_dt)
    raw_vals = np.frombuffer(arr.buffers()[1], dtype=uint_dt, count=n).copy()
    return valid, raw_vals


def _assert_arrays_equal_strict(tc, actual, expected, msg=""):
    act = actual.combine_chunks() if isinstance(actual, pa.ChunkedArray) else actual
    exp = expected.combine_chunks() if isinstance(expected, pa.ChunkedArray) else expected
    tc.assertEqual(act.type, exp.type, msg)
    tc.assertEqual(len(act), len(exp), msg)
    tc.assertEqual(act.null_count, exp.null_count, msg)
    if pa.types.is_floating(act.type):
        av, ab = _float_bits(act)
        ev, eb = _float_bits(exp)
        np.testing.assert_array_equal(av, ev, err_msg=msg)
        # Canonicalize quiet NaNs if expected came from PyArrow/NumPy, or compare valid bits directly.
        if act.type == pa.float64():
            a_nan = av & ((ab & 0x7FF0000000000000) == 0x7FF0000000000000) & ((ab & 0x000FFFFFFFFFFFFF) != 0)
            e_nan = ev & ((eb & 0x7FF0000000000000) == 0x7FF0000000000000) & ((eb & 0x000FFFFFFFFFFFFF) != 0)
        else:
            a_nan = av & ((ab & 0x7F800000) == 0x7F800000) & ((ab & 0x007FFFFF) != 0)
            e_nan = ev & ((eb & 0x7F800000) == 0x7F800000) & ((eb & 0x007FFFFF) != 0)
        np.testing.assert_array_equal(a_nan, e_nan, err_msg=msg)
        mask = av & ~a_nan
        np.testing.assert_array_equal(ab[mask], eb[mask], err_msg=msg)
    else:
        tc.assertTrue(act.equals(exp), f"Array mismatch ({msg}): {act[:10]} != {exp[:10]}")


def _assert_tables_equal_strict(tc, actual, expected, *, bit_exact_floats=False, msg=""):
    tc.assertEqual(actual.column_names, expected.column_names, msg)
    tc.assertEqual(actual.num_rows, expected.num_rows, msg)
    for name in actual.column_names:
        ac = actual[name].combine_chunks()
        ec = expected[name].combine_chunks()
        tc.assertEqual(ac.type, ec.type, f"{msg} col={name}")
        tc.assertEqual(ac.null_count, ec.null_count, f"{msg} col={name}")
        if bit_exact_floats and pa.types.is_floating(ac.type):
            av, ab = _float_bits(ac)
            ev, eb = _float_bits(ec)
            np.testing.assert_array_equal(av, ev, err_msg=f"{msg} col={name} validity")
            np.testing.assert_array_equal(ab[av], eb[ev], err_msg=f"{msg} col={name} bits")
        else:
            _assert_arrays_equal_strict(tc, ac, ec, msg=f"{msg} col={name}")


class _DescBytes:
    """Reverses bytewise comparison order for descending UTF-8 / binary sort keys."""

    __slots__ = ("b",)

    def __init__(self, b):
        self.b = b

    def __lt__(self, other):
        return self.b > other.b

    def __eq__(self, other):
        return self.b == other.b


def _pinned_sort_key_fn(columns_py, orders, nulls_first):
    """Build a row->tuple key function implementing metal-arrow's pinned comparator:
    - NaN sits between valid non-NaN values and nulls regardless of sort direction.
    - -0.0 and +0.0 compare equal; ties break by ascending input row.
    """
    val_cls = 2 if nulls_first else 0
    nan_cls = 1
    nul_cls = 0 if nulls_first else 2

    col_specs = []
    for col_vals, asc in zip(columns_py, orders):
        sample = next((x for x in col_vals if x is not None), None)
        is_str = isinstance(sample, (str, bytes))
        is_flt = isinstance(sample, float)
        col_specs.append((col_vals, asc, is_str, is_flt))

    def key_for_row(r):
        parts = []
        for col_vals, asc, is_str, is_flt in col_specs:
            v = col_vals[r]
            if v is None:
                parts.append((nul_cls, 0))
            elif is_flt and math.isnan(v):
                parts.append((nan_cls, 0))
            elif is_str:
                raw = v.encode("utf-8") if isinstance(v, str) else v
                parts.append((val_cls, raw if asc else _DescBytes(raw)))
            elif is_flt:
                nv = 0.0 if v == 0.0 else v
                parts.append((val_cls, nv if asc else -nv))
            else:
                iv = int(v)
                parts.append((val_cls, iv if asc else -iv))
        parts.append(r)
        return tuple(parts)

    return key_for_row


def _c_import_table(ctx, stack, pa_tbl, *, preserve_nullable=False):
    handles = []
    for i, field in enumerate(pa_tbl.schema):
        col = pa_tbl.column(i)
        if preserve_nullable and not field.nullable:
            target_field = pa.field("", col.type, nullable=False)
            ch_handles = []
            try:
                for ch in col.chunks:
                    h, _ = ctx.import_array(ch, target_field)
                    ch_handles.append(h)
                sc = f.ArrowSchema()
                target_field._export_to_c(c.addressof(sc))
                out = c.c_void_p()
                try:
                    ctx.check(
                        ctx.lib.ma_chunked_create(
                            ctx.handle,
                            c.byref(sc),
                            (c.c_void_p * max(len(ch_handles), 1))(*ch_handles),
                            len(ch_handles),
                            c.byref(out),
                        )
                    )
                finally:
                    f.release_export(sc)
            finally:
                for h in ch_handles:
                    ctx.release("column", h)
            stack.callback(ctx.release, "chunked", out.value)
            handles.append(out.value)
        else:
            h, _ = ctx.import_chunked(col)
            stack.callback(ctx.release, "chunked", h)
            handles.append(h)
    tbl = ctx.table_create(handles, pa_tbl.num_rows)
    stack.callback(ctx.release, "table", tbl)
    return tbl


def _c_export_table(ctx, tbl_handle, schema):
    cols = []
    for i, field in enumerate(schema):
        ch = c.c_void_p()
        ctx.check(ctx.lib.ma_table_get_column(tbl_handle, i, c.byref(ch)))
        try:
            cols.append(ctx.export_chunked(ch.value, field.type))
        finally:
            ctx.release("chunked", ch.value)
    return pa.Table.from_arrays(cols, schema=schema)


class ParallelCpuEngineParityTests(unittest.TestCase):
    """End-to-end verification of the parallel multi-core GCD/NEON CPU engine across 50k-80k multi-chunk tables."""

    def setUp(self):
        self._ctx_cm = _ScopedContext(poison=(os.environ.get("MA_S1_POISON") == "1"))
        self.ctx = self._ctx_cm.__enter__()
        self._override_cm = _override_global_context(self.ctx)
        self._override_cm.__enter__()

    def tearDown(self):
        self._override_cm.__exit__(None, None, None)
        self._ctx_cm.__exit__(None, None, None)

    def test_selection_and_predicates_wide_multichunk_80k(self):
        n = 80_000
        rng = np.random.default_rng(501)
        part_a = [13, 0, 257, 4099, 32771, 19860, 23000]
        part_b = [257, 32771, 13, 15000, 4099, 27860]

        def mk_null_mask(p=0.09):
            return rng.random(n) < p

        i8 = pa.array(rng.integers(-120, 120, size=n, dtype=np.int8), mask=mk_null_mask())
        i16 = pa.array(rng.integers(-30000, 30000, size=n, dtype=np.int16), mask=mk_null_mask())
        i32 = pa.array(rng.integers(-100_000, 100_000, size=n, dtype=np.int32), mask=mk_null_mask())
        i64 = pa.array(rng.integers(-10**12, 10**12, size=n, dtype=np.int64), mask=mk_null_mask())

        f32_np = rng.standard_normal(n).astype(np.float32)
        f32_np[rng.random(n) < 0.03] = np.nan
        f32_np[rng.random(n) < 0.03] = -0.0
        f32 = pa.array(f32_np, mask=mk_null_mask(), from_pandas=False)

        f64_np = rng.standard_normal(n) * 1e4
        f64_np[rng.random(n) < 0.03] = np.nan
        f64_np[rng.random(n) < 0.03] = -0.0
        f64 = pa.array(f64_np, mask=mk_null_mask(), from_pandas=False)

        vocab = np.array(["", "a", "alpha_beta_gamma", "λ-utf8-🚀", "zz_tail_9999"], dtype=object)
        s_utf8 = pa.array(vocab[rng.integers(0, len(vocab), size=n)], type=pa.string(), mask=mk_null_mask())

        # Variable-length nested list<int32>
        lengths = rng.integers(0, 4, size=n, dtype=np.int32)
        offsets = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(lengths, out=offsets[1:])
        total_child = int(offsets[-1])
        child_vals = pa.array(
            rng.integers(-500, 500, size=total_child, dtype=np.int32),
            mask=(rng.random(total_child) < 0.1),
        )
        list_null_mask = mk_null_mask()
        lst_i32 = pa.ListArray.from_arrays(pa.array(offsets), child_vals, mask=pa.array(list_null_mask))

        tbl = pa.table(
            {
                "c_i8": _partition_array(i8, part_a),
                "c_i16": _partition_array(i16, part_b),
                "c_i32": _partition_array(i32, part_a),
                "c_i64": _partition_array(i64, part_b),
                "c_f32": _partition_array(f32, part_a),
                "c_f64": _partition_array(f64, part_b),
                "c_utf8": _partition_array(s_utf8, part_a),
                "c_list": _partition_array(lst_i32, part_b),
            }
        )

        # Boolean selection mask with unaligned chunking and nulls
        mask_vals = rng.random(n) < 0.45
        mask_nulls = rng.random(n) < 0.12
        mask_arr = pa.array(mask_vals, mask=mask_nulls)
        mask_chunked = _partition_array(mask_arr, [500, 32768, 0, 14732, 32000])

        # Reference indices for drop and emit_null (universal across all nested types)
        drop_idx = pa.array(np.flatnonzero(mask_vals & ~mask_nulls), type=pa.int64())
        emit_keep = mask_vals | mask_nulls
        emit_pos = np.flatnonzero(emit_keep)
        emit_idx = pa.array(emit_pos, mask=mask_nulls[emit_pos], type=pa.int64())

        exp_drop_tbl = pc.take(tbl, drop_idx)
        exp_emit_tbl = pc.take(tbl, emit_idx)

        # 1. Column-level ma.filter (drop & emit_null) across all 8 columns
        for name in tbl.column_names:
            got_drop = ma.filter(tbl[name], mask_chunked, null_selection="drop", execution="cpu")
            _assert_arrays_equal_strict(self, got_drop, exp_drop_tbl[name], msg=f"filter drop {name}")
            got_emit = ma.filter(tbl[name], mask_chunked, null_selection="emit_null", execution="cpu")
            _assert_arrays_equal_strict(self, got_emit, exp_emit_tbl[name], msg=f"filter emit_null {name}")

        # 2. Table-level ma_table_filter (DROP & EMIT_NULL) + ma_chunked_filter_count
        with contextlib.ExitStack() as stack:
            ntbl = _c_import_table(self.ctx, stack, tbl)
            nmask, _ = self.ctx.import_chunked(mask_chunked)
            stack.callback(self.ctx.release, "chunked", nmask)

            cnt_out = c.c_uint64(0)
            self.ctx.check(self.ctx.lib.ma_chunked_filter_count(self.ctx.handle, nmask, f.CPU, c.byref(cnt_out)))
            self.assertEqual(int(cnt_out.value), len(drop_idx))

            for mode, exp_t in ((f.DROP, exp_drop_tbl), (f.EMIT_NULL, exp_emit_tbl)):
                out_h = c.c_void_p()
                self.ctx.check(
                    self.ctx.lib.ma_table_filter(self.ctx.handle, ntbl, nmask, mode, f.CPU, c.byref(out_h))
                )
                stack.callback(self.ctx.release, "table", out_h.value)
                got_t = _c_export_table(self.ctx, out_h.value, tbl.schema)
                _assert_tables_equal_strict(self, got_t, exp_t, bit_exact_floats=True, msg=f"table_filter mode={mode}")

            # 3. Take (ma.take & ma_table_take) with 55,000 multi-chunk nullable indices
            m = 55_000
            take_raw = rng.integers(0, n, size=m, dtype=np.int64)
            take_null = rng.random(m) < 0.08
            take_arr = pa.array(take_raw, mask=take_null, type=pa.int64())
            take_chunked = _partition_array(take_arr, [0, 4099, 32771, 18130])
            exp_taken = pc.take(tbl, take_arr)

            for name in tbl.column_names:
                got_col = ma.take(tbl[name], take_chunked, execution="cpu")
                _assert_arrays_equal_strict(self, got_col, exp_taken[name], msg=f"take {name}")

            ntake, _ = self.ctx.import_chunked(take_chunked)
            stack.callback(self.ctx.release, "chunked", ntake)
            out_take = c.c_void_p()
            self.ctx.check(self.ctx.lib.ma_table_take(self.ctx.handle, ntbl, ntake, f.CPU, c.byref(out_take)))
            stack.callback(self.ctx.release, "table", out_take.value)
            got_taken_tbl = _c_export_table(self.ctx, out_take.value, tbl.schema)
            _assert_tables_equal_strict(self, got_taken_tbl, exp_taken, bit_exact_floats=True, msg="table_take")

            # 4. filter_where & ma_chunked_count_where across all 6 comparison ops
            i32_np = tbl["c_i32"].combine_chunks().to_numpy(zero_copy_only=False)
            i32_valid = ~tbl["c_i32"].combine_chunks().is_null().to_numpy(zero_copy_only=False)
            ni32, _ = self.ctx.import_chunked(tbl["c_i32"])
            stack.callback(self.ctx.release, "chunked", ni32)

            pivots = [
                ("==", f.COMPARE_EQ, 0, i32_np == 0),
                ("!=", f.COMPARE_NE, 42, i32_np != 42),
                ("<", f.COMPARE_LT, -15000, i32_np < -15000),
                ("<=", f.COMPARE_LE, 12345, i32_np <= 12345),
                (">", f.COMPARE_GT, 25000, i32_np > 25000),
                (">=", f.COMPARE_GE, -500, i32_np >= -500),
            ]
            for op_str, op_code, val, cmp_mask in pivots:
                keep = i32_valid & cmp_mask
                exp_idx = pa.array(np.flatnonzero(keep), type=pa.int64())
                exp_fw = pc.take(tbl, exp_idx)
                got_fw = ma.filter_where(tbl, "c_i32", op_str, val, execution="cpu")
                _assert_tables_equal_strict(self, got_fw, exp_fw, bit_exact_floats=True, msg=f"filter_where {op_str}")

                popts = f.PredicateOptions(
                    c.sizeof(f.PredicateOptions), f.ARROW_ABI_VERSION, op_code, 0, c.c_uint64(val).value
                )
                c_cnt = c.c_uint64(0)
                self.ctx.check(
                    self.ctx.lib.ma_chunked_count_where(self.ctx.handle, ni32, c.byref(popts), f.CPU, c.byref(c_cnt))
                )
                self.assertEqual(int(c_cnt.value), len(exp_idx), f"count_where {op_str}")

    def test_multi_key_sort_indices_packable_and_utf8_50k(self):
        n = 50_000
        rng = np.random.default_rng(502)
        parts = [17, 4099, 32771, 13113]

        # Schema A: narrow packable keys (int8, bool, int16, float32) with heavy ties, -0.0, +0.0, NaN, nulls
        k_i8 = pa.array(rng.integers(-4, 5, size=n, dtype=np.int8), mask=(rng.random(n) < 0.08))
        k_bool = pa.array(rng.random(n) < 0.5, mask=(rng.random(n) < 0.08))
        k_i16 = pa.array(rng.integers(-6, 7, size=n, dtype=np.int16), mask=(rng.random(n) < 0.08))
        f32_choices = np.array([-2.5, -0.0, 0.0, 1.25, 3.5, np.nan], dtype=np.float32)
        k_f32 = pa.array(f32_choices[rng.integers(0, len(f32_choices), size=n)], mask=(rng.random(n) < 0.08), from_pandas=False)

        tbl_pack = pa.table(
            {
                "k0": _partition_array(k_i8, parts),
                "k1": _partition_array(k_bool, parts),
                "k2": _partition_array(k_i16, parts),
                "k3": _partition_array(k_f32, parts),
            }
        )
        pack_py = [tbl_pack.column(i).to_pylist() for i in range(4)]
        orders_pack = [True, False, True, False]

        # Schema B: mixed fixed + variable-width (int16, utf8, int32) with multi-byte UTF-8, empty strings & ties
        str_vocab = np.array(["", "a", "aa", "ab", "b", "é", "Ω", "🚀", "🚀a"], dtype=object)
        s_i16 = pa.array(rng.integers(-5, 6, size=n, dtype=np.int16), mask=(rng.random(n) < 0.07))
        s_utf8 = pa.array(str_vocab[rng.integers(0, len(str_vocab), size=n)], type=pa.string(), mask=(rng.random(n) < 0.09))
        s_i32 = pa.array(rng.integers(-10, 11, size=n, dtype=np.int32), mask=(rng.random(n) < 0.07))
        tbl_str = pa.table(
            {
                "s0": _partition_array(s_i16, parts),
                "s1": _partition_array(s_utf8, parts),
                "s2": _partition_array(s_i32, parts),
            }
        )
        str_py = [tbl_str.column(i).to_pylist() for i in range(3)]
        orders_str = [False, True, False]

        with contextlib.ExitStack() as stack:
            ntbl_pack = _c_import_table(self.ctx, stack, tbl_pack)
            ntbl_str = _c_import_table(self.ctx, stack, tbl_str)

            for nulls_first in (False, True):
                col_idx = self.ctx.table_sort_indices(ntbl_pack, orders_pack, nulls_first, f.CPU)
                try:
                    got_pack = self.ctx.export_column(col_idx).to_numpy(zero_copy_only=False)
                finally:
                    self.ctx.release("column", col_idx)
                exp_pack = np.asarray(sorted(range(n), key=_pinned_sort_key_fn(pack_py, orders_pack, nulls_first)), dtype=np.uint64)
                np.testing.assert_array_equal(got_pack, exp_pack, err_msg=f"packable nulls_first={nulls_first}")

                col_idx_s = self.ctx.table_sort_indices(ntbl_str, orders_str, nulls_first, f.CPU)
                try:
                    got_str = self.ctx.export_column(col_idx_s).to_numpy(zero_copy_only=False)
                finally:
                    self.ctx.release("column", col_idx_s)
                exp_str = np.asarray(sorted(range(n), key=_pinned_sort_key_fn(str_py, orders_str, nulls_first)), dtype=np.uint64)
                np.testing.assert_array_equal(got_str, exp_str, err_msg=f"utf8 multi-key nulls_first={nulls_first}")

    def _oracle_factorize(self, cols_spec, n, *, order, null_policy, float_equiv):
        """Independent Python factorization oracle matching include/ma_arrow.h lines 312-366."""
        # cols_spec: list of (kind, valid_bool_arr, raw_values_or_pylist)
        # kind in ("int", "float64", "utf8")
        first_row_of = {}
        row_ident = [None] * n

        for r in range(n):
            is_missing = False
            ident_parts = []
            for kind, valid, data in cols_spec:
                if not valid[r]:
                    is_missing = True
                    ident_parts.append(None)
                elif kind == "float64":
                    bits = int(data[r])
                    is_nan = ((bits & 0x7FF0000000000000) == 0x7FF0000000000000) and ((bits & 0x000FFFFFFFFFFFFF) != 0)
                    if float_equiv == f.EQUIVALENCE_NUMERIC:
                        if is_nan:
                            is_missing = True
                            ident_parts.append(None)
                        else:
                            val = struct.unpack("<d", struct.pack("<Q", bits))[0]
                            ident_parts.append(("f", 0.0 if val == 0.0 else val))
                    else:
                        ident_parts.append(("b", bits))
                else:
                    ident_parts.append(("v", data[r]))
            if is_missing and null_policy != f.NULLS_ENCODE:
                continue
            tup = tuple(ident_parts)
            row_ident[r] = tup
            if tup not in first_row_of:
                first_row_of[tup] = r

        # Unique tuples in first-occurrence order (includes encoded nulls at first-seen row!)
        uniques = sorted(first_row_of.items(), key=lambda kv: kv[1])

        if order == f.FACTORIZE_SORTED:
            def sort_rep_key(item):
                _, rep_r = item
                parts = []
                for kind, valid, data in cols_spec:
                    if not valid[rep_r]:
                        parts.append((2, 0))
                    elif kind == "float64":
                        bits = int(data[rep_r])
                        is_nan = ((bits & 0x7FF0000000000000) == 0x7FF0000000000000) and ((bits & 0x000FFFFFFFFFFFFF) != 0)
                        if is_nan:
                            parts.append((1, 0.0))
                        else:
                            val = struct.unpack("<d", struct.pack("<Q", bits))[0]
                            parts.append((0, 0.0 if val == 0.0 else val))
                    elif kind == "utf8":
                        parts.append((0, data[rep_r].encode("utf-8")))
                    else:
                        parts.append((0, int(data[rep_r])))
                return tuple(parts)

            uniques.sort(key=sort_rep_key)

        code_of = {tup: idx for idx, (tup, _) in enumerate(uniques)}
        reps = [rep_r for _, rep_r in uniques]

        codes = []
        codes_mask = []
        for r in range(n):
            tup = row_ident[r]
            if tup is not None:
                codes.append(code_of[tup])
                codes_mask.append(False)
            elif null_policy == f.NULLS_MASK:
                codes.append(0)
                codes_mask.append(True)
            else:
                codes.append(-1)
                codes_mask.append(False)

        exp_codes = pa.array(codes, mask=np.asarray(codes_mask, dtype=bool), type=pa.int64())
        exp_reps = pa.array(reps, type=pa.uint64())
        return exp_codes, exp_reps

    def test_factorize_single_and_multi_key_60k(self):
        n = 60_000
        rng = np.random.default_rng(503)
        parts = [19, 4099, 32771, 23111]

        i8_vals = rng.integers(-25, 25, size=n, dtype=np.int8)
        i8_null = rng.random(n) < 0.08
        col_i8 = _partition_array(pa.array(i8_vals, mask=i8_null), parts)

        i64_pool = rng.integers(-10**15, 10**15, size=350, dtype=np.int64)
        i64_vals = i64_pool[rng.integers(0, len(i64_pool), size=n)]
        i64_null = rng.random(n) < 0.06
        col_i64 = _partition_array(pa.array(i64_vals, mask=i64_null), parts)

        # Float64 with -0.0, +0.0, and two distinct quiet NaN payloads
        f64_bits_pool = np.array(
            [
                struct.unpack("<Q", struct.pack("<d", -12.5))[0],
                struct.unpack("<Q", struct.pack("<d", -0.0))[0],
                struct.unpack("<Q", struct.pack("<d", 0.0))[0],
                struct.unpack("<Q", struct.pack("<d", 7.25))[0],
                struct.unpack("<Q", struct.pack("<d", 99.5))[0],
                0x7FF8000000000001,
                0x7FF8000000000042,
            ],
            dtype=np.uint64,
        )
        f64_bits = f64_bits_pool[rng.integers(0, len(f64_bits_pool), size=n)]
        f64_null = rng.random(n) < 0.08
        f64_arr = pa.Array.from_buffers(
            pa.float64(),
            n,
            [pa.py_buffer(np.packbits(~f64_null, bitorder="little")), pa.py_buffer(f64_bits)],
        )
        col_f64 = _partition_array(f64_arr, parts)

        str_pool = np.array(["", "k_alpha", "k_beta", "k_γ", "k_🚀", "zz"], dtype=object)
        str_vals = str_pool[rng.integers(0, len(str_pool), size=n)]
        str_null = rng.random(n) < 0.08
        col_utf8 = _partition_array(pa.array(str_vals, type=pa.string(), mask=str_null), parts)

        spec_i8 = ("int", ~i8_null, i8_vals.tolist())
        spec_i64 = ("int", ~i64_null, i64_vals.tolist())
        spec_f64 = ("float64", ~f64_null, f64_bits)
        spec_utf8 = ("utf8", ~str_null, str_vals.tolist())

        # 1. Single-key chunked factorize (and column factorize on float64)
        single_cases = [
            ("i8", col_i8, spec_i8, f.FACTORIZE_SORTED, f.NULLS_MASK, f.EQUIVALENCE_NUMERIC),
            ("i64", col_i64, spec_i64, f.FACTORIZE_FIRST, f.NULLS_SENTINEL, f.EQUIVALENCE_NUMERIC),
            ("utf8_first", col_utf8, spec_utf8, f.FACTORIZE_FIRST, f.NULLS_ENCODE, f.EQUIVALENCE_BITWISE),
            ("utf8_sorted", col_utf8, spec_utf8, f.FACTORIZE_SORTED, f.NULLS_MASK, f.EQUIVALENCE_BITWISE),
            ("f64_num_first", col_f64, spec_f64, f.FACTORIZE_FIRST, f.NULLS_MASK, f.EQUIVALENCE_NUMERIC),
            ("f64_num_sorted", col_f64, spec_f64, f.FACTORIZE_SORTED, f.NULLS_SENTINEL, f.EQUIVALENCE_NUMERIC),
            ("f64_bit_first", col_f64, spec_f64, f.FACTORIZE_FIRST, f.NULLS_ENCODE, f.EQUIVALENCE_BITWISE),
            ("f64_bit_sorted", col_f64, spec_f64, f.FACTORIZE_SORTED, f.NULLS_ENCODE, f.EQUIVALENCE_BITWISE),
        ]
        for label, chunked, spec, order, null_pol, flt_eq in single_cases:
            fopts = f.FactorizeOptions(c.sizeof(f.FactorizeOptions), f.ARROW_ABI_VERSION, order, null_pol, flt_eq, 0)
            exp_codes, exp_reps = self._oracle_factorize([spec], n, order=order, null_policy=null_pol, float_equiv=flt_eq)
            exp_uniques = pc.take(chunked.combine_chunks(), exp_reps.cast(pa.int64()))

            with contextlib.ExitStack() as stack:
                h_ch, _ = self.ctx.import_chunked(chunked)
                stack.callback(self.ctx.release, "chunked", h_ch)
                fres = f.FactorizeResult()
                self.ctx.check(self.ctx.lib.ma_chunked_factorize(self.ctx.handle, h_ch, c.byref(fopts), f.CPU, c.byref(fres)))
                stack.callback(self.ctx.release, "column", fres.codes)
                stack.callback(self.ctx.release, "column", fres.uniques)
                stack.callback(self.ctx.release, "column", fres.representatives)

                self.assertEqual(fres.num_uniques, len(exp_reps), label)
                _assert_arrays_equal_strict(self, self.ctx.export_column(fres.codes), exp_codes, msg=f"{label} codes")
                _assert_arrays_equal_strict(self, self.ctx.export_column(fres.representatives), exp_reps, msg=f"{label} reps")
                got_u = self.ctx.export_column(fres.uniques)
                if pa.types.is_floating(got_u.type):
                    uv, ub = _float_bits(got_u)
                    ev, eb = _float_bits(exp_uniques)
                    np.testing.assert_array_equal(uv, ev, err_msg=f"{label} uniques valid")
                    np.testing.assert_array_equal(ub[uv], eb[ev], err_msg=f"{label} uniques bits")
                else:
                    _assert_arrays_equal_strict(self, got_u, exp_uniques, msg=f"{label} uniques")

        # Also exercise single-chunk ma_column_factorize directly on 60k float64 bitwise sorted
        fopts_col = f.FactorizeOptions(
            c.sizeof(f.FactorizeOptions), f.ARROW_ABI_VERSION, f.FACTORIZE_SORTED, f.NULLS_MASK, f.EQUIVALENCE_BITWISE, 0
        )
        exp_c_col, exp_r_col = self._oracle_factorize(
            [spec_f64], n, order=f.FACTORIZE_SORTED, null_policy=f.NULLS_MASK, float_equiv=f.EQUIVALENCE_BITWISE
        )
        with contextlib.ExitStack() as stack:
            h_col, _ = self.ctx.import_array(f64_arr, pa.field("f64", pa.float64()))
            stack.callback(self.ctx.release, "column", h_col)
            fres = f.FactorizeResult()
            self.ctx.check(self.ctx.lib.ma_column_factorize(self.ctx.handle, h_col, c.byref(fopts_col), f.CPU, c.byref(fres)))
            stack.callback(self.ctx.release, "column", fres.codes)
            stack.callback(self.ctx.release, "column", fres.uniques)
            stack.callback(self.ctx.release, "column", fres.representatives)
            _assert_arrays_equal_strict(self, self.ctx.export_column(fres.codes), exp_c_col, msg="col_factorize codes")
            _assert_arrays_equal_strict(self, self.ctx.export_column(fres.representatives), exp_r_col, msg="col_factorize reps")

        # 2. Multi-key ma_table_factorize over (int8, float64, utf8)
        tbl_mk = pa.table({"k_i8": col_i8, "k_f64": col_f64, "k_utf8": col_utf8})
        for order, null_pol, flt_eq in (
            (f.FACTORIZE_FIRST, f.NULLS_MASK, f.EQUIVALENCE_NUMERIC),
            (f.FACTORIZE_SORTED, f.NULLS_SENTINEL, f.EQUIVALENCE_NUMERIC),
            (f.FACTORIZE_SORTED, f.NULLS_ENCODE, f.EQUIVALENCE_BITWISE),
        ):
            fopts = f.FactorizeOptions(c.sizeof(f.FactorizeOptions), f.ARROW_ABI_VERSION, order, null_pol, flt_eq, 0)
            exp_codes, exp_reps = self._oracle_factorize(
                [spec_i8, spec_f64, spec_utf8], n, order=order, null_policy=null_pol, float_equiv=flt_eq
            )
            exp_uniques_tbl = pc.take(tbl_mk, exp_reps.cast(pa.int64()))
            with contextlib.ExitStack() as stack:
                ntbl = _c_import_table(self.ctx, stack, tbl_mk)
                cols_arr = (c.c_int64 * 3)(0, 1, 2)
                tres = f.TableFactorizeResult()
                self.ctx.check(
                    self.ctx.lib.ma_table_factorize(self.ctx.handle, ntbl, cols_arr, 3, c.byref(fopts), f.CPU, c.byref(tres))
                )
                stack.callback(self.ctx.release, "column", tres.codes)
                stack.callback(self.ctx.release, "table", tres.uniques)
                stack.callback(self.ctx.release, "column", tres.representatives)

                self.assertEqual(tres.num_uniques, len(exp_reps))
                _assert_arrays_equal_strict(self, self.ctx.export_column(tres.codes), exp_codes, msg="tbl_fact codes")
                _assert_arrays_equal_strict(self, self.ctx.export_column(tres.representatives), exp_reps, msg="tbl_fact reps")
                got_utbl = _c_export_table(self.ctx, tres.uniques, tbl_mk.schema)
                _assert_tables_equal_strict(self, got_utbl, exp_uniques_tbl, bit_exact_floats=True, msg="tbl_fact uniques")

    def _oracle_top_k(self, tbl, k, order_by, *, by, drop_null_keys, drop_null_order, group_order, nulls):
        n = tbl.num_rows
        nulls_first = nulls == "first"
        order_cols = [col for col, _ in order_by]
        order_asc = [dir_str == "asc" for _, dir_str in order_by]
        order_py = [tbl[col].to_pylist() for col in order_cols]
        cmp_key = _pinned_sort_key_fn(order_py, order_asc, nulls_first)

        def order_row_missing(r):
            for vals in order_py:
                v = vals[r]
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return True
            return False

        if by is None:
            cand = [r for r in range(n) if not (drop_null_order and order_row_missing(r))]
            cand.sort(key=cmp_key)
            chosen = cand[:k]
            return pc.take(tbl, pa.array(chosen, type=pa.int64()))

        by_cols = [by] if isinstance(by, str) else list(by)
        by_py = [tbl[c].to_pylist() for c in by_cols]
        groups = {}
        first_seen = {}

        for r in range(n):
            g_tup = tuple(vals[r] for vals in by_py)
            if drop_null_keys and any(v is None for v in g_tup):
                continue
            if g_tup not in groups:
                groups[g_tup] = []
                first_seen[g_tup] = r
            groups[g_tup].append(r)

        def group_sort_key(gtup):
            return tuple((1, b"") if v is None else (0, v.encode("utf-8") if isinstance(v, str) else v) for v in gtup)

        ordered_groups = sorted(
            groups.keys(),
            key=(lambda g: first_seen[g]) if group_order == "first" else group_sort_key,
        )
        group_lists = [groups[g] for g in ordered_groups]

        chosen = []
        for rows_list in group_lists:
            cand = [r for r in rows_list if not (drop_null_order and order_row_missing(r))]
            cand.sort(key=cmp_key)
            chosen.extend(cand[:k])
        return pc.take(tbl, pa.array(chosen, type=pa.int64()))

    def test_top_k_global_and_grouped_60k(self):
        n = 60_000
        rng = np.random.default_rng(504)
        parts = [11, 4099, 32771, 23119]

        grp1 = pa.array(rng.integers(0, 80, size=n, dtype=np.int32), mask=(rng.random(n) < 0.06))
        g2_vocab = np.array(["east", "west", "north", "south", "λ"], dtype=object)
        grp2 = pa.array(g2_vocab[rng.integers(0, len(g2_vocab), size=n)], type=pa.string(), mask=(rng.random(n) < 0.06))

        score_pool = np.array([-50.0, -10.5, -0.0, 0.0, 12.25, 12.25, 99.0, np.nan], dtype=np.float64)
        score = pa.array(score_pool[rng.integers(0, len(score_pool), size=n)], mask=(rng.random(n) < 0.08), from_pandas=False)
        tie_i32 = pa.array(rng.integers(0, 8, size=n, dtype=np.int32), mask=(rng.random(n) < 0.05))
        payload = pa.array(np.arange(n, dtype=np.int64))

        tbl = pa.table(
            {
                "grp1": _partition_array(grp1, parts),
                "grp2": _partition_array(grp2, parts),
                "score": _partition_array(score, parts),
                "tie": _partition_array(tie_i32, parts),
                "row_id": _partition_array(payload, parts),
            }
        )
        order_spec = [("score", "desc"), ("tie", "asc")]

        # Global Top-K
        for k in (1, 3, 10):
            for drop_no, nulls_pos in ((True, "last"), (False, "last"), (False, "first")):
                got = ma.top_k(
                    tbl, k, order_spec, by=None, drop_null_order=drop_no, nulls=nulls_pos, execution="cpu"
                )
                exp = self._oracle_top_k(
                    tbl, k, order_spec, by=None, drop_null_keys=True, drop_null_order=drop_no,
                    group_order="sorted", nulls=nulls_pos,
                )
                _assert_tables_equal_strict(
                    self, got, exp, bit_exact_floats=True, msg=f"global top_k k={k} drop={drop_no} nulls={nulls_pos}"
                )

        # Single-key & multi-key grouped Top-K (including k=2 specialized path and general k=1,3,10)
        grouped_cases = [
            ("grp1", 2, True, True, "sorted", "last"),
            ("grp1", 1, True, False, "first", "last"),
            ("grp1", 10, False, True, "first", "first"),
            (["grp1", "grp2"], 1, True, True, "sorted", "last"),
            (["grp1", "grp2"], 3, False, False, "first", "last"),
            (["grp1", "grp2"], 10, True, False, "sorted", "first"),
        ]
        for by_arg, k, drop_nk, drop_no, g_ord, nulls_pos in grouped_cases:
            # Also exercise specialized single-key int32 + descending float64 k=2 path when k == 2
            ord_arg = [("score", "desc")] if k == 2 else order_spec
            got = ma.top_k(
                tbl,
                k,
                ord_arg,
                by=by_arg,
                drop_null_keys=drop_nk,
                drop_null_order=drop_no,
                group_order=g_ord,
                nulls=nulls_pos,
                execution="cpu",
            )
            exp = self._oracle_top_k(
                tbl,
                k,
                ord_arg,
                by=by_arg,
                drop_null_keys=drop_nk,
                drop_null_order=drop_no,
                group_order=g_ord,
                nulls=nulls_pos,
            )
            _assert_tables_equal_strict(
                self, got, exp, bit_exact_floats=True,
                msg=f"grouped top_k by={by_arg} k={k} dnk={drop_nk} dno={drop_no} gord={g_ord} nulls={nulls_pos}",
            )

    def _oracle_join(self, left, right, on, *, how, null_keys):
        keys = [on] if isinstance(on, str) else list(on)
        l_cols = [left[k].to_pylist() for k in keys]
        r_cols = [right[k].to_pylist() for k in keys]
        nl, nr = left.num_rows, right.num_rows

        build_map = {}
        for rr in range(nr):
            rtup = tuple(col[rr] for col in r_cols)
            if null_keys == "never" and any(v is None for v in rtup):
                continue
            build_map.setdefault(rtup, []).append(rr)

        if how in ("semi", "anti"):
            chosen_l = []
            for lr in range(nl):
                ltup = tuple(col[lr] for col in l_cols)
                matched = False
                if not (null_keys == "never" and any(v is None for v in ltup)):
                    matched = ltup in build_map
                if (how == "semi" and matched) or (how == "anti" and not matched):
                    chosen_l.append(lr)
            return pc.take(left, pa.array(chosen_l, type=pa.int64()))

        l_idx = []
        r_idx = []
        r_null = []
        for lr in range(nl):
            ltup = tuple(col[lr] for col in l_cols)
            matches = None
            if not (null_keys == "never" and any(v is None for v in ltup)):
                matches = build_map.get(ltup)
            if matches:
                for rr in matches:
                    l_idx.append(lr)
                    r_idx.append(rr)
                    r_null.append(False)
            elif how == "left":
                l_idx.append(lr)
                r_idx.append(0)
                r_null.append(True)

        l_taken = pc.take(left, pa.array(l_idx, type=pa.int64()))
        r_non_key = [nm for nm in right.column_names if nm not in keys]
        r_take_arr = pa.array(r_idx, mask=np.asarray(r_null, dtype=bool), type=pa.int64())
        out_arrays = [l_taken[nm] for nm in left.column_names]
        out_fields = [left.schema.field(nm) for nm in left.column_names]
        for nm in r_non_key:
            rf = right.schema.field(nm)
            if how == "left":
                rf = rf.with_nullable(True)
            out_fields.append(rf)
            out_arrays.append(pc.take(right[nm], r_take_arr))
        return pa.Table.from_arrays(out_arrays, schema=pa.schema(out_fields))

    def test_relational_joins_unique_and_any_50k(self):
        nl, nr = 50_000, 25_000
        rng = np.random.default_rng(505)
        l_parts = [23, 4099, 32771, 13107]
        r_parts = [19, 12000, 12981]

        # 1. build_unique joins: dense int64 keys and sparse 64-bit hashed int64 keys
        dense_r_keys = np.arange(nr, dtype=np.int64) * 2
        rng.shuffle(dense_r_keys)
        dense_l_keys = rng.integers(0, nr * 2 + 5000, size=nl, dtype=np.int64)
        l_null = rng.random(nl) < 0.05
        r_null = np.zeros(nr, dtype=bool)
        r_null[nr // 2] = True  # exactly one null build key so build_unique holds even with null_keys="match"

        left_dense = pa.table(
            {
                "k": _partition_array(pa.array(dense_l_keys, mask=l_null), l_parts),
                "l_val": _partition_array(pa.array(np.arange(nl, dtype=np.int64)), l_parts),
            }
        )
        right_dense = pa.table(
            {
                "k": _partition_array(pa.array(dense_r_keys, mask=r_null), r_parts),
                "r_val": _partition_array(pa.array(rng.standard_normal(nr), from_pandas=False), r_parts),
            }
        )
        for how in ("inner", "left"):
            for nk in ("never", "match"):
                got = ma.join(left_dense, right_dense, on="k", how=how, null_keys=nk, uniqueness="build_unique", execution="cpu")
                exp = self._oracle_join(left_dense, right_dense, "k", how=how, null_keys=nk)
                _assert_tables_equal_strict(self, got, exp, bit_exact_floats=True, msg=f"dense build_unique {how} {nk}")

        # Sparse 64-bit keys (wide range >> dense table threshold, strictly distinct)
        sparse_base = np.arange(nr, dtype=np.int64) * 1_000_003 + 10_000_000_000
        rng.shuffle(sparse_base)
        sparse_l = sparse_base[rng.integers(0, nr, size=nl)].copy()
        sparse_l[rng.random(nl) < 0.25] += 1  # non-matching probes
        left_sparse = pa.table(
            {
                "k": _partition_array(pa.array(sparse_l, mask=l_null), l_parts),
                "l_pay": _partition_array(pa.array(np.arange(nl, dtype=np.int32)), l_parts),
            }
        )
        right_sparse = pa.table(
            {
                "k": _partition_array(pa.array(sparse_base, mask=r_null), r_parts),
                "r_pay": _partition_array(pa.array(np.arange(nr, dtype=np.int64) * 10), r_parts),
            }
        )
        got_sp = ma.join(left_sparse, right_sparse, on="k", how="left", null_keys="never", uniqueness="build_unique", execution="cpu")
        exp_sp = self._oracle_join(left_sparse, right_sparse, "k", how="left", null_keys="never")
        _assert_tables_equal_strict(self, got_sp, exp_sp, msg="sparse build_unique left")

        # Duplicate active build key under uniqueness="build_unique" -> NativeError(f.ENOTSUP)
        dup_r_vals = dense_r_keys.copy()
        dup_r_vals[10] = dup_r_vals[20_000]
        right_dup = pa.table({"k": pa.array(dup_r_vals), "r_val": pa.array(np.arange(nr, dtype=np.int64))})
        with self.assertRaises(NativeError) as err_ctx:
            ma.join(left_dense, right_dup, on="k", how="inner", uniqueness="build_unique", execution="cpu")
        self.assertEqual(err_ctx.exception.status, f.ENOTSUP)

        # 2. Multi-match uniqueness="any" joins (single-key & multi-key (int32, utf8))
        # Cardinality ~15,000 across 25,000 build rows => ~1.67 duplicates per key, ~80k output rows
        any_l_k1 = rng.integers(0, 18_000, size=nl, dtype=np.int32)
        any_r_k1 = rng.integers(0, 15_000, size=nr, dtype=np.int32)
        vocab = np.array(["u", "v", "w", "λ"], dtype=object)
        any_l_k2 = vocab[rng.integers(0, len(vocab), size=nl)]
        any_r_k2 = vocab[rng.integers(0, len(vocab), size=nr)]

        left_any = pa.table(
            {
                "k1": _partition_array(pa.array(any_l_k1, mask=(rng.random(nl) < 0.04)), l_parts),
                "k2": _partition_array(pa.array(any_l_k2, type=pa.string(), mask=(rng.random(nl) < 0.04)), l_parts),
                "l_id": _partition_array(pa.array(np.arange(nl, dtype=np.int64)), l_parts),
            }
        )
        right_any = pa.table(
            {
                "k1": _partition_array(pa.array(any_r_k1, mask=(rng.random(nr) < 0.02)), r_parts),
                "k2": _partition_array(pa.array(any_r_k2, type=pa.string(), mask=(rng.random(nr) < 0.02)), r_parts),
                "r_id": _partition_array(pa.array(np.arange(nr, dtype=np.int64) + 1_000_000), r_parts),
            }
        )

        # Single-key any (inner, left, semi, anti) with never; also inner with modest null rate for match
        for how in ("inner", "left", "semi", "anti"):
            got = ma.join(
                left_any.select(["k1", "l_id"]),
                right_any.select(["k1", "r_id"]),
                on="k1",
                how=how,
                null_keys="never",
                uniqueness="any",
                execution="cpu",
            )
            exp = self._oracle_join(
                left_any.select(["k1", "l_id"]),
                right_any.select(["k1", "r_id"]),
                "k1",
                how=how,
                null_keys="never",
            )
            _assert_tables_equal_strict(self, got, exp, msg=f"single-key any {how}")

        # Multi-key (int32, utf8) any across inner, left, semi, anti + null_keys="match"
        for how, nk in (("inner", "never"), ("left", "match"), ("semi", "match"), ("anti", "never")):
            got_mk = ma.join(left_any, right_any, on=["k1", "k2"], how=how, null_keys=nk, uniqueness="any", execution="cpu")
            exp_mk = self._oracle_join(left_any, right_any, ["k1", "k2"], how=how, null_keys=nk)
            _assert_tables_equal_strict(self, got_mk, exp_mk, msg=f"multi-key any {how} {nk}")

        # max_output_rows overflow check -> NativeError(f.EOVERFLOW)
        exp_inner_mk = self._oracle_join(left_any, right_any, ["k1", "k2"], how="inner", null_keys="never")
        self.assertGreater(exp_inner_mk.num_rows, 100)
        with self.assertRaises(NativeError) as ovf_ctx:
            ma.join(
                left_any,
                right_any,
                on=["k1", "k2"],
                how="inner",
                null_keys="never",
                uniqueness="any",
                max_output_rows=exp_inner_mk.num_rows - 1,
                execution="cpu",
            )
        self.assertEqual(ovf_ctx.exception.status, f.EOVERFLOW)

    def _oracle_group_agg(self, tbl, by_cols, specs, *, order, drop_null_keys):
        n = tbl.num_rows
        by_py = [tbl[c].to_pylist() for c in by_cols]
        groups = {}
        first_seen = {}

        for r in range(n):
            gtup = tuple(col[r] for col in by_py)
            if drop_null_keys and any(v is None for v in gtup):
                continue
            if gtup not in groups:
                groups[gtup] = []
                first_seen[gtup] = r
            groups[gtup].append(r)

        def group_sort_key(gtup):
            return tuple((1, b"") if v is None else (0, v.encode("utf-8") if isinstance(v, str) else v) for v in gtup)

        ordered_keys = sorted(
            groups.keys(),
            key=(lambda g: first_seen[g]) if order == "first" else group_sort_key,
        )
        group_entries = [(first_seen[g], groups[g]) for g in ordered_keys]

        rep_rows = [rep for rep, _ in group_entries]
        row_lists = [rlist for _, rlist in group_entries]
        g_count = len(group_entries)

        out_cols = {}
        for c_nm in by_cols:
            out_cols[c_nm] = pc.take(tbl[c_nm].combine_chunks(), pa.array(rep_rows, type=pa.int64()))

        col_cache = {}

        def get_py(c_nm):
            if c_nm not in col_cache:
                col_cache[c_nm] = tbl[c_nm].to_pylist()
            return col_cache[c_nm]

        for out_nm, spec in specs.items():
            col_nm, op = spec
            if op == "count_all":
                out_cols[out_nm] = pa.array([len(rl) for rl in row_lists], type=pa.int64())
                continue
            vals_py = get_py(col_nm)
            col_type = tbl.schema.field(col_nm).type
            is_flt = pa.types.is_floating(col_type)

            def valid_vals(rl):
                if is_flt:
                    return [vals_py[r] for r in rl if vals_py[r] is not None and not math.isnan(vals_py[r])]
                return [vals_py[r] for r in rl if vals_py[r] is not None]

            if op == "count":
                out_cols[out_nm] = pa.array([len(valid_vals(rl)) for rl in row_lists], type=pa.int64())
            elif op == "sum":
                if is_flt:
                    res = [float(np.sum(np.asarray(valid_vals(rl), dtype=np.float64))) if valid_vals(rl) else 0.0 for rl in row_lists]
                    out_cols[out_nm] = pa.array(res, type=pa.float64(), from_pandas=False)
                else:
                    res = [sum(valid_vals(rl)) for rl in row_lists]
                    out_cols[out_nm] = pa.array(res, type=pa.int64())
            elif op in ("min", "max"):
                fn = min if op == "min" else max
                res = [fn(vv) if (vv := valid_vals(rl)) else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=col_type, from_pandas=False)
            elif op == "mean":
                res = [float(np.mean(np.asarray(vv, dtype=np.float64))) if (vv := valid_vals(rl)) else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=pa.float64(), from_pandas=False)
            elif op == "var":
                res = [float(np.var(np.asarray(vv, dtype=np.float64), ddof=1)) if len(vv := valid_vals(rl)) >= 2 else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=pa.float64(), from_pandas=False)
            elif op == "std":
                res = [float(np.std(np.asarray(vv, dtype=np.float64), ddof=1)) if len(vv := valid_vals(rl)) >= 2 else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=pa.float64(), from_pandas=False)
            elif op == "median":
                res = [float(np.median(np.asarray(vv, dtype=np.float64))) if (vv := valid_vals(rl)) else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=pa.float64(), from_pandas=False)
            elif op == "first":
                res = [vv[0] if (vv := valid_vals(rl)) else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=col_type, from_pandas=False)
            elif op == "last":
                res = [vv[-1] if (vv := valid_vals(rl)) else None for rl in row_lists]
                out_cols[out_nm] = pa.array(res, type=col_type, from_pandas=False)
            else:
                raise AssertionError(op)

        return g_count, out_cols

    def _assert_group_agg_matches(self, got_tbl, exp_cols, msg=""):
        self.assertEqual(got_tbl.column_names, list(exp_cols.keys()), msg)
        for nm, exp_arr in exp_cols.items():
            got_arr = got_tbl[nm].combine_chunks()
            self.assertEqual(got_arr.type, exp_arr.type, f"{msg} col={nm}")
            self.assertEqual(got_arr.null_count, exp_arr.null_count, f"{msg} col={nm}")
            if pa.types.is_floating(got_arr.type):
                gv, _ = _float_bits(got_arr)
                ev, _ = _float_bits(exp_arr)
                np.testing.assert_array_equal(gv, ev, err_msg=f"{msg} col={nm} validity")
                gnp = got_arr.to_numpy(zero_copy_only=False)[gv]
                enp = exp_arr.to_numpy(zero_copy_only=False)[ev]
                np.testing.assert_allclose(gnp, enp, rtol=1e-11, atol=1e-11, err_msg=f"{msg} col={nm}")
            else:
                _assert_arrays_equal_strict(self, got_arr, exp_arr, msg=f"{msg} col={nm}")

    def test_grouped_aggregations_single_and_multi_key_60k(self):
        n = 60_000
        rng = np.random.default_rng(506)
        parts = [29, 4099, 32771, 23101]

        # Include dedicated edge-case groups:
        # group 0 -> all measure values are null
        # group 1 -> exactly 1 valid row (tests var/std ddof=1 -> null)
        dense_k = rng.integers(2, 180, size=n, dtype=np.int64)
        dense_k[100:130] = 0
        dense_k[50_000] = 1
        k_null = rng.random(n) < 0.04
        k_null[100:130] = False
        k_null[50_000] = False

        sparse_k = dense_k * 1_000_000_007 + 987_654_321
        k_i32 = dense_k.astype(np.int32)
        str_vocab = np.array(["g_a", "g_b", "g_λ"], dtype=object)
        k_str = str_vocab[rng.integers(0, len(str_vocab), size=n)]
        k_str[100:130] = "g_a"
        k_str[50_000] = "g_b"
        k_str_null = rng.random(n) < 0.03
        k_str_null[100:130] = False
        k_str_null[50_000] = False

        m_i64 = rng.integers(-50_000, 50_000, size=n, dtype=np.int64)
        m_i64_null = rng.random(n) < 0.12
        m_i64_null[dense_k == 0] = True
        m_i64_null[50_000] = False

        m_f64 = rng.normal(loc=15.0, scale=25.0, size=n)
        m_f64[rng.random(n) < 0.03] = np.nan
        m_f64_null = rng.random(n) < 0.10
        m_f64_null[dense_k == 0] = True
        m_f64[50_000] = 42.5
        m_f64_null[50_000] = False

        tbl = pa.table(
            {
                "dk": _partition_array(pa.array(dense_k, mask=k_null), parts),
                "sk": _partition_array(pa.array(sparse_k, mask=k_null), parts),
                "mk_i32": _partition_array(pa.array(k_i32, mask=k_null), parts),
                "mk_str": _partition_array(pa.array(k_str, type=pa.string(), mask=k_str_null), parts),
                "vi": _partition_array(pa.array(m_i64, mask=m_i64_null), parts),
                "vf": _partition_array(pa.array(m_f64, mask=m_f64_null, from_pandas=False), parts),
            }
        )

        agg_specs = {
            "cnt_all": ("*", "count_all"),
            "cnt_vi": ("vi", "count"),
            "cnt_vf": ("vf", "count"),
            "sum_vi": ("vi", "sum"),
            "sum_vf": ("vf", "sum"),
            "min_vi": ("vi", "min"),
            "max_vf": ("vf", "max"),
            "mean_vf": ("vf", "mean"),
            "var_vf": ("vf", "var"),
            "std_vf": ("vf", "std"),
            "med_vf": ("vf", "median"),
            "first_vi": ("vi", "first"),
            "last_vf": ("vf", "last"),
        }

        for by_arg, label in (
            ("dk", "dense_i64"),
            ("sk", "sparse_i64"),
            (["mk_i32", "mk_str"], "multi_key"),
        ):
            by_list = [by_arg] if isinstance(by_arg, str) else by_arg
            for ord_mode, dnk in (("first", True), ("sorted", False)):
                got = ma.group_aggregate(
                    tbl, by_arg, agg_specs, order=ord_mode, drop_null_keys=dnk, execution="cpu"
                )
                _, exp_cols = self._oracle_group_agg(tbl, by_list, agg_specs, order=ord_mode, drop_null_keys=dnk)
                self._assert_group_agg_matches(got, exp_cols, msg=f"{label} order={ord_mode} dnk={dnk}")

        # Also check binary statistical aggregates (cov, corr, r2) on 60k rows against NumPy
        bin_specs = {
            "cov_if": ("vi", "vf", "cov"),
            "corr_if": ("vi", "vf", "corr"),
            "r2_if": ("vi", "vf", "r2"),
        }
        got_bin = ma.group_aggregate(tbl, "dk", bin_specs, order="sorted", drop_null_keys=True, execution="cpu")
        self.assertGreater(got_bin.num_rows, 150)
        # Spot-verify groups 0 (all-null -> None), 1 (1 row -> None), and general groups against np.cov/corrcoef
        dk_out = got_bin["dk"].to_pylist()
        self.assertEqual(dk_out[0], 0)
        self.assertEqual(dk_out[1], 1)
        for c_nm in ("cov_if", "corr_if", "r2_if"):
            self.assertIsNone(got_bin[c_nm][0].as_py())
            self.assertIsNone(got_bin[c_nm][1].as_py())
        # Verify group 2 against NumPy
        g2_mask = (~k_null) & (dense_k == 2) & (~m_i64_null) & (~m_f64_null) & (~np.isnan(m_f64))
        x2 = m_i64[g2_mask].astype(np.float64)
        y2 = m_f64[g2_mask]
        g2_idx = dk_out.index(2)
        np.testing.assert_allclose(got_bin["cov_if"][g2_idx].as_py(), np.cov(x2, y2, ddof=1)[0, 1], rtol=1e-11)
        r_val = np.corrcoef(x2, y2)[0, 1]
        np.testing.assert_allclose(got_bin["corr_if"][g2_idx].as_py(), r_val, rtol=1e-11)
        np.testing.assert_allclose(got_bin["r2_if"][g2_idx].as_py(), r_val * r_val, rtol=1e-11)

    def test_morsel_expression_engine_dag_and_error_precedence_70k(self):
        # 70,000 rows spans 18 morsels of 4,096 rows on parallel GCD threads
        n = 70_000
        rng = np.random.default_rng(507)
        parts = [31, 4096, 8193, 32771, 24909]

        a_np = rng.integers(-5_000, 5_000, size=n, dtype=np.int64)
        a_null = rng.random(n) < 0.08
        b_np = rng.integers(-200, 200, size=n, dtype=np.int32)
        b_null = rng.random(n) < 0.08
        # Non-zero denominator column + a zero-containing denominator column for guarded if_else
        nz_np = rng.choice(np.array([-7, -3, -1, 1, 2, 5, 9], dtype=np.int64), size=n)
        nz_null = rng.random(n) < 0.06
        d_np = rng.integers(-2, 3, size=n, dtype=np.int64)  # ~20% zeros!
        d_null = rng.random(n) < 0.08

        f_np = rng.uniform(-100.0, 100.0, size=n)
        f_null = rng.random(n) < 0.07
        p_np = rng.random(n) < 0.5
        p_null = rng.random(n) < 0.15
        q_np = rng.random(n) < 0.5
        q_null = rng.random(n) < 0.15

        tbl = pa.table(
            {
                "a": _partition_array(pa.array(a_np, mask=a_null), parts),
                "b": _partition_array(pa.array(b_np, mask=b_null), parts),
                "nz": _partition_array(pa.array(nz_np, mask=nz_null), parts),
                "d": _partition_array(pa.array(d_np, mask=d_null), parts),
                "f": _partition_array(pa.array(f_np, mask=f_null, from_pandas=False), parts),
                "p": _partition_array(pa.array(p_np, mask=p_null), parts),
                "q": _partition_array(pa.array(q_np, mask=q_null), parts),
            }
        )

        # Shared subexpression DAG exercising arithmetic, unary neg, comparisons, Kleene logic,
        # is_null/is_valid, if_else (with untaken div-by-zero suppression in checked mode!),
        # coalesce, and all 5 casts.
        shared = ma.col("a") * 3 - ma.col("b").cast_int64()
        exprs = {
            "arith": (shared + (-ma.col("b").cast_int64())) / ma.col("nz"),
            "flt": (ma.col("f") * 1.5 + ma.col("a").cast_float64()) / 4.0,
            "kleene_and": ma.col("p") & ma.col("q"),
            "kleene_or": (~ma.col("p")) | ma.col("q"),
            "null_checks": ma.col("a").is_null() | ma.col("b").is_valid(),
            "guarded_div": ma.if_else(ma.col("d") != 0, ma.col("a") / ma.col("d"), -999),
            "coal": ma.coalesce(ma.col("a"), ma.col("b").cast_int64(), 77),
            "c_i32": ma.col("b").cast_float64().cast_int32(),
            "c_f32": ma.col("f").cast_float32(),
            "c_bool": ma.col("d").cast_bool(),
            "cmps": (ma.col("a") == ma.col("b")) | (ma.col("a") < 0) | (ma.col("f") >= 25.0),
        }
        got_proj = ma.project(tbl, exprs, overflow="checked", execution="cpu")
        self.assertEqual(got_proj.num_rows, n)

        # Verify against independent NumPy/Python semantics
        a_v, b_v, nz_v, d_v, f_v, p_v, q_v = (
            ~a_null, ~b_null, ~nz_null, ~d_null, ~f_null, ~p_null, ~q_null
        )
        # C-style truncation toward zero for integer division
        sh_np = a_np * 3 - b_np.astype(np.int64)
        num_np = sh_np + (-b_np.astype(np.int64))
        arith_np = np.trunc(num_np / nz_np).astype(np.int64)
        arith_valid = a_v & b_v & nz_v
        _assert_arrays_equal_strict(
            self, got_proj["arith"], pa.array(arith_np, mask=~arith_valid, type=pa.int64()), msg="proj arith"
        )

        flt_np = (f_np * 1.5 + a_np.astype(np.float64)) / 4.0
        _assert_arrays_equal_strict(
            self, got_proj["flt"], pa.array(flt_np, mask=~(f_v & a_v), type=pa.float64(), from_pandas=False), msg="proj flt"
        )

        # Three-Valued Kleene AND / OR
        p_arr, q_arr = tbl["p"].combine_chunks(), tbl["q"].combine_chunks()
        _assert_arrays_equal_strict(self, got_proj["kleene_and"], pc.and_kleene(p_arr, q_arr), msg="kleene_and")
        _assert_arrays_equal_strict(
            self, got_proj["kleene_or"], pc.or_kleene(pc.invert(p_arr), q_arr), msg="kleene_or"
        )
        _assert_arrays_equal_strict(
            self,
            got_proj["null_checks"],
            pa.array((~a_v) | b_v, type=pa.bool_()),
            msg="null_checks",
        )

        # Guarded division: when d is null -> condition (d != 0) is null -> result is null;
        # when d == 0 -> condition is False -> result is -999 (untaken a / 0 suppressed!);
        # when d != 0 and a is null -> result is null; else trunc(a / d).
        safe_d = np.where(d_np == 0, 1, d_np)
        q_div = np.trunc(a_np / safe_d).astype(np.int64)
        g_vals = np.where(d_np != 0, q_div, -999)
        g_valid = d_v & np.where(d_np != 0, a_v, True)
        _assert_arrays_equal_strict(
            self, got_proj["guarded_div"], pa.array(g_vals, mask=~g_valid, type=pa.int64()), msg="guarded_div"
        )

        coal_vals = np.where(a_v, a_np, np.where(b_v, b_np.astype(np.int64), 77))
        _assert_arrays_equal_strict(self, got_proj["coal"], pa.array(coal_vals, type=pa.int64()), msg="coalesce")
        _assert_arrays_equal_strict(self, got_proj["c_i32"], tbl["b"].combine_chunks(), msg="cast_i32")
        _assert_arrays_equal_strict(
            self, got_proj["c_f32"], pa.array(f_np.astype(np.float32), mask=f_null, from_pandas=False), msg="cast_f32"
        )
        _assert_arrays_equal_strict(
            self, got_proj["c_bool"], pa.array(d_np != 0, mask=d_null, type=pa.bool_()), msg="cast_bool"
        )

        # filter_expr (drop & emit_null) and count_expr parity
        pred = (ma.col("a") * 2 + ma.col("b") > 500) & (~ma.col("p"))
        pred_col = ma.project(tbl, {"m": pred}, execution="cpu")["m"].combine_chunks()
        p_vals = pred_col.to_numpy(zero_copy_only=False)
        p_is_null = pred_col.is_null().to_numpy(zero_copy_only=False)
        true_pos = np.flatnonzero((p_vals == True) & ~p_is_null)  # noqa: E712
        emit_keep = (p_vals == True) | p_is_null  # noqa: E712
        emit_pos = np.flatnonzero(emit_keep)

        self.assertEqual(ma.count_expr(tbl, pred, execution="cpu"), len(true_pos))
        got_fe_drop = ma.filter_expr(tbl, pred, null_selection="drop", execution="cpu")
        _assert_tables_equal_strict(
            self, got_fe_drop, pc.take(tbl, pa.array(true_pos, type=pa.int64())), bit_exact_floats=True, msg="filter_expr drop"
        )
        got_fe_emit = ma.filter_expr(tbl, pred, null_selection="emit_null", execution="cpu")
        _assert_tables_equal_strict(
            self,
            got_fe_emit,
            pc.take(tbl, pa.array(emit_pos, mask=p_is_null[emit_pos], type=pa.int64())),
            bit_exact_floats=True,
            msg="filter_expr emit_null",
        )

        # Deterministic earliest-(row, instruction) error precedence across parallel 4096-row morsels:
        # Place a null-masked 1/0 at row 10 (must NOT error!), and pit morsel 0 (row 100) vs morsel 12 (row 50,000).
        x_base = np.ones(n, dtype=np.int64)
        y_base = np.ones(n, dtype=np.int64)
        z_base = np.ones(n, dtype=np.int64)
        w_base = np.ones(n, dtype=np.int64)
        z_mask = np.zeros(n, dtype=bool)
        z_mask[10] = True
        w_base[10] = 0  # row 10 has NULL / 0 -> propagates null without error

        # Case A: row 100 overflows (EOVERFLOW), row 50,000 divides by zero (EINVAL) -> EOVERFLOW wins
        xa, ya, wa = x_base.copy(), y_base.copy(), w_base.copy()
        xa[100] = (1 << 63) - 1
        ya[100] = 1
        wa[50_000] = 0
        tbl_err_a = pa.table(
            {
                "x": _partition_array(pa.array(xa), parts),
                "y": _partition_array(pa.array(ya), parts),
                "z": _partition_array(pa.array(z_base, mask=z_mask), parts),
                "w": _partition_array(pa.array(wa), parts),
            }
        )
        with self.assertRaises(NativeError) as ctx_a:
            ma.project(tbl_err_a, {"o1": ma.col("z") / ma.col("w"), "o2": ma.col("x") + ma.col("y")}, overflow="checked", execution="cpu")
        self.assertEqual(ctx_a.exception.status, f.EOVERFLOW)

        # Case B: row 100 divides by zero (EINVAL), row 50,000 overflows (EOVERFLOW) -> EINVAL wins
        xb, yb, wb = x_base.copy(), y_base.copy(), w_base.copy()
        wb[100] = 0
        xb[50_000] = (1 << 63) - 1
        yb[50_000] = 1
        tbl_err_b = pa.table(
            {
                "x": _partition_array(pa.array(xb), parts),
                "y": _partition_array(pa.array(yb), parts),
                "z": _partition_array(pa.array(z_base, mask=z_mask), parts),
                "w": _partition_array(pa.array(wb), parts),
            }
        )
        with self.assertRaises(NativeError) as ctx_b:
            ma.project(tbl_err_b, {"o1": ma.col("x") + ma.col("y"), "o2": ma.col("z") / ma.col("w")}, overflow="checked", execution="cpu")
        self.assertEqual(ctx_b.exception.status, f.EINVAL)

        # Case C: SAME row 50,000 fails both -> earlier compiled DAG instruction wins!
        xc, yc, wc = x_base.copy(), y_base.copy(), w_base.copy()
        xc[50_000] = (1 << 63) - 1
        yc[50_000] = 1
        wc[50_000] = 0
        tbl_err_c = pa.table(
            {
                "x": _partition_array(pa.array(xc), parts),
                "y": _partition_array(pa.array(yc), parts),
                "z": _partition_array(pa.array(z_base, mask=z_mask), parts),
                "w": _partition_array(pa.array(wc), parts),
            }
        )
        with self.assertRaises(NativeError) as ctx_c1:
            ma.project(tbl_err_c, {"first": ma.col("x") + ma.col("y"), "second": ma.col("z") / ma.col("w")}, overflow="checked", execution="cpu")
        self.assertEqual(ctx_c1.exception.status, f.EOVERFLOW)

        with self.assertRaises(NativeError) as ctx_c2:
            ma.project(tbl_err_c, {"first": ma.col("z") / ma.col("w"), "second": ma.col("x") + ma.col("y")}, overflow="checked", execution="cpu")
        self.assertEqual(ctx_c2.exception.status, f.EINVAL)


class CalibratedAutoPolicyTests(unittest.TestCase):
    """Verification of fixed-threshold MA_EXECUTION_AUTO routing, async GPU continuation, and transparent CPU fallbacks."""

    def test_cpu_storage_context_auto_uses_zero_gpu_ops_at_300k(self):
        # Runs in BOTH .build/s1 and .build/s1-cpu: MA_BUFFER_CPU must never attempt GPU execution under AUTO.
        n = 300_000
        rng = np.random.default_rng(601)
        keys = rng.integers(0, 5_000, size=n, dtype=np.int64)
        vals = rng.integers(-1_000, 1_000, size=n, dtype=np.int64)
        tbl = pa.table({"k": pa.array(keys), "v": pa.array(vals)})
        dim = pa.table({"k": pa.array(np.arange(5_000, dtype=np.int64)), "d": pa.array(np.arange(5_000, dtype=np.int64) * 3)})

        with _ScopedContext(storage=f.CPU_STORAGE) as cpu_ctx, _override_global_context(cpu_ctx):
            self.assertFalse(cpu_ctx.metal)
            s_auto = ma.sort_indices(tbl["k"], execution="auto")
            s_cpu = ma.sort_indices(tbl["k"], execution="cpu")
            np.testing.assert_array_equal(s_auto, s_cpu)

            j_auto = ma.join(tbl, dim, on="k", how="left", uniqueness="build_unique", execution="auto")
            j_cpu = ma.join(tbl, dim, on="k", how="left", uniqueness="build_unique", execution="cpu")
            _assert_tables_equal_strict(self, j_auto, j_cpu, msg="cpu_ctx auto join")

            g_auto = ma.group_aggregate(
                tbl, "k", {"cnt": ("*", "count_all"), "s": ("v", "sum"), "mn": ("v", "min"), "mx": ("v", "max")},
                order="sorted", execution="auto",
            )
            g_cpu = ma.group_aggregate(
                tbl, "k", {"cnt": ("*", "count_all"), "s": ("v", "sum"), "mn": ("v", "min"), "mx": ("v", "max")},
                order="sorted", execution="cpu",
            )
            _assert_tables_equal_strict(self, g_auto, g_cpu, msg="cpu_ctx auto group_aggregate")

            p_auto = ma.project(tbl, {"z": (ma.col("k") * 3 + ma.col("v")) - (ma.col("v") * 2 - 5)}, execution="auto")
            p_cpu = ma.project(tbl, {"z": (ma.col("k") * 3 + ma.col("v")) - (ma.col("v") * 2 - 5)}, execution="cpu")
            _assert_tables_equal_strict(self, p_auto, p_cpu, msg="cpu_ctx auto project")

            pos_auto = primitives.sort_positions(keys.astype(np.uint64), context=cpu_ctx, execution="auto")
            pos_cpu = primitives.sort_positions(keys.astype(np.uint64), context=cpu_ctx, execution="cpu")
            np.testing.assert_array_equal(pos_auto, pos_cpu)

            self.assertEqual(cpu_ctx.counters()["gpu_operations"], 0)
            self.assertEqual(cpu_ctx.counters()["gpu_dispatches"], 0)

    def test_metal_small_host_ready_10k_stays_on_multicore_cpu(self):
        if not ma.get_context().metal:
            self.skipTest("Metal backend is not enabled in this build")

        n = 10_000
        rng = np.random.default_rng(602)
        tbl = pa.table(
            {
                "k": pa.array(rng.integers(0, 500, size=n, dtype=np.int64)),
                "a": pa.array(rng.integers(-500, 500, size=n, dtype=np.int64)),
                "b": pa.array(rng.integers(1, 500, size=n, dtype=np.int64)),
            }
        )
        right = pa.table(
            {
                "k": pa.array(np.arange(500, dtype=np.int64)),
                "r": pa.array(np.arange(500, dtype=np.int64) * 10),
            }
        )

        with _ScopedContext(storage=f.METAL_STORAGE) as ctx, _override_global_context(ctx):
            before = ctx.counters()

            s_auto = ma.sort_indices(tbl["k"], execution="auto")
            j_auto = ma.join(tbl, right, on="k", how="inner", uniqueness="build_unique", execution="auto")
            g_auto = ma.group_aggregate(
                tbl, "k",
                {"c": ("*", "count_all"), "sa": ("a", "sum"), "sb": ("b", "sum"), "mn": ("a", "min"), "mx": ("b", "max")},
                execution="auto",
            )
            expr_10 = (
                ((ma.col("a") * 3 + ma.col("b")) - (ma.col("a") - 7)) * 2
                + (ma.col("b") * 5 - 11)
                + (ma.col("a") + ma.col("b"))
            )
            p_auto = ma.project(tbl, {"out": expr_10}, execution="auto")
            f_auto = ma.filter_expr(tbl, ma.col("a") > 0, execution="auto")

            with contextlib.ExitStack() as stack:
                hk, _ = ctx.import_chunked(tbl["k"])
                stack.callback(ctx.release, "chunked", hk)
                popts = f.PredicateOptions(c.sizeof(f.PredicateOptions), f.ARROW_ABI_VERSION, f.COMPARE_LT, 0, 250)
                cnt = c.c_uint64(0)
                ctx.check(ctx.lib.ma_chunked_count_where(ctx.handle, hk, c.byref(popts), f.AUTO, c.byref(cnt)))

            after = ctx.counters()
            self.assertEqual(after["gpu_operations"], before["gpu_operations"])
            self.assertEqual(after["gpu_dispatches"], before["gpu_dispatches"])

            np.testing.assert_array_equal(s_auto, ma.sort_indices(tbl["k"], execution="cpu"))
            _assert_tables_equal_strict(self, j_auto, ma.join(tbl, right, on="k", how="inner", uniqueness="build_unique", execution="cpu"))
            _assert_tables_equal_strict(
                self, g_auto,
                ma.group_aggregate(
                    tbl, "k",
                    {"c": ("*", "count_all"), "sa": ("a", "sum"), "sb": ("b", "sum"), "mn": ("a", "min"), "mx": ("b", "max")},
                    execution="cpu",
                ),
            )
            _assert_tables_equal_strict(self, p_auto, ma.project(tbl, {"out": expr_10}, execution="cpu"))
            _assert_tables_equal_strict(self, f_auto, ma.filter_expr(tbl, ma.col("a") > 0, execution="cpu"))
            self.assertEqual(int(cnt.value), int(np.sum(tbl["k"].to_numpy() < 250)))

    def test_metal_large_workloads_route_to_gpu_and_match_cpu_bit_for_bit(self):
        if not ma.get_context().metal:
            self.skipTest("Metal backend is not enabled in this build")

        rng = np.random.default_rng(603)
        n300 = 300_000
        k300 = rng.integers(0, 4_096, size=n300, dtype=np.int64)
        a300 = rng.integers(-10_000, 10_000, size=n300, dtype=np.int64)
        b300 = rng.integers(-10_000, 10_000, size=n300, dtype=np.int64)
        tbl300 = pa.table({"k": pa.array(k300), "a": pa.array(a300), "b": pa.array(b300)})

        r_keys = np.arange(n300, dtype=np.int64)
        rng.shuffle(r_keys)
        right300 = pa.table({"k": pa.array(r_keys), "rv": pa.array(np.arange(n300, dtype=np.int64) * 7)})

        with _ScopedContext(storage=f.METAL_STORAGE) as ctx, _override_global_context(ctx):
            # 1. Sort at 300,000 >= 262,144
            b0 = ctx.counters()
            s_auto = ma.sort_indices(tbl300["a"], execution="auto")
            a0 = ctx.counters()
            self.assertGreater(a0["gpu_operations"], b0["gpu_operations"], "Sort 300k should route to GPU")
            self.assertGreater(a0["gpu_dispatches"], b0["gpu_dispatches"])
            np.testing.assert_array_equal(s_auto, ma.sort_indices(tbl300["a"], execution="cpu"))

            # 2. Join at 300,000 >= 262,144
            b1 = ctx.counters()
            j_auto = ma.join(tbl300, right300, on="k", how="left", uniqueness="build_unique", execution="auto")
            a1 = ctx.counters()
            self.assertGreater(a1["gpu_operations"], b1["gpu_operations"], "Join 300k should route to GPU")
            self.assertGreater(a1["gpu_dispatches"], b1["gpu_dispatches"])
            _assert_tables_equal_strict(
                self, j_auto, ma.join(tbl300, right300, on="k", how="left", uniqueness="build_unique", execution="cpu")
            )

            # 3. Factorize at 300,000 >= 262,144 on int64
            with contextlib.ExitStack() as stack:
                ntbl = _c_import_table(ctx, stack, tbl300)
                fopts = f.FactorizeOptions(
                    c.sizeof(f.FactorizeOptions), f.ARROW_ABI_VERSION, f.FACTORIZE_SORTED, f.NULLS_MASK, f.EQUIVALENCE_NUMERIC, 0
                )
                col_zero = c.c_int64(0)
                res_auto = f.TableFactorizeResult()
                b2 = ctx.counters()
                ctx.check(ctx.lib.ma_table_factorize(ctx.handle, ntbl, c.byref(col_zero), 1, c.byref(fopts), f.AUTO, c.byref(res_auto)))
                a2 = ctx.counters()
                stack.callback(ctx.release, "column", res_auto.codes)
                stack.callback(ctx.release, "table", res_auto.uniques)
                stack.callback(ctx.release, "column", res_auto.representatives)
                self.assertGreater(a2["gpu_operations"], b2["gpu_operations"], "Factorize 300k should route to GPU")

                res_cpu = f.TableFactorizeResult()
                ctx.check(ctx.lib.ma_table_factorize(ctx.handle, ntbl, c.byref(col_zero), 1, c.byref(fopts), f.CPU, c.byref(res_cpu)))
                stack.callback(ctx.release, "column", res_cpu.codes)
                stack.callback(ctx.release, "table", res_cpu.uniques)
                stack.callback(ctx.release, "column", res_cpu.representatives)
                _assert_arrays_equal_strict(self, ctx.export_column(res_auto.codes), ctx.export_column(res_cpu.codes))
                _assert_arrays_equal_strict(self, ctx.export_column(res_auto.representatives), ctx.export_column(res_cpu.representatives))

            # 4. GroupReduce at 300,000 >= 262,144 (5 aggregates => complexity >= 3)
            aggs5 = {
                "c_all": ("*", "count_all"),
                "c_a": ("a", "count"),
                "sum_a": ("a", "sum"),
                "min_a": ("a", "min"),
                "max_b": ("b", "max"),
            }
            b3 = ctx.counters()
            g_auto = ma.group_aggregate(tbl300, "k", aggs5, order="sorted", execution="auto")
            a3 = ctx.counters()
            self.assertGreater(a3["gpu_operations"], b3["gpu_operations"], "GroupReduce 300k (5 aggs) should route to GPU")
            self.assertGreater(a3["gpu_dispatches"], b3["gpu_dispatches"])
            _assert_tables_equal_strict(self, g_auto, ma.group_aggregate(tbl300, "k", aggs5, order="sorted", execution="cpu"))

            # 5. Project at 300,000 >= 262,144 (12 non-leaf arithmetic ops => complexity >= 6)
            heavy_expr = (
                ((ma.col("a") * 3 + ma.col("b")) - (ma.col("a") - 7)) * 2
                + (ma.col("b") * 5 - 11)
                + (ma.col("a") + ma.col("b") + 13)
            )
            b4 = ctx.counters()
            p_auto = ma.project(tbl300, {"res": heavy_expr}, execution="auto")
            a4 = ctx.counters()
            self.assertGreater(a4["gpu_operations"], b4["gpu_operations"], "Project 300k (12 ops) should route to GPU")
            self.assertGreater(a4["gpu_dispatches"], b4["gpu_dispatches"])
            _assert_tables_equal_strict(self, p_auto, ma.project(tbl300, {"res": heavy_expr}, execution="cpu"))

            # 6. Select (filter_expr) at 550,000 >= 524,288
            n550 = 550_000
            tbl550 = pa.table(
                {
                    "x": pa.array(rng.integers(-1_000, 1_000, size=n550, dtype=np.int64)),
                    "y": pa.array(rng.integers(-1_000, 1_000, size=n550, dtype=np.int64)),
                }
            )
            b5 = ctx.counters()
            fe_auto = ma.filter_expr(tbl550, ma.col("x") + ma.col("y") > 200, execution="auto")
            a5 = ctx.counters()
            self.assertGreater(a5["gpu_operations"], b5["gpu_operations"], "Select 550k should route to GPU")
            self.assertGreater(a5["gpu_dispatches"], b5["gpu_dispatches"])
            _assert_tables_equal_strict(self, fe_auto, ma.filter_expr(tbl550, ma.col("x") + ma.col("y") > 200, execution="cpu"))

            # 7. Scan (ma_chunked_count_where) at 1,100,000 >= 1,048,576
            n1100 = 1_100_000
            scan_arr = pa.array(rng.integers(-500, 500, size=n1100, dtype=np.int64))
            with contextlib.ExitStack() as stack:
                h_scan, _ = ctx.import_chunked(pa.chunked_array([scan_arr]))
                stack.callback(ctx.release, "chunked", h_scan)
                popts = f.PredicateOptions(c.sizeof(f.PredicateOptions), f.ARROW_ABI_VERSION, f.COMPARE_GE, 0, 100)
                cnt_auto = c.c_uint64(0)
                cnt_cpu = c.c_uint64(0)
                b6 = ctx.counters()
                ctx.check(ctx.lib.ma_chunked_count_where(ctx.handle, h_scan, c.byref(popts), f.AUTO, c.byref(cnt_auto)))
                a6 = ctx.counters()
                self.assertGreater(a6["gpu_operations"], b6["gpu_operations"], "Scan 1.1M should route to GPU")
                self.assertGreater(a6["gpu_dispatches"], b6["gpu_dispatches"])
                ctx.check(ctx.lib.ma_chunked_count_where(ctx.handle, h_scan, c.byref(popts), f.CPU, c.byref(cnt_cpu)))
                self.assertEqual(cnt_auto.value, cnt_cpu.value)

    def test_metal_async_gpu_pipeline_continuation_at_65536_rows(self):
        if not ma.get_context().metal:
            self.skipTest("Metal backend is not enabled in this build")

        # 65,536 rows is >= kAsyncPipelineMinRows (32,768) and < host-ready Select threshold (524,288).
        n = 65_536
        rng = np.random.default_rng(604)
        x_np = rng.uniform(0.0, 100.0, size=n)
        y_np = rng.integers(0, 10_000, size=n, dtype=np.int64)
        schema_in = pa.schema([pa.field("x", pa.float64(), nullable=False), pa.field("y", pa.int64(), nullable=False)])
        pa_in = pa.Table.from_arrays([pa.array(x_np, from_pandas=False), pa.array(y_np)], schema=schema_in)

        # Compile projection: z = x * 2.0 + 1.0, w = y + 5 (non-nullable, non-erroring -> commit_async!)
        p_nodes, p_memo = [], {}
        slots = {"x": 0, "y": 1}
        r_z = relational._compile_expr(ma.col("x") * 2.0 + 1.0, slots.__getitem__, p_nodes, p_memo)
        r_w = relational._compile_expr(ma.col("y") + 5, slots.__getitem__, p_nodes, p_memo)
        c_pnodes = (f.ExprNode * len(p_nodes))(*p_nodes)
        c_proots = (c.c_int64 * 2)(r_z, r_w)
        c_pnames = (c.c_char_p * 2)(b"z", b"w")
        wrap_opts = f.ProjectOptions(c.sizeof(f.ProjectOptions), f.ARROW_ABI_VERSION, f.OVERFLOW_WRAP, 0)

        # Compile filter_expr predicate on projected table: z > 100.0
        f_nodes, f_memo = [], {}
        f_root = relational._compile_expr(ma.col("z") > 100.0, {"z": 0, "w": 1}.__getitem__, f_nodes, f_memo)
        c_fnodes = (f.ExprNode * len(f_nodes))(*f_nodes)
        out_schema = pa.schema([pa.field("z", pa.float64(), nullable=False), pa.field("w", pa.int64(), nullable=False)])

        with _ScopedContext(storage=f.METAL_STORAGE) as ctx, _override_global_context(ctx), contextlib.ExitStack() as stack:
            in_tbl = _c_import_table(ctx, stack, pa_in, preserve_nullable=True)

            # Step 1: Produce async in-flight GPU table via ma_table_project(..., f.GPU)
            proj_tbl = c.c_void_p()
            ctx.check(
                ctx.lib.ma_table_project(
                    ctx.handle, in_tbl, c_pnodes, len(p_nodes), c_proots, c_pnames, 2,
                    c.byref(wrap_opts), f.GPU, c.byref(proj_tbl),
                )
            )
            stack.callback(ctx.release, "table", proj_tbl.value)

            # Step 2: Immediately chain ma_table_filter_expr(..., f.AUTO) WITHOUT host-reading proj_tbl!
            before_async = ctx.counters()
            filt_async = c.c_void_p()
            ctx.check(
                ctx.lib.ma_table_filter_expr(
                    ctx.handle, proj_tbl.value, c_fnodes, len(f_nodes), f_root, f.DROP,
                    c.byref(wrap_opts), f.AUTO, c.byref(filt_async),
                )
            )
            stack.callback(ctx.release, "table", filt_async.value)
            after_async = ctx.counters()
            self.assertEqual(
                after_async["gpu_operations"],
                before_async["gpu_operations"] + 1,
                "In-flight async GPU table at 65,536 rows must chain onto GPU under AUTO",
            )

            got_async_pa = _c_export_table(ctx, filt_async.value, out_schema)

            # Step 3: Export proj_tbl to host so its buffers become host_ready, then re-run AUTO filter_expr:
            # at 65,536 < 524,288 host-ready rows, AUTO must now keep Select on the CPU!
            _ = _c_export_table(ctx, proj_tbl.value, out_schema)
            before_sync = ctx.counters()
            filt_sync = c.c_void_p()
            ctx.check(
                ctx.lib.ma_table_filter_expr(
                    ctx.handle, proj_tbl.value, c_fnodes, len(f_nodes), f_root, f.DROP,
                    c.byref(wrap_opts), f.AUTO, c.byref(filt_sync),
                )
            )
            stack.callback(ctx.release, "table", filt_sync.value)
            after_sync = ctx.counters()
            self.assertEqual(
                after_sync["gpu_operations"],
                before_sync["gpu_operations"],
                "Host-ready table at 65,536 rows (< 524,288) must stay on CPU under AUTO",
            )

            # Verify bit-for-bit parity against explicit CPU execution
            cpu_proj = ma.project(pa_in, {"z": ma.col("x") * 2.0 + 1.0, "w": ma.col("y") + 5}, overflow="wrap", execution="cpu")
            cpu_ref = ma.filter_expr(cpu_proj, ma.col("z") > 100.0, overflow="wrap", execution="cpu")
            _assert_tables_equal_strict(self, got_async_pa, cpu_ref, bit_exact_floats=True, msg="async GPU->AUTO parity")
            _assert_tables_equal_strict(
                self, _c_export_table(ctx, filt_sync.value, out_schema), cpu_ref, bit_exact_floats=True, msg="sync CPU AUTO parity"
            )

    def test_metal_auto_transparent_cpu_fallback_enotsup_and_tight_headroom(self):
        if not ma.get_context().metal:
            self.skipTest("Metal backend is not enabled in this build")

        rng = np.random.default_rng(605)

        with _ScopedContext(storage=f.METAL_STORAGE) as ctx, _override_global_context(ctx):
            # 1. 300,000-row pa.string() sort_indices & factorize: GPU -> ENOTSUP, AUTO -> transparent CPU OK
            n_str = 300_000
            vocab = np.array(["s_alpha", "s_beta", "s_gamma", "s_δ", ""], dtype=object)
            str_arr = pa.array(vocab[rng.integers(0, len(vocab), size=n_str)], type=pa.string())

            with self.assertRaises(NativeError) as sort_gpu_err:
                ma.sort_indices(str_arr, execution="gpu")
            self.assertEqual(sort_gpu_err.exception.status, f.ENOTSUP)

            s_auto = ma.sort_indices(str_arr, execution="auto")
            s_cpu = ma.sort_indices(str_arr, execution="cpu")
            np.testing.assert_array_equal(s_auto, s_cpu)

            with contextlib.ExitStack() as stack:
                h_str, _ = ctx.import_array(str_arr, pa.field("s", pa.string()))
                stack.callback(ctx.release, "column", h_str)
                fopts = f.FactorizeOptions(
                    c.sizeof(f.FactorizeOptions), f.ARROW_ABI_VERSION, f.FACTORIZE_SORTED, f.NULLS_MASK, f.EQUIVALENCE_BITWISE, 0
                )
                fres_gpu = f.FactorizeResult()
                st_gpu = ctx.lib.ma_column_factorize(ctx.handle, h_str, c.byref(fopts), f.GPU, c.byref(fres_gpu))
                self.assertEqual(st_gpu, f.ENOTSUP)

                fres_auto = f.FactorizeResult()
                ctx.check(ctx.lib.ma_column_factorize(ctx.handle, h_str, c.byref(fopts), f.AUTO, c.byref(fres_auto)))
                stack.callback(ctx.release, "column", fres_auto.codes)
                stack.callback(ctx.release, "column", fres_auto.uniques)
                stack.callback(ctx.release, "column", fres_auto.representatives)

                fres_cpu = f.FactorizeResult()
                ctx.check(ctx.lib.ma_column_factorize(ctx.handle, h_str, c.byref(fopts), f.CPU, c.byref(fres_cpu)))
                stack.callback(ctx.release, "column", fres_cpu.codes)
                stack.callback(ctx.release, "column", fres_cpu.uniques)
                stack.callback(ctx.release, "column", fres_cpu.representatives)

                _assert_arrays_equal_strict(self, ctx.export_column(fres_auto.codes), ctx.export_column(fres_cpu.codes))

            # 2. 550,000-element float64 segment_reduce: GPU -> ENOTSUP, AUTO -> transparent CPU OK
            n_seg = 550_000
            offsets = np.arange(0, n_seg + 1, 550, dtype=np.uint64)
            vals_f64 = rng.standard_normal(n_seg).astype(np.float64)
            with self.assertRaises(NativeError) as seg_err:
                primitives.segment_reduce(offsets, vals_f64, op="sum", context=ctx, execution="gpu")
            self.assertEqual(seg_err.exception.status, f.ENOTSUP)

            sr_auto, sr_auto_v = primitives.segment_reduce(offsets, vals_f64, op="sum", context=ctx, execution="auto")
            sr_cpu, sr_cpu_v = primitives.segment_reduce(offsets, vals_f64, op="sum", context=ctx, execution="cpu")
            self.assertIsNone(sr_auto_v)
            self.assertIsNone(sr_cpu_v)
            np.testing.assert_array_equal(sr_auto.view(np.uint64), sr_cpu.view(np.uint64))

        # 3a. Proactive headroom guard (< 512 KiB kMinGpuScratchHeadroomBytes):
        # 1,100,000 int64 rows on ma_chunked_count_where (CPU needs 0 bytes; GPU needs >= 512 KiB headroom).
        n_scan = 1_100_000
        scan_pa = pa.chunked_array([pa.array(rng.integers(0, 1000, size=n_scan, dtype=np.int64))])
        with _ScopedContext(storage=f.METAL_STORAGE) as probe_ctx:
            probe_ctx.check(probe_ctx.lib.ma_context_set_cache_limit(probe_ctx.handle, 0))
            h_probe, _ = probe_ctx.import_chunked(scan_pa)
            try:
                mi = probe_ctx.memory_info()
                scan_import_bytes = mi.total_bytes - mi.cached_bytes
            finally:
                probe_ctx.release("chunked", h_probe)

        with _ScopedContext(storage=f.METAL_STORAGE, memory_limit=scan_import_bytes + (128 << 10)) as tight_scan_ctx:
            tight_scan_ctx.check(tight_scan_ctx.lib.ma_context_set_cache_limit(tight_scan_ctx.handle, 0))
            h_scan, _ = tight_scan_ctx.import_chunked(scan_pa)
            try:
                popts = f.PredicateOptions(c.sizeof(f.PredicateOptions), f.ARROW_ABI_VERSION, f.COMPARE_LT, 0, 500)
                cnt_out = c.c_uint64(0)
                b_cnt = tight_scan_ctx.counters()
                tight_scan_ctx.check(
                    tight_scan_ctx.lib.ma_chunked_count_where(
                        tight_scan_ctx.handle, h_scan, c.byref(popts), f.AUTO, c.byref(cnt_out)
                    )
                )
                a_cnt = tight_scan_ctx.counters()
                self.assertEqual(a_cnt["gpu_operations"], b_cnt["gpu_operations"])
                self.assertEqual(int(cnt_out.value), int(np.sum(scan_pa.to_numpy() < 500)))
            finally:
                tight_scan_ctx.release("chunked", h_scan)

        # 3b. Reactive EOOM fallback (headroom >= 512 KiB, GPU scratch raises MA_EOOM, AUTO falls back to CPU):
        # 600,000 int32 permutation: CPU needs ~2.48 MB (75 KB bitmap + 2.4 MB output); GPU needs ~4.9 MB.
        n_perm = 600_000
        perm_np = np.arange(n_perm, dtype=np.int32)
        rng.shuffle(perm_np)
        perm_pa = pa.array(perm_np)

        with _ScopedContext(storage=f.METAL_STORAGE) as probe_ctx2:
            probe_ctx2.check(probe_ctx2.lib.ma_context_set_cache_limit(probe_ctx2.handle, 0))
            h_p2, _ = probe_ctx2.import_array(perm_pa, pa.field("p", pa.int32()))
            try:
                out_p2 = c.c_void_p()
                probe_ctx2.check(
                    probe_ctx2.lib.ma_column_invert_permutation(probe_ctx2.handle, h_p2, f.CPU, c.byref(out_p2))
                )
                try:
                    cpu_exact_peak = probe_ctx2.memory_info().peak_bytes
                finally:
                    probe_ctx2.release("column", out_p2.value)
            finally:
                probe_ctx2.release("column", h_p2)

        with _ScopedContext(storage=f.METAL_STORAGE, memory_limit=cpu_exact_peak) as tight_perm_ctx:
            tight_perm_ctx.check(tight_perm_ctx.lib.ma_context_set_cache_limit(tight_perm_ctx.handle, 0))
            h_perm, _ = tight_perm_ctx.import_array(perm_pa, pa.field("p", pa.int32()))
            try:
                out_gpu = c.c_void_p()
                st_eoom = tight_perm_ctx.lib.ma_column_invert_permutation(
                    tight_perm_ctx.handle, h_perm, f.GPU, c.byref(out_gpu)
                )
                self.assertEqual(st_eoom, f.EOOM)

                out_auto = c.c_void_p()
                tight_perm_ctx.check(
                    tight_perm_ctx.lib.ma_column_invert_permutation(
                        tight_perm_ctx.handle, h_perm, f.AUTO, c.byref(out_auto)
                    )
                )
                try:
                    got_inv = tight_perm_ctx.export_column(out_auto.value).to_numpy(zero_copy_only=False)
                finally:
                    tight_perm_ctx.release("column", out_auto.value)

                exp_inv = np.empty(n_perm, dtype=np.int32)
                exp_inv[perm_np] = np.arange(n_perm, dtype=np.int32)
                np.testing.assert_array_equal(got_inv, exp_inv)
            finally:
                tight_perm_ctx.release("column", h_perm)


if __name__ == "__main__":
    unittest.main()
