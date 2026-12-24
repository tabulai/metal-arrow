"""Direct C ABI checks for ma_table_group_aggregate, ma_table_top_k, and ma_table_project."""
import ctypes as c
import math
import random
import unittest

import pyarrow as pa

from test_native_arrow import ArrowSchema
from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, EOVERFLOW, GPU
from test_native_table import (
    AggSpec,
    ExprNode,
    GroupAggregateOptions,
    NativeTableCase,
    ProjectOptions,
    SortKey,
    TopKOptions,
)

EXPR_COLUMN = 0
EXPR_CAST_INT64 = 6
EXPR_SUB = 9

AGG_COUNT_ALL = 0
AGG_COUNT_VALID = 1
AGG_SUM = 2
AGG_MIN = 3
AGG_MAX = 4
AGG_FIRST = 12
AGG_LAST = 13

DESCENDING = 1
GROUP_DROP_NULL_KEYS = 1
TOP_K_DROP_NULL_ORDER = 2


def split_slices(values, cut):
    pieces = (values[:cut], [], values[cut:])
    return pa.chunked_array([pa.array([None, *part], type=pa.int64()).slice(1) for part in pieces])


def expr_node(op, lhs=-1, rhs=-1, bits=0):
    return ExprNode(c.sizeof(ExprNode), 1, op, 0, lhs, rhs, bits)


def agg_spec(op, col):
    return AggSpec(c.sizeof(AggSpec), 1, op, 0, col, -1)


def group_opts(order=0, overflow=0, flags=GROUP_DROP_NULL_KEYS, max_card=0):
    return GroupAggregateOptions(c.sizeof(GroupAggregateOptions), 1, order, overflow, 1, flags, max_card)


class GroupSumTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ptr = c.c_void_p
        cls.lib.ma_context_execution_info.argtypes = [ptr, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int
        cls.lib.ma_context_set_cache_limit.argtypes = [ptr, c.c_uint64]
        cls.lib.ma_context_set_cache_limit.restype = c.c_int
        cls.lib.ma_buffer_zeros.argtypes = [ptr, c.c_uint64, c.POINTER(ptr)]
        cls.lib.ma_buffer_zeros.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [ptr]
        cls.lib.ma_buffer_release.restype = None

    def dispatches(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info.gpu_dispatches

    def chunked_col(self, data, dtype, cut=None):
        if cut is None:
            arrays = [pa.array(data, type=dtype)]
        else:
            pad = False if pa.types.is_boolean(dtype) else 0
            arrays = [pa.array([pad, *piece], type=dtype).slice(1) for piece in (data[:cut], [], data[cut:])]
        return pa.chunked_array(arrays, type=dtype)

    def make_table(self, fields, handles, num_rows):
        schema = ArrowSchema()
        pa.schema(fields)._export_to_c(c.addressof(schema))
        out = c.c_void_p()
        try:
            self.ok(self.lib.ma_table_create(
                self.context, c.byref(schema), (c.c_void_p * len(handles))(*handles),
                len(handles), num_rows, c.byref(out)))
        finally:
            if schema.release:
                c.CFUNCTYPE(None, c.POINTER(ArrowSchema))(schema.release)(c.byref(schema))
        self.tables.append(out.value)
        return out.value

    def test_single_code_tiles_signed_carries_first_seen_and_nulls(self):
        n = 12197
        c_key = c.c_int64(0)
        spec = agg_spec(AGG_SUM, 1)
        name = c.c_char_p(b"sum")
        # Domains of up to 128 codes and larger ones have kernels of their own for each key width.
        for dtype, last, domain in [(pa.int8(), 119, 120), (pa.int8(), 119, 256), (pa.int16(), 119, 120),
                                    (pa.int16(), 255, 256), (pa.int32(), 119, 120), (pa.int32(), 255, 256)]:
            for fragmented in (False, True):
                keys = ([last, 0, 3, 1] * (n // 4 + 1))[:n]
                values = [2**31 - 1 if k in (last, 1) else -(2**31) for k in keys]
                if fragmented:
                    keys[::9] = [None] * len(keys[::9])
                    values = [None if k == 1 or i % 7 == 0 else v for i, (k, v) in enumerate(zip(keys, values))]
                expected = {}
                for k, v in zip(keys, values):
                    if k is not None:
                        expected[k] = expected.get(k, 0) + (v or 0)
                tbl = pa.table({
                    "k": self.chunked_col(keys, dtype, 137 if fragmented else None),
                    "v": self.chunked_col(values, pa.int32(), 4095 if fragmented else None),
                })
                ntbl = self.native_table(tbl)
                opts = group_opts(order=0, max_card=domain)
                for mode in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                    out = c.c_void_p()
                    before = self.dispatches()
                    self.ok(self.lib.ma_table_group_aggregate(
                        self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                        c.byref(opts), mode, c.byref(out)))
                    self.tables.append(out.value)
                    self.assertEqual(self.dispatches() - before, int(mode == GPU))
                    got, _ = self.read_stream(out.value)
                    self.assertEqual((got["k"].type, got["sum"].type), (dtype, pa.int64()))
                    self.assertEqual(list(zip(got["k"].to_pylist(), got["sum"].to_pylist())), list(expected.items()))

    def test_single_code_explicit_domain_rejections(self):
        c_key = c.c_int64(0)
        spec = agg_spec(AGG_SUM, 1)
        name = c.c_char_p(b"sum")
        for mode in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            for raw, values, cardinality in [([-1, 0], [5, 8], 256), ([0, 255], [3, None], 255)]:
                ntbl = self.native_table(pa.table({
                    "k": pa.array(raw, pa.int16()),
                    "v": pa.array(values, pa.int32()),
                }))
                opts = group_opts(order=0, max_card=cardinality)
                out = c.c_void_p(7)
                self.assertEqual(self.lib.ma_table_group_aggregate(
                    self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                    c.byref(opts), mode, c.byref(out)), EINVAL)
                self.assertEqual(out.value, 7)

    def compare_range(self, keys, a, b, cardinality, fragmented=False):
        groups = {}
        for key, x, y in zip(keys, a, b, strict=True):
            if key is not None:
                maxima, minima = groups.setdefault(key, ([], []))
                if x is not None:
                    maxima.append(x)
                if y is not None:
                    minima.append(y)
        codes = sorted(groups)
        expected = [max(xs) - min(ys) if xs and ys else None for xs, ys in (groups[k] for k in codes)]

        tbl = pa.table({
            "k": self.chunked_col(keys, pa.int32(), len(keys) // 7 if fragmented else None),
            "a": self.chunked_col(a, pa.int32(), len(keys) // 3 if fragmented else None),
            "b": self.chunked_col(b, pa.int32(), len(keys) // 2 if fragmented else None),
        })
        ntbl = self.native_table(tbl)
        c_key = c.c_int64(0)
        aggs = (AggSpec * 2)(agg_spec(AGG_MAX, 1), agg_spec(AGG_MIN, 2))
        agg_names = (c.c_char_p * 2)(b"hi", b"lo")
        opts = group_opts(order=1, max_card=cardinality)

        nodes = (ExprNode * 6)(
            expr_node(EXPR_COLUMN, 0),
            expr_node(EXPR_COLUMN, 1),
            expr_node(EXPR_COLUMN, 2),
            expr_node(EXPR_CAST_INT64, 1),
            expr_node(EXPR_CAST_INT64, 2),
            expr_node(EXPR_SUB, 3, 4),
        )
        roots = (c.c_int64 * 2)(0, 5)
        proj_names = (c.c_char_p * 2)(b"k", b"diff")
        proj_opts = ProjectOptions(c.sizeof(ProjectOptions), 1, 0, 0)

        for route in ([CPU, AUTO, GPU] if self.storage_kind == 2 else [CPU, AUTO]):
            with self.subTest(route=route, rows=len(keys), fragmented=fragmented):
                grouped = c.c_void_p(7)
                before = self.dispatches()
                self.ok(self.lib.ma_table_group_aggregate(
                    self.context, ntbl, c.byref(c_key), 1, aggs, agg_names, 2,
                    c.byref(opts), route, c.byref(grouped)))
                self.tables.append(grouped.value)
                self.assertEqual(self.dispatches() > before, route == GPU and bool(keys))

                projected = c.c_void_p(11)
                self.ok(self.lib.ma_table_project(
                    self.context, grouped.value, nodes, 6, roots, proj_names, 2,
                    c.byref(proj_opts), route, c.byref(projected)))
                self.tables.append(projected.value)
                got, _ = self.read_stream(projected.value)
                self.assertEqual((got["k"].type, got["diff"].type), (pa.int32(), pa.int64()))
                self.assertEqual(got["k"].null_count, 0)
                self.assertEqual(got["k"].to_pylist(), codes)
                self.assertEqual(got["diff"].to_pylist(), expected)

    def test_range_exact_differences_and_independent_nulls(self):
        low, high = -(1 << 31), (1 << 31) - 1
        self.compare_range([3, 3, 1, 2, 0, 4, 1, None, 5, 5],
                           [low, None, high, None, 4, None, None, high, -1, None],
                           [None, high, None, None, None, 9, low, low, None, 8], 9, fragmented=True)
        self.compare_range([], [], [], 1)
        self.compare_range([None, None], [high, None], [None, low], 4)
        self.compare_range([(1 << 20) - 1, 0], [high, low], [low, high], 1 << 20)

    def test_range_hot_codes_and_mixed_bitmap_across_tiles(self):
        rng = random.Random(793)
        n, cardinality = 8189, 519
        keys = [i % cardinality if i < cardinality or i % 5 else 3 for i in range(n)]
        a = [rng.randrange(-(1 << 31), 1 << 31) for _ in keys]
        b = [rng.randrange(-(1 << 31), 1 << 31) for _ in keys]
        self.compare_range(keys, a, b, cardinality)
        self.compare_range([None if k % 5 == 0 else k for k in keys],
                           [None if k % 7 < 2 else x for k, x in zip(keys, a)],
                           [None if k % 3 == 0 else x for k, x in zip(keys, b)], cardinality, fragmented=True)

    def test_range_budget_rollback_and_retry(self):
        self.context = self.new_context(16 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        ntbl = self.native_table(pa.table({
            "k": pa.array([2, 0, 2], pa.int32()),
            "b": pa.array([None, None, -3], pa.int32()),
        }))
        ready = self.memory()
        c_key = c.c_int64(0)
        aggs = (AggSpec * 2)(agg_spec(AGG_MAX, 0), agg_spec(AGG_MIN, 1))
        names = (c.c_char_p * 2)(b"hi", b"lo")
        opts = group_opts(order=1, max_card=65536)
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            out = c.c_void_p(7)
            blocker = c.c_void_p()
            self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64, c.byref(blocker)))
            try:
                pinned = self.memory()
                self.assertEqual(self.lib.ma_table_group_aggregate(
                    self.context, ntbl, c.byref(c_key), 1, aggs, names, 2,
                    c.byref(opts), route, c.byref(out)), EOOM, self.diagnostic())
                self.assertEqual(out.value, 7)
                self.assertEqual(self.memory().total, pinned.total)
            finally:
                self.lib.ma_buffer_release(blocker)
            self.ok(self.lib.ma_table_group_aggregate(
                self.context, ntbl, c.byref(c_key), 1, aggs, names, 2,
                c.byref(opts), route, c.byref(out)))
            got, batches = self.read_stream(out.value)
            self.assertEqual(got.to_pydict(), {"k": [0, 2], "hi": [0, 2], "lo": [None, -3]})
            del got, batches
            self.lib.ma_table_release(out.value)
            self.assertEqual(self.memory().total, ready.total)

    def compare_top2(self, keys, values, cardinality, fragmented=False):
        eligible = {}
        for i, (key, value) in enumerate(zip(keys, values, strict=True)):
            if key is not None and value is not None and not math.isnan(value):
                eligible.setdefault(key, []).append(i)
        expected_idx = [i for key in sorted(eligible)
                        for i in sorted(eligible[key], key=values.__getitem__, reverse=True)[:2]]

        tbl = pa.table({
            "k": self.chunked_col(keys, pa.int32(), len(keys) // 3 if fragmented else None),
            "v": self.chunked_col(values, pa.float64(), len(values) // 2 if fragmented else None),
            "pos": self.chunked_col(list(range(len(keys))), pa.uint64(), len(keys) // 5 if fragmented else None),
        })
        ntbl = self.native_table(tbl)
        c_grp = c.c_int64(0)
        order_key = SortKey(1, DESCENDING, 0)
        opts = TopKOptions(
            c.sizeof(TopKOptions), 1, 1, 0, 1,
            GROUP_DROP_NULL_KEYS | TOP_K_DROP_NULL_ORDER, 2, cardinality
        )
        for execution in ([CPU, AUTO, GPU] if self.storage_kind == 2 else [CPU, AUTO]):
            with self.subTest(n=len(keys), fragmented=fragmented, execution=execution):
                out = c.c_void_p(7)
                before = self.dispatches()
                self.ok(self.lib.ma_table_top_k(
                    self.context, ntbl, c.byref(c_grp), 1, c.byref(order_key), 1,
                    c.byref(opts), execution, c.byref(out)))
                self.tables.append(out.value)
                self.assertEqual(self.dispatches() > before, execution == GPU and bool(keys))
                got, _ = self.read_stream(out.value)
                self.assertEqual(got["pos"].to_pylist(), expected_idx)

    def test_top2_duplicates_special_values_and_independent_slices(self):
        tiny = math.nextafter(0.0, 1.0)
        keys = [3, 1, 3, 1, 0, 0, 0, None, 2, 2, 2, 4, 0, 3, 3, 5, 6, 6, 6, 7, 7, 7]
        values = [1.0, None, math.nextafter(1.0, 2.0), math.nan, -0.0, +0.0, -0.0, math.inf,
                  -math.inf, -3.0, -math.inf, 0.0, -2.0, math.inf, math.inf, -math.nan,
                  -tiny, 0.0, tiny, -1.0, math.nextafter(-1.0, 0.0), math.nextafter(-1.0, -2.0)]
        self.compare_top2(keys, values, 11, fragmented=True)
        self.compare_top2([], [], 1)
        self.compare_top2([None, 0, 1], [math.inf, math.nan, None], 2)

    def test_top2_contended_ties_and_distinct_float64_low_words(self):
        rng = random.Random(245)
        keys = [9 if i % 3 else rng.randrange(11) for i in range(8237)]
        values = [1.0 + rng.randrange(7) * math.ulp(1.0) for _ in keys]
        self.compare_top2(keys, values, 12)
        self.compare_top2(keys, values, 12, fragmented=True)
        varied = [math.ldexp(v, rng.randrange(-1022, 1024)) * rng.choice((-1, 1)) for v in values]
        self.compare_top2(keys, varied, 12)

    def test_top2_maximum_domain_and_compaction_across_tiles(self):
        cardinality = 1 << 20
        self.compare_top2([cardinality - 1, 1, cardinality - 1], [-math.inf, 0.0, math.inf], cardinality)

        card2 = 519
        keys = list(reversed(range(card2)))
        values = [None if code % 3 == 0 else -float(code) for code in keys]
        for code in range(2, card2, 3):
            keys.append(code)
            values.append(float(code))
        self.compare_top2(keys, values, card2, fragmented=True)

    def test_top2_rejections_and_budget_rollback(self):
        ntbl_bad_neg = self.native_table(pa.table({"k": pa.array([0, -1], pa.int32()), "v": pa.array([1.5, 2.0])}))
        ntbl_bad_hi = self.native_table(pa.table({"k": pa.array([0, 2], pa.int32()), "v": pa.array([1.5, math.nan])}))
        c_grp = c.c_int64(0)
        order_key = SortKey(1, DESCENDING, 0)
        opts2 = TopKOptions(c.sizeof(TopKOptions), 1, 1, 0, 1, GROUP_DROP_NULL_KEYS | TOP_K_DROP_NULL_ORDER, 2, 2)
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            for bad in (ntbl_bad_neg, ntbl_bad_hi):
                out = c.c_void_p(17)
                self.assertEqual(self.lib.ma_table_top_k(
                    self.context, bad, c.byref(c_grp), 1, c.byref(order_key), 1,
                    c.byref(opts2), route, c.byref(out)), EINVAL)
                self.assertEqual(out.value, 17)

        self.context = self.new_context(16 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        ntbl = self.native_table(pa.table({
            "k": pa.array([2, 0, 2], pa.int32()),
            "v": pa.array([3.0, -4.0, 7.0], pa.float64()),
        }))
        ready = self.memory()
        opts_big = TopKOptions(
            c.sizeof(TopKOptions), 1, 1, 0, 1, GROUP_DROP_NULL_KEYS | TOP_K_DROP_NULL_ORDER, 2, 65536
        )
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            out = c.c_void_p(17)
            blocker = c.c_void_p()
            self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64, c.byref(blocker)))
            try:
                pinned = self.memory()
                self.assertEqual(self.lib.ma_table_top_k(
                    self.context, ntbl, c.byref(c_grp), 1, c.byref(order_key), 1,
                    c.byref(opts_big), execution, c.byref(out)), EOOM)
                self.assertEqual(out.value, 17)
                self.assertEqual(self.memory().total, pinned.total)
            finally:
                self.lib.ma_buffer_release(blocker)
            self.ok(self.lib.ma_table_top_k(
                self.context, ntbl, c.byref(c_grp), 1, c.byref(order_key), 1,
                c.byref(opts_big), execution, c.byref(out)))
            got, batches = self.read_stream(out.value)
            self.assertEqual(got.to_pydict(), {"k": [0, 2, 2], "v": [-4.0, 7.0, 3.0]})
            del got, batches
            self.lib.ma_table_release(out.value)
            self.assertEqual(self.memory().total, ready.total)

    def compare_i64_sum(self, keys, values):
        tbl = pa.table({
            "key": split_slices(keys, len(keys) // 3),
            "amount": split_slices(values, len(values) // 2),
        })
        ntbl = self.native_table(tbl)
        expected = {}
        for key, value in zip(keys, values, strict=True):
            if key is not None:
                expected[key] = expected.get(key, 0) + (0 if value is None else value)
        c_key = c.c_int64(0)
        spec = agg_spec(AGG_SUM, 1)
        name = c.c_char_p(b"sum")
        for mode in (0, 1):
            wrapped = [((v + (1 << 63)) % (1 << 64)) - (1 << 63) for v in expected.values()]
            overflow = mode == 0 and wrapped != list(expected.values())
            for execution in ([CPU, AUTO, GPU] if self.storage_kind == 2 else [CPU, AUTO]):
                with self.subTest(mode=mode, execution=execution, n=len(keys)):
                    opts = group_opts(order=0, overflow=mode)
                    out = c.c_void_p(7)
                    before = self.dispatches()
                    status = self.lib.ma_table_group_aggregate(
                        self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                        c.byref(opts), execution, c.byref(out))
                    self.assertEqual(self.dispatches() > before, execution == GPU and bool(keys))
                    if overflow:
                        self.assertEqual(status, EOVERFLOW, self.diagnostic())
                        self.assertEqual(out.value, 7)
                        continue
                    self.ok(status)
                    self.tables.append(out.value)
                    got, _ = self.read_stream(out.value)
                    self.assertEqual(got["key"].to_pylist(), list(expected))
                    self.assertEqual(got["sum"].to_pylist(), wrapped)

    def test_empty_all_null_and_extremes_checked_and_wrapping(self):
        self.compare_i64_sum([], [])
        self.compare_i64_sum([None, None, None], [1, 2, 3])
        self.compare_i64_sum([9, 1, None, 3, 9, 1, 3], [None, None, 8, -1, None, 2, None])
        low, high = -(1 << 63), (1 << 63) - 1
        for a, b in [(17, 9), (high, low)]:
            keys = [a, b, a, b, a, b]
            self.compare_i64_sum(keys, [high, low, 1, -1, -1, 1])
            self.compare_i64_sum(keys, [high, low, 1, -1, 1, -1])
            self.compare_i64_sum([a] * 32 + [b] * 32, [high] * 32 + [low] * 32)

    def test_many_threadgroups_and_sparse_high_cardinality_resizes(self):
        rng = random.Random(916)
        keys = [None if i % 41 == 0 else (17 if i % 13 else rng.randrange(256)) for i in range(48_000)]
        values = [rng.choice([None, (1 << 62) + 7, -(1 << 62), (1 << 32) - 1, -1, 29]) for _ in keys]
        self.compare_i64_sum(keys, values)
        self.compare_i64_sum([None if k is None else -(k + 2) for k in keys], values)

        rng2 = random.Random(74)
        base = [i * (1 << 39) - (1 << 60) for i in range(8191)]
        rng2.shuffle(base)
        skeys = base + list(reversed(base)) + base[13::19]
        svals = [None if i % 7 == 0 else i % 103 - 51 for i in range(len(skeys))]
        self.compare_i64_sum(skeys, svals)

    def test_budget_rollback_after_scratch_growth_and_same_context_retry(self):
        self.context = self.new_context(8 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        source = [i * 4099 - 2000 for i in range(5000)]
        ntbl = self.native_table(pa.table({"key": split_slices(source, 47)}))
        c_key = c.c_int64(0)
        spec = agg_spec(AGG_SUM, 0)
        name = c.c_char_p(b"sum")
        opts = group_opts(order=0, overflow=0)
        ready = self.memory()
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            with self.subTest(route=route):
                blocker = c.c_void_p()
                self.ok(self.lib.ma_buffer_zeros(
                    self.context, ready.limit - ready.total - 65536 - 64, c.byref(blocker)))
                out = c.c_void_p(7)
                try:
                    pinned = self.memory()
                    before = self.dispatches()
                    status = self.lib.ma_table_group_aggregate(
                        self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                        c.byref(opts), route, c.byref(out))
                    self.assertEqual(status, EOOM, self.diagnostic())
                    self.assertEqual(out.value, 7)
                    self.assertEqual(self.dispatches() > before, route == GPU)
                    after = self.memory()
                    self.assertEqual((after.owned, after.reserved, after.total, after.allocation_count),
                                     (pinned.owned, pinned.reserved, pinned.total, pinned.allocation_count))
                finally:
                    self.lib.ma_buffer_release(blocker)
                self.ok(self.lib.ma_table_group_aggregate(
                    self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                    c.byref(opts), route, c.byref(out)))
                got, batches = self.read_stream(out.value)
                self.assertEqual(got["key"].to_pylist(), source)
                self.assertEqual(got["sum"].to_pylist(), source)
                del got, batches
                self.lib.ma_table_release(out.value)
                self.assertEqual(self.memory().total, ready.total)

    def test_code_pair_last_slot_and_contended_signed_carries(self):
        c_keys = (c.c_int64 * 2)(0, 1)
        spec = agg_spec(AGG_SUM, 2)
        name = c.c_char_p(b"sum")
        opts = group_opts(order=0)

        max_tbl = self.native_table(pa.table({
            "a": pa.array([255, 0, 255, 255], type=pa.int16()),
            "b": pa.array([255, 0, 254, 255], type=pa.int16()),
            "v": pa.array([2, 3, 5, 7], type=pa.int32()),
        }))
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            out = c.c_void_p()
            self.ok(self.lib.ma_table_group_aggregate(
                self.context, max_tbl, c_keys, 2, c.byref(spec), c.byref(name), 1,
                c.byref(opts), execution, c.byref(out)))
            self.tables.append(out.value)
            got, _ = self.read_stream(out.value)
            self.assertEqual(got.to_pydict(), {"a": [255, 0, 255], "b": [255, 0, 254], "sum": [9, 3, 5]})

        pairs = [(3, 2), (0, 5), (3, 1), (1, 3)]
        n = 16_411
        high, low = (1 << 31) - 1, -(1 << 31)
        for width0, width1, fragmented in [
            (pa.int8(), pa.int8(), False),
            (pa.int16(), pa.int16(), False),
            (pa.int32(), pa.int32(), False),
            (pa.int16(), pa.int8(), True),
        ]:
            left, right, amounts = [], [], []
            expected = {}
            for i in range(n):
                a, b = pairs[i % len(pairs)]
                val = (high, low, high if i % 8 == 2 else low, 0)[i % 4]
                if fragmented:
                    if i > 4 and i % 19 == 0:
                        a = None
                    if i > 4 and i % 31 == 0:
                        b = None
                    if i % 4 == 3 or i % 29 == 0:
                        val = None
                left.append(a)
                right.append(b)
                amounts.append(val)
                if a is not None and b is not None:
                    expected[a, b] = expected.get((a, b), 0) + (val or 0)
            self.assertGreater(expected[3, 2], 1 << 32)
            self.assertLess(expected[0, 5], -(1 << 32))

            ntbl = self.native_table(pa.table({
                "a": self.chunked_col(left, width0, 103 if fragmented else None),
                "b": self.chunked_col(right, width1, n // 2 if fragmented else None),
                "v": self.chunked_col(amounts, pa.int32(), n - 1 if fragmented else None),
            }))
            for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                with self.subTest(widths=(width0, width1), fragmented=fragmented, execution=execution):
                    out = c.c_void_p()
                    before = self.dispatches()
                    self.ok(self.lib.ma_table_group_aggregate(
                        self.context, ntbl, c_keys, 2, c.byref(spec), c.byref(name), 1,
                        c.byref(opts), execution, c.byref(out)))
                    self.tables.append(out.value)
                    self.assertEqual(self.dispatches() > before, execution == GPU)
                    got, _ = self.read_stream(out.value)
                    self.assertEqual((got["a"].type, got["b"].type, got["sum"].type), (width0, width1, pa.int64()))
                    self.assertEqual(
                        list(zip(got["a"].to_pylist(), got["b"].to_pylist(), got["sum"].to_pylist())),
                        [(a_, b_, total) for (a_, b_), total in expected.items()],
                    )

    def test_i64_sum_retaining_null_keys_dense_and_sparse(self):
        c_key = c.c_int64(0)
        spec = agg_spec(AGG_SUM, 1)
        name = c.c_char_p(b"sum")
        low, high = -(1 << 63), (1 << 63) - 1

        cases = [
            ([None, None, None], [10, None, -3]),
            ([None, 5, None, 2, 5, None], [None, 7, None, -4, 3, None]),
            ([9, None, 1, None, 9], [high, high, -5, 1, 0]),
            (
                [None if i % 17 == 3 else (i * (1 << 40) - (1 << 60)) for i in range(600)]
                + [None, -(1 << 60), None],
                [None if i % 11 == 0 else (i % 53 - 26) for i in range(603)],
            ),
        ]
        for keys, values in cases:
            expected = {}
            for k, v in zip(keys, values, strict=True):
                expected[k] = expected.get(k, 0) + (0 if v is None else v)
            tbl = pa.table({
                "key": split_slices(keys, max(1, len(keys) // 3)),
                "amount": split_slices(values, max(1, len(values) // 2)),
            })
            ntbl = self.native_table(tbl)
            for overflow_mode in (0, 1):
                wrapped = [((v + (1 << 63)) % (1 << 64)) - (1 << 63) for v in expected.values()]
                overflow = overflow_mode == 0 and wrapped != list(expected.values())
                opts = group_opts(order=0, overflow=overflow_mode, flags=0)
                for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                    with self.subTest(n=len(keys), overflow=overflow_mode, execution=execution):
                        out = c.c_void_p(7)
                        before = self.dispatches()
                        status = self.lib.ma_table_group_aggregate(
                            self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                            c.byref(opts), execution, c.byref(out))
                        self.assertEqual(self.dispatches() > before, execution == GPU and bool(keys))
                        if overflow:
                            self.assertEqual(status, EOVERFLOW, self.diagnostic())
                            self.assertEqual(out.value, 7)
                            continue
                        self.ok(status)
                        self.tables.append(out.value)
                        got, _ = self.read_stream(out.value)
                        self.assertEqual(got["key"].to_pylist(), list(expected))
                        self.assertEqual(got["sum"].to_pylist(), wrapped)

    def test_general_multi_key_gpu_factorize_and_segment_aggs(self):
        rng = random.Random(202611)
        n = 521
        k_i64 = [rng.choice([-(1 << 50), -7, 0, 42, 1 << 48, None]) for _ in range(n)]
        k_f64 = [rng.choice([-0.0, 0.0, 1.5, -3.25, math.nan, None]) for _ in range(n)]
        k_bool = [rng.choice([True, False, None]) for _ in range(n)]
        v_i64 = [None if i % 9 == 0 else rng.randrange(-5000, 5000) for i in range(n)]
        v_u64 = [None if i % 13 == 0 else ((1 << 63) + (i * 17)) for i in range(n)]
        v_f32 = [None if i % 11 == 0 else (math.nan if i % 23 == 0 else (i % 19 - 9) * 0.125) for i in range(n)]
        v_i16 = [None if i % 7 == 0 else (i * 31 % 401 - 200) for i in range(n)]
        v_str = [None if i % 5 == 0 else f"s{i % 29}" for i in range(n)]

        tbl = pa.table({
            "k0": self.chunked_col(k_i64, pa.int64(), 131),
            "k1": self.chunked_col(k_f64, pa.float64(), 257),
            "k2": self.chunked_col(k_bool, pa.bool_(), 89),
            "vi64": self.chunked_col(v_i64, pa.int64(), 199),
            "vu64": self.chunked_col(v_u64, pa.uint64(), 173),
            "vf32": self.chunked_col(v_f32, pa.float32(), 113),
            "vi16": self.chunked_col(v_i16, pa.int16(), 211),
            "vstr": pa.chunked_array([pa.array(v_str[:200], pa.string()), pa.array(v_str[200:], pa.string())]),
        })
        ntbl = self.native_table(tbl)

        specs = (AggSpec * 10)(
            agg_spec(AGG_COUNT_ALL, -1),
            agg_spec(AGG_COUNT_VALID, 5),
            agg_spec(AGG_SUM, 3),
            agg_spec(AGG_SUM, 4),
            agg_spec(AGG_SUM, 5),
            agg_spec(AGG_SUM, 2),
            agg_spec(AGG_MIN, 6),
            agg_spec(AGG_MAX, 5),
            agg_spec(AGG_FIRST, 3),
            agg_spec(AGG_LAST, 7),
        )
        raw_names = [b"cnt_all", b"cnt_f32", b"sum_i64", b"sum_u64", b"sum_f32",
                     b"sum_bool", b"min_i16", b"max_f32", b"first_i64", b"last_str"]
        c_names = (c.c_char_p * len(raw_names))(*raw_names)
        c_keys = (c.c_int64 * 3)(0, 1, 2)

        def assert_tables_match(left, right):
            self.assertEqual(left.schema, right.schema)
            self.assertEqual(left.num_rows, right.num_rows)
            for col_name in left.column_names:
                lc = left[col_name].to_pylist()
                rc = right[col_name].to_pylist()
                self.assertEqual(len(lc), len(rc), col_name)
                for a, b in zip(lc, rc):
                    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
                        continue
                    self.assertEqual(a, b, col_name)

        ready = self.memory()
        for order in (0, 1):
            for flags in (GROUP_DROP_NULL_KEYS, 0):
                for float_eq in (0, 1):
                    opts = GroupAggregateOptions(
                        c.sizeof(GroupAggregateOptions), 1, order, 1, float_eq, flags, 0
                    )
                    cpu_out = c.c_void_p()
                    self.ok(self.lib.ma_table_group_aggregate(
                        self.context, ntbl, c_keys, 3, specs, c_names, len(raw_names),
                        c.byref(opts), CPU, c.byref(cpu_out)))
                    cpu_tbl, cpu_batches = self.read_stream(cpu_out.value)
                    del cpu_batches
                    self.lib.ma_table_release(cpu_out.value)

                    if self.storage_kind == 2:
                        gpu_out = c.c_void_p()
                        before = self.dispatches()
                        self.ok(self.lib.ma_table_group_aggregate(
                            self.context, ntbl, c_keys, 3, specs, c_names, len(raw_names),
                            c.byref(opts), GPU, c.byref(gpu_out)))
                        self.assertGreater(self.dispatches(), before)
                        gpu_tbl, gpu_batches = self.read_stream(gpu_out.value)
                        assert_tables_match(cpu_tbl, gpu_tbl)
                        del gpu_tbl, gpu_batches
                        self.lib.ma_table_release(gpu_out.value)
                    del cpu_tbl

        # Whole-table (0 group keys) GPU segment aggregations and clean memory return.
        opts_whole = GroupAggregateOptions(c.sizeof(GroupAggregateOptions), 1, 0, 1, 1, 0, 0)
        cpu_whole = c.c_void_p()
        self.ok(self.lib.ma_table_group_aggregate(
            self.context, ntbl, None, 0, specs, c_names, len(raw_names),
            c.byref(opts_whole), CPU, c.byref(cpu_whole)))
        cpu_wtbl, cpu_wb = self.read_stream(cpu_whole.value)
        del cpu_wb
        self.lib.ma_table_release(cpu_whole.value)
        if self.storage_kind == 2:
            gpu_whole = c.c_void_p()
            before = self.dispatches()
            self.ok(self.lib.ma_table_group_aggregate(
                self.context, ntbl, None, 0, specs, c_names, len(raw_names),
                c.byref(opts_whole), GPU, c.byref(gpu_whole)))
            self.assertGreater(self.dispatches(), before)
            gpu_wtbl, gpu_wb = self.read_stream(gpu_whole.value)
            assert_tables_match(cpu_wtbl, gpu_wtbl)
            del gpu_wtbl, gpu_wb
            self.lib.ma_table_release(gpu_whole.value)
        del cpu_wtbl
        after = self.memory()
        self.assertEqual(
            (after.owned, after.borrowed, after.reserved, after.scratch, after.allocation_count),
            (ready.owned, ready.borrowed, ready.reserved, ready.scratch, ready.allocation_count),
        )
        self.assertEqual(after.total - after.cached, ready.total - ready.cached)


if __name__ == "__main__":
    unittest.main()
