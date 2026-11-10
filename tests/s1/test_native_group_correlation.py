"""Check exact grouped integer/float moments and squared Pearson correlation via ma_table_group_aggregate."""
import ctypes as c
from fractions import Fraction
import unittest

import numpy as np
import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU
from test_native_table import AggSpec, GroupAggregateOptions, NativeTableCase

AGG_COV_SAMP = 9
AGG_CORR = 10
AGG_REGR_R2 = 11
GROUP_DROP_NULL_KEYS = 1


def exact_score(pairs):
    n = len(pairs)
    sx = sum(x for x, _ in pairs)
    sy = sum(y for _, y in pairs)
    vx = n * sum(x * x for x, _ in pairs) - sx * sx
    vy = n * sum(y * y for _, y in pairs) - sy * sy
    if n < 2 or not vx or not vy:
        return None
    cov = n * sum(x * y for x, y in pairs) - sx * sy
    return float(Fraction(cov * cov, vx * vy))


def agg_spec(op, column, aux_column):
    return AggSpec(c.sizeof(AggSpec), 1, op, 0, column, aux_column)


def group_opts(order=1, flags=GROUP_DROP_NULL_KEYS, max_card=0):
    return GroupAggregateOptions(c.sizeof(GroupAggregateOptions), 1, order, 0, 1, flags, max_card)


class GroupCorrelationTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        cls.lib.ma_buffer_zeros.argtypes = [v, c.c_uint64, p(v)]
        cls.lib.ma_buffer_zeros.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [v]
        cls.lib.ma_buffer_release.restype = None
        cls.lib.ma_context_set_cache_limit.argtypes = [v, c.c_uint64]
        cls.lib.ma_context_set_cache_limit.restype = c.c_int
        cls.lib.ma_context_execution_info.argtypes = [v, p(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int

    def run_r2(self, table_h, key_indices, x_col, y_col, mode=CPU, order=1):
        c_keys = (c.c_int64 * len(key_indices))(*key_indices)
        spec = agg_spec(AGG_REGR_R2, x_col, y_col)
        name = c.c_char_p(b"r2")
        opts = group_opts(order=order)
        out = c.c_void_p()
        self.ok(self.lib.ma_table_group_aggregate(
            self.context, table_h, c_keys, len(key_indices), c.byref(spec), c.byref(name), 1,
            c.byref(opts), mode, c.byref(out)
        ))
        self.tables.append(out.value)
        result, _ = self.read_stream(out.value)
        return result

    def test_near_zero_pairwise_nulls_and_sliced_bitmaps(self):
        # The centered covariance numerator is -8 while raw cross-products
        # approach 2^62. Centering in double instead would round R^2 to zero.
        v = 2**31 - 1
        g = [0, 0, 0, 0, 1, 1, 1, 3]
        a = [v, -v, v - 1, -v + 1, 3, 9, 10, 3]
        b = [v - 2, -v + 2, -v + 1, v - 1, 5, 7, 19, 5]
        valid_x = [True] * 6 + [False, True]
        valid_y = [True] * 5 + [False, True, True]

        # Shift bitmaps by 3 and 5 bits via slice() to test nonzero bit offsets.
        g_arr = pa.array([0, 0, *g], type=pa.int32()).slice(2)
        x_arr = pa.array([0] * 3 + [val if ok else None for val, ok in zip(a, valid_x)], type=pa.int32()).slice(3)
        y_arr = pa.array([0] * 5 + [val if ok else None for val, ok in zip(b, valid_y)], type=pa.int32()).slice(5)
        score = exact_score(list(zip(a[:4], b[:4])))
        self.assertGreater(score, 0.0)

        tbl = self.native_table(pa.table({"g": g_arr, "x": x_arr, "y": y_arr}))
        routes = (CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)
        for mode in routes:
            res = self.run_r2(tbl, [0], 1, 2, mode=mode, order=1)
            self.assertEqual(res["g"].to_pylist(), [0, 1, 3])
            self.assertEqual(res["r2"].null_count, 2)
            self.assertEqual(res["r2"].is_null().to_pylist(), [False, True, True])
            np.testing.assert_allclose(res["r2"][0].as_py(), score, rtol=5e-16, atol=0)

        empty_tbl = self.native_table(pa.table({
            "g": pa.array([], type=pa.int32()),
            "x": pa.array([], type=pa.int32()),
            "y": pa.array([], type=pa.int32()),
        }))
        empty_res = self.run_r2(empty_tbl, [0], 1, 2, mode=CPU)
        self.assertEqual(empty_res.num_rows, 0)

    def test_many_groups_across_independent_chunks(self):
        rng = np.random.default_rng(332017)
        n = 27_000
        groups = np.repeat(np.arange(108, dtype=np.int32), 250)
        rng.shuffle(groups)
        a = rng.integers(-(2**31), 2**31, n, dtype=np.int32)
        b = rng.integers(-(2**31), 2**31, n, dtype=np.int32)

        by_group = {}
        for gi, xi, yi in zip(groups.tolist(), a.tolist(), b.tolist()):
            by_group.setdefault(gi, []).append((xi, yi))
        expected = [exact_score(by_group[k]) for k in range(108)]

        tbl = pa.table({
            "g": pa.chunked_array([pa.array(groups[:9111]), pa.array([], pa.int32()), pa.array(groups[9111:])]),
            "x": pa.chunked_array([pa.array(a[:15000]), pa.array(a[15000:])]),
            "y": pa.chunked_array([pa.array(b[:4097]), pa.array(b[4097:20000]), pa.array(b[20000:])]),
        })
        ntbl = self.native_table(tbl)
        for mode in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            res = self.run_r2(ntbl, [0], 1, 2, mode=mode, order=1)
            self.assertEqual(res["g"].to_pylist(), list(range(108)))
            got = res["r2"].combine_chunks().to_numpy(zero_copy_only=False)
            np.testing.assert_allclose(got, expected, rtol=5e-16, atol=0)

    def check_two_code_gpu(self, data, width):
        a, b, x, y = data
        groups = {}
        first_seen = []
        for k0, k1, xi, yi in zip(a, b, x, y):
            key = (int(k0), int(k1))
            if key not in groups:
                first_seen.append(key)
                groups[key] = []
            groups[key].append((int(xi), int(yi)))

        tbl = pa.table({
            "a": pa.array(np.asarray(a, dtype=width)),
            "b": pa.array(np.asarray(b, dtype=np.int32)),
            "x": pa.array(np.asarray(x, dtype=np.int32)),
            "y": pa.array(np.asarray(y, dtype=np.int32)),
        })
        ntbl = self.native_table(tbl)
        for order, want_keys in ((1, sorted(groups)), (0, first_seen)):
            expect = [exact_score(groups[k]) for k in want_keys]
            info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
            self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
            before = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
            res = self.run_r2(ntbl, [0, 1], 2, 3, mode=GPU, order=order)
            self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
            after = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
            self.assertEqual(
                tuple(y_ - x_ for x_, y_ in zip(before, after)),
                (1, int(bool(len(a))), int(bool(len(a)))),
            )
            self.assertEqual(list(zip(res["a"].to_pylist(), res["b"].to_pylist())), want_keys)
            col = res["r2"].combine_chunks()
            self.assertEqual(col.null_count, expect.count(None))
            vals = np.frombuffer(col.buffers()[1], dtype=np.float64) if len(want_keys) else np.empty(0, np.float64)
            if col.null_count:
                bits = np.unpackbits(np.frombuffer(col.buffers()[0], dtype=np.uint8), bitorder="little")
                np.testing.assert_array_equal(bits[: len(want_keys)], [v is not None for v in expect])
            np.testing.assert_allclose(vals, [0.0 if v is None else v for v in expect], rtol=5e-16, atol=0)

    def test_contended_signed_96_bit_moments_and_cancellation(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        n = 25013
        hi, lo = 2**31 - 1, -(2**31)
        rng = np.random.default_rng(937)
        a = rng.integers(0, 4, n)
        b = rng.integers(1, 5, n)
        x = rng.integers(lo, hi + 1, n, dtype=np.int64)
        y = rng.integers(lo, hi + 1, n, dtype=np.int64)
        mask = a == 0
        x[mask] = hi - (x[mask] % 7)
        y[mask] = lo + (y[mask] % 11)
        y[a == 1] = -x[a == 1] - 1
        y[a == 2] = x[a == 2]
        x[(a == 3) & (b == 1)] = lo
        y[(a == 3) & (b == 2)] = hi
        a[0], b[0], x[1:3], y[1:3] = 4, 4, [lo, hi], [hi, lo]
        for width in (np.int8, np.int16, np.int32):
            with self.subTest(width=width):
                self.check_two_code_gpu((a, b, x, y), width)

    def test_empty_and_last_domain_slot(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        self.check_two_code_gpu(([], [], [], []), np.int8)
        self.check_two_code_gpu(
            ([1023, 0, 1023, 0], [1023, 1, 1023, 1], [-2, 9, 4, 10], [7, 33, 88, 32]),
            np.int16,
        )

    def test_cov_corr_and_rejections_and_budget_recovery(self):
        tbl = self.native_table(pa.table({
            "g": pa.array([0, 0, 0], pa.int32()),
            "x": pa.array([1, 2, 3], pa.int32()),
            "y": pa.array([2, 4, 0], pa.int32()),
            "s": pa.array(["a", "b", "c"]),
        }))
        c_key = c.c_int64(0)
        opts = group_opts(order=1)
        aggs = (AggSpec * 3)(
            agg_spec(AGG_COV_SAMP, 1, 2),
            agg_spec(AGG_CORR, 1, 2),
            agg_spec(AGG_REGR_R2, 1, 2),
        )
        names = (c.c_char_p * 3)(b"cov", b"corr", b"r2")
        for mode in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            out = c.c_void_p()
            self.ok(self.lib.ma_table_group_aggregate(
                self.context, tbl, c.byref(c_key), 1, aggs, names, 3, c.byref(opts), mode, c.byref(out)))
            self.tables.append(out.value)
            got, _ = self.read_stream(out.value)
            np.testing.assert_allclose(got["cov"].to_pylist(), [-1.0], rtol=1e-15)
            np.testing.assert_allclose(got["corr"].to_pylist(), [-0.5], rtol=1e-15)
            np.testing.assert_allclose(got["r2"].to_pylist(), [0.25], rtol=1e-15)

        # Missing aux_column on binary agg -> EINVAL; string measure -> ENOTSUP.
        sentinel = c.c_void_p(17)
        bad_aux = agg_spec(AGG_REGR_R2, 1, -1)
        one_name = c.c_char_p(b"r2")
        self.assertEqual(self.lib.ma_table_group_aggregate(
            self.context, tbl, c.byref(c_key), 1, c.byref(bad_aux), c.byref(one_name), 1,
            c.byref(opts), CPU, c.byref(sentinel)), EINVAL)
        self.assertEqual(sentinel.value, 17)

        str_spec = agg_spec(AGG_REGR_R2, 1, 3)
        self.assertEqual(self.lib.ma_table_group_aggregate(
            self.context, tbl, c.byref(c_key), 1, c.byref(str_spec), c.byref(one_name), 1,
            c.byref(opts), CPU, c.byref(sentinel)), ENOTSUP)
        self.assertEqual(sentinel.value, 17)

        if self.storage_kind != 2:
            return
        self.context = self.new_context(budget=4 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        dense_tbl = self.native_table(pa.table({
            "a": pa.array([0, 255], pa.int16()),
            "b": pa.array([0, 255], pa.int32()),
            "x": pa.array([1, 2], pa.int32()),
            "y": pa.array([0, 0], pa.int32()),
        }))
        info = self.memory()
        blocker = c.c_void_p()
        self.ok(self.lib.ma_buffer_zeros(self.context, info.limit - info.total - 32768, c.byref(blocker)))
        c_keys2 = (c.c_int64 * 2)(0, 1)
        spec2 = agg_spec(AGG_REGR_R2, 2, 3)
        try:
            pinned = self.memory().total
            out = c.c_void_p(19)
            self.assertEqual(self.lib.ma_table_group_aggregate(
                self.context, dense_tbl, c_keys2, 2, c.byref(spec2), c.byref(one_name), 1,
                c.byref(opts), GPU, c.byref(out)), EOOM)
            self.assertEqual(out.value, 19)
            self.assertEqual(self.memory().total, pinned)
        finally:
            self.lib.ma_buffer_release(blocker)
        res = self.run_r2(dense_tbl, [0, 1], 2, 3, mode=GPU)
        self.assertEqual(res.num_rows, 2)


if __name__ == "__main__":
    unittest.main()
