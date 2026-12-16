"""Direct C ABI checks for two-key GPU ordered-layout statistics and failure contracts."""
import ctypes as c
import unittest

import numpy as np
import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_selection import CPU, EINVAL, ENOTSUP, EOOM, GPU
from test_native_table import AggSpec, GroupAggregateOptions, NativeTableCase

AGG_VAR_SAMP = 6
AGG_STD_SAMP = 7
AGG_MEDIAN = 8
GROUP_DROP_NULL_KEYS = 1
GROUP_RELAXED_FP = 1 << 2
GROUP_UNORDERED_FP = 1 << 3


def agg_spec(op, column):
    return AggSpec(c.sizeof(AggSpec), 1, op, 0, column, -1)


def group_opts(order=0, flags=GROUP_DROP_NULL_KEYS, max_card=0, abi_version=1):
    return GroupAggregateOptions(c.sizeof(GroupAggregateOptions), abi_version, order, 0, 1, flags, max_card)


class GroupLayoutTests(NativeTableCase):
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

    def run_stats(self, a, b, payload, route, *, flags=GROUP_DROP_NULL_KEYS, abi_version=1):
        tbl = pa.table({
            "a": pa.array(np.asarray(a, dtype=np.int32)),
            "b": pa.array(np.asarray(b, dtype=np.int32)),
            "v": pa.array(payload, from_pandas=False),
        })
        ntbl = self.native_table(tbl)
        c_keys = (c.c_int64 * 2)(0, 1)
        aggs = (AggSpec * 3)(
            agg_spec(AGG_MEDIAN, 2),
            agg_spec(AGG_STD_SAMP, 2),
            agg_spec(AGG_VAR_SAMP, 2),
        )
        names = (c.c_char_p * 3)(b"med", b"sd", b"var")
        opts = group_opts(order=0, flags=flags, abi_version=abi_version)
        out = c.c_void_p()
        self.ok(self.lib.ma_table_group_aggregate(
            self.context, ntbl, c_keys, 2, aggs, names, 3, c.byref(opts), route, c.byref(out)))
        self.tables.append(out.value)
        res, _ = self.read_stream(out.value)
        return res

    def test_stable_multitile_two_code_stats_and_dispatches(self):
        if self.storage_kind != 2:
            self.skipTest("layout needs Metal storage")
        rng = np.random.default_rng(12423)
        rows = 17_039
        a = rng.integers(1, 101, rows, dtype=np.int32)
        b = rng.integers(1, 101, rows, dtype=np.int32)
        payload = rng.integers(-500, 500, rows).astype(np.float64) / 4.0
        payload[:7] = [np.nan, -0.0, 0.0, np.inf, -np.inf, 12.5, -3.25]
        a[:7], b[:7] = 25, 25

        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        before = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
        gpu_res = self.run_stats(a, b, payload, GPU)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        after = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
        # GPU ordered_layout fuses pack+hist+tile_d0 and drops starts: 2 CBs, 11 dispatches, 1 GPU op.
        self.assertEqual(tuple(y - x for x, y in zip(before, after)), (1, 2, 11))

        cpu_res = self.run_stats(a, b, payload, CPU)
        self.assertEqual(gpu_res["a"].to_pylist(), cpu_res["a"].to_pylist())
        self.assertEqual(gpu_res["b"].to_pylist(), cpu_res["b"].to_pylist())
        for col in ("med", "sd", "var"):
            g_arr = gpu_res[col].combine_chunks()
            c_arr = cpu_res[col].combine_chunks()
            self.assertEqual(g_arr.is_null().to_pylist(), c_arr.is_null().to_pylist())
            np.testing.assert_allclose(
                g_arr.to_numpy(zero_copy_only=False),
                c_arr.to_numpy(zero_copy_only=False),
                rtol=1e-14,
                atol=1e-15,
                equal_nan=True,
            )

        for ka, kb, vals in (
            ([1023, 0, 1023], [1023, 0, 1023], np.array([5, 6, 7], np.int32)),
            ([0] * 6, [0] * 6, np.arange(6, dtype=np.int32)),
            ([], [], np.empty(0, np.float64)),
        ):
            g = self.run_stats(ka, kb, vals, GPU)
            ref = self.run_stats(ka, kb, vals, CPU)
            self.assertEqual(g.to_pydict(), ref.to_pydict())

    def test_geometry_rejections_and_validation(self):
        tbl = self.native_table(pa.table({
            "a": pa.array([0, 1], pa.int32()),
            "b": pa.array([0, 1], pa.int32()),
            "v": pa.array([4.0, 5.0], pa.float64()),
        }))
        c_keys = (c.c_int64 * 2)(0, 1)
        spec = agg_spec(AGG_MEDIAN, 2)
        name = c.c_char_p(b"med")
        opts = group_opts()

        def check_fail(keys_ptr, n_keys, spec_ptr, n_aggs, opts_ptr, route, want):
            out = c.c_void_p(33)
            got = self.lib.ma_table_group_aggregate(
                self.context, tbl, keys_ptr, n_keys, spec_ptr, c.byref(name), n_aggs,
                opts_ptr, route, c.byref(out))
            self.assertEqual(got, want, self.diagnostic())
            self.assertEqual(out.value, 33)

        check_fail(c_keys, 2, c.byref(spec), 1, c.byref(opts), 999, EINVAL)
        check_fail((c.c_int64 * 2)(0, 0), 2, c.byref(spec), 1, c.byref(opts), CPU, EINVAL)
        check_fail((c.c_int64 * 2)(0, 9), 2, c.byref(spec), 1, c.byref(opts), CPU, EINVAL)
        check_fail(c_keys, 2, c.byref(agg_spec(AGG_MEDIAN, 9)), 1, c.byref(opts), CPU, EINVAL)
        check_fail(c_keys, 2, c.byref(spec), -1, c.byref(opts), CPU, EINVAL)
        check_fail(c_keys, 2, c.byref(spec), 1, c.byref(group_opts(max_card=5)), CPU, EINVAL)
        bad_ver = GroupAggregateOptions(c.sizeof(GroupAggregateOptions), 99, 0, 0, 1, 1, 0)
        check_fail(c_keys, 2, c.byref(spec), 1, c.byref(bad_ver), CPU, ENOTSUP)
        if self.storage_kind != 2:
            check_fail(c_keys, 2, c.byref(spec), 1, c.byref(opts), GPU, ENOTSUP)

    def test_budget_rejection_is_atomic_and_retry_works(self):
        if self.storage_kind != 2:
            self.skipTest("layout needs Metal storage")
        self.context = self.new_context(budget=16 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        tbl = self.native_table(pa.table({
            "a": pa.array([0, 1023], pa.int32()),
            "b": pa.array([0, 1023], pa.int32()),
            "v": pa.array([4, 5], pa.int32()),
        }))
        c_keys = (c.c_int64 * 2)(0, 1)
        spec = agg_spec(AGG_MEDIAN, 2)
        name = c.c_char_p(b"med")
        opts = group_opts(order=0)
        stats = self.memory()
        blocker = c.c_void_p()
        self.ok(self.lib.ma_buffer_zeros(self.context, stats.limit - stats.total - (1 << 20), c.byref(blocker)))
        out = c.c_void_p(55)
        try:
            pinned = self.memory().total
            self.assertEqual(self.lib.ma_table_group_aggregate(
                self.context, tbl, c_keys, 2, c.byref(spec), c.byref(name), 1,
                c.byref(opts), GPU, c.byref(out)), EOOM)
            self.assertEqual(out.value, 55)
            self.assertEqual(self.memory().total, pinned)
        finally:
            self.lib.ma_buffer_release(blocker)
        self.ok(self.lib.ma_table_group_aggregate(
            self.context, tbl, c_keys, 2, c.byref(spec), c.byref(name), 1,
            c.byref(opts), GPU, c.byref(out)))
        self.tables.append(out.value)
        got, _ = self.read_stream(out.value)
        self.assertEqual(got.to_pydict(), {"a": [0, 1023], "b": [0, 1023], "med": [4.0, 5.0]})

    def test_v2_relaxed_and_unordered_fp_dispatches_and_accuracy(self):
        if self.storage_kind != 2:
            self.skipTest("layout needs Metal storage")
        from fractions import Fraction
        import math
        import metal_arrow as ma

        rng = np.random.default_rng(2026)
        rows = 17_039
        a = rng.integers(0, 64, rows, dtype=np.int32)
        b = rng.integers(0, 64, rows, dtype=np.int32)
        f64 = rng.normal(loc=1e6, scale=3.5, size=rows).astype(np.float64)
        f64[:6] = [np.nan, -0.0, 0.0, np.inf, -np.inf, 1e6 + 0.5]
        a[:6], b[:6] = 7, 7

        # v1 rejects v2-only flags with ENOTSUP.
        ntbl = self.native_table(pa.table({"a": a, "b": b, "v": f64}))
        c_keys = (c.c_int64 * 2)(0, 1)
        spec = agg_spec(AGG_STD_SAMP, 2)
        name = c.c_char_p(b"sd")
        for bad_flag in (GROUP_RELAXED_FP, GROUP_UNORDERED_FP):
            out = c.c_void_p(77)
            bad_opts = group_opts(flags=bad_flag, abi_version=1)
            st = self.lib.ma_table_group_aggregate(
                self.context, ntbl, c_keys, 2, c.byref(spec), c.byref(name), 1,
                c.byref(bad_opts), GPU, c.byref(out))
            self.assertEqual(st, ENOTSUP)
            self.assertEqual(out.value, 77)

        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)

        def measure(ka, kb, vals, flags, abi_version=2):
            self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
            before = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
            res = self.run_stats(ka, kb, vals, GPU, flags=flags, abi_version=abi_version)
            self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
            after = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
            return res, tuple(y - x for x, y in zip(before, after))

        exact_f64, exact_cnt = measure(a, b, f64, GROUP_DROP_NULL_KEYS, abi_version=1)
        self.assertEqual(exact_cnt, (1, 2, 11))

        # FP-A1 (RELAXED_FP alone on f64): stays deterministic (11 dispatches, bit-identical repeats).
        rel1, rel_cnt = measure(a, b, f64, GROUP_DROP_NULL_KEYS | GROUP_RELAXED_FP)
        rel2, _ = measure(a, b, f64, GROUP_DROP_NULL_KEYS | GROUP_RELAXED_FP)
        self.assertEqual(rel_cnt, (1, 2, 11))
        for col in ("med", "sd", "var"):
            r1 = rel1[col].combine_chunks().to_numpy(zero_copy_only=False)
            r2 = rel2[col].combine_chunks().to_numpy(zero_copy_only=False)
            self.assertTrue(np.array_equal(r1.view(np.uint64), r2.view(np.uint64)))
            ex = exact_f64[col].combine_chunks().to_numpy(zero_copy_only=False)
            finite = np.isfinite(ex)
            np.testing.assert_allclose(r1[finite], ex[finite], rtol=1e-14, atol=1e-15)
            self.assertTrue(np.array_equal(np.isnan(r1), np.isnan(ex)))

        # FP-A2 (RELAXED_FP | UNORDERED_FP on f64): 2 dispatches (ordered_layout_unordered).
        unord, unord_cnt = measure(a, b, f64, GROUP_DROP_NULL_KEYS | GROUP_RELAXED_FP | GROUP_UNORDERED_FP)
        self.assertEqual(unord_cnt, (1, 2, 2))
        for col in ("med", "sd", "var"):
            u = unord[col].combine_chunks().to_numpy(zero_copy_only=False)
            ex = exact_f64[col].combine_chunks().to_numpy(zero_copy_only=False)
            np.testing.assert_allclose(u, ex, rtol=1e-13, atol=1e-15, equal_nan=True)

        # FP-A1 extreme magnitude scaling path (spread > 2^400 and < 2^-400).
        for scale in (1e200, 1e-200):
            ka = np.zeros(100, dtype=np.int32)
            kb = np.zeros(100, dtype=np.int32)
            ext = (np.arange(100, dtype=np.float64) - 50.0) * scale
            ex_res, _ = measure(ka, kb, ext, GROUP_DROP_NULL_KEYS, abi_version=1)
            rx_res, _ = measure(ka, kb, ext, GROUP_DROP_NULL_KEYS | GROUP_RELAXED_FP)
            np.testing.assert_allclose(rx_res["sd"].to_pylist(), ex_res["sd"].to_pylist(), rtol=1e-14)

        # FP-A3 (int32 RELAXED_FP): exact unsigned __int128 moments, 2 dispatches, 100% deterministic.
        i32_vals = np.array(
            [-2147483648, -2147483648, -2147483647, 2147483647, -2147483648, 0, -1000000000] * 32,
            dtype=np.int32,
        )
        ka = np.zeros(len(i32_vals), dtype=np.int32)
        kb = np.zeros(len(i32_vals), dtype=np.int32)
        i32_res, i32_cnt = measure(ka, kb, i32_vals, GROUP_DROP_NULL_KEYS | GROUP_RELAXED_FP)
        self.assertEqual(i32_cnt, (1, 2, 2))
        perm = rng.permutation(len(i32_vals))
        i32_shuf, _ = measure(ka, kb, i32_vals[perm], GROUP_DROP_NULL_KEYS | GROUP_RELAXED_FP)
        self.assertEqual(i32_res.to_pydict(), i32_shuf.to_pydict())
        py_vals = [int(v) for v in i32_vals]
        n = len(py_vals)
        sx = sum(py_vals)
        xx = sum(v * v for v in py_vals)
        exact_var = float(Fraction(n * xx - sx * sx, n * (n - 1)))
        got_var = i32_res["var"].to_pylist()[0]
        self.assertLessEqual(abs(got_var - exact_var), math.ulp(exact_var))
        self.assertLessEqual(abs(i32_res["sd"].to_pylist()[0] - math.sqrt(exact_var)), math.ulp(math.sqrt(exact_var)))

        # Python fp_mode surface (column, op) tuple order.
        pt = pa.table({"a": a, "b": b, "v": f64})
        res_py = ma.group_aggregate(pt, ["a", "b"], {"sd": ("v", "std")}, execution="gpu", fp_mode="unordered")
        self.assertEqual(res_py.num_rows, exact_f64.num_rows)
        res_rel = ma.group_aggregate(pt, ["a", "b"], {"sd": ("v", "std")}, execution="gpu", fp_mode="relaxed")
        self.assertEqual(res_rel.num_rows, exact_f64.num_rows)
        mt = ma.table(pt)
        res_tbl = mt.groupby(["a", "b"], fp_mode="relaxed").agg({"sd": ("v", "std")}, execution="gpu")
        self.assertEqual(res_tbl.num_rows, exact_f64.num_rows)
        with self.assertRaises(ValueError):
            ma.group_aggregate(pt, ["a", "b"], {"sd": ("v", "std")}, fp_mode="invalid")


if __name__ == "__main__":
    unittest.main()
