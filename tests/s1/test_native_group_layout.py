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


def agg_spec(op, column):
    return AggSpec(c.sizeof(AggSpec), 1, op, 0, column, -1)


def group_opts(order=0, flags=GROUP_DROP_NULL_KEYS, max_card=0):
    return GroupAggregateOptions(c.sizeof(GroupAggregateOptions), 1, order, 0, 1, flags, max_card)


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

    def run_stats(self, a, b, payload, route):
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
        opts = group_opts(order=0)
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


if __name__ == "__main__":
    unittest.main()
