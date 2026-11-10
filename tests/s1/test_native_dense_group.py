"""Direct C ABI checks for ma_table_group_aggregate on dense mixed int32/float64 reductions."""
import ctypes as c
import unittest

import numpy as np
import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_selection import CPU, EINVAL, ENOTSUP, GPU
from test_native_table import AggSpec, GroupAggregateOptions, NativeTableCase

AGG_COUNT_ALL = 0
AGG_SUM = 2
AGG_MEAN = 5
GROUP_DROP_NULL_KEYS = 1


def agg_spec(op, column=-1, aux_column=-1):
    return AggSpec(c.sizeof(AggSpec), 1, op, 0, column, aux_column)


def group_opts(order=0, overflow=0, float_eq=1, flags=GROUP_DROP_NULL_KEYS, max_card=0):
    return GroupAggregateOptions(
        c.sizeof(GroupAggregateOptions), 1, order, overflow, float_eq, flags, max_card
    )


class DenseGroupTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lib.ma_context_execution_info.argtypes = [c.c_void_p, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int

    def sliced_table(self, keys, floats, context=None):
        ctx = context or self.context
        keys_arr = np.asarray(keys, dtype=np.int32)
        floats_arr = np.asarray(floats, dtype=np.float64)
        n = len(keys_arr)
        # Prepend a dummy element and slice(1) so every buffer has a nonzero byte offset.
        k_pa = pa.array(np.concatenate(([np.int32(0)], keys_arr))).slice(1)
        a_pa = pa.array(np.concatenate(([np.int32(0)], np.full(n, 2**31 - 1, dtype=np.int32)))).slice(1)
        b_pa = pa.array(np.concatenate(([np.int32(0)], np.full(n, -(2**31), dtype=np.int32)))).slice(1)
        v_pa = pa.array(np.concatenate(([0.0], floats_arr)), from_pandas=False).slice(1)
        tbl = pa.table({"k": k_pa, "a": a_pa, "b": b_pa, "v": v_pa})
        return self.native_table(tbl, context=ctx)

    @staticmethod
    def mixed_plan():
        aggs = (AggSpec * 5)(
            agg_spec(AGG_COUNT_ALL, -1),
            agg_spec(AGG_SUM, 1),
            agg_spec(AGG_SUM, 2),
            agg_spec(AGG_SUM, 3),
            agg_spec(AGG_MEAN, 3),
        )
        names = (c.c_char_p * 5)(b"count", b"sum_a", b"sum_b", b"sum_v", b"mean_v")
        return aggs, names

    def expect_failure(self, table_h, domain, status, context, route=GPU, aggs=None, names=None):
        out = c.c_void_p(13)
        if aggs is None or names is None:
            aggs, names = self.mixed_plan()
        key_idx = c.c_int64(0)
        opts = group_opts(order=0, max_card=domain)
        before = self.memory(context) if context else None
        got = self.lib.ma_table_group_aggregate(
            context, table_h, c.byref(key_idx), 1, aggs, names, len(aggs),
            c.byref(opts), route, c.byref(out)
        )
        self.assertEqual(got, status, self.diagnostic(context) if context else "")
        self.assertEqual(out.value, 13, "a rejected call changed its output handle")
        if before is not None:
            after = self.memory(context)
            for name in ("owned", "borrowed", "reserved", "allocation_count"):
                self.assertEqual(getattr(after, name), getattr(before, name), name)

    def test_rejections_leave_the_output_untouched(self):
        ctx = self.context
        tbl = self.sliced_table([0, 1], [1.0, 2.0])
        foreign_ctx = self.new_context()
        foreign_tbl = self.sliced_table([0, 1], [1.0, 2.0], context=foreign_ctx)
        aggs, names = self.mixed_plan()

        # Invalid context, route, null table, foreign table, and output collisions.
        self.expect_failure(tbl, 2, EINVAL, None)
        self.expect_failure(tbl, 2, EINVAL, ctx, route=999)
        self.expect_failure(None, 2, EINVAL, ctx, route=CPU)
        self.expect_failure(foreign_tbl, 2, EINVAL, ctx, route=CPU)
        if self.storage_kind != 2:
            self.expect_failure(tbl, 2, ENOTSUP, ctx, route=GPU)

        # COUNT_ALL referencing a column index must be rejected with EINVAL.
        bad_count = (AggSpec * 1)(agg_spec(AGG_COUNT_ALL, 1))
        bad_name = (c.c_char_p * 1)(b"n")
        self.expect_failure(tbl, 2, EINVAL, ctx, route=CPU, aggs=bad_count, names=bad_name)

        # Colliding aggregate output name with group key must fail with EINVAL.
        dup_name = (c.c_char_p * 1)(b"k")
        ok_sum = (AggSpec * 1)(agg_spec(AGG_SUM, 1))
        self.expect_failure(tbl, 2, EINVAL, ctx, route=CPU, aggs=ok_sum, names=dup_name)

        # Null out pointer must fail with EINVAL.
        key_idx = c.c_int64(0)
        opts = group_opts(max_card=2)
        self.assertEqual(
            self.lib.ma_table_group_aggregate(
                ctx, tbl, c.byref(key_idx), 1, aggs, names, len(aggs), c.byref(opts), CPU, None
            ),
            EINVAL,
        )

    def test_explicit_domain_bounds_and_nan_fallback_across_host_slices(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        # Explicit max_cardinality rejects negative or out-of-range keys on GPU and CPU.
        for domain in (2, 4099):
            for keys, floats in (([-1, 1], [1.0, 2.0]), ([1, domain], [1.0, np.nan])):
                with self.subTest(domain=domain, keys=keys):
                    tbl = self.sliced_table(keys, floats)
                    self.expect_failure(tbl, domain, EINVAL, self.context, route=GPU)
                    self.expect_failure(tbl, domain, EINVAL, self.context, route=CPU)

        # Bad key precedes NaN handling even across multi-slice 262,151-row inputs.
        n, domain = 262_151, 256
        for bad_key, position in ((-1, 0), (domain, n - 1)):
            keys = np.arange(n, dtype=np.int32) % domain
            keys[position] = bad_key
            floats = np.full(n, 1.0, dtype=np.float64)
            floats.view(np.uint64)[n - 1 - position] = 0x7FF0000000000001
            with self.subTest(bad_key=bad_key, position=position):
                self.expect_failure(self.sliced_table(keys, floats), domain, EINVAL, self.context, route=GPU)

        # Valid keys with quiet/signaling NaN at slice/tile boundaries cleanly fall back
        # from dense_reduce to general GPU aggregation, matching CPU bit for bit.
        positions = (0, 63, 64, 135_167, 135_168, n - 1)
        nan_bits = (0x7FF8000000000001, 0x7FF0000000000001, 0xFFF0000000000011)
        aggs, names = self.mixed_plan()
        key_idx = c.c_int64(0)
        for dom in (1, 256):
            keys = np.arange(n, dtype=np.int32) % dom
            opts = group_opts(order=1, max_card=dom)
            for idx, pos in enumerate(positions):
                floats = np.full(n, -0.0, dtype=np.float64)
                floats.view(np.uint64)[pos] = nan_bits[idx % len(nan_bits)]
                tbl = self.sliced_table(keys, floats)
                gpu_out, cpu_out = c.c_void_p(), c.c_void_p()
                self.ok(self.lib.ma_table_group_aggregate(
                    self.context, tbl, c.byref(key_idx), 1, aggs, names, 5, c.byref(opts), GPU, c.byref(gpu_out)))
                self.tables.append(gpu_out.value)
                self.ok(self.lib.ma_table_group_aggregate(
                    self.context, tbl, c.byref(key_idx), 1, aggs, names, 5, c.byref(opts), CPU, c.byref(cpu_out)))
                self.tables.append(cpu_out.value)
                gt, _ = self.read_stream(gpu_out.value)
                ct, _ = self.read_stream(cpu_out.value)
                self.assertTrue(gt.equals(ct))

    def test_sparse_boundary_groups_have_exact_bits_and_infinity_cancellation(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        aggs, names = self.mixed_plan()
        key_idx = c.c_int64(0)
        for domain in (17, 65537):
            hi = domain - 1
            keys = [hi, 0, hi - 1, 0, hi, 3, hi - 1, 3, 7]
            floats = [-np.inf, -0.0, np.inf, -0.0, 2.0, np.inf, 4.0, -np.inf, np.nextafter(0.0, 1.0)]
            tbl = self.sliced_table(keys, floats)
            for order in (0, 1):
                opts = group_opts(order=order, max_card=domain)
                info_before = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
                self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info_before)))
                out = c.c_void_p()
                self.ok(self.lib.ma_table_group_aggregate(
                    self.context, tbl, c.byref(key_idx), 1, aggs, names, 5, c.byref(opts), GPU, c.byref(out)))
                self.tables.append(out.value)
                info_after = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
                self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info_after)))
                self.assertEqual(info_after.gpu_operations - info_before.gpu_operations, 1)

                actual, _ = self.read_stream(out.value)
                expected_keys = [hi, 0, hi - 1, 3, 7] if order == 0 else sorted([hi, 0, hi - 1, 3, 7])
                self.assertEqual(actual["k"].to_pylist(), expected_keys)
                sums = {hi: -np.inf, 0: -0.0, hi - 1: np.inf, 3: np.nan, 7: np.nextafter(0.0, 1.0)}
                want_counts = [keys.count(k) for k in expected_keys]
                self.assertEqual(actual["count"].to_pylist(), want_counts)
                self.assertEqual(actual["sum_a"].to_pylist(), [c_ * (2**31 - 1) for c_ in want_counts])
                self.assertEqual(actual["sum_b"].to_pylist(), [c_ * -(2**31) for c_ in want_counts])
                got_v = actual["sum_v"].combine_chunks().to_numpy(zero_copy_only=False)
                want_v = np.array([sums[k] for k in expected_keys], dtype=np.float64)
                # Infinity cancellation yields canonical positive quiet NaN; -0.0 + -0.0 preserves sign bit.
                np.testing.assert_array_equal(got_v.view(np.uint64), want_v.view(np.uint64))


if __name__ == "__main__":
    unittest.main()
