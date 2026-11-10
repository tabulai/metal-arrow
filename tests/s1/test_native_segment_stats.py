"""Exercise grouped MEDIAN, STD_SAMP, and VAR_SAMP through ma_table_group_aggregate on sliced buffers."""
import ctypes as c
import math
import statistics
import unittest

import numpy as np
import pyarrow as pa

from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU
from test_native_table import AggSpec, GroupAggregateOptions, NativeTableCase

AGG_VAR_SAMP = 6
AGG_STD_SAMP = 7
AGG_MEDIAN = 8
GROUP_DROP_NULL_KEYS = 1


def agg_spec(op, column):
    return AggSpec(c.sizeof(AggSpec), 1, op, 0, column, -1)


def group_opts(order=1, flags=GROUP_DROP_NULL_KEYS):
    return GroupAggregateOptions(c.sizeof(GroupAggregateOptions), 1, order, 0, 1, flags, 0)


class SegmentStatsTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        cls.lib.ma_buffer_zeros.argtypes = [v, c.c_uint64, p(v)]
        cls.lib.ma_buffer_zeros.restype = c.c_int
        cls.lib.ma_context_set_cache_limit.argtypes = [v, c.c_uint64]
        cls.lib.ma_context_set_cache_limit.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [v]
        cls.lib.ma_buffer_release.restype = None

    def sliced_column(self, values, pa_type, valid=None):
        # Prefix 3 dummy elements and slice(3) so every value buffer and validity bitmap
        # begins at a nonzero element & bit offset!
        if valid is None:
            padded = [0, 0, 0, *values]
            return pa.array(padded, type=pa_type, from_pandas=False).slice(3)
        items = [None, None, None] + [v if ok else None for v, ok in zip(values, valid)]
        arr = pa.array(items, type=pa_type)
        # Preserve explicit NaN bits where valid is True (pyarrow.array(..., from_pandas=False)).
        if pa_type == pa.float64() and any(ok and isinstance(v, float) and math.isnan(v) for v, ok in zip(values, valid)):
            raw = np.array([0.0, 0.0, 0.0, *(float(v) if ok else 0.0 for v, ok in zip(values, valid))], dtype=np.float64)
            mask = np.array([True, True, True, *(not ok for ok in valid)], dtype=bool)
            arr = pa.array(raw, mask=mask, type=pa.float64())
        return arr.slice(3)

    def reduced(self, groups, values, pa_type, valid=None, want_med=True, want_sd=True, mode=CPU):
        g_arr = self.sliced_column(groups, pa.int32())
        v_arr = self.sliced_column(values, pa_type, valid=valid)
        ntbl = self.native_table(pa.table({"g": g_arr, "v": v_arr}))
        c_key = c.c_int64(0)
        specs, out_names = [], []
        if want_med:
            specs.append(agg_spec(AGG_MEDIAN, 1))
            out_names.append(b"med")
        if want_sd:
            specs.append(agg_spec(AGG_STD_SAMP, 1))
            out_names.append(b"sd")
        c_specs = (AggSpec * len(specs))(*specs)
        c_names = (c.c_char_p * len(out_names))(*out_names)
        opts = group_opts(order=1)
        out = c.c_void_p()
        self.ok(self.lib.ma_table_group_aggregate(
            self.context, ntbl, c.byref(c_key), 1, c_specs, c_names, len(specs),
            c.byref(opts), mode, c.byref(out)))
        self.tables.append(out.value)
        res, _ = self.read_stream(out.value)

        def extract(col_name):
            col = res[col_name].combine_chunks()
            is_null = col.is_null().to_pylist()
            raw = np.frombuffer(col.buffers()[1], dtype=np.float64) if len(col) else np.empty(0, np.float64)
            if col.null_count:
                self.assertFalse(raw.view(np.uint64)[np.array(is_null, dtype=bool)].any())
            return [None if n_ else float(x) for x, n_ in zip(raw, is_null)]

        return (extract("med") if want_med else None, extract("sd") if want_sd else None)

    def test_masks_infinities_signed_zero_and_empty(self):
        # Groups:
        # 0: [masked(99), NaN] -> med None, sd None
        # 1: [11.] -> med 11., sd None
        # 2: [-inf, +inf] -> med NaN, sd NaN
        # 3: [-0., +0., -0.] -> med -0. (signbit True), sd 0.
        # 4: [+inf, 3.] -> med +inf, sd NaN
        # 5: [3., -inf] -> med -inf, sd NaN
        # 6: [3., +0., -0.] -> med +0. (signbit False), sd sqrt(3)
        base_vals = [99.0, np.nan, -np.inf, 3.0, np.inf, -0.0, 0.0, 11.0]
        base_valid = [False, True, True, True, True, True, True, True]
        pos = [0, 1, 7, 2, 4, 5, 6, 5, 4, 3, 2, 3, 6, 5]
        bounds = [0, 2, 3, 5, 8, 10, 12, 14]
        groups = [gi for gi, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])) for _ in range(e - s)]
        vals = [base_vals[p] for p in pos]
        valids = [base_valid[p] for p in pos]

        for mode in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            med, sd = self.reduced(groups, vals, pa.float64(), valid=valids, mode=mode)
            self.assertEqual(med[:2], [None, 11.0])
            self.assertEqual(sd[:2], [None, None])
            self.assertTrue(math.isnan(med[2]) and math.isnan(sd[2]))
            self.assertTrue(np.signbit(med[3]))
            self.assertEqual(sd[3], 0.0)
            self.assertEqual(med[4:6], [np.inf, -np.inf])
            self.assertTrue(math.isnan(sd[4]) and math.isnan(sd[5]))
            self.assertFalse(np.signbit(med[6]))

        self.assertEqual(self.reduced([], [], pa.float64()), ([], []))
        self.assertEqual(self.reduced([0], [1.0], pa.float64(), valid=[False]), ([None], [None]))

    def test_accurate_finite_extremes_and_input_types(self):
        tiny = float(np.nextafter(0.0, 1.0))
        maximum = float(np.finfo(np.float64).max)
        huge = 1e300
        pairs = [
            [1e16, 1e16 + 2.0],
            [huge, math.nextafter(huge, math.inf)],
            [-1e308, 1e308],
            [-maximum, maximum],
            [tiny, 3 * tiny],
            [maximum, maximum],
            [1.0, 1.00000000000001, 3.0, 1.0, 1.0],
        ]
        groups = [gi for gi, grp in enumerate(pairs) for _ in grp]
        flat = [x for grp in pairs for x in grp]
        med, sd = self.reduced(groups, flat, pa.float64(), mode=AUTO)
        self.assertEqual(med[:6], [1e16 + 1.0, huge + (pairs[1][1] - huge) / 2, 0.0, 0.0, 2 * tiny, maximum])
        self.assertEqual(sd[3], math.inf)
        for i in (0, 1, 2, 4, 5, 6):
            self.assertTrue(math.isclose(sd[i], statistics.stdev(pairs[i]), rel_tol=4e-16), (i, sd[i]))

        i32_vals = [-(2**31), 2**31 - 1, 2**31 - 1]
        self.assertEqual(self.reduced([0, 0, 0], i32_vals, pa.int32(), want_sd=False), ([float(2**31 - 1)], None))
        both = self.reduced([0, 0, 0], i32_vals, pa.int32())
        self.assertEqual(self.reduced([0, 0, 0], i32_vals, pa.int32(), want_med=False), (None, both[1]))

    def test_scratch_failure_rolls_back_and_can_retry(self):
        self.context = self.new_context(budget=4 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        ntbl = self.native_table(pa.table({
            "g": pa.array(np.zeros(16_384, dtype=np.int32)),
            "v": pa.array(np.zeros(16_384, dtype=np.float64)),
        }))
        ready = self.memory()
        blocker = c.c_void_p()
        self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 32768, c.byref(blocker)))
        c_key = c.c_int64(0)
        specs = (AggSpec * 2)(agg_spec(AGG_MEDIAN, 1), agg_spec(AGG_STD_SAMP, 1))
        names = (c.c_char_p * 2)(b"med", b"sd")
        opts = group_opts()
        out = c.c_void_p(12)
        try:
            pinned = self.memory().total
            self.assertEqual(self.lib.ma_table_group_aggregate(
                self.context, ntbl, c.byref(c_key), 1, specs, names, 2, c.byref(opts), CPU, c.byref(out)), EOOM)
            self.assertEqual(out.value, 12)
            self.assertEqual(self.memory().total, pinned)
        finally:
            self.lib.ma_buffer_release(blocker)
        self.ok(self.lib.ma_table_group_aggregate(
            self.context, ntbl, c.byref(c_key), 1, specs, names, 2, c.byref(opts), CPU, c.byref(out)))
        self.tables.append(out.value)
        res, _ = self.read_stream(out.value)
        self.assertEqual(res.to_pydict(), {"g": [0], "med": [0.0], "sd": [0.0]})

    def test_many_groups_match_independent_reference(self):
        rng = np.random.default_rng(785)
        values = rng.integers(-30000, 30000, 30_000, dtype=np.int32)
        order = rng.permutation(len(values))
        ordered_vals = values[order]
        groups = np.repeat(np.arange(150, dtype=np.int32), 200)
        med, sd = self.reduced(groups, ordered_vals, pa.int32())
        grouped = ordered_vals.reshape(150, 200)
        np.testing.assert_array_equal(med, np.median(grouped, axis=1))
        np.testing.assert_allclose(sd, np.std(grouped, axis=1, ddof=1), rtol=5e-16)

    def test_invalid_specs_and_outputs_leave_sentinels(self):
        ntbl = self.native_table(pa.table({
            "g": pa.array([0, 0], pa.int32()),
            "v": pa.array([9.0, 0.5], pa.float64()),
            "s": pa.array(["a", "b"]),
        }))
        c_key = c.c_int64(0)
        opts = group_opts()
        name = c.c_char_p(b"out")
        sentinel = c.c_void_p(77)

        for spec, route, code in (
            (agg_spec(AGG_MEDIAN, -1), CPU, EINVAL),
            (agg_spec(AGG_MEDIAN, 99), CPU, EINVAL),
            (AggSpec(c.sizeof(AggSpec), 1, AGG_MEDIAN, 0, 1, 0), CPU, EINVAL),
            (agg_spec(AGG_VAR_SAMP, 2), CPU, ENOTSUP),
            (agg_spec(999, 1), CPU, ENOTSUP),
        ):
            self.assertEqual(self.lib.ma_table_group_aggregate(
                self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                c.byref(opts), route, c.byref(sentinel)), code)
            self.assertEqual(sentinel.value, 77)
        if self.storage_kind != 2:
            spec = agg_spec(AGG_MEDIAN, 1)
            self.assertEqual(self.lib.ma_table_group_aggregate(
                self.context, ntbl, c.byref(c_key), 1, c.byref(spec), c.byref(name), 1,
                c.byref(opts), GPU, c.byref(sentinel)), ENOTSUP)
            self.assertEqual(sentinel.value, 77)


if __name__ == "__main__":
    unittest.main()
