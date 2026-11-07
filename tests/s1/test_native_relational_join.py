"""Nullable unique-key left lookup against an independent Python key-to-row map.

Run with MA_S1_ARROW_STORAGE=metal for forced GPU and CPU on the same buffers;
MA_S1_POISON=1 checks all payload and bitmap bytes, including their tails.
"""
import ctypes as c
import os
import random
import unittest

import numpy as np
import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU, NativeSelectionCase


def chunked_keys(values, boundaries, dtype=pa.int64()):
    # Keep a nonzero input offset on both sides of each (possibly empty) cut.
    data = pa.array([42, *values, -42], type=dtype)
    cuts = [0, *boundaries, len(values)]
    return pa.chunked_array([data.slice(1 + begin, end - begin) for begin, end in zip(cuts, cuts[1:])])


class NativeLeftLookupTests(NativeSelectionCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lib.ma_chunked_left_lookup_i64.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.POINTER(c.c_void_p)]
        cls.lib.ma_chunked_left_lookup_i64.restype = c.c_int
        cls.lib.ma_chunked_left_lookup_i32.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint32,
                                                       c.c_int, c.POINTER(c.c_void_p)]
        cls.lib.ma_chunked_left_lookup_i32.restype = c.c_int
        cls.lib.ma_chunked_left_gather_i64.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, c.POINTER(c.c_void_p)]
        cls.lib.ma_chunked_left_gather_i64.restype = c.c_int
        cls.lib.ma_context_execution_info.argtypes = [c.c_void_p, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int

    def dispatches(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info.gpu_dispatches

    def check_lookup(self, probe, build, cardinality=None):
        lhs = self.import_chunked(probe, pa.field("probe", probe.type))
        rhs = self.import_chunked(build, pa.field("build", build.type))
        right = build.to_pylist()
        mapping = {key: i for i, key in enumerate(right)}
        expect = [mapping.get(key) for key in probe.to_pylist()]
        missing = expect.count(None)
        expected_values = np.array([-1 if i is None else i for i in expect], dtype="<i8").tobytes()
        expected_bitmap = np.packbits([i is not None for i in expect], bitorder="little").tobytes() if missing else None
        for route in ((CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)):
            with self.subTest(route=route):
                before = self.dispatches()
                out = c.c_void_p(17)
                if cardinality is None:
                    status = self.lib.ma_chunked_left_lookup_i64(self.context, lhs, rhs, route, c.byref(out))
                else:
                    status = self.lib.ma_chunked_left_lookup_i32(self.context, lhs, rhs, cardinality, route, c.byref(out))
                if len(mapping) != len(right):
                    self.assertEqual(status, ENOTSUP)
                    self.assertEqual(out.value, 17)
                    self.assertEqual(self.diagnostic(), "left lookup requires unique build keys")
                    continue
                self.ok(status)
                self.columns.append(out.value)
                self.assertEqual(self.dispatches() > before, route == GPU and bool(len(probe) or len(build)))
                result, field = self.export_array(out.value)
                self.assertEqual(field, pa.field("", pa.int64(), nullable=True))
                self.assertEqual(result.to_pylist(), expect)
                self.assertEqual(result.null_count, missing)
                validity, values = result.buffers()
                self.assertEqual(None if validity is None else validity.to_pybytes(), expected_bitmap)
                self.assertEqual(b"" if values is None else values.to_pybytes(), expected_values)

    def test_int32_holes_chunks_nulls_and_outside_probes(self):
        for left, right, cardinality in (
                ([6, 1, None, -1, 2**31-1, -2**31, 0, 2, None], [6, None, 0, 2], 7),
                ([None, 0, 1, -1], [], 1), ([], [], 1),
                ([], [0, None, 0], 7), ([None, 1], [None, 1, None], 7)):
            self.check_lookup(chunked_keys(left, [0, 0, len(left)//2], pa.int32()),
                              chunked_keys(right, [0, 0, len(right)//2], pa.int32()), cardinality)
        rng = random.Random(834)
        right = list(range(1, 5501))
        rng.shuffle(right)
        right = right[:5000]
        left = [None if i % 101 == 0 else rng.randrange(-2, 5505) for i in range(16641)]
        self.check_lookup(chunked_keys(left, [1, 1, 8191], pa.int32()),
                          chunked_keys(right, [256, 256, 4099], pa.int32()), 5501)

    def test_int32_domain_rejection_and_argument_sentinels(self):
        field = pa.field("key", pa.int32())
        probe = self.import_chunked(chunked_keys([], [], pa.int32()), field)
        in_range = self.import_chunked(chunked_keys([0, 1], [], pa.int32()), field)
        routes = (CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)
        for values in ([0, -1], [0, 5], [0, 1, 99]):
            build = self.import_chunked(chunked_keys(values, [1, 1], pa.int32()), field)
            for route in routes:
                out = c.c_void_p(17)
                status = self.lib.ma_chunked_left_lookup_i32(self.context, probe, build, 5, route, c.byref(out))
                self.assertEqual(status, ENOTSUP)
                self.assertEqual(out.value, 17)
                self.assertEqual(self.diagnostic(), "int32 build key outside declared dense domain")
        wide = self.import_chunked(chunked_keys([0], []), pa.field("key", pa.int64()))
        for left, right, cardinality, route, status in (
                (probe, in_range, 0, CPU, ENOTSUP), (probe, in_range, 6, CPU, ENOTSUP),
                (probe, in_range, 2**32-1, CPU, ENOTSUP), (wide, in_range, 5, CPU, ENOTSUP),
                (probe, wide, 1, CPU, ENOTSUP), (None, in_range, 5, CPU, EINVAL),
                (probe, in_range, 5, 99, EINVAL)):
            out = c.c_void_p(17)
            self.assertEqual(self.lib.ma_chunked_left_lookup_i32(self.context, left, right, cardinality,
                                                                route, c.byref(out)), status)
            self.assertEqual(out.value, 17)
        if self.storage_kind != 2:
            out = c.c_void_p(17)
            self.assertEqual(self.lib.ma_chunked_left_lookup_i32(self.context, probe, in_range, 5,
                                                                GPU, c.byref(out)), ENOTSUP)
            self.assertEqual(out.value, 17)

    def test_int32_budget_failure_releases_work(self):
        field = pa.field("key", pa.int32())
        probe = chunked_keys([0, None, 2] * 8192, [], pa.int32())
        build = chunked_keys([0, 1, 2], [], pa.int32())
        self.import_chunked(probe, field)
        self.import_chunked(build, field)
        budget = self.memory().owned + len(probe) * 4
        self.context = self.new_context(budget)
        lhs, rhs = self.import_chunked(probe, field), self.import_chunked(build, field)
        before = self.memory().owned
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            out = c.c_void_p(17)
            self.assertEqual(self.lib.ma_chunked_left_lookup_i32(self.context, lhs, rhs, 7, route,
                                                                c.byref(out)), EOOM)
            self.assertEqual(out.value, 17)
            self.assertEqual(self.memory().owned, before)
            self.assertEqual(self.memory().reserved, 0)
            self.assertEqual(self.memory().scratch, 0)

    def test_left_gather_values_validity_and_duplicates(self):
        gather = self.lib.ma_chunked_left_gather_i64
        field = pa.field("", pa.int64())
        cases = [
            ([3, None, 1, 2], [None, -(1 << 63), (1 << 63) - 1, 0], [None, 2, 3, 1, 4, None, 9]),
            ([-(1 << 63), 7, None], [8, None, 9], [7, None, 8, -(1 << 63)]),
            ([1, 0], [2, 3], [0, 1]), ([1], [None], [1, 4]),
            ([], [], [4, None]), ([], [], []),
            ([0, 1, 0], [10, 20, 30], []), ([None, 1, None], [1, 2, 3], [1, None]),
        ]
        routes = (CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)
        for right, values, left in cases:
            with self.subTest(build=right, probe=left):
                build = self.import_chunked(chunked_keys(right, [0, len(right) // 2]), field)
                payload = self.import_chunked(chunked_keys(values, [len(values) // 3, len(values)]), field)
                probe = self.import_chunked(chunked_keys(left, [len(left) // 2]), field)
                items = dict(zip(right, values, strict=True))
                expected = [items.get(key) for key in left]
                for route in routes:
                    out = c.c_void_p(17)
                    status = gather(self.context, probe, build, payload, route, c.byref(out))
                    if len(items) != len(right):
                        self.assertEqual(status, ENOTSUP)
                        self.assertEqual(self.diagnostic(), "left lookup requires unique build keys")
                        self.assertEqual(out.value, 17)
                        continue
                    self.ok(status)
                    self.columns.append(out.value)
                    arr, _ = self.export_array(out.value)
                    self.assertEqual(arr.to_pylist(), expected)
                    valid, data = arr.buffers()
                    bits = np.packbits(np.array([v is not None for v in expected], dtype=bool),
                                       bitorder="little").tobytes()
                    self.assertEqual(None if valid is None else valid.to_pybytes(), bits if None in expected else None)
                    expected_bytes = np.array([v if v is not None else 0 for v in expected], dtype="<i8").tobytes()
                    self.assertEqual(b"" if data is None else data.to_pybytes(), expected_bytes)

    def test_left_gather_argument_validation(self):
        gather = self.lib.ma_chunked_left_gather_i64
        field = pa.field("k", pa.int64())
        keys = self.import_chunked(chunked_keys([0, 1], []), field)
        short = self.import_chunked(chunked_keys([8], []), field)
        bad = self.import_chunked(pa.chunked_array([[0, 1]], type=pa.int32()), pa.field("qty", pa.int32()))
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            self.rejected(lambda out: gather(self.context, keys, keys, short, route, out), EINVAL)
            self.rejected(lambda out: gather(self.context, keys, keys, bad, route, out), ENOTSUP)
            self.rejected(lambda out: gather(self.context, bad, keys, keys, route, out), ENOTSUP)
            self.rejected(lambda out: gather(self.context, keys, bad, keys, route, out), ENOTSUP)
            for pos in range(3):
                args = [keys, keys, keys]
                args[pos] = None
                self.rejected(lambda out: gather(self.context, *args, route, out), EINVAL)
            self.assertEqual(gather(self.context, keys, keys, keys, route, None), EINVAL)
        self.rejected(lambda out: gather(self.context, keys, keys, keys, 99, out), EINVAL)

    def test_left_gather_late_allocation_failure_rolls_back(self):
        field = pa.field("v", pa.int64())
        sources = (chunked_keys([0, 1, 2, None, 3] * 16385, [7, 66]),
                   chunked_keys([0, 1, 2, 3], [1]), chunked_keys([11, None, 19, 23], [2]))

        def inputs():
            return [self.import_chunked(column, field) for column in sources]

        gather = self.lib.ma_chunked_left_gather_i64
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            with self.subTest(route=route):
                self.context = self.new_context()
                args = inputs()
                out = c.c_void_p()
                self.ok(gather(self.context, *args, route, c.byref(out)))
                self.columns.append(out.value)
                self.assertEqual(self.info(out.value).null_count, 2 * 16385)
                # One byte below the measured admission peak forces late
                # failure after successful input import and scratch allocation.
                limit = self.memory().peak - 1
                self.drop_column(out.value)
                self.context = self.new_context(limit)
                args = inputs()
                for _ in range(2):
                    self.rejected(lambda dest: gather(self.context, *args, route, dest), EOOM, reserves=True)
                    self.assertEqual(self.memory().scratch, 0)
                self.assertGreater(self.memory().peak, self.memory().owned)

    def test_dense_and_sparse_original_positions(self):
        edge = 1 << 63
        for right, left in [
                ([2, None, 0, 1], [1, 3, None, 2, 2, 0, None, -1]),
                ([None, edge - 1, -edge, -3, 0], [-edge, None, edge - 1, 0, -3, -3, 4, -1, 8]),
                ([0, 1], [0, 0, 1]), ([None], [None, None]), ([None], [0, None])]:
            with self.subTest(build=right):
                self.check_lookup(chunked_keys(left, [1, 1]), chunked_keys(right, [1]))

    def test_compact_shifted_domains_at_both_int64_limits(self):
        low, high = -(1 << 63), (1 << 63) - 1
        for base in (low, -3, high - 3):
            with self.subTest(base=base):
                right = [base + 3, None, base, base + 2]
                # Include the unoccupied interior slot and both int64 extremes.
                left = [base + 1, base + 2, base + 3, None, low, high, base, base + 1]
                self.check_lookup(chunked_keys(left, [0, 3, 7]), chunked_keys(right, [1, 1, 3]))

    def test_compact_cpu_lookup_fits_budget_below_sorted_pair_storage(self):
        count = 32768
        right = [-(1 << 62) + ((i * 73) % count) for i in range(count)]
        build = chunked_keys(right, [128, 1024])
        probe = chunked_keys([right[71], None, right[-1], (1 << 63) - 1], [1])
        field = pa.field("key", pa.int64())
        self.import_chunked(probe, field)
        self.import_chunked(build, field)
        # The direct table needs four bytes per key. The previous sorted
        # BuildRow pairs alone needed sixteen, even for this four-row probe.
        self.context = self.new_context(self.memory().owned + 8 * count)
        lhs = self.import_chunked(probe, field)
        rhs = self.import_chunked(build, field)
        for route in (CPU, AUTO):
            out = c.c_void_p()
            self.ok(self.lib.ma_chunked_left_lookup_i64(self.context, lhs, rhs, route, c.byref(out)))
            self.columns.append(out.value)
            self.assertEqual(self.export_array(out.value)[0].to_pylist(), [71, None, count - 1, None])
            self.drop_column(out.value)
            self.assertLessEqual(self.memory().peak, self.memory().limit)

    def test_empty_sides(self):
        empty = pa.chunked_array([], type=pa.int64())
        self.check_lookup(empty, empty)
        self.check_lookup(empty, chunked_keys([1, 0], []))
        self.check_lookup(chunked_keys([None, -1, 0, 1], [1, 1]), empty)

    def test_separated_duplicate_refused_even_with_empty_probe(self):
        for right in ([0, 1, 0], [None, 8, None], [-(1 << 63), 2, -(1 << 63)]):
            for left in ([], [4, 8, None]):
                with self.subTest(build=right, probe=left):
                    self.check_lookup(chunked_keys(left, []), chunked_keys(right, [1, 1, 2]))

    def test_tight_budget_releases_partial_work(self):
        field = pa.field("key", pa.int64())
        for sparse in (False, True):
            right = list(range(263)) if not sparse else [-i * (1 << 37) for i in range(263)]
            build = chunked_keys(right, [])
            probe = chunked_keys([None, *([right[-1], 8199] * 4099)], [])
            with self.subTest(sparse=sparse):
                self.context = self.new_context()
                self.import_chunked(probe, field)
                self.import_chunked(build, field)
                # Charge enough for scratch but less than the required int64
                # positions alone, accounting for the host's own page padding.
                budget = self.memory().owned + len(probe) * 4
                self.context = self.new_context(budget)
                lhs = self.import_chunked(probe, field)
                rhs = self.import_chunked(build, field)
                for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
                    for _ in range(2):
                        self.rejected(lambda out: self.lib.ma_chunked_left_lookup_i64(
                            self.context, lhs, rhs, route, out), EOOM, reserves=True)
                        self.assertEqual(self.memory().scratch, 0)

    @unittest.skipUnless(os.environ.get("MA_P2_LARGE") == "1", "large P2 null-join refusal")
    def test_refuses_eighty_billion_potential_null_matches(self):
        def input_keys(rows):
            mask = np.zeros(rows, dtype=bool)
            mask[::20] = True
            array = pa.array(np.arange(rows, dtype=np.int64), mask=mask)
            return self.import_chunked(pa.chunked_array([array]), pa.field("id", pa.int64()))

        # Materializing a many-to-many oracle would expand just its nulls to
        # 800,000 * 100,000 rows. Uniqueness must fail on the original inputs.
        probe, build = input_keys(16_000_000), input_keys(2_000_000)
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            self.rejected(lambda out: self.lib.ma_chunked_left_lookup_i64(
                self.context, probe, build, route, out), ENOTSUP, reserves=True)

    def test_shuffled_large_build_and_probe_partial_tiles(self):
        rng = random.Random(20261106)
        for sparse in (False, True):
            right = list(range(4099))
            if sparse:
                right = [(key - 2050) * (1 << 37) for key in right]
            right[7] = None
            rng.shuffle(right)
            left = rng.choices([*right, -1, 9000], k=16387)
            with self.subTest(sparse=sparse):
                self.check_lookup(chunked_keys(left, [3, 127, 127, 4096, 16384]),
                                  chunked_keys(right, [0, 257, 511, 511, 4095]))


if __name__ == "__main__":
    unittest.main()
