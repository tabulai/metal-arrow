"""Nullable unique-key left lookup and gather through ABI v1 ma_table_join_indexers and ma_table_join."""
import ctypes as c
import os
import random
import unittest

import numpy as np
import pyarrow as pa

from decimal import Decimal
import struct

from test_native_arrow import ArrowSchema, release
from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU
from test_native_table import JoinIndexersResult, JoinOptions, NativeTableCase

EOVERFLOW = 3
JOIN_INNER = 0
JOIN_LEFT = 1
JOIN_SEMI = 2
JOIN_ANTI = 3
NULL_KEYS_MATCH = 0
NULL_KEYS_NEVER = 1
JOIN_BUILD_ANY = 0
JOIN_BUILD_UNIQUE = 1
JOIN_WRITABLE_RIGHT_INDEXER = 1


def chunked_keys(values, boundaries, dtype=pa.int64()):
    data = pa.array([42, *values, -42], type=dtype)
    cuts = [0, *boundaries, len(values)]
    return pa.chunked_array([data.slice(1 + begin, end - begin) for begin, end in zip(cuts, cuts[1:])])


def left_unique_opts():
    return JoinOptions(c.sizeof(JoinOptions), 1, JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE, 0, 0)


class NativeLeftLookupTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lib.ma_context_execution_info.argtypes = [c.c_void_p, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int

    def dispatches(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info.gpu_dispatches

    def call_indexers(self, lhs_tbl, rhs_tbl, route):
        key_idx = c.c_int64(0)
        opts = left_unique_opts()
        out = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
        status = self.lib.ma_table_join_indexers(
            self.context, lhs_tbl, rhs_tbl, c.byref(key_idx), c.byref(key_idx), 1,
            c.byref(opts), route, c.byref(out)
        )
        return status, out

    def check_lookup(self, probe, build):
        lhs = self.native_table(pa.table({"k": probe}))
        rhs = self.native_table(pa.table({"k": build}))
        right = build.to_pylist()
        mapping = {key: i for i, key in enumerate(right)}
        expect = [mapping.get(key) for key in probe.to_pylist()]
        missing = expect.count(None)
        expected_values = np.array([-1 if i is None else i for i in expect], dtype="<i8").tobytes()
        expected_bitmap = np.packbits([i is not None for i in expect], bitorder="little").tobytes() if missing else None

        for route in ((CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)):
            with self.subTest(route=route):
                before = self.dispatches()
                status, out = self.call_indexers(lhs, rhs, route)
                if len(mapping) != len(right):
                    self.assertEqual(status, ENOTSUP)
                    self.assertEqual((out.left_indices, out.right_indices, out.num_rows), (13, 17, -99))
                    self.assertEqual(self.diagnostic(), "left lookup requires unique build keys")
                    continue
                self.ok(status)
                self.assertIsNone(out.left_indices)
                self.columns.append(out.right_indices)
                self.assertEqual(out.num_rows, len(probe))
                self.assertEqual(self.dispatches() > before, route == GPU and bool(len(probe) or len(build)))
                result, field = self.export_array(out.right_indices)
                self.assertEqual(field, pa.field("", pa.int64(), nullable=True))
                self.assertEqual(result.to_pylist(), expect)
                self.assertEqual(result.null_count, missing)
                validity, values = result.buffers()
                self.assertEqual(None if validity is None else validity.to_pybytes(), expected_bitmap)
                self.assertEqual(b"" if values is None else values.to_pybytes(), expected_values)

    def test_int32_holes_chunks_nulls_and_outside_probes(self):
        for left, right in (
            ([6, 1, None, -1, 2**31 - 1, -(2**31), 0, 2, None], [6, None, 0, 2]),
            ([None, 0, 1, -1], []),
            ([], []),
            ([], [0, None, 0]),
            ([None, 1], [None, 1, None]),
        ):
            self.check_lookup(
                chunked_keys(left, [0, 0, len(left) // 2], pa.int32()),
                chunked_keys(right, [0, 0, len(right) // 2], pa.int32()),
            )
        rng = random.Random(834)
        right = list(range(1, 5501))
        rng.shuffle(right)
        right = right[:5000]
        left = [None if i % 101 == 0 else rng.randrange(-2, 5505) for i in range(16641)]
        self.check_lookup(
            chunked_keys(left, [1, 1, 8191], pa.int32()),
            chunked_keys(right, [256, 256, 4099], pa.int32()),
        )

    def test_indexers_argument_sentinels_and_type_compatibility(self):
        probe = self.native_table(pa.table({"k": chunked_keys([], [], pa.int32())}))
        in_range = self.native_table(pa.table({"k": chunked_keys([0, 1], [], pa.int32())}))
        str_tbl = self.native_table(pa.table({"k": pa.array(["a", "b"])}))
        key_idx = c.c_int64(0)
        opts = left_unique_opts()

        for left, right, n_keys, route, status in (
            (probe, str_tbl, 1, CPU, ENOTSUP),
            (str_tbl, in_range, 1, CPU, ENOTSUP),
            (None, in_range, 1, CPU, EINVAL),
            (probe, in_range, 0, CPU, EINVAL),
            (probe, in_range, 1, 99, EINVAL),
        ):
            out = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
            self.assertEqual(self.lib.ma_table_join_indexers(
                self.context, left, right, c.byref(key_idx), c.byref(key_idx), n_keys,
                c.byref(opts), route, c.byref(out)), status)
            self.assertEqual((out.left_indices, out.right_indices, out.num_rows), (13, 17, -99))
        if self.storage_kind != 2:
            out = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
            self.assertEqual(self.lib.ma_table_join_indexers(
                self.context, probe, in_range, c.byref(key_idx), c.byref(key_idx), 1,
                c.byref(opts), GPU, c.byref(out)), ENOTSUP)
            self.assertEqual((out.left_indices, out.right_indices, out.num_rows), (13, 17, -99))

    def test_int32_budget_failure_releases_work(self):
        probe = chunked_keys([0, None, 2] * 8192, [], pa.int32())
        build = chunked_keys([0, 1, 2], [], pa.int32())
        self.native_table(pa.table({"k": probe}))
        self.native_table(pa.table({"k": build}))
        budget = self.memory().owned + len(probe) * 4
        self.context = self.new_context(budget)
        lhs = self.native_table(pa.table({"k": probe}))
        rhs = self.native_table(pa.table({"k": build}))
        before = self.memory().owned
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            status, out = self.call_indexers(lhs, rhs, route)
            self.assertEqual(status, EOOM)
            self.assertEqual((out.left_indices, out.right_indices, out.num_rows), (13, 17, -99))
            self.assertEqual(self.memory().owned, before)
            self.assertEqual(self.memory().reserved, 0)
            self.assertEqual(self.memory().scratch, 0)

    def test_left_join_table_values_validity_and_duplicates(self):
        cases = [
            ([3, None, 1, 2], [None, -(1 << 63), (1 << 63) - 1, 0], [None, 2, 3, 1, 4, None, 9]),
            ([-(1 << 63), 7, None], [8, None, 9], [7, None, 8, -(1 << 63)]),
            ([1, 0], [2, 3], [0, 1]),
            ([1], [None], [1, 4]),
            ([], [], [4, None]),
            ([], [], []),
            ([0, 1, 0], [10, 20, 30], []),
            ([None, 1, None], [1, 2, 3], [1, None]),
        ]
        routes = (CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)
        key_idx = c.c_int64(0)
        opts = left_unique_opts()
        for right, values, left in cases:
            with self.subTest(build=right, probe=left):
                ltbl = self.native_table(pa.table({"k": chunked_keys(left, [len(left) // 2])}))
                rtbl = self.native_table(pa.table({
                    "k": chunked_keys(right, [0, len(right) // 2]),
                    "qty": chunked_keys(values, [len(values) // 3, len(values)]),
                }))
                items = dict(zip(right, values, strict=True))
                expected = [items.get(key) for key in left]
                for route in routes:
                    out = c.c_void_p(17)
                    status = self.lib.ma_table_join(
                        self.context, ltbl, rtbl, c.byref(key_idx), c.byref(key_idx), 1,
                        b"_x", b"_y", c.byref(opts), route, c.byref(out))
                    if len(items) != len(right):
                        self.assertEqual(status, ENOTSUP)
                        self.assertEqual(self.diagnostic(), "left lookup requires unique build keys")
                        self.assertEqual(out.value, 17)
                        continue
                    self.ok(status)
                    self.tables.append(out.value)
                    got, _ = self.read_stream(out.value)
                    arr = got["qty"].combine_chunks()
                    self.assertEqual(arr.to_pylist(), expected)
                    valid, data = arr.buffers()
                    bits = np.packbits(np.array([v is not None for v in expected], dtype=bool),
                                       bitorder="little").tobytes()
                    self.assertEqual(None if valid is None else valid.to_pybytes(), bits if None in expected else None)
                    expected_bytes = np.array([v if v is not None else 0 for v in expected], dtype="<i8").tobytes()
                    self.assertEqual(b"" if data is None else data.to_pybytes(), expected_bytes)

    def test_left_join_late_allocation_failure_rolls_back(self):
        probe_c = chunked_keys([0, 1, 2, None, 3] * 16385, [7, 66])
        build_c = chunked_keys([0, 1, 2, 3], [1])
        pay_c = chunked_keys([11, None, 19, 23], [2])
        key_idx = c.c_int64(0)
        opts = left_unique_opts()

        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            with self.subTest(route=route):
                self.context = self.new_context()
                ltbl = self.native_table(pa.table({"k": probe_c}))
                rtbl = self.native_table(pa.table({"k": build_c, "qty": pay_c}))
                out = c.c_void_p()
                self.ok(self.lib.ma_table_join(
                    self.context, ltbl, rtbl, c.byref(key_idx), c.byref(key_idx), 1,
                    b"_x", b"_y", c.byref(opts), route, c.byref(out)))
                got, _ = self.read_stream(out.value)
                self.assertEqual(got["qty"].null_count, 2 * 16385)
                self.lib.ma_table_release(out.value)

                # Tight budget smaller than required output payload buffer forces EOOM rollback.
                self.context = self.new_context()
                ltbl = self.native_table(pa.table({"k": probe_c}))
                rtbl = self.native_table(pa.table({"k": build_c, "qty": pay_c}))
                tight = self.memory().owned + len(probe_c) * 4
                self.context = self.new_context(tight)
                ltbl = self.native_table(pa.table({"k": probe_c}))
                rtbl = self.native_table(pa.table({"k": build_c, "qty": pay_c}))
                for _ in range(2):
                    self.rejected(
                        lambda dest: self.lib.ma_table_join(
                            self.context, ltbl, rtbl, c.byref(key_idx), c.byref(key_idx), 1,
                            b"_x", b"_y", c.byref(opts), route, dest),
                        EOOM,
                        reserves=True,
                    )
                    self.assertEqual(self.memory().scratch, 0)

    def test_dense_sparse_and_compact_shifted_int64_domains(self):
        edge = 1 << 63
        for right, left in [
            ([2, None, 0, 1], [1, 3, None, 2, 2, 0, None, -1]),
            ([None, edge - 1, -edge, -3, 0], [-edge, None, edge - 1, 0, -3, -3, 4, -1, 8]),
            ([0, 1], [0, 0, 1]),
            ([None], [None, None]),
            ([None], [0, None]),
        ]:
            with self.subTest(build=right):
                self.check_lookup(chunked_keys(left, [1, 1]), chunked_keys(right, [1]))

        low, high = -(1 << 63), (1 << 63) - 1
        for base in (low, -3, high - 3):
            right = [base + 3, None, base, base + 2]
            left = [base + 1, base + 2, base + 3, None, low, high, base, base + 1]
            self.check_lookup(chunked_keys(left, [0, 3, 7]), chunked_keys(right, [1, 1, 3]))

    def test_compact_cpu_lookup_fits_budget_below_sorted_pair_storage(self):
        count = 32768
        right = [-(1 << 62) + ((i * 73) % count) for i in range(count)]
        build = chunked_keys(right, [128, 1024])
        probe = chunked_keys([right[71], None, right[-1], (1 << 63) - 1], [1])
        self.native_table(pa.table({"k": probe}))
        self.native_table(pa.table({"k": build}))
        self.context = self.new_context(self.memory().owned + 8 * count)
        lhs = self.native_table(pa.table({"k": probe}))
        rhs = self.native_table(pa.table({"k": build}))
        for route in (CPU, AUTO):
            status, out = self.call_indexers(lhs, rhs, route)
            self.ok(status)
            self.columns.append(out.right_indices)
            self.assertEqual(self.export_array(out.right_indices)[0].to_pylist(), [71, None, count - 1, None])
            self.drop_column(out.right_indices)
            self.assertLessEqual(self.memory().peak, self.memory().limit)

    def test_empty_sides_duplicates_and_shuffled_partial_tiles(self):
        empty = pa.chunked_array([], type=pa.int64())
        self.check_lookup(empty, empty)
        self.check_lookup(empty, chunked_keys([1, 0], []))
        self.check_lookup(chunked_keys([None, -1, 0, 1], [1, 1]), empty)

        for right in ([0, 1, 0], [None, 8, None], [-(1 << 63), 2, -(1 << 63)]):
            for left in ([], [4, 8, None]):
                self.check_lookup(chunked_keys(left, []), chunked_keys(right, [1, 1, 2]))

        rng = random.Random(20261106)
        for sparse in (False, True):
            right = list(range(4099))
            if sparse:
                right = [(key - 2050) * (1 << 37) for key in right]
            right[7] = None
            rng.shuffle(right)
            left = rng.choices([*right, -1, 9000], k=16387)
            self.check_lookup(
                chunked_keys(left, [3, 127, 127, 4096, 16384]),
                chunked_keys(right, [0, 257, 511, 511, 4095]),
            )

    @unittest.skipUnless(os.environ.get("MA_P2_LARGE") == "1", "large P2 null-join refusal")
    def test_refuses_eighty_billion_potential_null_matches(self):
        def input_table(rows):
            mask = np.zeros(rows, dtype=bool)
            mask[::20] = True
            array = pa.array(np.arange(rows, dtype=np.int64), mask=mask)
            return self.native_table(pa.table({"id": array}))

        probe, build = input_table(16_000_000), input_table(2_000_000)
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            status, _ = self.call_indexers(probe, build, route)
            self.assertEqual(status, ENOTSUP)


def _array_exact_signature(arr):
    arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    t = arr.type
    bufs = arr.buffers()
    val_bytes = None if not bufs or bufs[0] is None else bufs[0].to_pybytes()
    if pa.types.is_null(t):
        return (str(t), len(arr), arr.null_count)
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        offs = b"" if bufs[1] is None else bufs[1].to_pybytes()
        return (str(t), len(arr), arr.null_count, val_bytes, offs, _array_exact_signature(arr.flatten()))
    if pa.types.is_struct(t):
        children = tuple(_array_exact_signature(arr.field(i)) for i in range(t.num_fields))
        return (str(t), len(arr), arr.null_count, val_bytes, children)
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_binary(t) or pa.types.is_large_binary(t):
        offs = b"" if bufs[1] is None else bufs[1].to_pybytes()
        data = b"" if len(bufs) < 3 or bufs[2] is None else bufs[2].to_pybytes()
        return (str(t), len(arr), arr.null_count, val_bytes, offs, data)
    # Fixed-width or boolean: check exact valid-slot values/bits and validity bitmap.
    valid_mask = [arr[i].is_valid for i in range(len(arr))]
    raw = b"" if len(bufs) < 2 or bufs[1] is None else bufs[1].to_pybytes()
    if pa.types.is_boolean(t):
        items = [arr[i].as_py() for i in range(len(arr))]
        return (str(t), len(arr), arr.null_count, val_bytes, items)
    width = t.bit_width // 8
    slots = [raw[i * width:(i + 1) * width] if valid_mask[i] else None for i in range(len(arr))]
    return (str(t), len(arr), arr.null_count, val_bytes, slots)


class NativeGeneralGpuJoinTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lib.ma_context_execution_info.argtypes = [c.c_void_p, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int
        cls.lib.ma_writable_buffer_retain.argtypes = [c.c_void_p]
        cls.lib.ma_writable_buffer_retain.restype = None
        cls.lib.ma_writable_buffer_release.argtypes = [c.c_void_p]
        cls.lib.ma_writable_buffer_release.restype = None
        cls.lib.ma_writable_buffer_data.argtypes = [c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_uint64)]
        cls.lib.ma_writable_buffer_data.restype = c.c_int

    def setUp(self):
        super().setUp()
        self.leases = []

    def tearDown(self):
        for h in reversed(self.leases):
            if h:
                self.lib.ma_writable_buffer_release(h)
        super().tearDown()

    def dispatches(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info.gpu_dispatches

    def routes(self):
        return (CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)

    def make_opts(self, kind=JOIN_INNER, null_keys=NULL_KEYS_NEVER, uniqueness=JOIN_BUILD_ANY,
                  flags=0, max_output_rows=0):
        return JoinOptions(c.sizeof(JoinOptions), 1, kind, null_keys, uniqueness, flags, max_output_rows)

    def assert_join_parity(self, left_pa, right_pa, lk_idx, rk_idx, kind, null_keys, uniqueness,
                           expect_gpu_dispatches=True):
        ltbl = self.native_table(left_pa)
        rtbl = self.native_table(right_pa)
        n_keys = len(lk_idx)
        c_lk = (c.c_int64 * n_keys)(*lk_idx)
        c_rk = (c.c_int64 * n_keys)(*rk_idx)
        opts = self.make_opts(kind=kind, null_keys=null_keys, uniqueness=uniqueness)

        ref_idx = None
        ref_tbl = None
        for route in self.routes():
            # 1. ma_table_join_indexers
            before = self.dispatches()
            out_idx = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
            st = self.lib.ma_table_join_indexers(
                self.context, ltbl, rtbl, c_lk, c_rk, n_keys, c.byref(opts), route, c.byref(out_idx)
            )
            self.ok(st)
            if out_idx.left_indices:
                self.columns.append(out_idx.left_indices)
            if out_idx.right_indices:
                self.columns.append(out_idx.right_indices)
            if route == GPU and expect_gpu_dispatches:
                self.assertGreater(self.dispatches(), before)

            l_sig = None if not out_idx.left_indices else _array_exact_signature(self.export_array(out_idx.left_indices)[0])
            r_sig = None if not out_idx.right_indices else _array_exact_signature(self.export_array(out_idx.right_indices)[0])
            cur_idx = (out_idx.num_rows, l_sig, r_sig)
            if ref_idx is None:
                ref_idx = cur_idx
            else:
                self.assertEqual(cur_idx, ref_idx)

            # 2. ma_table_join
            before_j = self.dispatches()
            out_t = c.c_void_p(19)
            st_j = self.lib.ma_table_join(
                self.context, ltbl, rtbl, c_lk, c_rk, n_keys, b"_x", b"_y", c.byref(opts), route, c.byref(out_t)
            )
            self.ok(st_j)
            self.tables.append(out_t.value)
            if route == GPU and expect_gpu_dispatches:
                self.assertGreater(self.dispatches(), before_j)

            got_pa, _ = self.read_stream(out_t.value)
            cur_tbl = (got_pa.schema, tuple(_array_exact_signature(got_pa.column(i)) for i in range(got_pa.num_columns)))
            if ref_tbl is None:
                ref_tbl = cur_tbl
            else:
                self.assertEqual(cur_tbl, ref_tbl)

        return got_pa

    def test_multimap_build_any_all_kinds_null_policies_skew_and_sliced_chunks(self):
        # High-multiplicity duplicate build keys + multiple nulls + sliced multi-chunk inputs.
        left_k = chunked_keys([7, None, 3, 99, 7, None, 1], [2, 5], pa.int32())
        left_v = chunked_keys([10, 20, 30, 40, 50, 60, 70], [3], pa.int64())
        right_k_vals = [7] * 35 + [None, 3, 7, None, 3, 88]
        right_v_vals = list(range(100, 100 + len(right_k_vals)))
        right_k = chunked_keys(right_k_vals, [5, 19, 36], pa.int32())
        right_v = chunked_keys(right_v_vals, [11, 29], pa.int64())

        left_pa = pa.table({"k": left_k, "v": left_v})
        right_pa = pa.table({"k": right_k, "v": right_v})

        for kind in (JOIN_INNER, JOIN_LEFT, JOIN_SEMI, JOIN_ANTI):
            for null_keys in (NULL_KEYS_MATCH, NULL_KEYS_NEVER):
                with self.subTest(kind=kind, null_keys=null_keys):
                    got = self.assert_join_parity(left_pa, right_pa, [0], [0], kind, null_keys, JOIN_BUILD_ANY)
                    if kind == JOIN_INNER and null_keys == NULL_KEYS_NEVER:
                        # Two probe 7s * 36 build 7s + one probe 3 * 2 build 3s = 74 rows, ordered by (left, asc right).
                        self.assertEqual(got.num_rows, 74)
                        self.assertEqual(got["v_y"].to_pylist()[:36], [*range(100, 135), 137])

        # Empty probe and empty build edge cases across all 4 join kinds.
        empty_pa = left_pa.slice(0, 0)
        for kind in (JOIN_INNER, JOIN_LEFT, JOIN_SEMI, JOIN_ANTI):
            self.assert_join_parity(empty_pa, right_pa, [0], [0], kind, NULL_KEYS_MATCH, JOIN_BUILD_ANY,
                                    expect_gpu_dispatches=False)
            self.assert_join_parity(left_pa, right_pa.slice(0, 0), [0], [0], kind, NULL_KEYS_MATCH, JOIN_BUILD_ANY,
                                    expect_gpu_dispatches=(kind in (JOIN_LEFT, JOIN_ANTI)))

        # max_output_rows overflow returns EOVERFLOW and leaves sentinel untouched.
        ltbl = self.native_table(left_pa)
        rtbl = self.native_table(right_pa)
        k0 = c.c_int64(0)
        cap_opts = self.make_opts(kind=JOIN_INNER, null_keys=NULL_KEYS_MATCH,
                                  uniqueness=JOIN_BUILD_ANY, max_output_rows=10)
        for route in self.routes():
            out_idx = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
            self.assertEqual(self.lib.ma_table_join_indexers(
                self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, c.byref(cap_opts), route, c.byref(out_idx)),
                EOVERFLOW)
            self.assertEqual((out_idx.left_indices, out_idx.right_indices, out_idx.num_rows), (13, 17, -99))

        # Tight memory budget EOOM rollback on BUILD_ANY multimap join.
        big_l = pa.table({"k": chunked_keys([1, 2, 3, None] * 2048, [1024], pa.int64())})
        big_r = pa.table({"k": chunked_keys([1, 1, 2, None] * 512, [512], pa.int64())})
        self.context = self.new_context()
        self.native_table(big_l)
        self.native_table(big_r)
        tight = self.memory().owned + 4096
        self.context = self.new_context(tight)
        bl = self.native_table(big_l)
        br = self.native_table(big_r)
        before_owned = self.memory().owned
        mm_opts = self.make_opts(kind=JOIN_INNER, null_keys=NULL_KEYS_MATCH, uniqueness=JOIN_BUILD_ANY)
        for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
            out_idx = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
            self.assertEqual(self.lib.ma_table_join_indexers(
                self.context, bl, br, c.byref(k0), c.byref(k0), 1, c.byref(mm_opts), route, c.byref(out_idx)),
                EOOM)
            self.assertEqual((out_idx.left_indices, out_idx.right_indices, out_idx.num_rows), (13, 17, -99))
            self.assertEqual(self.memory().owned, before_owned)
            self.assertEqual(self.memory().reserved, 0)
            self.assertEqual(self.memory().scratch, 0)

    def test_gpu_single_non_integer_keys_float_nan_zero_bool_temporal_and_mixed_widths(self):
        # Distinct IEEE-754 NaN payloads, -0.0, +0.0, infinities, subnormals, and Arrow NULL.
        nan1_f32 = struct.unpack("<f", struct.pack("<I", 0x7FC00001))[0]
        nan2_f32 = struct.unpack("<f", struct.pack("<I", 0xFFC00123))[0]
        sub_f32 = struct.unpack("<f", struct.pack("<I", 0x00000005))[0]
        nan1_f64 = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
        nan2_f64 = struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000abc))[0]

        # 1. Mixed float32 vs float64: -0.0 == +0.0, subnormals widen without FTZ,
        #    NaN == NaN != NULL under NULL_KEYS_MATCH, and neither matches under NULL_KEYS_NEVER!
        lf = pa.table({
            "k": pa.chunked_array([[nan1_f32, -0.0, sub_f32], [None, 1.5, float("-inf")]], type=pa.float32()),
            "id": pa.array([0, 1, 2, 3, 4, 5], pa.int32()),
        })
        rf_unique = pa.table({
            "k": pa.array([+0.0, nan2_f64, float(sub_f32), None, float("-inf")], type=pa.float64()),
            "rv": pa.array([100, 200, 300, 400, 500], pa.int32()),
        })
        got_match = self.assert_join_parity(lf, rf_unique, [0], [0], JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE)
        # Row 0 (nan1) -> 200 (nan2), NOT 400 (None)! Row 1 (-0.0) -> 100 (+0.0)! Row 2 (subnormal) -> 300! Row 3 (None) -> 400!
        self.assertEqual(got_match["rv"].to_pylist(), [200, 100, 300, 400, None, 500])

        # Under NULL_KEYS_NEVER, duplicate NaNs and duplicate NULLs on build side do NOT trigger duplicate_lookup_key,
        # and neither NaN nor NULL matches!
        rf_multi_nan_null = pa.table({
            "k": pa.array([+0.0, nan1_f64, nan2_f64, None, None, 1.5], type=pa.float64()),
            "rv": pa.array([10, 20, 30, 40, 50, 60], pa.int32()),
        })
        for kind in (JOIN_LEFT, JOIN_INNER, JOIN_SEMI, JOIN_ANTI):
            got_never = self.assert_join_parity(lf, rf_multi_nan_null, [0], [0], kind, NULL_KEYS_NEVER, JOIN_BUILD_UNIQUE)
            if kind == JOIN_LEFT:
                self.assertEqual(got_never["rv"].to_pylist(), [None, 10, None, None, 60, None])

        # Also test float64 BUILD_ANY with both null policies.
        self.assert_join_parity(lf, rf_multi_nan_null, [0], [0], JOIN_INNER, NULL_KEYS_MATCH, JOIN_BUILD_ANY)
        self.assert_join_parity(lf, rf_multi_nan_null, [0], [0], JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_ANY)

        # 2. Boolean, timestamp, uint64 (high bit set), and mixed integer widths (int8 vs int64).
        lb = pa.table({"k": pa.array([True, False, None, True], pa.bool_()), "v": pa.array([1, 2, 3, 4], pa.int32())})
        rb = pa.table({"k": pa.array([False, None], pa.bool_()), "rv": pa.array([10, 20], pa.int32())})
        self.assert_join_parity(lb, rb, [0], [0], JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE)
        self.assert_join_parity(lb, rb, [0], [0], JOIN_SEMI, NULL_KEYS_NEVER, JOIN_BUILD_UNIQUE)

        lts = pa.table({"k": pa.array([1_000_000_000, None, -500], pa.timestamp("ns")), "v": [1, 2, 3]})
        rts = pa.table({"k": pa.array([-500, 1_000_000_000, -500], pa.timestamp("ns")), "rv": [7, 8, 9]})
        self.assert_join_parity(lts, rts, [0], [0], JOIN_INNER, NULL_KEYS_MATCH, JOIN_BUILD_ANY)

        lu64 = pa.table({"k": pa.array([(1 << 63) + 5, 7, (1 << 64) - 1, None], pa.uint64())})
        ru64 = pa.table({"k": pa.array([(1 << 64) - 1, (1 << 63) + 5, None], pa.uint64()), "rv": [11, 22, 33]})
        self.assert_join_parity(lu64, ru64, [0], [0], JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE)
        self.assert_join_parity(lu64, ru64, [0], [0], JOIN_INNER, NULL_KEYS_NEVER, JOIN_BUILD_ANY)

        li8 = pa.table({"k": pa.array([-128, 0, 127, None], pa.int8())})
        ri64 = pa.table({"k": pa.array([127, -128, 5000], pa.int64()), "rv": [1, 2, 3]})
        self.assert_join_parity(li8, ri64, [0], [0], JOIN_INNER, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE)

    def test_gpu_multi_key_packed_64bit_wide_composite_decimal_and_string_keys(self):
        nan_f32 = struct.unpack("<f", struct.pack("<I", 0x7FC00077))[0]

        # 1. <= 64-bit packed multi-key with nulls & NaNs: verify (None, 5) != (0, 5) and (NaN, 5) != (None, 5).
        lp64 = pa.table({
            "a": pa.array([0.0, None, nan_f32, -0.0, 2.5], pa.float32()),
            "b": pa.array([5, 5, 5, 5, None], pa.int16()),
            "lv": pa.array([1, 2, 3, 4, 5], pa.int32()),
        })
        rp64 = pa.table({
            "a": pa.array([None, float("nan"), +0.0, 2.5], pa.float32()),
            "b": pa.array([5, 5, 5, None], pa.int16()),
            "rv": pa.array([100, 200, 300, 400], pa.int32()),
        })
        got_p64 = self.assert_join_parity(lp64, rp64, [0, 1], [0, 1], JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE)
        self.assertEqual(got_p64["rv"].to_pylist(), [300, 100, 200, 300, 400])
        got_p64_never = self.assert_join_parity(lp64, rp64, [0, 1], [0, 1], JOIN_LEFT, NULL_KEYS_NEVER, JOIN_BUILD_UNIQUE)
        self.assertEqual(got_p64_never["rv"].to_pylist(), [300, None, None, 300, None])

        # 2. > 64-bit wide composite keys: (int64, int64, float64) -> GPU equiv_join_keys route.
        lw = pa.table({
            "k1": pa.chunked_array([[1 << 40, 1 << 40], [-(1 << 45), 1 << 40]], type=pa.int64()),
            "k2": pa.chunked_array([[99, 99], [77, None]], type=pa.int64()),
            "k3": pa.chunked_array([[-0.0, float("nan")], [3.25, 1.0]], type=pa.float64()),
            "lv": pa.array(["r0", "r1", "r2", "r3"], pa.string()),
        })
        rw = pa.table({
            "k1": pa.array([1 << 40, 1 << 40, 1 << 40, -(1 << 45), 1 << 40], pa.int64()),
            "k2": pa.array([99, 99, 99, 77, None], pa.int64()),
            "k3": pa.array([+0.0, +0.0, float("nan"), 3.25, 1.0], pa.float64()),
            "rv": pa.array([[1, 2], [3], [4, 5, 6], None, []], pa.list_(pa.int32())),
        })
        for kind in (JOIN_INNER, JOIN_LEFT, JOIN_SEMI, JOIN_ANTI):
            for null_keys in (NULL_KEYS_MATCH, NULL_KEYS_NEVER):
                self.assert_join_parity(lw, rw, [0, 1, 2], [0, 1, 2], kind, null_keys, JOIN_BUILD_ANY)

        # Also test > 64-bit BUILD_UNIQUE with GPU equiv_join_keys.
        rw_uniq = rw.slice(1, 4)
        for kind in (JOIN_LEFT, JOIN_INNER, JOIN_SEMI, JOIN_ANTI):
            self.assert_join_parity(lw, rw_uniq, [0, 1, 2], [0, 1, 2], kind, NULL_KEYS_MATCH, JOIN_BUILD_UNIQUE)

        # 3. Decimal128 (16-byte fixed) keys on GPU.
        dec_t = pa.decimal128(38, 4)
        ld = pa.table({"d": pa.array([Decimal("12345678901234567890.1234"), Decimal("-99.0001"), None], dec_t)})
        rd = pa.table({
            "d": pa.array([Decimal("-99.0001"), Decimal("12345678901234567890.1234"), Decimal("-99.0001")], dec_t),
            "tag": pa.array(["neg_a", "big", "neg_b"], pa.large_string()),
        })
        self.assert_join_parity(ld, rd, [0], [0], JOIN_LEFT, NULL_KEYS_NEVER, JOIN_BUILD_ANY)

        # 4. String + integer composite keys with BUILD_ANY on GPU.
        ls = pa.table({"s": pa.array(["alpha", "beta", None, "alpha"], pa.string()), "n": pa.array([1, 2, 1, 1], pa.int32())})
        rs = pa.table({
            "s": pa.array(["alpha", "alpha", None], pa.large_string()),
            "n": pa.array([1, 1, 1], pa.int64()),
            "pay": pa.array([10, 20, 30], pa.int32()),
        })
        self.assert_join_parity(ls, rs, [0, 1], [0, 1], JOIN_LEFT, NULL_KEYS_MATCH, JOIN_BUILD_ANY)

    def test_writable_right_indexer_contract_dispatches_and_general_writable_gpu(self):
        left_pa = pa.table({
            "k": chunked_keys([20, 999, None, 10, -5], [2], pa.int64()),
            "l_str": pa.chunked_array([["a", "b"], ["c", "d", "e"]], type=pa.string()),
        })
        right_pa = pa.table({
            "k": chunked_keys([10, None, 20], [1], pa.int64()),
            "r_str": pa.chunked_array([["x"], ["y", None]], type=pa.string()),
            "r_list": pa.chunked_array([[[1, 2]], [None, [3]]], type=pa.list_(pa.int32())),
            "r_bool": pa.chunked_array([[True], [False, None]], type=pa.bool_()),
        })
        ltbl = self.native_table(left_pa)
        rtbl = self.native_table(right_pa)
        k0 = c.c_int64(0)

        w_opts = self.make_opts(kind=JOIN_LEFT, null_keys=NULL_KEYS_MATCH,
                                uniqueness=JOIN_BUILD_UNIQUE, flags=JOIN_WRITABLE_RIGHT_INDEXER)

        # 1. Invalid entry point / option combinations.
        for route in self.routes():
            out_idx = JoinIndexersResult(c.c_void_p(13), c.c_void_p(17), -99)
            self.assertEqual(self.lib.ma_table_join_indexers(
                self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, c.byref(w_opts), route, c.byref(out_idx)),
                EINVAL)
            self.assertEqual((out_idx.left_indices, out_idx.right_indices, out_idx.num_rows), (13, 17, -99))

            out_t = c.c_void_p(19)
            self.assertEqual(self.lib.ma_table_join(
                self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, b"_x", b"_y", c.byref(w_opts), route, c.byref(out_t)),
                EINVAL)
            self.assertEqual(out_t.value, 19)

            for bad_opts, expected_st in (
                (self.make_opts(kind=JOIN_INNER, null_keys=NULL_KEYS_MATCH, uniqueness=JOIN_BUILD_UNIQUE,
                                flags=JOIN_WRITABLE_RIGHT_INDEXER), ENOTSUP),
                (self.make_opts(kind=JOIN_LEFT, null_keys=NULL_KEYS_MATCH, uniqueness=JOIN_BUILD_ANY,
                                flags=JOIN_WRITABLE_RIGHT_INDEXER), ENOTSUP),
                (self.make_opts(kind=JOIN_LEFT, null_keys=NULL_KEYS_MATCH, uniqueness=JOIN_BUILD_UNIQUE,
                                flags=JOIN_WRITABLE_RIGHT_INDEXER, max_output_rows=4), EOVERFLOW),
            ):
                lease = c.c_void_p(23)
                rows = c.c_int64(-77)
                schema = ArrowSchema()
                self.assertEqual(self.lib.ma_table_join_writable(
                    self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, None, None,
                    c.byref(bad_opts), route, c.byref(schema), c.byref(lease), 1, c.byref(rows)),
                    expected_st)
                self.assertEqual((lease.value, rows.value, schema.release), (23, -77, None))

            # Wrong num_leases != 1 -> EINVAL.
            leases2 = (c.c_void_p * 2)(23, 29)
            rows = c.c_int64(-77)
            self.assertEqual(self.lib.ma_table_join_writable(
                self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, None, None,
                c.byref(w_opts), route, None, leases2, 2, c.byref(rows)), EINVAL)

        # Duplicate right keys fail with ENOTSUP even when probe is empty.
        dup_rtbl = self.native_table(pa.table({"k": pa.array([10, 20, 10], pa.int64()), "s": ["a", "b", "c"]}))
        empty_ltbl = self.native_table(left_pa.slice(0, 0))
        for probe_tbl in (ltbl, empty_ltbl):
            for route in self.routes():
                lease = c.c_void_p(23)
                rows = c.c_int64(-77)
                self.assertEqual(self.lib.ma_table_join_writable(
                    self.context, probe_tbl, dup_rtbl, c.byref(k0), c.byref(k0), 1, None, None,
                    c.byref(w_opts), route, None, c.byref(lease), 1, c.byref(rows)), ENOTSUP)
                self.assertEqual(self.diagnostic(), "left lookup requires unique build keys")

        # 2. Valid execution, schema export, -1 sentinels, mutation isolation, empty probe, and GPU dispatch savings!
        for route in self.routes():
            lease = c.c_void_p()
            rows = c.c_int64(-1)
            schema = ArrowSchema()
            before_w = self.dispatches()
            self.ok(self.lib.ma_table_join_writable(
                self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, None, None,
                c.byref(w_opts), route, c.byref(schema), c.byref(lease), 1, c.byref(rows)))
            w_dispatches = self.dispatches() - before_w
            self.leases.append(lease.value)
            pa_schema = pa.Schema._import_from_c(c.addressof(schema))
            self.assertEqual(len(pa_schema), 1)
            self.assertEqual(pa_schema.field(0), pa.field("right_indices", pa.int64(), nullable=False))
            self.assertEqual(rows.value, 5)

            ptr, nbytes = c.c_void_p(), c.c_uint64()
            self.ok(self.lib.ma_writable_buffer_data(lease.value, c.byref(ptr), c.byref(nbytes)))
            self.assertEqual(nbytes.value, 40)
            arr_np = np.ctypeslib.as_array((c.c_int64 * 5).from_address(ptr.value))
            np.testing.assert_array_equal(arr_np, np.array([2, -1, 1, 0, -1], dtype=np.int64))
            arr_np[1] = 777  # mutating private lease must not affect subsequent joins!

            if route == GPU:
                self.assertGreater(w_dispatches, 0)
                idx_opts = self.make_opts(kind=JOIN_LEFT, null_keys=NULL_KEYS_MATCH, uniqueness=JOIN_BUILD_UNIQUE)
                out_idx = JoinIndexersResult()
                before_idx = self.dispatches()
                self.ok(self.lib.ma_table_join_indexers(
                    self.context, ltbl, rtbl, c.byref(k0), c.byref(k0), 1, c.byref(idx_opts), GPU, c.byref(out_idx)))
                idx_dispatches = self.dispatches() - before_idx
                self.columns.append(out_idx.right_indices)
                # Skipping ma_lookup_validity saves 1 GPU dispatch whenever unmatched rows exist!
                self.assertEqual(w_dispatches + 1, idx_dispatches)

            # Empty probe returns (NULL, 0) cleanly.
            empty_lease = c.c_void_p()
            empty_rows = c.c_int64(-1)
            self.ok(self.lib.ma_table_join_writable(
                self.context, empty_ltbl, rtbl, c.byref(k0), c.byref(k0), 1, None, None,
                c.byref(w_opts), route, None, c.byref(empty_lease), 1, c.byref(empty_rows)))
            self.leases.append(empty_lease.value)
            self.assertEqual(empty_rows.value, 0)
            e_ptr, e_bytes = c.c_void_p(99), c.c_uint64(99)
            self.ok(self.lib.ma_writable_buffer_data(empty_lease.value, c.byref(e_ptr), c.byref(e_bytes)))
            self.assertEqual((e_ptr.value, e_bytes.value), (None, 0))

        # 3. General GPU ma_table_join_writable: multi-key BUILD_ANY with 1, 2, 4, 8, and 16-byte payloads.
        dec_t = pa.decimal128(38, 2)
        gw_l = self.native_table(pa.table({
            "k1": pa.array([10, 20, 10], pa.int64()),
            "k2": pa.array([1, 2, 1], pa.int64()),
            "b1": pa.array([7, 8, 9], pa.int8()),
            "b2": pa.array([100, 200, 300], pa.int16()),
        }))
        gw_r = self.native_table(pa.table({
            "k1": pa.array([10, 10, 30], pa.int64()),
            "k2": pa.array([1, 1, 3], pa.int64()),
            "b4": pa.array([1000, 2000, 3000], pa.int32()),
            "b16": pa.array([Decimal("12.34"), Decimal("-56.78"), Decimal("99.99")], dec_t),
        }))
        ck2 = (c.c_int64 * 2)(0, 1)
        gw_opts = self.make_opts(kind=JOIN_INNER, null_keys=NULL_KEYS_NEVER, uniqueness=JOIN_BUILD_ANY)
        ref_bytes = None
        for route in self.routes():
            leases = (c.c_void_p * 6)()
            out_r = c.c_int64(-1)
            before_g = self.dispatches()
            self.ok(self.lib.ma_table_join_writable(
                self.context, gw_l, gw_r, ck2, ck2, 2, b"_x", b"_y",
                c.byref(gw_opts), route, None, leases, 6, c.byref(out_r)))
            for h in leases:
                self.leases.append(h)
            if route == GPU:
                self.assertGreater(self.dispatches(), before_g)
            self.assertEqual(out_r.value, 4)
            col_bytes = []
            for h in leases:
                p_ptr, p_sz = c.c_void_p(), c.c_uint64()
                self.ok(self.lib.ma_writable_buffer_data(h, c.byref(p_ptr), c.byref(p_sz)))
                col_bytes.append(c.string_at(p_ptr.value, p_sz.value))
            if ref_bytes is None:
                ref_bytes = col_bytes
            else:
                self.assertEqual(col_bytes, ref_bytes)


if __name__ == "__main__":
    unittest.main()
