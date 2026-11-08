"""Duplicate-tolerant Boolean membership against an independent Python set.

MA_S1_ARROW_STORAGE=metal exercises forced GPU and CPU on shared buffers;
MA_S1_POISON=1 checks every output bit, including partial-byte tails.
"""
import ctypes as c
import gc
import random
import unittest

import numpy as np
import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_relational_join import chunked_keys
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU, NativeSelectionCase


class MembershipOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("nulls_equal", c.c_uint32), ("flags", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class NativeMembershipTests(NativeSelectionCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        fn = cls.lib.ma_chunked_membership_i64_with_options
        fn.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.POINTER(MembershipOptions), c.c_int, c.POINTER(c.c_void_p)]
        fn.restype = c.c_int
        cls.lib.ma_context_execution_info.argtypes = [c.c_void_p, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int

    def execution_info(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info

    def check_membership(self, probe, build):
        lhs = self.import_chunked(probe, pa.field("probe", pa.int64()))
        rhs = self.import_chunked(build, pa.field("build", pa.int64()))
        members = set(build.to_pylist())
        for nulls_equal in (False, True):
            expected = [key in members and (key is not None or nulls_equal) for key in probe.to_pylist()]
            bits = np.packbits(np.asarray(expected, dtype=np.bool_), bitorder="little").tobytes()
            options = MembershipOptions(c.sizeof(MembershipOptions), 1, nulls_equal)
            for route in ((CPU, AUTO, GPU) if self.storage_kind == 2 else (CPU, AUTO)):
                with self.subTest(nulls_equal=nulls_equal, route=route):
                    before = self.execution_info()
                    out = c.c_void_p(17)
                    self.ok(self.lib.ma_chunked_membership_i64_with_options(
                        self.context, lhs, rhs, c.byref(options), route, c.byref(out)))
                    self.columns.append(out.value)
                    after = self.execution_info()
                    dispatched = after.gpu_dispatches - before.gpu_dispatches
                    commands = after.gpu_command_buffers - before.gpu_command_buffers
                    self.assertEqual(dispatched > 0, route == GPU and bool(len(probe)))
                    if route == GPU:
                        dense = all(key is None or 0 <= key < len(build) for key in build.to_pylist())
                        if not len(probe):
                            self.assertEqual((commands, dispatched), (0, 0))
                        elif dense:
                            self.assertEqual((commands, dispatched), (1, 2 if len(build) else 1))
                        else:
                            self.assertGreater(commands, 1)
                    result, field = self.export_array(out.value)
                    self.assertEqual(field, pa.field("", pa.bool_(), nullable=False))
                    self.assertEqual(result.to_pylist(), expected)
                    self.assertEqual(result.null_count, 0)
                    self.assertEqual(result.offset, 0)
                    validity, values = result.buffers()
                    self.assertIsNone(validity)
                    self.assertEqual(b"" if values is None else values.to_pybytes(), bits)
                    self.assertEqual(self.memory().scratch, 0)
                    self.drop_column(out.value)
        self.drop_collection(lhs)
        self.drop_collection(rhs)

    def test_dense_sparse_extreme_duplicates_and_empty_sides(self):
        low, high = -(1 << 63), (1 << 63) - 1
        cases = [([], []), ([], [0, 0, None, None]), ([None, 0, 1], []),
                 ([None] * 9, [None] * 7), ([None, 0, 1], [None, None]),
                 ([0, None, 3, 0, 2, 1, None, -1, 9], [0, 0, 1, None, 3, 3, None]),
                 ([low, high, 0, None, low + 1, high - 1], [low, high, low, None, high, None]),
                 ([low, low + 1, low + 2, None, high], [low, low + 1, low, low + 2, None]),
                 ([high, high - 1, high - 2, None, low], [high - 2, high, high, high - 1, None])]
        for probe, build in cases:
            with self.subTest(probe=probe, build=build):
                self.check_membership(chunked_keys(probe, [0, len(probe) // 2, len(probe) // 2]),
                                      chunked_keys(build, [0, len(build) // 3, len(build)]))

    def test_shuffled_duplicate_domains_chunk_boundaries_and_tail_bits(self):
        rng = random.Random(20261128)
        for sparse in (False, True):
            domain = list(range(1025))
            if sparse:
                domain = [-(1 << 63), (1 << 63) - 1, *[(i - 512) * (1 << 40) for i in range(1023)]]
            build = domain * 4 + [None] * 19
            rng.shuffle(build)
            probe = rng.choices([*domain, None, -7, 1 << 62], k=4103)
            with self.subTest(sparse=sparse):
                self.check_membership(chunked_keys(probe, [1, 7, 257, 257, 4096]),
                                      chunked_keys(build, [0, 31, 1024, 4096]))

    def test_null_slot_value_words_do_not_create_members(self):
        # Invalid value words deliberately contain otherwise absent keys.
        words = np.array([2, 99, 2, 100, 3, 99, 3, 100, 4], dtype=np.int64)
        build = pa.Array.from_buffers(pa.int64(), 9, [pa.py_buffer(b"\x55\x01"), pa.py_buffer(words)])
        probe = chunked_keys([99, 2, None, 100, 3, 4, None, 5, 99], [3, 7])
        self.check_membership(probe, pa.chunked_array([build.slice(0, 3), build.slice(3, 6)]))

    def test_bad_inputs_routes_and_options_leave_output_untouched(self):
        field = pa.field("k", pa.int64())
        lhs = self.import_chunked(chunked_keys([0, None, 8], []), field)
        rhs = self.import_chunked(chunked_keys([0, 0, None], []), field)
        options = MembershipOptions(c.sizeof(MembershipOptions), 1, 0)
        fn = self.lib.ma_chunked_membership_i64_with_options
        self.rejected(lambda out: fn(self.context, lhs, rhs, None, CPU, out), EINVAL)
        for name, value, status in (("struct_size", 0, EINVAL), ("abi_version", 9, ENOTSUP),
                                    ("nulls_equal", 2, ENOTSUP), ("flags", 1, ENOTSUP)):
            invalid = MembershipOptions(c.sizeof(MembershipOptions), 1, 0)
            setattr(invalid, name, value)
            self.rejected(lambda out: fn(self.context, lhs, rhs, c.byref(invalid), CPU, out), status)
        self.rejected(lambda out: fn(self.context, lhs, rhs, c.byref(options), 99, out), EINVAL)
        self.assertEqual(fn(self.context, lhs, rhs, c.byref(options), CPU, None), EINVAL)
        for left, right in ((None, rhs), (lhs, None)):
            self.rejected(lambda out: fn(self.context, left, right, c.byref(options), CPU, out), EINVAL)
        wrong = self.import_chunked(pa.chunked_array([[0, 1]], type=pa.int32()), pa.field("k", pa.int32()))
        for left, right in ((wrong, rhs), (lhs, wrong)):
            self.rejected(lambda out: fn(self.context, left, right, c.byref(options), CPU, out), ENOTSUP)
        owner = self.context
        self.context = self.new_context()
        foreign = self.import_chunked(chunked_keys([0, 0], []), field)
        self.context = owner
        self.rejected(lambda out: fn(self.context, lhs, foreign, c.byref(options), CPU, out), EINVAL)
        if self.storage_kind != 2:
            self.rejected(lambda out: fn(self.context, lhs, rhs, c.byref(options), GPU, out), ENOTSUP)

    def test_budget_failure_releases_dense_and_sparse_scratch(self):
        field = pa.field("k", pa.int64())
        options = MembershipOptions(c.sizeof(MembershipOptions), 1, 1)
        for sparse in (False, True):
            build_values = [-(1 << 63), (1 << 63) - 1] * 263 if sparse else list(range(263)) * 2
            probe = chunked_keys([None, *([build_values[-1], 8199] * 4099)], [])
            build = chunked_keys(build_values, [17])
            self.context = self.new_context()
            self.import_chunked(probe, field)
            self.import_chunked(build, field)
            # Exact input capacity plus one byte cannot admit any nonempty output.
            budget = self.memory().owned + 1
            self.context = self.new_context(budget)
            lhs = self.import_chunked(probe, field)
            rhs = self.import_chunked(build, field)
            for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
                with self.subTest(sparse=sparse, route=route):
                    for _ in range(2):
                        self.rejected(lambda out: self.lib.ma_chunked_membership_i64_with_options(
                            self.context, lhs, rhs, c.byref(options), route, out), EOOM, reserves=True)
                        self.assertEqual(self.memory().scratch, 0)

    def test_export_survives_source_handles_and_context_release(self):
        probe = chunked_keys([1, None, 2, 8, 1, None, 3, 1, 8], [2, 7])
        build = chunked_keys([1, None, 1, 3, None], [1, 4])
        lhs = self.import_chunked(probe, pa.field("p", pa.int64()))
        rhs = self.import_chunked(build, pa.field("b", pa.int64()))
        options = MembershipOptions(c.sizeof(MembershipOptions), 1, 1)
        out = c.c_void_p()
        self.ok(self.lib.ma_chunked_membership_i64_with_options(
            self.context, lhs, rhs, c.byref(options), GPU if self.storage_kind == 2 else CPU, c.byref(out)))
        self.columns.append(out.value)
        result, field = self.export_array(out.value)
        for handle in list(self.collections):
            self.drop_collection(handle)
        for handle in list(self.columns):
            self.drop_column(handle)
        self.drop_context(self.context)
        del probe, build
        gc.collect()
        self.assertEqual(field, pa.field("", pa.bool_(), nullable=False))
        self.assertEqual(result.to_pylist(), [True, True, False, False, True, True, True, True, False])
        self.assertEqual(result.buffers()[1].to_pybytes(), b"\xf3\x00")


if __name__ == "__main__":
    unittest.main()
