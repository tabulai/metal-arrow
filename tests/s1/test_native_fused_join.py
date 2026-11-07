"""Direct ABI checks for stable fused inner gathering of fixed-width payloads."""
import ctypes as c
import gc
import unittest

import numpy as np
import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU
from test_native_table import NativeTableCase


def chunks(values, cuts=()):
    if not isinstance(values, pa.Array):
        values = pa.array(values, type=pa.int32())
    # Exercise nonzero foreign offsets and repeated empty chunks independently.
    extended = pa.concat_arrays([pa.array([0], values.type), values, pa.array([0], values.type)])
    edges = [0, *sorted(cut for cut in cuts if cut <= len(values)), len(values)]
    return pa.chunked_array([extended.slice(1 + a, b - a) for a, b in zip(edges, edges[1:])], values.type)


class NativeFusedJoinTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        v, p = c.c_void_p, c.POINTER
        cls.lib.ma_chunked_inner_gather_i32.argtypes = [v, v, v, c.c_uint32, p(v), p(c.c_uint32),
                                                       c.c_uint32, c.c_int, p(v)]
        cls.lib.ma_chunked_inner_gather_i32.restype = c.c_int
        cls.lib.ma_chunked_inner_gather_i32_writable.argtypes = [
            v, v, v, c.c_uint32, p(v), p(c.c_uint32), c.c_uint32, c.c_int, p(c.c_uint64), p(v)]
        cls.lib.ma_chunked_inner_gather_i32_writable.restype = c.c_int
        cls.lib.ma_writable_buffer_data.argtypes = [v, p(v), p(c.c_uint64)]
        cls.lib.ma_writable_buffer_data.restype = c.c_int
        for name in ("ma_writable_buffer_retain", "ma_writable_buffer_release"):
            getattr(cls.lib, name).argtypes = [v]
            getattr(cls.lib, name).restype = None
        cls.lib.ma_context_execution_info.argtypes = [v, p(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int

    def setUp(self):
        super().setUp()
        self.leases = []

    def tearDown(self):
        for lease in reversed(self.leases):
            self.lib.ma_writable_buffer_release(lease)
        super().tearDown()

    def writable(self, probe, build, payloads, sides, cardinality, route=GPU, expected=0):
        rows = c.c_uint64(19)
        outputs = (c.c_void_p * len(payloads))(*([17] * len(payloads)))
        status = self.lib.ma_chunked_inner_gather_i32_writable(
            self.context, probe, build, cardinality, (c.c_void_p * len(payloads))(*payloads),
            (c.c_uint32 * len(sides))(*sides), len(payloads), route, c.byref(rows), outputs)
        self.assertEqual(status, expected, self.diagnostic())
        if expected:
            self.assertEqual(rows.value, 19)
            self.assertEqual(list(outputs), [17] * len(payloads))
        else:
            self.leases.extend(outputs)
        return rows.value, list(outputs)

    def writable_view(self, lease, dtype):
        pointer, size = c.c_void_p(17), c.c_uint64(19)
        self.ok(self.lib.ma_writable_buffer_data(lease, c.byref(pointer), c.byref(size)))
        if not size.value:
            self.assertIsNone(pointer.value)
            return np.empty(0, dtype=dtype)
        self.assertEqual(size.value % np.dtype(dtype).itemsize, 0)
        return np.frombuffer((c.c_uint8 * size.value).from_address(pointer.value), dtype=dtype)

    def drop_lease(self, lease):
        self.leases.remove(lease)
        self.lib.ma_writable_buffer_release(lease)

    def call(self, probe, build, payloads, sides, cardinality, route=GPU, expected=0):
        out = c.c_void_p(17)
        status = self.lib.ma_chunked_inner_gather_i32(
            self.context, probe, build, cardinality, (c.c_void_p * len(payloads))(*payloads),
            (c.c_uint32 * len(sides))(*sides), len(payloads), route, c.byref(out))
        self.assertEqual(status, expected, self.diagnostic())
        if expected:
            self.assertEqual(out.value, 17)
        else:
            self.tables.append(out.value)
        return out.value

    def gpu(self):
        if self.storage_kind != 2:
            self.skipTest("fused route needs Metal; refusal tests cover CPU-only builds")

    def counters(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info

    def test_mixed_widths_bits_chunks_and_stable_partial_words(self):
        self.gpu()
        for length in (0, 1, 31, 32, 33, 255, 256, 257, 8193):
            with self.subTest(length=length):
                left = [None if row % 31 == 2 else row % 19 - 1 for row in range(length)]
                right = [13, None, 2, 16, 0, 6, 9, 3, 11, 1]
                a = self.native_chunks(chunks(left, (0, 1, 31, 31, 97)), "left_key")
                b = self.native_chunks(chunks(right, (0, 3, 3, 9)), "right_key")
                inputs, handles, sides, fields = [], [], [], []
                for column in range(13):
                    side = column % 2
                    count = len(right) if side else length
                    dtype = (np.int8, np.uint16, np.int32, np.float64)[column % 4]
                    if dtype == np.float64:
                        bits = np.resize(np.array([0x8000000000000000, 0x7ff8000000000123,
                                                   0x7ff0000000000000, 0xfff0000000000000,
                                                   0x0000000000000001], dtype=np.uint64), count)
                        data = bits.view(np.float64)
                    else:
                        data = (np.arange(count, dtype=np.int64) % 117 - (1 if dtype == np.int8 else 0)).astype(dtype)
                    array = pa.array(data, from_pandas=False)
                    field = pa.field(f"p{column}", array.type, nullable=False, metadata={b"source": str(column).encode()})
                    inputs.append(array)
                    fields.append(field)
                    handles.append(self.import_chunked(chunks(array, (0, column + 1, column + 1, 65)), field))
                    sides.append(side)
                before = self.counters()
                table = self.call(a, b, handles, sides, 21)
                after = self.counters()
                actual, _ = self.read_stream(table)
                mapping = {key: row for row, key in enumerate(right)}
                selected = [row for row, key in enumerate(left) if key in mapping]
                matched = [mapping[left[row]] for row in selected]
                self.assertEqual(actual.num_rows, len(selected))
                self.assertTrue(actual.schema.equals(pa.schema(fields), check_metadata=True))
                self.assertEqual(after.gpu_operations - before.gpu_operations, 1)
                if selected:
                    self.assertEqual(after.gpu_command_buffers - before.gpu_command_buffers, 3)
                    self.assertEqual(after.gpu_dispatches - before.gpu_dispatches, 6)
                for column, values in enumerate(inputs):
                    expected = values.take(pa.array(matched if sides[column] else selected, type=pa.int64()))
                    output = actual.column(column).combine_chunks()
                    self.assertEqual(output.null_count, 0)
                    expected_bytes = b"" if not len(expected) else expected.buffers()[1].to_pybytes()
                    actual_bytes = b"" if not len(output) else output.buffers()[1].to_pybytes()
                    self.assertEqual(actual_bytes, expected_bytes, column)

    def test_empty_build_no_matches_and_zero_payloads(self):
        self.gpu()
        for left, right, domain in (([], [], 1), ([None, 0], [], 1), ([7, 9], [0, 1], 3)):
            a, b = self.native_chunks(chunks(left)), self.native_chunks(chunks(right))
            payload = self.native_chunks(chunks(np.arange(len(left), dtype=np.int32)))
            result = self.call(a, b, [payload], [0], domain)
            table, _ = self.read_stream(result)
            self.assertEqual((table.num_rows, table.num_columns), (0, 1))
        a, b = self.native_chunks(chunks([0, 1, 0])), self.native_chunks(chunks([0]))
        result = self.call(a, b, [], [], 1)
        info = self.table_info(result)
        self.assertEqual((info.num_rows, info.num_columns), (2, 0))

    def test_routes_payload_eligibility_and_argument_sentinels(self):
        a = self.native_chunks(chunks([0, 1]))
        b = self.native_chunks(chunks([0, 1]))
        for route in (CPU, AUTO):
            self.call(a, b, [a], [0], 3, route, ENOTSUP)
        self.call(a, b, [a], [0], 3, 99, EINVAL)
        if self.storage_kind != 2:
            self.call(a, b, [a], [0], 3, GPU, ENOTSUP)
        self.call(a, b, [a], [2], 3, GPU, EINVAL)
        self.call(a, b, [a] * 33, [0] * 33, 3, GPU, ENOTSUP)
        self.call(a, b, [None], [0], 3, GPU, EINVAL)
        self.call(a, b, [a], [0], 0, GPU, ENOTSUP)
        short = self.native_chunks(chunks([0]))
        self.call(a, b, [short], [0], 3, GPU, EINVAL)
        for array in (pa.array([0, None], pa.int32()), pa.array([True, False]),
                      pa.array(["a", "b"]), pa.array([b"abc", b"def"], pa.binary(3)),
                      pa.array(["a", "b"]).dictionary_encode()):
            value = self.native_chunks(pa.chunked_array([array]))
            self.call(a, b, [value], [0], 3, GPU, ENOTSUP)
        out = c.c_void_p(17)
        self.assertEqual(self.lib.ma_chunked_inner_gather_i32(self.context, a, b, 3, None, None, 1,
                                                             GPU, c.byref(out)), EINVAL)
        self.assertEqual(out.value, 17)
        self.assertEqual(self.lib.ma_chunked_inner_gather_i32(self.context, a, b, 3, None, None, 0,
                                                             GPU, None), EINVAL)

    def test_complete_build_validation_with_empty_probe(self):
        self.gpu()
        a = self.native_chunks(chunks([]))
        for right, message in (([0, 0], "unique build keys"), ([None, None], "unique build keys"),
                               ([0, -1], "outside declared dense domain"), ([0, 5], "outside declared dense domain")):
            b = self.native_chunks(chunks(right, (1, 1)))
            self.call(a, b, [], [], 5, GPU, ENOTSUP)
            self.assertIn(message, self.diagnostic())

    def test_snapshots_and_output_survive_all_native_owners(self):
        self.gpu()
        key = np.array([1, 0, 1], np.int32)
        values = np.array([-1, 127, -128], np.int8)
        a = self.native_chunks(pa.chunked_array([pa.array(key)]))
        b = self.native_chunks(chunks([0, 1]))
        payload = self.native_chunks(pa.chunked_array([pa.array(values)]))
        key[:] = 5
        values[:] = 0
        result = self.call(a, b, [payload], [0], 3)
        actual, _ = self.read_stream(result)
        for handle in self.tables:
            self.lib.ma_table_release(handle)
        self.tables.clear()
        for handle in list(self.collections):
            self.drop_collection(handle)
        for handle in list(self.columns):
            self.drop_column(handle)
        for handle in list(self.contexts):
            self.drop_context(handle)
        gc.collect()
        self.assertEqual(actual.column(0).to_pylist(), [-1, 127, -128])
        self.assertFalse(actual.column(0).chunk(0).buffers()[1].is_mutable)

    def test_output_reservation_failure_rolls_back(self):
        self.gpu()
        left = chunks(np.zeros(8193, np.int32))
        right = chunks([0])
        payload = chunks(pa.array(np.arange(8193, dtype=np.int64)))
        self.native_chunks(left)
        self.native_chunks(right)
        self.native_chunks(payload)
        self.context = self.new_context(self.memory().owned + (256 << 10))
        a, b, values = self.native_chunks(left), self.native_chunks(right), self.native_chunks(payload)
        before = self.memory().owned
        self.call(a, b, [values] * 16, [0] * 16, 1, GPU, EOOM)
        after = self.memory()
        self.assertEqual(after.owned, before)
        self.assertEqual((after.reserved, after.scratch), (0, 0))
        self.writable(a, b, [values] * 16, [0] * 16, 1, GPU, EOOM)
        after = self.memory()
        self.assertEqual(after.owned, before)
        self.assertEqual((after.reserved, after.scratch), (0, 0))

    def test_large_rhs_record_packing_and_optional_oom_fallback(self):
        self.gpu()
        # The general packing threshold is 2^20 RHS rows, at least three RHS
        # fields and at least RHS/2 selected rows. These shuffled fields total
        # 23 bytes and require a 24-byte naturally aligned record.
        length = 1 << 20
        left = chunks(np.arange(length, dtype=np.int32), (31, 31, length - 1))
        right = chunks(np.arange(length - 1, -1, -1, dtype=np.int32), (0, 256, length - 3))
        arrays = []
        for dtype in (np.int8, np.float64, np.int32, np.int16, np.uint32, np.int32, np.int64):
            if dtype == np.float64:
                values = np.resize(np.array([0x8000000000000000, 0x7ff8000000000123,
                                              0x0000000000000001, 0xfff0000000000000], np.uint64), length).view(dtype)
            else:
                values = np.arange(length, dtype=np.int64).astype(dtype)
            arrays.append(pa.array(values, from_pandas=False))
        sides = [1] * 6 + [0]
        output_bytes = sum(array.nbytes for array in arrays)
        payloads = [chunks(array, (0, index + 1, index + 1, length - 7)) for index, array in enumerate(arrays)]

        def imported():
            return (self.native_chunks(left), self.native_chunks(right),
                    [self.native_chunks(value, f"p{index}") for index, value in enumerate(payloads)])

        a, b, values = imported()
        owned_inputs = self.memory().owned
        low_budget = owned_inputs + output_bytes + length * 4 + (1 << 20)
        for packed in (True, False):
            with self.subTest(packed=packed):
                if not packed:
                    # Required output storage fits, while the optional 24MiB
                    # record buffer does not. The same call must still succeed.
                    self.context = self.new_context(low_budget)
                    a, b, values = imported()
                before = self.counters()
                result = self.call(a, b, values, sides, length)
                after = self.counters()
                self.assertEqual(after.gpu_operations - before.gpu_operations, 1)
                self.assertEqual(after.gpu_command_buffers - before.gpu_command_buffers, 3)
                self.assertEqual(after.gpu_dispatches - before.gpu_dispatches, 7 if packed else 6)
                actual, _ = self.read_stream(result)
                self.assertEqual(actual.num_rows, length)
                for index, original in enumerate(arrays):
                    raw = np.frombuffer(original.buffers()[1], dtype=f"V{original.type.bit_width // 8}")
                    expected = raw[::-1].tobytes() if sides[index] else raw.tobytes()
                    self.assertEqual(actual.column(index).chunk(0).buffers()[1].to_pybytes(), expected)
                self.assertEqual((self.memory().reserved, self.memory().scratch), (0, 0))

    def test_writable_bits_chunks_and_immutable_outputs_remain_independent(self):
        self.gpu()
        keys = [None, 3, 0, 2, 3, 9, 1]
        right = [2, None, 3, 0]
        a, b = self.native_chunks(chunks(keys, (1, 1, 4))), self.native_chunks(chunks(right, (0, 3)))
        arrays = [pa.array(np.array([-1, 127, -128, 4, 5, 6, 7], np.int8)),
                  pa.array(np.array([65535, 3, 32768, 1], np.uint16)),
                  pa.array(np.array([1, -2000000, 3, 4, 5, 6, 2147483647], np.int32)),
                  pa.array(np.array([0x8000000000000000, 0x7ff8000000000123,
                                     0x7ff0000000000000, 1], np.uint64).view(np.float64), from_pandas=False)]
        payloads = [self.native_chunks(chunks(value, (1, 1, 3)), f"p{i}") for i, value in enumerate(arrays)]
        sides = [0, 1, 0, 1]
        rows, leases = self.writable(a, b, payloads, sides, 9)
        immutable, _ = self.read_stream(self.call(a, b, payloads, sides, 9))
        lookup = {key: row for row, key in enumerate(right)}
        selected = [row for row, key in enumerate(keys) if key in lookup]
        self.assertEqual(rows, len(selected))
        for i, (lease, array, dtype) in enumerate(zip(leases, arrays, (np.int8, np.uint16, np.int32, np.float64))):
            indices = [lookup[keys[row]] for row in selected] if sides[i] else selected
            expected = array.take(pa.array(indices, type=pa.int64())).buffers()[1].to_pybytes()
            view = self.writable_view(lease, dtype)
            self.assertTrue(view.flags.writeable)
            self.assertEqual(view.tobytes(), expected)
            view.view(np.uint8)[:] = 0x5a
            # Neither the independent immutable output nor the inputs alias
            # a writable lease, even after multiple cache-backed operations.
            self.assertEqual(immutable.column(i).chunk(0).buffers()[1].to_pybytes(), expected)
            self.assertFalse(immutable.column(i).chunk(0).buffers()[1].is_mutable)

    def test_writable_per_column_retention_budget_and_context_lifetime(self):
        self.gpu()
        a = self.native_chunks(chunks(np.arange(100, dtype=np.int32)))
        b = self.native_chunks(chunks(np.arange(100, dtype=np.int32)))
        rows, leases = self.writable(a, b, [a, b], [0, 1], 100)
        self.assertEqual(rows, 100)
        first, second = leases
        second_values = self.writable_view(second, np.int32)
        second_pointer = second_values.ctypes.data
        owned = self.memory().owned
        self.lib.ma_writable_buffer_retain(first)
        self.leases.append(first)
        self.drop_lease(first)
        self.assertEqual(self.memory().owned, owned)
        self.drop_lease(first)
        self.assertLess(self.memory().owned, owned)
        # A live second column cannot be recycled even while another output
        # of the same capacity is allocated from the context's cache.
        _, more = self.writable(a, b, [a], [0], 100)
        self.assertNotEqual(self.writable_view(more[0], np.int32).ctypes.data, second_pointer)
        for lease in more:
            self.drop_lease(lease)
        for handle in list(self.collections):
            self.drop_collection(handle)
        for handle in list(self.columns):
            self.drop_column(handle)
        for handle in list(self.contexts):
            self.drop_context(handle)
        gc.collect()
        self.assertEqual(self.writable_view(second, np.int32).tolist(), list(range(100)))
        second_values[:] = -7
        self.assertEqual(self.writable_view(second, np.int32).tolist(), [-7] * 100)

    def test_writable_empty_zero_payload_and_failure_transactions(self):
        a = self.native_chunks(chunks([0, 1]))
        b = self.native_chunks(chunks([0, 1]))
        for route in (CPU, AUTO):
            self.writable(a, b, [a], [0], 3, route, ENOTSUP)
        self.writable(a, b, [a], [0], 3, 99, EINVAL)
        self.writable(a, b, [a], [2], 3, GPU, EINVAL)
        if self.storage_kind != 2:
            self.writable(a, b, [a], [0], 3, GPU, ENOTSUP)
            return
        empty = self.native_chunks(chunks([]))
        rows, leases = self.writable(empty, b, [empty], [0], 3)
        self.assertEqual(rows, 0)
        self.assertEqual(self.writable_view(leases[0], np.int32).size, 0)
        pointer, size = c.c_void_p(17), c.c_uint64(19)
        self.assertEqual(self.lib.ma_writable_buffer_data(leases[0], c.byref(pointer), None), EINVAL)
        self.assertEqual((pointer.value, size.value), (17, 19))
        self.assertEqual(self.lib.ma_writable_buffer_data(leases[0], None, c.byref(size)), EINVAL)
        self.assertEqual((pointer.value, size.value), (17, 19))
        self.assertEqual(self.lib.ma_writable_buffer_data(
            leases[0], c.cast(c.byref(size), c.POINTER(c.c_void_p)), c.byref(size)), EINVAL)
        self.assertEqual(size.value, 19)
        rows, leases = self.writable(a, b, [], [], 3)
        self.assertEqual((rows, leases), (2, []))
        duplicate = self.native_chunks(chunks([0, 0]))
        self.writable(empty, duplicate, [empty], [0], 3, GPU, ENOTSUP)
        before = self.memory().owned
        self.writable(a, duplicate, [a, a], [0, 0], 3, GPU, ENOTSUP)
        self.assertEqual(self.memory().owned, before)
        rows, slots = c.c_uint64(19), (c.c_void_p * 1)(17)
        function = self.lib.ma_chunked_inner_gather_i32_writable
        self.assertEqual(function(self.context, a, b, 3, (c.c_void_p * 1)(a), (c.c_uint32 * 1)(0), 1,
                                  GPU, c.cast(slots, c.POINTER(c.c_uint64)), slots), EINVAL)
        self.assertEqual(slots[0], 17)
        self.assertEqual(function(self.context, a, b, 3, None, None, 1, GPU, c.byref(rows), slots), EINVAL)
        self.assertEqual((rows.value, slots[0]), (19, 17))
        self.assertEqual(function(self.context, a, b, 3, None, None, 0, GPU, None, None), EINVAL)
        pointer, size = c.c_void_p(17), c.c_uint64(19)
        self.assertEqual(self.lib.ma_writable_buffer_data(None, c.byref(pointer), c.byref(size)), EINVAL)
        self.assertEqual((pointer.value, size.value), (17, 19))


if __name__ == "__main__":
    unittest.main()
