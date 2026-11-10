"""Direct C ABI checks for ma_table_join and ma_table_join_writable inner gathering."""
import ctypes as c
import gc
import unittest

import numpy as np
import pyarrow as pa

from test_native_arrow import ArrowSchema
from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, EOVERFLOW, GPU
from test_native_table import JoinOptions, NativeTableCase

JOIN_INNER = 0
JOIN_LEFT = 1
NULL_KEYS_MATCH = 0
NULL_KEYS_NEVER = 1
JOIN_BUILD_UNIQUE = 1


def chunks(values, cuts=()):
    if not isinstance(values, pa.Array):
        values = pa.array(values, type=pa.int32())
    # Exercise nonzero foreign offsets and repeated empty chunks independently.
    extended = pa.concat_arrays([pa.array([0], values.type), values, pa.array([0], values.type)])
    edges = [0, *sorted(cut for cut in cuts if cut <= len(values)), len(values)]
    return pa.chunked_array([extended.slice(1 + a, b - a) for a, b in zip(edges, edges[1:])], values.type)


def join_opts(kind=JOIN_INNER, null_keys=NULL_KEYS_NEVER, uniqueness=JOIN_BUILD_UNIQUE, max_rows=0):
    return JoinOptions(c.sizeof(JoinOptions), 1, kind, null_keys, uniqueness, 0, max_rows)


class NativeFusedJoinTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        v, p = c.c_void_p, c.POINTER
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

    def make_table_from_handles(self, fields, handles, num_rows):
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

    def writable_call(self, left_tbl, right_tbl, num_leases, opts=None, route=GPU, expected=0):
        opts = opts or join_opts()
        lk, rk = c.c_int64(0), c.c_int64(0)
        rows = c.c_int64(19)
        outputs = (c.c_void_p * max(num_leases, 1))(*([17] * max(num_leases, 1)))
        status = self.lib.ma_table_join_writable(
            self.context, left_tbl, right_tbl, c.byref(lk), c.byref(rk), 1,
            b"_x", b"_y", c.byref(opts), route, None,
            outputs if num_leases else None, num_leases, c.byref(rows)
        )
        self.assertEqual(status, expected, self.diagnostic())
        if expected:
            self.assertEqual(rows.value, 19)
            if num_leases:
                self.assertEqual(list(outputs)[:num_leases], [17] * num_leases)
            return rows.value, []
        created = list(outputs)[:num_leases]
        self.leases.extend(created)
        return rows.value, created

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

    def join_call(self, left_tbl, right_tbl, opts=None, route=GPU, expected=0):
        opts = opts or join_opts()
        lk, rk = c.c_int64(0), c.c_int64(0)
        out = c.c_void_p(17)
        status = self.lib.ma_table_join(
            self.context, left_tbl, right_tbl, c.byref(lk), c.byref(rk), 1,
            b"_x", b"_y", c.byref(opts), route, c.byref(out)
        )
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
                left_k = [None if row % 31 == 2 else row % 19 - 1 for row in range(length)]
                right_k = [13, None, 2, 16, 0, 6, 9, 3, 11, 1]
                lk_field = pa.field("key", pa.int32())
                rk_field = pa.field("key", pa.int32())
                a_h = self.import_chunked(chunks(left_k, (0, 1, 31, 31, 97)), lk_field)
                b_h = self.import_chunked(chunks(right_k, (0, 3, 3, 9)), rk_field)

                l_fields, l_handles, l_arrays = [lk_field], [a_h], []
                r_fields, r_handles, r_arrays = [rk_field], [b_h], []
                for col_idx in range(12):
                    side = col_idx % 2
                    count = len(right_k) if side else length
                    dtype = (np.int8, np.uint16, np.int32, np.float64)[col_idx % 4]
                    if dtype == np.float64:
                        bits = np.resize(np.array([0x8000000000000000, 0x7FF8000000000123,
                                                   0x7FF0000000000000, 0xFFF0000000000000,
                                                   0x0000000000000001], dtype=np.uint64), count)
                        data = bits.view(np.float64)
                    else:
                        data = (np.arange(count, dtype=np.int64) % 117 - (1 if dtype == np.int8 else 0)).astype(dtype)
                    array = pa.array(data, from_pandas=False)
                    field = pa.field(f"p{col_idx}", array.type, nullable=False,
                                     metadata={b"source": str(col_idx).encode()})
                    h = self.import_chunked(chunks(array, (0, col_idx + 1, col_idx + 1, 65)), field)
                    if side == 0:
                        l_fields.append(field)
                        l_handles.append(h)
                        l_arrays.append(array)
                    else:
                        r_fields.append(field)
                        r_handles.append(h)
                        r_arrays.append(array)

                ltbl = self.make_table_from_handles(l_fields, l_handles, length)
                rtbl = self.make_table_from_handles(r_fields, r_handles, len(right_k))

                before = self.counters()
                table = self.join_call(ltbl, rtbl, opts=join_opts(null_keys=NULL_KEYS_NEVER))
                after = self.counters()
                actual, _ = self.read_stream(table)

                mapping = {key: row for row, key in enumerate(right_k) if key is not None}
                selected = [row for row, key in enumerate(left_k) if key is not None and key in mapping]
                matched = [mapping[left_k[row]] for row in selected]
                self.assertEqual(actual.num_rows, len(selected))
                self.assertEqual(after.gpu_operations - before.gpu_operations, 1)
                if selected:
                    self.assertEqual(after.gpu_command_buffers - before.gpu_command_buffers, 3)
                    self.assertEqual(after.gpu_dispatches - before.gpu_dispatches, 6)

                self.assertEqual(actual.column(0).to_pylist(), [left_k[r] for r in selected])
                for idx, arr in enumerate(l_arrays):
                    expected = arr.take(pa.array(selected, type=pa.int64()))
                    out_col = actual.column(1 + idx).combine_chunks()
                    self.assertEqual(out_col.null_count, 0)
                    eb = b"" if not len(expected) else expected.buffers()[1].to_pybytes()
                    ab = b"" if not len(out_col) else out_col.buffers()[1].to_pybytes()
                    self.assertEqual(ab, eb)
                for idx, arr in enumerate(r_arrays):
                    expected = arr.take(pa.array(matched, type=pa.int64()))
                    out_col = actual.column(1 + len(l_arrays) + idx).combine_chunks()
                    self.assertEqual(out_col.null_count, 0)
                    eb = b"" if not len(expected) else expected.buffers()[1].to_pybytes()
                    ab = b"" if not len(out_col) else out_col.buffers()[1].to_pybytes()
                    self.assertEqual(ab, eb)

    def test_empty_build_no_matches_and_key_only(self):
        self.gpu()
        for left, right in (([], []), ([None, 0], []), ([7, 9], [0, 1])):
            ltbl = self.native_table(pa.table({
                "k": chunks(left),
                "p": chunks(np.arange(len(left), dtype=np.int32)),
            }))
            rtbl = self.native_table(pa.table({"k": chunks(right)}))
            result = self.join_call(ltbl, rtbl)
            table, _ = self.read_stream(result)
            self.assertEqual((table.num_rows, table.num_columns), (0, 2))
        ltbl = self.native_table(pa.table({"k": chunks([0, 1, 0])}))
        rtbl = self.native_table(pa.table({"k": chunks([0])}))
        result = self.join_call(ltbl, rtbl)
        info = self.table_info(result)
        self.assertEqual((info.num_rows, info.num_columns), (2, 1))

    def test_writable_eligibility_and_argument_sentinels(self):
        ltbl = self.native_table(pa.table({"k": pa.array([0, 1], pa.int32())}))
        rtbl = self.native_table(pa.table({"k": pa.array([0, 1], pa.int32())}))
        self.join_call(ltbl, rtbl, route=99, expected=EINVAL)
        if self.storage_kind != 2:
            self.join_call(ltbl, rtbl, route=GPU, expected=ENOTSUP)
            self.writable_call(ltbl, rtbl, 1, route=GPU, expected=ENOTSUP)

        # Writable join rejects nullable payloads, boolean, string, fixed binary, and dictionary payloads.
        for array in (
            pa.array([0, None], pa.int32()),
            pa.array([True, False]),
            pa.array(["a", "b"]),
            pa.array([b"abc", b"def"], pa.binary(3)),
            pa.array(["a", "b"]).dictionary_encode(),
        ):
            bad_r = self.native_table(pa.table({"k": pa.array([0, 1], pa.int32()), "v": array}))
            self.writable_call(ltbl, bad_r, 2, route=CPU, expected=ENOTSUP)

        # Writable LEFT join with right payloads must fail with ENOTSUP.
        r_with_pay = self.native_table(pa.table({
            "k": pa.array([0, 1], pa.int32()),
            "w": pa.array([10, 20], pa.int32()),
        }))
        self.writable_call(ltbl, r_with_pay, 2, opts=join_opts(kind=JOIN_LEFT), route=CPU, expected=ENOTSUP)

        # max_output_rows overflow guard returns EOVERFLOW.
        self.join_call(ltbl, rtbl, opts=join_opts(max_rows=1), route=CPU, expected=EOVERFLOW)

    def test_complete_build_validation_with_empty_probe(self):
        ltbl = self.native_table(pa.table({"k": chunks([])}))
        for right, nmode in (([0, 0], NULL_KEYS_NEVER), ([None, None], NULL_KEYS_MATCH)):
            rtbl = self.native_table(pa.table({"k": chunks(right, (1, 1))}))
            for route in ((CPU, GPU) if self.storage_kind == 2 else (CPU,)):
                self.join_call(ltbl, rtbl, opts=join_opts(null_keys=nmode), route=route, expected=ENOTSUP)
                self.assertIn("unique build keys", self.diagnostic())

    def test_snapshots_and_output_survive_all_native_owners(self):
        self.gpu()
        key = np.array([1, 0, 1], np.int32)
        values = np.array([-1, 127, -128], np.int8)
        ltbl = self.native_table(pa.table({"k": pa.array(key), "p": pa.array(values)}))
        rtbl = self.native_table(pa.table({"k": chunks([0, 1])}))
        key[:] = 5
        values[:] = 0
        result = self.join_call(ltbl, rtbl)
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
        self.assertEqual(actual["p"].to_pylist(), [-1, 127, -128])
        self.assertFalse(actual["p"].chunk(0).buffers()[1].is_mutable)

    def test_output_reservation_failure_rolls_back(self):
        self.gpu()
        left_k = chunks(np.zeros(8193, np.int32))
        right_k = chunks([0])
        payload = chunks(pa.array(np.arange(8193, dtype=np.int64)))

        def build_tables():
            lk_h = self.native_chunks(left_k, "k")
            rk_h = self.native_chunks(right_k, "k")
            pay_hs = [self.native_chunks(payload, f"p{i}") for i in range(16)]
            l_fields = [pa.field("k", pa.int32()), *(pa.field(f"p{i}", pa.int64()) for i in range(16))]
            ltbl = self.make_table_from_handles(l_fields, [lk_h, *pay_hs], 8193)
            rtbl = self.make_table_from_handles([pa.field("k", pa.int32())], [rk_h], 1)
            return ltbl, rtbl

        build_tables()
        self.context = self.new_context(self.memory().owned + (256 << 10))
        ltbl, rtbl = build_tables()
        before = self.memory().owned
        self.join_call(ltbl, rtbl, route=GPU, expected=EOOM)
        after = self.memory()
        self.assertEqual(after.owned, before)
        self.assertEqual((after.reserved, after.scratch), (0, 0))
        self.writable_call(ltbl, rtbl, 17, route=GPU, expected=EOOM)
        after = self.memory()
        self.assertEqual(after.owned, before)
        self.assertEqual((after.reserved, after.scratch), (0, 0))

    def test_large_rhs_record_packing_and_optional_oom_fallback(self):
        self.gpu()
        # General packing threshold: 2^20 RHS rows, >= 3 RHS fields, >= RHS/2 selected rows.
        # The 6 RHS fields total 23 bytes -> 24-byte naturally aligned record.
        length = 1 << 20
        left_k = chunks(np.arange(length, dtype=np.int32), (31, 31, length - 1))
        right_k = chunks(np.arange(length - 1, -1, -1, dtype=np.int32), (0, 256, length - 3))
        rhs_arrays = []
        for dtype in (np.int8, np.float64, np.int32, np.int16, np.uint32, np.int32):
            if dtype == np.float64:
                vals = np.resize(np.array([0x8000000000000000, 0x7FF8000000000123,
                                           0x0000000000000001, 0xFFF0000000000000], np.uint64), length).view(dtype)
            else:
                vals = np.arange(length, dtype=np.int64).astype(dtype)
            rhs_arrays.append(pa.array(vals, from_pandas=False))
        lhs_pay = pa.array(np.arange(length, dtype=np.int64), from_pandas=False)
        output_bytes = length * 4 + lhs_pay.nbytes + sum(a.nbytes for a in rhs_arrays)
        rhs_chunks = [chunks(a, (0, i + 1, i + 1, length - 7)) for i, a in enumerate(rhs_arrays)]
        lhs_chunk = chunks(lhs_pay, (0, 7, 7, length - 7))

        def imported():
            lk_h = self.native_chunks(left_k, "k")
            lp_h = self.native_chunks(lhs_chunk, "lp")
            rk_h = self.native_chunks(right_k, "k")
            rp_hs = [self.native_chunks(rc, f"rp{i}") for i, rc in enumerate(rhs_chunks)]
            lt = self.make_table_from_handles(
                [pa.field("k", pa.int32()), pa.field("lp", pa.int64())], [lk_h, lp_h], length)
            rt = self.make_table_from_handles(
                [pa.field("k", pa.int32()), *(pa.field(f"rp{i}", a.type) for i, a in enumerate(rhs_arrays))],
                [rk_h, *rp_hs], length)
            return lt, rt

        ltbl, rtbl = imported()
        owned_inputs = self.memory().owned
        low_budget = owned_inputs + output_bytes + length * 4 + (1 << 20)
        for packed in (True, False):
            with self.subTest(packed=packed):
                if not packed:
                    self.context = self.new_context(low_budget)
                    ltbl, rtbl = imported()
                before = self.counters()
                result = self.join_call(ltbl, rtbl)
                after = self.counters()
                self.assertEqual(after.gpu_operations - before.gpu_operations, 1)
                self.assertEqual(after.gpu_command_buffers - before.gpu_command_buffers, 3)
                self.assertEqual(after.gpu_dispatches - before.gpu_dispatches, 7 if packed else 6)
                actual, _ = self.read_stream(result)
                self.assertEqual(actual.num_rows, length)
                self.assertEqual(actual.column(1).chunk(0).buffers()[1].to_pybytes(), lhs_pay.buffers()[1].to_pybytes())
                for idx, original in enumerate(rhs_arrays):
                    raw = np.frombuffer(original.buffers()[1], dtype=f"V{original.type.bit_width // 8}")
                    self.assertEqual(actual.column(2 + idx).chunk(0).buffers()[1].to_pybytes(), raw[::-1].tobytes())
                self.assertEqual((self.memory().reserved, self.memory().scratch), (0, 0))

    def test_writable_bits_chunks_and_immutable_outputs_remain_independent(self):
        self.gpu()
        keys = [None, 3, 0, 2, 3, 9, 1]
        right = [2, None, 3, 0]
        l0 = pa.array(np.array([-1, 127, -128, 4, 5, 6, 7], np.int8))
        l1 = pa.array(np.array([1, -2000000, 3, 4, 5, 6, 2147483647], np.int32))
        r0 = pa.array(np.array([65535, 3, 32768, 1], np.uint16))
        r1 = pa.array(np.array([0x8000000000000000, 0x7FF8000000000123,
                                0x7FF0000000000000, 1], np.uint64).view(np.float64), from_pandas=False)
        ltbl = self.native_table(pa.table({
            "k": chunks(keys, (1, 1, 4)),
            "l0": chunks(l0, (1, 1, 3)),
            "l1": chunks(l1, (1, 1, 3)),
        }))
        rtbl = self.native_table(pa.table({
            "k": chunks(right, (0, 3)),
            "r0": chunks(r0, (1, 1, 3)),
            "r1": chunks(r1, (1, 1, 3)),
        }))
        opts = join_opts(null_keys=NULL_KEYS_NEVER)
        rows, leases = self.writable_call(ltbl, rtbl, 5, opts=opts)
        immutable, _ = self.read_stream(self.join_call(ltbl, rtbl, opts=opts))
        lookup = {k: row for row, k in enumerate(right) if k is not None}
        selected = [row for row, k in enumerate(keys) if k is not None and k in lookup]
        self.assertEqual(rows, len(selected))

        specs = [
            (0, pa.array([0 if k is None else k for k in keys], pa.int32()), np.int32, False),
            (1, l0, np.int8, False),
            (2, l1, np.int32, False),
            (3, r0, np.uint16, True),
            (4, r1, np.float64, True),
        ]
        for col_i, arr, dtype, is_right in specs:
            indices = [lookup[keys[r]] for r in selected] if is_right else selected
            expected = arr.take(pa.array(indices, type=pa.int64())).buffers()[1].to_pybytes()
            view = self.writable_view(leases[col_i], dtype)
            self.assertTrue(view.flags.writeable)
            self.assertEqual(view.tobytes(), expected)
            view.view(np.uint8)[:] = 0x5A
            self.assertEqual(immutable.column(col_i).chunk(0).buffers()[1].to_pybytes(), expected)
            self.assertFalse(immutable.column(col_i).chunk(0).buffers()[1].is_mutable)

    def test_writable_per_column_retention_budget_and_context_lifetime(self):
        self.gpu()
        ltbl = self.native_table(pa.table({"k": chunks(np.arange(100, dtype=np.int32))}))
        rtbl = self.native_table(pa.table({
            "k": chunks(np.arange(100, dtype=np.int32)),
            "r": chunks(np.arange(100, dtype=np.int32)),
        }))
        rows, leases = self.writable_call(ltbl, rtbl, 2)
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

        key_only_r = self.native_table(pa.table({"k": chunks(np.arange(100, dtype=np.int32))}))
        _, more = self.writable_call(ltbl, key_only_r, 1)
        self.assertNotEqual(self.writable_view(more[0], np.int32).ctypes.data, second_pointer)
        for lease in more:
            self.drop_lease(lease)
        for handle in list(self.tables):
            self.lib.ma_table_release(handle)
        self.tables.clear()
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

    def test_writable_empty_and_pointer_aliasing_sentinels(self):
        ltbl = self.native_table(pa.table({"k": chunks([0, 1])}))
        rtbl = self.native_table(pa.table({"k": chunks([0, 1])}))
        self.writable_call(ltbl, rtbl, 1, route=99, expected=EINVAL)
        self.writable_call(ltbl, rtbl, 99, route=CPU, expected=EINVAL)
        if self.storage_kind != 2:
            self.writable_call(ltbl, rtbl, 1, route=GPU, expected=ENOTSUP)
            return

        empty_l = self.native_table(pa.table({"k": chunks([])}))
        rows, leases = self.writable_call(empty_l, rtbl, 1)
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
        self.assertEqual(self.lib.ma_writable_buffer_data(None, c.byref(pointer), c.byref(size)), EINVAL)

        # Overlapping out_num_rows and out_leases must fail with EINVAL without mutating slots.
        slots = (c.c_void_p * 1)(17)
        lk, rk = c.c_int64(0), c.c_int64(0)
        opts = join_opts()
        self.assertEqual(self.lib.ma_table_join_writable(
            self.context, ltbl, rtbl, c.byref(lk), c.byref(rk), 1, b"_x", b"_y",
            c.byref(opts), GPU, None, slots, 1, c.cast(slots, c.POINTER(c.c_int64))), EINVAL)
        self.assertEqual(slots[0], 17)


if __name__ == "__main__":
    unittest.main()
