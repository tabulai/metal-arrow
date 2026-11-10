"""Phase 6 verification suite: ABI3 native bindings, lock-free concurrency, Arrow C Device, DLPack, Table & Dataset."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import gc
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import metal_arrow as ma  # noqa: E402
from metal_arrow import _context as _context_mod, _ffi as f, _native, _residency, primitives  # noqa: E402
from metal_arrow._context import Context, NativeError  # noqa: E402
from metal_arrow.pandas import _routing  # noqa: E402


# Private PyCapsule introspection helpers (do not mutate global ctypes.pythonapi).
_py = c.PyDLL(None)
_capsule_get_name = _py.PyCapsule_GetName
_capsule_get_name.argtypes, _capsule_get_name.restype = [c.py_object], c.c_char_p
_capsule_get_pointer = _py.PyCapsule_GetPointer
_capsule_get_pointer.argtypes, _capsule_get_pointer.restype = [c.py_object, c.c_char_p], c.c_void_p


class _ArrowDeviceArray(c.Structure):
    """Arrow C Device Data Interface struct layout (128 bytes on LP64)."""

    _fields_ = [
        ("array", f.ArrowArray),
        ("device_id", c.c_int64),
        ("device_type", c.c_int32),
        ("sync_event", c.c_void_p),
        ("reserved", c.c_int64 * 3),
    ]


assert c.sizeof(_ArrowDeviceArray) == 128


class _DLDevice(c.Structure):
    _fields_ = [("device_type", c.c_int32), ("device_id", c.c_int32)]


class _DLDataType(c.Structure):
    _fields_ = [("code", c.c_uint8), ("bits", c.c_uint8), ("lanes", c.c_uint16)]


class _DLTensor(c.Structure):
    _fields_ = [
        ("data", c.c_void_p),
        ("device", _DLDevice),
        ("ndim", c.c_int32),
        ("dtype", _DLDataType),
        ("shape", c.POINTER(c.c_int64)),
        ("strides", c.POINTER(c.c_int64)),
        ("byte_offset", c.c_uint64),
    ]


class _DLManagedTensor(c.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", c.c_void_p), ("deleter", c.c_void_p)]


class _DLPackVersion(c.Structure):
    _fields_ = [("major", c.c_uint32), ("minor", c.c_uint32)]


class _DLManagedTensorVersioned(c.Structure):
    _fields_ = [
        ("version", _DLPackVersion),
        ("manager_ctx", c.c_void_p),
        ("deleter", c.c_void_p),
        ("flags", c.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


def _view_attr(view, name):
    if isinstance(view, Mapping):
        return view[name]
    return getattr(view, name)


def _memory_info(ctx):
    info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
    ctx.check(ctx.lib.ma_context_memory_info(ctx.handle, c.byref(info)))
    return info


def _buf_signature(arr):
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    children = []
    if pa.types.is_struct(arr.type):
        children = [_buf_signature(arr.field(i)) for i in range(arr.type.num_fields)]
    elif pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        children = [_buf_signature(arr.values)]
    return (
        arr.type,
        len(arr),
        arr.null_count,
        [bytes(b) if b is not None else None for b in arr.buffers()],
        children,
    )


def _assert_tables_bit_exact(tc, actual, expected, msg=""):
    tc.assertEqual(actual.column_names, expected.column_names, msg)
    tc.assertEqual(actual.num_rows, expected.num_rows, msg)
    for name in expected.column_names:
        tc.assertEqual(
            _buf_signature(actual[name]),
            _buf_signature(expected[name]),
            f"{msg} column={name!r}",
        )


def tearDownModule():
    _residency.clear()


class Phase6BindingsAndBridgesTests(unittest.TestCase):
    def tearDown(self):
        _residency.clear()

    def test_01_abi3_native_extension_and_zero_subprocess_sysctlbyname(self):
        brand = _native.cpu_brand_string()
        self.assertIsInstance(brand, str)
        if sys.platform == "darwin":
            self.assertGreater(len(brand.strip()), 0)

        with (
            mock.patch("subprocess.run", side_effect=AssertionError("subprocess forbidden")),
            mock.patch("subprocess.Popen", side_effect=AssertionError("subprocess forbidden")),
        ):
            chip = _routing._chip()
            self.assertIsInstance(chip, str)
            if sys.platform == "darwin":
                self.assertGreater(len(chip), 0)
                self.assertEqual(chip, brand.strip())
            cfg = _routing.Config()
            self.assertEqual(cfg.chip, chip)
            self.assertEqual(set(cfg.min_rows), set(_routing.DEFAULT_MIN_ROWS))

        fresh_ctx = Context()
        self.addCleanup(fresh_ctx.close)
        self.assertTrue(fresh_ctx.use_native("ma_table_project"))
        self.assertTrue(fresh_ctx.use_native("ma_table_filter_expr"))
        self.assertTrue(fresh_ctx.use_native("ma_table_group_aggregate"))
        self.assertTrue(fresh_ctx.use_native("ma_table_join"))
        self.assertTrue(ma.get_context().use_native("ma_table_project"))

        bound = _native.bind(str(f.library_path()))
        self.assertIsNotNone(bound)

    def test_02_multithreaded_shared_context_and_diagnostic_isolation(self):
        ctx = ma.get_context()
        modes = ("cpu", "auto", "gpu") if ctx.metal else ("cpu", "auto")

        # 50,000-row shared dataset for mixed multi-threaded concurrency.
        n = 50_000
        rng = np.random.default_rng(20261109)
        grp_vals = rng.integers(0, 64, size=n, dtype=np.int32)
        x_vals = rng.integers(-500, 1000, size=n, dtype=np.int64)
        y_vals = np.round(rng.uniform(-50.0, 150.0, size=n), 3)
        null_mask = rng.random(n) < 0.05

        fact = pa.table({
            "grp": pa.array(grp_vals, type=pa.int32()),
            "x": pa.array(x_vals, mask=null_mask, type=pa.int64()),
            "y": pa.array(y_vals, type=pa.float64()),
        })
        dim = pa.table({
            "k": pa.array(np.arange(64, dtype=np.int32), type=pa.int32()),
            "w": pa.array(np.linspace(1.0, 64.0, 64, dtype=np.float64), type=pa.float64()),
        })
        scan_input = rng.integers(0, 100, size=n, dtype=np.uint64)

        proj_exprs = {
            "combo": ma.col("x").cast_float64() * 2.0 + ma.col("y"),
            "neg_x": -ma.col("x"),
        }
        filt_pred = (ma.col("x") > 250) & (ma.col("y") >= 0.0)
        agg_plan = {
            "tot_x": ("x", "sum"),
            "avg_y": ("y", "mean"),
            "cnt": ("*", "count_all"),
        }

        ref_proj = ma.project(fact, proj_exprs, execution="cpu")
        ref_filt = ma.filter_expr(fact, filt_pred, execution="cpu")
        ref_agg = ma.group_aggregate(fact, "grp", agg_plan, order="sorted", execution="cpu")
        ref_join = ma.join(
            fact, dim, on="grp", right_on="k", how="inner", uniqueness="build_unique", execution="cpu"
        )
        ref_sort = ma.sort_indices(fact["x"], ascending=True, nulls_first=False, execution="cpu")
        ref_scan = primitives.exclusive_scan_u64(scan_input, include_total=True, context=ctx, execution="cpu")

        _residency.clear()
        gc.collect()
        ctx.lib.ma_context_trim(ctx.handle)
        base_mem = _memory_info(ctx)
        self.assertEqual(base_mem.reserved_bytes, 0)

        start_barrier = threading.Barrier(8)

        def _mixed_worker(tid):
            start_barrier.wait(timeout=30)
            for step in range(4):
                mode = modes[(tid + step) % len(modes)]
                out_p = ma.project(fact, proj_exprs, execution=mode)
                _assert_tables_bit_exact(self, out_p, ref_proj, f"tid={tid} project {mode}")

                out_f = ma.filter_expr(fact, filt_pred, execution=mode)
                _assert_tables_bit_exact(self, out_f, ref_filt, f"tid={tid} filter_expr {mode}")

                out_a = ma.group_aggregate(fact, "grp", agg_plan, order="sorted", execution=mode)
                _assert_tables_bit_exact(self, out_a, ref_agg, f"tid={tid} group_aggregate {mode}")

                out_j = ma.join(
                    fact, dim, on="grp", right_on="k", how="inner", uniqueness="build_unique", execution=mode
                )
                _assert_tables_bit_exact(self, out_j, ref_join, f"tid={tid} join {mode}")

                out_s = ma.sort_indices(fact["x"], ascending=True, nulls_first=False, execution=mode)
                np.testing.assert_array_equal(out_s, ref_sort, err_msg=f"tid={tid} sort_indices {mode}")

                out_scan = primitives.exclusive_scan_u64(
                    scan_input, include_total=True, context=ctx, execution=mode
                )
                np.testing.assert_array_equal(out_scan, ref_scan, err_msg=f"tid={tid} scan {mode}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(_mixed_worker, tid) for tid in range(8)]
            for fut in futures:
                fut.result(timeout=120)

        _residency.clear()
        gc.collect()
        ctx.lib.ma_context_trim(ctx.handle)
        after_mem = _memory_info(ctx)
        self.assertEqual(after_mem.reserved_bytes, 0)
        self.assertEqual(after_mem.owned_bytes, base_mem.owned_bytes)
        self.assertEqual(after_mem.borrowed_bytes, base_mem.borrowed_bytes)
        self.assertEqual(after_mem.allocation_count, base_mem.allocation_count)

        # Part B: Concurrent diagnostic isolation (4 valid MA_OK threads + 4 deliberate error threads).
        ok_tbl = pa.table({
            "a": pa.array(np.arange(256, dtype=np.int64)),
            "b": pa.array(np.arange(100, 356, dtype=np.int64)),
        })
        ok_ref = ma.project(ok_tbl, {"s": ma.col("a") + ma.col("b")}, execution="cpu")

        ovf_tbl = pa.table({"big": pa.array([10, 1 << 40, -7], type=pa.int64())})
        div_tbl = pa.table({
            "num": pa.array([12, 24, 36], type=pa.int32()),
            "den": pa.array([3, 0, 6], type=pa.int32()),
        })
        probe_tbl = pa.table({"k": pa.array([1, 2, 3], type=pa.int64())})
        dup_build_tbl = pa.table({
            "k": pa.array([1, 1, 2], type=pa.int64()),
            "v": pa.array([10, 20, 30], type=pa.int64()),
        })

        def _trigger_error(kind, mode):
            if kind == "overflow":
                ma.project(ovf_tbl, {"i32": ma.col("big").cast_int32()}, overflow="checked", execution=mode)
            elif kind == "divzero":
                ma.project(div_tbl, {"q": ma.col("num") / ma.col("den")}, overflow="checked", execution=mode)
            elif kind == "dupkey":
                ma.left_join_unique(probe_tbl, dup_build_tbl, "k", execution=mode)
            else:
                raise AssertionError(f"unknown error kind {kind!r}")

        expected_status = {
            "overflow": f.EOVERFLOW,
            "divzero": f.EINVAL,
            "dupkey": f.ENOTSUP,
        }
        expected_diag = {}
        for mode in modes:
            for kind, st in expected_status.items():
                with self.assertRaises(NativeError) as cm:
                    _trigger_error(kind, mode)
                self.assertEqual(cm.exception.status, st)
                full_text = str(cm.exception)
                prefix = f"metal-arrow status {st}: "
                self.assertTrue(full_text.startswith(prefix), full_text)
                diag_body = full_text[len(prefix):]
                self.assertGreater(len(diag_body.strip()), 0)
                expected_diag[(mode, kind)] = (st, full_text, diag_body)

        # Verify the 3 error kinds produce 3 distinct diagnostic messages.
        self.assertEqual(
            len({expected_diag[("cpu", k)][2] for k in ("overflow", "divzero", "dupkey")}),
            3,
        )

        diag_barrier = threading.Barrier(8)

        def _ok_worker(tid):
            diag_barrier.wait(timeout=30)
            for i in range(60):
                mode = modes[(tid + i) % len(modes)]
                out = ma.project(ok_tbl, {"s": ma.col("a") + ma.col("b")}, execution=mode)
                _assert_tables_bit_exact(self, out, ok_ref)

        def _err_worker(tid, assigned_kinds):
            diag_barrier.wait(timeout=30)
            for i in range(60):
                mode = modes[(tid + i) % len(modes)]
                kind = assigned_kinds[i % len(assigned_kinds)]
                exp_st, exp_full, exp_body = expected_diag[(mode, kind)]
                with self.assertRaises(NativeError) as cm:
                    _trigger_error(kind, mode)
                self.assertEqual(cm.exception.status, exp_st)
                actual_full = str(cm.exception)
                actual_body = actual_full.split(": ", 1)[1] if ": " in actual_full else ""
                self.assertNotEqual(actual_body, "")
                self.assertEqual(actual_full, exp_full)
                self.assertEqual(actual_body, exp_body)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(_ok_worker, 0),
                pool.submit(_ok_worker, 1),
                pool.submit(_ok_worker, 2),
                pool.submit(_ok_worker, 3),
                pool.submit(_err_worker, 4, ("overflow",)),
                pool.submit(_err_worker, 5, ("divzero",)),
                pool.submit(_err_worker, 6, ("dupkey",)),
                pool.submit(_err_worker, 7, ("overflow", "divzero", "dupkey")),
            ]
            for fut in futs:
                fut.result(timeout=120)

    def test_03_arrow_pycapsule_and_device_array_protocols(self):
        ctx = ma.get_context()

        # 1-chunk nullable column via PyCapsule (__arrow_c_schema__, __arrow_c_array__, __arrow_c_stream__).
        pa_single = pa.array([10, None, -5, 42], type=pa.int64())
        col_single = ma.column(pa_single, name="nums")
        imported_field = pa.field(col_single)
        self.assertEqual(imported_field.type, pa.int64())
        self.assertEqual(imported_field.name, "nums")
        self.assertTrue(pa.array(col_single).equals(pa_single))
        self.assertEqual(pa.chunked_array(col_single).to_pylist(), [10, None, -5, 42])

        # Multi-chunk, strings, lists, and 0-row columns & tables.
        pa_mc_int = pa.chunked_array([[1, None, 3], [4, 5]], type=pa.int32())
        pa_mc_str = pa.chunked_array([["alpha", None], ["", "omega", "🚀"]], type=pa.string())
        pa_mc_lst = pa.chunked_array([[[1, 2], None], [[], [3, None, 4], [5]]], type=pa.list_(pa.int32()))
        col_mc_int = ma.column(pa_mc_int, name="mc_int")
        col_mc_str = ma.column(pa_mc_str, name="mc_str")
        col_mc_lst = ma.column(pa_mc_lst, name="mc_lst")
        self.assertEqual(pa.chunked_array(col_mc_int).to_pylist(), pa_mc_int.to_pylist())
        self.assertEqual(pa.chunked_array(col_mc_str).to_pylist(), pa_mc_str.to_pylist())
        self.assertEqual(pa.chunked_array(col_mc_lst).to_pylist(), pa_mc_lst.to_pylist())

        pa_zero_col = pa.array([], type=pa.string())
        col_zero = ma.column(pa_zero_col, name="empty_s")
        self.assertEqual(len(pa.array(col_zero)), 0)
        self.assertEqual(pa.field(col_zero).type, pa.string())

        pa_tbl_mc = pa.table({"i": pa_mc_int, "s": pa_mc_str, "l": pa_mc_lst})
        ma_tbl_mc = ma.table(pa_tbl_mc)
        tbl_schema = pa.Schema._import_from_c_capsule(ma_tbl_mc.__arrow_c_schema__())
        self.assertEqual(tbl_schema.names, ["i", "s", "l"])
        roundtrip_tbl = pa.table(ma_tbl_mc)
        self.assertEqual(roundtrip_tbl.to_pydict(), pa_tbl_mc.to_pydict())

        pa_tbl_zero = pa.Table.from_batches([], schema=pa_tbl_mc.schema)
        ma_tbl_zero = ma.table(pa_tbl_zero)
        rt_zero = pa.table(ma_tbl_zero)
        self.assertEqual(rt_zero.num_rows, 0)
        self.assertEqual(rt_zero.column_names, ["i", "s", "l"])

        # Arrow C Device Interface (__arrow_c_device_array__) & metal_device_array().
        dense_col = ma.column(pa.array([100, 200, 300, 400], type=pa.int64()), name="dense")
        with self.assertRaises(NotImplementedError):
            dense_col.__arrow_c_device_array__(queue=1)
        with self.assertRaises(NotImplementedError):
            dense_col.__arrow_c_device_array__(unsupported_option="bad")

        sc_cap, dev_cap = dense_col.__arrow_c_device_array__()
        self.assertEqual(_capsule_get_name(sc_cap), b"arrow_schema")
        self.assertEqual(_capsule_get_name(dev_cap), b"arrow_device_array")
        dev_struct = _ArrowDeviceArray.from_address(_capsule_get_pointer(dev_cap, b"arrow_device_array"))
        self.assertEqual(dev_struct.device_type, 1)  # ARROW_DEVICE_CPU
        self.assertEqual(dev_struct.array.length, 4)

        if ctx.metal:
            mdev_wrapper = dense_col.metal_device_array()
            with self.assertRaises(NotImplementedError):
                mdev_wrapper.__arrow_c_device_array__(queue=1)
            m_sc_cap, m_dev_cap = mdev_wrapper.__arrow_c_device_array__()
            self.assertEqual(_capsule_get_name(m_sc_cap), b"arrow_schema")
            self.assertEqual(_capsule_get_name(m_dev_cap), b"arrow_device_array")
            m_struct = _ArrowDeviceArray.from_address(_capsule_get_pointer(m_dev_cap, b"arrow_device_array"))
            self.assertEqual(m_struct.device_type, 8)  # ARROW_DEVICE_METAL
            self.assertEqual(m_struct.device_id, 0)
            self.assertEqual(m_struct.array.length, 4)

        # metal_buffer_view() inspection.
        bview = dense_col.metal_buffer_view()
        self.assertGreater(_view_attr(bview, "host_address"), 0)
        self.assertEqual(_view_attr(bview, "byte_length"), 4 * 8)
        if ctx.metal:
            self.assertEqual(_view_attr(bview, "storage_kind"), f.METAL_STORAGE)
            self.assertGreater(_view_attr(bview, "metal_buffer_address"), 0)
        else:
            self.assertEqual(_view_attr(bview, "storage_kind"), f.CPU_STORAGE)

    def test_04_dlpack_v08_and_v10_zero_copy_bridges(self):
        ctx = ma.get_context()

        src_np = np.array([1.5, -2.5, 4.0, 8.25, 16.5, -32.0], dtype=np.float64)
        col = ma.column(pa.array(src_np), name="f64")
        self.assertEqual(col.__dlpack_device__(), (1, 0))

        # Inspect both DLPack v0.8 (no max_version) and DLPack v1.0 (max_version=(1, 0)) capsules.
        cap_v08 = col.__dlpack__()
        self.assertEqual(_capsule_get_name(cap_v08), b"dltensor")
        dlt_v08 = _DLManagedTensor.from_address(_capsule_get_pointer(cap_v08, b"dltensor")).dl_tensor
        self.assertEqual(dlt_v08.device.device_type, 1)
        self.assertEqual(dlt_v08.ndim, 1)

        cap_v10 = col.__dlpack__(max_version=(1, 0))
        self.assertEqual(_capsule_get_name(cap_v10), b"dltensor_versioned")
        ver_struct = _DLManagedTensorVersioned.from_address(
            _capsule_get_pointer(cap_v10, b"dltensor_versioned")
        )
        self.assertEqual(ver_struct.version.major, 1)
        self.assertEqual(ver_struct.dl_tensor.device.device_type, 1)
        del cap_v08, cap_v10

        # NumPy zero-copy read-only vs copy=True writable.
        bview = col.metal_buffer_view()
        arr_ro = np.from_dlpack(col)
        arr_ro2 = np.from_dlpack(col)
        self.assertFalse(arr_ro.flags.writeable)
        self.assertEqual(arr_ro.ctypes.data, _view_attr(bview, "host_address"))
        self.assertTrue(np.shares_memory(arr_ro, arr_ro2))
        np.testing.assert_array_equal(arr_ro, src_np)

        arr_cp = np.from_dlpack(col, copy=True)
        self.assertTrue(arr_cp.flags.writeable)
        self.assertFalse(np.shares_memory(arr_ro, arr_cp))
        arr_cp[0] = 999.0
        self.assertEqual(arr_ro[0], 1.5)

        # Lifetime check: exported NumPy view keeps underlying Metal/CPU buffer alive after Column GC.
        transient = ma.column(pa.array(np.array([7, 14, 21, 28], dtype=np.int32)))
        held_np = np.from_dlpack(transient)
        del transient
        gc.collect()
        np.testing.assert_array_equal(held_np, np.array([7, 14, 21, 28], dtype=np.int32))

        # Empty length == 0 DLPack export.
        empty_col = ma.column(pa.array([], type=pa.float32()))
        empty_np = np.from_dlpack(empty_col)
        self.assertEqual(empty_np.shape, (0,))
        self.assertEqual(empty_np.dtype, np.float32)

        # Nullable (null_count > 0) and boolean (bit-packed) columns must raise BufferError.
        nullable_col = ma.column(pa.array([10, None, 30], type=pa.int64()))
        with self.assertRaises(BufferError):
            np.from_dlpack(nullable_col)

        bool_col = ma.column(pa.array([True, False, True, True], type=pa.bool_()))
        with self.assertRaises(BufferError):
            np.from_dlpack(bool_col)

        # Round-trip ma.from_dlpack from NumPy.
        imported_dl = ma.from_dlpack(np.arange(10, dtype=np.int64), name="dl_in")
        self.assertEqual(imported_dl.name, "dl_in")
        np.testing.assert_array_equal(np.from_dlpack(imported_dl), np.arange(10, dtype=np.int64))

        # Shared float32 fixture for MLX & PyTorch GPU reductions: sum(1..1024) == 524800.0.
        f32_vals = np.arange(1, 1025, dtype=np.float32)
        expected_sum = 524800.0
        f32_col = ma.column(pa.array(f32_vals), name="gpu_f32")

        # Dynamic MLX interop check.
        if importlib.util.find_spec("mlx.core") is not None:
            import mlx.core as mx

            mx_from_dlpack = getattr(mx, "from_dlpack", None)
            if mx_from_dlpack is not None:
                mx_arr = mx_from_dlpack(f32_col)
                self.assertEqual(float(mx.sum(mx_arr).item()), expected_sum)
                if ctx.metal:
                    metal_dl = f32_col.metal_dlpack()
                    self.assertEqual(metal_dl.__dlpack_device__(), (8, 0))
                    mx_metal_arr = mx_from_dlpack(metal_dl)
                    self.assertEqual(float(mx.sum(mx_metal_arr).item()), expected_sum)
            else:
                # MLX < 0.25 consumes DLPack via mx.array(obj) on Apple Silicon unified memory.
                mx_arr = mx.array(f32_col)
                self.assertEqual(float(mx.sum(mx_arr).item()), expected_sum)
                if ctx.metal:
                    metal_dl = f32_col.metal_dlpack()
                    self.assertEqual(metal_dl.__dlpack_device__(), (8, 0))
                    try:
                        mx_metal_arr = mx.array(metal_dl)
                    except ValueError:
                        # Verify the kDLMetal=8 DLPack v0.8 & v1.0 capsules directly on older MLX.
                        m_cap = metal_dl.__dlpack__(max_version=(1, 0))
                        m_ver = _DLManagedTensorVersioned.from_address(
                            _capsule_get_pointer(m_cap, b"dltensor_versioned")
                        )
                        self.assertEqual(m_ver.dl_tensor.device.device_type, 8)
                        self.assertEqual(m_ver.dl_tensor.device.device_id, 0)
                        del m_cap
                    else:
                        self.assertEqual(float(mx.sum(mx_metal_arr).item()), expected_sum)

        # Dynamic PyTorch interop check.
        if importlib.util.find_spec("torch") is not None:
            import torch

            t_cpu = torch.from_dlpack(f32_col)
            self.assertEqual(t_cpu.device.type, "cpu")
            self.assertEqual(t_cpu.data_ptr(), _view_attr(f32_col.metal_buffer_view(), "host_address"))
            self.assertEqual(float(t_cpu.sum().item()), expected_sum)
            if ctx.metal and torch.backends.mps.is_available():
                t_mps = torch.from_dlpack(f32_col.metal_dlpack())
                self.assertEqual(t_mps.device.type, "mps")
                self.assertEqual(float(t_mps.sum().item()), expected_sum)

    def test_05_fluent_resident_table_pipeline_and_dataset_pushdown(self):
        ctx = ma.get_context()
        modes = ("cpu", "auto", "gpu") if ctx.metal else ("cpu", "auto")

        # Part A: Fluent multi-step resident ma.Table pipeline.
        orders_pa = pa.table({
            "order_id": pa.array([1, 2, 3, 4, 5, 6, 7, 8], type=pa.int32()),
            "cust_id": pa.array([101, 102, 101, 103, 104, 102, 999, 103], type=pa.int32()),
            "qty": pa.array([1, 4, 5, 3, 2, 6, 10, 8], type=pa.int64()),
            "price": pa.array([10.0, 12.5, 20.0, 15.0, 99.0, 5.0, 7.0, 25.0], type=pa.float64()),
        })
        customers_pa = pa.table({
            "cust_id": pa.array([101, 102, 103, 104], type=pa.int32()),
            "region": pa.array([10, 20, 30, 10], type=pa.int32()),
        })
        # Kept orders (qty > 2) matching customers:
        #   order 2: cust 102 (region 20), rev = 4 * 12.5 = 50.0
        #   order 3: cust 101 (region 10), rev = 5 * 20.0 = 100.0
        #   order 4: cust 103 (region 30), rev = 3 * 15.0 = 45.0
        #   order 6: cust 102 (region 20), rev = 6 * 5.0  = 30.0
        #   order 7: cust 999 (unmatched in inner join)
        #   order 8: cust 103 (region 30), rev = 8 * 25.0 = 200.0
        # Grouped by region, sorted descending by total_rev:
        #   region 30: total_rev=245.0, avg_rev=122.5, n=2
        #   region 10: total_rev=100.0, avg_rev=100.0, n=1
        #   region 20: total_rev=80.0,  avg_rev=40.0,  n=2

        # Verify exact default fluent chain verbatim.
        customers_default = ma.from_arrow(customers_pa)
        before_unreg = _residency.stats["unregistered_imports"]
        default_res = (
            ma.from_arrow(orders_pa)
            .filter(ma.col("qty") > 2)
            .with_columns(rev=ma.col("qty") * ma.col("price"))
            .join(customers_default, on="cust_id", how="inner")
            .groupby("region")
            .agg(total_rev=("rev", "sum"), avg_rev=("rev", "mean"), n=("*", "count_all"))
            .sort_by("total_rev", ascending=False)
            .to_arrow()
        )
        self.assertEqual(_residency.stats["unregistered_imports"], before_unreg)
        self.assertEqual(default_res["region"].to_pylist(), [30, 10, 20])
        self.assertEqual(default_res["total_rev"].to_pylist(), [245.0, 100.0, 80.0])
        self.assertEqual(default_res["avg_rev"].to_pylist(), [122.5, 100.0, 40.0])
        self.assertEqual(default_res["n"].to_pylist(), [2, 1, 2])

        results_by_mode = {}
        for mode in modes:
            orders_m = ma.from_arrow(orders_pa, execution=mode)
            customers_m = ma.from_arrow(customers_pa, execution=mode)
            unreg_0 = _residency.stats["unregistered_imports"]

            step1 = orders_m.filter(ma.col("qty") > 2, execution=mode)
            self.assertIsInstance(step1, ma.Table)
            step2 = step1.with_columns(rev=ma.col("qty") * ma.col("price"), execution=mode)
            self.assertIsInstance(step2, ma.Table)
            step3 = step2.join(customers_m, on="cust_id", how="inner", execution=mode)
            self.assertIsInstance(step3, ma.Table)
            import inspect
            if "execution" in inspect.signature(ma.GroupBy.agg).parameters:
                step4 = step3.groupby("region").agg(
                    total_rev=("rev", "sum"),
                    avg_rev=("rev", "mean"),
                    n=("*", "count_all"),
                    execution=mode,
                )
            else:
                step4 = step3.groupby("region", execution=mode).agg(
                    total_rev=("rev", "sum"),
                    avg_rev=("rev", "mean"),
                    n=("*", "count_all"),
                )
            self.assertIsInstance(step4, ma.Table)
            step5 = step4.sort_by("total_rev", ascending=False, execution=mode)
            self.assertIsInstance(step5, ma.Table)

            self.assertEqual(_residency.stats["unregistered_imports"], unreg_0)
            results_by_mode[mode] = step5.to_arrow()
            _assert_tables_bit_exact(self, results_by_mode[mode], default_res, f"mode={mode}")

        # Part B: ma.Dataset multi-row-group Parquet & Feather/IPC scan pushdown.
        rng = np.random.default_rng(20261110)
        num_rows = 400
        regions = rng.choice([1, 2, 3, 4], size=num_rows).astype(np.int32)
        cust_ids = rng.integers(1, 12, size=num_rows, dtype=np.int32)
        amounts = rng.integers(5, 50, size=num_rows, dtype=np.int64)
        fsl_values = pa.array(rng.standard_normal(num_rows * 3).astype(np.float32), type=pa.float32())
        fsl_col = pa.FixedSizeListArray.from_arrays(fsl_values, 3)

        scan_source = pa.table({
            "region": pa.array(regions, type=pa.int32()),
            "cust_id": pa.array(cust_ids, type=pa.int32()),
            "amount": pa.array(amounts, type=pa.int64()),
            "embedding": fsl_col,  # FixedSizeList column unreferenced by query
            "unused_note": pa.array([f"row-{i}" for i in range(num_rows)], type=pa.string()),
        })

        mask_r3 = regions == 3
        expected_by_cust = {}
        for cid, amt in zip(cust_ids[mask_r3].tolist(), amounts[mask_r3].tolist()):
            expected_by_cust[cid] = expected_by_cust.get(cid, 0) + (amt * 2)
        expected_cids = sorted(expected_by_cust.keys())
        expected_nets = [expected_by_cust[cid] for cid in expected_cids]

        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_path = Path(tmpdir) / "multi_rg.parquet"
            ipc_path = Path(tmpdir) / "multi_batch.feather"
            pq.write_table(scan_source, parquet_path, row_group_size=100)
            feather.write_feather(scan_source, ipc_path, chunksize=100)
            self.assertEqual(pq.ParquetFile(parquet_path).num_row_groups, 4)

            for ds_obj in (
                ma.dataset(parquet_path),
                ma.dataset(ipc_path),
                ma.dataset(ipc_path, format="ipc"),
            ):
                res_tbl = (
                    ds_obj
                    .filter(ma.col("region") == 3)
                    .select("cust_id", "amount", net=ma.col("amount") * 2)
                    .groupby("cust_id")
                    .sum("net")
                    .sort_by("cust_id")
                    .to_arrow()
                )
                self.assertEqual(res_tbl["cust_id"].to_pylist(), expected_cids)
                self.assertEqual(res_tbl["net"].to_pylist(), expected_nets)


if __name__ == "__main__":
    unittest.main()
