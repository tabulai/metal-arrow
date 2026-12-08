"""Bit-exact regression tests for parallel Pandas 3.0.x Kahan float64/float32 groupby sum/mean."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pandas._libs.groupby as libgroupby

PYTHON_DIR = str(Path(__file__).resolve().parents[2] / "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import metal_arrow.pandas as mp  # noqa: E402
from metal_arrow import _ffi  # noqa: E402
from metal_arrow._context import get_context  # noqa: E402
from metal_arrow.pandas import _routing  # noqa: E402

try:
    _CTX = get_context()
    _RAW = getattr(getattr(_CTX, "_native", None), "raw", None)
    _KAHAN_FN = getattr(_RAW, "pandas_groupby_kahan_exact", None)
    NATIVE = _KAHAN_FN is not None
except OSError:
    _KAHAN_FN = None
    NATIVE = False


def _bit_view(arr):
    arr = np.ascontiguousarray(arr)
    return arr.view(np.uint32 if arr.dtype == np.float32 else np.uint64)


def _assert_bits_equal(test, actual, expected, msg=""):
    test.assertEqual(actual.dtype, expected.dtype, msg)
    test.assertEqual(actual.shape, expected.shape, msg)
    got_bits = _bit_view(actual)
    ref_bits = _bit_view(expected)
    if not np.array_equal(got_bits, ref_bits):
        diff = np.argwhere(got_bits != ref_bits)
        idx = tuple(diff[0])
        test.fail(
            f"bit mismatch {msg}: {len(diff)} diffs; first at {idx}: "
            f"got={actual[idx]!r} (0x{int(got_bits[idx]):x}) vs "
            f"ref={expected[idx]!r} (0x{int(ref_bits[idx]):x})"
        )


def _check_kernel_vs_pandas(test, codes, vals, ngroups, how, *, skipna=True, min_count=-1,
                            f_order=False, label=""):
    dtype = vals.dtype
    is_2d = vals.ndim == 2
    if is_2d:
        vals = np.asfortranarray(vals) if f_order else np.ascontiguousarray(vals)
        vals_pd = np.ascontiguousarray(vals.T)
        ncols, n_rows = vals.shape
        out_pd = np.full((ngroups, ncols), np.nan, dtype=dtype)
    else:
        vals = np.ascontiguousarray(vals)
        vals_pd = vals.reshape(-1, 1)
        ncols, n_rows = 1, vals.shape[0]
        out_pd = np.full((ngroups, 1), np.nan, dtype=dtype)

    counts_pd = np.zeros(ngroups, dtype=np.int64)
    labels_pd = np.ascontiguousarray(codes, dtype=np.intp)
    if how == "sum":
        libgroupby.group_sum(
            out_pd, counts_pd, vals_pd, labels_pd,
            min_count=min_count, mask=None, result_mask=None,
            is_datetimelike=False, skipna=skipna, initial=0,
        )
    else:
        libgroupby.group_mean(
            out_pd, counts_pd, vals_pd, labels_pd,
            min_count=-1, mask=None, result_mask=None,
            is_datetimelike=False, skipna=skipna,
        )
    ref = out_pd.T if is_2d else out_pd[:, 0]

    out_ma = np.empty((ncols, ngroups) if is_2d else ngroups, dtype=dtype, order="C")
    col_stride = (1 if f_order else n_rows) if is_2d else 0
    row_stride = (ncols if f_order else 1) if is_2d else 1
    st = _KAHAN_FN(
        codes.ctypes.data, codes.dtype.itemsize,
        vals.ctypes.data, out_ma.ctypes.data,
        n_rows, ngroups, ncols,
        col_stride, row_stride, ngroups if is_2d else 0,
        1 if dtype == np.float32 else 0,
        1 if how == "mean" else 0,
        1 if skipna else 0,
        min_count,
    )
    test.assertEqual(st, _ffi.OK, f"{label}: status={st}")
    _assert_bits_equal(
        test, out_ma, ref,
        msg=f"{label} dtype={dtype} how={how} skipna={skipna} min_count={min_count} f_order={f_order}",
    )


def _native_agg_calls():
    return mp.status()["calls"].get("numpy_groupby_agg", {}).get("native", 0)


@unittest.skipUnless(NATIVE, "_ma_native.pandas_groupby_kahan_exact is unavailable")
class KahanKernelBitExactTest(unittest.TestCase):
    """Direct bit-for-bit verification of _ma_native.pandas_groupby_kahan_exact vs stock Pandas."""

    def test_deterministic_special_values(self):
        for dtype in (np.float64, np.float32):
            finfo = np.finfo(dtype)
            sub = np.nextafter(dtype(0.0), dtype(1.0))
            nsub = np.nextafter(dtype(0.0), dtype(-1.0))
            qnan_payload = (
                np.uint64(0x7ff8000000001234) if dtype == np.float64 else np.uint32(0x7fc01234)
            ).view(dtype)
            neg_qnan = (
                np.uint64(0xfff8000000000000) if dtype == np.float64 else np.uint32(0xffc00000)
            ).view(dtype)
            big = dtype(1e100 if dtype == np.float64 else 1e30)
            med = dtype(1e16 if dtype == np.float64 else 1e7)

            seqs = [
                [],  # empty group
                [0.0], [-0.0], [-0.0, -0.0], [0.0, -0.0], [-0.0, 0.0],
                [np.nan], [np.nan, np.nan], [np.nan, 3.0], [3.0, np.nan], [-0.0, np.nan],
                [qnan_payload, 1.0], [1.0, qnan_payload], [neg_qnan, 2.0], [2.0, neg_qnan],
                [np.inf], [-np.inf], [np.inf, np.inf], [-np.inf, -np.inf],
                [np.inf, -np.inf], [-np.inf, np.inf], [np.inf, -np.inf, 1.0], [1.0, np.inf, -np.inf],
                [np.inf, np.nan], [-np.inf, np.nan], [np.nan, np.inf, -np.inf],
                [finfo.max, finfo.max],
                [finfo.max, finfo.max, dtype(1.0)],       # sum -> inf, mean -> nan (comp stays +inf)
                [finfo.max, finfo.max, -finfo.max],       # sum -> inf, mean -> nan
                [-finfo.max, -finfo.max, dtype(1.0)],     # sum -> -inf, mean -> nan
                [finfo.max, finfo.max, -finfo.max, -finfo.max, dtype(2.0)],
                [sub, sub, sub, nsub], [sub, nsub], [nsub, nsub],
                [dtype(1.0), big, dtype(1.0), -big],      # Kahan vs Neumaier discriminator
                [med, dtype(1.0), dtype(1.0), -med],      # Kahan compensation rescue
            ]
            c_list, v_list = [], []
            for g, seq in enumerate(seqs):
                for x in seq:
                    c_list.append(g)
                    v_list.append(x)
            c_list.extend([-1, -1, -2])
            v_list.extend([finfo.max, np.nan, dtype(42.0)])
            codes = np.array(c_list, dtype=np.int64)
            vals = np.array(v_list, dtype=dtype)
            ngroups = len(seqs) + 2  # trailing empty groups
            for skipna in (True, False):
                for mc in (-1, 0, 1, 2, 3, 10):
                    _check_kernel_vs_pandas(
                        self, codes, vals, ngroups, "sum",
                        skipna=skipna, min_count=mc, label="det_seqs",
                    )
                _check_kernel_vs_pandas(
                    self, codes, vals, ngroups, "mean",
                    skipna=skipna, label="det_seqs",
                )

    def test_adversarial_bucket_boundaries_and_code_widths(self):
        rng = np.random.default_rng(12345)
        for dtype in (np.float64, np.float32):
            finfo = np.finfo(dtype)
            sub = np.nextafter(dtype(0.0), dtype(1.0))
            pool = np.array([
                0.0, -0.0, 1.0, -1.0,
                1e-16 if dtype == np.float64 else 1e-7,
                1e16 if dtype == np.float64 else 1e7,
                -1e16 if dtype == np.float64 else -1e7,
                finfo.max, -finfo.max, finfo.max * dtype(0.75),
                finfo.tiny, sub, -sub, np.inf, -np.inf, np.nan,
            ], dtype=dtype)
            for ng, n in ((1, 1500), (2, 1800), (17, 3000), (256, 4096), (257, 4096), (512, 4096), (1025, 5000)):
                for cdtype in (np.int64, np.int32):
                    codes = rng.integers(-1, ng, size=n, dtype=cdtype)
                    codes[codes == ng // 2] = -1  # keep an empty group
                    vals = pool[rng.integers(0, len(pool), size=n)]
                    for skipna in (True, False):
                        for mc in (-1, 0, 1, 2, 200):
                            _check_kernel_vs_pandas(
                                self, codes, vals, ng, "sum",
                                skipna=skipna, min_count=mc, label=f"adv_ng{ng}_{cdtype.__name__}",
                            )
                        _check_kernel_vs_pandas(
                            self, codes, vals, ng, "mean",
                            skipna=skipna, label=f"adv_ng{ng}_{cdtype.__name__}",
                        )

    def test_heavy_cancellation_all_neg1_and_zipf(self):
        rng = np.random.default_rng(98765)
        for dtype in (np.float64, np.float32):
            # Heavy cancellation
            n = 40_000
            scale = np.array(
                [1.0, 1e15, -1e15, 1e-8] if dtype == np.float64 else [1.0, 1e7, -1e7, 1e-4],
                dtype=dtype,
            )
            vals = (rng.standard_normal(n).astype(dtype) * scale[np.arange(n) % 4]).astype(dtype)
            for ng in (1, 13, 256, 1024):
                codes = rng.integers(0, ng, size=n, dtype=np.int64)
                _check_kernel_vs_pandas(self, codes, vals, ng, "sum", min_count=0, label=f"cancel_{ng}")
                _check_kernel_vs_pandas(self, codes, vals, ng, "mean", label=f"cancel_{ng}")

            # All codes == -1
            codes_neg = np.full(2048, -1, dtype=np.int64)
            vals_neg = rng.standard_normal(2048).astype(dtype)
            for skipna in (True, False):
                for mc in (-1, 0, 1):
                    _check_kernel_vs_pandas(
                        self, codes_neg, vals_neg, 300, "sum",
                        skipna=skipna, min_count=mc, label="all_neg1",
                    )
                _check_kernel_vs_pandas(self, codes_neg, vals_neg, 300, "mean", skipna=skipna, label="all_neg1")

            # Skewed Zipf groups (hot head + sparse singleton tail)
            n_z, ng_z = 120_000, 4096
            codes_z = (rng.zipf(1.5, size=n_z) - 1).clip(0, ng_z - 1).astype(np.int64)
            vals_z = rng.standard_normal(n_z).astype(dtype)
            vals_z[::997] = np.nan
            for skipna in (True, False):
                _check_kernel_vs_pandas(
                    self, codes_z, vals_z, ng_z, "sum",
                    skipna=skipna, min_count=1, label="zipf",
                )
                _check_kernel_vs_pandas(self, codes_z, vals_z, ng_z, "mean", skipna=skipna, label="zipf")

    def test_2d_c_and_f_contiguous(self):
        rng = np.random.default_rng(54321)
        for dtype in (np.float64, np.float32):
            for ncols, n, ng in ((1, 1, 1), (1, 2000, 300), (5, 10_000, 513), (6, 20_000, 128), (4, 1, 3)):
                codes = rng.integers(-1, ng, size=n, dtype=np.int64)
                vals = rng.standard_normal((ncols, n)).astype(dtype)
                if n > 10:
                    vals[0, ::11] = np.nan
                    vals[-1, ::37] = np.inf
                    vals[-1, ::73] = -np.inf
                for f_order in (False, True):
                    for skipna in (True, False):
                        for mc in (-1, 0, 1, 5):
                            _check_kernel_vs_pandas(
                                self, codes, vals, ng, "sum",
                                skipna=skipna, min_count=mc, f_order=f_order, label=f"2d_{ncols}x{n}",
                            )
                        _check_kernel_vs_pandas(
                            self, codes, vals, ng, "mean",
                            skipna=skipna, f_order=f_order, label=f"2d_{ncols}x{n}",
                        )

    def test_large_2m_and_wide_bucket_paths(self):
        rng = np.random.default_rng(20261208)
        n = 2_000_000
        for dtype in (np.float64, np.float32):
            finfo = np.finfo(dtype)
            vals = (rng.standard_normal(n) * 1e6).astype(dtype)
            vals[::10_007] = np.nan
            vals[::99_991] = finfo.max
            for ng in (512, 200_000):
                codes = rng.integers(-1, ng, size=n, dtype=np.int64)
                _check_kernel_vs_pandas(self, codes, vals, ng, "sum", skipna=True, min_count=0, label=f"2m_{ng}")
                _check_kernel_vs_pandas(self, codes, vals, ng, "sum", skipna=False, min_count=1, label=f"2m_{ng}")
                _check_kernel_vs_pandas(self, codes, vals, ng, "mean", skipna=True, label=f"2m_{ng}")
                _check_kernel_vs_pandas(self, codes, vals, ng, "mean", skipna=False, label=f"2m_{ng}")

        # 512-bucket path (ngroups > 2^22) with uint16 local codes
        ng_512 = (1 << 22) + 1
        codes_512 = rng.integers(-1, ng_512, size=50_000, dtype=np.int64)
        vals_512 = rng.standard_normal(50_000)
        _check_kernel_vs_pandas(self, codes_512, vals_512, ng_512, "sum", min_count=0, label="b512_u16")
        _check_kernel_vs_pandas(self, codes_512, vals_512, ng_512, "mean", label="b512_u16")

        # uint32 local-code path (bucket_span = 131_072 > 65_536 at ngroups = 2^25 + 1)
        ng_u32 = (1 << 25) + 1
        codes_u32 = np.array([0, 65535, 65536, 131071, 131072, ng_u32 - 1, -1, 0, ng_u32 - 1], dtype=np.int64)
        vals_u32 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 99.0, 1e-16, -8.0], dtype=np.float64)
        out_u32 = np.empty(ng_u32, dtype=np.float64)
        st = _KAHAN_FN(
            codes_u32.ctypes.data, 8, vals_u32.ctypes.data, out_u32.ctypes.data,
            len(codes_u32), ng_u32, 1, 0, 1, 0, 0, 0, 1, 0,
        )
        self.assertEqual(st, _ffi.OK)
        self.assertEqual(out_u32[0], 1.0)
        self.assertEqual(out_u32[65535], 2.0)
        self.assertEqual(out_u32[65536], 3.0)
        self.assertEqual(out_u32[131071], 4.0)
        self.assertEqual(out_u32[131072], 5.0)
        self.assertEqual(out_u32[ng_u32 - 1], 0.0)
        self.assertEqual(out_u32[1024], 0.0)

    def test_validation_rejects_bad_inputs(self):
        c_ok = np.array([0, 1], dtype=np.int64)
        c_oob = np.array([0, 5], dtype=np.int64)
        v_ok = np.array([1.0, 2.0], dtype=np.float64)
        o_ok = np.empty(5, dtype=np.float64)
        self.assertEqual(_KAHAN_FN(c_oob.ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 2, 5, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.EINVAL)
        self.assertEqual(_KAHAN_FN(np.array([1], dtype=np.int64).ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.EINVAL)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, v_ok.ctypes.data, 2, 2, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.EINVAL)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, c_ok.ctypes.data, 2, 2, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.EINVAL)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 2, v_ok.ctypes.data, o_ok.ctypes.data, 2, 2, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.EINVAL)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 2, 2, 2, 1 << 63, 1, 2, 0, 0, 1, 0), _ffi.EOVERFLOW)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 2, 2, 2, 2, 1, 1 << 63, 0, 0, 1, 0), _ffi.EOVERFLOW)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data + 1, 8, v_ok.ctypes.data, o_ok.ctypes.data, 2, 2, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.ENOTSUP)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 0, 2, 1, 0, 1, 0, 0, 0, 1, 0), _ffi.ENOTSUP)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 2, 2, 0, 2, 1, 2, 0, 0, 1, 0), _ffi.ENOTSUP)
        self.assertEqual(_KAHAN_FN(c_ok.ctypes.data, 8, v_ok.ctypes.data, o_ok.ctypes.data, 2, 2, 65, 2, 1, 2, 0, 0, 1, 0), _ffi.ENOTSUP)


@unittest.skipUnless(NATIVE, "_ma_native.pandas_groupby_kahan_exact is unavailable")
class PandasGroupbyKahanPatchTest(unittest.TestCase):
    """End-to-end verification through metal_arrow.pandas BaseGrouper._cython_operation."""

    def setUp(self):
        self._saved_min_rows = dict(_routing.config.min_rows)
        self._saved_strict = _routing.config.strict

    def tearDown(self):
        mp.uninstall()
        _routing.config.min_rows.update(self._saved_min_rows)
        _routing.config.strict = self._saved_strict

    def test_end_to_end_1key_2key_multicolumn_and_options(self):
        rng = np.random.default_rng(777)
        n = 12_000
        k1 = rng.integers(0, 400, size=n, dtype=np.int64).astype(np.float64)
        k1[::53] = np.nan  # produces codes == -1 when dropna=True
        k2 = rng.integers(0, 7, size=n, dtype=np.int64)
        a64 = rng.standard_normal(n) * 1e12
        a64[::41] = np.nan
        a64[::199] = np.inf
        a64[::397] = -np.inf
        b64 = rng.standard_normal(n)
        b64[::101] = -0.0
        a32 = rng.standard_normal(n).astype(np.float32)
        a32[::61] = np.nan
        b32 = rng.standard_normal(n).astype(np.float32)

        df = pd.DataFrame({"k1": k1, "k2": k2, "a64": a64, "b64": b64, "a32": a32, "b32": b32})
        cases = [
            ("1key_agg_f64", lambda: df.groupby("k1")["a64"].agg(["sum", "mean"])),
            ("1key_agg_f32", lambda: df.groupby("k1")["a32"].agg(["sum", "mean"])),
            ("1key_sum_mc2", lambda: df.groupby("k1")["a64"].sum(min_count=2)),
            ("1key_sum_mc999", lambda: df.groupby("k1")["a64"].sum(min_count=999)),
            ("1key_sum_noskip", lambda: df.groupby("k1")["a64"].sum(skipna=False)),
            ("1key_mean_noskip", lambda: df.groupby("k1")["a64"].mean(skipna=False)),
            ("1key_dropna_false", lambda: df.groupby("k1", dropna=False)["a64"].agg(["sum", "mean"])),
            ("2key_sum_f64", lambda: df.groupby(["k2", "k1"])["a64"].sum()),
            ("2key_mean_f32", lambda: df.groupby(["k2", "k1"])["a32"].mean()),
            ("df_2col_f64_sum", lambda: df.groupby("k1")[["a64", "b64"]].sum()),
            ("df_2col_f64_mean", lambda: df.groupby("k1")[["a64", "b64"]].mean()),
            ("df_2col_f32_sum", lambda: df.groupby("k1")[["a32", "b32"]].sum(min_count=1)),
        ]
        refs = {name: fn() for name, fn in cases}

        mp.install(min_rows=0, strict=True)
        if "numpy_groupby_agg" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no groupby hook for this pandas version")

        for name, fn in cases:
            with self.subTest(case=name):
                mp.reset_stats()
                got = fn()
                ref = refs[name]
                self.assertGreater(_native_agg_calls(), 0, f"{name} did not route natively")
                if isinstance(ref, pd.DataFrame):
                    pd.testing.assert_frame_equal(got, ref, check_exact=True)
                    for col in ref.columns:
                        _assert_bits_equal(self, got[col].to_numpy(), ref[col].to_numpy(), msg=f"{name}.{col}")
                else:
                    pd.testing.assert_series_equal(got, ref, check_exact=True)
                    _assert_bits_equal(self, got.to_numpy(), ref.to_numpy(), msg=name)

    def test_f_contiguous_2d_and_fallbacks(self):
        rng = np.random.default_rng(314)
        n = 4096
        df = pd.DataFrame({"k": rng.integers(0, 300, size=n, dtype=np.int64), "v": rng.standard_normal(n)})
        grouper = df.groupby("k")._grouper
        vals_f = np.asfortranarray(rng.standard_normal((3, n)))
        vals_be = vals_f[0].astype(">f8")
        vals_strided = np.ascontiguousarray(rng.standard_normal(2 * n))[::2]

        vals_c0 = np.ascontiguousarray(vals_f[0])
        vals_f16 = vals_c0.astype(np.float16)
        nullable_s = pd.Series(vals_c0, dtype="Float64")
        nullable_s.iloc[::7] = pd.NA

        ref_f_sum = grouper._cython_operation("aggregate", vals_f, "sum", axis=1, min_count=0, skipna=True)
        ref_f_mean = grouper._cython_operation("aggregate", vals_f, "mean", axis=1, min_count=-1, skipna=False)
        ref_strided = grouper._cython_operation("aggregate", vals_strided, "sum", axis=0, min_count=0, skipna=True)
        ref_f16 = grouper._cython_operation("aggregate", vals_f16, "sum", axis=0, min_count=0, skipna=True)
        ref_nullable = nullable_s.groupby(df["k"]).sum()

        mp.install(min_rows=0, strict=True)
        if "numpy_groupby_agg" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no groupby hook for this pandas version")

        mp.reset_stats()
        got_f_sum = grouper._cython_operation("aggregate", vals_f, "sum", axis=1, min_count=0, skipna=True)
        got_f_mean = grouper._cython_operation("aggregate", vals_f, "mean", axis=1, min_count=-1, skipna=False)
        self.assertEqual(_native_agg_calls(), 2)
        _assert_bits_equal(self, got_f_sum, ref_f_sum, msg="f_sum")
        _assert_bits_equal(self, got_f_mean, ref_f_mean, msg="f_mean")

        # Unsupported cases stay on stock pandas cleanly
        mp.reset_stats()
        with self.assertRaises(ValueError):
            grouper._cython_operation("aggregate", vals_be, "sum", axis=0, min_count=0, skipna=True)
        _assert_bits_equal(self, grouper._cython_operation("aggregate", vals_strided, "sum", axis=0, min_count=0, skipna=True), ref_strided, msg="strided")
        np.testing.assert_array_equal(grouper._cython_operation("aggregate", vals_f16, "sum", axis=0, min_count=0, skipna=True), ref_f16)
        pd.testing.assert_series_equal(nullable_s.groupby(df["k"]).sum(), ref_nullable, check_exact=True)
        with self.assertRaises(AssertionError):
            grouper._cython_operation("aggregate", vals_c0, "sum", axis=0, min_count=0, skipna=True, initial=5)
        with self.assertRaises(AssertionError):
            grouper._cython_operation("aggregate", vals_c0, "mean", axis=0, min_count=1, skipna=True)
        self.assertEqual(_native_agg_calls(), 0)

    def test_default_threshold_gating(self):
        rng = np.random.default_rng(271)
        mp.install(min_rows=_routing.DEFAULT_MIN_ROWS, strict=True)
        if "numpy_groupby_agg" not in mp.status()["accelerator_hooks"]:
            self.skipTest("no groupby hook for this pandas version")

        # Small row count stays on stock pandas
        small = pd.DataFrame({"k": rng.integers(0, 512, size=10_000, dtype=np.int64), "v": rng.standard_normal(10_000)})
        mp.reset_stats()
        small.groupby("k")["v"].sum()
        self.assertEqual(_native_agg_calls(), 0)

        # Few groups (< 256) at large row count stays on stock pandas
        few_g = pd.DataFrame({"k": rng.integers(0, 16, size=600_000, dtype=np.int64), "v": rng.standard_normal(600_000)})
        mp.reset_stats()
        few_g.groupby("k")["v"].sum()
        self.assertEqual(_native_agg_calls(), 0)

        # Large row count + >= 256 groups routes natively
        many_g = pd.DataFrame({"k": rng.integers(0, 512, size=600_000, dtype=np.int64), "v": rng.standard_normal(600_000)})
        mp.reset_stats()
        got = many_g.groupby("k")["v"].sum()
        self.assertEqual(_native_agg_calls(), 1)
        with mp.disabled():
            ref = many_g.groupby("k")["v"].sum()
        _assert_bits_equal(self, got.to_numpy(), ref.to_numpy(), msg="default_gate")


if __name__ == "__main__":
    unittest.main()
