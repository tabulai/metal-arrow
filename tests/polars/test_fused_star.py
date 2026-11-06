"""Differential tests for the explicit fused Metal star query."""

from importlib.util import find_spec
from inspect import signature
from random import Random
import unittest
from unittest.mock import Mock, patch

import numpy as np

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal
    import pyarrow as pa

    from metal_arrow import NativeError, _ffi, _residency, polars as mp
    from metal_arrow._context import get_context

    _LEFT_ORDER = {"maintain_order": "left"} if "maintain_order" in signature(pl.DataFrame.join).parameters else {}


def frames(keys, amounts, build, regions):
    def series(name, data):
        return pl.Series(name, data, dtype=pl.Int64)
    return (pl.DataFrame([series("customer_id", keys), series("amount", amounts)]),
            pl.DataFrame([series("customer_id", build), series("region_id", regions)]))


def stock(fact, dim, *, on="customer_id", amount="amount", region="region_id", threshold=0):
    # Name each source by role, even when the caller has overlapping names.
    left = fact.select(pl.col(on).alias("k"), pl.col(amount).alias("v"))
    right = dim.select(pl.col(on).alias("k"), pl.col(region).alias("r"))
    return (left.filter(pl.col("v") > int(threshold)).join(right, on="k", how="left", **_LEFT_ORDER)
            .group_by("r", maintain_order=True)
            .agg(pl.len().alias("rows"), pl.col("v").count().alias("valid"), pl.col("v").sum().alias("revenue"))
            .rename({"r": region}))


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class FusedStarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error

    def require_metal(self):
        if not self.context.metal:
            self.skipTest("fused star requires a Metal device")

    def compare(self, fact, dim, **options):
        self.require_metal()
        result = mp.fused_star_agg(fact, dim, **options)
        assert_frame_equal(result, stock(fact, dim, **options), check_exact=True)
        return result

    def test_sliced_independent_chunks_strict_threshold_and_wrapping_sums(self):
        self.require_metal()
        lo, hi = -(1 << 63), (1 << 63) - 1

        def chunked(name, first, second):
            # Keep nonzero physical offsets on opposite sides of each boundary.
            return pl.concat([pl.Series(name, [99, *part], dtype=pl.Int64).slice(1)
                              for part in (first, second)], rechunk=False)

        fact = pl.DataFrame([chunked("customer_id", [0, 1, 2, 3, None], [1, 2, 9, 0, 3, 0]),
                             chunked("amount", [lo, hi], [lo + 1, None, -10, 1, -2, 3, 0, 4, -1])])
        dim = pl.DataFrame([chunked("customer_id", [3], [0, None, 2, 1, None]),
                            chunked("region_id", [None, 255, 88], [3, 0, 99])])
        self.assertEqual(fact["customer_id"].chunk_lengths(), [5, 6])
        self.assertEqual(dim["region_id"].chunk_lengths(), [3, 3])
        dispatches = self.context.counters()["gpu_dispatches"]
        result = self.compare(fact, dim, threshold=np.int64(lo))
        self.assertGreater(self.context.counters()["gpu_dispatches"], dispatches)
        self.assertEqual(result.rows(), [(0, 2, 2, lo), (3, 2, 2, hi), (None, 3, 3, -3), (255, 2, 2, -1)])

    def test_empty_inputs_and_no_selected_rows(self):
        self.require_metal()
        for data, threshold in [
            (([], [], [], []), 0),
            (([], [], [1, 2], [0, None]), 0),
            (([None, 0, 15], [2, -1, 7], [], []), 0),
            (([1, 2], [None, None], [None, None], [4, 99]), 0),
            (([1, 2], [0, (1 << 63) - 1], [1, 2], [0, 1]), (1 << 63) - 1),
        ]:
            with self.subTest(data=data, threshold=threshold):
                result = self.compare(*frames(*data), threshold=threshold)
                self.assertEqual(result.dtypes, [pl.Int64, pl.get_index_type(), pl.get_index_type(), pl.Int64])

    def test_duplicate_build_keys_rejected_even_without_a_probe(self):
        self.require_metal()
        for keys, amounts in [([2], [5]), ([8], [0]), ([8], [3]), ([], [])]:
            for duplicate in [2, -(1 << 63)]:
                with self.subTest(keys=keys, amounts=amounts, duplicate=duplicate):
                    fact, dim = frames(keys, amounts, [8, duplicate, None, duplicate], [0, None, 1, 7])
                    with self.assertRaises(NativeError) as error:
                        mp.fused_star_agg(fact, dim)
                    self.assertEqual(error.exception.status, _ffi.ENOTSUP)

    def test_seeded_dense_and_sparse_distributions(self):
        self.require_metal()
        lo, hi = -(1 << 63), (1 << 63) - 1
        for seed in range(8):
            with self.subTest(seed=seed):
                rng = Random(seed)
                if seed % 2:
                    build = [lo, hi, *range(-16000, 24000, 127)]
                    groups = [None, lo, hi, *range(-50000, 3000, 139)]
                else:
                    build = list(range(350))
                    groups = [None, 0, 7, 255]
                rng.shuffle(build)
                keys = rng.choices([*build, None, 40000], k=1503 + seed)
                amounts = rng.choices([None, lo, hi, -2, -1, 0, 1, 2, 3], k=len(keys))
                regions = rng.choices(groups, k=len(build)) + [-1, hi]
                fact, dim = frames(keys, amounts, [*build, None, None], regions)
                self.compare(fact, dim, threshold=[lo, 0, 1][seed % 3])

    def test_custom_names_project_only_requested_inputs(self):
        self.require_metal()
        fact, dim = frames([0, 1, 8], [10, 15, 7], [1, 0], [None, 5])
        fact = fact.rename({"customer_id": "id", "amount": "sales"}).with_columns(pl.lit("ignored").alias("area"))
        dim = dim.rename({"customer_id": "id", "region_id": "area"}).with_columns(pl.lit(True).alias("sales"))
        options = dict(on="id", amount="sales", region="area")
        expected = stock(fact, dim, **options)
        with patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as imports, \
             patch.object(pl.DataFrame, "filter", side_effect=AssertionError("materialized filter")), \
             patch.object(pl.DataFrame, "join", side_effect=AssertionError("materialized join")), \
             patch.object(pl.DataFrame, "group_by", side_effect=AssertionError("materialized group")):
            actual = mp.fused_star_agg(fact, dim, **options)
        self.assertEqual([call.args[0].to_pylist() for call in imports.call_args_list],
                         [fact["id"].to_list(), fact["sales"].to_list(), dim["id"].to_list(), dim["area"].to_list()])
        assert_frame_equal(actual, expected, check_exact=True)

    def test_input_values_and_validity_reimported_each_call(self):
        self.require_metal()
        probe = np.array([10, 20, 20], dtype=np.int64)
        amounts = np.array([2, 4, 8], dtype=np.int64)
        build = np.array([10, 20], dtype=np.int64)
        regions = np.array([7, 5], dtype=np.int64)
        bitmap = bytearray([0b01])
        region_array = pa.Array.from_buffers(pa.int64(), 2, [pa.py_buffer(bitmap), pa.py_buffer(regions)])
        fact = pl.DataFrame({"customer_id": probe, "amount": amounts})
        dim = pl.DataFrame([pl.Series("customer_id", build), pl.from_arrow(region_array).rename("region_id")])
        first = self.compare(fact, dim)
        probe[0], amounts[1], build[1], regions[1], bitmap[0] = 30, -1, 30, 50, 0b10
        self.assertEqual(dim["region_id"].to_list(), [None, 50])
        second = self.compare(fact, dim)
        self.assertEqual(second.rows(), [(50, 1, 1, 2), (None, 1, 1, 8)])
        del fact, dim, second
        self.assertEqual(first.rows(), [(7, 1, 1, 2), (None, 2, 2, 12)])

    def test_large_chunked_snapshots_and_misaligned_mutable_validity(self):
        self.require_metal()
        # Both fact columns contain a chunk above the 8 MiB copy threshold
        # and a short tail at a different boundary. Start the bitmap at bit 3.
        n = (1 << 20) + 69
        keys = pa.array(np.arange(n, dtype=np.int64) % 3)
        values = np.arange(n + 3, dtype=np.int64)
        bitmap = bytearray([0xee]) * ((len(values) + 7) // 8)
        amounts = pa.Array.from_buffers(pa.int64(), n, [pa.py_buffer(bitmap), pa.py_buffer(values)], offset=3)

        def chunked(name, array, boundary):
            parts = pa.chunked_array([array.slice(0, boundary), array.slice(boundary)])
            return pl.from_arrow(parts, rechunk=False).rename(name)

        fact = pl.DataFrame([chunked("customer_id", keys, 37), chunked("amount", amounts, n - 33)])
        dim = pl.DataFrame({"customer_id": [1, 0], "region_id": [4, 7]})
        value_bytes = (2 * n + 2 * dim.height) * 8
        bitmap_bytes = sum((length + 7) // 8 for length in fact["amount"].chunk_lengths())
        copied = _residency.stats["imported_bytes"]
        misses = _residency.stats["unregistered_imports"]
        lib = self.context.lib
        operation = "ma_column_import_for_execution" if hasattr(lib, "ma_column_import_for_execution") else "ma_column_import"
        with patch.object(lib, operation, wraps=getattr(lib, operation)) as imports:
            first = self.compare(fact, dim)
            first_rows = first.rows()
            # Swap two validity bits while preserving the source's declared
            # null count. Change values across stripes and query the same frames.
            bitmap[0] ^= 0x18
            values[:] += 5
            second = self.compare(fact, dim)
        self.assertEqual(imports.call_count, 2 * (2 + 2 + 1 + 1))
        if operation == "ma_column_import_for_execution":
            self.assertTrue(all(call.args[-2] == _ffi.GPU for call in imports.call_args_list))
        self.assertEqual(_residency.stats["unregistered_imports"] - misses, 8)
        self.assertEqual(_residency.stats["imported_bytes"] - copied, 2 * (value_bytes + bitmap_bytes))
        self.assertNotEqual(second.rows(), first_rows)
        self.assertEqual(first.rows(), first_rows)

    def test_gpu_snapshot_falls_back_with_an_older_library(self):
        # An older library has the validating serial importer only. Exercise
        # its actual copy and receipt without requiring a second build in CI.
        old_lib = Mock(spec=["ma_column_import", "ma_column_get_info"], wraps=self.context.lib)
        values = np.array([2, 5, 11], dtype=np.int64)
        with patch.object(self.context, "lib", old_lib):
            handle, copied = self.context.import_array(pa.array(values), pa.field("", pa.int64()), execution=_ffi.GPU)
        try:
            old_lib.ma_column_import.assert_called_once()
            self.assertEqual(copied, values.nbytes)
            values[:] = 0
            self.assertEqual(self.context.export_column(handle).to_pylist(), [2, 5, 11])
        finally:
            self.context.release("column", handle)

    def test_argument_and_backend_validation(self):
        fact, dim = frames([0], [1], [0], [7])
        for invalid in (True, 0.5, None):
            with self.assertRaises(TypeError):
                mp.fused_star_agg(fact, dim, threshold=invalid)
        for invalid in (-(1 << 63) - 1, 1 << 63):
            with self.assertRaises(OverflowError):
                mp.fused_star_agg(fact, dim, threshold=invalid)
        for name in ("rows", "valid", "revenue"):
            with self.assertRaises(pl.exceptions.DuplicateError):
                mp.fused_star_agg(fact, dim.rename({"region_id": name}), region=name)
        with self.assertRaises(TypeError):
            mp.fused_star_agg(fact.lazy(), dim)
        with self.assertRaises(TypeError):
            mp.fused_star_agg(fact, dim, on=["customer_id"])
        with self.assertRaises(pl.exceptions.ColumnNotFoundError):
            mp.fused_star_agg(fact, dim, amount="missing")
        for column, source in [("customer_id", "fact"), ("amount", "fact"), ("customer_id", "dim"), ("region_id", "dim")]:
            narrow = pl.col(column).cast(pl.Int32)
            with self.subTest(source=source, column=column), self.assertRaises(TypeError):
                mp.fused_star_agg(fact.with_columns(narrow) if source == "fact" else fact,
                                  dim.with_columns(narrow) if source == "dim" else dim)
        if not self.context.metal:
            with self.assertRaises(NativeError) as error:
                mp.fused_star_agg(fact, dim)
            self.assertEqual(error.exception.status, _ffi.ENOTSUP)


if __name__ == "__main__":
    unittest.main()
