"""Verify route reporting without a GPU or the external TPC-H dataset."""

from contextlib import nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pyarrow as pa

from bench.tpch import metal_common, metal_q01_06
import metal_arrow as ma
from metal_arrow import _ffi, _tpch_fused


class QueryRouteTests(unittest.TestCase):
    def test_empty_result_is_a_fused_success(self):
        empty = pa.table({"o_orderpriority": [], "order_count": []})
        with patch.object(_tpch_fused, "try_tpch_q04", return_value=empty):
            self.assertIs(metal_q01_06.q04(None, fused=True), empty)
        self.assertEqual(metal_common.take_route(4), "fused")
        with self.assertRaisesRegex(RuntimeError, "did not attempt"):
            metal_common.take_route(4)

    def test_q1_without_any_line(self):
        names = ("code", "sum_qty", "sum_base_price", "sum_disc_price", "sum_charge", "sum_discount", "count_order")
        empty = ma.table(pa.table({name: pa.array([], pa.int64()) for name in names}))
        with patch.object(_tpch_fused, "try_tpch_q01", return_value=empty):
            table = metal_q01_06.q01(None, fused=True)
        self.assertEqual((metal_common.take_route(1), len(table)), ("fused", 0))
        self.assertEqual([table.schema.field(i).type for i in range(2)], [pa.string()] * 2)

    def test_missing_symbol_and_unsupported_input_use_older_reduction(self):
        context = SimpleNamespace(metal=True, lib=object(), borrow=nullcontext)
        declined = SimpleNamespace(metal_arrow_tpch_q06=Mock(return_value=_ffi.ENOTSUP))
        for plugin, expected in (
            (SimpleNamespace(), "fallback_missing_symbol"),
            (declined, "fallback_unsupported"),
        ):
            with (
                self.subTest(expected=expected),
                patch.object(_tpch_fused, "get_context", return_value=context),
                patch.object(_tpch_fused, "_plugin", return_value=plugin),
                patch.object(metal_common.ma, "get_context", return_value=context),
                patch.object(metal_common.mp, "_plugin", return_value=plugin),
                patch.object(metal_q01_06, "read"),
                patch.object(metal_q01_06, "try_discount_total", return_value=pa.table({"revenue": [0]})) as legacy,
            ):
                metal_q01_06.q06(".", fused=True)
                legacy.assert_called_once()
                self.assertEqual(metal_common.take_route(6), expected)
        declined.metal_arrow_tpch_q06.assert_called_once()


@unittest.skipUnless(find_spec("matplotlib"), "requires Matplotlib")
class SummaryTests(unittest.TestCase):
    def test_only_fused_plans_may_leave_out_the_gpu(self):
        from bench.tpch.summarize import read_results

        def write(folder, engine, dispatches=1, routes=("fused",) * 3):
            query = {"rows": 1, "ms": [1.0, 3.0, 2.0], "median_ms": 2.0}
            if engine != "duckdb":
                inputs = dict.fromkeys(("parquet", "conversion", "import", "scan"), 0.0)
                query |= {"gpu_dispatches": [1, 1, dispatches], "native_scans": [0] * 3, "fallback_scans": [0] * 3,
                          "input_ms": [inputs] * 3, "routes": routes}
            (folder / f"{engine}.json").write_text(json.dumps({
                "engine": engine, "dataset": {"scale": 1}, "version": "1", "threads": 1, "repeats": 3,
                "queries": {n: query for n in range(1, 23)}, "total_ms": 44.0}))

        with tempfile.TemporaryDirectory() as tmp:
            rounds = [Path(tmp, "sf1", name) for name in ("", "round2", "round3")]
            for folder in rounds:
                folder.mkdir()
                write(folder, "duckdb")
                write(folder, "metal_optimized")
            for folder in (rounds[0], rounds[2]):
                for dispatches, middle, valid in ((0, "fused", True), (1, "fallback_unsupported", True),
                                                  (0, "fallback_unsupported", False)):
                    with self.subTest(folder=folder.name, dispatches=dispatches, middle=middle):
                        write(folder, "metal_optimized", dispatches, ("fused", middle, "fused"))
                        rows = read_results(Path(tmp), 1, ["duckdb", "metal_optimized"])
                        if valid:
                            self.assertEqual(len(list(rows)), 22)
                        else:
                            self.assertRaisesRegex(ValueError, "No GPU dispatch", list, rows)
                write(folder, "metal_optimized")
