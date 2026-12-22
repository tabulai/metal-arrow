"""Verify route reporting without a GPU or the external TPC-H dataset."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pyarrow as pa

from bench.tpch import metal_common, metal_q01_06
from metal_arrow import _ffi, _tpch_fused


class QueryRouteTests(unittest.TestCase):
    def test_empty_result_is_a_fused_success(self):
        empty = pa.table({"o_orderpriority": [], "order_count": []})
        with patch.object(_tpch_fused, "try_tpch_q04", return_value=empty):
            self.assertIs(metal_q01_06.q04(None, fused=True), empty)
        self.assertEqual(metal_common.take_route(4), "fused")
        with self.assertRaisesRegex(RuntimeError, "did not attempt"):
            metal_common.take_route(4)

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
