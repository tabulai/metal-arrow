"""Arrow-backed pandas take routes by the number of positions requested."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import metal_arrow.pandas as mp
from metal_arrow._context import get_context


class ArrowTakeThresholdTest(unittest.TestCase):
    def setUp(self):
        previous = mp.status()["min_rows"]["take"]
        self.addCleanup(mp.configure, min_rows={"take": previous})
        self.addCleanup(mp.disable)
        mp.enable(min_rows={"take": 8})
        if not mp.status()["installed"]:
            self.skipTest("Arrow hooks unavailable on this pandas version")
        self.series = pd.Series([0, pd.NA, 2, 3] * 8, dtype="int64[pyarrow]", name="v")

    def test_sparse_take_delegates_before_import(self):
        positions = [1, -1, 1]
        with mp.disabled():
            expected = self.series.iloc[positions]
        mp.reset_stats()
        result = self.series.iloc[positions]
        status = mp.status()
        pd.testing.assert_series_equal(result, expected, check_exact=True)
        self.assertEqual(status["fallback_reasons"].get("take: below threshold"), 1)
        self.assertEqual(status["calls"]["take"].get("native", 0), 0)
        self.assertEqual(status["residency"]["unregistered_imports"], 0)

    def test_threshold_boundary_and_explicit_zero_still_route(self):
        try:
            get_context()
        except OSError as error:
            self.skipTest(str(error))
        # The first request exceeds its source length through repeated positions.
        for threshold, positions in ((8, [2, 0, 1, 2] * 2), (0, [1])):
            with self.subTest(threshold=threshold):
                mp.configure(min_rows={"take": threshold})
                series = self.series.iloc[:3]
                with mp.disabled():
                    expected = series.iloc[positions]
                mp.reset_stats()
                result = series.iloc[positions]
                self.assertEqual(mp.status()["calls"]["take"].get("native", 0), 1)
                pd.testing.assert_series_equal(result, expected, check_exact=True)
