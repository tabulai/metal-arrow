"""Mixed object keys must keep pandas' ordering and error behavior during multi-key sorting."""
import unittest

import pandas as pd

import metal_arrow.pandas as mp


class MixedSortTest(unittest.TestCase):
    def setUp(self):
        previous = mp.status()["min_rows"]
        self.addCleanup(mp.configure, min_rows=previous)
        self.addCleanup(mp.uninstall)
        # A nonzero threshold exercises the distinctness check used by ordinary installs.
        mp.enable(min_rows={"numpy_lexsort": 1})

    def test_mixed_numbers_strings_and_missing_keys(self):
        frame = pd.DataFrame({
            "mixed": pd.Series([3, "a", None, 3, "b", 1, "a", 1], dtype=object),
            "group": [0, 1, 1, 0, 0, 1, 0, 0],
        })
        for keys in (["mixed", "group"], ["group", "mixed"]):
            for na_position in ("first", "last"):
                with self.subTest(keys=keys, na_position=na_position):
                    options = dict(ascending=[True, False], na_position=na_position)
                    with mp.disabled():
                        expected = frame.sort_values(keys, **options)
                    mp.reset_stats()
                    pd.testing.assert_frame_equal(frame.sort_values(keys, **options), expected)
                    self.assertEqual(mp.status()["fallback_reasons"]["numpy_lexsort: type object"], 1)

    def test_unhashable_mixed_key_preserves_pandas_error(self):
        frame = pd.DataFrame({"mixed": pd.Series([1, "x", {}], dtype=object), "group": [0, 0, 0]})
        with mp.disabled(), self.assertRaises(TypeError) as stock:
            frame.sort_values(["mixed", "group"])
        with self.assertRaises(TypeError) as actual:
            frame.sort_values(["mixed", "group"])
        self.assertEqual(str(actual.exception), str(stock.exception))
