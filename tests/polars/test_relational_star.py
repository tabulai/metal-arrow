"""Stock query and oracle checks. These tests run without a Metal library."""

from importlib.util import find_spec
import unittest

if find_spec("polars"):
    import polars as pl

    from bench.polars_relational.fixture import build_oracle, make_frames
    from bench.polars_relational.queries import WORKLOADS, aggregate_star, eager_phases, run_stock


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class RelationalStarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fact, cls.dim = make_frames("smoke")
        cls.oracle = build_oracle("smoke", cls.fact, cls.dim)

    def test_eager_and_lazy_against_oracle(self):
        for workload in WORKLOADS:
            for mode in ("eager", "lazy"):
                with self.subTest(workload=workload, mode=mode):
                    result = run_stock(self.fact, self.dim, workload, mode)
                    self.oracle.verify(workload, result)

    def test_phase_replay_verifies_the_same_results(self):
        for workload in WORKLOADS:
            with self.subTest(workload=workload):
                result, timings = eager_phases(self.fact, self.dim, workload)
                self.oracle.verify(workload, result)
                self.assertIn("filter", timings)
                self.assertIn("left_join", timings)
                self.assertTrue(all(time >= 0 for time in timings.values()))

    def test_oracle_rejects_missing_null_group_wrong_dtype_and_order(self):
        star = run_stock(self.fact, self.dim, "star", "eager")
        invalid = [
            ("star", star.filter(pl.col("region_id").is_not_null())),
            ("star", star.with_columns(pl.col("rows").cast(pl.Int64))),
            ("drop_null", run_stock(self.fact, self.dim, "drop_null", "eager").reverse()),
            ("enriched", run_stock(self.fact, self.dim, "enriched", "eager").reverse()),
        ]
        for workload, wrong in invalid:
            with self.subTest(workload=workload, schema=wrong.schema):
                with self.assertRaises(AssertionError):
                    self.oracle.verify(workload, wrong)

    def test_nullable_measure_in_surviving_rows(self):
        # The canonical predicate drops null amounts. Here selection is independent
        # of the measure to exercise valid-count, all-null sum and null group.
        frame = pl.DataFrame({
            "region_id": [9, 9, 3, None, None, 9],
            "amount": [None, 4, None, 8, None, 99],
            "selected": [True, True, True, True, True, False],
        })
        for source in (frame, frame.lazy()):
            with self.subTest(mode=type(source).__name__):
                out = aggregate_star(source.filter(pl.col("selected"))).sort("region_id", nulls_last=True)
                if isinstance(out, pl.LazyFrame):
                    out = out.collect()
                self.assertEqual(out.columns, ["region_id", "rows", "valid", "revenue"])
                self.assertEqual(out.dtypes, [pl.Int64, pl.UInt32, pl.UInt32, pl.Int64])
                self.assertEqual(out.rows(), [(3, 1, 0, 0), (9, 2, 1, 4), (None, 2, 1, 8)])


if __name__ == "__main__":
    unittest.main()
