"""End-to-end checks for the star query over multiple Parquet files."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import polars as mp
    from metal_arrow._context import get_context


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.44.2", "requires engine-qualified Polars")
class ParquetStarQualification(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        # Every fact file has one complete row group with amounts <= 0.
        # Later groups contain matches, unmatched keys, nulls and unused payloads.
        for part, (keys, amounts) in enumerate((
            ([1, 1, 1, None, 2, 3], [-7, 0, 10, 5, None, 4]),
            ([2, 999, 2, 4, 999, 1], [-8, 0, 7, 11, 6, 3]),
        )):
            self.write_part("fact", part, {"customer_id": keys, "amount": amounts,
                                          "memo": ["unused"] * 6, "rate": [1.75] * 6})
        for part, (keys, regions) in enumerate((
            ([1, 3, 77, 36], [10, 20, -7, 14]),
            ([2, 4, None, 88], [10, None, 99, -2]),
        )):
            self.write_part("dim", part, {"customer_id": keys, "region_id": regions,
                                         "name": ["unused"] * 4, "active": [True] * 4})
        self.engine = mp.MetalEngine()

    def write_part(self, table, part, columns):
        path = self.root / f"{table}-{part}.parquet"
        pq.write_table(pa.table(columns), path, row_group_size=2, write_statistics=True)
        metadata = pq.read_metadata(path)
        self.assertEqual(metadata.num_row_groups, 3 if table == "fact" else 2)
        if table == "fact":
            self.assertLessEqual(metadata.row_group(0).column(1).statistics.max, 0)

    def scan(self, table):
        return pl.scan_parquet(self.root / f"{table}-*.parquet")

    @staticmethod
    def star(fact, dim, *, inclusive=False):
        amount = pl.col("amount")
        return (fact.filter(amount >= 0 if inclusive else amount > 0)
                .join(dim, on="customer_id", how="left")
                .group_by("region_id")
                .agg(pl.len().alias("rows"), amount.count().alias("valid"), amount.sum().alias("revenue"))
                .sort("region_id", nulls_last=True))

    @staticmethod
    def expected(inclusive=False):
        # Adding zero-valued rows contributes one each to region 10 and null.
        counts = [4, 1, 4] if inclusive else [3, 1, 3]
        return pl.DataFrame({"region_id": [10, 20, None], "rows": counts, "valid": counts,
                             "revenue": [20, 4, 22]},
                            schema={"region_id": pl.Int64, "rows": pl.get_index_type(),
                                    "valid": pl.get_index_type(), "revenue": pl.Int64})

    def test_lazy_multi_file_scans_keep_stock_projection_predicate_and_results(self):
        for inclusive in (False, True):
            with self.subTest(inclusive=inclusive):
                query = self.star(self.scan("fact"), self.scan("dim"), inclusive=inclusive)
                # Inspect stock's pinned optimized plan for pushdown, then execute the
                # same query under affinity. Routing decisions never parse this text.
                plan = query.explain()
                self.assertEqual(plan.count("PROJECT 2/4 COLUMNS"), 2, plan)
                self.assertIn("SELECTION:", plan)
                expected = self.expected(inclusive)
                assert_frame_equal(query.collect(), expected, check_exact=True)
                with pl.Config(), patch.object(mp, "fused_star_agg") as kernel:
                    pl.Config.set_engine_affinity(self.engine)
                    assert_frame_equal(query.collect(), expected, check_exact=True)
                kernel.assert_not_called()
                self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_projected_parquet_frames_reach_the_real_fused_entry_point(self):
        # Explicitly materializing the two projections makes this an in-memory
        # query. Always call the real kernel; verify physical dispatch when available.
        fact = self.scan("fact").select("customer_id", "amount").collect().lazy()
        dim = self.scan("dim").select("customer_id", "region_id").collect().lazy()
        query = self.star(fact, dim)
        expected = self.expected()
        assert_frame_equal(query.collect(), expected, check_exact=True)
        try:
            context = get_context()
        except OSError:
            context = None
        has_metal = context is not None and context.metal
        if has_metal:
            before = context.counters()["gpu_dispatches"]
        with patch.object(mp, "fused_star_agg", wraps=mp.fused_star_agg) as kernel:
            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
        kernel.assert_called_once()
        self.assertEqual(self.engine.last_execution["backend"], "metal" if has_metal else "polars")
        if has_metal:
            self.assertGreater(context.counters()["gpu_dispatches"], before)


if __name__ == "__main__":
    unittest.main()
