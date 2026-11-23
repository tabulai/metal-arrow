"""End-to-end conformance of the Polars star query on sparse, nullable inputs."""

from collections import defaultdict
from importlib.util import find_spec
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import polars as mp
    from metal_arrow._context import get_context
    from test_engine import star


LOW = -(1 << 63)
HIGH = (1 << 63) - 1


def sparse_frames():
    def chunked(name, values, cut):
        # Each chunk has a nonzero slice offset. Key and value chunks end at
        # different rows; nullable buffers need independent offsets as well.
        parts = [pl.Series(name, [77, *part], dtype=pl.Int64).slice(1)
                 for part in (values[:cut], values[cut:])]
        return pl.concat(parts, rechunk=False)

    fact = pl.DataFrame([
        chunked("customer_id", [LOW, HIGH, 1 << 44, -778, None, 41, -999, LOW, HIGH,
                                1 << 44, -778, None], 5),
        chunked("amount", [HIGH, HIGH, 1, 2, 5, 3, LOW + 1, None, LOW, 2, -4, 0], 8),
        pl.Series("label", ["unused payload"] * 12),
    ])
    dim = pl.DataFrame([
        chunked("customer_id", [LOW, 41, None, HIGH, None, -778, 1 << 44], 2),
        chunked("region_id", [-203, None, 83, 5, 84, 5, -203], 5),
        pl.Series("unused", [True] * 7),
    ])
    return fact, dim


def expected_totals(fact, dim, threshold):
    """Python multimap left join, exact integer sums, signed 64-bit output."""
    matches = defaultdict(list)
    for key, region in dim.select("customer_id", "region_id").iter_rows():
        if key is not None:
            matches[key].append(region)

    totals = {}
    for key, amount in fact.select("customer_id", "amount").iter_rows():
        if amount is None or amount <= threshold:
            continue
        for region in matches.get(key, (None,)):
            count, total = totals.get(region, (0, 0))
            totals[region] = count + 1, total + amount

    rows = []
    for region in sorted(totals, key=lambda key: (key is None, key)):
        count, total = totals[region]
        rows.append((region, count, count, (total - LOW) % (1 << 64) + LOW))
    schema = {"region_id": pl.Int64, "rows": pl.get_index_type(),
              "valid": pl.get_index_type(), "revenue": pl.Int64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def native_cpu_stages(fact, dim, *, on, amount, region, threshold):
    """CPU-only test substitute for the fused operation, using real native ops."""
    selected = mp.filter_where(fact.select(on, amount), amount, ">", threshold, execution="cpu")
    joined = mp.join(selected, dim.select(on, region), on=on, how="left",
                     uniqueness="build_unique", execution="cpu")
    totals = mp.group_aggregate(joined, region, rows=("*", "count_all"), valid=(amount, "count_valid"),
                                revenue=(amount, "sum"), overflow="wrap", drop_null_keys=False,
                                execution="cpu")
    return totals.cast({"rows": pl.get_index_type(), "valid": pl.get_index_type()})


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.44.2",
                     "requires the engine-qualified Polars version")
class StarQualificationTests(unittest.TestCase):
    def setUp(self):
        self.engine = mp.MetalEngine()

    def _check_fixture(self, collect):
        fact, dim = sparse_frames()
        self.assertEqual(fact["customer_id"].chunk_lengths(), [5, 7])
        self.assertEqual(fact["amount"].chunk_lengths(), [8, 4])
        for threshold in (LOW, -1, 0, HIGH - 1):
            with self.subTest(threshold=threshold):
                query = star(fact, dim, predicate=pl.col("amount") > threshold)
                expected = expected_totals(fact, dim, threshold)
                if threshold == LOW:
                    self.assertEqual(expected.rows(), [(-203, 3, 3, LOW + 2),
                                                       (5, 3, 3, HIGH - 2),
                                                       (None, 4, 4, LOW + 9)])
                assert_frame_equal(query.collect(), expected, check_exact=True)
                assert_frame_equal(collect(query), expected, check_exact=True)

    def _require_context(self, *, metal=False):
        try:
            context = get_context()
        except OSError as error:
            self.skipTest(f"native library unavailable: {error}")
        if metal and not context.metal:
            self.skipTest("physical Metal execution unavailable")
        return context

    def test_cpu_stand_in_exercises_admitted_plans(self):
        context = self._require_context()
        with patch.object(mp, "fused_star_agg", side_effect=native_cpu_stages) as stages:
            def through_engine(query):
                previous = stages.call_count
                before = context.counters()["gpu_dispatches"]
                with pl.Config():
                    pl.Config.set_engine_affinity(self.engine)
                    result = query.collect()
                self.assertEqual(stages.call_count, previous + 1)
                # This label verifies admission only: the substituted operator
                # ran on CPU, as the unchanged dispatch counter confirms.
                self.assertEqual(self.engine.last_execution["backend"], "metal")
                self.assertEqual(context.counters()["gpu_dispatches"], before)
                return result

            self._check_fixture(through_engine)

    def test_physical_dispatch_on_sparse_nullable_chunked_inputs(self):
        context = self._require_context(metal=True)

        def through_engine(query):
            before = context.counters()["gpu_dispatches"]
            with pl.Config():
                pl.Config.set_engine_affinity(self.engine)
                result = query.collect()
            self.assertEqual(self.engine.last_execution["backend"], "metal", self.engine.last_execution)
            self.assertGreater(context.counters()["gpu_dispatches"], before)
            return result

        self._check_fixture(through_engine)

    def test_duplicate_dimension_retains_multiplicity_and_validation_error(self):
        self._require_context()
        fact, dim = sparse_frames()
        # One duplicate matches multiple facts; the other has no fact rows.
        extra = pl.DataFrame({"customer_id": [LOW, 800, 800], "region_id": [87, None, 9],
                              "unused": [False] * 3})
        dim = pl.concat([dim, extra])
        threshold = -1
        expected = expected_totals(fact, dim, threshold)
        self.assertEqual(expected.filter(pl.col("region_id") == 87)["revenue"].item(), HIGH)
        with patch.object(mp, "fused_star_agg", side_effect=native_cpu_stages) as stages:
            query = star(fact, dim, predicate=pl.col("amount") > threshold)
            assert_frame_equal(query.collect(), expected, check_exact=True)
            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
            stages.assert_called_once()
            self.assertEqual(self.engine.last_execution["backend"], "polars")
            for validate in ("m:1", "1:1"):
                checked = star(fact, dim, predicate=pl.col("amount") > threshold, validate=validate)
                with self.subTest(validate=validate):
                    with self.assertRaises(pl.exceptions.ComputeError) as stock:
                        checked.collect()
                    with self.assertRaises(pl.exceptions.ComputeError) as actual:
                        checked.collect(engine=self.engine)
                    self.assertEqual(str(actual.exception), str(stock.exception))

    def test_seeded_cardinality_matrix_with_native_cpu_stand_in(self):
        self._require_context()
        rng = Random(20261123)
        for seed_case in range(64):
            keys = rng.sample(range(-240, 241), rng.randrange(11)) + [LOW, HIGH, None, None]
            if seed_case % 2:
                keys.append(HIGH)
            regions = rng.choices([LOW, -17, 0, None, 1, 77, HIGH], k=len(keys))
            dim = pl.DataFrame({"customer_id": keys, "region_id": regions},
                               schema={"customer_id": pl.Int64, "region_id": pl.Int64})
            size = rng.randrange(65)
            probes = rng.choices([*keys, 143221, None], k=size)
            amounts = rng.choices([LOW, HIGH, None, 0, -2, 3, 17], k=size)
            fact = pl.DataFrame({"customer_id": probes, "amount": amounts},
                                schema={"customer_id": pl.Int64, "amount": pl.Int64})
            threshold = (LOW, -1, 0, HIGH - 1)[seed_case % 4]
            expected = expected_totals(fact, dim, threshold)
            selected_keys = [key for key, amount in zip(probes, amounts)
                             if key is not None and amount is not None and amount > threshold]
            left_unique = len(set(selected_keys)) == len(selected_keys)
            build_keys = [key for key in keys if key is not None]
            right_unique = len(set(build_keys)) == len(build_keys)
            for validate in ("m:m", "m:1", "1:m", "1:1"):
                with self.subTest(case=seed_case, validation=validate):
                    query = star(fact, dim, predicate=pl.col("amount") > threshold, validate=validate)
                    valid = ((validate[0] == "m" or left_unique)
                             and (validate[-1] == "m" or right_unique))
                    with patch.object(mp, "fused_star_agg", side_effect=native_cpu_stages) as stages:
                        if valid:
                            assert_frame_equal(query.collect(), expected, check_exact=True)
                            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
                            route = "metal" if right_unique else "polars"
                            self.assertEqual(self.engine.last_execution["backend"], route)
                        else:
                            with self.assertRaises(pl.exceptions.ComputeError) as stock:
                                query.collect()
                            with self.assertRaises(pl.exceptions.ComputeError) as actual:
                                query.collect(engine=self.engine)
                            self.assertEqual(str(actual.exception), str(stock.exception))
                        stages.assert_called_once()

    def test_recollect_same_plan_after_mutating_source_keys_and_values(self):
        self._require_context()
        keys = np.array([1, 2, 1, 8], dtype=np.int64)
        amounts = np.array([4, 7, 5, -1], dtype=np.int64)
        region = np.array([31, 25], dtype=np.int64)
        fact = pl.DataFrame({"customer_id": keys, "amount": amounts})
        dim = pl.DataFrame({"customer_id": [1, 2], "region_id": region})
        query = star(fact, dim)
        # Also exercise ordinary unpatched execution (including stock fallback
        # on CPU-only systems) with the very same LazyFrame object.
        first = query.collect(engine=self.engine)
        self.assertEqual(first.rows(), [(25, 1, 1, 7), (31, 2, 2, 9)])
        with patch.object(mp, "fused_star_agg", side_effect=native_cpu_stages) as stages:
            previous = query.collect(engine=self.engine)
            keys[0], amounts[1], region[0] = 7, -3, 60
            expected = expected_totals(fact, dim, 0)
            self.assertEqual(expected.rows(), [(60, 1, 1, 5), (None, 1, 1, 4)])
            assert_frame_equal(query.collect(), expected, check_exact=True)
            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
            self.assertEqual(stages.call_count, 2)
        assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
        assert_frame_equal(previous, first, check_exact=True)

    def test_computed_or_filtered_aggregate_and_additional_sort_key_delegate(self):
        fact, dim = sparse_frames()
        amount = pl.col("amount")
        queries = [star(fact, dim, total=(amount // 2).sum()),
                   star(fact, dim, total=amount.filter(pl.col("customer_id").is_not_null()).sum()),
                   star(fact, dim).sort(["region_id", "revenue"], nulls_last=True)]
        with patch.object(mp, "fused_star_agg", side_effect=AssertionError("unexpected native call")) as kernel:
            for query in queries:
                with self.subTest(plan=query.explain()):
                    assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                    self.assertEqual(self.engine.last_execution["backend"], "polars")
            kernel.assert_not_called()
