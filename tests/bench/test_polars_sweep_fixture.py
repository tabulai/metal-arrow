from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("polars"), "requires optional Polars dependency")
class SweepFixtureTests(unittest.TestCase):
    def test_seeded_pairs_have_separate_storage_and_reproducible_oracles(self):
        from bench.polars_relational import fixture, queries

        rows, seed = 4103, 20261106
        first = fixture.make_sweep_frames(rows, seed)
        repeat = fixture.make_sweep_frames(rows, seed)
        fresh = fixture.make_sweep_frames(rows, seed + 1)
        fixture.assert_disjoint_inputs(first, repeat, fresh)
        with self.assertRaisesRegex(AssertionError, "share input bytes"):
            fixture.assert_disjoint_inputs(first, (fresh[0], first[1]))

        summary = fixture.build_sweep_oracle(rows, *first).summary()
        self.assertEqual(summary, fixture.build_sweep_oracle(rows, *repeat).summary())
        oracle = fixture.build_sweep_oracle(rows, *fresh)
        for role, hashes in summary["input_sha256"].items():
            for name, digest in hashes.items():
                self.assertNotEqual(digest, oracle.metadata["input_sha256"][role][name])
        for query in ("revenue", "orders_revenue"):
            actual = queries.lazy_query(*fresh, query).collect()
            self.assertEqual(oracle.verify(query, actual)["output_sha256"], oracle.summary()["output_sha256"][query])
            with self.assertRaisesRegex(AssertionError, "ordered rows"):
                oracle.verify(query, actual.reverse())

    def test_binding_seed_matches_frozen_p2_smoke(self):
        from bench.polars_relational import fixture

        frames = fixture.make_sweep_frames(257, 20261106)
        original = fixture.build_oracle("smoke", *frames).summary()
        sweep = fixture.build_sweep_oracle(257, *frames).summary()
        self.assertEqual(original["input_sha256"], sweep["input_sha256"])
        self.assertEqual(original["output_sha256"], sweep["output_sha256"])
