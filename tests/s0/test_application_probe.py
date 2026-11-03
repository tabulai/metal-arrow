"""Integrity, independent-oracle and reporting tests for real S0 applications."""
import copy
import unittest
from unittest.mock import patch

from bench.s0 import application_probe as probe


class ApplicationFixtureTests(unittest.TestCase):
    def test_checked_in_real_fixture_is_bounded_and_connected(self):
        manifest, airports, routes, zones = probe._fixture()
        self.assertEqual((len(airports), len(routes), len(zones)), (871, 6554, 9))
        self.assertEqual(manifest["sources"][1]["upstream_commit"],
                         "3131ee237710ef4a5cfb7e37635aced213e0cfe1")
        pairs = [(row["source_airport_id"], row["destination_airport_id"]) for row in routes]
        self.assertLess(len(set(pairs)), len(pairs))  # Real parallel carrier edges survive.
        self.assertTrue(any(row["iata"] is None for row in airports))
        self.assertTrue(any(not row["name"].isascii() for row in airports))

    def test_changed_fixture_hash_fails_closed(self):
        manifest = copy.deepcopy(probe._manifest())
        manifest["files"]["airports.csv"]["sha256"] = "0" * 64
        with patch.object(probe, "_manifest", return_value=manifest):
            with self.assertRaisesRegex(AssertionError, "SHA256"):
                probe._fixture()

    def test_memory_preflight_rejects_smaller_budget(self):
        manifest = copy.deepcopy(probe._manifest())
        manifest["memory_budget"]["max_single_fixture_bytes"] = 1
        with patch.object(probe, "_manifest", return_value=manifest):
            with self.assertRaisesRegex(AssertionError, "budget"):
                probe._fixture()

    def test_python_oracles_match_frozen_outputs(self):
        manifest, airports, routes, _ = probe._fixture()
        pandas = probe._pandas_oracle(airports)
        graph = probe._graph_oracle(routes)
        self.assertEqual(len(pandas["rows"]), 633)
        self.assertEqual(len(graph["airport_ids"]), 207)
        for name, output in (("P1_REAL", pandas), ("G1_REAL", graph)):
            self.assertEqual(probe._digest(output), manifest["workloads"][name]["output_sha256"])

    def test_graph_oracle_does_not_expand_more_than_two_hops(self):
        routes = [{"source_row": 100+i, "source_airport_id": a, "destination_airport_id": b}
                  for i, (a, b) in enumerate([(1, 0), (2, 1), (3, 2), (1, 0)])]
        result = probe._graph_oracle(routes, seeds=(0,), hops=2)
        self.assertEqual(result, {"airport_ids": [0, 1, 2], "source_route_rows": [100, 101, 103]})

    def test_no_runtime_dependency_is_misreported_as_success(self):
        missing = probe.geo_probe.DependencyUnavailable("optional package absent")
        with patch.object(probe, "_pandas", side_effect=missing), \
                patch.object(probe, "_graph", side_effect=probe.graph_probe.Unavailable("graph absent")), \
                patch.object(probe, "_geospatial", side_effect=missing):
            records = probe.run(1)
        self.assertEqual([row["id"] for row in records], ["P1_REAL", "G1_REAL", "GEO1_REAL"])
        self.assertTrue(all(row["status"] == "unavailable" for row in records))
        self.assertTrue(all(row["output_sha256"] is None for row in records))

    def test_runtime_error_is_a_failure(self):
        with patch.object(probe, "_pandas", side_effect=RuntimeError("broken incumbent")), \
                patch.object(probe, "_graph", side_effect=probe.graph_probe.Unavailable("absent")), \
                patch.object(probe, "_geospatial", side_effect=probe.geo_probe.DependencyUnavailable("absent")):
            records = probe.run(1)
        self.assertEqual(records[0]["status"], "fail")
        self.assertIn("broken incumbent", records[0]["details"]["error"])

    def test_invalid_repeat(self):
        for repeat in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                probe.run(repeat)

    def test_geos_oracle_retains_unmatched_coastal_airports(self):
        try:
            np, shapely = probe.geo_probe._imports("numpy", "shapely")
        except probe.geo_probe.DependencyUnavailable as exc:
            self.skipTest(str(exc))
        manifest, airports, _, zones = probe._fixture()
        output = probe._geo_oracle(airports, zones, np, shapely)
        self.assertEqual(len(output["airport_ids"]), 463)
        self.assertEqual(output["zone_labels"].count(-1), 33)
        self.assertEqual(probe._digest(output), manifest["workloads"]["GEO1_REAL"]["output_sha256"])

    def test_pandas_incumbent_preserves_all_dtype_variants(self):
        try:
            probe.geo_probe._imports("pandas", "pyarrow")
        except probe.geo_probe.DependencyUnavailable as exc:
            self.skipTest(str(exc))
        manifest, airports, routes, zones = probe._fixture()
        report = {"phases_ms": {}, "iterations_ms": [], "details": {"verification_ms": []}}
        probe._pandas(report, manifest, airports, routes, zones, 1)
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(set(report["details"]["variant_dtypes"]), {"default", "arrow", "mixed"})
        self.assertEqual(report["details"]["selected_rows"], 633)
        self.assertEqual(len(report["iterations_ms"]), 1)
        self.assertEqual(len(report["details"]["verification_ms"]), 1)

    def test_owned_snapshot_preserves_arrow_and_mlx_numpy_exports(self):
        try:
            np, pa, mx = probe.geo_probe._imports("numpy", "pyarrow", "mlx.core")
            probe.geo_probe._require_gpu(mx)
        except probe.geo_probe.DependencyUnavailable as exc:
            self.skipTest(str(exc))
        sources = [mx.array([-1, 1, -1], dtype=mx.int32),
                   pa.array([-1, 1, -1], type=pa.int32())]
        for source in sources:
            with self.subTest(source=type(source).__name__):
                if isinstance(source, pa.Array):
                    exported = source.to_numpy(zero_copy_only=True)
                    self.assertFalse(exported.flags.writeable)
                else:
                    mx.eval(source)
                    exported = np.asarray(source)
                snapshot = np.array(exported, dtype=np.int32, copy=True)
                self.assertFalse(np.shares_memory(snapshot, exported))
                device = mx.array(snapshot, dtype=mx.int32)
                safe_indices = mx.maximum(device, 0)
                mx.eval(safe_indices)
                self.assertEqual(np.asarray(safe_indices).tolist(), [0, 1, 0])
                self.assertEqual(exported.tolist(), [-1, 1, -1])
                self.assertEqual(np.asarray(source).tolist(), [-1, 1, -1])


if __name__ == "__main__":
    unittest.main()
