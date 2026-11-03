"""Small S0 probe checks; never run medium/large benchmarks in this suite."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from bench.s0 import geo_probe


class GeoProbeReportingTests(unittest.TestCase):
    def test_missing_dependency_is_unavailable(self):
        with mock.patch.object(geo_probe.importlib, "import_module",
                               side_effect=ModuleNotFoundError("absent", name="pyarrow")):
            result = geo_probe._run_contract("missing", lambda: geo_probe._imports("pyarrow"))
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("pyarrow", result["details"]["reason"])

    def test_broken_internal_import_is_a_failure(self):
        with mock.patch.object(geo_probe.importlib, "import_module",
                               side_effect=ModuleNotFoundError("broken", name="private_internal")):
            result = geo_probe._run_contract("broken", lambda: geo_probe._imports("pyarrow"))
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["details"]["error_type"], "ModuleNotFoundError")

    def test_runtime_and_correctness_failures_are_not_unavailable(self):
        for error in (AssertionError("wrong values"), RuntimeError("device failure"), ImportError("broken ABI")):
            with self.subTest(error=type(error).__name__):
                function = mock.Mock(side_effect=error)
                result = geo_probe._run_contract("failure", function)
                self.assertEqual(result["status"], "fail")
                self.assertEqual(result["details"]["error_type"], type(error).__name__)

    def test_source_override_is_resolved(self):
        with tempfile.TemporaryDirectory() as path, mock.patch.dict(os.environ, {geo_probe.SOURCE_ENV: path}):
            self.assertEqual(geo_probe._source_path(), Path(path).resolve())
            with self.assertRaises(geo_probe.DependencyUnavailable):
                geo_probe._domain()

    def test_wrong_loaded_source_fails_and_restores_search_path(self):
        with tempfile.TemporaryDirectory() as path:
            package = Path(path) / "mlx_geospatial"
            package.mkdir()
            (package / "__init__.py").write_text("")
            module = SimpleNamespace(__file__="/different/mlx_geospatial/__init__.py")
            before = list(geo_probe.sys.path)
            with mock.patch.dict(os.environ, {geo_probe.SOURCE_ENV: path}), mock.patch.object(geo_probe, "_imports", return_value=[module]):
                with self.assertRaisesRegex(RuntimeError, "loaded mlx_geospatial"):
                    geo_probe._domain()
            self.assertEqual(geo_probe.sys.path, before)

    def test_manifest_documents_all_sizes_and_honest_timing(self):
        manifest = geo_probe._manifest()
        self.assertEqual(manifest["id"], "GEO1")
        self.assertEqual(set(manifest["sizes"]), {"smoke", "medium", "large"})
        self.assertLess(manifest["sizes"]["smoke"]["rows"], manifest["sizes"]["medium"]["rows"])
        self.assertLess(manifest["sizes"]["medium"]["rows"], manifest["sizes"]["large"]["rows"])
        self.assertIn("cached_query", manifest["diagnostic_phases"])
        self.assertNotIn("cached_query", manifest["timed_phases"])
        self.assertIn("not isolated cold-process", manifest["timing_contract"])

    def test_invalid_workload_requests_raise_before_imports(self):
        with mock.patch.object(geo_probe, "_imports") as imports:
            for size, repeat in (("unknown", 1), ("smoke", 0), ("smoke", True), ("smoke", 1.5)):
                with self.subTest(size=size, repeat=repeat), self.assertRaises(ValueError):
                    geo_probe.workload(size, repeat)
            imports.assert_not_called()

    def test_unavailable_workload_still_has_required_shape(self):
        with mock.patch.object(geo_probe, "_imports", side_effect=geo_probe.DependencyUnavailable("missing pyarrow")):
            result = geo_probe.workload("smoke", 1)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["iterations_ms"], [])
        self.assertIsNone(result["output_sha256"])
        self.assertEqual(result["checks"], {})
        self.assertFalse(result["details"]["speedup_claimed"])
        json.dumps(result, allow_nan=False)

    def test_failed_workload_is_not_marked_unavailable(self):
        with mock.patch.object(geo_probe, "_imports", side_effect=RuntimeError("failure")):
            result = geo_probe.workload("smoke", 1)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["details"]["error_type"], "RuntimeError")


class GeoProbeIntegrationTests(unittest.TestCase):
    def assert_contract(self, function):
        result = geo_probe._run_contract(function.__name__, function)
        if result["status"] == "unavailable":
            self.skipTest(result["details"]["reason"])
        self.assertEqual(result["status"], "pass", result)
        json.dumps(result, allow_nan=False)
        return result["details"]

    def test_native_geoarrow_layouts_metadata_and_movement(self):
        details = self.assert_contract(geo_probe._native_contract)
        self.assertEqual(len(details["cases"]), 6)
        self.assertEqual({case["kind"] for case in details["cases"]}, {"point", "polygon", "multipolygon"})
        self.assertTrue(all(case["c_stream_buffer_aliasing"] for case in details["cases"]))
        self.assertFalse(details["execution_of_spherical_edges_tested"])

    def test_z_and_m_retention(self):
        details = self.assert_contract(geo_probe._dimensions_contract)
        self.assertEqual({case["dimensions"] for case in details["cases"]}, {"xyz", "xym", "xyzm"})

    def test_empty_chunk_compatibility_fixes_take_and_keeps_raw_diagnostic(self):
        details = self.assert_contract(geo_probe._empty_chunk_contract)
        self.assertTrue(details["post_c_stream_take"])
        self.assertTrue(details["explicit_compatibility_route"])
        self.assertEqual(details["normalization"]["normalization_payload_copied_bytes"], 0)
        raw = details["raw_diagnostic"]
        self.assertIn(raw["status"], ("pass", "fail"))
        if raw["status"] == "fail":
            self.assertEqual(raw["error_type"], "ArrowIndexError")
            self.assertEqual(raw["error"], "buffer slice would exceed buffer length")
            self.assertEqual(raw["empty_chunk"]["offset"], 1)
            self.assertEqual(raw["empty_chunk"]["buffer_sizes"][1], 0)

    def test_fp64_recenter_and_exact_boundary(self):
        details = self.assert_contract(geo_probe._precision_contract)
        self.assertEqual(details["original_dtype"], "float64")
        self.assertEqual(details["compute_dtype"], "float32")
        self.assertTrue(details["premature_fp32_cast_detected"])
        self.assertTrue(details["device_only_exact_boundary_rejected"])

    def test_native_geometry_descriptor_ownership_and_conversion(self):
        details = self.assert_contract(geo_probe._ready_buffer_contract)
        self.assertEqual(details["geometry_types"], ["Point", "MultiPolygon"])
        self.assertEqual(details["canonical_dtype"], "float64")
        self.assertEqual(details["compute_dtype"], "float32")
        self.assertTrue(details["producer_deleted_before_use"])
        self.assertTrue(details["canonical_immutable"])
        self.assertTrue(details["canonical_metadata_and_full_offsets_retained"])
        self.assertTrue(details["owner_released_exactly_once"])
        self.assertGreater(details["fixture_initialization_copied_bytes"], 0)
        self.assertEqual(details["native_descriptor_to_arrow_payload_copied_bytes"], 0)
        self.assertFalse(details["native_geometry_adapter_implemented"])
        for descriptor in details["native_descriptors"]:
            self.assertEqual(descriptor["byte_offset"], 16)
            self.assertTrue(descriptor["producer_complete"])
            self.assertTrue(descriptor["native_owner_gil_independent"])
        json.dumps(details, allow_nan=False)

    def test_smoke_baseline_evaluates_and_checks_outputs(self):
        result = geo_probe.workload("smoke", repeat=2)
        if result["status"] == "unavailable":
            self.skipTest(result["details"]["reason"])
        self.assertEqual(result["status"], "pass", result)
        self.assertEqual(result["id"], "GEO1")
        self.assertEqual(len(result["output_sha256"]), 64)
        self.assertEqual(len(result["iterations_ms"]), 2)
        self.assertTrue(all(result["checks"].values()))
        for name, timings in result["phases_ms"].items():
            with self.subTest(phase=name):
                self.assertEqual(len(timings), 2)
                self.assertTrue(all(timing >= 0 for timing in timings))
        self.assertFalse(result["details"]["native_geometry_adapter_implemented"])
        self.assertFalse(result["details"]["wkb_decode_performed"])
        self.assertIn("_ingest.py", result["details"]["domain"]["files_sha256"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
