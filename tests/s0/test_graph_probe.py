"""Tests for the S0 incumbent graph probe; optional dependencies skip explicitly."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from bench.s0 import graph_probe as probe
from bench.s0 import build_graph


class GraphProbeUnitTests(unittest.TestCase):
    def test_frozen_manifest_sizes_and_semantics(self):
        manifest = json.loads(probe.MANIFEST.read_text())
        self.assertEqual(manifest["id"], "G1")
        self.assertEqual(manifest["semantics"]["direction"], "in")
        for spec in manifest["sizes"].values():
            self.assertGreater(spec["edges"], spec["vertices"] + 3)
            self.assertLess(spec["vertices"], 2**31)
        self.assertGreaterEqual(manifest["external_id_base"], 2**53)

    def test_missing_extension_is_unavailable_not_pass(self):
        with mock.patch.object(probe, "_dependencies", side_effect=probe.Unavailable("missing existing extension")):
            result = probe.workload("smoke", repeat=1)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["iterations_ms"], [])
        self.assertIsNone(result["output_sha256"])
        self.assertIn("missing existing extension", result["details"]["reason"])

    def test_contract_errors_and_missing_dependencies_distinguished(self):
        bad = probe._record("bad", lambda: probe._require(False, "mismatch"))
        absent = probe._record("absent", lambda: (_ for _ in ()).throw(probe.Unavailable("missing")))
        self.assertEqual(bad["status"], "fail")
        self.assertEqual(absent["status"], "unavailable")

    def test_bad_requests_fail_before_dependency_import(self):
        for size, repeat in [("unknown", 1), ("smoke", 0), ("smoke", True)]:
            with self.assertRaises(ValueError):
                probe.workload(size, repeat)

    def test_forged_or_changed_build_inputs_never_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, build, package = root / "source", root / "build", root / "python/metal_graph"
            (source / "python/metal_graph").mkdir(parents=True)
            build.mkdir()
            package.mkdir(parents=True)
            (root / "headers").mkdir()
            for path, data in ((source / "CMakeLists.txt", "project(test)\n"),
                               (source / "python/metal_graph/__init__.py", "# fixture\n"),
                               (build / "CMakeCache.txt", "fixture config\n"),
                               (root / "tool", "tool\n"), (root / "headers/header.h", "header\n"),
                               (build / "_core.so", "fixture binary\n")):
                path.write_text(data)
            (package / "__init__.py").write_text("# fixture\n")
            (package / "_core.so").write_text("fixture binary\n")
            inputs = {"source": build_graph.source_hashes(source),
                      "headers": build_graph.hashes([root / "headers/header.h"]),
                      "tools": build_graph.hashes([root / "tool"])}
            evidence = dict(schema_version=1, status="pass", source_root=str(source),
                            build_dir=str(build), python_dir=str(root / "python"),
                            header_roots=[str(root / "headers")],
                            inputs_before=inputs, inputs_after=inputs,
                            config_before_build=build_graph.build_config(build),
                            config_after_build=build_graph.build_config(build),
                            package_files={p.name: build_graph.sha256(p) for p in package.iterdir()},
                            extension_path=str(package / "_core.so"),
                            built_extension_path=str(build / "_core.so"),
                            extension_sha256=build_graph.sha256(package / "_core.so"))
            manifest = root / "provenance.json"
            manifest.write_text(json.dumps(evidence))
            build_graph.verify_evidence(manifest, source, package / "__init__.py", package / "_core.so")
            for changed in (source / "CMakeLists.txt", root / "headers/header.h", root / "tool",
                            build / "CMakeCache.txt", package / "__init__.py",
                            package / "_core.so", build / "_core.so"):
                original = changed.read_bytes()
                changed.write_bytes(original + b"changed")
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    build_graph.verify_evidence(manifest, source)
                changed.write_bytes(original)
            (root / "headers/new.h").write_text("new header\n")
            with self.assertRaises(ValueError):
                build_graph.verify_evidence(manifest, source)
            (root / "headers/new.h").unlink()
            with self.assertRaises(ValueError):
                build_graph.verify_evidence(manifest, source, root / "unrelated/__init__.py")
            evidence["status"] = "fail"
            manifest.write_text(json.dumps(evidence))
            with self.assertRaises(ValueError):
                build_graph.verify_evidence(manifest, source)

    def test_explicit_missing_evidence_cannot_fall_back_to_unverified_extension(self):
        with mock.patch.dict("os.environ", {"MA_S0_GRAPH_PROVENANCE": "/does/not/exist/provenance.json"}):
            with self.assertRaises(FileNotFoundError):
                probe._load_graph()


class GraphProbeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.np, cls.pa, cls.mg = probe._dependencies()
        except probe.Unavailable as exc:
            raise unittest.SkipTest(f"Optional graph integration dependencies unavailable: {exc}")

    def test_oracle_preserves_parallel_edges_and_isolated_seed(self):
        np = self.np
        src = np.array([0, 0, 1, 1])
        dst = np.array([1, 1, 1, 2])
        vertices, edges = probe._oracle(np, src, dst, 5, [2, 4], 2)
        np.testing.assert_array_equal(vertices, [0, 1, 2, 4])
        np.testing.assert_array_equal(edges, [0, 1, 2, 3])

    def test_fixture_is_repeatable_and_chunked(self):
        manifest = json.loads(probe.MANIFEST.read_text())
        first, src1, dst1 = probe._fixture(self.np, self.pa, manifest, "smoke")
        second, src2, dst2 = probe._fixture(self.np, self.pa, manifest, "smoke")
        self.assertTrue(first.equals(second))
        self.assertGreater(first["src"].num_chunks, 1)
        self.np.testing.assert_array_equal(src1, src2)
        self.np.testing.assert_array_equal(dst1, dst2)

    def test_existing_runtime_contracts(self):
        records = probe.contracts()
        runtime = [r for r in records if r["name"] != "graph.source_ingress_and_offset_gaps"]
        failures = [r for r in runtime if r["status"] == "fail"]
        self.assertEqual(failures, [])
        self.assertTrue(any(r["name"] == "graph.sorted_exact_ids" and r["status"] == "pass" for r in records))

    def test_actual_build_provenance_when_present(self):
        if probe._build_evidence_path() is None:
            self.skipTest("Optional isolated graph build has not been created")
        info = probe._provenance(self.mg)
        self.assertTrue(info["binary_source_match_verified"])
        self.assertEqual(info["extension_sha256"], build_graph.sha256(self.mg._core.__file__))

    def test_native_descriptor_current_api_boundary(self):
        try:
            # External-ID properties now allocate temporary int64 arrays. The
            # copy count must inspect the graph's retained uint32 endpoints.
            def lazy_external_ids(_graph):
                raise AssertionError("Boundary probe materialized lazy external-ID endpoints")
            with mock.patch.object(self.mg.Graph, "_src_ext", property(lazy_external_ids)), \
                 mock.patch.object(self.mg.Graph, "_dst_ext", property(lazy_external_ids)):
                details = probe._native_boundary()
        except probe.Unavailable as exc:
            self.skipTest(str(exc))
        self.assertTrue(details["independent_khop_oracle"])
        self.assertTrue(details["owner_counts_restored"])
        self.assertFalse(details["native_graph_importer_implemented"])
        self.assertEqual(details["python_endpoint_snapshots"], {
            "_src_idx": {"dtype": "uint32", "elements": 5, "copied_bytes": 20},
            "_dst_idx": {"dtype": "uint32", "elements": 5, "copied_bytes": 20},
        })
        self.assertEqual(details["copy_bytes"]["descriptor_to_cpu_view"], 0)
        self.assertEqual(details["copy_bytes"]["known_python_graph_snapshot"], 40)
        self.assertEqual(details["copy_bytes"]["host_result_to_shared_metal"], 32)
        self.assertIsNone(details["copy_bytes"]["internal_graph_build_and_result_materialization"])
        self.assertFalse(details["copy_accounting_complete"])

    def test_smoke_end_to_end_and_separate_reuse(self):
        result = probe.workload("smoke", repeat=2)
        self.assertEqual(result["status"], "pass", result)
        self.assertEqual(len(result["iterations_ms"]), 2)
        self.assertEqual(len(result["output_sha256"]), 64)
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(len(result["phases_ms"]["repeated_query"]), 2)
        self.assertIn("module_path", result["details"])
        self.assertFalse(result["details"]["memory_accounting_complete"])
        for i, elapsed in enumerate(result["iterations_ms"]):
            included = sum(values[i] for name, values in result["phases_ms"].items() if name != "repeated_query")
            self.assertAlmostEqual(elapsed, included, places=6)

    def test_oracle_mismatch_is_a_failed_workload(self):
        empty = self.np.array([], dtype=self.np.uint32)
        with mock.patch.object(probe, "_oracle", return_value=(empty, empty)):
            result = probe.workload("smoke", repeat=1)
        self.assertEqual(result["status"], "fail")
        self.assertIn("independent oracle", result["details"]["error"])


if __name__ == "__main__":
    unittest.main()
