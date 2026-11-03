"""Failure-path tests for fresh-process profiling; no performance workloads."""
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from bench.s0 import profile


def child_report(checksum="a" * 64, *, status="pass", rss=128):
    result = {"id": "P1", "status": status, "iterations_ms": [1.0]}
    if checksum is not None:
        result["output_sha256"] = checksum
    return {
        "status": status, "suite": "pandas", "results": [result],
        "worker_body_ms": 2.0, "process_wall_ms": 3.0,
        "peak_rss_bytes": rss, "sampled_peak_rss_bytes": rss,
        "process_exit_code": 0,
    }


class ProfileWorkerTests(unittest.TestCase):
    def invoke(self, *, payload=None, polls=(None, 0), exit_code=0,
               ps_error=None, rss_kib="1", budget=1 << 20, timeout=10,
               kill_after_timeout=False, malformed=False):
        process = mock.Mock()
        process.pid = 12345
        process.returncode = exit_code
        process.poll.side_effect = list(polls)
        process.terminate.side_effect = lambda: setattr(process, "returncode", -15)
        process.kill.side_effect = lambda: setattr(process, "returncode", -9)
        if kill_after_timeout:
            process.wait.side_effect = [subprocess.TimeoutExpired("worker", 5), -9]
        else:
            process.wait.side_effect = lambda **_: process.returncode
        payload = child_report() if payload is None else payload

        def start(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.write_text("{" if malformed else json.dumps(payload))
            return process

        ticks = itertools.count()
        with mock.patch.object(profile.subprocess, "Popen", side_effect=start), \
             mock.patch.object(profile.subprocess, "run", side_effect=ps_error,
                               return_value=SimpleNamespace(returncode=0, stdout=rss_kib)), \
             mock.patch.object(profile.time, "perf_counter", side_effect=lambda: next(ticks)), \
             mock.patch.object(profile.time, "sleep"):
            report = profile.run_worker("pandas", "smoke", budget, timeout, 0.1)
        return report, process

    def test_success_keeps_pipeline_and_process_observations_separate(self):
        report, process = self.invoke()
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["results"][0]["iterations_ms"], [1.0])
        self.assertEqual(report["sampled_peak_rss_bytes"], 1024)
        self.assertEqual(report["peak_rss_bytes"], 1024)
        process.terminate.assert_not_called()

    def test_sampled_budget_exceedance_terminates_worker(self):
        report, process = self.invoke(rss_kib="2048", budget=1024)
        self.assertEqual(report["status"], "fail")
        self.assertIn("budget", report["failure"])
        process.terminate.assert_called_once()
        process.wait.assert_called_once()

    def test_worker_high_water_catches_peak_between_samples(self):
        report, process = self.invoke(payload=child_report(rss=8192), budget=4096)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["peak_rss_bytes"], 8192)
        process.terminate.assert_not_called()

    def test_timeout_escalates_to_kill_and_reports_failure(self):
        report, process = self.invoke(timeout=0.5, kill_after_timeout=True)
        self.assertEqual(report["status"], "fail")
        self.assertIn("timed out", report["failure"])
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertEqual(process.wait.call_count, 2)

    def test_nonzero_exit_overrides_a_partial_pass_report(self):
        report, _ = self.invoke(polls=(1,), exit_code=1)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["process_exit_code"], 1)

    def test_malformed_worker_json_becomes_failed_evidence(self):
        report, _ = self.invoke(polls=(0,), malformed=True)
        self.assertEqual(report["status"], "fail")
        self.assertIn("failure", report)

    def test_sampler_failure_reaps_worker_and_preserves_evidence(self):
        for error in (OSError("ps unavailable"), subprocess.TimeoutExpired("ps", 5)):
            with self.subTest(error=type(error).__name__):
                report, process = self.invoke(ps_error=error)
                self.assertEqual(report["status"], "fail")
                process.terminate.assert_called_once()
                self.assertGreaterEqual(process.wait.call_count, 1)

    def test_invalid_rss_is_reported_without_an_orphan_worker(self):
        report, process = self.invoke(rss_kib="invalid")
        self.assertEqual(report["status"], "fail")
        process.terminate.assert_called_once()

    def test_launch_failure_is_structured_failed_evidence(self):
        with mock.patch.object(profile.subprocess, "Popen", side_effect=OSError("cannot execute")):
            report = profile.run_worker("pandas", "smoke", 1024, 1, 0.1)
        self.assertEqual(report["status"], "fail")
        self.assertIn("failure", report)

    def test_unavailable_dependency_is_not_reclassified_as_correctness_failure(self):
        report, _ = self.invoke(payload=child_report(None, status="unavailable"),
                                polls=(2,), exit_code=2)
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["process_exit_code"], 2)

    def test_worker_metadata_error_preserves_successful_workload_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested/result.json"
            module = SimpleNamespace(workload=lambda *_: child_report()["results"][0])
            with mock.patch.object(profile.importlib, "import_module", return_value=module), \
                 mock.patch.object(profile, "_allocator_counters", side_effect=RuntimeError("counter unavailable")):
                code = profile.worker("pandas", "smoke", output)
            report = json.loads(output.read_text())
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["results"][0]["output_sha256"], "a" * 64)
        self.assertIn("counter unavailable", report["failure"])
        collected, _ = self.invoke(payload=report, polls=(1,), exit_code=1)
        self.assertEqual(collected["results"][0]["output_sha256"], "a" * 64)

    def test_worker_import_error_writes_structured_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with mock.patch.object(profile.importlib, "import_module", side_effect=ImportError("broken module")):
                code = profile.worker("pandas", "smoke", output)
            report = json.loads(output.read_text())
        self.assertEqual(code, 1)
        self.assertEqual(report["results"], [])
        self.assertIn("broken module", report["failure"])


class ProfileReportTests(unittest.TestCase):
    def invoke(self, runs, environments=None):
        environments = environments or [
            {"sources": {"core": {"source_sha256": "same"}}},
            {"sources": {"core": {"source_sha256": "same"}}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "profile.json"
            with mock.patch.object(profile, "environment", side_effect=environments), \
                 mock.patch.object(profile, "run_worker", side_effect=runs), \
                 redirect_stdout(io.StringIO()):
                code = profile.main(["--suite", "pandas", "--size", "smoke",
                                     "--processes", "2", "--output", str(output)])
            report = json.loads(output.read_text())
            self.assertTrue(output.with_suffix(".md").is_file())
            return code, report

    def test_matching_fresh_process_outputs_pass(self):
        code, report = self.invoke([child_report(), child_report()])
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "pass")
        self.assertTrue(report["suites"]["pandas"]["output_checksums_consistent"])

    def test_missing_checksums_are_not_consistent_success(self):
        code, report = self.invoke([child_report(None), child_report(None)])
        self.assertEqual(code, 1)
        self.assertFalse(report["suites"]["pandas"]["output_checksums_consistent"])

    def test_different_output_checksums_fail(self):
        code, report = self.invoke([child_report(), child_report("b" * 64)])
        self.assertEqual(code, 1)
        self.assertFalse(report["suites"]["pandas"]["output_checksums_consistent"])

    def test_child_failure_propagates_despite_matching_checksums(self):
        code, report = self.invoke([child_report(), child_report(status="fail")])
        self.assertEqual(code, 1)
        self.assertEqual(report["suites"]["pandas"]["status"], "fail")

    def test_changed_source_invalidates_matching_outputs(self):
        code, report = self.invoke([child_report(), child_report()], [
            {"sources": {"core": {"source_sha256": "old"}}},
            {"sources": {"core": {"source_sha256": "new"}}},
        ])
        self.assertEqual(code, 1)
        self.assertFalse(report["source_identity_unchanged"])

    def test_metadata_failure_preserves_partial_report(self):
        code, report = self.invoke([child_report(), child_report()],
                                  [RuntimeError("metadata failed"), RuntimeError("metadata failed")])
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")

    def test_unavailable_runs_preserve_dependency_status(self):
        code, report = self.invoke([child_report(None, status="unavailable"),
                                    child_report(None, status="unavailable")])
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "unavailable")
        self.assertFalse(report["suites"]["pandas"]["output_checksums_consistent"])

    def test_driver_exception_retains_other_completed_run(self):
        code, report = self.invoke([child_report(), OSError("temporary directory failed")])
        self.assertEqual(code, 1)
        self.assertEqual(report["suites"]["pandas"]["runs"][0]["results"][0]["output_sha256"], "a" * 64)
        self.assertIsNone(report["suites"]["pandas"]["runs"][1]["peak_rss_bytes"])


if __name__ == "__main__":
    unittest.main()
