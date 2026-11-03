import unittest
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from bench.s0.report import statistics_ms, markdown
from bench.s0 import run, report as report_module


class ReportTests(unittest.TestCase):
    def test_portable_source_identity_excludes_builds_and_other_worktrees(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("src/probe.cpp", "bench/workloads/fixture.json",
                         ".venv-alt/package.py", ".claude/worktrees/other/code.py",
                         ".build/output.cpp", "bench/results/report.json",
                         "docs/note.txt", "wheel-provenance/build.txt"):
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            # A second host may have no rg or enclosing Git repository.
            with patch.object(report_module, "command", return_value=None):
                identity = report_module.source_identity(root)
            self.assertEqual(set(identity["files"]), {
                "src/probe.cpp", "bench/workloads/fixture.json"})
            self.assertIsNone(identity["git_head"])
            self.assertIsNone(identity["dirty"])

    def test_tail_latency_is_nearest_rank_not_average(self):
        result = statistics_ms([1] * 18 + [100, 1000])
        self.assertEqual(result["median"], 1)
        self.assertEqual(result["p95"], 100)
        self.assertEqual(result["maximum"], 1000)

    def test_missing_measurements_are_not_zero_latency(self):
        self.assertEqual(statistics_ms([]), {})
        text = markdown(dict(created_at="test", size="smoke", status="unavailable",
                             contracts={}, workloads=[dict(id="P1", status="unavailable")]))
        self.assertIn("| P1 | unavailable | — | — | — | — |", text)

    def test_markdown_path_cannot_overwrite_json(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            run.main(["--output", "report.md"])
        self.assertEqual(raised.exception.code, 2)

    def test_import_and_environment_failure_preserve_partial_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            with patch.object(run, "environment", side_effect=RuntimeError("metadata unavailable")), \
                 patch.object(run.importlib, "import_module", side_effect=RuntimeError("broken import")), \
                 redirect_stdout(io.StringIO()):
                code = run.main(["--suite", "pandas", "--output", str(output)])
            report = json.loads(output.read_text())
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["contracts"]["pandas"][0]["name"], "suite_import")
            self.assertTrue(output.with_suffix(".md").is_file())

    def test_changed_source_is_not_attributed_to_a_successful_run(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            envs = [{"sources": {"core": {"source_sha256": digest}}} for digest in ("old", "new")]
            with patch.object(run, "environment", side_effect=envs), \
                 patch.object(run.importlib, "import_module", return_value=SimpleNamespace(contracts=lambda: [])), \
                 redirect_stdout(io.StringIO()):
                code = run.main(["--suite", "pandas", "--contracts-only", "--output", str(output)])
            self.assertEqual(code, 1)
            report = json.loads(output.read_text())
            self.assertFalse(report["contracts"]["harness"][0]["details"]["unchanged"])


if __name__ == "__main__":
    unittest.main()
