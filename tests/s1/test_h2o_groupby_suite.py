"""Keep bench.h2o_suite_pandas runnable: all ten queries at a tiny size, every arm checked.

The suite is the harness for re-measuring the README H2O group-by tables, so a
change that breaks it (as f578b4e did to its predecessors) should fail here.
Polars and DuckDB arms run when those packages are installed.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(os.environ.get("MA_S1_LIBRARY", ROOT / ".build/s1" / "libmetalarrow.dylib"))
DEPS = all(importlib.util.find_spec(name) is not None for name in ("pandas", "pyarrow"))
for path in (ROOT, ROOT / "python"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@unittest.skipUnless(DEPS and LIBRARY.is_file(), "needs pandas, PyArrow and a built libmetalarrow")
class H2OGroupbySuiteTests(unittest.TestCase):
    def test_all_ten_queries_validate_against_stock_pandas(self):
        from bench.h2o_suite_pandas import ARMS, OUTPUTS, QUERIES
        import metal_arrow as ma
        execution = "gpu" if ma.get_context().metal else "cpu"
        arms = [arm for arm in ARMS if arm not in ("polars", "duckdb") or importlib.util.find_spec(arm)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "suite.json"
            env = dict(os.environ, MA_LIBRARY=str(LIBRARY), PYTHONPATH=os.pathsep.join([str(ROOT / "python"), str(ROOT)]))
            run = subprocess.run(
                [sys.executable, "-B", "-m", "bench.h2o_suite_pandas", "--rows", "1500", "--cycles", "1",
                 "--threads", "2", "--execution", execution, "--arms", *arms, "--out", str(out)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-4000:])
            report = json.loads(out.read_text())
        self.assertEqual(list(report["queries"]), list(QUERIES))
        for query, entry in report["queries"].items():
            self.assertEqual(set(entry["median_ms"]), set(arms), query)
            samples = [entry["warmups"], *(r["arms"] for r in entry["rounds"])]
            self.assertEqual(len(entry["rounds"]), len(arms), query)
            for sample in samples:
                for arm in arms:
                    check = sample[arm]["validation"]
                    self.assertEqual(check["matches"], "stock pandas", (query, arm))
                    self.assertEqual(set(check["max_abs_error"]), set(OUTPUTS[query]), (query, arm))
            if execution == "gpu":
                self.assertGreaterEqual(entry["warmups"]["metal"]["counters"]["gpu_operations"], 1, query)

    def test_reference_rejects_wrong_answers(self):
        from bench.h2o_suite_pandas import Reference, pandas_call, prepare_frame, synthetic_table
        table = synthetic_table(800, k=10, seed=5)
        cases = {
            "q1": lambda a: a.assign(v1=a["v1"] + 1),
            "q4": lambda a: a.assign(v3=a["v3"] * (1 + 1e-6)),
            "q8": lambda a: a.iloc[1:],
            "q9": lambda a: a.assign(r2=a["r2"] * (1 + 1e-6)),
            "q10": lambda a: a.rename(columns={"count": "n"}),
        }
        for query, corrupt in cases.items():
            with self.subTest(query=query):
                frame = prepare_frame(table, query)
                with warnings.catch_warnings():
                    # Stock pandas Q9 divides by zero for constant groups and returns NaN.
                    warnings.simplefilter("ignore", RuntimeWarning)
                    answer = pandas_call(query, frame)()
                reference = Reference(query, frame, answer)
                self.assertEqual(reference.check(answer.iloc[::-1], "pandas")["matches"], "stock pandas")
                with self.assertRaises(AssertionError):
                    reference.check(corrupt(answer), "corrupt")


if __name__ == "__main__":
    unittest.main()
