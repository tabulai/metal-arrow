"""The order of runs and rests in the quiet TPC-H comparison. No engine and no waiting is needed for that."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@unittest.skipUnless(find_spec("psutil"), "psutil is not installed")
class QuietRunsTest(unittest.TestCase):
    def runs(self, scale, *arguments, busy=(), libraries=("one build",)):
        """What happened in order: rests in seconds, waits for an idle CPU and the engines that ran.

        The program starts once for each of `libraries`, always with the same output directory."""
        from bench.tpch import idle
        events, self.pauses = [], set()

        def measure(command, log, samples):
            engines = command[command.index("--engines") + 1:] if "bench.tpch.compare" in command else [command[4]]
            events.append("+".join(engines))
            self.pauses.add(command[command.index("--pause") + 1])
            out = Path(command[command.index("--out") + 1])
            for engine in engines:
                (out / f"{engine}.json" if out.is_dir() else out).write_text(json.dumps({"total_ms": 1.0}))
            runs = sum(isinstance(e, str) and e != "idle" for e in events)
            samples.append({"wall_s": 2.0, "other_cpu_s": 32.0 if runs in busy else 0.0})

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.json").write_text(json.dumps({"scale": scale}))
            with mock.patch.object(idle, "measure", measure), mock.patch.object(idle.time, "sleep", lambda s: events.append(s) if s else None), \
                    mock.patch.object(idle, "wait_for_idle", lambda: events.append("idle") or [100.0] * 6), \
                    mock.patch.object(idle.psutil, "cpu_count", lambda: 16), redirect_stdout(io.StringIO()):
                for library in libraries:
                    with mock.patch.object(idle, "library_checksums", lambda library=library: {"libmetalarrow.dylib": library}):
                        idle.main([str(root), "--out", str(root / "out"), "--engines", "metal_optimized", "quixote", *arguments])
            self.loads = {str(p.relative_to(root / "out").parent): json.loads(p.read_text()) for p in sorted(root.glob("out/**/load.json"))}
        return events

    def test_both_schedules_and_orders(self):
        for scale in (1, 10):
            with self.subTest(scale=scale):
                self.assertEqual(self.runs(scale), ["idle", "metal_optimized+quixote", "idle", "metal_optimized", "quixote",
                                                    "idle", "quixote+metal_optimized", "idle", "quixote", "metal_optimized"])
                self.assertEqual(len(self.loads), 4)

    def test_rest_before_every_engine(self):
        events = self.runs(100, "--schedules", "consecutive", "--rest", "180", "--repeats", "3")
        self.assertEqual(events, [180.0, "idle", "metal_optimized", 180.0, "idle", "quixote", 180.0, "idle", "quixote", 180.0, "idle", "metal_optimized"])
        self.assertEqual(sorted(self.loads), ["round1/consecutive/attempt1", "round2/consecutive/attempt1"])
        for load in self.loads.values():
            self.assertEqual((load["rest_s"], len(load["idle_percent_between"]), load["accepted"]), (180.0, 1, True))

    def test_pause_before_every_execution(self):
        for pause in ("0", "0.5"):
            self.runs(1, *(["--pause", pause] if float(pause) else []))
            self.assertEqual({float(p) for p in self.pauses}, {float(pause)})
            self.assertEqual({load["pause_s"] for load in self.loads.values()}, {float(pause)})

    def test_disturbed_runs_are_repeated(self):
        self.runs(10, "--schedules", "consecutive", busy={2})
        self.assertEqual({name: load["accepted"] for name, load in self.loads.items()},
                         {"round1/consecutive/attempt1": False, "round1/consecutive/attempt2": True, "round2/consecutive/attempt1": True})

    def test_saved_runs_belong_to_one_library(self):
        events = self.runs(10, libraries=("one build", "one build"))
        self.assertEqual(events, self.runs(10))
        self.assertEqual({load["libraries"]["libmetalarrow.dylib"] for load in self.loads.values()}, {"one build"})
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            self.runs(10, libraries=("one build", "another build"))
        self.assertIn("another library in saved run", error.getvalue())

    def test_other_sizes_are_refused(self):
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            self.runs(30)
        self.assertIn("expected SF1, SF10 or SF100", error.getvalue())


if __name__ == "__main__":
    unittest.main()
