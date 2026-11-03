"""The CSR construction composition (ADR 0006) against metal-graph's own
Graph::build, byte for byte.

Needs the out-of-process oracle: run tests/oracle/build_mg_oracle.sh, or set
MA_MG_ORACLE. Without it every test is skipped as unavailable, never passed.
Each fixture runs the composition on the CPU route and, with a Metal core,
forced on the GPU; both must equal the oracle's arrays over their logical
lengths, or both must fail with the oracle's message. Inputs with a bad
endpoint and a bad weight are compared where metal-graph's answer does not
depend on its parallel chunking: one chunk (fewer than 65,536 edges, or
MG_THREADS=1), or a first failing edge with a bad endpoint.
"""
import ctypes as c
import unittest

import numpy as np

import mg_composition as mg
from test_native_cpu import Options

CPU_STORAGE, METAL_STORAGE = 1, 2


def fixtures():
    """(name, src, dst, weights, vertices, directed) covering the S1 gate:
    empty graphs, isolated tail vertices, self-loops, duplicates, degree ties,
    a hub past MG_BIN_HUGE_MIN, and sizes across the 256/1024/4096-row tiles."""
    rng = np.random.default_rng(10)
    cases = [("no vertices", [], [], None, 0), ("isolated vertices", [], [], None, 5),
             ("one self-loop", [0], [0], None, 1), ("all self-loops", [0, 1, 2, 2, 1], [0, 1, 2, 2, 1], None, 4),
             ("duplicates and ties", [0, 1, 2, 2, 3, 1, 0, 1], [1, 2, 0, 2, 1, 2, 1, 2], None, 6),
             ("isolated tail", [0, 1, 1], [1, 0, 2], [0.5, -0.0, 3.0], 9)]
    for count in (255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 65536, 70001):
        vertices = int(rng.integers(1, count))
        src = rng.integers(0, vertices, count)
        dst = rng.integers(0, vertices, count)
        dst[rng.random(count) < 0.05] = 0  # vertex 0 collects extra in-edges: degree ties break
        weights = rng.random(count).astype(np.float32) * 4
        cases.append((f"random {count}", src, dst, weights if count % 2 else None, vertices))
    hub = 20000  # > MG_BIN_HUGE_MIN (16384) edges into and out of vertex 3
    src = np.concatenate((np.full(hub, 3), rng.integers(0, 500, 3000)))
    dst = np.concatenate((rng.integers(0, 500, hub), np.full(3000, 3)))
    cases.append(("hub", src, dst, rng.random(len(src)).astype(np.float32), 600))
    for name, src, dst, weights, vertices in cases:
        for directed in (True, False):
            yield name, src, dst, weights, vertices, directed


class MetalGraphCSRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not mg.ORACLE.exists():
            raise unittest.SkipTest(f"metal-graph oracle unavailable at {mg.ORACLE}: "
                                    "run tests/oracle/build_mg_oracle.sh or set MA_MG_ORACLE")
        cls.lib = lib = mg.load()
        cls.contexts = {}
        for storage in (CPU_STORAGE, METAL_STORAGE):
            options = Options(c.sizeof(Options), 1, storage, 1, 4 << 30, 0)  # poisoned
            handle = c.c_void_p()
            if lib.ma_context_create(c.byref(options), c.byref(handle)) == 0:
                cls.contexts[storage] = handle.value
        probe = mg.Composer(lib, cls.contexts[METAL_STORAGE])
        try:
            probe.release(probe.upload(np.zeros(2, np.uint32)))
            cls.metal = True
        except mg.Primitive:
            cls.metal = False

    @classmethod
    def tearDownClass(cls):
        for handle in getattr(cls, "contexts", {}).values():
            cls.lib.ma_context_release(handle)

    def routes(self):
        yield "cpu", mg.Composer(self.lib, self.contexts[CPU_STORAGE]), mg.CPU
        if self.metal:
            yield "cpu on metal storage", mg.Composer(self.lib, self.contexts[METAL_STORAGE]), mg.CPU
            yield "gpu", mg.Composer(self.lib, self.contexts[METAL_STORAGE]), mg.GPU

    def compare(self, name, src, dst, weights, vertices, directed, threads=None):
        expected, failure = mg.oracle(src, dst, weights, vertices, directed, threads)
        for route, composer, mode in self.routes():
            with self.subTest(fixture=name, directed=directed, route=route, threads=threads):
                try:
                    actual = composer.build(src, dst, weights, vertices, directed, mode)
                except mg.BuildError as error:
                    self.assertEqual(str(error), failure)
                    continue
                self.assertIsNone(failure)
                names = {key for key in expected if key not in ("build_ns", "in_ns", "footprint_peak_delta")}
                self.assertEqual(set(actual), names)
                for key in sorted(names):
                    self.assertEqual(actual[key], expected[key], key)
        return expected

    def test_matches_graph_build(self):
        for fixture in fixtures():
            self.compare(*fixture)

    def test_single_threaded_metal_graph_agrees(self):
        for name, src, dst, weights, vertices, directed in fixtures():
            if len(src) >= 65536:
                self.compare(name, src, dst, weights, vertices, directed, threads=1)

    def test_out_weight_sums(self):
        # metal-graph adds each OUT row's weights in slot order, in float32 from
        # 0.0f, and rejects a non-finite sum. Near FLT_MAX the order decides:
        # FLT_MAX + 2^102 + 2^102 stays finite, 2^102 + 2^102 + FLT_MAX does not.
        top, half = float(np.finfo(np.float32).max), 2.0 ** 102
        cases = [("overflowing row", [0, 0], [1, 2], [3e38, 3e38], 3),
                 ("finite in slot order", [0, 0, 0, 1], [1, 2, 3, 0], [top, half, half, 1.0], 4),
                 ("infinite in slot order", [0, 0, 0, 1], [1, 2, 3, 0], [half, half, top, 1.0], 4),
                 ("overflow once symmetrized", [0, 1], [1, 0], [2e38, 2e38], 2)]
        for name, src, dst, weights, vertices in cases:
            for directed in (True, False):
                self.compare(name, src, dst, weights, vertices, directed)
        # Sixteen-entry rows, past NumPy's sequential pairwise base case: only a
        # sequential sum keeps FLT_MAX + 15 * 2^102 finite and rejects
        # 15 * 2^102 + FLT_MAX.
        src, dst = [0] * 16, list(range(1, 17))
        for weights in ([top] + [half] * 15, [half] * 15 + [top]):
            for directed in (True, False):
                self.compare("long row at FLT_MAX", src, dst, weights, 17, directed)
        # Hub rows past the quick bound (max weight * degree * growth >= FLT_MAX),
        # so the exact path sums them: one near FLT_MAX, one past it.
        src, dst = np.zeros(20000, int), np.arange(20000) % 7 + 1
        weights = np.full(20000, 1.7e34, np.float32)
        self.assertGreaterEqual(float(weights.max()) * 20000 * float(np.exp(20000 * 2.0 ** -24)), mg.FLT_MAX)
        for weights in (weights, np.full(20000, 2e34, np.float32)):
            for directed in (True, False):
                self.compare("hub near FLT_MAX", src, dst, weights, 8, directed)

    def test_mixed_failures(self):
        nan = float("nan")
        cases = [("endpoint first", [5, 0], [0, 1], [1.0, nan], 2), ("weight first", [0, 5], [1, 0], [nan, 1.0], 2),
                 ("one edge, both bad", [0, 1], [7, 0], [-1.0, 1.0], 2)]
        for name, src, dst, weights, vertices in cases:
            for directed in (True, False):
                self.compare(name, src, dst, weights, vertices, directed)
        count = 200000  # several chunks at the default thread count
        src, dst = np.arange(count) % 50, np.arange(count) % 49
        weights = np.ones(count, np.float32)
        weights[count // 2] = nan
        bad_endpoint_first = src.copy()
        bad_endpoint_first[0] = 99
        bad_endpoint_later = src.copy()
        bad_endpoint_later[count - 1] = 99
        for directed in (True, False):
            self.compare("endpoint first, several chunks", bad_endpoint_first, dst, weights, 50, directed)
            self.compare("weight first, one thread", bad_endpoint_later, dst, weights, 50, directed, threads=1)

    def test_single_kind_failures(self):
        cases = [("bad source", [0, 7, 1], [1, 1, 0], None, 3), ("bad target", [0, 1], [1, 3], None, 3),
                 ("no vertices", [0], [0], None, 0), ("negative weight", [0, 1], [1, 0], [1.0, -1.0], 2),
                 ("NaN weight", [0, 1], [1, 0], [np.nan, 1.0], 2), ("inf weight", [0], [0], [np.inf], 1)]
        for name, src, dst, weights, vertices in cases:
            for directed in (True, False):
                expected, failure = mg.oracle(src, dst, weights, vertices, directed)
                self.assertIsNone(expected)
                self.compare(name, src, dst, weights, vertices, directed)


if __name__ == "__main__":
    unittest.main()
