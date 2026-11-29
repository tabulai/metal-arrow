"""Concurrent GPU calls from several Python threads on the shared Metal context.

Native calls release the GIL and borrow the process-wide context without
serializing. Scratch for small routes comes from shared 256 KiB arena slabs.
When one claimant took over a slab's pending GPU wait, other threads
suballocating the same slab got bytes that an earlier asynchronous command
buffer still read or wrote, and a few percent of sorts and takes returned
wrong results with no error.

    PYTHONPATH=python python3 -B -m unittest tests.s1.test_concurrent_gpu -v
"""
from pathlib import Path
import sys
import threading
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma

THREADS = 8
CALLS = 120


def metal_available():
    try:
        return ma.get_context().metal
    except OSError:
        return False


@unittest.skipUnless(metal_available(), "needs a Metal-storage context")
class ConcurrentGpuTest(unittest.TestCase):
    def run_threads(self, work):
        wrong, errors = [], []
        barrier = threading.Barrier(THREADS)

        def runner(seed):
            barrier.wait()
            try:
                work(seed, wrong)
            except Exception as error:  # noqa: BLE001 - report every failure below
                errors.append(repr(error))

        threads = [threading.Thread(target=runner, args=(seed,)) for seed in range(THREADS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(wrong, [], f"{len(wrong)} of {THREADS * CALLS} results differ from PyArrow")

    def test_sorts_from_many_threads(self):
        def work(seed, wrong):
            for i in range(CALLS):
                rng = np.random.default_rng(seed * 100_003 + i)
                values = pa.array(rng.integers(-50, 50, int(rng.integers(1, 4000))))
                if ma.sort_indices(values, execution="gpu").tolist() != pc.sort_indices(values).to_pylist():
                    wrong.append((seed, i))

        self.run_threads(work)

    def test_sorts_beside_takes_from_many_threads(self):
        def work(seed, wrong):
            for i in range(CALLS):
                rng = np.random.default_rng(seed * 7_919 + i)
                values = pa.array(rng.integers(-50, 50, int(rng.integers(1, 4000))))
                if seed % 2:
                    same = ma.sort_indices(values, execution="gpu").tolist() == pc.sort_indices(values).to_pylist()
                else:
                    positions = pa.array(rng.integers(0, len(values), len(values)))
                    same = (ma.take(values, positions, execution="gpu").to_pylist()
                            == pc.take(values, positions).to_pylist())
                if not same:
                    wrong.append((seed, i))

        self.run_threads(work)


if __name__ == "__main__":
    unittest.main()
