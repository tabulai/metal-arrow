import threading
import unittest
from bench.s0.memory_probe import AdmissionModel, BudgetExceeded, contracts, U64_MAX


class AdmissionTests(unittest.TestCase):
    def test_aliases_are_counted_once_until_last_release(self):
        model = AdmissionModel(128)
        key = model.register(1, 1, 128, "arrow")
        model.register(1, 1, 128, "mlx")
        model.release(key, "arrow")
        self.assertEqual(model.snapshot()["live_bytes"], 128)
        with self.assertRaises(ValueError):
            model.register(1, 1, 127, "graph")
        model.release(key, "mlx")
        self.assertEqual(model.snapshot()["live_bytes"], 0)

    def test_failed_commit_preserves_reservation_and_no_partial_output(self):
        model = AdmissionModel(128)
        token = model.reserve(output=64, scratch=64)
        before = model.snapshot()
        with self.assertRaises(BudgetExceeded):
            model.commit(token, 1, 1, 129, "output")
        self.assertEqual(model.snapshot(), before)
        model.cancel(token)
        self.assertEqual(model.snapshot()["reserved_bytes"], 0)

    def test_concurrent_reservations_cannot_overcommit(self):
        model = AdmissionModel(100)
        barrier = threading.Barrier(8)
        admitted = []
        lock = threading.Lock()
        def contender():
            barrier.wait()
            try:
                token = model.reserve(output=50, scratch=0)
            except BudgetExceeded:
                return
            with lock:
                admitted.append(token)
        threads = [threading.Thread(target=contender) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(admitted), 2)
        self.assertEqual(model.snapshot()["reserved_bytes"], 100)

    def test_overflow_and_unknown_memory_are_not_free(self):
        model = AdmissionModel(100, external_headroom=90)
        with self.assertRaises(BudgetExceeded):
            model.register(1, 1, 11, "unknown")
        with self.assertRaises(OverflowError):
            model.reserve(output=U64_MAX, scratch=1)
        self.assertEqual(model.snapshot()["total_bytes"], 90)
        for device, allocation in ((True, 1), (0, True), (U64_MAX+1, 1), (0, U64_MAX+1)):
            with self.assertRaises(OverflowError):
                model.register(device, allocation, 1, "invalid")

    def test_real_allocation_protocol(self):
        for record in contracts():
            with self.subTest(record=record["name"]):
                if record["status"] == "unavailable":
                    self.skipTest(record["details"]["error"])
                self.assertEqual(record["status"], "pass", record)


if __name__ == "__main__":
    unittest.main()
