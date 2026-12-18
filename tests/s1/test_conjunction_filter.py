"""AND-only expression filters: the single-pass GPU route against the CPU route."""

import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow as ma
from metal_arrow import col


def _gpu():
    return ma.get_context().metal


class ConjunctionFilterTests(unittest.TestCase):
    def setUp(self):
        if not _gpu():
            self.skipTest("Metal unavailable")
        rng = np.random.default_rng(7)
        # Not a multiple of 32 or 1,024, so partial words and SIMD tails occur.
        n = 70_001
        nulls = rng.random(n) < 0.1

        def ints(dtype, low, high, mask=None):
            return pa.array(rng.integers(low, high, n).astype(dtype), mask=mask)

        self.arrow = pa.table({
            "i8": ints(np.int8, -128, 128),
            "u8": ints(np.uint8, 0, 256),
            "i16": ints(np.int16, -2000, 2000),
            "u16": ints(np.uint16, 0, 65536, nulls),
            "i32": ints(np.int32, -50, 50),
            "j32": ints(np.int32, -50, 50, nulls),
            "u32": ints(np.uint32, 0, 2**32 - 1),
            "i64": ints(np.int64, -2**62, 2**62),
            "k64": ints(np.int64, -2**62, 2**62, rng.random(n) < 0.3),
            "flag": pa.array(rng.random(n) < 0.5, mask=rng.random(n) < 0.05),
            "sure": pa.array(rng.random(n) < 0.7),
            "text": pa.array([None if m else f"s{i % 13}" for i, m in enumerate(rng.random(n) < 0.2)]),
            "day": pa.array(rng.integers(8000, 10000, n).astype(np.int32), pa.int32()).cast(pa.date32()),
        })
        self.table = ma.table(self.arrow)

    def run_both(self, predicate):
        gpu = self.table.filter(predicate, execution="gpu").to_arrow()
        cpu = self.table.filter(predicate, execution="cpu").to_arrow()
        self.assertTrue(gpu.equals(cpu), "GPU and CPU filters differ")
        return gpu

    def test_matches_cpu_and_arrow(self):
        a = self.arrow
        cases = [
            # (predicate, Arrow reference mask with SQL null-drop semantics)
            ((col("i32") >= -10) & (col("i32") < 20),
             pc.and_kleene(pc.greater_equal(a["i32"], -10), pc.less(a["i32"], 20))),
            ((col("j32") < col("i32")) & (col("i16") > 100) & col("flag"),
             pc.and_kleene(pc.and_kleene(pc.less(a["j32"], a["i32"]), pc.greater(a["i16"], 100)), a["flag"])),
            (col("text").is_valid() & ~col("flag") & (col("u8") <= 200),
             pc.and_kleene(pc.and_kleene(pc.is_valid(a["text"]), pc.invert(a["flag"])), pc.less_equal(a["u8"], 200))),
            ((5 < col("i8")) & (col("u16") != 7) & (col("u32") >= 2**31),
             pc.and_kleene(pc.and_kleene(pc.less(5, a["i8"]), pc.not_equal(a["u16"], 7)),
                           pc.greater_equal(a["u32"], 2**31))),
            ((col("i64") > col("k64")) & (col("k64") < 0),
             pc.and_kleene(pc.greater(a["i64"], a["k64"]), pc.less(a["k64"], 0))),
            (col("sure"), a["sure"]),
            (~col("flag"), pc.invert(a["flag"])),
            (col("k64").is_valid(), pc.is_valid(a["k64"])),
            ((col("i32") == col("j32")) & col("sure") & col("flag") & col("j32").is_valid(),
             pc.and_kleene(pc.and_kleene(pc.and_kleene(pc.equal(a["i32"], a["j32"]), a["sure"]), a["flag"]),
                           pc.is_valid(a["j32"]))),
        ]
        for predicate, mask in cases:
            with self.subTest(predicate=repr(predicate)):
                got = self.run_both(predicate)
                expected = a.filter(mask, null_selection_behavior="drop")
                self.assertTrue(got.equals(expected), "filter differs from Arrow")

    def test_uses_one_pass_route(self):
        ctx = ma.get_context()
        a = self.arrow
        predicate = (col("i32") >= -10) & (col("i32") < 20) & (col("j32") < col("i32")) & col("flag")
        mask = pc.fill_null(pc.and_kleene(pc.and_kleene(pc.and_kleene(
            pc.greater_equal(a["i32"], -10), pc.less(a["i32"], 20)), pc.less(a["j32"], a["i32"])), a["flag"]), False)

        def dispatches(selector):
            self.table.filter(selector, execution="gpu")
            before = ctx.counters()["gpu_dispatches"]
            self.table.filter(selector, execution="gpu")
            return ctx.counters()["gpu_dispatches"] - before

        # Exactly one mask pass more than filtering by a precomputed mask.
        self.assertEqual(dispatches(predicate), dispatches(mask.combine_chunks()) + 1)

    def test_ineligible_shapes_still_agree(self):
        # Each case falls back to the general route for a different reason.
        two_chunks = ma.table(pa.Table.from_batches(self.arrow.to_batches(max_chunksize=40_000)))
        cases = [
            (self.table, (col("i32") > 0) | col("flag")),               # OR
            (self.table, (col("i32") + 1 > 3) & col("sure")),           # arithmetic
            (self.table, (col("i8") < 1000) & col("sure")),             # literal outside int8
            (self.table, (col("i32") < col("i64")) & col("sure")),      # mixed column types
            (two_chunks, (col("i32") > 0) & col("sure")),               # several chunks
        ]
        for tbl, predicate in cases:
            with self.subTest(predicate=repr(predicate)):
                gpu = tbl.filter(predicate, execution="gpu").to_arrow()
                cpu = tbl.filter(predicate, execution="cpu").to_arrow()
                self.assertTrue(gpu.equals(cpu))

    def test_more_than_eight_terms(self):
        predicate = col("sure")
        for bound in range(9):
            predicate = predicate & (col("i32") > -40 + bound)
        self.run_both(predicate)

    def test_empty_and_all_rejected(self):
        empty = ma.table(self.arrow.slice(0, 0))
        self.assertEqual(empty.filter((col("i32") > 0) & col("sure"), execution="gpu").num_rows, 0)
        self.assertEqual(self.run_both((col("i32") > 100) & col("sure")).num_rows, 0)


if __name__ == "__main__":
    unittest.main()
