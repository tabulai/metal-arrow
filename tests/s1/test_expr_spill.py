"""Expressions too large for one GPU stage, against PyArrow and NumPy oracles.

A stage holds at most 64 instructions, 16 registers and 24 inputs, so larger
predicates and projections spill subexpressions into temp stages. Temps must
not add their null counts to status words the host reads back (count_expr's
selected rows, filter_expr's emitted-null check), must not write into the
kernel's chunk table when no status buffer is needed, and must carry
checked-mode errors to the stages reading them, so that if_else and coalesce
guard errors at every expression size (review findings EXPR-0, EXPR-1, EXPR-2
and EXPR-4 of 2026-11-28). Every case runs on the CPU and, with Metal, forced
on the GPU and on the default route, below and above the spill limit.
"""
from pathlib import Path
import sys
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma
from metal_arrow import _ffi as f

C = ma.col
EMIT_NULL_MESSAGE = "emitted null selection would add a null to a non-nullable root field"


def routes():
    return ("cpu", "gpu", None) if ma.get_context().metal else ("cpu", None)


def chain(expr, depth, step=1.0):
    for _ in range(depth):
        expr = expr + step
    return expr


def cdiv(a, b):
    """Integer division truncating toward zero, as the expression engine does."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


class SpilledExpressionTests(unittest.TestCase):
    def gpu_dispatches(self, run):
        """GPU dispatches of run() forced on the GPU (None without Metal)."""
        ctx = ma.get_context()
        if not ctx.metal:
            return None
        before = ctx.counters()["gpu_dispatches"]
        run()
        return ctx.counters()["gpu_dispatches"] - before

    def assert_spills(self, run):
        dispatches = self.gpu_dispatches(run)
        if dispatches is not None:
            self.assertGreater(dispatches, 1, "the expression should spill into a temp stage")

    def test_count_over_more_than_24_nullable_inputs(self):
        # EXPR-0: the spilled prefix sum's null count was added to the count.
        rng = np.random.default_rng(0)
        n = 1000
        cols = {f"c{k}": pa.array(rng.standard_normal(n), mask=rng.random(n) < 0.02) for k in range(30)}
        table = pa.table(cols)
        expr = C("c0")
        total = cols["c0"]
        for k in range(1, 30):
            expr = expr + C(f"c{k}")
            total = pc.add(total, cols[f"c{k}"])
        pred = expr > 0.0
        oracle = pc.sum(pc.greater(total, 0.0).fill_null(False).cast("int64")).as_py()
        self.assertEqual(oracle, 272)
        for route in routes():
            with self.subTest(route=route):
                self.assertEqual(ma.count_expr(table, pred, execution=route), oracle)
                self.assertEqual(ma.filter_expr(table, pred, execution=route).num_rows, oracle)
        self.assertEqual(ma.table(table).count(pred), oracle)
        self.assertEqual(ma.dataset(table).count(pred), oracle)
        self.assertEqual(ma.dataset(table).filter(pred).count(), oracle)
        self.assert_spills(lambda: ma.count_expr(table, pred, execution="gpu"))

    def test_count_over_deep_chains(self):
        # EXPR-0: each spilled stage added its 16 nulls to the count.
        n = 64
        mask = np.zeros(n, dtype=bool)
        mask[::4] = True
        a = pa.array(np.arange(n, dtype=np.float64) - 10.0, mask=mask)
        table = pa.table({"a": a})
        oracle = pc.sum(pc.greater(a, 0.0).fill_null(False).cast("int64")).as_py()
        self.assertEqual(oracle, 40)
        for depth in (10, 70, 140, 200):
            pred = chain(C("a"), depth) > float(depth)
            for route in routes():
                with self.subTest(depth=depth, route=route):
                    self.assertEqual(ma.count_expr(table, pred, execution=route), oracle)
                    for mode in ("drop", "emit_null"):
                        out = ma.filter_expr(table, pred, null_selection=mode, execution=route)
                        # emit_null also keeps the 16 rows whose predicate is null.
                        self.assertEqual(out.num_rows, oracle + (16 if mode == "emit_null" else 0))
            if depth >= 70:
                self.assert_spills(lambda: ma.count_expr(table, pred, execution="gpu"))

    def test_emit_null_into_a_non_nullable_field_after_a_spill(self):
        # EXPR-1: the temps' null counts read as an emitted null row.
        n = 64
        bmask = np.zeros(n, dtype=bool)
        bmask[:16] = True
        schema = pa.schema([pa.field("a", pa.float64()), pa.field("b", pa.float64()),
                            pa.field("rid", pa.int64(), nullable=False)])
        table = pa.table({"a": pa.array(np.ones(n)), "b": pa.array(np.ones(n), mask=bmask),
                          "rid": pa.array(np.arange(n, dtype=np.int64))}, schema=schema)
        for depth in (10, 70, 140):
            positive = chain(C("a") + C("b"), depth) > 0.0
            always = positive | True  # Kleene: valid true on every row
            for route in routes():
                with self.subTest(depth=depth, route=route):
                    out = ma.filter_expr(table, always, null_selection="emit_null", execution=route)
                    self.assertEqual(out.column("rid").to_pylist(), list(range(n)))
                    self.assertEqual(ma.count_expr(table, always, execution=route), n)
                    self.assertEqual(ma.count_expr(table, positive, execution=route), n - 16)
                    # A predicate that is null on some rows still reports them.
                    with self.assertRaises(ma.NativeError) as err:
                        ma.filter_expr(table, positive, null_selection="emit_null", execution=route)
                    self.assertEqual(err.exception.status, f.EINVAL)
                    self.assertIn(EMIT_NULL_MESSAGE, str(err.exception))
            if depth >= 70:
                self.assert_spills(lambda: ma.filter_expr(table, always, null_selection="emit_null", execution="gpu"))

    def test_spills_without_status_words_leave_the_chunk_table_alone(self):
        # EXPR-2: float-only spills with non-nullable results had no status
        # buffer, and the temps' null counts went into the chunk table instead:
        # here the low word of the first input's absent validity address.
        n = 100_000
        bmask = np.zeros(n, dtype=bool)
        bmask[::32] = True
        a = pa.array(np.ones(n))
        b = pa.array(np.ones(n), mask=bmask)
        table = pa.table({"a": a, "b": b})
        self.assertIsNone(table.column("a").chunk(0).buffers()[0])
        for depth in (10, 70):
            deep = chain(C("a") + C("b"), depth)
            expected = pc.coalesce(pc.add(pc.add(a, b), float(depth)), -1.0).to_numpy()
            kept = n - int(bmask.sum())
            for route in routes():
                with self.subTest(depth=depth, route=route):
                    for _ in range(3):
                        got = ma.project(table, {"v": ma.coalesce(deep, -1.0)}, execution=route)
                        np.testing.assert_array_equal(got.column("v").to_numpy(), expected)
                        self.assertEqual(ma.filter_expr(table, deep > 0.0, execution=route).num_rows, kept)
                        self.assertEqual(ma.count_expr(table, deep > 0.0, execution=route), kept)
            if depth == 70:
                self.assert_spills(lambda: ma.project(table, {"v": ma.coalesce(deep, -1.0)}, execution="gpu"))

    def test_guards_drop_unselected_errors_at_every_size(self):
        # EXPR-4: a checked error in an unselected if_else branch raised once
        # the branch spilled into a temp stage. Now errors travel with the
        # temp and the guard drops them, while unguarded errors still raise.
        n = 4096
        a_vals = [row * 3 + 1 for row in range(n)]
        b_vals = [0 if row % 7 == 3 else (row % 5) + 1 for row in range(n)]
        b_mask = [row == 9 for row in range(n)]
        h_vals = [2**62 if row % 11 == 6 else row for row in range(n)]
        table = pa.table({
            "a": pa.chunked_array([a_vals[:1000], a_vals[1000:]], type=pa.int64()),
            "b": pa.chunked_array([pa.array(b_vals, mask=np.array(b_mask), type=pa.int64())]),
            "h": pa.chunked_array([h_vals[:3000], h_vals[3000:]], type=pa.int64()),
        })
        for depth in (0, 40, 57, 70, 140):
            quotient = chain(C("a") / C("b"), depth, 1)
            product = chain(C("h") * 4, depth, 1)
            exprs = {
                "guarded": ma.if_else(C("b") != 0, quotient, -1),
                "guarded_else": ma.if_else(C("b") == 0, -1, quotient),
                "guarded_product": ma.if_else(C("h") < 100_000, product, 0),
                "fallback": ma.coalesce(C("a"), quotient),
            }
            expected = {
                "guarded": [None if m else (cdiv(a, b) + depth if b else -1)
                            for a, b, m in zip(a_vals, b_vals, b_mask)],
                "guarded_product": [h * 4 + depth if h < 100_000 else 0 for h in h_vals],
                "fallback": a_vals,
            }
            expected["guarded_else"] = expected["guarded"]
            positive = (exprs["guarded"] > 0) & (exprs["guarded_product"] > 0)
            oracle = sum(1 for g, p in zip(expected["guarded"], expected["guarded_product"])
                         if g is not None and g > 0 and p > 0)
            for route in routes():
                with self.subTest(depth=depth, route=route):
                    out = ma.project(table, exprs, overflow="checked", execution=route)
                    for name, values in expected.items():
                        self.assertEqual(out.column(name).to_pylist(), values, name)
                    self.assertEqual(ma.count_expr(table, positive, execution=route), oracle)
                    for mode in ("drop", "emit_null"):
                        rows = ma.filter_expr(table, positive, null_selection=mode, execution=route).num_rows
                        self.assertEqual(rows, oracle + (1 if mode == "emit_null" else 0))
                    for run in (lambda: ma.project(table, {"q": quotient}, execution=route),
                                lambda: ma.filter_expr(table, quotient > 0, execution=route),
                                lambda: ma.count_expr(table, quotient > 0, execution=route)):
                        with self.assertRaises(ma.NativeError) as err:
                            run()
                        self.assertEqual(err.exception.status, f.EINVAL)
                        self.assertIn("integer division by zero", str(err.exception))
                    with self.assertRaises(ma.NativeError) as err:
                        ma.project(table, {"q": product}, execution=route)
                    self.assertEqual(err.exception.status, f.EOVERFLOW)
                    wrapped = ma.project(table, {"q": quotient}, overflow="wrap", execution=route)
                    self.assertEqual(wrapped.column("q").null_count, sum(1 for b in b_vals if b == 0) + 1)
            if depth >= 70:
                self.assert_spills(lambda: ma.project(table, exprs, execution="gpu"))

    def test_first_failing_output_stage_reports_its_error(self):
        # Outputs that do not fit one stage run in several; when two of them
        # fail on different rows, every route reports the first stage's error.
        n = 64
        a = np.arange(1, n + 1, dtype=np.int64)
        a[40] = 2**62
        b = np.ones(n, dtype=np.int64)
        b[5] = 0
        table = pa.table({"a": a, "b": b})
        for first, status in (("overflow", f.EOVERFLOW), ("division", f.EINVAL)):
            exprs = {f"o{k}": C("a") + k for k in range(20)}
            exprs["o0"], exprs["o19"] = ((C("a") * 4, C("a") / C("b")) if first == "overflow"
                                         else (C("a") / C("b"), C("a") * 4))
            for route in routes():
                with self.subTest(first=first, route=route):
                    with self.assertRaises(ma.NativeError) as err:
                        ma.project(table, exprs, execution=route)
                    self.assertEqual(err.exception.status, status)


if __name__ == "__main__":
    unittest.main()
