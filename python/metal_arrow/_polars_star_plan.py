"""Find the star aggregation inside an optimized plan on the qualified Polars IR."""

from dataclasses import dataclass
import struct

import polars as pl

from . import _ffi

_INT_KEY_DTYPES = (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64)
_NUMERIC_DTYPES = (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64)
_FLOAT_DTYPES = (pl.Float32, pl.Float64)
_SIGNED_DTYPES = (pl.Int32, pl.Int64)
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_U32_MAX = (1 << 32) - 1
_MAX_STAR_AGGS = 8
_MAX_EXPR_NODES = 64


class UnsupportedPlan(ValueError):
    """The stock engine must execute this plan."""


@dataclass(frozen=True, eq=False)
class StarPlan:
    fact: pl.DataFrame | pl.LazyFrame
    dimension: pl.DataFrame | pl.LazyFrame
    on: str
    amount: str
    region: str
    threshold: int
    aggregate_outputs: tuple[tuple[str, str], ...]  # (fused result column, requested name)
    fact_input_node: int
    dimension_input_node: int
    group_node: int
    group_slice: tuple[int, int] | None  # a head/tail/slice that Polars pushed into the aggregation
    # What the query does with the groups: "return" them as they are, "sort" them by
    # region ascending with nulls last, or hand them to the "polars" nodes above.
    finish: str


@dataclass(frozen=True, eq=False)
class StarExprPlan:
    """Generalized star join + expression aggregation plan (Wave 3C S3)."""
    fact: pl.DataFrame
    dimension: pl.DataFrame
    fact_cols: tuple[str, ...]
    dim_cols: tuple[str, ...]
    on: str
    dim_on: str
    region: str
    region_output_name: str
    how: str  # "left" or "inner"
    nodes: tuple[tuple[int, int, int, int], ...]  # (op, lhs, rhs, scalar_bits)
    predicate_node: int  # -1 for unfiltered
    pred_polars_expr: pl.Expr | None
    aggs: tuple[tuple[int, int, str, pl.DataType], ...]  # (agg_op, node_idx, alias, expected_dtype)
    fact_input_node: int
    dimension_input_node: int
    group_node: int
    group_slice: tuple[int, int] | None
    finish: str  # "return", "sort", or "polars"


def match_star(traverser, lf=None):
    """Find the star aggregation without changing the plan or retaining its traverser.

    The search starts at the plan root and descends through nodes with one
    input, so Polars can still execute whatever sits above the aggregation.
    1.44.2 does not expose join cardinality validation in the IR. The caller
    must check that separately before replacing a matched plan.
    """
    if pl.__version__ != "1.44.2" or traverser.version() != (14, 7):
        raise UnsupportedPlan("unsupported Polars plan version")

    root = traverser.get_node()
    try:
        return _find(traverser, root, lf)
    finally:
        traverser.set_node(root)


def _find(traverser, root, lf):
    from polars._plr import _ir_nodes as ir

    above = []  # nodes between the plan root and the candidate aggregation, root first
    rejected = None  # why the aggregation nearest the root does not qualify
    index = root
    while True:
        traverser.set_node(index)
        inputs = traverser.get_inputs()
        if len(inputs) != 1:
            # Joins, unions and scans end the search. They are never viewed here.
            raise rejected or UnsupportedPlan("no grouped aggregation at the end of the query")
        try:
            current = traverser.view_current_node()
        except NotImplementedError:
            # Polars does not expose every IR node to Python, e.g. a Python
            # map_batches. It runs on the node's input whoever produced it.
            current = None
        except Exception as error:
            # This search visits nodes of every collected query. A node whose
            # Python view fails must not fail a query that Polars can execute.
            raise rejected or UnsupportedPlan("Polars cannot expose this plan") from error
        if isinstance(current, ir.Sink):
            raise UnsupportedPlan("Polars executes sinks")
        if isinstance(current, ir.GroupBy):
            try:
                return _match(traverser, index, current, above, lf)
            except UnsupportedPlan as error:
                rejected = rejected or error
            except Exception as error:
                if rejected is None:
                    rejected = UnsupportedPlan(
                        "Polars cannot expose this plan" if isinstance(error, NotImplementedError)
                        else f"cannot inspect the aggregation ({type(error).__name__}: {error})")
                    rejected.__cause__ = error
        above.append(current)
        index = inputs[0]


def _match(traverser, group_node, group, above, lf):
    try:
        return _match_fast(traverser, group_node, group, above, lf)
    except UnsupportedPlan as fast_error:
        try:
            return _match_expr(traverser, group_node, group, above)
        except UnsupportedPlan:
            raise fast_error from None


def _match_fast(traverser, group_node, group, above, lf):
    """Match the narrow Int64 Left `amount > c` fast path (ma_chunked_fused_star_i64)."""
    from polars._plr import _expr_nodes as expr, _ir_nodes as ir

    def node(index, kind):
        traverser.set_node(index)
        current = traverser.view_current_node()
        if not isinstance(current, kind):
            raise UnsupportedPlan(f"expected {kind.__name__}, found {type(current).__name__}")
        return current

    def column(index):
        value = traverser.view_expression(index)
        if not isinstance(value, expr.Column):
            raise UnsupportedPlan("expected a plain column expression")
        return value.name

    def single_column(expressions):
        if len(expressions) != 1:
            raise UnsupportedPlan("expected a single key")
        key = expressions[0]
        name = column(key.node)
        if name != key.output_name:
            raise UnsupportedPlan("aliased key")
        return name

    def scan(index, on, value):
        source = node(index, ir.DataFrameScan)
        schema = traverser.get_schema()
        if (source.selection is not None or schema != {on: pl.Int64, value: pl.Int64}
                or (source.projection is not None and list(source.projection) != list(schema))):
            raise UnsupportedPlan("expected two projected Int64 input columns and no scan predicate")
        return pl.DataFrame._from_pydf(source.df)

    traverser.set_node(group_node)
    output_schema = traverser.get_schema()
    group_options = group.options
    region = single_column(group.keys)
    if (group.maintain_order or group.apply
            or group_options.dynamic is not None or group_options.rolling is not None):
        raise UnsupportedPlan("unsupported grouping options")
    group_slice = group_options.slice
    aggregate_outputs = []
    measures = set()
    for agg in group.aggs:
        value = traverser.view_expression(agg.node)
        if isinstance(value, expr.Len):
            source = "rows"
        elif isinstance(value, expr.Agg) and len(value.arguments) == 1:
            if value.name == "sum" and value.options is None:
                source = "revenue"
            elif value.name == "count" and value.options is False:
                source = "valid"
            else:
                raise UnsupportedPlan("unsupported measure aggregation")
            measures.add(column(value.arguments[0]))
        else:
            raise UnsupportedPlan("expected len, count or sum of a plain column")
        aggregate_outputs.append((source, agg.output_name))

    sources = tuple(source for source, _ in aggregate_outputs)
    if sources not in (("revenue",), ("revenue", "rows"), ("rows", "revenue"), ("rows", "valid", "revenue")):
        raise UnsupportedPlan("unsupported star aggregate combination")
    if len(measures) != 1:
        raise UnsupportedPlan("count and sum must use the same measure")
    amount, = measures
    output_names = (region, *(alias for _, alias in aggregate_outputs))
    index_type = pl.get_index_type()
    output_types = (pl.Int64, *(pl.Int64 if source == "revenue" else index_type for source in sources))
    if (len(set(output_names)) != len(output_names) or tuple(output_schema) != output_names
            or tuple(output_schema.values()) != output_types
            or region in ("rows", "valid", "revenue")):
        raise UnsupportedPlan("unsupported aggregate output schema")

    if not above:
        finish = "return"
    elif len(above) == 1 and _sorts_ascending_nulls_last(traverser, above[0], region):
        finish = "sort"
    else:
        finish = "polars"

    traverser.set_node(group.input)
    below = traverser.view_current_node()
    if isinstance(below, ir.Filter):
        pruning = traverser.view_expression(below.predicate.node)
        if (not isinstance(pruning, expr.Function) or pruning.function_data[0] != "dynamic_pred"
                or [column(argument) for argument in pruning.input] != [region]):
            raise UnsupportedPlan("unsupported filter between the join and the aggregation")
        below = node(below.input, ir.SimpleProjection)
    elif not isinstance(below, ir.SimpleProjection):
        raise UnsupportedPlan(f"expected SimpleProjection, found {type(below).__name__}")
    if traverser.get_schema() != {region: pl.Int64, amount: pl.Int64}:
        raise UnsupportedPlan("unsupported group input projection")
    join = node(below.input, ir.Join)
    if join.options != ("Left", False, None, "_right", True, "none"):
        raise UnsupportedPlan("unsupported left join options")
    on = single_column(join.left_on)
    if single_column(join.right_on) != on or len({on, region, amount}) != 3:
        raise UnsupportedPlan("expected distinct, unambiguous measure, join and group columns")

    traverser.set_node(join.input_left)
    selected = traverser.view_current_node()
    file_scan = isinstance(selected, ir.Scan)
    if file_scan:
        if len(aggregate_outputs) == 3 or selected.scan_type[0] != "parquet" or selected.predicate is None:
            raise UnsupportedPlan("unsupported file-backed star query")
        if finish != "sort" or group_slice is not None:
            raise UnsupportedPlan("expected a directly sorted Parquet star query")
    elif not isinstance(selected, ir.Filter):
        raise UnsupportedPlan("expected a filtered fact input")
    predicate = traverser.view_expression(selected.predicate.node)
    if (not isinstance(predicate, expr.BinaryExpr) or predicate.op != expr.Operator.Gt
            or column(predicate.left) != amount):
        raise UnsupportedPlan("expected a strict greater-than filter on the aggregate measure")
    literal = traverser.view_expression(predicate.right)
    if not isinstance(literal, expr.Literal) or literal.dtype != pl.Int64 or type(literal.value) is not int:
        raise UnsupportedPlan("expected an Int64 threshold")

    if file_scan:
        from ._polars_parquet import parquet_inputs

        fact_schema = traverser.get_schema()
        right = node(join.input_right, ir.Scan)
        dim_schema = traverser.get_schema()
        if (fact_schema != {on: pl.Int64, amount: pl.Int64} or dim_schema != {on: pl.Int64, region: pl.Int64}
                or right.scan_type[0] != "parquet" or right.predicate is not None
                or selected.hive_parts is not None or right.hive_parts is not None):
            raise UnsupportedPlan("expected two projected local Parquet inputs")
        fact, dimension = parquet_inputs(lf, selected, right, list(fact_schema), list(dim_schema), amount, literal.value)
    else:
        fact = scan(selected.input, on, amount)
        dimension = scan(join.input_right, on, region)
    return StarPlan(fact, dimension, on, amount, region, literal.value, tuple(aggregate_outputs),
                    join.input_left, join.input_right, group_node, group_slice, finish)


class _DagBuilder:
    """Allowlisted Polars IR expression translator targeting ma_expr_node (MA_OVERFLOW_WRAP)."""

    def __init__(self, traverser, col_map):
        self._traverser = traverser
        # col_name -> (combined_col_idx, dtype)
        self._col_map = col_map
        self.nodes = []
        self._col_cache = {}
        self.has_col = False

    def _add(self, op, lhs=-1, rhs=-1, scalar_bits=0):
        if len(self.nodes) >= _MAX_EXPR_NODES:
            raise UnsupportedPlan("expression DAG exceeds S3 node limit")
        idx = len(self.nodes)
        self.nodes.append((op, lhs, rhs, scalar_bits))
        return idx

    def translate(self, expr_idx, *, build_pl=False):
        from polars._plr import _expr_nodes as expr

        ve = self._traverser.view_expression(expr_idx)
        if isinstance(ve, expr.Column):
            entry = self._col_map.get(ve.name)
            if entry is None:
                raise UnsupportedPlan(f"unmapped column {ve.name!r}")
            self.has_col = True
            cidx, dt = entry
            nidx = self._col_cache.get(cidx)
            if nidx is None:
                nidx = self._add(_ffi.EXPR_COLUMN, cidx, -1, 0)
                self._col_cache[cidx] = nidx
            return nidx, dt, (pl.col(ve.name) if build_pl else None)

        if isinstance(ve, expr.Literal):
            dt, val = ve.dtype, ve.value
            if val is None:
                raise UnsupportedPlan("null literal unsupported")
            if dt == pl.Boolean and type(val) is bool:
                return (self._add(_ffi.EXPR_SCALAR_BOOL, -1, -1, 1 if val else 0),
                        pl.Boolean, (pl.lit(val, dtype=pl.Boolean) if build_pl else None))
            if dt == pl.Int64 and type(val) is int and _I64_MIN <= val <= _I64_MAX:
                return (self._add(_ffi.EXPR_SCALAR_INT64, -1, -1, val & 0xFFFFFFFFFFFFFFFF),
                        pl.Int64, (pl.lit(val, dtype=pl.Int64) if build_pl else None))
            if dt == pl.Int32 and type(val) is int and _I32_MIN <= val <= _I32_MAX:
                s64 = self._add(_ffi.EXPR_SCALAR_INT64, -1, -1, val & 0xFFFFFFFFFFFFFFFF)
                c32 = self._add(_ffi.EXPR_CAST_INT32, s64, -1, 0)
                return c32, pl.Int32, (pl.lit(val, dtype=pl.Int32) if build_pl else None)
            if dt == pl.UInt32 and type(val) is int and 0 <= val <= _U32_MAX:
                return (self._add(_ffi.EXPR_SCALAR_INT64, -1, -1, val),
                        pl.UInt32, (pl.lit(val, dtype=pl.UInt32) if build_pl else None))
            if dt == pl.UInt64 and type(val) is int and 0 <= val <= _I64_MAX:
                return (self._add(_ffi.EXPR_SCALAR_INT64, -1, -1, val),
                        pl.UInt64, (pl.lit(val, dtype=pl.UInt64) if build_pl else None))
            if dt == pl.Float64 and isinstance(val, (int, float)) and type(val) is not bool:
                bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
                return (self._add(_ffi.EXPR_SCALAR_FLOAT64, -1, -1, bits),
                        pl.Float64, (pl.lit(float(val), dtype=pl.Float64) if build_pl else None))
            if dt == pl.Float32 and isinstance(val, (int, float)) and type(val) is not bool:
                bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
                s64 = self._add(_ffi.EXPR_SCALAR_FLOAT64, -1, -1, bits)
                c32 = self._add(_ffi.EXPR_CAST_FLOAT32, s64, -1, 0)
                return c32, pl.Float32, (pl.lit(float(val), dtype=pl.Float32) if build_pl else None)
            raise UnsupportedPlan(f"unsupported literal dtype {dt}")

        if isinstance(ve, expr.BinaryExpr):
            op = ve.op
            li, lt, lp = self.translate(ve.left, build_pl=build_pl)
            ri, rt, rp = self.translate(ve.right, build_pl=build_pl)
            # Detect whether either child is an untyped unsigned literal emitted as SCALAR_INT64.
            l_lit_u = isinstance(self._traverser.view_expression(ve.left), expr.Literal) and lt in (pl.UInt32, pl.UInt64)
            r_lit_u = isinstance(self._traverser.view_expression(ve.right), expr.Literal) and rt in (pl.UInt32, pl.UInt64)

            cmp_map = {
                expr.Operator.Eq: (_ffi.EXPR_EQ, lambda a, b: a == b),
                expr.Operator.NotEq: (_ffi.EXPR_NE, lambda a, b: a != b),
                expr.Operator.Lt: (_ffi.EXPR_LT, lambda a, b: a < b),
                expr.Operator.LtEq: (_ffi.EXPR_LE, lambda a, b: a <= b),
                expr.Operator.Gt: (_ffi.EXPR_GT, lambda a, b: a > b),
                expr.Operator.GtEq: (_ffi.EXPR_GE, lambda a, b: a >= b),
            }
            if op in cmp_map:
                if lt != rt:
                    raise UnsupportedPlan("mismatched comparison operand dtypes")
                # Polars float comparisons use total ordering (NaN == NaN, NaN > +inf),
                # whereas ma_expr_node uses IEEE-754 ordering.
                if lt in _FLOAT_DTYPES:
                    raise UnsupportedPlan("floating-point comparison NaN ordering differs from Polars")
                # Mixed signed SCALAR_INT64 vs UInt64 is rejected by promote_numeric in C++.
                if lt == pl.UInt64 and (l_lit_u or r_lit_u):
                    raise UnsupportedPlan("UInt64 literal comparison requires unsigned literal op")
                ma_op, fn = cmp_map[op]
                return self._add(ma_op, li, ri, 0), pl.Boolean, (fn(lp, rp) if build_pl else None)

            bool_map = {
                expr.Operator.And: (_ffi.EXPR_AND, lambda a, b: a & b),
                expr.Operator.LogicalAnd: (_ffi.EXPR_AND, lambda a, b: a & b),
                expr.Operator.Or: (_ffi.EXPR_OR, lambda a, b: a | b),
                expr.Operator.LogicalOr: (_ffi.EXPR_OR, lambda a, b: a | b),
            }
            if op in bool_map:
                if lt != pl.Boolean or rt != pl.Boolean:
                    raise UnsupportedPlan("boolean operator requires Boolean operands")
                ma_op, fn = bool_map[op]
                return self._add(ma_op, li, ri, 0), pl.Boolean, (fn(lp, rp) if build_pl else None)

            arith_map = {
                expr.Operator.Plus: (_ffi.EXPR_ADD, lambda a, b: a + b),
                expr.Operator.Minus: (_ffi.EXPR_SUB, lambda a, b: a - b),
                expr.Operator.Multiply: (_ffi.EXPR_MUL, lambda a, b: a * b),
            }
            if op in arith_map:
                if lt != rt or lt not in _NUMERIC_DTYPES:
                    raise UnsupportedPlan("unsupported arithmetic operand dtypes")
                if l_lit_u or r_lit_u:
                    # SCALAR_INT64 promotes UInt32 -> Int64 and rejects UInt64.
                    raise UnsupportedPlan("unsigned literal arithmetic unsupported")
                ma_op, fn = arith_map[op]
                return self._add(ma_op, li, ri, 0), lt, (fn(lp, rp) if build_pl else None)

            if op == expr.Operator.TrueDivide and lt == rt and lt in _FLOAT_DTYPES:
                return self._add(_ffi.EXPR_DIV, li, ri, 0), lt, ((lp / rp) if build_pl else None)

            raise UnsupportedPlan(f"unsupported binary operator {op}")

        if isinstance(ve, expr.Function):
            fdata = ve.function_data
            if fdata == (expr.BooleanFunction.IsNull,) and len(ve.input) == 1:
                ci, _, cp = self.translate(ve.input[0], build_pl=build_pl)
                return self._add(_ffi.EXPR_IS_NULL, ci, -1, 0), pl.Boolean, (cp.is_null() if build_pl else None)
            if fdata == (expr.BooleanFunction.IsNotNull,) and len(ve.input) == 1:
                ci, _, cp = self.translate(ve.input[0], build_pl=build_pl)
                return self._add(_ffi.EXPR_IS_VALID, ci, -1, 0), pl.Boolean, (cp.is_not_null() if build_pl else None)
            if fdata == (expr.BooleanFunction.Not,) and len(ve.input) == 1:
                ci, ct, cp = self.translate(ve.input[0], build_pl=build_pl)
                if ct != pl.Boolean:
                    raise UnsupportedPlan("NOT requires Boolean operand")
                return self._add(_ffi.EXPR_NOT, ci, -1, 0), pl.Boolean, ((~cp) if build_pl else None)
            if fdata == ("negate",) and len(ve.input) == 1:
                ci, ct, cp = self.translate(ve.input[0], build_pl=build_pl)
                if ct not in (*_SIGNED_DTYPES, *_FLOAT_DTYPES):
                    raise UnsupportedPlan("negate requires signed integer or float")
                return self._add(_ffi.EXPR_NEG, ci, -1, 0), ct, ((-cp) if build_pl else None)
            if fdata == ("coalesce",) and len(ve.input) == 2:
                li, lt, lp = self.translate(ve.input[0], build_pl=build_pl)
                ri, rt, rp = self.translate(ve.input[1], build_pl=build_pl)
                if lt != rt or lt in (pl.UInt32, pl.UInt64):
                    raise UnsupportedPlan("unsupported coalesce operand dtypes")
                return (self._add(_ffi.EXPR_COALESCE, li, ri, 0), lt,
                        (pl.coalesce([lp, rp]) if build_pl else None))
            raise UnsupportedPlan(f"unsupported function {fdata!r}")

        if isinstance(ve, expr.Cast):
            ci, ct, cp = self.translate(ve.expr, build_pl=build_pl)
            target = ve.dtype
            # Allow strictly lossless non-erroring casts matching Polars semantics.
            if target == pl.Int64 and ct in (pl.Int32, pl.UInt32, pl.Int64):
                return self._add(_ffi.EXPR_CAST_INT64, ci, -1, 0), pl.Int64, (cp.cast(pl.Int64) if build_pl else None)
            if target == pl.Float64 and ct in _NUMERIC_DTYPES:
                return (self._add(_ffi.EXPR_CAST_FLOAT64, ci, -1, 0), pl.Float64,
                        (cp.cast(pl.Float64) if build_pl else None))
            if target == pl.Float32 and ct in _NUMERIC_DTYPES:
                return (self._add(_ffi.EXPR_CAST_FLOAT32, ci, -1, 0), pl.Float32,
                        (cp.cast(pl.Float32) if build_pl else None))
            raise UnsupportedPlan(f"unsupported cast {ct} -> {target}")

        if isinstance(ve, expr.Ternary):
            ci, ct, cp = self.translate(ve.predicate, build_pl=build_pl)
            ti, tt, tp = self.translate(ve.truthy, build_pl=build_pl)
            fi, ft, fp = self.translate(ve.falsy, build_pl=build_pl)
            if ct != pl.Boolean or tt != ft or tt in (pl.UInt32, pl.UInt64):
                raise UnsupportedPlan("unsupported ternary dtypes")
            # Polars when(cond).then(t).otherwise(f) routes NULL cond to `f`, whereas
            # MA_EXPR_IF_ELSE propagates NULL cond to NULL; coalesce NULL cond to False.
            false_idx = self._add(_ffi.EXPR_SCALAR_BOOL, -1, -1, 0)
            ci_nonnull = self._add(_ffi.EXPR_COALESCE, ci, false_idx, 0)
            return (self._add(_ffi.EXPR_IF_ELSE, ci_nonnull, ti, fi), tt,
                    (pl.when(cp).then(tp).otherwise(fp) if build_pl else None))

        raise UnsupportedPlan(f"unsupported expression node {type(ve).__name__}")


def _match_expr(traverser, group_node, group, above):
    """Match generalized star joins (i32/i64/u32/u64, Inner/Left, allowlisted ASTs, min/max/count/sum/len)."""
    from polars._plr import _expr_nodes as expr, _ir_nodes as ir

    def view_node(index):
        traverser.set_node(index)
        return traverser.view_current_node()

    def single_col_expr(expressions, *, allow_alias=False):
        if len(expressions) != 1:
            raise UnsupportedPlan("expected a single key")
        item = expressions[0]
        ve = traverser.view_expression(item.node)
        if not isinstance(ve, expr.Column):
            raise UnsupportedPlan("expected a plain column key")
        if not allow_alias and ve.name != item.output_name:
            raise UnsupportedPlan("aliased key")
        return ve.name, item.output_name

    traverser.set_node(group_node)
    output_schema = traverser.get_schema()
    group_options = group.options
    if (group.maintain_order or group.apply
            or group_options.dynamic is not None or group_options.rolling is not None):
        raise UnsupportedPlan("unsupported grouping options")
    if not group.aggs or len(group.aggs) > _MAX_STAR_AGGS:
        raise UnsupportedPlan("unsupported aggregate count")
    region_post, region_out = single_col_expr(group.keys, allow_alias=True)
    group_slice = group_options.slice

    if not above:
        finish = "return"
    elif len(above) == 1 and _sorts_ascending_nulls_last(traverser, above[0], region_out):
        finish = "sort"
    else:
        finish = "polars"

    # Walk down optional dynamic_pred Filter and SimpleProjection above Join.
    cur_idx = group.input
    below = view_node(cur_idx)
    if isinstance(below, ir.Filter):
        pruning = traverser.view_expression(below.predicate.node)
        if (not isinstance(pruning, expr.Function) or pruning.function_data[0] != "dynamic_pred"
                or len(pruning.input) != 1):
            raise UnsupportedPlan("unsupported filter between join and aggregation")
        pcol = traverser.view_expression(pruning.input[0])
        if not isinstance(pcol, expr.Column) or pcol.name != region_post:
            raise UnsupportedPlan("unsupported filter between join and aggregation")
        cur_idx = below.input
        below = view_node(cur_idx)
    if isinstance(below, ir.SimpleProjection):
        cur_idx = below.input
        below = view_node(cur_idx)
    if not isinstance(below, ir.Join):
        raise UnsupportedPlan(f"expected Join, found {type(below).__name__}")
    join = below

    if len(join.options) != 6:
        raise UnsupportedPlan("unsupported join options tuple")
    how_raw, nulls_equal, jslice, suffix, coalesce, maintain_order = join.options
    if how_raw not in ("Left", "Inner") or nulls_equal or jslice is not None or not coalesce or maintain_order != "none":
        raise UnsupportedPlan("unsupported join options")
    how = "left" if how_raw == "Left" else "inner"
    on, _ = single_col_expr(join.left_on)
    dim_on, _ = single_col_expr(join.right_on)

    # Inspect right (dimension) input: optional SimpleProjection -> unfiltered DataFrameScan.
    dim_idx = join.input_right
    dim_node = view_node(dim_idx)
    dim_join_schema = dict(traverser.get_schema())
    while isinstance(dim_node, ir.SimpleProjection):
        dim_idx = dim_node.input
        dim_node = view_node(dim_idx)
    if not isinstance(dim_node, ir.DataFrameScan) or dim_node.selection is not None:
        raise UnsupportedPlan("expected unfiltered DataFrameScan for dimension")
    dim_scan_schema = dict(traverser.get_schema())
    if dim_node.projection is not None and list(dim_node.projection) != list(dim_scan_schema):
        raise UnsupportedPlan("unexpected dimension projection")
    if not all(dt in _NUMERIC_DTYPES for dt in dim_join_schema.values()):
        raise UnsupportedPlan("unsupported dimension column dtype")
    dim_df = pl.DataFrame._from_pydf(dim_node.df)

    # Inspect left (fact) input: optional SimpleProjection -> optional Filter -> optional SimpleProjection -> DataFrameScan.
    left_idx = join.input_left
    left_node = view_node(left_idx)
    fact_join_schema = dict(traverser.get_schema())
    if not all(dt in _NUMERIC_DTYPES for dt in fact_join_schema.values()):
        raise UnsupportedPlan("unsupported fact join column dtype")
    while isinstance(left_node, ir.SimpleProjection):
        left_idx = left_node.input
        left_node = view_node(left_idx)
    pred_expr_idx = None
    if isinstance(left_node, ir.Filter):
        pred_expr_idx = left_node.predicate.node
        left_idx = left_node.input
        left_node = view_node(left_idx)
        while isinstance(left_node, ir.SimpleProjection):
            left_idx = left_node.input
            left_node = view_node(left_idx)
    if not isinstance(left_node, ir.DataFrameScan) or left_node.selection is not None:
        raise UnsupportedPlan("expected unfiltered DataFrameScan for fact")
    fact_scan_schema = dict(traverser.get_schema())
    if left_node.projection is not None and list(left_node.projection) != list(fact_scan_schema):
        raise UnsupportedPlan("unexpected fact projection")
    if not all(dt in (*_NUMERIC_DTYPES, pl.Boolean) for dt in fact_scan_schema.values()):
        raise UnsupportedPlan("unsupported fact scan column dtype")
    fact_df = pl.DataFrame._from_pydf(left_node.df)

    # Verify join key types match and are in {Int32, Int64, UInt32, UInt64}.
    fk_dt = fact_scan_schema.get(on)
    dk_dt = dim_join_schema.get(dim_on)
    if fk_dt not in _INT_KEY_DTYPES or fk_dt != dk_dt:
        raise UnsupportedPlan("unsupported join key dtypes")

    # Map post-join column names cleanly, ensuring region comes strictly from dim (never shadowed by fact).
    fact_cols = tuple(fact_scan_schema.keys())
    dim_cols = tuple(dim_join_schema.keys())
    F = len(fact_cols)
    fact_col_map = {name: (i, fact_scan_schema[name]) for i, name in enumerate(fact_cols)}
    post_col_map = {name: fact_col_map[name] for name in fact_join_schema}
    dim_post_to_orig = {}
    for j, name in enumerate(dim_cols):
        if name == dim_on:
            continue
        post_name = name if name not in fact_join_schema else f"{name}{suffix}"
        if post_name in post_col_map:
            raise UnsupportedPlan("ambiguous post-join column name")
        post_col_map[post_name] = (F + j, dim_join_schema[name])
        dim_post_to_orig[post_name] = name

    if region_post not in dim_post_to_orig:
        raise UnsupportedPlan("group key must come from dimension table")
    region_orig = dim_post_to_orig[region_post]
    reg_dt = dim_join_schema[region_orig]
    if reg_dt not in _INT_KEY_DTYPES:
        raise UnsupportedPlan("unsupported region key dtype")

    # Translate optional fact predicate (strictly fact columns).
    builder = _DagBuilder(traverser, fact_col_map)
    predicate_node = -1
    pred_pl_expr = None
    if pred_expr_idx is not None:
        predicate_node, pdt, pred_pl_expr = builder.translate(pred_expr_idx, build_pl=True)
        if pdt != pl.Boolean:
            raise UnsupportedPlan("fact predicate must be Boolean")

    # Translate aggregate expressions (post-join fact + dim columns).
    builder._col_map = post_col_map
    index_type = pl.get_index_type()
    translated_aggs = []
    out_names = [region_out]
    expected_types = [reg_dt]
    for agg in group.aggs:
        ve = traverser.view_expression(agg.node)
        if isinstance(ve, expr.Len):
            translated_aggs.append((_ffi.AGG_COUNT_ALL, -1, agg.output_name, index_type))
            expected_types.append(index_type)
        elif isinstance(ve, expr.Agg) and len(ve.arguments) == 1:
            builder.has_col = False
            arg_idx, arg_dt, _ = builder.translate(ve.arguments[0], build_pl=False)
            if not builder.has_col:
                raise UnsupportedPlan("column-free literal aggregation evaluates as scalar in Polars")
            if ve.name == "sum" and ve.options is None:
                if arg_dt not in _INT_KEY_DTYPES:
                    raise UnsupportedPlan("sum supports Int32/Int64/UInt32/UInt64 only")
                translated_aggs.append((_ffi.AGG_SUM, arg_idx, agg.output_name, arg_dt))
                expected_types.append(arg_dt)
            elif ve.name == "count" and ve.options is False:
                if arg_dt not in (*_INT_KEY_DTYPES, pl.Boolean):
                    raise UnsupportedPlan("count supports integer/Boolean expressions only")
                translated_aggs.append((_ffi.AGG_COUNT_VALID, arg_idx, agg.output_name, index_type))
                expected_types.append(index_type)
            elif ve.name == "min" and ve.options in (None, False):
                if arg_dt not in _INT_KEY_DTYPES:
                    raise UnsupportedPlan("min supports Int32/Int64/UInt32/UInt64 only")
                translated_aggs.append((_ffi.AGG_MIN, arg_idx, agg.output_name, arg_dt))
                expected_types.append(arg_dt)
            elif ve.name == "max" and ve.options in (None, False):
                if arg_dt not in _INT_KEY_DTYPES:
                    raise UnsupportedPlan("max supports Int32/Int64/UInt32/UInt64 only")
                translated_aggs.append((_ffi.AGG_MAX, arg_idx, agg.output_name, arg_dt))
                expected_types.append(arg_dt)
            else:
                raise UnsupportedPlan(f"unsupported measure aggregation {ve.name!r}")
        else:
            raise UnsupportedPlan(f"unsupported aggregate expression {type(ve).__name__}")
        out_names.append(agg.output_name)

    if (len(set(out_names)) != len(out_names)
            or tuple(output_schema.keys()) != tuple(out_names)
            or tuple(output_schema.values()) != tuple(expected_types)):
        raise UnsupportedPlan("output schema mismatch")

    return StarExprPlan(
        fact=fact_df,
        dimension=dim_df,
        fact_cols=fact_cols,
        dim_cols=dim_cols,
        on=on,
        dim_on=dim_on,
        region=region_orig,
        region_output_name=region_out,
        how=how,
        nodes=tuple(builder.nodes),
        predicate_node=predicate_node,
        pred_polars_expr=pred_pl_expr,
        aggs=tuple(translated_aggs),
        fact_input_node=join.input_left,
        dimension_input_node=join.input_right,
        group_node=group_node,
        group_slice=group_slice,
        finish=finish,
    )


def _sorts_ascending_nulls_last(traverser, node, region):
    from polars._plr import _expr_nodes as expr, _ir_nodes as ir

    if (not isinstance(node, ir.Sort) or node.slice is not None
            or node.sort_options != (False, [True], [False]) or len(node.by_column) != 1):
        return False
    key = node.by_column[0]
    try:
        value = traverser.view_expression(key.node)
    except NotImplementedError:
        return False
    return isinstance(value, expr.Column) and value.name == region == key.output_name
