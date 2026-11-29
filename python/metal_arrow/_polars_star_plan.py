"""Find the star aggregation inside an optimized plan on the qualified Polars IR."""

from dataclasses import dataclass

import polars as pl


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

    @property
    def signature(self):
        """Everything that must agree when the same query is planned a second time."""
        return (self.on, self.amount, self.region, self.threshold, self.aggregate_outputs,
                self.group_slice, self.finish)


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
                # Polars does not expose every IR node and expression to Python
                # (NotImplementedError). A view that differs from what the
                # matcher expects can fail in other ways. Either way Polars
                # executes the query, so the error must not reach the user.
                if rejected is None:
                    rejected = UnsupportedPlan(
                        "Polars cannot expose this plan" if isinstance(error, NotImplementedError)
                        else f"cannot inspect the aggregation ({type(error).__name__}: {error})")
                    rejected.__cause__ = error
        above.append(current)
        index = inputs[0]


def _match(traverser, group_node, group, above, lf):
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

    # The original qualified query sorts the groups by region, ascending with
    # nulls last, and does nothing else. The engine finishes it in one pass.
    if not above:
        finish = "return"
    elif len(above) == 1 and _sorts_ascending_nulls_last(traverser, above[0], region):
        finish = "sort"
    else:
        finish = "polars"

    traverser.set_node(group.input)
    below = traverser.view_current_node()
    if isinstance(below, ir.Filter):
        # A sort by region with a row limit above the aggregation prunes
        # regions here once it knows its cutoff. The limit still applies above,
        # so the filter never changes the result.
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
            # Files are qualified for the sorted query only. Letting Polars finish
            # another ending takes a second planning pass, which lists the files
            # and reads their metadata again.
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

    # Verify the effective scan schemas, rather than merely finding names in
    # the original frames. A left-side column can shadow the dimension region.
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
