"""Preserve the join validation policy that Polars 1.44.2 omits from its Python IR."""

import polars as pl


def install_join_inputs(traverser, plan, *, validation_only):
    """Keep the original join and validation after the file readers or fused call ran.

    The fused kernel checks matchable dimension keys. On success two equal left keys
    and one right key distinguish joins requiring unique left keys (1:1, 1:m) from
    those accepting duplicates. On file-backed fallback, pass the actual projected
    and filtered inputs to the join so Polars need not read the files a second time.
    """
    root = traverser.get_node()
    try:
        for index, rows, probes in ((plan.fact_input_node, plan.fact, [1, 1]),
                                    (plan.dimension_input_node, plan.dimension, [1])):
            traverser.set_node(index)
            if validation_only:
                schema = traverser.get_schema()
                rows = pl.DataFrame({name: probes for name in schema}, schema=schema)

            def read_rows(columns, predicate, n_rows, _should_time, *, rows=rows):
                if predicate is not None or n_rows is not None:
                    raise ValueError("unexpected predicate or slice in a materialized join input")
                return rows if columns is None else rows.select(columns)

            traverser.set_udf(read_rows)
    finally:
        traverser.set_node(root)


def left_keys_are_unique(plan):
    """Check a 1:1 or 1:m validation failure using the actual filtered left keys.

    Polars' nulls_equal=False joins ignore null keys when checking cardinality.
    Every other key must be unique even if it does not occur in the dimension.
    """
    selected = plan.fact.get_column(plan.amount) > plan.threshold
    keys = plan.fact.get_column(plan.on).filter(selected).drop_nulls()
    return keys.n_unique() == len(keys)
