"""Preserve the join validation policy that Polars 1.44.2 omits from its Python IR."""

import polars as pl


def install_join_witness(traverser, plan):
    """Keep the original join and its validator, replacing its inputs with three rows.

    The fused kernel has already checked uniqueness of the matchable dimension
    keys. Two identical left keys and one matching right key then distinguish
    joins requiring unique left keys (1:1, 1:m) from those accepting duplicates
    (m:1, m:m). Replacing the immediate input to the join bypasses even a
    filter with an Int64.max threshold. The caller retains the real GPU result.
    """
    root = traverser.get_node()
    try:
        for index, values in ((plan.fact_input_node, [1, 1]),
                              (plan.dimension_input_node, [1])):
            traverser.set_node(index)
            schema = traverser.get_schema()
            rows = pl.DataFrame({name: values for name in schema}, schema=schema)

            def synthetic_rows(columns, predicate, n_rows, _should_time, *, rows=rows):
                if predicate is not None or n_rows is not None:
                    raise ValueError("unexpected predicate or slice in join validation probe")
                return rows if columns is None else rows.select(columns)

            traverser.set_udf(synthetic_rows)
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
