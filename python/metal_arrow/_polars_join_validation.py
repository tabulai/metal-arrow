"""Preserve the join validation policy that Polars 1.44.2 omits from its Python IR.

The readers installed here never report timings. Polars asks a Python scan for
them only in a profiled run, and MetalEngine leaves such a run unchanged:
`LazyFrame.profile` does not call an engine's `collect`, and the engine's plan
callback declines whenever Polars passes it a profiling duration.
"""

import polars as pl


def install_join_inputs(traverser, plan, *, validation_only):
    """Keep the original join and validation after the file readers or fused call ran.

    In validation-only mode, the real filtered fact keys repeat and the fused
    kernel checked the dimension keys for uniqueness. Two equal left keys
    and one right key preserve that cardinality for every validation mode.
    On file-backed fallback, reuse the projected and filtered inputs so Polars
    need not read the files a second time.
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


def install_groups(traverser, plan, groups):
    """Put the fused result in place of the aggregation; Polars executes the nodes above it."""
    root = traverser.get_node()
    try:
        traverser.set_node(plan.group_node)

        def read_groups(columns, predicate, n_rows, _should_time):
            # Polars optimized the plan before this replacement, so it cannot
            # push a projection, predicate or row limit into the new leaf.
            if predicate is not None or n_rows is not None:
                raise ValueError("unexpected predicate or slice in a materialized aggregation")
            return groups if columns is None else groups.select(columns)

        traverser.set_udf(read_groups)
    finally:
        traverser.set_node(root)


def left_keys_are_unique(plan, *, fact_filtered):
    """Check the filtered left keys that Polars considers for join validation.

    Polars' nulls_equal=False joins ignore null keys when checking cardinality.
    Every other key must be unique even if it does not occur in the dimension.
    """
    def unique(frame):
        keys = frame.get_column(plan.on)
        if not fact_filtered:
            keys = keys.filter(frame.get_column(plan.amount) > plan.threshold)
        keys = keys.drop_nulls()
        return keys.n_unique() == len(keys)

    # Repeated keys are common in fact tables. Check a prefix first to avoid
    # scanning and hashing the whole input when it already contains a duplicate.
    sample_size = 4096
    if plan.fact.height > sample_size and not unique(plan.fact.head(sample_size)):
        return False
    return unique(plan.fact)
