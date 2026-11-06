"""In-memory peer implementations of the selected H2O db-benchmark questions.

prepare_peer builds an engine-native input once. The returned callable performs
the whole query and materializes its native output each time. peer_to_arrow is
only for validation, outside the timer. The input fixture has no nulls.
"""

import pyarrow as pa
import pyarrow.compute as pc


KEYS = {
    "q1": ["id1"], "q2": ["id1", "id2"], "q3": ["id3"], "q4": ["id4"],
    "q5": ["id6"], "q7": ["id3"], "q8": ["id6"],
    "q10": ["id1", "id2", "id3", "id4", "id5", "id6"],
}
AGGS = {
    "q1": {"v1": "sum"}, "q2": {"v1": "sum"},
    "q3": {"v1": "sum", "v3": "mean"},
    "q4": {"v1": "mean", "v2": "mean", "v3": "mean"},
    "q5": {"v1": "sum", "v2": "sum", "v3": "sum"},
    "q7": {"v1": "max", "v2": "min"},
    "q8": {"v3": "top2"},
    "q10": {"v3": "sum", "count": "count_all"},
}


def _pandas(table, query):
    categories = [name for name in table.column_names if name in ("id1", "id2", "id3")]
    frame = table.to_pandas(categories=categories)
    keys = KEYS[query]

    def run():
        if query == "q8":
            ordered = frame.dropna(subset=["v3"]).sort_values("v3", ascending=False)
            return ordered.groupby(keys, sort=False, dropna=False).head(2).reset_index(drop=True)
        grouped = frame.groupby(keys, sort=False, observed=True, dropna=False, as_index=False)
        if query == "q10":
            return grouped.agg(v3=("v3", "sum"), count=("v3", "size"))
        result = grouped.agg(AGGS[query])
        if query == "q7":
            result["range_v1_v2"] = result.pop("v1") - result.pop("v2")
        return result

    return run


def _polars(table, query):
    import polars as pl

    categories = [name for name in table.column_names if name in ("id1", "id2", "id3")]
    frame = pl.from_arrow(table).with_columns(pl.col(name).cast(pl.Categorical) for name in categories)
    source = frame.lazy()
    keys = KEYS[query]

    def run():
        if query == "q7":
            plan = source.group_by(keys).agg((pl.max("v1") - pl.min("v2")).alias("range_v1_v2"))
        elif query == "q8":
            plan = source.drop_nulls("v3").group_by(keys).agg(pl.col("v3").top_k(2)).explode("v3")
        elif query == "q10":
            plan = source.group_by(keys).agg(pl.sum("v3"), pl.len().alias("count"))
        else:
            plan = source.group_by(keys).agg(
                getattr(pl.col(name), op)() for name, op in AGGS[query].items()
            )
        return plan.collect(engine="streaming")

    return run


def _arrow_top_two(table):
    # Once sorted, a row is among its group's top two iff the key two rows
    # earlier differs. The first two rows are always selected.
    ordered = table.drop_null().sort_by([("id6", "ascending"), ("v3", "descending")])
    if len(ordered) <= 2:
        return ordered
    keys = ordered["id6"].combine_chunks()
    later = pc.not_equal(keys.slice(2), keys.slice(0, len(keys) - 2))
    return ordered.filter(pa.chunked_array([pa.array([True, True]), later]))


def _pyarrow(table, query):
    # A common dictionary per key lets each worker hash compact integer codes.
    for i, name in enumerate(table.column_names):
        if name in ("id1", "id2", "id3"):
            table = table.set_column(i, name, pc.dictionary_encode(table[name].combine_chunks()))
    keys = KEYS[query]

    def run():
        if query == "q8":
            return _arrow_top_two(table)
        aggregates = [
            ([] if op == "count_all" else name, op)
            for name, op in AGGS[query].items()
        ]
        result = table.group_by(keys).aggregate(aggregates)
        if query == "q7":
            span = pc.subtract(result["v1_max"], result["v2_min"])
            return result.select(keys).append_column("range_v1_v2", span)
        return result.rename_columns(keys + list(AGGS[query]))

    return run


def _duckdb(table, query):
    import duckdb

    con = duckdb.connect(":memory:")
    con.register("source", table)
    projection = []
    for name in table.column_names:
        if name in ("id1", "id2"):
            con.execute(f"CREATE TYPE enum_{name} AS ENUM (SELECT {name} FROM source WHERE {name} IS NOT NULL)")
            projection.append(f"{name}::enum_{name} AS {name}")
        else:
            projection.append(name)
    con.execute(f"CREATE TABLE x AS SELECT {', '.join(projection)} FROM source")
    con.unregister("source")
    keys = ", ".join(KEYS[query])
    where = ""
    if query == "q7":
        measures = "max(v1) - min(v2) AS range_v1_v2"
    elif query == "q8":
        measures = "unnest(max(v3, 2)) AS v3"
        where = " WHERE v3 IS NOT NULL"
    elif query == "q10":
        measures = "sum(v3) AS v3, count(*) AS count"
    else:
        sql_ops = {"mean": "avg", "sum": "sum"}
        measures = ", ".join(
            f"{sql_ops[op]}({name}) AS {name}" for name, op in AGGS[query].items()
        )
    sql = f"CREATE OR REPLACE TEMP TABLE answer AS SELECT {keys}, {measures} FROM x{where} GROUP BY {keys}"

    def run():
        con.execute(sql)
        return con.table("answer")

    return run


def prepare_peer(engine, table, query):
    """Prepare required input columns and return a callable producing a fresh result."""
    inputs = KEYS[query] + [name for name in AGGS[query] if name != "count"]
    prepare = {"pandas": _pandas, "polars": _polars, "pyarrow": _pyarrow, "duckdb": _duckdb}
    return prepare[engine](table.select(inputs), query)


def peer_to_arrow(engine, result, query):
    """Convert native results to flat Arrow columns for logical value comparisons."""
    if engine == "pandas":
        result = pa.Table.from_pandas(result, preserve_index=False)
    elif engine == "polars":
        result = result.to_arrow()
    elif engine == "duckdb":
        result = result.to_arrow_table()
    for i, field in enumerate(result.schema):
        if field.name in ("id1", "id2", "id3"):
            result = result.set_column(i, field.name, result.column(i).cast(pa.string()))
        elif pa.types.is_decimal(field.type):
            # DuckDB returns integer SUM as HUGEINT, exported as decimal128(..., 0).
            result = result.set_column(i, field.name, result.column(i).cast(pa.int64()))
    return result
