"""PyArrow Q8 comparison using bounded H2O integer keys and grouped maxima."""
import pyarrow as pa
import pyarrow.compute as pc


def grouped_top_two(table):
    """Return up to two eligible values per id6, counting tied maxima twice."""
    table = table.select(["id6", "v3"]).drop_null()
    if not len(table):
        return table
    keys, values = table["id6"], table["v3"]
    first = table.group_by("id6").aggregate([("v3", "max")]).rename_columns(["id6", "v3"])
    bounds = pc.min_max(first["id6"]).as_py()
    if bounds["min"] < 0 or bounds["max"] >= 1 << 20:
        raise ValueError("This Q8 comparison requires nonnegative group codes below 2**20")
    maxima = pc.scatter(first["v3"], first["id6"], max_index=bounds["max"])
    is_max = pc.equal(values, pc.take(maxima, keys))
    below = pc.if_else(is_max, pa.scalar(None, values.type), values)
    work = pa.table({"id6": keys, "is_max": is_max, "below": below})
    other = work.group_by("id6").aggregate([("is_max", "sum"), ("below", "max")])
    # A second copy of the maximum wins over every lower value. For a
    # singleton the lower maximum is null, so only its first row is emitted.
    second = pc.if_else(pc.greater(other["is_max_sum"], 1),
                        pc.take(maxima, other["id6"]), other["below_max"])
    return pa.concat_tables([first, pa.table({"id6": other["id6"], "v3": second}).drop_null()])
