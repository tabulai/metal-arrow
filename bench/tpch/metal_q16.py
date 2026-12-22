"""Q16 with globally ordered codes computed from Parquet dictionaries."""

from time import perf_counter_ns

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import col
from metal_arrow import parquet as mp
from metal_arrow import _tpch_fused as tf

from . import metal_common as inputs


def _ordered_codes(column, exclude):
    # Dictionary order and contents can differ across Parquet row groups.
    # Compare and sort the labels once, then remap local integer indices.
    chunks = column.chunks
    labels = pc.unique(pa.concat_arrays([chunk.dictionary for chunk in chunks]))
    labels = pc.take(labels, pc.sort_indices(labels))
    mask = exclude(labels)
    allowed = pc.filter(labels, pc.invert(mask))
    # Seed Arrow dictionary unification with all labels in the desired order.
    # Exclusions get the trailing codes and can be filtered by a single bound.
    ordered = pa.concat_arrays([allowed, pc.filter(labels, mask)])
    seed = pa.DictionaryArray.from_arrays(pa.array([], type=column.type.index_type), ordered)
    unified = pa.concat_arrays([seed, *chunks])
    if unified.dictionary.equals(ordered):
        return allowed, unified.indices
    # Preserve the same codes even if Arrow chooses a different order.
    mapping = pc.index_in(unified.dictionary, value_set=ordered)
    return allowed, pc.take(mapping, unified.indices)


def _parts(root):
    start = perf_counter_ns()
    raw = pq.read_table(root / "part.parquet", columns=["p_partkey", "p_brand", "p_type", "p_size"],
                        read_dictionary=["p_brand", "p_type"], pre_buffer=False)
    loaded = perf_counter_ns()
    brands, brand_codes = _ordered_codes(raw["p_brand"], lambda a: pc.equal(a, "Brand#45"))
    types, type_codes = _ordered_codes(raw["p_type"], lambda a: pc.starts_with(a, "MEDIUM POLISHED"))
    prepared = pa.table({"p_partkey": raw["p_partkey"], "p_brand": brand_codes,
                         "p_type": type_codes, "p_size": raw["p_size"]})
    converted = perf_counter_ns()
    parts = ma.table(prepared)
    inputs._count(inputs.input_ns, parquet=loaded - start, conversion=converted - loaded,
                  **{"import": perf_counter_ns() - converted})
    inputs._count(inputs.scan_stats, fallback_scans=1)
    return parts, brands, types


def q16(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q16(root, "Brand#45", "MEDIUM POLISHED",
                              [49, 14, 23, 45, 19, 3, 36, 9], "Customer", "Complaints")
        if inputs.used_fused(res):
            return res
    # Decode partsupp natively while PyArrow reads the part dictionaries.
    supply = inputs.prefetch(root, "partsupp", "ps_partkey ps_suppkey")
    parts, brands, types = _parts(root)
    size = col("p_size")
    sizes = ((size == 49) | (size == 14) | (size == 23) | (size == 45)
             | (size == 19) | (size == 3) | (size == 36) | (size == 9))
    parts = parts.filter((col("p_brand") < len(brands)) & (col("p_type") < len(types)) & sizes)
    suppliers = inputs.read(
        root, "supplier", "s_suppkey s_comment",
        s_comment=mp.contains_in_order("Customer", "Complaints"),
    )
    excluded = suppliers.filter(col("s_comment")).select("s_suppkey")
    keys = ["p_brand", "p_type", "p_size"]
    result = (
        supply.result()
        .join(parts, "ps_partkey", right_on="p_partkey", uniqueness="build_unique")
        .join(excluded, "ps_suppkey", right_on="s_suppkey", how="anti")
        .groupby(*keys, "ps_suppkey").count()
        .groupby(keys).agg(supplier_cnt=("*", "count_all"))
        .sort_by([("supplier_cnt", "desc"), *keys])
        .to_arrow()
    )
    for name, labels in (("p_brand", brands), ("p_type", types)):
        result = result.set_column(result.schema.get_field_index(name), name, pc.take(labels, result[name]))
    return result
