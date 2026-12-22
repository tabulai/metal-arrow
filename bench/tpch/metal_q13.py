"""Q13 with a checked dense join and a histogram of per-customer counts."""

from metal_arrow import coalesce, col
from metal_arrow import parquet as mp
from metal_arrow._customer_counts import try_customer_counts
from metal_arrow import _tpch_fused as tf

from .metal_common import prefetch, read, used_fused


def q13(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q13(root, "special", "requests")
        if used_fused(res):
            return res
    # dbgen's o_orderkey is a non-null primary key. Counting qualifying rows
    # is equivalent to COUNT(o_orderkey) and avoids reading that column.
    customers = prefetch(root, "customer", "c_custkey")
    orders = read(root, "orders", "o_custkey o_comment", o_comment=mp.contains_in_order("special", "requests"))
    customers = customers.result()
    result = try_customer_counts(orders, customers)
    if result is not None:
        return result
    counts = orders.filter(~col("o_comment")).groupby("o_custkey").agg(c_count=("*", "count_all"))
    return (
        customers.join(counts, "c_custkey", right_on="o_custkey", how="left")
        .select(c_count=coalesce(col("c_count"), 0))
        .groupby("c_count").agg(custdist=("*", "count_all"))
        .sort_by(["custdist", "c_count"], ascending=False)
        .to_arrow()
    )
