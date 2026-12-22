"""Q18 with sparse aggregation of orders whose total quantity exceeds 300."""

from metal_arrow import col
from metal_arrow._ordered_sum import ordered_sum_gt
from metal_arrow import _tpch_fused as tf

from .metal_common import finish, prefetch, read, used_fused


def q18(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q18(root, 300)
        if used_fused(res):
            return finish(res, o_orderdate="date", o_totalprice=2, quantity=2)
    # Only the qualifying groups are needed. The input can be released
    # before scanning orders, and the order table before loading names.
    orders = prefetch(root, "orders", "o_orderkey o_custkey o_orderdate o_totalprice")
    large = ordered_sum_gt(read(root, "lineitem", "l_orderkey l_quantity"), 300)
    order = [("o_totalprice", "desc"), "o_orderdate"]
    winners = (
        orders.result()
        .join(large, "o_orderkey", right_on="l_orderkey", uniqueness="build_unique")
        .top_k(100, order, execution="cpu")
    )
    customers = read(root, "customer", "c_custkey c_name")
    result = (
        winners.join(customers, "o_custkey", right_on="c_custkey", uniqueness="build_unique")
        .select("c_name", "o_custkey", "o_orderkey", "o_orderdate", "o_totalprice", quantity=col("l_quantity") * 100)
        .sort_by(order, execution="cpu")
    )
    return finish(result, o_orderdate="date", o_totalprice=2, quantity=2)
