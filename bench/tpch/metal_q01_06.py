"""Metal Arrow plans for TPC-H Q01–Q06 from Parquet."""

import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow import parquet as mp
from metal_arrow._price_totals import try_discount_total, try_price_totals

from .metal_common import day, finish, prefetch, read, read_matching, revenue, used_fused


def q01(root, *, fused=False):
    # The two dbgen flag domains fit in one dense, lexicographically ordered key.
    flags = ["A", "N", "R"]
    statuses = ["F", "O"]
    cutoff = day("1998-09-02")
    if fused:
        totals = tf.try_tpch_q01(root, cutoff)
        if used_fused(totals):
            return _finish_totals(totals, flags, statuses)
    items = read(
        root, "lineitem", "l_shipdate l_returnflag l_linestatus l_quantity l_extendedprice l_discount l_tax",
        l_returnflag=mp.index_in(flags),
        l_linestatus=mp.index_in(statuses),
    )
    totals = try_price_totals(items, cutoff) if fused else None
    if totals is None:
        totals = _general_totals(items, len(flags), len(statuses))
    return _finish_totals(totals, flags, statuses)


def _general_totals(items, flag_count, status_count):
    return (
        ma.dataset(items)
        .filter(ma.col("l_shipdate") <= day("1998-09-02"))
        .select("l_quantity", "l_extendedprice", "l_discount",
                code=ma.col("l_returnflag") * status_count + ma.col("l_linestatus"),
                discounted=revenue(), charge=revenue() * (100 + ma.col("l_tax")))
        .groupby("code", order="sorted", max_cardinality=flag_count * status_count)
        .agg(sum_qty=("l_quantity", "sum"), sum_base_price=("l_extendedprice", "sum"),
             sum_disc_price=("discounted", "sum"), sum_charge=("charge", "sum"),
             sum_discount=("l_discount", "sum"), count_order=("*", "count_all"))
        .collect()
    )


def _finish_totals(totals, flags, statuses):
    # Divide only after summing so all large reductions use exact integer arithmetic.
    count = ma.col("count_order")
    result = totals.project({
        "code": "code",
        "sum_qty": ma.col("sum_qty") * 100,
        "sum_base_price": "sum_base_price",
        "sum_disc_price": "sum_disc_price",
        "sum_charge": "sum_charge",
        "avg_qty": ma.col("sum_qty").cast_float64() / count,
        "avg_price": ma.col("sum_base_price").cast_float64() / (count * 100),
        "avg_disc": ma.col("sum_discount").cast_float64() / (count * 100),
        "count_order": "count_order",
    }, execution="cpu")
    out = finish(result, sum_qty=2, sum_base_price=2, sum_disc_price=4, sum_charge=6)
    codes = out["code"].to_pylist()
    out = out.set_column(0, "l_returnflag", pa.array([flags[c // len(statuses)] for c in codes], pa.string()))
    return out.add_column(1, "l_linestatus", pa.array([statuses[c % len(statuses)] for c in codes], pa.string()))


def _nations(root, name):
    regions = read(root, "region", "r_regionkey r_name", r_name=mp.equal(name))
    return (
        read(root, "nation", "n_nationkey n_name n_regionkey")
        .join(regions.filter(ma.col("r_name")), "n_regionkey", right_on="r_regionkey", how="semi", execution="cpu")
        .select("n_nationkey", "n_name")
    )


def q02(root, *, fused=False):
    if fused:
        out = tf.try_tpch_q02(root, 15, "BRASS", "EUROPE")
        if used_fused(out):
            return finish(out, s_acctbal=2)
    # Decode the largest input while the dimensions are read and filtered.
    supply = prefetch(root, "partsupp", "ps_partkey ps_suppkey ps_supplycost")
    # Reading the p_mfgr strings would force the PyArrow path for all parts.
    # Rank the offers first and fetch the strings for the 100 winners only.
    parts = (
        read(root, "part", "p_partkey p_size p_type", p_type=mp.ends_with("BRASS"))
        .filter((ma.col("p_size") == 15) & ma.col("p_type"))
        .select("p_partkey")
    )
    suppliers = (
        read(root, "supplier", "s_suppkey s_acctbal s_name s_nationkey s_address s_phone s_comment")
        .join(_nations(root, "EUROPE"), "s_nationkey", right_on="n_nationkey", execution="cpu")
    )
    offers = (
        supply.result()
        .join(parts.select("p_partkey"), "ps_partkey", right_on="p_partkey", how="semi")
        .join(suppliers.select("s_suppkey"), "ps_suppkey", right_on="s_suppkey", how="semi")
    )
    # Keep all suppliers tied at minimum cost. Gather descriptions only for winners.
    cheapest = offers.groupby("ps_partkey").min("ps_supplycost")
    order = [("s_acctbal", "desc"), "n_name", "s_name", "p_partkey"]
    winners = (
        offers.join(cheapest, ["ps_partkey", "ps_supplycost"], how="semi")
        .join(suppliers, "ps_suppkey", right_on="s_suppkey", execution="cpu")
        .select("s_acctbal", "s_name", "n_name", "s_address", "s_phone", "s_comment",
                p_partkey=ma.col("ps_partkey"))
        .top_k(100, order, execution="cpu")
    )
    makers = read_matching(root, "part", "p_partkey p_mfgr", "p_partkey",
                           winners.column("p_partkey").to_arrow().to_numpy())
    result = (
        winners.join(makers, "p_partkey", uniqueness="build_unique", execution="cpu")
        .select("s_acctbal", "s_name", "n_name", "p_partkey", "p_mfgr", "s_address", "s_phone", "s_comment")
        .top_k(100, order, execution="cpu")
    )
    return finish(result, s_acctbal=2)


def q03(root, *, fused=False):
    cutoff = day("1995-03-15")
    if fused:
        out = tf.try_tpch_q03(root, "BUILDING", cutoff)
        if used_fused(out):
            return finish(out, revenue=4, o_orderdate="date")
    lines = prefetch(root, "lineitem", "l_orderkey l_shipdate l_extendedprice l_discount")
    customers = read(root, "customer", "c_custkey c_mktsegment", c_mktsegment=mp.equal("BUILDING"))
    orders = (
        read(root, "orders", "o_custkey o_orderkey o_orderdate o_shippriority")
        .filter(ma.col("o_orderdate") < cutoff)
        .join(customers.filter(ma.col("c_mktsegment")), "o_custkey", right_on="c_custkey", how="semi")
        .select("o_orderkey", "o_orderdate", "o_shippriority")
    )
    result = (
        lines.result()
        .filter(ma.col("l_shipdate") > cutoff)
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .select("l_orderkey", "o_orderdate", "o_shippriority", revenue=revenue())
        .groupby("l_orderkey", "o_orderdate", "o_shippriority").sum("revenue")
        .top_k(10, [("revenue", "desc"), "o_orderdate"])
        .select("l_orderkey", "revenue", "o_orderdate", "o_shippriority")
    )
    return finish(result, revenue=4, o_orderdate="date")


def q04(root, *, fused=False):
    priorities = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
    if fused:
        out = tf.try_tpch_q04(root, day("1993-07-01"), day("1993-10-01"), priorities)
        if used_fused(out):
            return out
    lines = prefetch(root, "lineitem", "l_orderkey l_commitdate l_receiptdate")
    ordered = ma.col("o_orderdate")
    orders = (
        read(root, "orders", "o_orderkey o_orderdate o_orderpriority",
             o_orderpriority=mp.index_in(priorities))
        .filter((ordered >= day("1993-07-01")) & (ordered < day("1993-10-01")))
        .select("o_orderkey", "o_orderpriority")
    )
    # Restrict line items to the target quarter before building the EXISTS set.
    late = (
        lines.result()
        .join(orders.select("o_orderkey"), "l_orderkey", right_on="o_orderkey", how="semi")
        .filter(ma.col("l_commitdate") < ma.col("l_receiptdate"))
        .select("l_orderkey")
    )
    counts = (
        orders.join(late, "o_orderkey", right_on="l_orderkey", how="semi")
        .groupby("o_orderpriority", order="sorted").agg(order_count=("*", "count_all"))
        .to_arrow()
    )
    return counts.set_column(0, "o_orderpriority", pc.take(priorities, counts["o_orderpriority"]))


def q05(root, *, fused=False):
    if fused:
        out = tf.try_tpch_q05(root, "ASIA", day("1994-01-01"), day("1995-01-01"))
        if used_fused(out):
            return finish(out, revenue=4)
    nations = _nations(root, "ASIA")
    asian = nations.select("n_nationkey")
    suppliers = read(root, "supplier", "s_suppkey s_nationkey").join(
        asian, "s_nationkey", right_on="n_nationkey", how="semi",
    )
    # Scan only line items from Asian suppliers while the orders are read.
    lines = prefetch(root, "lineitem", "l_orderkey l_suppkey l_extendedprice l_discount",
                     keys={"l_suppkey": suppliers.column("s_suppkey")})
    customers = read(root, "customer", "c_custkey c_nationkey").join(
        asian, "c_nationkey", right_on="n_nationkey", how="semi",
    )
    ordered = ma.col("o_orderdate")
    orders = (
        read(root, "orders", "o_orderkey o_custkey",
             where=(ordered >= day("1994-01-01")) & (ordered < day("1995-01-01")),
             keys={"o_custkey": customers.column("c_custkey")})
        .join(customers, "o_custkey", right_on="c_custkey", uniqueness="build_unique")
        .select("o_orderkey", "c_nationkey")
    )
    result = (
        lines.result()
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .join(suppliers, ["l_suppkey", "c_nationkey"], right_on=["s_suppkey", "s_nationkey"], how="semi")
        .select("c_nationkey", revenue=revenue())
        .groupby("c_nationkey").sum("revenue")
        .join(nations, "c_nationkey", right_on="n_nationkey", execution="cpu")
        .select("n_name", "revenue")
        .sort_by("revenue", ascending=False, execution="cpu")
    )
    return finish(result, revenue=4)


def q06(root, *, fused=False):
    start, end = day("1994-01-01"), day("1995-01-01")
    low, high, limit = 5, 7, 24
    if fused:
        total = tf.try_tpch_q06(root, start, end, low, high, limit)
        if used_fused(total):
            return finish(total, revenue=4)
    items = read(root, "lineitem", "l_shipdate l_discount l_quantity l_extendedprice")
    if fused:
        total = try_discount_total(items, start, end, low, high, limit)
        if total is not None:
            return finish(total, revenue=4)
    shipped = ma.col("l_shipdate")
    discount = ma.col("l_discount")
    result = (
        ma.dataset(items)
        .filter((shipped >= start) & (shipped < end)
                & (discount >= low) & (discount <= high) & (ma.col("l_quantity") < limit))
        .select(revenue=ma.col("l_extendedprice") * discount)
        .groupby().sum("revenue")
        .collect()
    )
    return finish(result, revenue=4)
