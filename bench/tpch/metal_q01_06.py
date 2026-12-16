"""Metal Arrow plans for TPC-H Q01–Q06 from Parquet."""

import pyarrow.compute as pc

import metal_arrow as ma
from metal_arrow import parquet as mp
from metal_arrow._price_totals import try_discount_total, try_price_totals

from .metal_common import day, finish, read, revenue


def q01(root, *, fused=False):
    # The two dbgen flag domains fit in one dense, lexicographically ordered key.
    flags = ["A", "N", "R"]
    statuses = ["F", "O"]
    items = read(
        root, "lineitem", "l_shipdate l_returnflag l_linestatus l_quantity l_extendedprice l_discount l_tax",
        l_returnflag=mp.index_in(flags),
        l_linestatus=mp.index_in(statuses),
    )
    totals = try_price_totals(items, day("1998-09-02")) if fused else None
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
    out = out.set_column(0, "l_returnflag", pc.take(flags, [c // len(statuses) for c in codes]))
    return out.add_column(1, "l_linestatus", pc.take(statuses, [c % len(statuses) for c in codes]))


def _nations(root, name):
    regions = read(root, "region", "r_regionkey r_name", r_name=mp.equal(name))
    return (
        read(root, "nation", "n_nationkey n_name n_regionkey")
        .join(regions.filter(ma.col("r_name")), "n_regionkey", right_on="r_regionkey", how="semi", execution="cpu")
        .select("n_nationkey", "n_name")
    )


def q02(root):
    parts = (
        read(root, "part", "p_partkey p_size p_type p_mfgr", p_type=mp.ends_with("BRASS"))
        .filter((ma.col("p_size") == 15) & ma.col("p_type"), execution="cpu")
        .select("p_partkey", "p_mfgr")
    )
    suppliers = (
        read(root, "supplier", "s_suppkey s_acctbal s_name s_nationkey s_address s_phone s_comment")
        .join(_nations(root, "EUROPE"), "s_nationkey", right_on="n_nationkey", execution="cpu")
    )
    offers = (
        read(root, "partsupp", "ps_partkey ps_suppkey ps_supplycost")
        .join(parts.select("p_partkey"), "ps_partkey", right_on="p_partkey", how="semi")
        .join(suppliers.select("s_suppkey"), "ps_suppkey", right_on="s_suppkey", how="semi")
    )
    # Keep all suppliers tied at minimum cost. Gather descriptions only for winners.
    cheapest = offers.groupby("ps_partkey").min("ps_supplycost")
    result = (
        offers.join(cheapest, ["ps_partkey", "ps_supplycost"], how="semi")
        .join(suppliers, "ps_suppkey", right_on="s_suppkey", execution="cpu")
        .join(parts, "ps_partkey", right_on="p_partkey", execution="cpu")
        .select("s_acctbal", "s_name", "n_name", ma.col("ps_partkey").alias("p_partkey"),
                "p_mfgr", "s_address", "s_phone", "s_comment")
        .top_k(100, [("s_acctbal", "desc"), "n_name", "s_name", "p_partkey"], execution="cpu")
    )
    return finish(result, s_acctbal=2)


def q03(root):
    cutoff = day("1995-03-15")
    customers = read(root, "customer", "c_custkey c_mktsegment", c_mktsegment=mp.equal("BUILDING"))
    orders = (
        read(root, "orders", "o_custkey o_orderkey o_orderdate o_shippriority")
        .filter(ma.col("o_orderdate") < cutoff)
        .join(customers.filter(ma.col("c_mktsegment")), "o_custkey", right_on="c_custkey", how="semi")
        .select("o_orderkey", "o_orderdate", "o_shippriority")
    )
    result = (
        read(root, "lineitem", "l_orderkey l_shipdate l_extendedprice l_discount")
        .filter(ma.col("l_shipdate") > cutoff)
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .select("l_orderkey", "o_orderdate", "o_shippriority", revenue=revenue())
        .groupby("l_orderkey", "o_orderdate", "o_shippriority").sum("revenue")
        .top_k(10, [("revenue", "desc"), "o_orderdate"])
        .select("l_orderkey", "revenue", "o_orderdate", "o_shippriority")
    )
    return finish(result, revenue=4, o_orderdate="date")


def q04(root):
    ordered = ma.col("o_orderdate")
    priorities = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
    orders = (
        read(root, "orders", "o_orderkey o_orderdate o_orderpriority",
             o_orderpriority=mp.index_in(priorities))
        .filter((ordered >= day("1993-07-01")) & (ordered < day("1993-10-01")), execution="cpu")
        .select("o_orderkey", "o_orderpriority")
    )
    # Restrict line items to the target quarter before building the EXISTS set.
    late = (
        read(root, "lineitem", "l_orderkey l_commitdate l_receiptdate")
        .join(orders.select("o_orderkey"), "l_orderkey", right_on="o_orderkey", how="semi")
        .filter(ma.col("l_commitdate") < ma.col("l_receiptdate"))
        .select("l_orderkey")
    )
    counts = (
        orders.join(late, "o_orderkey", right_on="l_orderkey", how="semi", execution="cpu")
        .groupby("o_orderpriority", order="sorted", execution="cpu").agg(order_count=("*", "count_all"))
        .to_arrow()
    )
    return counts.set_column(0, "o_orderpriority", pc.take(priorities, counts["o_orderpriority"]))


def q05(root):
    nations = _nations(root, "ASIA")
    customers = read(root, "customer", "c_custkey c_nationkey").join(
        nations.select("n_nationkey"), "c_nationkey", right_on="n_nationkey", how="semi",
    )
    ordered = ma.col("o_orderdate")
    orders = (
        read(root, "orders", "o_orderkey o_custkey o_orderdate")
        .filter((ordered >= day("1994-01-01")) & (ordered < day("1995-01-01")))
        .join(customers, "o_custkey", right_on="c_custkey", uniqueness="build_unique")
        .select("o_orderkey", "c_nationkey")
    )
    suppliers = read(root, "supplier", "s_suppkey s_nationkey")
    result = (
        read(root, "lineitem", "l_orderkey l_suppkey l_extendedprice l_discount")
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
