"""Metal Arrow plans for TPC-H Q07–Q12 from Parquet."""

import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow import parquet as mp
from metal_arrow._ordered_sum import ordered_sum_gt

from .metal_common import day, finish, prefetch, read, read_matching, revenue, used_fused


def q07(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q07(root, "FRANCE", "GERMANY",
                              day("1995-01-01"), day("1996-01-01"), day("1997-01-01"), 1995, 1996)
        if used_fused(res):
            return finish(res, revenue=4)
    nations = read(root, "nation", "n_nationkey n_name")
    countries = pa.array(["FRANCE", "GERMANY"])
    nations = nations.filter(pc.is_in(nations.column("n_name").to_arrow(), value_set=countries))
    keys = nations.select("n_nationkey")
    suppliers = read(root, "supplier", "s_suppkey s_nationkey").join(
        keys, "s_nationkey", right_on="n_nationkey", how="semi",
    )
    # Scan only the two years of line items from French and German suppliers.
    shipped = ma.col("l_shipdate")
    lines = prefetch(root, "lineitem", "l_suppkey l_orderkey l_shipdate l_extendedprice l_discount",
                     where=(shipped >= day("1995-01-01")) & (shipped < day("1997-01-01")),
                     keys={"l_suppkey": suppliers.column("s_suppkey")})
    customers = read(root, "customer", "c_custkey c_nationkey").join(
        keys, "c_nationkey", right_on="n_nationkey", how="semi",
    )
    orders = (
        read(root, "orders", "o_orderkey o_custkey", keys={"o_custkey": customers.column("c_custkey")})
        .join(customers, "o_custkey", right_on="c_custkey", uniqueness="build_unique")
        .select("o_orderkey", "c_nationkey")
    )
    totals = (
        lines.result()
        .join(suppliers, "l_suppkey", right_on="s_suppkey", uniqueness="build_unique")
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .filter(ma.col("s_nationkey") != ma.col("c_nationkey"))
        .select("s_nationkey", "c_nationkey",
                l_year=ma.if_else(shipped < day("1996-01-01"), 1995, 1996), revenue=revenue())
        .groupby("s_nationkey", "c_nationkey", "l_year").sum("revenue")
    )
    # Resolve country names only after reducing to the directional year totals.
    result = (
        totals.join(nations, "s_nationkey", right_on="n_nationkey", execution="cpu")
        .select("c_nationkey", "l_year", "revenue", supp_nation=ma.col("n_name"))
        .join(nations, "c_nationkey", right_on="n_nationkey", execution="cpu")
        .select("supp_nation", cust_nation=ma.col("n_name"), l_year="l_year", revenue="revenue")
        .sort_by(["supp_nation", "cust_nation", "l_year"], execution="cpu")
    )
    return finish(result, revenue=4)


def q08(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q08(root, "AMERICA", "BRAZIL", "ECONOMY ANODIZED STEEL",
                              day("1995-01-01"), day("1996-01-01"), day("1997-01-01"), 1995, 1996)
        if used_fused(res):
            return res
    # One part type in 150: scan only its line items, while the orders are read.
    parts = read(root, "part", "p_partkey", where=ma.col("p_type"), p_type=mp.equal("ECONOMY ANODIZED STEEL"))
    lines = prefetch(root, "lineitem", "l_suppkey l_orderkey l_extendedprice l_discount",
                     keys={"l_partkey": parts.column("p_partkey")})
    region = read(root, "region", "r_regionkey r_name", r_name=mp.equal("AMERICA"))
    nations = read(root, "nation", "n_nationkey n_regionkey n_name", n_name=mp.equal("BRAZIL"))
    american = nations.join(region.filter(ma.col("r_name")), "n_regionkey", right_on="r_regionkey", how="semi")
    customers = read(root, "customer", "c_custkey c_nationkey").join(
        american, "c_nationkey", right_on="n_nationkey", how="semi",
    )
    ordered = ma.col("o_orderdate")
    orders = (
        read(root, "orders", "o_orderkey o_orderdate",
             where=(ordered >= day("1995-01-01")) & (ordered < day("1997-01-01")),
             keys={"o_custkey": customers.column("c_custkey")})
        .select("o_orderkey", o_year=ma.if_else(ordered < day("1996-01-01"), 1995, 1996))
    )
    suppliers = (
        read(root, "supplier", "s_suppkey s_nationkey")
        .join(nations, "s_nationkey", right_on="n_nationkey", uniqueness="build_unique")
        .select("s_suppkey", is_brazil=ma.col("n_name"))
    )
    totals = (
        lines.result()
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .join(suppliers, "l_suppkey", right_on="s_suppkey", uniqueness="build_unique")
        .select("o_year", brazil=ma.if_else(ma.col("is_brazil"), revenue(), 0), total=revenue())
        .groupby("o_year", order="sorted").sum("brazil", "total")
    )
    # Compute the two ratios as doubles only after summing integer amounts.
    return totals.project({
        "o_year": "o_year",
        "mkt_share": ma.col("brazil").cast_float64() / ma.col("total").cast_float64(),
    }, execution="cpu").to_arrow()


def q09(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q09(root, "green")
        if used_fused(res):
            return finish(res, sum_profit=4)
    # One part in 20 has "green" in its name: scan only those offers and line items.
    green = read(root, "part", "p_partkey", where=ma.col("p_name"), p_name=mp.contains("green")).column("p_partkey")
    lines = prefetch(root, "lineitem", "l_partkey l_suppkey l_orderkey l_extendedprice l_discount l_quantity",
                     keys={"l_partkey": green})
    orders = prefetch(root, "orders", "o_orderkey o_orderdate", o_orderdate=mp.year())
    costs = read(root, "partsupp", "ps_partkey ps_suppkey ps_supplycost", keys={"ps_partkey": green})
    orders = orders.result()
    suppliers = read(root, "supplier", "s_suppkey s_nationkey")
    totals = (
        lines.result()
        .join(costs, ["l_partkey", "l_suppkey"], right_on=["ps_partkey", "ps_suppkey"],
              uniqueness="build_unique")
        .select("l_suppkey", "l_orderkey",
                sum_profit=revenue() - ma.col("ps_supplycost") * ma.col("l_quantity") * 100)
        .join(suppliers, "l_suppkey", right_on="s_suppkey", uniqueness="build_unique")
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .groupby("s_nationkey", "o_orderdate").sum("sum_profit")
    )
    nations = read(root, "nation", "n_nationkey n_name")
    result = (
        totals.join(nations, "s_nationkey", right_on="n_nationkey", execution="cpu")
        .select(nation="n_name", o_year="o_orderdate", sum_profit="sum_profit")
        .sort_by(["nation", ("o_year", "desc")], execution="cpu")
    )
    return finish(result, sum_profit=4)


def q10(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q10(root, day("1993-10-01"), day("1994-01-01"))
        if used_fused(res):
            return finish(res, revenue=4, c_acctbal=2)
    lines = prefetch(root, "lineitem", "l_orderkey l_returnflag l_extendedprice l_discount",
                     l_returnflag=mp.equal("R"))
    ordered = ma.col("o_orderdate")
    orders = (
        read(root, "orders", "o_orderkey o_custkey o_orderdate")
        .filter((ordered >= day("1993-10-01")) & (ordered < day("1994-01-01")))
        .select("o_orderkey", "o_custkey")
    )
    # Each TPC-H customer determines its descriptive fields and nation.
    # Group and rank by customer key before gathering the string payloads.
    winners = (
        lines.result()
        .filter(ma.col("l_returnflag"))
        .join(orders, "l_orderkey", right_on="o_orderkey", uniqueness="build_unique")
        .select(c_custkey="o_custkey", revenue=revenue())
        .groupby("c_custkey").sum("revenue")
        .top_k(20, ("revenue", "desc"), drop_null_order=False)
    )
    # Fetch the wide descriptive strings for the 20 winners only. Each row
    # group's key statistics show whether it can hold one of them.
    keys = winners.column("c_custkey").to_arrow()
    customers = read_matching(root, "customer", "c_custkey c_name c_acctbal c_nationkey c_address c_phone c_comment",
                              "c_custkey", keys.to_numpy())
    nations = read(root, "nation", "n_nationkey n_name")
    result = (
        winners.join(customers, "c_custkey", uniqueness="build_unique", execution="cpu")
        .join(nations, "c_nationkey", right_on="n_nationkey", uniqueness="build_unique", execution="cpu")
        .select("c_custkey", "c_name", "revenue", "c_acctbal", "n_name", "c_address", "c_phone", "c_comment")
    )
    return finish(result, revenue=4, c_acctbal=2)


def q11(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q11(root, "GERMANY", 10000)
        if used_fused(res):
            return res
    nation = read(root, "nation", "n_nationkey n_name", n_name=mp.equal("GERMANY"))
    suppliers = read(root, "supplier", "s_suppkey s_nationkey").join(
        nation.filter(ma.col("n_name")), "s_nationkey", right_on="n_nationkey", how="semi",
    )
    # The key set keeps exactly the German suppliers' offers, a few percent
    # of partsupp, so the remaining steps run on the CPU.
    values = (
        read(root, "partsupp", "ps_partkey ps_supplycost ps_availqty",
             keys={"ps_suppkey": suppliers.column("s_suppkey")})
        .project({"ps_partkey": "ps_partkey", "value": ma.col("ps_supplycost") * ma.col("ps_availqty")},
                 execution="cpu")
    )
    # For integer cents, value > total * 0.0001 is exactly value > floor(total / 10000).
    total = values.groupby(execution="cpu").sum("value").column("value").to_arrow()[0].as_py()
    if total is None:
        return finish(values.groupby("ps_partkey").sum("value").sort_by("value", ascending=False), value=2)
    # partsupp is stored in part order: sum adjacent rows in one checked pass,
    # which falls back to general grouping if the keys are not sorted.
    large = ordered_sum_gt(values, total // 10000)
    return finish(large.sort_by("value", ascending=False, execution="cpu"), value=2)


def q12(root, *, fused=False):
    modes = ["MAIL", "SHIP"]
    if fused:
        res = tf.try_tpch_q12(root, modes[0], modes[1], day("1994-01-01"), day("1995-01-01"))
        if used_fused(res):
            return res
    items = prefetch(root, "lineitem", "l_orderkey l_shipmode l_shipdate l_commitdate l_receiptdate",
                     l_shipmode=mp.index_in(modes))
    orders = read(root, "orders", "o_orderkey o_orderpriority",
                  o_orderpriority=mp.is_in(["1-URGENT", "2-HIGH"]))
    high = ma.if_else(ma.col("o_orderpriority"), 1, 0)
    received = ma.col("l_receiptdate")
    committed = ma.col("l_commitdate")
    lines = (
        items.result()
        .filter(ma.col("l_shipmode").is_valid() & (committed < received) & (ma.col("l_shipdate") < committed)
                & (received >= day("1994-01-01")) & (received < day("1995-01-01")))
        .select("l_orderkey", "l_shipmode")
    )
    # About 0.5% of line items survive the filter. Build the hash table on
    # them and probe with every order, instead of building on all orders.
    result = (
        orders.join(lines, "o_orderkey", right_on="l_orderkey")
        .select("l_shipmode", high_line_count=high, low_line_count=1 - high)
        .groupby("l_shipmode", order="sorted").sum("high_line_count", "low_line_count")
        .to_arrow()
    )
    return result.set_column(0, "l_shipmode", pc.take(modes, result["l_shipmode"]))
