"""Metal Arrow hand plans for DuckDB's dbgen TPC-H queries 13 through 22."""

import pyarrow as pa
import pyarrow.compute as pc

from metal_arrow import coalesce, col, if_else
from metal_arrow import parquet as mp
from metal_arrow import _tpch_fused as tf

from .metal_common import day, finish, prefetch, read, revenue, used_fused


def _shipped(start, end):
    return (col("l_shipdate") >= day(start)) & (col("l_shipdate") < day(end))


def _suppliers(root, nation, fields, suppliers=None):
    """Suppliers of one nation; pass suppliers to reuse a prefetched read."""
    countries = read(root, "nation", "n_nationkey n_name", n_name=mp.equal(nation))
    countries = countries.filter(col("n_name")).select("n_nationkey")
    if suppliers is None:
        suppliers = read(root, "supplier", f"s_nationkey {fields}")
    return suppliers.join(countries, "s_nationkey", right_on="n_nationkey", how="semi").select(fields.split())


def q13(root):
    orders = read(
        root, "orders", "o_custkey o_orderkey o_comment",
        o_comment=mp.contains_in_order("special", "requests"),
    )
    # Count before the left join and retain customers without qualifying orders.
    counts = orders.filter(~col("o_comment")).groupby("o_custkey").agg(c_count=("o_orderkey", "count"))
    customers = read(root, "customer", "c_custkey")
    result = (
        customers.join(counts, "c_custkey", right_on="o_custkey", how="left")
        .select(c_count=coalesce(col("c_count"), 0))
        .groupby("c_count").agg(custdist=("*", "count_all"))
        .sort_by(["custdist", "c_count"], ascending=False)
    )
    return finish(result)


def q14(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q14(root, "PROMO", day("1995-09-01"), day("1995-10-01"))
        if used_fused(res):
            return res
    # Only one month of line items survives the scan.
    items = prefetch(root, "lineitem", "l_partkey l_extendedprice l_discount",
                     where=_shipped("1995-09-01", "1995-10-01"))
    parts = read(root, "part", "p_partkey p_type", p_type=mp.starts_with("PROMO"))
    sales = items.result().select("l_partkey", price=revenue())
    sums = (
        sales.join(parts, "l_partkey", right_on="p_partkey")
        .select("price", promo=if_else(col("p_type"), col("price"), 0))
        .groupby().agg(promo=("promo", "sum"), total=("price", "sum"))
        .to_arrow().to_pylist()[0]
    )
    # SQL converts the scaled numerator and denominator to double for division.
    ratio = (sums["promo"] / 100) / (sums["total"] / 10000) if sums["total"] else None
    return pa.table({"promo_revenue": pa.array([ratio], type=pa.float64())})


def q15(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q15(root, day("1996-01-01"), day("1996-04-01"))
        if used_fused(res):
            return finish(res, total_revenue=4)
    names = prefetch(root, "supplier", "s_suppkey s_name s_address s_phone")
    items = read(root, "lineitem", "l_suppkey l_extendedprice l_discount l_shipdate")
    totals = (
        items.filter(_shipped("1996-01-01", "1996-04-01"))
        .select("l_suppkey", price=revenue())
        .groupby("l_suppkey").agg(total_revenue=("price", "sum"))
    )
    # A semi join retains every supplier tied for the maximum.
    best = totals.groupby().agg(total_revenue=("total_revenue", "max"))
    winners = totals.join(best, "total_revenue", how="semi")
    result = names.result().join(winners, "s_suppkey", right_on="l_suppkey").sort_by("s_suppkey")
    return finish(result, total_revenue=4)


def q16(root):
    # Sorted codes let native grouping and sorting use fixed-width keys.
    # Excluded labels map to null and fail the filter.
    labels = {}

    def encode(a, name, exclude):
        values = pc.unique(a)
        values = pc.filter(values, pc.invert(exclude(values)))
        labels[name] = pc.take(values, pc.sort_indices(values))
        return pc.index_in(a, value_set=labels[name])

    parts = read(
        root, "part", "p_partkey p_brand p_type p_size", whole_columns=True,
        p_brand=lambda a: encode(a, "p_brand", lambda v: pc.equal(v, "Brand#45")),
        p_type=lambda a: encode(a, "p_type", lambda v: pc.starts_with(v, "MEDIUM POLISHED")),
    )
    size = col("p_size")
    sizes = ((size == 49) | (size == 14) | (size == 23) | (size == 45)
             | (size == 19) | (size == 3) | (size == 36) | (size == 9))
    parts = parts.filter(col("p_brand").is_valid() & col("p_type").is_valid() & sizes)
    suppliers = read(
        root, "supplier", "s_suppkey s_comment",
        s_comment=mp.contains_in_order("Customer", "Complaints"),
    )
    excluded = suppliers.filter(col("s_comment")).select("s_suppkey")
    keys = ["p_brand", "p_type", "p_size"]
    # The first grouping deduplicates suppliers within each product category.
    result = (
        read(root, "partsupp", "ps_partkey ps_suppkey")
        .join(parts, "ps_partkey", right_on="p_partkey")
        .join(excluded, "ps_suppkey", right_on="s_suppkey", how="anti")
        .groupby(*keys, "ps_suppkey").count()
        .groupby(keys).agg(supplier_cnt=("*", "count_all"))
        .sort_by([("supplier_cnt", "desc"), *keys])
        .to_arrow()
    )
    for name, values in labels.items():
        result = result.set_column(result.schema.get_field_index(name), name, pc.take(values, result[name]))
    return result


def q17(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q17(root, "Brand#23", "MED BOX")
        if used_fused(res):
            return res
    lines = prefetch(root, "lineitem", "l_partkey l_quantity l_extendedprice")
    parts = read(
        root, "part", "p_partkey p_brand p_container",
        p_brand=mp.equal("Brand#23"),
        p_container=mp.equal("MED BOX"),
    )
    keys = parts.filter(col("p_brand") & col("p_container")).select("p_partkey")
    sales = lines.result().join(
        keys, "l_partkey", right_on="p_partkey", how="semi",
    )
    totals = sales.groupby("l_partkey").agg(units=("l_quantity", "sum"), n=("*", "count_all"))
    # Compare against one fifth of the per-part average exactly.
    small = sales.join(totals, "l_partkey").filter(5 * col("l_quantity") * col("n") < col("units"))
    cents = small.groupby().agg(price=("l_extendedprice", "sum")).to_arrow()["price"][0].as_py()
    return pa.table({"avg_yearly": pa.array([cents / 700 if small.num_rows else None], type=pa.float64())})


def q18(root):
    # The order and customer keys are unique, so each order's quantity
    # serves both the HAVING clause and the final grouped sum.
    large = (
        read(root, "lineitem", "l_orderkey l_quantity")
        .groupby("l_orderkey").agg(units=("l_quantity", "sum"))
        .filter(col("units") > 300)
    )
    orders = read(root, "orders", "o_orderkey o_custkey o_orderdate o_totalprice")
    customers = read(root, "customer", "c_custkey c_name")
    result = (
        orders.join(large, "o_orderkey", right_on="l_orderkey")
        .top_k(100, [("o_totalprice", "desc"), "o_orderdate"])
        .join(customers, "o_custkey", right_on="c_custkey")
        .select("c_name", "o_custkey", "o_orderkey", "o_orderdate", "o_totalprice", quantity=col("units") * 100)
        .sort_by([("o_totalprice", "desc"), "o_orderdate"])
    )
    return finish(result, o_orderdate="date", o_totalprice=2, quantity=2)


def q19(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q19(root, "Brand#12", "Brand#23", "Brand#34", [1, 11, 10, 20, 20, 30])
        if used_fused(res):
            return finish(res, revenue=4)
    brands = ["Brand#12", "Brand#23", "Brand#34"]
    containers = [
        "SM CASE", "SM BOX", "SM PACK", "SM PKG",
        "MED BAG", "MED BOX", "MED PACK", "MED PKG",
        "LG CASE", "LG BOX", "LG PACK", "LG PKG",
    ]
    parts = read(
        root, "part", "p_partkey p_brand p_container p_size",
        p_brand=mp.index_in(brands),
        p_container=mp.index_in(containers),
    )
    # Each brand admits four consecutive container codes and a distinct size cap.
    brand, container = col("p_brand"), col("p_container")
    parts = parts.filter(
        (container >= 4 * brand) & (container < 4 * (brand + 1))
        & (col("p_size") >= 1) & (col("p_size") <= 5 * (brand + 1))
    ).select("p_partkey", "p_brand")
    # Keep air shipments delivered in person for the qualifying parts only.
    lines = read(
        root, "lineitem", "l_partkey l_quantity l_extendedprice l_discount",
        where=col("l_shipmode") & col("l_shipinstruct"),
        keys={"l_partkey": parts.column("p_partkey")},
        l_shipmode=mp.is_in(["AIR", "AIR REG"]),
        l_shipinstruct=mp.equal("DELIVER IN PERSON"),
    )
    # A few thousand rows remain: finish on the CPU.
    qty = col("l_quantity")
    sales = (
        lines.join(parts, "l_partkey", right_on="p_partkey", execution="cpu")
        .filter(((brand == 0) & (qty >= 1) & (qty <= 11))
                | ((brand == 1) & (qty >= 10) & (qty <= 20))
                | ((brand == 2) & (qty >= 20) & (qty <= 30)), execution="cpu")
        .project({"price": revenue()}, execution="cpu")
    )
    if not sales.num_rows:
        return pa.table({"revenue": pa.array([None], type=pa.decimal128(38, 4))})
    return finish(sales.groupby(execution="cpu").agg(revenue=("price", "sum")), revenue=4)


def q20(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q20(root, "forest", day("1994-01-01"), day("1995-01-01"), "CANADA")
        if used_fused(res):
            return res
    # The supplier strings need PyArrow; read them while the parts are scanned.
    names = prefetch(root, "supplier", "s_nationkey s_suppkey s_name s_address")
    forest = read(root, "part", "p_partkey", where=col("p_name"), p_name=mp.starts_with("forest"))
    # Both large scans keep only the forest parts, so later steps are small.
    keys = forest.column("p_partkey")
    lines = prefetch(root, "lineitem", "l_partkey l_suppkey l_quantity",
                     where=_shipped("1994-01-01", "1995-01-01"), keys={"l_partkey": keys})
    supply = prefetch(root, "partsupp", "ps_partkey ps_suppkey ps_availqty", keys={"ps_partkey": keys})
    quantities = (
        lines.result()
        .groupby("l_partkey", "l_suppkey").agg(units=("l_quantity", "sum"))
    )
    eligible = (
        supply.result()
        .join(quantities, ["ps_partkey", "ps_suppkey"], right_on=["l_partkey", "l_suppkey"])
        .filter(2 * col("ps_availqty") > col("units"))
        .select("ps_suppkey")
    )
    suppliers = _suppliers(root, "CANADA", "s_suppkey s_name s_address", names.result())
    result = (
        suppliers.join(eligible, "s_suppkey", right_on="ps_suppkey", how="semi")
        .select("s_name", "s_address").sort_by("s_name", execution="cpu")
    )
    return finish(result)


def q21(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q21(root, "SAUDI ARABIA")
        if used_fused(res):
            return res
    lines = prefetch(root, "lineitem", "l_orderkey l_suppkey l_receiptdate l_commitdate")
    suppliers = _suppliers(root, "SAUDI ARABIA", "s_suppkey s_name")
    orders = read(root, "orders", "o_orderkey o_orderstatus", o_orderstatus=mp.equal("F"))
    finished = orders.filter(col("o_orderstatus")).select("o_orderkey")
    items = lines.result()
    late = col("l_receiptdate") > col("l_commitdate")
    candidates = (
        items.join(suppliers.select("s_suppkey"), "l_suppkey", right_on="s_suppkey", how="semi")
        .filter(late).select("l_orderkey")
        .join(finished, "l_orderkey", right_on="o_orderkey", how="semi")
    )
    # Consider all suppliers for each candidate order. EXISTS means at least
    # two suppliers in all, NOT EXISTS means exactly one supplier was late.
    relevant = items.join(candidates, "l_orderkey", how="semi")
    multiple = (
        relevant.groupby("l_orderkey").agg(lo=("l_suppkey", "min"), hi=("l_suppkey", "max"))
        .filter(col("lo") != col("hi")).select("l_orderkey")
    )
    counts = (
        relevant.filter(late).groupby("l_orderkey")
        .agg(supplier=("l_suppkey", "min"), hi=("l_suppkey", "max"), n=("*", "count_all"))
        .filter(col("supplier") == col("hi"))
        .join(multiple, "l_orderkey", how="semi")
        .groupby("supplier").agg(numwait=("n", "sum"))
    )
    result = (
        counts.join(suppliers, "supplier", right_on="s_suppkey")
        .select("s_name", "numwait")
        .top_k(100, [("numwait", "desc"), "s_name"], execution="cpu")
    )
    return finish(result)


def q22(root, *, fused=False):
    if fused:
        res = tf.try_tpch_q22(root, ["13", "17", "18", "23", "29", "30", "31"])
        if used_fused(res):
            return finish(res, totacctbal=2)
    codes = pa.array(["13", "17", "18", "23", "29", "30", "31"])
    orders = prefetch(root, "orders", "o_custkey")
    customers = read(
        root, "customer", "c_custkey c_phone c_acctbal",
        c_phone=mp.index_in(codes.to_pylist(), prefix=2),
    ).filter(col("c_phone").is_valid())
    positive = customers.filter(col("c_acctbal") > 0)
    total = positive.groupby().agg(balance=("c_acctbal", "sum")).to_arrow()["balance"][0].as_py()
    # Balances are integer cents, so strict comparison with the floored mean is exact.
    above = customers.filter(col("c_acctbal") > total // positive.num_rows) if positive.num_rows else positive
    result = (
        above.join(orders.result(), "c_custkey", right_on="o_custkey", how="anti")
        .groupby("c_phone", order="sorted").agg(numcust=("*", "count_all"), totacctbal=("c_acctbal", "sum"))
        .to_arrow()
    )
    result = result.set_column(0, "cntrycode", pc.take(codes, result["c_phone"]))
    return finish(result, totacctbal=2)
