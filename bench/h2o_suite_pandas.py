"""H2O group-by suite on current metal-arrow: pandas input through pandas output.

Times the ten H2O db-benchmark group-by questions (G1 data, K=100) from one
prepared pandas frame per query, with five arms:

  metal    the public ABI v1 wrappers (ma.group_sum, ma.group_aggregate,
           ma.group_max_minus_min, ma.group_top_two, ma.group_corr_squared)
           with output="pandas": fresh input snapshots, native work and the
           pandas result are all inside the timer
  pandas   stock pandas groupby code in the db-benchmark style, unaccelerated
  polars   pl.from_pandas, the Polars query and .to_pandas(), all timed
  duckdb   SQL over the registered pandas frame and .df(); registration is
           outside the timer, as in the published runs
  pyarrow  pa.Table.from_pandas, Arrow group_by (the published Q6 grouped-list
           median, Q8 top-two and Q9 Acero integer-moment adapters) and
           .to_pandas(), all timed

Before timing, the harness computes the stock pandas answer once. It checks
every warm-up and timed output of every arm against that answer: keys and
integer results exactly, computed floats to 1e-11 (Q9 compares |r|, as the
published Q9 driver did). A mismatch stops the run with an error.

Each cycle runs one round per arm, and every arm takes each position in the
round order once per cycle. One warm-up per arm is recorded and excluded from
the medians. Run one query per process for publication-grade numbers.

Input is either the canonical no-NA Feather fixture written by bench.h2o_input
(--input) or synthetic data with the same schema and distributions (--rows).
Requires pandas, Polars, DuckDB and PyArrow, plus a libmetalarrow build:

    PYTHONPATH=python python3 -B -m bench.h2o_suite_pandas --rows 100000 --cycles 1 --out /tmp/h2o-smoke.json
    PYTHONPATH=python python3 -B -m bench.h2o_suite_pandas --input /data/G1_1e7_1e2_0_0.feather \\
        --queries q1 --cycles 2 --out /tmp/h2o-q1-10m.json
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import gc
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import time
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ("q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10")
ARMS = ("metal", "pandas", "polars", "duckdb", "pyarrow")
CAT = ("id1", "id2", "id3")
KEYS = {
    "q1": ["id1"], "q2": ["id1", "id2"], "q3": ["id3"], "q4": ["id4"], "q5": ["id6"],
    "q6": ["id4", "id5"], "q7": ["id3"], "q8": ["id6"], "q9": ["id2", "id4"],
    "q10": ["id1", "id2", "id3", "id4", "id5", "id6"],
}
MEASURES = {
    "q1": ["v1"], "q2": ["v1"], "q3": ["v1", "v3"], "q4": ["v1", "v2", "v3"], "q5": ["v1", "v2", "v3"],
    "q6": ["v3"], "q7": ["v1", "v2"], "q8": ["v3"], "q9": ["v1", "v2"], "q10": ["v3"],
}
OUTPUTS = {
    "q1": ["v1"], "q2": ["v1"], "q3": ["v1", "v3"], "q4": ["v1", "v2", "v3"], "q5": ["v1", "v2", "v3"],
    "q6": ["v3_median", "v3_std"], "q7": ["range_v1_v2"], "q8": ["v3"], "q9": ["r2"], "q10": ["v3", "count"],
}
OPERATION = {
    "q1": "Sum v1 by id1", "q2": "Sum v1 by id1, id2", "q3": "Sum v1 and mean v3 by id3",
    "q4": "Mean of v1, v2, v3 by id4", "q5": "Sum of v1, v2, v3 by id6",
    "q6": "Median and sample std of v3 by id4, id5", "q7": "Max v1 - min v2 by id3",
    "q8": "Top two v3 by id6", "q9": "Squared Pearson correlation of v1 and v2 by id2, id4",
    "q10": "Sum v3 and count rows by all six IDs",
}
SQL = {
    "q1": "SELECT id1, CAST(sum(v1) AS BIGINT) AS v1 FROM h2o GROUP BY id1",
    "q2": "SELECT id1, id2, CAST(sum(v1) AS BIGINT) AS v1 FROM h2o GROUP BY id1, id2",
    "q3": "SELECT id3, CAST(sum(v1) AS BIGINT) AS v1, avg(v3) AS v3 FROM h2o GROUP BY id3",
    "q4": "SELECT id4, avg(v1) AS v1, avg(v2) AS v2, avg(v3) AS v3 FROM h2o GROUP BY id4",
    "q5": "SELECT id6, CAST(sum(v1) AS BIGINT) AS v1, CAST(sum(v2) AS BIGINT) AS v2, sum(v3) AS v3 "
          "FROM h2o GROUP BY id6",
    "q6": "SELECT id4, id5, median(v3) AS v3_median, stddev_samp(v3) AS v3_std FROM h2o GROUP BY id4, id5",
    "q7": "SELECT id3, CAST(max(v1) AS BIGINT) - min(v2) AS range_v1_v2 FROM h2o GROUP BY id3",
    "q8": "SELECT id6, unnest(max(v3, 2)) AS v3 FROM h2o WHERE v3 IS NOT NULL GROUP BY id6",
    "q9": "SELECT id2, id4, power(corr(v1, v2), 2) AS r2 FROM h2o GROUP BY id2, id4",
    "q10": "SELECT id1, id2, id3, id4, id5, id6, sum(v3) AS v3, count(*) AS count "
           "FROM h2o GROUP BY id1, id2, id3, id4, id5, id6",
}
INPUT_SCHEMA = pa.schema([
    ("id1", pa.string()), ("id2", pa.string()), ("id3", pa.string()),
    ("id4", pa.int32()), ("id5", pa.int32()), ("id6", pa.int32()),
    ("v1", pa.int32()), ("v2", pa.int32()), ("v3", pa.float64()),
])
FLOAT_RTOL = FLOAT_ATOL = 1e-11
CORR_RTOL, CORR_ATOL = 1e-11, 2e-14
GROUPBY = dict(as_index=False, sort=False, observed=True, dropna=False)
TIMING = {
    "metal": "Public ABI v1 wrapper on the pandas frame with output='pandas': fresh native input snapshots, "
             "native execution and pandas result construction",
    "pandas": "Stock pandas groupby on the same frame (db-benchmark style), result as a pandas DataFrame",
    "polars": "pl.from_pandas, eager Polars group_by and DataFrame.to_pandas()",
    "duckdb": "SQL over the registered pandas frame (PANDAS_SCAN) and .df(); registration outside the timer",
    "pyarrow": "pa.Table.from_pandas, Arrow group_by or the published Q6/Q8/Q9 adapters, and to_pandas()",
}


def columns(query):
    """Input columns read by one query, keys first."""
    return list(dict.fromkeys(KEYS[query] + MEASURES[query]))


def public_call(pkg, query, frame, execution="gpu"):
    """The metal arm: one public ABI v1 call from a pandas frame to a pandas frame."""
    options = {"execution": execution, "output": "pandas"}
    keys = KEYS[query]
    if query == "q1":
        return lambda: pkg.group_sum(frame, "id1", "v1", **options)
    if query == "q2":
        return lambda: pkg.group_sum(frame, keys, "v1", **options)
    if query == "q7":
        return lambda: pkg.group_max_minus_min(frame, "id3", "v1", "v2", result_name="range_v1_v2", **options)
    if query == "q8":
        return lambda: pkg.group_top_two(frame, "id6", "v3", **options)
    if query == "q9":
        return lambda: pkg.group_corr_squared(frame, keys, "v1", "v2", result_name="r2", **options)
    spec = {
        "q3": {"v1": ("v1", "sum"), "v3": ("v3", "mean")},
        "q4": {name: (name, "mean") for name in ("v1", "v2", "v3")},
        "q5": {name: (name, "sum") for name in ("v1", "v2", "v3")},
        "q6": {"v3_median": ("v3", "median"), "v3_std": ("v3", "std")},
        "q10": {"v3": ("v3", "sum"), "count": ("v3", "size")},
    }[query]
    by = keys[0] if len(keys) == 1 else keys
    return lambda: pkg.group_aggregate(frame, by, spec, **options)


def pandas_call(query, x):
    """Stock pandas, following the db-benchmark pandas solution with named outputs."""
    import pandas as pd

    keys = KEYS[query]
    if query in ("q1", "q2"):
        return lambda: x.groupby(keys, **GROUPBY).agg(v1=("v1", "sum"))
    if query == "q3":
        return lambda: x.groupby(keys, **GROUPBY).agg(v1=("v1", "sum"), v3=("v3", "mean"))
    if query == "q4":
        return lambda: x.groupby(keys, **GROUPBY).agg(v1=("v1", "mean"), v2=("v2", "mean"), v3=("v3", "mean"))
    if query == "q5":
        return lambda: x.groupby(keys, **GROUPBY).agg(v1=("v1", "sum"), v2=("v2", "sum"), v3=("v3", "sum"))
    if query == "q6":
        return lambda: x.groupby(keys, **GROUPBY).agg(v3_median=("v3", "median"), v3_std=("v3", "std"))
    if query == "q7":
        return lambda: (x.groupby(keys, **GROUPBY).agg(v1=("v1", "max"), v2=("v2", "min"))
                        .assign(range_v1_v2=lambda t: t["v1"].astype("int64") - t["v2"])[["id3", "range_v1_v2"]])
    if query == "q8":
        return lambda: (x[~x["v3"].isna()][["id6", "v3"]].sort_values("v3", ascending=False)
                        .groupby("id6", **GROUPBY).head(2))
    if query == "q9":
        return lambda: (x[["id2", "id4", "v1", "v2"]].groupby(keys, **GROUPBY)
                        .apply(lambda t: pd.Series({"r2": t["v1"].corr(t["v2"]) ** 2}), include_groups=False))
    return lambda: x.groupby(keys, **GROUPBY).agg(v3=("v3", "sum"), count=("v3", "size"))


def polars_call(query, x):
    import polars as pl

    keys, c = KEYS[query], pl.col

    def plan(df):
        if query == "q6":
            return df.group_by(keys).agg(c("v3").median().alias("v3_median"), c("v3").std().alias("v3_std"))
        if query == "q7":
            return df.group_by(keys).agg((c("v1").max().cast(pl.Int64) - c("v2").min()).alias("range_v1_v2"))
        if query == "q8":
            return df.drop_nulls("v3").group_by(keys).agg(c("v3").top_k(2)).explode("v3")
        if query == "q9":
            return df.group_by(keys).agg((pl.corr("v1", "v2") ** 2).alias("r2"))
        if query == "q10":
            return df.group_by(keys).agg(c("v3").sum(), pl.len().alias("count"))
        if query == "q3":
            return df.group_by(keys).agg(c("v1").sum(), c("v3").mean())
        op = "mean" if query == "q4" else "sum"
        return df.group_by(keys).agg(getattr(c(name), op)() for name in OUTPUTS[query])

    return lambda: plan(pl.from_pandas(x)).to_pandas()


def pyarrow_call(query, x, stack):
    keys = KEYS[query]
    if query == "q6":
        from bench.h2o_arrow_adapters import q6_arrow_query as arrow_query, quantile_workers
        groups = max(1, x.groupby(keys, observed=True, sort=False).ngroups)
        nworkers = quantile_workers(len(x) / groups)
        workers = stack.enter_context(ThreadPoolExecutor(max_workers=nworkers)) if nworkers > 1 else None
        return lambda: arrow_query(x, workers)
    if query == "q9":
        from bench.h2o_arrow_adapters import q9_arrow_query
        return lambda: q9_arrow_query(x)
    if query == "q8":
        from bench.h2o_arrow_top_two import grouped_top_two
        return lambda: grouped_top_two(pa.Table.from_pandas(x, preserve_index=False)).to_pandas()
    if query == "q7":
        def run():
            table = pa.Table.from_pandas(x, preserve_index=False)
            groups = table.group_by("id3").aggregate([("v1", "max"), ("v2", "min")])
            diff = pc.subtract(pc.cast(groups["v1_max"], pa.int64()), groups["v2_min"])
            return groups.select(["id3"]).append_column("range_v1_v2", diff).to_pandas()
        return run
    if query == "q10":
        operations = [("v3", "sum"), ([], "count_all")]
    elif query == "q3":
        operations = [("v1", "sum"), ("v3", "mean")]
    else:
        op = "mean" if query == "q4" else "sum"
        operations = [(name, op) for name in OUTPUTS[query]]

    def run():
        table = pa.Table.from_pandas(x, preserve_index=False)
        result = table.group_by(keys).aggregate(operations)
        return result.rename_columns(keys + OUTPUTS[query]).to_pandas()

    return run


def synthetic_table(rows, k=100, seed=108):
    """G1-shaped data with the R generator's types and value ranges (no missing values)."""
    rng = np.random.default_rng(seed)
    nk = max(rows // k, 1)
    small = pa.array([f"id{i:03d}" for i in range(1, k + 1)])
    large = pa.array([f"id{i:010d}" for i in range(1, nk + 1)])
    return pa.table({
        "id1": pc.take(small, pa.array(rng.integers(0, k, rows))),
        "id2": pc.take(small, pa.array(rng.integers(0, k, rows))),
        "id3": pc.take(large, pa.array(rng.integers(0, nk, rows))),
        "id4": pa.array(rng.integers(1, k + 1, rows, dtype=np.int32)),
        "id5": pa.array(rng.integers(1, k + 1, rows, dtype=np.int32)),
        "id6": pa.array(rng.integers(1, nk + 1, rows, dtype=np.int32)),
        "v1": pa.array(rng.integers(1, 6, rows, dtype=np.int32)),
        "v2": pa.array(rng.integers(1, 16, rows, dtype=np.int32)),
        "v3": pa.array(np.round(rng.uniform(0, 100, rows), 6)),
    }, schema=INPUT_SCHEMA)


def prepare_frame(table, query):
    """Project one query's columns; string keys become pandas categoricals, as in the published runs."""
    import pandas as pd

    names = columns(query)
    frame = table.select(names).to_pandas(categories=[name for name in names if name in CAT])
    for name in names:
        dtype = frame[name].dtype
        ok = (isinstance(dtype, pd.CategoricalDtype) if name in CAT
              else dtype == ("float64" if name == "v3" else "int32"))
        if not ok:
            raise ValueError(f"Unexpected input dtype for {name}: {dtype}")
    return frame


class Reference:
    """Stock pandas answer in canonical row order, for checking every arm's output."""

    def __init__(self, query, frame, answer):
        import pandas as pd

        self.query = query
        self.labels = {name: pd.Index(frame[name].cat.categories) for name in KEYS[query] if name in CAT}
        self.keys, self.values = self._canonical(answer, "pandas")
        self.rows = len(answer)

    def _key(self, column, name):
        import pandas as pd

        if name not in CAT:
            if column.isna().any():
                raise AssertionError(f"Null group key in {name}")
            return column.to_numpy(dtype=np.int64)
        labels = self.labels[name]
        if isinstance(column.dtype, pd.CategoricalDtype):
            codes = column.cat.codes.to_numpy()
            mapping = labels.get_indexer(column.cat.categories)
            if (codes < 0).any():
                raise AssertionError(f"Null group key in {name}")
            out = mapping[codes]
        else:
            out = labels.get_indexer(column.astype(object).to_numpy())
        if (out < 0).any():
            raise AssertionError(f"Group key {name} has labels that are not in the input")
        return out.astype(np.int64)

    def _canonical(self, answer, arm):
        import pandas as pd

        q = self.query
        expected = KEYS[q] + OUTPUTS[q]
        if not isinstance(answer, pd.DataFrame) or list(answer.columns) != expected:
            got = list(answer.columns) if isinstance(answer, pd.DataFrame) else type(answer).__name__
            raise AssertionError(f"{arm} {q}: expected a pandas DataFrame with columns {expected}, got {got}")
        keys = [self._key(answer[name], name) for name in KEYS[q]]
        values = {}
        for name in OUTPUTS[q]:
            column = answer[name]
            if column.dtype.kind in "iu":
                values[name] = column.to_numpy(dtype=np.int64)
            else:
                values[name] = column.to_numpy(dtype=np.float64, na_value=np.nan)
        # Q8 returns up to two rows per key: order within a key is free, multiplicity is not.
        sort_keys = keys + ([values["v3"]] if q == "q8" else [])
        order = np.lexsort(sort_keys[::-1]) if len(answer) else np.arange(0)
        return [k[order] for k in keys], {name: v[order] for name, v in values.items()}

    def check(self, answer, arm):
        q = self.query
        keys, values = self._canonical(answer, arm)
        if len(keys[0]) != self.rows:
            raise AssertionError(f"{arm} {q}: {len(keys[0]):,} rows, stock pandas {self.rows:,}")
        for name, got, want in zip(KEYS[q], keys, self.keys):
            if not np.array_equal(got, want):
                raise AssertionError(f"{arm} {q}: group keys in {name} differ from stock pandas")
        errors = {}
        for name in OUTPUTS[q]:
            got, want = values[name], self.values[name]
            if got.dtype.kind == "i" and want.dtype.kind == "i" or q == "q8":
                if not np.array_equal(got, want):
                    raise AssertionError(f"{arm} {q}: {name} differs from stock pandas")
                errors[name] = 0.0
                continue
            got, want = got.astype(np.float64), want.astype(np.float64)
            if not np.array_equal(np.isnan(got), np.isnan(want)):
                raise AssertionError(f"{arm} {q}: {name} is undefined in different groups than stock pandas")
            valid = ~np.isnan(want)
            a, b = got[valid], want[valid]
            if q == "q9":
                # As in bench.h2o_q9_pandas: tolerate rounding in |r|, so a small R² cannot pass
                # merely because it sits below a blanket absolute tolerance.
                a, b = np.sqrt(np.clip(a, 0, None)), np.sqrt(np.clip(b, 0, None))
                rtol, atol = CORR_RTOL, CORR_ATOL
            else:
                rtol, atol = FLOAT_RTOL, FLOAT_ATOL
            if not np.allclose(a, b, rtol=rtol, atol=atol):
                worst = float(np.max(np.abs(a - b) - rtol * np.abs(b)))
                raise AssertionError(f"{arm} {q}: {name} differs from stock pandas beyond tolerance ({worst:.3g})")
            errors[name] = float(np.max(np.abs(a - b), initial=0.0))
        return {"matches": "stock pandas", "rows": self.rows, "max_abs_error": errors}


def schedule(arms, cycles, seed):
    """Latin-square rounds: per cycle, every arm takes every position once."""
    rng = random.Random(seed)
    for _ in range(cycles):
        order = list(arms)
        rng.shuffle(order)
        shifts = list(range(len(order)))
        rng.shuffle(shifts)
        for shift in shifts:
            yield [order[(i + shift) % len(order)] for i in range(len(order))]


def timed(call):
    start = time.perf_counter_ns()
    result = call()
    return (time.perf_counter_ns() - start) / 1e6, result


def sha256(path):
    from bench.h2o_input import sha256 as digest
    return digest(path)


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def host_info():
    def sysctl(name):
        try:
            return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": sysctl("machdep.cpu.brand_string"),
            "cpu_count": os.cpu_count(), "memory_bytes": int(sysctl("hw.memsize") or 0) or None}


def package_versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "pyarrow", "polars", "duckdb"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Canonical no-NA H2O Feather file from bench.h2o_input")
    source.add_argument("--rows", type=int, help="Generate this many synthetic G1 rows instead")
    parser.add_argument("--k", type=int, default=100, help="Synthetic group cardinality parameter K (default 100)")
    parser.add_argument("--data-seed", type=int, default=108, help="Synthetic data seed (default 108)")
    parser.add_argument("--input-sha256", help="Expected SHA-256 of --input")
    parser.add_argument("--queries", nargs="+", choices=QUERIES, default=list(QUERIES))
    parser.add_argument("--arms", nargs="+", choices=ARMS,
                        help="Arms to time (default: all five; polars and duckdb are skipped if not installed)")
    parser.add_argument("--execution", choices=("gpu", "auto", "cpu"), default="gpu",
                        help="metal arm route (default gpu, which must issue GPU work on every call)")
    parser.add_argument("--cycles", type=int, default=2, help="Each cycle runs one round per arm (default 2)")
    parser.add_argument("--seed", type=int, default=20261106, help="Round-order seed")
    parser.add_argument("--threads", type=int, default=os.cpu_count(),
                        help="Threads for Polars, DuckDB and PyArrow (default: all logical CPUs)")
    parser.add_argument("--out", type=Path, required=True, help="JSON report, rewritten after every sample")
    args = parser.parse_args()
    if args.cycles < 1 or args.threads < 1 or (args.rows is not None and args.rows < 1) or args.k < 1:
        parser.error("--cycles, --threads, --rows and --k must be positive")

    # Stock pandas Q9 divides by a zero standard deviation for constant groups (the result is NaN).
    warnings.filterwarnings("ignore", "invalid value encountered in divide", RuntimeWarning)
    skipped = []
    if args.arms is None:
        args.arms = [arm for arm in ARMS if arm not in ("polars", "duckdb") or importlib.util.find_spec(arm)]
        skipped = [arm for arm in ARMS if arm not in args.arms]
        for arm in skipped:
            print(f"Skipping the {arm} arm: the {arm} package is not installed.", flush=True)
    for arm in ("polars", "duckdb"):
        if arm in args.arms and not importlib.util.find_spec(arm):
            parser.error(f"--arms {arm} needs the {arm} package")
    # Polars sizes its thread pool when first imported.
    if "polars" in sys.modules and "polars" in args.arms:
        parser.error("Import bench.h2o_suite_pandas before polars so --threads can size the Polars pool")
    os.environ["POLARS_MAX_THREADS"] = str(args.threads)
    import metal_arrow as ma
    from metal_arrow import _residency
    from bench.h2o_group_sum_replay import loaded_library, memory

    started = datetime.now(timezone.utc).isoformat()
    pa.set_cpu_count(args.threads)
    setup = {}
    setup["metal_context_ms"], ctx = timed(ma.get_context)
    library = loaded_library(ctx.lib.ma_table_group_aggregate)
    if args.execution == "gpu" and not ctx.metal:
        parser.error("--execution gpu needs a Metal build and device; pass --execution cpu or auto otherwise")
    if args.input is not None:
        path = args.input.resolve(strict=True)
        digest = sha256(path)
        if args.input_sha256 and digest != args.input_sha256:
            raise ValueError(f"{path} has SHA-256 {digest}, expected {args.input_sha256}")
        setup["read_feather_ms"], table = timed(lambda: feather.read_table(path, memory_map=True))
        if table.schema.remove_metadata() != INPUT_SCHEMA:
            raise ValueError(f"Expected the H2O G1 schema {INPUT_SCHEMA}, got {table.schema}")
        if any(column.null_count for column in table.columns):
            raise ValueError("Expected the no-NA H2O fixture")
        source_info = {"kind": "feather", "path": str(path), "sha256": digest, "rows": len(table)}
    else:
        setup["generate_ms"], table = timed(lambda: synthetic_table(args.rows, args.k, args.data_seed))
        source_info = {"kind": "synthetic", "rows": args.rows, "k": args.k, "seed": args.data_seed}
    out = args.out.resolve()
    stage = out.with_suffix(".partial")
    if args.input is not None and path in (out, stage):
        parser.error("Choose an output path separate from the input")
    out.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "harness": "bench.h2o_suite_pandas", "harness_sha256": sha256(Path(__file__)),
        "started_at_utc": started, "source": {"commit": git("rev-parse", "HEAD"),
                                              "status": git("status", "--short", "--", "python", "src", "include", "bench")},
        "library": str(library), "library_sha256": sha256(library), "metal": ctx.metal, "execution": args.execution,
        "host": host_info(), "packages": package_versions(),
        "threads": {"requested": args.threads, "pyarrow": pa.cpu_count()},
        "memory_limit_setting": os.environ.get("MA_MEMORY_LIMIT"), "input": source_info, "arms": args.arms,
        "skipped_arms": skipped,
        "cycles": args.cycles, "seed": args.seed, "timing": {arm: TIMING[arm] for arm in args.arms},
        "validation": {"reference": "stock pandas, computed once before timing", "float_rtol": FLOAT_RTOL,
                       "float_atol": FLOAT_ATOL, "q9_abs_r_rtol": CORR_RTOL, "q9_abs_r_atol": CORR_ATOL},
        "setup": setup, "queries": {},
    }

    def save():
        stage.write_text(json.dumps(report, indent=2) + "\n")

    if "polars" in args.arms:
        import polars as pl
        report["threads"]["polars"] = pl.thread_pool_size()
    con = None
    if "duckdb" in args.arms:
        import duckdb
        con = duckdb.connect(":memory:", config={"threads": str(args.threads)})
        report["threads"]["duckdb"] = con.execute("SELECT current_setting('threads')").fetchall()[0][0]
    try:
        for q in args.queries:
            entry = {"operation": OPERATION[q], "keys": KEYS[q], "outputs": OUTPUTS[q]}
            report["queries"][q] = entry
            entry["frame_ms"], frame = timed(lambda: prepare_frame(table, q))
            entry["input_dtypes"] = {k: str(v) for k, v in frame.dtypes.items()}
            entry["category_code_dtypes"] = {k: str(frame[k].cat.codes.dtype) for k in frame if k in CAT}
            entry["reference_ms"], answer = timed(pandas_call(q, frame))
            reference = Reference(q, frame, answer)
            del answer
            entry["output_rows"] = reference.rows
            with ExitStack() as stack:
                if con is not None:
                    con.register("h2o", frame)
                    stack.callback(con.unregister, "h2o")
                    entry["duckdb_sql"] = SQL[q]
                    plan = "\n".join(row[1] for row in con.execute("EXPLAIN " + SQL[q]).fetchall())
                    if "PANDAS_SCAN" not in plan:
                        raise AssertionError("Expected DuckDB to scan the registered pandas frame")
                makers = {"metal": lambda: public_call(ma, q, frame, args.execution),
                          "pandas": lambda: pandas_call(q, frame), "polars": lambda: polars_call(q, frame),
                          "duckdb": lambda: (lambda sql=SQL[q]: con.execute(sql).df()),
                          "pyarrow": lambda: pyarrow_call(q, frame, stack)}
                calls = {arm: makers[arm]() for arm in args.arms}

                def sample(arm):
                    gc.collect()
                    if arm == "metal":
                        before, imports = ctx.counters(), dict(_residency.stats)
                    ms, result = timed(calls[arm])
                    row = {"ms": ms}
                    if arm == "metal":
                        counters = {k: v - before[k] for k, v in ctx.counters().items()}
                        residency = {k: v - imports[k] for k, v in _residency.stats.items()}
                        if args.execution == "gpu" and (counters["gpu_operations"] < 1 or counters["gpu_dispatches"] < 1):
                            raise AssertionError(f"metal {q} issued no GPU work: {counters}")
                        if residency["unregistered_imports"] < 1:
                            raise AssertionError(f"metal {q} took no fresh input snapshot: {residency}")
                        row.update(counters=counters, residency=residency, native_peak_bytes=memory(ctx)["peak_bytes"])
                    row["output_dtypes"] = {k: str(v) for k, v in result.dtypes.items()}
                    row["validation"] = reference.check(result, arm)
                    return row

                entry["warmups"], entry["rounds"] = {}, []
                save()
                for arm in calls:
                    entry["warmups"][arm] = sample(arm)
                    print(f"{q} warm-up {arm}: {entry['warmups'][arm]['ms']:.2f} ms", flush=True)
                    save()
                for order in schedule(list(calls), args.cycles, args.seed):
                    rows = {}
                    entry["rounds"].append({"order": order, "arms": rows})
                    for arm in order:
                        rows[arm] = sample(arm)
                        save()
                    print(f"{q} " + "  ".join(f"{arm} {rows[arm]['ms']:.2f} ms" for arm in order), flush=True)
                times = {arm: [r["arms"][arm]["ms"] for r in entry["rounds"]] for arm in calls}
                entry["median_ms"] = {arm: median(t) for arm, t in times.items()}
                entry["min_ms"] = {arm: min(t) for arm, t in times.items()}
                entry["max_ms"] = {arm: max(t) for arm, t in times.items()}
                save()
            del frame, reference, calls
            gc.collect()
    finally:
        if con is not None:
            con.close()
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    stage.replace(out)

    arms = args.arms
    print(f"\nMedian ms over {args.cycles * len(arms)} rounds; validated against stock pandas. "
          f"x = arm time / metal time." if "metal" in arms else "\nMedian ms; validated against stock pandas.")
    print("query  " + "".join(f"{arm:>20}" for arm in arms))
    for q, entry in report["queries"].items():
        base = entry["median_ms"].get("metal")
        cells = []
        for arm in arms:
            ms = entry["median_ms"][arm]
            cells.append(f"{ms:10.2f}" + (f" ({ms / base:6.1f}x)" if base and arm != "metal" else " " * 10))
        print(f"{q:5}  " + "".join(f"{cell:>20}" for cell in cells))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
