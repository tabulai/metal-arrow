"""Time everyday operations on a default pandas frame with and without accelerator mode.

    PYTHONPATH=python python3 -B -m bench.pandas_dropin.default_frame [--sizes N ...] [--out report.json]

The frame is what pandas builds by default: NumPy-backed integers and floats
and a datetime column. The cases are sorts, row selection, merges with a
customer table and group-bys. The wide-frame cases select and sort the rows of
a second frame of 1,000 float columns, which pandas holds in one block, with a
thousandth as many rows. Each case runs stock pandas and accelerator mode
in alternation in one process. The accelerated result is checked against stock
pandas before timing (against its stable sort for single-key sorts), and the
report records how many calls of each routed operation the timed runs made and
the time spent in them.
"""
import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import metal_arrow.pandas as mp

SIZES = (1 << 20, 1 << 22, 1 << 24)


def frame(rows, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "customer_id": rng.integers(0, max(rows // 8, 1), rows),
        "store": rng.integers(0, 50, rows).astype(np.int32),
        "amount": rng.normal(100, 30, rows),
        "qty": rng.integers(1, 9, rows),
        "day": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, rows), unit="D"),
    })


ROUTED = ("numpy_argsort", "numpy_lexsort", "numpy_take", "numpy_join", "numpy_factorize")
WIDE_COLUMNS = 1000


def wide_frame(rows, seed):
    rng = np.random.default_rng(seed + 1)
    return pd.DataFrame({f"w{i}": rng.normal(size=rows) for i in range(WIDE_COLUMNS)})


def cases(df):
    rng = np.random.default_rng(1)
    positions = rng.integers(0, len(df), len(df))
    # Nine customers in ten are known, so a left merge fills the rest in.
    known = rng.permutation(max(len(df) // 8, 1))
    known = known[:max(len(known) * 9 // 10, 1)]
    customers = pd.DataFrame({"customer_id": known, "segment": rng.integers(0, 5, len(known)).astype(np.int8),
                              "credit": rng.normal(1000, 200, len(known))})
    wide = wide_frame(max(len(df) // WIDE_COLUMNS, 1), len(df))
    wide_positions = rng.permutation(len(wide))
    wide_name = f"wide ({len(wide):,} x {WIDE_COLUMNS:,})"
    return {
        "sort_values, one int key": dict(by="customer_id"),
        "sort_values, one float key": dict(by="amount"),
        "sort_values, date key descending": dict(by="day", ascending=False),
        "sort_values, two keys": dict(by=["store", "amount"]),
        "sort_values, three keys": dict(by=["store", "day", "customer_id"], ascending=[True, False, True]),
        "one column: Series.sort_values": dict(series="amount"),
        "positions only: Series.argsort": dict(argsort="customer_id"),
        "rows by position: df.iloc[...]": dict(run=lambda frame: frame.iloc[positions]),
        "Boolean filter: df[amount > 100]": dict(run=lambda frame: frame[frame["amount"] > 100]),
        "drop_duplicates(customer_id)": dict(run=lambda frame: frame.drop_duplicates("customer_id")),
        "merge(customers), left": dict(run=lambda frame: frame.merge(customers, on="customer_id", how="left")),
        "merge(customers), inner": dict(run=lambda frame: frame.merge(customers, on="customer_id")),
        "groupby(customer_id).size()": dict(run=lambda frame: frame.groupby("customer_id").size()),
        "groupby(customer_id): sum, mean": dict(run=lambda frame: frame.groupby("customer_id").agg(
            total=("amount", "sum"), mean=("amount", "mean"))),
        "groupby(store).amount.sum()": dict(run=lambda frame: frame.groupby("store")["amount"].sum()),
        "groupby([store, customer_id]).sum()": dict(
            run=lambda frame: frame.groupby(["store", "customer_id"])["amount"].sum()),
        "customer_id.value_counts()": dict(run=lambda frame: frame["customer_id"].value_counts()),
        f"{wide_name}: iloc[...]": dict(run=lambda frame: wide.iloc[wide_positions]),
        f"{wide_name}: w0 > 0": dict(run=lambda frame: wide[wide["w0"] > 0]),
        f"{wide_name}: sort_values": dict(run=lambda frame: wide.sort_values("w1", kind="stable")),
    }


def call(df, kind=None, **options):
    extra = {} if kind is None else {"kind": kind}
    if "run" in options:
        return options["run"](df)
    if "series" in options:
        return df[options["series"]].sort_values(**extra)
    if "argsort" in options:
        return df[options["argsort"]].argsort(**extra)
    return df.sort_values(**options, **extra)


def timed(fn):
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1e3


def measure(df, name, options, rounds):
    with mp.disabled():
        # Several keys are stable in pandas whatever the kind; the other cases have no kind.
        exact = isinstance(options.get("by"), list) or "run" in options
        expected = call(df, kind=None if exact else "stable", **options)
    actual = call(df, **options)
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    else:
        pd.testing.assert_series_equal(actual, expected, check_exact=True)
    del actual, expected
    mp.reset_stats()
    stock, accelerated = [], []
    for _ in range(rounds):
        with mp.disabled():
            stock.append(timed(lambda: call(df, **options)))
        accelerated.append(timed(lambda: call(df, **options)))
    status = mp.status()
    routed = {op: status["calls"].get(op, {}).get("native", 0) for op in ROUTED}
    routed_ms = {op: round(status["seconds"].get(op, {}).get("native", 0) * 1e3 / rounds, 3) for op in routed}
    return dict(case=name, rows=len(df), routed_calls=routed, routed_ms_per_run=routed_ms,
                samples_ms=dict(pandas=stock, accelerator=accelerated),
                median_ms=dict(pandas=round(statistics.median(stock), 3),
                               accelerator=round(statistics.median(accelerated), 3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    mp.install()
    root = Path(__file__).resolve().parents[2]
    git = lambda *command: subprocess.run(["git", *command], cwd=root, capture_output=True, text=True).stdout.strip()
    report = dict(commit=git("rev-parse", "HEAD"), modified=bool(git("status", "--porcelain", "--untracked-files=no")),
                  machine=platform.machine(), macos=platform.mac_ver()[0], python=sys.version.split()[0],
                  pandas=pd.__version__, numpy=np.__version__, min_rows=mp.status()["min_rows"],
                  rounds=args.rounds, seed=args.seed, results=[])
    print(f"{'rows':>11}  {'case':38} {'pandas':>9} {'accelerator':>12} {'speedup':>8} "
          f"{'sort':>8} {'gather':>8} {'match':>8} {'keys':>8}")
    for rows in args.sizes:
        df = frame(rows, args.seed)
        for name, options in cases(df).items():
            entry = measure(df, name, options, args.rounds)
            report["results"].append(entry)
            median = entry["median_ms"]
            spent = entry["routed_ms_per_run"]
            print(f"{rows:>11,}  {name:38} {median['pandas']:8.1f}  {median['accelerator']:11.1f} "
                  f"{median['pandas'] / median['accelerator']:7.1f}x "
                  f"{spent['numpy_argsort'] + spent['numpy_lexsort']:7.1f} {spent['numpy_take']:8.1f} "
                  f"{spent['numpy_join']:8.1f} {spent['numpy_factorize']:8.1f}", flush=True)
        del df
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
