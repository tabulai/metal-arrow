"""Compare the public read_parquet call in installed wheels on SF10 lineitem."""

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import parquet as mp


def measure(path, with_price, context):
    columns = ["l_orderkey", "l_partkey", "l_shipdate"]
    transforms = {"l_shipdate": mp.date_days()}
    if with_price:
        columns.append("l_extendedprice")
        transforms["l_extendedprice"] = mp.unscaled(2)
    times, dispatches = [], []
    for trial in range(6):
        previous = context.counters()["gpu_dispatches"]
        start = perf_counter_ns()
        table = ma.read_parquet(path, columns, transforms=transforms)
        elapsed = (perf_counter_ns() - start) / 1e6
        if trial:
            times.append(elapsed)
            dispatches.append(context.counters()["gpu_dispatches"] - previous)
        if trial < 5:
            del table
    actual = table.to_arrow()
    actual.validate(full=True)
    assert len(actual) == 59_986_052
    for name in columns:
        values = pq.read_table(path, columns=[name])[name]
        expected = transforms[name](values) if name in transforms else values
        assert actual[name].equals(expected), (path, name)
        del values, expected
    return dict(columns=columns, rows=len(actual), median_ms=median(times), ms=times, gpu_dispatches=dispatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    pa.set_cpu_count(16)
    pa.set_io_thread_count(8)
    context = ma.get_context()
    assert context.metal and Path(context.lib._name).resolve().is_relative_to(Path(sys.prefix).resolve())
    runs = {}
    for folder in args.folders:
        path = folder / "lineitem.parquet"
        runs[folder.name] = {
            "writer": pq.read_metadata(path).created_by,
            "with_price": measure(path, True, context),
            "without_price": measure(path, False, context),
        }
        print(folder.name, runs[folder.name]["with_price"]["median_ms"], flush=True)
    result = dict(version=ma.__version__, python=platform.python_version(), pyarrow=pa.__version__,
                  native_available=mp.native_available(), runs=runs)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
