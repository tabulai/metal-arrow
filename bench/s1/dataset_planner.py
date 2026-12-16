"""Time lazy Dataset plans against the same queries with explicit materialization.

    PYTHONPATH=python python3 bench/s1/dataset_planner.py --execution gpu
"""

import argparse
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma


def compare(name, materialized, lazy, expected, repeats):
    # Warm both plans, then alternate which runs first. Export to Arrow
    # inside the timer so async GPU work finishes before stopping the clock.
    samples = [[], []]
    plans = [materialized, lazy]
    for trial in range(repeats + 1):
        for index in (0, 1) if trial % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            result = plans[index]().to_arrow()
            elapsed = (perf_counter_ns() - start) / 1e6
            if not result.equals(expected):
                raise AssertionError(f"{name} failed the Arrow comparison on trial {trial}, plan {index}")
            if trial:
                samples[index].append(elapsed)
            del result
    full, optimized = map(median, samples)
    print(f"{name}   materialized {full:.3f} ms   lazy {optimized:.3f} ms   {full / optimized:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution", choices=("cpu", "gpu", "auto"), default="auto")
    parser.add_argument("--rows", type=int, default=1 << 20)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.rows <= 10 or args.repeats < 1:
        parser.error("Use more than 10 rows and at least one repetition")
    rng = np.random.default_rng(42)
    source = pa.table({
        "id": np.arange(args.rows),
        "score": rng.integers(0, 1 << 16, size=args.rows),
        **{f"payload_{i}": rng.integers(0, 1 << 32, size=args.rows) for i in range(6)},
    })
    print(f"{args.rows:,} rows   {args.execution} execution   {args.repeats} warm pairs")

    ordered = ma.dataset(ma.table(source), execution=args.execution).sort_by("score", ascending=False)
    top = ordered.head(10)
    indices = pc.sort_indices(source, sort_keys=[("score", "descending")])
    compare("Resident top 10", lambda: ordered.collect().head(10), top.collect,
            source.take(indices[:10]), args.repeats)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "wide.parquet"
        pq.write_table(source, path, row_group_size=65536)
        scan = ma.dataset(path, execution=args.execution)
        ids = np.arange(0, args.rows, 32)
        dimension = ma.table(pa.table({"id": ids, "region": ids % 7}))

        def join(left):
            return left.join(dimension, "id", how="inner").select("score", "region")

        def full_scan_join():
            # Keep join planning and execution identical after importing all columns.
            return join(ma.dataset(scan.collect(), execution=args.execution)).collect()

        query = join(scan)
        expected = pa.table({"score": source["score"].take(ids), "region": ids % 7})
        print(f"Parquet columns   {source.num_columns} available   {query.projected_columns} requested")
        compare("Parquet join", full_scan_join, query.collect, expected, args.repeats)


if __name__ == "__main__":
    main()
