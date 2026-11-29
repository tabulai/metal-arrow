"""Time H2O Q2 from one prepared pandas categorical DataFrame through pandas output.

The Metal arm calls the public ma.group_sum, which lowers onto the ABI v1 entry
point ma_table_group_aggregate.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics

import metal_arrow as ma
from metal_arrow import _residency
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library
from bench.h2o_input import sha256
from bench.h2o_q2_paired import COLUMNS, orders
from bench.h2o_run import timed, verify


KEYS = ["id1", "id2"]


def queries(frame):
    def metal():
        return ma.group_sum(frame, KEYS, "v1", execution="gpu").to_pandas()

    def arrow():
        table = pa.Table.from_pandas(frame, preserve_index=False)
        result = table.group_by(KEYS).aggregate([("v1", "sum")])
        return result.rename_columns(COLUMNS).to_pandas()

    def pandas():
        grouped = frame.groupby(KEYS, observed=True, sort=False)["v1"].sum()
        return grouped.astype("int64", copy=False).reset_index()

    return {"metal": metal, "pyarrow": arrow, "pandas": pandas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="Existing full Polars Q2 references")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=1, help="Six paired rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    pa.set_cpu_count(20)
    library = args.library.resolve(strict=True)
    os.environ["MA_LIBRARY"] = str(library)
    if not hasattr(pd.DataFrame, "__arrow_c_stream__"):
        parser.error("This pandas version cannot supply the Arrow stream required by public group_sum")
    context_ms, ctx = timed(ma.get_context)
    if not ctx.metal or loaded_library(ctx.lib.ma_table_group_aggregate) != library:
        raise RuntimeError("Public group_sum must use ma_table_group_aggregate from the selected Metal build")
    load_ms, table = timed(lambda: feather.read_table(args.input, columns=list(COLUMNS), memory_map=True))
    setup_ms, frame = timed(lambda: table.to_pandas(categories=KEYS))
    del table
    if frame.v1.dtype != "int32" or not all(isinstance(frame[k].dtype, pd.CategoricalDtype) for k in KEYS):
        raise TypeError(f"Unexpected pandas frame types: {frame.dtypes}")
    reference = args.scratch / f"{args.input.stem}-q2-polars.feather"
    run = queries(frame)
    data = {
        "query": "H2O Q2 from pandas frame to pandas frame", "input": str(args.input.resolve()),
        "input_rows": len(frame), "input_sha256": sha256(args.input), "reference_sha256": sha256(reference),
        "library": str(library), "library_sha256": sha256(library), "harness_sha256": sha256(Path(__file__)),
        "pandas": pd.__version__, "pyarrow": pa.__version__, "pyarrow_threads": pa.cpu_count(),
        "load_feather_ms": load_ms, "prepare_pandas_frame_ms": setup_ms, "metal_context_ms": context_ms,
        "category_code_dtypes": {k: str(frame[k].cat.codes.dtype) for k in KEYS},
        "cycles": args.cycles, "seed": args.seed, "warmups": {}, "rounds": [],
    }
    print(f"Feather mmap {load_ms:.2f} ms; frame setup {setup_ms:.2f} ms; Metal context {context_ms:.2f} ms", flush=True)

    def sample(arm):
        gc.collect()
        if arm == "metal":
            before = ctx.counters()
            residency = dict(_residency.stats)
        elapsed, result = timed(run[arm])
        sample_data = {"ms": elapsed}
        if arm == "metal":
            counters = {k: v - before[k] for k, v in ctx.counters().items()}
            if counters["gpu_operations"] != 1 or counters["gpu_dispatches"] < 1:
                raise AssertionError("Public pandas-input route did not issue one native GPU group_sum")
            sample_data["gpu_counters"] = counters
            sample_data["residency"] = {k: v - residency[k] for k, v in _residency.stats.items()}
        if (tuple(result.columns) != COLUMNS or result.v1.dtype != "int64"
                or not isinstance(result.index, pd.RangeIndex)
                or not all(isinstance(result[k].dtype, pd.CategoricalDtype) for k in KEYS)):
            raise AssertionError(f"{arm} returned an unexpected pandas frame: {result.dtypes}")
        actual = pa.Table.from_pandas(result, preserve_index=False)
        sample_data["validation"] = verify(actual, "q2", reference, False)
        return sample_data

    data["warmups"] = {arm: sample(arm) for arm in run}
    for order in orders(args.cycles, args.seed, run):
        data["rounds"].append({"order": list(order), "arms": {arm: sample(arm) for arm in order}})
    data["median_ms"] = {arm: statistics.median(r["arms"][arm]["ms"] for r in data["rounds"]) for arm in run}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_suffix(".partial")
    staging.write_text(json.dumps(data, indent=2) + "\n")
    staging.replace(args.out)
    print(json.dumps(data["median_ms"]), flush=True)


if __name__ == "__main__":
    main()
