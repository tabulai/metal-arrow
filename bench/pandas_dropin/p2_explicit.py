"""R2 diagnostic for the explicit three-operation API on the frozen Arrow P2 inputs.

Run one execution mode per process. Example from the repository root:
    PYTHONPATH=python python3 -B -m bench.pandas_dropin.p2_explicit \
        --size 16M --execution gpu --out /tmp/p2-r2-gpu.json
"""
import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import pandas as pd
import pyarrow as pa

from . import p2_fixture as fixture
from .p2 import ROOT, digest, process_memory, source_info


def snapshot():
    from metal_arrow import _ffi, _residency, get_context

    ctx = get_context()
    mem = _ffi.MemoryInfo(ctypes.sizeof(_ffi.MemoryInfo), _ffi.RUNTIME_ABI_VERSION)
    ctx.check(ctx.lib.ma_context_memory_info(ctx.handle, ctypes.byref(mem)))
    return {
        "counters": dict(ctx.counters(), imported_bytes=_residency.stats["imported_bytes"]),
        "native_memory": {name: getattr(mem, name) for name, _ in mem._fields_
                          if name not in ("abi_version", "struct_size", "reserved")},
    }


def pipeline(fact, dim, execution, mark, *, keep_stages=False):
    import metal_arrow as ma
    mark("import")
    # Materialize the fact RangeIndex as a payload so filtering preserves its labels.
    fact_table = pa.Table.from_pandas(fact, preserve_index=True)
    dim_table = pa.Table.from_pandas(dim, preserve_index=False)
    mark("from_pandas")
    selected = ma.filter_where(fact_table, "amount", ">", 0, execution=execution)
    mark("filter")
    # A pandas column-on-column merge discards the selected row labels.
    merged = ma.left_join_unique(selected.select(fact.columns), dim_table, on="customer_id",
                                 execution=execution)
    mark("join")
    groups = ma.group_sum(merged, "region_id", "amount", overflow="wrap", execution=execution)
    mark("group_sum")
    result = groups.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True).set_index("region_id")["amount"]
    mark("to_pandas")
    return (result, selected, merged) if keep_stages else result


def measure(size, execution, repeat):
    limits = fixture.load_manifest()["cases"][size]["budget_bytes"]
    os.environ["MA_MEMORY_LIMIT"] = str(limits["native_charged"])
    start = perf_counter_ns()
    fact, dim = fixture.make_frames(size, "arrow")
    prepare_ms = (perf_counter_ns() - start) / 1e6
    if "metal_arrow" in sys.modules:
        raise RuntimeError("invoke the explicit diagnostic in a fresh process")
    samples = []
    for _ in range(repeat):
        ticks = {"start": perf_counter_ns()}
        result = pipeline(fact, dim, execution, lambda stage: ticks.update({stage: perf_counter_ns()}))
        end = perf_counter_ns()
        verified = fixture.verify_result(size, "arrow", result)
        previous = ticks["start"]
        costs = {}
        for name, tick in list(ticks.items())[1:]:
            costs[name] = (tick - previous) / 1e6
            previous = tick
        samples.append({"elapsed_ms": (end - ticks["start"]) / 1e6, "stage_ms": costs})
        del result
    process_peak = process_memory()
    memory = snapshot()["native_memory"]
    inputs = fixture.verify_inputs(size, "arrow", fact, dim)
    # Collect counters and verify every intermediate on a separate untimed replay.
    marks = {"start": snapshot()}
    result, selected, merged = pipeline(fact, dim, execution, lambda stage: marks.update({stage: snapshot()}),
                                        keep_stages=True)
    fixture.verify_result(size, "arrow", result)
    filtered_frame = selected.select(fact.columns).to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
    filtered_frame.index = pd.Index(selected["__index_level_0__"].to_numpy(), dtype="int64")
    joined_frame = merged.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
    stages = fixture.verify_stages(size, "arrow", fact, dim, filtered_frame, joined_frame)
    deltas = {}
    before = marks.pop("start")
    for name, after in marks.items():
        delta = {k: v - before["counters"][k] for k, v in after["counters"].items()}
        deltas[name] = dict(delta, native_memory_after=after["native_memory"])
        before = after
    for name in ("filter", "join", "group_sum"):
        if (deltas[name]["gpu_dispatches"] > 0) != (execution == "gpu"):
            raise AssertionError(f"unexpected dispatch count for {execution} {name}")
    peaks = {"native_charged": memory["peak_bytes"], "process_footprint": process_peak["lifetime_peak_footprint_bytes"]}
    from metal_arrow import get_context
    library = Path(get_context().lib._name)
    return {
        "case": size, "variant": "arrow", "execution": execution,
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "macos": platform.mac_ver()[0], "python": platform.python_version(), "pandas": pd.__version__,
        "pyarrow": pa.__version__, "manifest_sha256": digest(fixture.MANIFEST_PATH),
        "adr_sha256": digest(ROOT / "docs/adr/0008-pandas-p2-relational-pilot.md"),
        "source": source_info(ROOT, library, "candidate"), "runner_sha256": digest(Path(__file__)),
        "prepare_ms": prepare_ms, "samples": samples, "inputs": inputs, "result": verified,
        "verified_stages": stages, "replay_stage_counters": deltas,
        "native_memory_through_samples": memory, "process_memory_through_samples": process_peak,
        "memory_budgets": {k: {"limit_bytes": limit, "peak_bytes": peaks[k], "within_limit": peaks[k] <= limit}
                           for k, limit in limits.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=fixture.SIZES, default="smoke")
    parser.add_argument("--execution", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--repeat", type=int, default=3, help="one first use, followed by repeated calls")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    record = measure(args.size, args.execution, args.repeat)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(args.out, record["verified_stages"], record["result"]["output_sha256"])


if __name__ == "__main__":
    main()
