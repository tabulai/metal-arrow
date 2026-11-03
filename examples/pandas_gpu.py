"""Three executable pandas/Metal Arrow examples and an honest timing comparison.

Run from the checkout: python3 -m examples.pandas_gpu --rows 100000 --repeat 5
See examples/README.md for the boundaries of this experimental C ABI bridge.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa

from bench.s1.gpu_columns import CPU, CPU_STORAGE, GPU, METAL_STORAGE, environment, source_hashes
from examples._native_pandas import Session


def make_frame(rows, backend="nullable"):
    """Deterministic orders with ties, missing data and a nondefault index."""
    rng = np.random.default_rng(20261023)
    groups = pd.array(rng.integers(0, 256, rows), dtype="Int32")
    amounts = pd.array(rng.integers(0, 50000, rows), dtype="Int64")
    active = pd.array(rng.random(rows) > 0.2, dtype="boolean")
    groups[::17], amounts[::11], active[::13] = pd.NA, pd.NA, pd.NA
    frame = pd.DataFrame({
        "group": groups, "amount_cents": amounts, "active": active,
        "region": pd.Categorical.from_codes(rng.integers(0, 4, rows),
                     categories=["west", "east", "south", "north"], ordered=True),
        "created": pd.date_range("2026-01-01", periods=rows, freq="s", tz="America/New_York"),
    }, index=pd.RangeIndex(1000, 1000 + rows * 3, 3, name="order_id"))
    return frame.convert_dtypes(dtype_backend="pyarrow") if backend == "arrow" else frame


def predicate(frame):
    # Predicate construction runs in pandas on the CPU. GPU filter compacts rows.
    return (frame["amount_cents"] > 25000) & frame["active"]


def pandas_operation(frame, case, positions):
    if case == "take":
        return frame.iloc[positions]
    if case == "filter":
        return frame.loc[predicate(frame)]
    return frame.sort_values(["group", "amount_cents"], ascending=[True, False],
                             na_position="last", kind="stable")


def prepare(session, frame, case, positions, execution=GPU):
    """Import once; return a native operation that produces an owned table."""
    table = session.from_pandas(frame)
    if case == "take":
        indices = session.chunked(pa.chunked_array([pa.array(positions, type=pa.int64())]))
        return lambda: session.take(table, indices, execution)
    if case == "filter":
        mask = session.import_mask(frame, predicate(frame))
        return lambda: session.filter(table, mask, execution)
    return lambda: session.sort(table, [(0, True), (1, False)], execution)


def round_trip(frame, case, positions, memory_limit):
    with Session(memory_limit=memory_limit) as session:
        call = prepare(session, frame, case, positions)
        result = call()
        try:
            return session.export_frame(result)
        finally:
            session.release("table", result)


def measure(call, repeat, release=lambda value: None, read_counters=None):
    """Warm wall time, result creation included; caller cleanup outside timing."""
    for _ in range(2):
        value = call()
        release(value)
        del value
    samples = []
    before = read_counters() if read_counters else None
    for _ in range(repeat):
        start = time.perf_counter_ns()
        value = call()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        release(value)
        del value
    result = {"median_ms": statistics.median(samples),
              "p95_ms": float(np.percentile(samples, 95)), "samples_ms": samples}
    if read_counters:
        after = read_counters()
        result["measured_calls_counters"] = {name: after[name] - before[name] for name in before}
    return result


def counters(session):
    info = session.counters()
    return {name: getattr(info, name) for name in
            ("gpu_operations", "gpu_command_buffers", "gpu_dispatches", "gpu_time_ns",
             "native_allocations", "cached_reuses")}


def resident(frame, case, positions, expected, repeat, memory_limit, execution):
    storage = METAL_STORAGE if execution == GPU else CPU_STORAGE
    with Session(storage=storage, memory_limit=memory_limit) as session:
        start = time.perf_counter_ns()
        call = prepare(session, frame, case, positions, execution)
        import_ms = (time.perf_counter_ns() - start) / 1e6
        before = counters(session)
        result = call()
        try:
            after = counters(session)
            pd.testing.assert_frame_equal(session.export_frame(result), expected)
        finally:
            session.release("table", result)
        delta = {name: after[name] - before[name] for name in before}
        work_rows = len(positions) if case == "take" else len(frame)
        if execution == GPU and work_rows and not all(delta[name] for name in
                ("gpu_operations", "gpu_command_buffers", "gpu_dispatches")):
            raise RuntimeError("forced-GPU operation completed without recorded GPU dispatch")
        if execution == CPU and delta["gpu_dispatches"]:
            raise RuntimeError("CPU reference unexpectedly dispatched GPU work")
        timings = measure(call, repeat, lambda handle: session.release("table", handle),
                          lambda: counters(session))
        return {"import_once_ms": import_ms, "wall": timings, "verified_call_counters": delta}


def run_case(frame, case, positions, repeat, memory_limit):
    expected = pandas_operation(frame, case, positions)
    # Match complete frames, including nullable dtypes, categorical ordering,
    # timezone and the physically selected index. No timing assertion is a test.
    pd.testing.assert_frame_equal(round_trip(frame, case, positions, memory_limit), expected)
    gpu = resident(frame, case, positions, expected, repeat, memory_limit, GPU)
    cpu = resident(frame, case, positions, expected, repeat, memory_limit, CPU)
    pandas_time = measure(lambda: pandas_operation(frame, case, positions), repeat)
    full_time = measure(lambda: round_trip(frame, case, positions, memory_limit), repeat)
    return {"case": case, "input_rows": len(frame), "output_rows": len(expected),
            "pandas_equal": True, "gpu_resident": gpu, "native_cpu_resident": cpu,
            "pandas": pandas_time, "gpu_round_trip": full_time,
            "pandas_over_gpu_round_trip": pandas_time["median_ms"] / full_time["median_ms"]}


def provenance():
    record = source_hashes()
    # Include all example glue actually executed, in addition to core sources
    # and the reused benchmark declarations already covered by source_hashes.
    for filename in ("_native_pandas.py", "pandas_gpu.py"):
        path = Path(__file__).with_name(filename)
        record["files"][f"examples/{filename}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    record["sha256"] = hashlib.sha256(json.dumps(record["files"], sort_keys=True,
                                                 separators=(",", ":")).encode()).hexdigest()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--case", choices=("all", "take", "filter", "sort"), default="all")
    parser.add_argument("--backend", choices=("nullable", "arrow"), default="nullable")
    parser.add_argument("--memory-mib", type=int, default=2048,
                        help="native context budget; pandas/PyArrow heaps are additional")
    parser.add_argument("--output", type=Path, help="optional JSON evidence file")
    args = parser.parse_args()
    if args.rows < 0 or args.repeat < 1 or args.memory_mib < 1:
        parser.error("rows must be nonnegative; repeat and memory-mib must be positive")
    frame = make_frame(args.rows, args.backend)
    rng = np.random.default_rng(23)
    positions = rng.integers(0, args.rows, args.rows // 2, dtype=np.int64) if args.rows else np.array([], np.int64)
    env, source = environment(), provenance()
    env["packages"]["pandas"] = importlib.metadata.version("pandas")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "environment": env,
              "source": source, "backend": args.backend, "repeat": args.repeat,
              "memory_limit_bytes": args.memory_mib << 20,
              "timing_scope": {"resident": "native operation only; imported inputs, warm context/cache; no pandas conversion",
                               "round_trip": "context creation, pandas/Arrow conversion, input snapshots, operation, pandas export and context close; warmed process",
                               "filter": "predicate CPU work included in round trip/pandas, excluded from resident",
                               "cleanup": "result destruction excluded; fresh-context close included in round trip"},
              "cases": []}
    print(f"{env['hardware']}; {args.rows:,} rows; pandas {pd.__version__}; {args.backend} dtypes", flush=True)
    print("Case     pandas ms   resident GPU ms   full GPU round trip ms   pandas/full GPU", flush=True)
    for case in (("take", "filter", "sort") if args.case == "all" else (args.case,)):
        result = run_case(frame, case, positions, args.repeat, args.memory_mib << 20)
        report["cases"].append(result)
        print(f"{case:7} {result['pandas']['median_ms']:10.3f} {result['gpu_resident']['wall']['median_ms']:17.3f} "
              f"{result['gpu_round_trip']['median_ms']:24.3f} {result['pandas_over_gpu_round_trip']:17.2f}x", flush=True)
    if source != provenance() or env["library_sha256"] != environment()["library_sha256"]:
        raise RuntimeError("source/library changed during measurement; discard this run")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
