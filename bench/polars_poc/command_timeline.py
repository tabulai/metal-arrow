"""Profile first and repeated GPU counts using an instrumented Metal library.

cmake -S . -B .build/wait-timeline -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS=-DMA_BENCH_COMMAND_TIMELINE
cmake --build .build/wait-timeline --target macore -j 6
MA_LIBRARY=.build/wait-timeline/libmetalarrow.dylib PYTHONPATH=python python -m bench.polars_poc.command_timeline --out .build/timeline.json
"""
import argparse
import ctypes
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow.polars as mp
from metal_arrow._context import get_context
from bench.polars_poc.predicate import make_frame
from bench.polars_poc.prepared_count_where import GPU_COUNTS, OPERATORS, predicates, prepared_counts
from bench.polars_poc.selection import ROOT, digest, provenance, size
from bench.polars_poc.zero_copy_count_where import MAX_CHUNK_ROWS, ipc_input, key_page_ranges, read_ipc


# All values are relative to the same Mach uptime epoch. The commit call and
# driver scheduling intervals may overlap, so they are reported independently.
STAMP_NAMES = ("encode_start", "end_encoding_call", "commit_call", "commit_return",
               "driver_start", "driver_end", "gpu_start", "gpu_end", "wait_return")
INTERVALS = {
    "encoding": ("encode_start", "end_encoding_call"),
    "end_encoding": ("end_encoding_call", "commit_call"),
    "commit_call": ("commit_call", "commit_return"),
    "driver_scheduling": ("driver_start", "driver_end"),
    "commit_to_gpu_start": ("commit_call", "gpu_start"),
    "gpu_execution": ("gpu_start", "gpu_end"),
    "gpu_end_to_wait_return": ("gpu_end", "wait_return"),
}


def profile(rows, n, args, read_timeline):
    eager = make_frame(rows, args.seed + rows)
    frame, owners = ipc_input([eager.slice(offset, MAX_CHUNK_ROWS) for offset in range(0, rows, MAX_CHUNK_ROWS)])
    del eager
    specs = predicates(n)
    key = pa.chunked_array(frame["i64"])
    key_bytes = sum(buf.size for part in key.chunks for buf in part.buffers() if buf is not None)
    context = get_context()
    expected = tuple(pc.sum(OPERATORS[op][1](key, v), min_count=0).as_py() for op, v in specs)
    query = [OPERATORS[op][0](pl.col("i64"), v).sum().alias(f"p{i}") for i, (op, v) in enumerate(specs)]
    samples = []
    rng = random.Random(args.seed + rows)
    registered_spans = set()
    fresh_owners = 0
    for iteration in range(args.warmup + args.repeat):
        if args.fresh_input:
            batch_owners = tuple(memoryview(blob).tobytes() for blob in owners)
            if any(blob is template for blob, template in zip(batch_owners, owners)):
                raise RuntimeError("the new IPC allocation unexpectedly aliases the template")
            batch_frame = read_ipc(batch_owners, frame.columns)
            registered_spans.update(key_page_ranges(pa.chunked_array(batch_frame["i64"]), batch_owners))
            fresh_owners += len(batch_owners)
        else:
            batch_frame, batch_owners = frame, owners
        routes = ["zero_copy", "snapshot", "polars"]
        rng.shuffle(routes)
        for mode in routes:
            if mode == "polars":
                if batch_frame.select(query).row(0) != expected:
                    raise RuntimeError("Polars disagrees with PyArrow")
                continue
            start = perf_counter_ns()
            with mp.prepare_count_where(batch_frame, "i64", execution="gpu", import_mode=mode,
                                        immutable_owner=batch_owners if mode == "zero_copy" else None) as prepared:
                prepare_ns = perf_counter_ns() - start
                expected_bytes = (0, key_bytes) if mode == "zero_copy" else (key_bytes, 0)
                if (prepared.copied_bytes, prepared.zero_copy_bytes) != expected_bytes:
                    raise RuntimeError(f"unexpected import bytes in {mode} profile")
                before = context.counters()
                previous_commit = 0
                for visit in ("first", "second"):
                    count_start = perf_counter_ns()
                    counts = prepared_counts(prepared, specs, fused=n > 1)
                    count_ns = perf_counter_ns() - count_start
                    if counts != expected:
                        raise RuntimeError(f"{mode} {visit} disagrees with PyArrow")
                    stamps = dict(zip(STAMP_NAMES, read_timeline()[:len(STAMP_NAMES)]))
                    if (not all(stamps.values()) or stamps["commit_call"] <= previous_commit or not
                            stamps["commit_call"] <= stamps["gpu_start"] <= stamps["gpu_end"] <= stamps["wait_return"]
                            or stamps["driver_end"] < stamps["driver_start"]):
                        raise RuntimeError(f"inconsistent Mach-time stamps: {stamps}")
                    previous_commit = stamps["commit_call"]
                    if iteration >= args.warmup:
                        samples.append({"iteration": iteration - args.warmup, "mode": mode, "visit": visit,
                                        "route_order": routes, "prepare_ns": prepare_ns, "count_ns": count_ns,
                                        "ns_since_commit": {k: v - stamps["commit_call"] for k, v in stamps.items()}})
                after = context.counters()
                if any(after[k] - before[k] != 2 for k in GPU_COUNTS):
                    raise RuntimeError("expected one dispatch and command buffer per profiled count")
        del batch_frame, batch_owners
    summaries = []
    for mode in ("zero_copy", "snapshot"):
        for visit in ("first", "second"):
            runs = [s for s in samples if s["mode"] == mode and s["visit"] == visit]
            stamps = [s["ns_since_commit"] for s in runs]
            values = {k: median(d[end] - d[start] for d in stamps) / 1e6 for k, (start, end) in INTERVALS.items()}
            values["prepare"] = median(s["prepare_ns"] for s in runs) / 1e6
            values["count"] = median(s["count_ns"] for s in runs) / 1e6
            summaries.append({"mode": mode, "visit": visit, "median_ms": values})
    group = {"rows": rows, "key_bytes": key_bytes, "predicates": n, "samples": samples, "summaries": summaries}
    if args.fresh_input:
        group.update(fresh_ipc_owners=fresh_owners, distinct_key_virtual_page_ranges=len(registered_spans))
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1M,4M,16M")
    parser.add_argument("--predicates", type=int, default=1, choices=range(1, 9),
                        help="more than one requires a single dispatch through the historical fused-count API")
    parser.add_argument("--repeat", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--fresh-input", action="store_true",
                        help="allocate and open new IPC bytes before each three-route comparison")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeat, args.warmup) < 1:
        parser.error("repeat and warmup must be positive")
    if args.predicates > 1 and not hasattr(mp.PreparedCountWhere, "count_where_many"):
        parser.error("profiling multiple predicates requires a revision that provides count_where_many")
    context = get_context()
    if not context.metal:
        parser.error("a physical Metal device is required")
    try:
        read = context.lib.ma_bench_last_command_timeline
    except AttributeError:
        parser.error("MA_LIBRARY must be built with -DMA_BENCH_COMMAND_TIMELINE")
    read.argtypes = []
    read.restype = ctypes.POINTER(ctypes.c_uint64)
    results = [profile(size(n), args.predicates, args, read) for n in args.rows.split(",")]
    source_root = Path(mp.__file__).resolve().parents[2]
    env = provenance(source_root)
    env["adapter_root"] = str(source_root)
    for path in ("include/ma_arrow.h", "include/ma/detail/backend.hpp", "include/ma/detail/storage.hpp",
                 "python/metal_arrow/_context.py", "python/metal_arrow/_ffi.py",
                 "src/runtime/metal_compute.cpp", "src/runtime/metal_compute.hpp", "src/runtime/gpu_filter_count.cpp",
                 "src/runtime/metal_storage.cpp", "src/runtime/storage.cpp", "src/kernels/predicate.metal",
                 "bench/polars_poc/zero_copy_count_where.py", "bench/polars_poc/prepared_count_where.py",
                 "bench/polars_poc/command_timeline.py"):
        root = ROOT if path.startswith("bench/") else source_root
        env["source_sha256"][path] = digest(root / path)
    report = {"provenance": env, "seed": args.seed, "repeat": args.repeat, "warmup": args.warmup,
              "fresh_input": args.fresh_input, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for group in results:
        for row in group["summaries"]:
            print(group["rows"], row["mode"], row["visit"], {k: round(v, 4) for k, v in row["median_ms"].items()})


if __name__ == "__main__":
    main()
