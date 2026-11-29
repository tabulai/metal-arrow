"""Measure safe zero-copy fused predicate counts against one Polars query.

    PYTHONPATH=python python -m bench.polars_poc.zero_copy_count_where --rows 1M,4M,16M --out .build/zero.json
"""
import argparse
from bisect import bisect_left
import json
import os
from pathlib import Path
import random
import statistics
import time

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow.polars as mp
from metal_arrow._context import get_context
from bench.polars_poc.predicate import make_frame
from bench.polars_poc.prepared_count_where import GPU_COUNTS, OPERATORS, crossover, predicates, prepared_counts
from bench.polars_poc.selection import ROOT, digest, provenance, size


MAX_CHUNK_ROWS = 4 * (1 << 20)
DISTINCT_IPC_LIMIT = 10 * (1 << 30)


def read_ipc(owners, columns):
    parts = [pl.from_arrow(pa.ipc.open_file(pa.BufferReader(blob)).read_all(), rechunk=False)
             for blob in owners]
    return pl.concat(parts, rechunk=False).select(columns)


def ipc_input(parts):
    # A regular uncompressed IPC file. Placing the key between payload columns
    # gives its two buffers complete interior VM pages in the immutable file.
    owners = []
    for part in parts:
        table = part.select("f64", "i64", "i32", "u32").to_arrow()
        sink = pa.BufferOutputStream()
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        owners.append(sink.getvalue().to_pybytes())
    owners = tuple(owners)
    return read_ipc(owners, parts[0].columns), owners


def key_page_ranges(key, owners):
    if key.num_chunks != len(owners):
        raise RuntimeError("IPC loading changed the chunk layout")
    page = os.sysconf("SC_PAGE_SIZE")
    spans = []
    for array, owner in zip(key.chunks, owners):
        if array.offset:
            raise RuntimeError("IPC fixture must have unsliced chunks")
        base = pa.py_buffer(owner).address
        chunk_spans = []
        for buf in array.buffers():
            if buf is not None:
                if not (base <= buf.address and buf.address + buf.size <= base + len(owner)):
                    raise RuntimeError("IPC key buffer does not alias its own file")
                chunk_spans.append((buf.address // page, (buf.address + buf.size - 1) // page))
        spans.append(tuple(chunk_spans))
    return spans


def record_distinct_pages(previous, chunk_spans):
    for spans in chunk_spans:
        # Within an IPC chunk, the validity and values may share a boundary page.
        merged = []
        for first, last in sorted(spans):
            if merged and first <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], last))
            else:
                merged.append((first, last))
        for first, last in merged:
            i = bisect_left(previous, (first, last))
            if (i and previous[i - 1][1] >= first) or (i < len(previous) and previous[i][0] <= last):
                raise RuntimeError("distinct-input fixture overlaps previously used IPC key pages")
            previous.insert(i, (first, last))


def stage_ordinary_chunk(array):
    # Charge a single deliberate copy of JUST the key when the starting bytes
    # have no immutable owner. Guard bytes keep both rounded page ranges owned.
    if array.offset % 8:
        raise RuntimeError("the staging workload expects byte-aligned validity")
    validity, values = array.buffers()
    values = values.slice(array.offset * 8, len(array) * 8)  # benchmark key is Int64
    if validity is not None:
        validity = validity.slice(array.offset // 8, (len(array) + 7) // 8)
    guard = bytes(os.sysconf("SC_PAGE_SIZE"))
    bitmap_size = validity.size if validity is not None else 0
    alignment = bytes((-bitmap_size) % 8)
    owner = b"".join((guard, validity if bitmap_size else b"", alignment, values, guard))
    backing = pa.py_buffer(owner)
    offset = len(guard) + bitmap_size + len(alignment)
    frozen = pa.Array.from_buffers(array.type, len(array), [
        backing.slice(len(guard), bitmap_size) if bitmap_size else None, backing.slice(offset, values.size)
    ], null_count=array.null_count)
    return pl.from_arrow(frozen).rename("i64"), owner


def stage_ordinary_key(frame):
    staged = [stage_ordinary_chunk(array.slice(offset, MAX_CHUNK_ROWS))
              for array in pa.chunked_array(frame["i64"]).chunks for offset in range(0, len(array), MAX_CHUNK_ROWS)]
    parts, owners = zip(*staged)
    return pl.concat(parts, rechunk=False), owners


def measure(rows, counts, args):
    frame = make_frame(rows, args.seed + rows)
    if args.hot_key:
        col = pl.col("i64")
        frame = frame.with_columns(pl.when(col % 20 != 0).then(pl.lit(0, dtype=pl.Int64))
                                   .otherwise(col).alias("i64"))
    if args.ordinary:
        owners = ()
    else:
        parts = [frame.slice(offset, MAX_CHUNK_ROWS) for offset in range(0, rows, MAX_CHUNK_ROWS)]
        frame, owners = ipc_input(parts)
        del parts
    arrow_key = pa.chunked_array(frame["i64"])
    source_chunk_rows = rows if args.ordinary else MAX_CHUNK_ROWS
    expected_chunks = [min(rows - offset, source_chunk_rows) for offset in range(0, rows, source_chunk_rows)]
    if [len(a) for a in arrow_key.chunks] != expected_chunks or any(a.offset for a in arrow_key.chunks):
        raise RuntimeError("Polars changed the benchmark key chunk layout")
    payload_bytes = sum(buf.size for array in arrow_key.chunks for buf in array.buffers() if buf is not None)
    if owners:
        key_page_ranges(arrow_key, owners)
    held_owners = []
    previous_pages = []
    ipc_bytes = sum(map(len, owners))
    if args.distinct_input and ipc_bytes * (1 + args.warmup + args.repeat) > DISTINCT_IPC_LIMIT:
        raise ValueError("distinct-input template and fresh IPC files exceed the 10 GiB owner limit")

    specs = predicates(max(counts))
    expected = tuple(pc.sum(OPERATORS[op][1](arrow_key, val), min_count=0).as_py() for op, val in specs)
    expressions = [OPERATORS[op][0](pl.col("i64"), val).sum().alias(f"p{i}")
                   for i, (op, val) in enumerate(specs)]
    batches = {n: (specs[:n], expressions[:n]) for n in counts}
    names = ("zero_copy", "snapshot", "polars_query")
    samples = {n: {route: [] for route in names} for n in counts}
    rng = random.Random(args.seed + rows)
    ctx = get_context()
    columns = frame.columns
    fresh_owners = 0
    registered_spans = set()
    for iteration in range(args.warmup + args.repeat):
        order = list(counts)
        rng.shuffle(order)
        for n in order:
            subset, exprs = batches[n]
            routes = list(names)
            rng.shuffle(routes)
            if args.fresh_input:
                # Copying an exact bytes with bytes(owner) can return owner.
                # All three routes share this new, previously unregistered allocation.
                batch_owner = tuple(memoryview(blob).tobytes() for blob in owners)
                if any(fresh is original for fresh, original in zip(batch_owner, owners)):
                    raise RuntimeError("fresh IPC owner unexpectedly aliases the template")
                batch_frame = read_ipc(batch_owner, columns)
                batch_key = pa.chunked_array(batch_frame["i64"])
                if [len(a) for a in batch_key.chunks] != expected_chunks:
                    raise RuntimeError("fresh IPC fixture changed the key chunk lengths")
                spans = key_page_ranges(batch_key, batch_owner)
                registered_spans.update(spans)
                if args.distinct_input:
                    record_distinct_pages(previous_pages, spans)
                    held_owners.append(batch_owner)
                fresh_owners += len(batch_owner)
                del batch_key
            else:
                batch_frame, batch_owner = frame, owners
            for name in routes:
                before = ctx.counters()
                start = time.perf_counter_ns()
                if name == "polars_query":
                    result = batch_frame.select(exprs).row(0)
                else:
                    if args.ordinary and name == "zero_copy":
                        source, witness = stage_ordinary_key(batch_frame)
                    else:
                        source, witness = batch_frame, batch_owner
                    if name == "zero_copy":
                        prepared = mp.prepare_count_where(source, "i64", execution="gpu", import_mode="zero_copy",
                                                          immutable_owner=witness)
                    else:
                        mode = "auto" if args.ordinary else "snapshot"
                        prepared = mp.prepare_count_where(source, "i64", execution="gpu", import_mode=mode)
                    with prepared:
                        ready = time.perf_counter_ns()
                        result = prepared_counts(prepared, subset, fused=args.fused)
                        counted = time.perf_counter_ns()
                    # On the staged route this also drops the temporary frozen input.
                    del source, witness
                end = time.perf_counter_ns()
                after = ctx.counters()
                if result != expected[:n]:
                    raise RuntimeError(f"{name} disagrees with PyArrow for {rows} rows and {n} predicates")
                sample = {"wall_ms": (end - start) / 1e6, **{k: after[k] - before[k] for k in
                          (*GPU_COUNTS, "gpu_time_ns", "host_wait_ns")}}
                commands = 0 if name == "polars_query" else (1 if args.fused else n)
                if any(sample[k] != commands for k in GPU_COUNTS):
                    raise RuntimeError(f"{name} executed an unexpected number of GPU commands: {sample}")
                if name != "polars_query":
                    copied, shared = prepared.copied_bytes, prepared.zero_copy_bytes
                    required = (0, payload_bytes) if name == "zero_copy" else (payload_bytes, 0)
                    if (copied, shared) != required:
                        raise RuntimeError(f"{name} import (copied, zero-copy) = {(copied, shared)}, expected {required}")
                    sample.update(prepare_ms=(ready - start) / 1e6, count_ms=(counted - ready) / 1e6,
                                  release_ms=(end - counted) / 1e6, copied_bytes=copied, zero_copy_bytes=shared)
                    del prepared
                if iteration >= args.warmup:
                    samples[n][name].append(sample)
            del batch_frame, batch_owner
    summaries = []
    for n, routes in samples.items():
        summaries.append({"predicates": n, "samples": routes, "median_ms": {
            name: statistics.median(s["wall_ms"] for s in runs) for name, runs in routes.items()},
            "median_prepare_ms": {name: statistics.median(s["prepare_ms"] for s in routes[name])
                                  for name in ("zero_copy", "snapshot")}})
    group = {"rows": rows, "key_bytes": payload_bytes, "key_chunks": arrow_key.num_chunks, "ipc_files": len(owners),
             "registered_chunks": (rows + MAX_CHUNK_ROWS - 1) // MAX_CHUNK_ROWS,
             "key_nulls": arrow_key.null_count, "matching_rows": expected,
             "batches": summaries}
    if args.fresh_input:
        group.update(fresh_ipc_owners=fresh_owners, distinct_key_virtual_page_ranges=len(registered_spans))
    if args.distinct_input:
        group.update(retained_fresh_ipc_bytes=ipc_bytes * len(held_owners), template_ipc_bytes=ipc_bytes)
    return group


def markdown(report):
    env = report["provenance"]
    ordinary = report["ordinary"]
    subject = "Freeze + zero-copy" if ordinary else "Zero-copy Metal"
    control = "Automatic snapshot" if ordinary else "Snapshot Metal"
    fused = report.get("fused", True)
    title = "Fused" if fused else "Prepared"
    dispatch = "one fused GPU dispatch" if fused else "one GPU dispatch per predicate"
    lines = [f"# {title} counts from {'an ordinary frame' if ordinary else 'immutable Arrow IPC bytes'} on {env['machine']}",
             "", f"Median end-to-end milliseconds over {report['repeat']} shuffled repetitions after "
             f"{report['warmup']} warmups. Each Metal measurement includes fresh preparation, {dispatch}, "
             "scalar readback and release. Polars evaluates all sums in one query and returns the same tuple.",
             "", f"| Rows | Predicates | {subject} | Its prepare portion | {control} | Single Polars query |",
             "|---:|---:|---:|---:|---:|---:|"]
    for group in report["results"]:
        for batch in group["batches"]:
            m = batch["median_ms"]
            lines.append(f"| {group['rows']:,} | {batch['predicates']} | {m['zero_copy']:.3f} | "
                         f"{batch['median_prepare_ms']['zero_copy']:.3f} | {m['snapshot']:.3f} | "
                         f"{m['polars_query']:.3f} |")
    lines += ["", "First median win over one Polars query, followed by the first batch size that wins at every "
              "remaining sampled size. A dash means no such win in this run.", "",
              f"| Rows | {subject} | {control} |", "|---:|---:|---:|"]
    for group in report["results"]:
        cells = [crossover(group["batches"], ("polars_query",), route) for route in ("zero_copy", "snapshot")]
        lines.append(f"| {group['rows']:,} | " + " | ".join(cells) + " |")
    if report.get("gpu_breakdown"):
        lines += ["", "Metal command-buffer GPU time in milliseconds, measured on the device. "
                  "The end-to-end table above also includes key preparation, submission, waiting, "
                  "readback and release.", "",
                  f"| Rows | Predicates | {subject} GPU ms | {control} GPU ms |", "|---:|---:|---:|---:|"]
        for group in report["results"]:
            for batch in group["batches"]:
                gpu = [statistics.median(s["gpu_time_ns"] for s in batch["samples"][route]) / 1e6
                       for route in ("zero_copy", "snapshot")]
                lines.append(f"| {group['rows']:,} | {batch['predicates']} | {gpu[0]:.3f} | {gpu[1]:.3f} |")
    lines += ["", "| Rows | Source key chunks | Registered key chunks | IPC source files |",
              "|---:|---:|---:|---:|"]
    for group in report["results"]:
        lines.append(f"| {group['rows']:,} | {group['key_chunks']} | {group['registered_chunks']} | {group['ipc_files']} |")
    if report.get("fresh_input"):
        lifetime = ("The harness retains all IPC owners, including warmups, and checks that every new "
                    "chunk's key pages are disjoint from all preceding chunks. "
                    if report.get("distinct_input") else
                    "The harness drops the fresh fixture after all three calls. "
                    "The allocator may recycle virtual addresses after owners are released. ")
        lines += ["", "For each repetition and batch size, the harness copies each IPC file into a fresh "
                  "immutable bytes allocation and opens one new eager Polars frame over those files. This fixture "
                  "setup occurs outside every timer. All three routes then use that same view in shuffled order. "
                  "The strict route performs the only Metal registration of the original pages for that owner. "
                  "Its first registration, first GPU read, scalar readback and release are all inside the timer. "
                  "The snapshot route copies the key into separate Metal storage. " + lifetime +
                  "The process and GPU pipelines stay warm.", "",
                  "| Rows | Fresh IPC owners including warmups | Distinct key VM page ranges |",
                  "|---:|---:|---:|"]
        for group in report["results"]:
            lines.append(f"| {group['rows']:,} | {group['fresh_ipc_owners']} | "
                         f"{group['distinct_key_virtual_page_ranges']} |")
    elif ordinary:
        lines += ["", "All routes start with the same ordinary single-chunk eager frame. The freeze route "
                  "splits just the key into blocks of at most 4,194,304 rows, copies each block's values and "
                  "validity into a fresh immutable bytes allocation with padding for page registration, "
                  "wraps them in a chunked Series, imports it and drops it inside the timer. The automatic route "
                  "takes the normal snapshot of the original key. The reported zero-copy byte counter starts at "
                  "the native import boundary. The wall time includes the preceding Python-side freeze."]
    else:
        lines += ["", "All routes start with the same eager Polars frame backed by independent uncompressed "
                  "Arrow IPC files in immutable Python bytes, one per chunk of up to 4,194,304 rows. The "
                  "files are joined without rechunking. Dataset creation and IPC decoding occur "
                  "before timing for all three routes. Each zero-copy preparation receives the original owner "
                  "and checks the physical input spans. The snapshot route copies from the identical frame."]
    distribution = "About 95% of valid keys are zero." if report["hot_key"] else "Valid keys are uniform random integers."
    lines += ["", f"The Int64 key has about 5% nulls. {distribution} The same distinct thresholds "
              "cycle through all six operators. Query expressions and predicate specifications are prepared outside "
              "the timer. The process, allocator and pipelines are warm. Each call checks against PyArrow and verifies "
              "native import byte counts and GPU counters outside the timer. The JSON retains individual samples, "
              "seed, expected results, source hashes and the loaded library hash.", "",
              f"Polars {env['polars']} ({env['polars_threads']} threads), PyArrow {env['pyarrow']}, "
              f"Python {env['python']}, macOS {env['macos']}.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1M,4M,16M")
    parser.add_argument("--predicates", default="1,2,3,4,5,6,7,8,9,10,11,12,16,32,64,256")
    parser.add_argument("--fused", action="store_true", help="use the historical fused-count API when available")
    parser.add_argument("--ordinary", action="store_true", help="include staging an ordinary key into immutable storage")
    parser.add_argument("--fresh-input", action="store_true",
                        help="first Metal registration of a new IPC bytes allocation for each three-route comparison")
    parser.add_argument("--distinct-input", action="store_true",
                        help="retain fresh IPC owners and verify disjoint key pages across all repetitions; "
                             "requires one row count and predicate count per invocation (10 GiB owner limit)")
    parser.add_argument("--hot-key", action="store_true", help="set about 95%% of valid keys to zero")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        sizes = [size(n) for n in args.rows.split(",")]
        counts = sorted({int(n) for n in args.predicates.split(",")})
    except ValueError as error:
        parser.error(str(error))
    if counts[0] < 1 or counts[-1] > 1024 or min(args.repeat, args.warmup) < 1 or args.seed < 0:
        parser.error("use 1–1024 predicates, positive repeat and warmup, and a nonnegative seed")
    if args.out and args.out.suffix != ".json":
        parser.error("--out must end in .json")
    if args.distinct_input:
        if len(sizes) != 1 or len(counts) != 1:
            parser.error("--distinct-input requires exactly one row count and predicate count per invocation")
        # These IPC files contain two 64-bit and two 32-bit columns, plus bitmaps and metadata.
        if 24 * sizes[0] * (1 + args.warmup + args.repeat) > DISTINCT_IPC_LIMIT:
            parser.error("distinct-input template and fresh IPC files exceed the 10 GiB owner limit")
        args.fresh_input = True
    if args.fresh_input and args.ordinary:
        parser.error("--fresh-input requires an immutable IPC-backed input")
    if args.fused and not hasattr(mp.PreparedCountWhere, "count_where_many"):
        parser.error("--fused requires a revision that provides count_where_many")
    if not get_context().metal:
        parser.error("a Metal-enabled library and GPU are required")
    results = [measure(rows, counts, args) for rows in sizes]
    adapter_root = Path(mp.__file__).resolve().parents[2]
    env = provenance(adapter_root)
    env["adapter_root"] = str(adapter_root)
    for path in ("bench/polars_poc/zero_copy_count_where.py", "bench/polars_poc/prepared_count_where.py",
                 "bench/polars_poc/predicate.py", "python/metal_arrow/_context.py", "python/metal_arrow/_ffi.py",
                 "include/ma_arrow.h", "include/ma/detail/predicate_bins.hpp", "src/column/predicate.cpp",
                 "src/kernels/predicate.metal", "src/runtime/gpu_filter_count.cpp",
                 "src/runtime/storage.cpp", "src/runtime/metal_storage.cpp", "src/runtime/metal_compute.cpp"):
        source = (ROOT if path.startswith("bench/") else adapter_root) / path
        # The predicate-bin header belongs to the historical fused route.
        if source.is_file():
            env["source_sha256"][path] = digest(source)
    report = {"repeat": args.repeat, "warmup": args.warmup, "seed": args.seed, "ordinary": args.ordinary,
              "hot_key": args.hot_key, "gpu_breakdown": True, "fused": args.fused, "predicates": predicates(max(counts)),
              "provenance": env, "results": results}
    if args.fresh_input:
        report["fresh_input"] = True
    if args.distinct_input:
        report["distinct_input"] = True
    print(markdown(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        args.out.with_suffix(".md").write_text(markdown(report))


if __name__ == "__main__":
    main()
