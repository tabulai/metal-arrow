"""Compare GPU snapshot imports of ordinary Polars frames with one eager select.

PYTHONPATH=python python -m bench.polars_poc.snapshot_count_where \
  --baseline-root BASELINE --baseline-library BASELINE/build/libmetalarrow.dylib \
  --candidate-library .build/s1/libmetalarrow.dylib --out .build/snapshot.md
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow.polars as mp
from metal_arrow._context import get_context
from bench.polars_poc.predicate import make_frame
from bench.polars_poc.prepared_count_where import GPU_COUNTS, OPERATORS, predicates, prepared_counts
from bench.polars_poc.selection import ROOT, digest, provenance, size


def fresh_frame(template):
    """Allocate mutable Arrow buffers for every column. Polars must alias the new key."""
    arrays = []
    for column in template.columns:
        source = column.chunk(0)
        buffers = []
        for buf in source.buffers():
            if buf is None:
                buffers.append(None)
                continue
            dest = pa.allocate_buffer(buf.size)
            memoryview(dest).cast("B")[:] = memoryview(buf).cast("B")
            buffers.append(dest)
        arrays.append(pa.Array.from_buffers(source.type, len(source), buffers, null_count=source.null_count))
    frame = pl.from_arrow(pa.Table.from_arrays(arrays, schema=template.schema), rechunk=False)
    key = arrays[template.schema.get_field_index("i64")]
    if frame["i64"].n_chunks() != 1 or [b.address for b in frame["i64"].to_arrow().buffers() if b] != [
        b.address for b in key.buffers() if b
    ]:
        raise RuntimeError("fresh fixture must expose its newly allocated key directly")
    return frame, key


def trial(context, route, frame, specs, expressions, expected, key_bytes, *, fused):
    before = context.counters()
    start = perf_counter_ns()
    if route == "metal":
        with mp.prepare_count_where(frame, "i64", execution="gpu") as prepared:
            ready = perf_counter_ns()
            actual = prepared_counts(prepared, specs, fused=fused)
            counted = perf_counter_ns()
    else:
        actual = frame.select(expressions).row(0)
    end = perf_counter_ns()
    after = context.counters()
    sample = {k: after[k] - before[k] for k in (*GPU_COUNTS, "gpu_time_ns", "host_wait_ns")}
    commands = 0 if route == "polars" else (1 if fused else len(specs))
    if actual != expected or any(sample[k] != commands for k in GPU_COUNTS):
        raise RuntimeError(f"{route} returned {actual} (expected {expected}), counters {sample}")
    sample["wall_ns"] = end - start
    if route == "metal":
        if (prepared.copied_bytes, prepared.zero_copy_bytes) != (key_bytes, 0):
            raise RuntimeError("expected a full snapshot of only the integer key and validity")
        sample.update(prepare_ns=ready-start, count_ns=counted-ready, release_ns=end-counted,
                      copied_bytes=prepared.copied_bytes, zero_copy_bytes=prepared.zero_copy_bytes)
    return sample


def measure(args, rows, counts):
    context = get_context()
    if not context.metal:
        raise RuntimeError("physical Metal device required")
    frame = make_frame(rows, args.seed + rows)
    template = frame.to_arrow()
    if any(c.num_chunks != 1 or c.chunk(0).offset for c in template.columns):
        raise RuntimeError("benchmark expects ordinary unsliced single-chunk columns")
    key = template["i64"].chunk(0)
    key_bytes = sum(b.size for b in key.buffers() if b)
    if "fresh" in args.inputs.split(",") and 2 * (args.repeat + args.warmup) * key_bytes > 8 << 30:
        raise ValueError("fresh key retention per cell exceeds 8 GiB")
    specs = predicates(max(counts))
    expected = tuple(pc.sum(OPERATORS[op][1](key, v), min_count=0).as_py() for op, v in specs)
    expressions = [OPERATORS[op][0](pl.col("i64"), v).sum().alias(f"p{i}") for i, (op, v) in enumerate(specs)]
    rng = random.Random(args.seed + rows)
    cells = []
    cases = [(n, layout) for n in counts for layout in args.inputs.split(",")]
    rng.shuffle(cases)
    for n, layout in cases:
        held = []
        samples = []
        # Balance which engine runs first to within one call, and shuffle the trial order.
        first = ["polars", "metal"] * ((args.repeat + 1) // 2)
        first = first[:args.repeat]
        rng.shuffle(first)
        warm_order = [rng.choice(("polars", "metal")) for _ in range(args.warmup)]
        subset, exprs = specs[:n], expressions[:n]
        for iteration, lead in enumerate(warm_order + first):
            run = {"first": lead}
            for route in (lead, "polars" if lead == "metal" else "metal"):
                if layout == "fresh":
                    source, owner = fresh_frame(template)
                    held.append(owner)
                else:
                    source = frame
                run[route] = trial(context, route, source, subset, exprs, expected[:n], key_bytes, fused=args.fused)
                del source
            if iteration >= args.warmup:
                samples.append(run)
        spans = sorted((b.address, b.address + b.size) for owner in held for b in owner.buffers() if b)
        if any(right > next_left for (_, right), (next_left, _) in zip(spans, spans[1:])):
            raise RuntimeError("fresh keys must occupy disjoint live byte ranges throughout each cell")
        cells.append({"n": n, "input": layout, "fresh_keys": len(held), "samples": samples})
        held.clear()
    return dict(rows=rows, key_bytes=key_bytes, nulls=key.null_count, expected=expected,
                cells=sorted(cells, key=lambda c: (c["input"], c["n"])))


def worker(args):
    source = Path(mp.__file__).resolve().parents[2]
    run = {"rows": [measure(args, size(n), sorted(map(int, args.predicates.split(",")))) for n in args.rows.split(",")],
           "seed": args.seed, "warmup": args.warmup, "repeat": args.repeat, "fused": args.fused,
           "provenance": provenance(source)}
    env = run["provenance"]
    # One benchmark harness, but each process loads the Python adapter and native library of its build.
    env["adapter_root"] = str(source)
    sources = ("include/ma_arrow.h", "include/ma/detail/backend.hpp", "include/ma/detail/column.hpp",
               "src/runtime/metal_disabled.cpp", "src/runtime/metal_storage.cpp",
               "src/runtime/gpu_filter_count.cpp", "src/kernels/predicate.metal", "python/metal_arrow/_context.py",
               "python/metal_arrow/_ffi.py")
    for path in set(env["source_sha256"]).union(sources):
        root = ROOT if path.startswith("bench/") else source
        env["source_sha256"][path] = digest(root / path)
    env["source_sha256"]["bench/polars_poc/snapshot_count_where.py"] = digest(__file__)
    env["source_sha256"]["bench/polars_poc/prepared_count_where.py"] = digest(ROOT / "bench/polars_poc/prepared_count_where.py")
    args.out.write_text(json.dumps(run, separators=(",", ":")))


def collect(args):
    blocks = []
    with TemporaryDirectory() as directory:
        output = Path(directory) / "block.json"
        for pair, first in enumerate(("before", "after", "after", "before")):
            for build in (first, "after" if first == "before" else "before"):
                root, lib = ((args.baseline_root, args.baseline_library) if build == "before"
                             else (args.candidate_root, args.candidate_library))
                command = [sys.executable, "-B", "-m", "bench.polars_poc.snapshot_count_where", "--worker",
                           "--rows", args.rows, "--predicates", args.predicates, "--inputs", args.inputs,
                           "--warmup", str(args.warmup), "--repeat", str(args.repeat),
                           "--seed", str(args.seed + pair), "--out", str(output)]
                if args.fused:
                    command.append("--fused")
                subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(root / "python"),
                                                      "MA_LIBRARY": str(lib)}, check=True)
                run = json.loads(output.read_text())
                if Path(run["provenance"]["library"]).resolve() != lib or Path(run["provenance"]["adapter_root"]) != root:
                    raise RuntimeError("worker loaded the wrong library or Python adapter")
                if len(blocks) % 2:
                    other = blocks[-1]["run"]
                    if [(r["rows"], r["key_bytes"], r["nulls"], r["expected"]) for r in run["rows"]] != [
                        (r["rows"], r["key_bytes"], r["nulls"], r["expected"]) for r in other["rows"]
                    ]:
                        raise RuntimeError("paired builds received different data")
                blocks.append(dict(pair=pair, build=build, run=run))
    return blocks


def markdown(blocks, raw):
    run = blocks[0]["run"]
    env = run["provenance"]
    fused = run.get("fused", True)
    title = "Fused" if fused else "Prepared"
    dispatch = "one fused GPU dispatch" if fused else "one GPU dispatch per predicate"
    lines = [f"# {title} snapshot counts on {env['machine']}", "",
             f"Four matched pairs of independent processes, {run['repeat']} measured calls per engine per cell "
             f"after {run['warmup']} warmups. Each build goes first in two pairs. The nullable Int64 key is one "
             "ordinary chunk of a four-column eager Polars frame. Both engines use the same predicate prefixes. "
             f"Each Metal timer includes preparation, a full owned snapshot of the key and bitmap, {dispatch}, "
             "the returned tuple and release. Polars executes one select with prebuilt expressions and returns its row. "
             "All outputs match PyArrow; native counters verify the command count and copied bytes.", "",
             "Stable uses the same existing frame for both engines. Fresh allocates new mutable Arrow buffers for every "
             "column of each engine’s own byte-identical frame, outside the timer. Both engines receive first access. "
             "Earlier keys stay alive through the cell and their byte ranges are checked for overlap. Warmups, "
             "the GPU pipelines and the destination allocation cache are part of both protocols.", "",
             "Times are pooled median milliseconds. Build wins compare candidate Metal with previous Metal in four "
             "matched process pairs. Query wins compare candidate Metal with Polars in its four processes.", "",
             "| Input | Rows | Predicates | Before Metal | After Metal | Before import | After import | Polars before | "
             "Polars after | Build wins / 4 | Query wins / 4 |", "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, group in enumerate(run["rows"]):
        for j, cell in enumerate(group["cells"]):
            groups = {b: [block["run"]["rows"][i]["cells"][j]["samples"] for block in blocks if block["build"] == b]
                      for b in ("before", "after")}
            def pooled(build, engine, key):
                return median(s[engine][key] for samples in groups[build] for s in samples) / 1e6
            def medians(build, engine):
                return [median(s[engine]["wall_ns"] for s in samples) for samples in groups[build]]
            after = medians("after", "metal")
            wins = [sum(a < b for a, b in zip(after, control)) for control in (
                medians("before", "metal"), medians("after", "polars"))]
            times = [pooled(build, engine, key) for engine, key in
                     (("metal", "wall_ns"), ("metal", "prepare_ns"), ("polars", "wall_ns")) for build in groups]
            lines.append(f"| {cell['input']} | {group['rows']:,} | {cell['n']} | "
                         + " | ".join(f"{t:.3f}" for t in times) + f" | {wins[0]} | {wins[1]} |")
    lines += ["", f"Polars {env['polars']} ({env['polars_threads']} threads), PyArrow {env['pyarrow']}, "
              f"macOS {env['macos']}. [Individual samples, route order and build hashes]({raw})", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--baseline-library", type=Path)
    parser.add_argument("--candidate-root", type=Path, default=ROOT)
    parser.add_argument("--candidate-library", type=Path)
    parser.add_argument("--rows", default="1M,4M,16M")
    parser.add_argument("--predicates", default="2,3,4,5,6,7,8")
    parser.add_argument("--fused", action="store_true", help="use the historical fused-count API in both builds")
    parser.add_argument("--inputs", default="stable,fresh")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=13)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.warmup, args.repeat) < 1 or not set(args.inputs.split(",")) <= {"fresh", "stable"}
            or not all(1 <= int(n) <= 8 for n in args.predicates.split(","))):
        parser.error("use positive repeat/warmup, fresh or stable inputs, and 1–8 predicates")
    if args.worker:
        if args.fused and not hasattr(mp.PreparedCountWhere, "count_where_many"):
            parser.error("--fused requires a revision that provides count_where_many")
        worker(args)
        return
    for key in ("baseline_root", "baseline_library", "candidate_root", "candidate_library"):
        if not getattr(args, key):
            parser.error("--baseline-root, --baseline-library and --candidate-library are required")
        setattr(args, key, getattr(args, key).resolve(strict=True))
    if args.out.suffix != ".md":
        parser.error("--out must end in .md")
    blocks = collect(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.with_suffix(".json.gz")
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(blocks, stream, separators=(",", ":"))
    args.out.write_text(markdown(blocks, raw.name))


if __name__ == "__main__":
    main()
