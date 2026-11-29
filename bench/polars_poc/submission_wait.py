"""Compare two native builds with fresh imports in balanced process blocks."""
import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from bench.polars_poc.selection import ROOT, digest


def collect(args):
    blocks = []
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "block.json"
        # The two measurements in a pair have identical input and shuffling seeds.
        # Each revision runs first in two pairs and second in two pairs.
        for pair, first in enumerate(("before", "after", "after", "before")):
            for build in (first, "after" if first == "before" else "before"):
                root = args.baseline_root if build == "before" else args.candidate_root
                library = args.baseline_library if build == "before" else args.candidate_library
                env = {**os.environ, "PYTHONPATH": str(root / "python"), "MA_LIBRARY": str(library)}
                command = [sys.executable, "-B", "-m", "bench.polars_poc.zero_copy_count_where",
                           "--rows", args.rows, "--predicates", "2,3,4,5,6,7,8",
                           "--seed", str(args.seed + pair), "--warmup", str(args.warmup),
                           "--repeat", str(args.repeat), "--out", str(output)]
                if args.fresh_input:
                    command.append("--fresh-input")
                if args.fused:
                    command.append("--fused")
                subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
                blocks.append({"build": build, "pair": pair, "run": json.loads(output.read_text())})
                current = blocks[-1]["run"]
                if (Path(current["provenance"]["library"]).resolve() != library
                        or Path(current["provenance"]["adapter_root"]) != root):
                    raise RuntimeError("benchmark loaded an unexpected library or Python adapter")
                for path in ("include/ma/detail/backend.hpp", "include/ma/detail/storage.hpp",
                             "src/runtime/metal_compute.hpp"):
                    current["provenance"]["source_sha256"][path] = digest(root / path)
                if len(blocks) % 2 == 0:
                    other = blocks[-2]["run"]
                    if (current["predicates"] != other["predicates"] or
                        [(r["rows"], r["key_nulls"], r["matching_rows"]) for r in current["results"]] !=
                        [(r["rows"], r["key_nulls"], r["matching_rows"]) for r in other["results"]]):
                        raise RuntimeError("before/after inputs differ")
    return blocks


def markdown(blocks, raw_name, show_consistency=False):
    first = blocks[0]["run"]
    env = first["provenance"]
    subject = "first-read" if show_consistency and first.get("fresh_input") else "submission"
    dispatch = "one fused GPU dispatch" if first.get("fused", True) else "one GPU dispatch per predicate"
    lines = [f"# End-to-end Metal {subject} comparison on {env['machine']}", "",
             f"Four pairs of processes, {first['repeat']} recorded repetitions after {first['warmup']} warmups "
             f"per case in each process. Within a pair, the original and optimized builds receive the same "
             "data, predicates and shuffled route order. Each build runs first in two pairs. "
             "The tables pool all recorded samples per build. Times are medians in milliseconds.", "",
             f"Each Metal measurement starts from the Polars frame and includes a fresh key import, {dispatch}, "
             "scalar readback and release. Polars evaluates every sum in one select and "
             "returns the same tuple. PyArrow checks all results. GPU counters and logical bytes copied "
             "or shared are checked outside the timer.", ""]
    if first.get("fresh_input"):
        lines.append("Each comparison opens fresh immutable IPC owners outside the timer. "
                     "The first Metal registration and GPU read are inside the timer for each new owner.")
    else:
        lines.append("All routes use the same eager IPC-backed frame within a process. Each call "
                     "creates and releases its own prepared key. The allocator and pipelines are warm.")
    lines += ["", "| Rows | Predicates | Zero-copy before | Zero-copy after | Copying before | Copying after | "
              "Polars before | Polars after |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    phases = ["", "The zero-copy phases below give each median independently. The wait column subtracts "
              "GPU duration from submission-through-completion time within each sample.", "",
              "| Rows | Predicates | Import before | Import after | Wait before | Wait after | GPU before | GPU after |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for gi, group in enumerate(first["results"]):
        for bi, batch in enumerate(group["batches"]):
            times, preparation, waits, gpu = [], [], [], []
            for route in ("zero_copy", "snapshot", "polars_query"):
                for build in ("before", "after"):
                    samples = [sample for block in blocks if block["build"] == build for sample in
                               block["run"]["results"][gi]["batches"][bi]["samples"][route]]
                    times.append(median(s["wall_ms"] for s in samples))
                    if route == "zero_copy":
                        preparation.append(median(s["prepare_ms"] for s in samples))
                        waits.append(median(s["host_wait_ns"] - s["gpu_time_ns"] for s in samples) / 1e6)
                        gpu.append(median(s["gpu_time_ns"] for s in samples) / 1e6)
            label = f"| {group['rows']:,} | {batch['predicates']} | "
            lines.append(label + " | ".join(f"{t:.3f}" for t in times) + " |")
            phases.append(label + " | ".join(f"{t:.3f}" for t in preparation + waits + gpu) + " |")
    lines += phases
    if show_consistency:
        candidates = [b["run"] for b in blocks if b["build"] == "after"]
        lines += ["", "Number of optimized-build processes in which the zero-copy median was faster "
                  f"than the median of the single Polars query (out of {len(candidates)}).", "",
                  "| Rows | " + " | ".join(str(b["predicates"]) for b in first["results"][0]["batches"]) + " |",
                  "|---:" + "|---:" * len(first["results"][0]["batches"]) + "|"]
        for gi, group in enumerate(first["results"]):
            wins = []
            for bi in range(len(group["batches"])):
                medians = [run["results"][gi]["batches"][bi]["median_ms"] for run in candidates]
                wins.append(sum(m["zero_copy"] < m["polars_query"] for m in medians))
            lines.append(f"| {group['rows']:,} | " + " | ".join(map(str, wins)) + " |")
    lines += ["", f"Polars {env['polars']} ({env['polars_threads']} threads), macOS {env['macos']}. "
                       f"[Individual samples and build provenance]({raw_name})", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, default=ROOT)
    parser.add_argument("--candidate-library", type=Path, required=True)
    parser.add_argument("--rows", default="1M,4M,16M")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--fresh-input", action="store_true")
    parser.add_argument("--fused", action="store_true", help="use the historical fused-count API in both builds")
    parser.add_argument("--show-consistency", action="store_true", help="also show wins by process block")
    parser.add_argument("--out", type=Path, required=True, help="Markdown report; also writes .json.gz")
    args = parser.parse_args()
    if args.out.suffix != ".md":
        parser.error("--out must end in .md")
    args.baseline_root = args.baseline_root.resolve(strict=True)
    args.baseline_library = args.baseline_library.resolve(strict=True)
    args.candidate_root = args.candidate_root.resolve(strict=True)
    args.candidate_library = args.candidate_library.resolve(strict=True)
    blocks = collect(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = args.out.with_suffix(".json.gz")
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        json.dump(blocks, stream, separators=(",", ":"))
    args.out.write_text(markdown(blocks, raw.name, args.show_consistency))


if __name__ == "__main__":
    main()
