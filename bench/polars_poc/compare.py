"""Compare two selection.py JSON reports from sequential before/after runs.

    python3 -B -m bench.polars_poc.compare BEFORE/selection.json AFTER/selection.json --out comparison.md
"""
import argparse
import json
import os
from pathlib import Path


def compare(before, after, before_path, after_path, output, title):
    bp, ap = before["provenance"], after["provenance"]
    for key in ("seed", "repeat", "warmup"):
        if before[key] != after[key]:
            raise ValueError(f"benchmark configuration differs: {key}")
    for key in ("machine", "macos", "python", "polars", "pyarrow", "numpy", "polars_threads", "git_head"):
        if bp[key] != ap[key]:
            raise ValueError(f"benchmark environment differs: {key}")
    for path in ("python/metal_arrow/polars.py", "include/ma/detail/cpu.hpp", "bench/polars_poc/selection.py"):
        if bp["source_sha256"][path] != ap["source_sha256"][path]:
            raise ValueError(f"benchmark source differs: {path}")
    keys = ("rows", "kind", "operation", "columns", "selector_rows", "mask_nulls", "output_rows")
    first = {tuple(row[key] for key in keys): row for row in before["results"]}
    second = {tuple(row[key] for key in keys): row for row in after["results"]}
    if len(first) != len(before["results"]) or set(first) != set(second) or len(second) != len(after["results"]):
        raise ValueError("benchmark workloads differ or contain duplicate cases")
    directory = output.parent if output else Path.cwd()
    before_link = os.path.relpath(before_path.parent / "README.md", directory)
    after_link = os.path.relpath(after_path.parent / "README.md", directory)
    lines = [f"# {title} — {ap['machine']}", "",
             f"The [before]({before_link}) and [after]({after_link}) runs use identical seeded inputs, "
             "Python adapter, benchmark script and software versions. They ran sequentially on the same "
             "machine, not interleaved; normal run-to-run variation applies. Each reports the median of "
             f"{after['repeat']} calls after {after['warmup']} warmups, with conversion, input snapshots "
             "and returning an eager Polars result included. Input generation and result destruction "
             "are outside the timed interval. Both GPU routes were forced and dispatch was verified.", "",
             "Inputs have approximately 5% null values; the Boolean filter selects about half the "
             "rows and has about 2% nulls. Take uses random indices, with replacement, equal to half "
             "the input length. The DataFrame has four numeric columns; the Series is Int64.", "",
             "| Rows | Input | Operation | Polars before ms | Metal before ms | Polars after ms | "
             "Metal after ms | Metal improvement | After / Polars |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, old in first.items():
        new = second[key]
        old_cpu, old_gpu = (old["times"][route]["median_ms"] for route in ("polars", "adapter_gpu"))
        new_cpu, new_gpu = (new["times"][route]["median_ms"] for route in ("polars", "adapter_gpu"))
        lines.append(f"| {old['rows']:,} | {old['kind']} ({old['columns']} col) | {old['operation']} | "
                     f"{old_cpu:.2f} | {old_gpu:.2f} | {new_cpu:.2f} | {new_gpu:.2f} | "
                     f"{old_gpu / new_gpu:.2f}× | {new_gpu / new_cpu:.2f}× |")
    lines += ["", "Metal improvement is before/after; after/Polars values below 1 mean the optimized "
              "adapter was faster than Polars in that after run. Per-call samples, CPU-adapter timings, "
              "and source and library hashes are in the JSON files linked by the two reports.", "",
              f"The runs used Polars {ap['polars']}, PyArrow {ap['pyarrow']}, NumPy {ap['numpy']}, "
              f"Python {ap['python']}, macOS {ap['macos']} and a {ap['polars_threads']}-thread "
              "Polars pool. This is one synthetic workload family on one machine; it does not establish "
              "a general Polars speedup.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--title", default="Polars input import optimization")
    args = parser.parse_args()
    result = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()),
                     args.before, args.after, args.out, args.title)
    if args.out:
        args.out.write_text(result)
    else:
        print(result)


if __name__ == "__main__":
    main()
