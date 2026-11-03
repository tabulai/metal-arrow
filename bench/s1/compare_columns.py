"""Compares gpu_columns.py records: native CPU medians per case and size.

    python3 bench/s1/compare_columns.py BEFORE.json AFTER.json [--out FILE]

The first record is the baseline. For each case and size the table gives the
native CPU route's median on CPU storage in both records, the before/after
speedup, the CPU route on Metal storage, PyArrow (from the later record) and
the later record's CPU route against PyArrow. GPU medians appear only as a
check that the GPU routes did not move. Provenance heads the table.
"""
import argparse
import json
from pathlib import Path

CPU, METAL_CPU, GPU = "native cpu (cpu storage)", "native cpu (metal storage)", "gpu (metal storage)"


def load(path):
    record = json.loads(Path(path).read_text())
    return record, {(case["case"], case["size"]): case for case in record["cases"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    (before, old), (after, new) = load(arguments.before), load(arguments.after)
    lines = ["# Native CPU selection: before and after", "",
             "| Record | Measured | Library | Source |", "|---|---|---|---|"]
    for name, record in (("before", before), ("after", after)):
        lines.append(f"| {name} | {record['created_at'][:10]} | `{record['environment']['library_sha256'][:16]}` | "
                     f"`{record['source']['sha256'][:16]}` |")
    lines += ["", f"Medians of {after['reps']} warm calls. Every case first checked that the GPU and both native CPU "
              "routes return equal results.", "",
              "| Case | Rows | CPU before ms | CPU after ms | Speedup | CPU after, Metal storage ms | PyArrow ms | "
              "PyArrow / CPU after | GPU before / after ms |",
              "|---|---|---|---|---|---|---|---|---|"]
    for key, case in new.items():
        if key not in old:
            continue
        was, now = old[key]["routes"], case["routes"]
        pyarrow = now.get("pyarrow")
        cell = "n/a" if pyarrow is None else f"{pyarrow['median_ms']:.1f}"
        ratio = "n/a" if pyarrow is None else f"{pyarrow['median_ms'] / now[CPU]['median_ms']:.2f}x"
        lines.append(f"| {key[0]} | {key[1]} | {was[CPU]['median_ms']:.1f} | {now[CPU]['median_ms']:.1f} | "
                     f"{was[CPU]['median_ms'] / now[CPU]['median_ms']:.2f}x | {now[METAL_CPU]['median_ms']:.1f} | "
                     f"{cell} | {ratio} | {was[GPU]['median_ms']:.2f} / {now[GPU]['median_ms']:.2f} |")
    text = "\n".join(lines) + "\n"
    if arguments.out:
        arguments.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
