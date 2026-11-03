"""Compares gpu_primitives.py records: medians per case and route.

    python3 bench/s1/compare.py BEFORE.json AFTER.json [CONTROL.json] [--out FILE]

The first record is the baseline. Each later record gets its GPU median, GPU
busy time and the baseline/record speedup, plus native CPU medians for both
storage kinds. Provenance (library and source digests, options) heads the
table. A control is any other record, such as the same build with its cache
disabled.
"""
import argparse
import json
from pathlib import Path

ROUTES = ("gpu (metal storage)", "native cpu (metal storage)", "native cpu (cpu storage)")


def load(path):
    record = json.loads(Path(path).read_text())
    cases = {(case["primitive"], case["size"]): case["routes"] for case in record["cases"]}
    return record, cases


def label(path):
    return Path(path).parent.name or Path(path).stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", nargs="+")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    records = [(label(path), *load(path)) for path in arguments.records]
    (base_name, base, base_cases), others = records[0], records[1:]
    lines = ["# GPU primitive comparison", "", "| Record | Library | Source | Options |", "|---|---|---|---|"]
    for name, record, _ in records:
        options = ", ".join(f"{key}={value}" for key, value in record.get("options", {}).items()) or "n/a"
        lines.append(f"| {name} | `{record['environment']['library_sha256'][:16]}` | "
                     f"`{record['source']['sha256'][:16]}` | {options} |")
    header = ["Primitive", "Rows", f"GPU {base_name} ms (busy)"]
    for name, _, _ in others:
        header += [f"GPU {name} ms (busy)", f"{name} speedup"]
    header += [f"CPU, Metal storage: {' / '.join(name for name, _, _ in records)}",
               f"CPU, CPU storage: {' / '.join(name for name, _, _ in records)}"]
    lines += ["", "Medians of the recorded warm calls; busy is GPU command-buffer time per call.", "",
              "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key, routes in base_cases.items():
        gpu = routes[ROUTES[0]]
        row = [key[0], key[1], f"{gpu['median_ms']:.2f} ({gpu.get('gpu_ms_per_call', 0):.2f})"]
        for _, _, cases in others:
            other = cases[key][ROUTES[0]]
            row += [f"{other['median_ms']:.2f} ({other.get('gpu_ms_per_call', 0):.2f})",
                    f"{gpu['median_ms'] / other['median_ms']:.2f}x"]
        for route in ROUTES[1:]:
            row.append(" / ".join(f"{cases[key][route]['median_ms']:.1f}" for _, _, cases in records))
        lines.append("| " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    if arguments.out:
        arguments.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
