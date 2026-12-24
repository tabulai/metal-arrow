"""Compare local TPC-H configurations and plot per-query medians."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np


ENGINES = {
    "quixote": "Quixote\nplans",
    "quixote_sql": "Quixote\nSQL",
    "polars": "Polars",
    "duckdb": "DuckDB",
    "metal_optimized": "Metal Arrow\noptimized",
    "metal_scan": "Metal Arrow\nnative scan",
    "metal_parallel": "Metal Arrow\nparallel",
    "metal": "Metal Arrow\nserial",
}
STAGES = ("parquet", "conversion", "import")


def pooled_report(directory, key):
    # Additional rounds rotate the engines' run order. Pool raw trials per
    # query, keeping each trial's input times and dispatch counts aligned.
    rounds = [directory, *sorted(directory.glob("round[0-9]*"))]
    reports = [json.loads((d / f"{key}.json").read_text()) for d in rounds]
    base = reports[0]
    for report in reports:
        if (any(report[k] != base[k] for k in ("engine", "dataset", "version", "threads", "repeats"))
                or report.get("schedule") != base.get("schedule")
                or set(report["queries"]) != {str(n) for n in range(1, 23)}
                or report.get("total_ms") != sum(q["median_ms"] for q in report["queries"].values())):
            raise ValueError(f"Inconsistent or unverified run for {key} in {directory}")
        for n, q in report["queries"].items():
            if (q["rows"] != base["queries"][n]["rows"] or q["median_ms"] != median(q["ms"])
                    or len(q["ms"]) != report["repeats"] or "error" in q):
                raise ValueError(f"Invalid trial for {key} Q{n} in {directory}")
    for n, rec in base["queries"].items():
        for field in ("ms", "input_ms", "gpu_dispatches", "native_scans", "fallback_scans", "routes"):
            if field in rec:
                rec[field] = [v for r in reports for v in r["queries"][n][field]]
        rec["median_ms"] = median(rec["ms"])
    base["repeats"] *= len(reports)
    base["total_ms"] = sum(q["median_ms"] for q in base["queries"].values())
    return base


def read_results(root, sf, engines):
    reports = {key: pooled_report(root / f"sf{sf}", key) for key in engines}
    reference = reports["duckdb"]
    for key, report in reports.items():
        if (report["engine"] != key or report["dataset"]["scale"] != sf
                or report["dataset"] != reference["dataset"] or report["repeats"] != reference["repeats"]
                or report["threads"] != reference["threads"] or report.get("schedule") != reference.get("schedule")
                or report["repeats"] % 2 != 1 or "total_ms" not in report):
            raise ValueError(f"Missing verified results, even repeats or mismatched settings for {key} SF{sf}")
    for n in range(1, 23):
        records = {k: r["queries"][str(n)] for k, r in reports.items()}
        row = {"scale": sf, "query": f"Q{n:02}", "rows": records["duckdb"]["rows"]}
        for key, record in records.items():
            elapsed = record["median_ms"]
            if (record["rows"] != row["rows"] or len(record["ms"]) != reference["repeats"]
                    or elapsed != median(record["ms"]) or "error" in record):
                raise ValueError(f"Inconsistent results for {key} SF{sf} Q{n:02}")
            row[f"{key}_ms"] = elapsed
            if key.startswith("metal"):
                # A fused plan leaves small inputs to the CPU. The other plans have to use the GPU.
                if min(record["gpu_dispatches"]) < 1 and set(record.get("routes", ())) != {"fused"}:
                    raise ValueError(f"No GPU dispatch for {key} SF{sf} Q{n:02}")
                trial = record["ms"].index(elapsed)
                native = key in ("metal_scan", "metal_optimized")
                stages = (*STAGES, "scan") if native else STAGES
                for stage in stages:
                    field = "native" if "metal_optimized" in engines and stage == "scan" else stage
                    row[f"{key}_{field}_ms"] = record["input_ms"][trial][stage]
                if "metal_optimized" in engines:
                    row[f"{key}_gpu_dispatches"] = record["gpu_dispatches"][trial]
                if native:
                    for count in ("native_scans", "fallback_scans"):
                        field = f"{key}_{count}" if "metal_optimized" in engines else count
                        row[field] = record[count][trial]
        yield row


def summarize(root):
    # Preserve the controls and column order in the original two studies.
    native = (root / "sf1/metal_scan.json").is_file()
    optimized = (root / "sf1/metal_optimized.json").is_file()
    labels = ENGINES.copy()
    engines = ["quixote", "quixote_sql", "polars", "duckdb"]
    if optimized:
        engines += ["metal_scan", "metal_optimized"]
        labels["metal_scan"] = "Metal Arrow\nprior plans"
        keys = engines
        note = "Both Metal Arrow configurations use the same reader."
        schedules = {json.loads((root / f"sf{sf}/duckdb.json").read_text()).get("schedule", "consecutive")
                     for sf in (1, 10)}
        if len(schedules) != 1:
            raise ValueError("Do not mix benchmark schedules across scales")
        schedule = schedules.pop()
    elif native:
        engines += ["metal_scan", "metal_parallel"]
        keys = [*engines[:-2], "metal_parallel", "metal_scan"]
        note = "Native scan uses the parallel adapter for unsupported inputs."
    else:
        engines += ["metal_parallel", "metal"]
        keys = engines[:-1]
        note = "Metal Arrow uses parallel input conversion."
    by_scale = {sf: list(read_results(root, sf, engines)) for sf in (1, 10)}
    with (root / "queries.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=by_scale[1][0], lineterminator="\n")
        writer.writeheader()
        for rows in by_scale.values():
            writer.writerows(rows)

    ink = "#142e43"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink, "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(15 if native else 13, 11))
    fig.subplots_adjust(left=.06, right=.985, top=.818, bottom=.142, wspace=.15)
    title = "TPC-H query times from Parquet to Arrow"
    if optimized:
        title += f"   ·   {schedule.capitalize()} trials"
    fig.text(.025, .955, title, fontsize=23, weight="bold")
    fig.text(.025, .917, "Median wall time in milliseconds   •   Lower is better   •   "
             "Bold marks the fastest time for each query at each scale", fontsize=12)
    colors = LinearSegmentedColormap.from_list("relative", ["#80d2c1", "#edf4f3", "#ffe4b4", "#f0a184"])
    for ax, (sf, rows) in zip(axes, by_scale.items()):
        times = np.array([[r[f"{k}_ms"] for k in keys] for r in rows])
        ratios = times / times.min(axis=1, keepdims=True)
        im = ax.imshow(ratios, cmap=colors, norm=LogNorm(vmin=1, vmax=4, clip=True), aspect="auto")
        ax.set_title(f"Scale factor {sf}", loc="left", pad=44, color=ink, fontsize=16, weight="bold")
        ax.set_xticks(range(len(keys)), [labels[k] for k in keys], weight="bold", fontsize=9.5 if native else 11)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows)), [r["query"] for r in rows])
        ax.set_xticks(np.arange(.5, len(keys), 1), minor=True)
        ax.set_yticks(np.arange(.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="both", length=0, pad=6)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(times):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                    weight="bold" if ratios[i, j] == 1 else "normal")
        for j, total in enumerate(times.sum(axis=0)):
            ax.text(j, len(rows) + .35, f"{total / 1000:.3f} s", ha="center", va="center", weight="bold")
        ax.text(-.59, len(rows) + .35, "Total", ha="right", va="center", weight="bold")
    bar = fig.colorbar(im, cax=fig.add_axes([.655, .049, .307, .014]), orientation="horizontal")
    bar.set_ticks([1, 1.5, 2, 3, 4], labels=["1×", "1.5×", "2×", "3×", "≥4×"])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.text(.025, .048, f"Totals sum 22 medians. {note}", fontsize=11)
    fig.text(.655, .073, "Time relative to the fastest in each row", fontsize=11)
    fig.savefig(root / "queries.png", dpi=132)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    summarize(parser.parse_args().results)
