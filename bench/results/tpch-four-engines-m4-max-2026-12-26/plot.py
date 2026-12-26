"""Plot the four-engine comparison. Run with the repository root on PYTHONPATH."""

import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from bench.tpch.summarize import read_results

HERE = Path(__file__).resolve().parent
ENGINES = {
    "metal_optimized": "Metal Arrow",
    "quixote": "Quixote",
    "duckdb": "DuckDB",
    "polars": "Polars",
}
SCALES = (1, 10, 100)


def suite_times(root):
    """Validate the raw trials and sum each engine's 22 query medians in seconds."""
    versions = {}
    times = {}
    for sf in SCALES:
        rows = list(read_results(root, sf, ENGINES))
        totals = []
        for name in ENGINES:
            run = json.loads((root / f"sf{sf}" / f"{name}.json").read_text())
            if versions.setdefault(name, run["version"]) != run["version"]:
                raise ValueError(f"Inconsistent {name} versions at SF{sf}")
            if run["schedule"] != "interleaved" or run["threads"] != 16 or run["repeats"] != 3:
                raise ValueError(f"Unexpected {name} settings at SF{sf}")
            totals.append(sum(row[f"{name}_ms"] for row in rows) / 1000)
        times[sf] = totals
    return versions, times


def plot(versions, times, output):
    ink, muted, teal = "#14293f", "#485f78", "#007464"
    fig = Figure(figsize=(10, 4.35), facecolor="#f7f9fc")
    fig.text(.035, .89, "TPC-H on M4 Max", size=18, weight="bold", color=ink)
    fig.text(.965, .89, "Interleaved trials under CPU load", size=11.5, ha="right", color=muted)
    fig.text(.035, .81, "Sum of 22 query medians in seconds  ·  Separate time scales  ·  Lower is better",
             size=11.5, color=muted)
    rows = range(len(ENGINES) - 1, -1, -1)
    bottom, height = .125, .58
    row_height = height / len(ENGINES)
    for y, (key, name) in zip(rows, ENGINES.items()):
        color = teal if key == "metal_optimized" else ink
        fig.text(.035, bottom + (y + .64) * row_height, name, size=12.5, va="center", weight="bold", color=color)
        fig.text(.035, bottom + (y + .30) * row_height, versions[key], size=10.5, va="center", color=muted)
    for i, (sf, values) in enumerate(times.items()):
        ax = fig.add_axes([.202 + i * .266, bottom, .162, height], facecolor="none")
        ticks = MaxNLocator(nbins=3, steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(0, max(values))
        ax.set(xlim=(0, ticks[-1]), xticks=ticks, ylim=(-.5, 3.5), yticks=[])
        ax.set_title(f"SF{sf}", loc="left", size=13, weight="bold", color=ink, pad=7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce3ec")
        ax.axvline(0, color="#abbacb")
        bars = ax.barh(rows, values, height=.37, color=["#008775", "#526c8c", "#526c8c", "#526c8c"])
        labels = [f"{v:.3f} s" if sf < 100 else f"{v:.2f} s" for v in values]
        texts = ax.bar_label(bars, labels=labels, padding=5, size=11, weight="bold", color=muted,
                             bbox=dict(facecolor=fig.get_facecolor(), edgecolor="none", pad=1))
        texts[0].set_color(teal)
    fig.savefig(output, dpi=200)


if __name__ == "__main__":
    plot(*suite_times(HERE), HERE / "comparison.png")
