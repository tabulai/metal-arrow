"""Regenerate the README chart from both rounds of four-column Parquet reads."""

import json
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
WRITERS = {
    "sf10": ("DuckDB", "Zstd"),
    "sf10-polars": ("Polars", "defaults"),
    "sf10-pyarrow-snappy": ("PyArrow", "defaults"),
}


def timings(version):
    """Pool the ten samples per writer before computing the median."""
    samples = {key: [] for key in WRITERS}
    for suffix in ("", "-repeat"):
        report = json.loads((HERE / f"projection-{version}{suffix}.json").read_text())
        for key in WRITERS:
            read = report["runs"][key]["with_price"]
            assert read["rows"] == 59_986_052 and len(read["columns"]) == 4 and len(read["ms"]) == 5
            samples[key].extend(read["ms"])
    return [median(times) for times in samples.values()]


def main():
    old, new = timings("0.1.2"), timings("0.1.3")
    ink, muted, teal = "#14293f", "#485f78", "#007464"
    fig = Figure(figsize=(10, 4.2), facecolor="#f7f9fc")
    fig.text(.035, .886, "Parquet read time on M4 Max", size=18, weight="bold", color=ink)
    fig.text(.035, .802, "4 columns  ·  59,986,052 rows  ·  Median of 10 warm reads  ·  Lower is better",
             size=11.5, color=muted)
    ax = fig.add_axes([.184, .115, .578, .62])
    ax.set(xlim=(0, 1000), ylim=(-.5, 2.5), yticks=[], xticks=range(0, 1001, 250))
    ax.set_facecolor("none")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=muted, labelsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3ec")
    ax.axvline(0, color="#abbacb")

    rows = range(len(WRITERS) - 1, -1, -1)
    for values, offset, version, color, label in [
        (old, .14, "0.1.2", "#526c8c", muted),
        (new, -.14, "0.1.3", "#008775", teal),
    ]:
        bars = ax.barh([y + offset for y in rows], values, height=.21, color=color, label=version)
        ax.bar_label(bars, fmt="%.1f ms", padding=6, size=11.5, weight="bold", color=label,
                     bbox=dict(facecolor=fig.get_facecolor(), edgecolor="none", pad=1))
    fig.legend(loc="center right", bbox_to_anchor=(.98, .905), frameon=False, ncol=2,
               fontsize=12, handlelength=1.15, handletextpad=.5, columnspacing=1.3, labelcolor=ink)

    for y, (writer, layout), before, after in zip(rows, WRITERS.values(), old, new):
        ax.text(-258, y + .13, writer, va="center", color=ink, size=13, weight="bold")
        ax.text(-258, y - .15, layout, va="center", color=muted, size=11)
        ax.text(1350, y, f"{before / after:.2f}×", va="center", ha="right", color=teal, size=16, weight="bold")
    ax.text(1350, 2.47, "Speedup", va="center", ha="right", color=muted, size=10.5)
    fig.savefig(HERE / "projection.png", dpi=200)


if __name__ == "__main__":
    main()
