"""Plot first-use and fresh-frame speedups from a verified revenue sweep summary."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for ax, (regime, title) in zip(axes, (("first", "First use"), ("repeated_fresh", "Repeat on fresh frames"))):
        for query, label, style, color in (
            ("revenue", "Revenue", "o-", "#176386"),
            ("orders_revenue", "Order count and revenue", "x--", "#b34c19"),
        ):
            rows = sorted((r for r in summary["timings"] if r["query"] == query and r["regime"] == regime),
                          key=lambda r: r["fact_rows"])
            ax.plot([r["fact_rows"] for r in rows],
                    [r["median_paired_stock_over_engine"] for r in rows],
                    style, color=color, label=label, markersize=5, markerfacecolor="none")

        ax.set(xscale="log", yscale="log", title=title, xlabel="Fact rows")
        ax.axhline(1, color="#333333", linewidth=1, linestyle=":")
        ticks = [(4 << 10, "4K"), (64 << 10, "64K"), (1 << 20, "1M"), (8 << 20, "8M"), (32 << 20, "32M")]
        left, right = ax.get_xlim()
        ticks = [(n, label) for n, label in ticks if left <= n <= right]
        ax.set_xticks([n for n, _ in ticks], [label for _, label in ticks])
        low, high = ax.get_ylim()
        ratios = [v for v in (.01, .05, .1, .25, .5, 1, 2, 4, 8, 16) if low <= v <= high]
        ax.set_yticks(ratios, [f"{v:g}×" for v in ratios])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
    axes[0].set_ylabel("Stock Polars time / MetalEngine time")
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="JSON emitted by verify_revenue_sweep")
    parser.add_argument("output", type=Path, help="output image path")
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.output)
