"""Plot every timed Q4 Metal observation from the audited comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from write_q4_report import complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    out = args.report.resolve(strict=True)
    run, audit, cases = complete(out)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.hashsalt": "q4-2026-11-08"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, tier in zip(axes, ("10m", "100m")):
        rows = cases[tier]["rounds"]
        for arm, label, color in (("before", "Previous Metal Arrow", "#4169a8"),
                                  ("candidate", "Optimized Metal Arrow", "#138065")):
            values = [row["arms"][arm]["ms"] for row in rows]
            ax.plot(range(1, len(values) + 1), values, "o-", color=color,
                    label=label, linewidth=1.2, markersize=4)
            ax.axhline(audit["cases"][tier]["statistics"][arm]["median_ms"],
                       color=color, linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set(title=f"{tier.upper()} rows", xlabel="Balanced round", ylabel="End-to-end time (ms)")
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_xlim(0.5, 16.5)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Q4 end-to-end latency on M1 Ultra", fontsize=15, y=0.98)
    fig.text(0.5, 0.89, "All 16 timed rounds per size; dashed lines show medians. Lower is faster.",
             ha="center", fontsize=10, color="#444444")
    fig.text(0.5, 0.025, "Fresh pandas input snapshots and materialized pandas output included. Warmups excluded.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 0.88), w_pad=2)
    svg = out / "q4-latency.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(out / "q4-latency.png", dpi=150)
    plt.close(fig)
    print(out / "q4-latency.svg")


if __name__ == "__main__":
    main()
