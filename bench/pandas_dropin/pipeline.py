"""Same unmodified pandas pipeline, with and without metal_arrow.pandas.enable().

    PYTHONPATH=python python3 -B -m bench.pandas_dropin.pipeline --rows 1M,16M,64M --repeat 5 \
        --out bench/results/pandas-dropin/<host>-<date>

The frame uses Arrow-backed dtypes (as from ``read_parquet(dtype_backend="pyarrow")``).
Timed: the complete pipeline, including every pandas<->Arrow<->native
conversion the patches perform. Not timed: data generation. Each size reports
three routes: original pandas (patches disabled), patched with an empty
residency cache before every call ("cold"), and patched with the cache left warm
from the previous call ("warm", the repeated-analysis case). Outputs of every
route are checked equal to the original before timing.
"""
import argparse
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

import metal_arrow.pandas as mp
from metal_arrow import _residency
from metal_arrow._context import get_context

SIZES = {"1M": 1 << 20, "4M": 1 << 22, "16M": 1 << 24, "64M": 1 << 26}


def make_frame(n, seed=20261104):
    rng = np.random.default_rng(seed)
    amount = pa.array(rng.integers(-100_000, 100_000, n), mask=rng.random(n) < 0.05)
    table = pa.table({
        "group": pa.array(rng.integers(0, 1000, n, dtype=np.int32)),
        "amount": amount,
        "price": pa.array(rng.standard_normal(n) * 100),
        "active": pa.array(rng.random(n) < 0.7),
        "ts": pa.array(rng.integers(1_600_000_000_000_000, 1_700_000_000_000_000, n), pa.timestamp("us", "UTC")),
    })
    return table.to_pandas(types_mapper=pd.ArrowDtype)


def pipeline(df, sample):
    """Ordinary pandas code: nothing here refers to metal-arrow."""
    x = df[df["amount"] > 0]
    x = x.sort_values(["group", "amount"], ascending=[True, False])
    x = x.iloc[sample[sample < len(x)]]
    x = x.sort_values("ts")
    return x.head(1000), len(x)


def timed(fn, repeat, before=None):
    samples = []
    for _ in range(repeat):
        if before:
            before()
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - start) * 1e3)
        del result
    return {"median_ms": statistics.median(samples), "p95_ms": sorted(samples)[int(0.95 * (len(samples) - 1))],
            "samples_ms": samples}


def run_size(label, n, repeat):
    df = make_frame(n)
    sample = np.random.default_rng(1).integers(0, n // 2, n // 4)
    call = lambda: pipeline(df, sample)
    with mp.disabled():
        expected = call()
        call()  # warmup
        original = timed(call, repeat)
    mp.reset_stats()
    actual = call()
    pd.testing.assert_frame_equal(actual[0], expected[0])
    assert actual[1] == expected[1]
    native_calls = mp.status()["calls"]
    call()
    cold = timed(call, repeat, before=_residency.clear)
    call()
    warm = timed(call, repeat)
    row = {"label": label, "rows": n, "original": original, "patched_cold": cold, "patched_warm": warm,
           "speedup_cold": original["median_ms"] / cold["median_ms"],
           "speedup_warm": original["median_ms"] / warm["median_ms"], "calls_per_pipeline": native_calls}
    _residency.clear()
    return row


def provenance():
    def sh(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"date": datetime.now(timezone.utc).isoformat(), "machine": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_bytes": int(sh("sysctl", "-n", "hw.memsize") or 0), "macos": platform.mac_ver()[0],
            "python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pa.__version__,
            "numpy": np.__version__, "git": sh("git", "rev-parse", "HEAD"),
            "dirty": bool(sh("git", "status", "--porcelain")), "metal_storage": get_context().metal}


def markdown(report):
    lines = [f"# metal_arrow.pandas drop-in pipeline — {report['provenance']['machine']}", "",
             "filter → two-key sort → iloc sample → sort by timestamp → head(1000), Arrow-backed dtypes.",
             "Median wall ms over the measured calls, conversions included.", "",
             "| Rows | pandas ms | patched cold ms | patched warm ms | cold speedup | warm speedup |",
             "|---:|---:|---:|---:|---:|---:|"]
    for row in report["results"]:
        lines.append(f"| {row['label']} | {row['original']['median_ms']:.1f} | {row['patched_cold']['median_ms']:.1f}"
                     f" | {row['patched_warm']['median_ms']:.1f} | {row['speedup_cold']:.2f}× |"
                     f" {row['speedup_warm']:.2f}× |")
    p = report["provenance"]
    lines += ["", f"pandas {p['pandas']}, PyArrow {p['pyarrow']}, NumPy {p['numpy']}, Python {p['python']},"
              f" macOS {p['macos']}, git {str(p['git'])[:12]}{' (dirty)' if p['dirty'] else ''}."
              f" {report['repeat']} measured calls after one warmup per route; outputs checked equal first.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="1M,16M")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    mp.enable()
    results = []
    for label in args.rows.split(","):
        row = run_size(label, SIZES[label], args.repeat)
        print(f"{label}: pandas {row['original']['median_ms']:.1f} ms, cold {row['patched_cold']['median_ms']:.1f} ms"
              f" ({row['speedup_cold']:.2f}×), warm {row['patched_warm']['median_ms']:.1f} ms"
              f" ({row['speedup_warm']:.2f}×)", flush=True)
        results.append(row)
    report = {"repeat": args.repeat, "min_rows": mp.status()["min_rows"], "provenance": provenance(),
              "results": results}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "pipeline.json").write_text(json.dumps(report, indent=1))
        (args.out / "README.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
