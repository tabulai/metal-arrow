"""Paired before/after benchmark for the frozen P2 explicit pipeline.

Each process runs the same p2_explicit.measure oracle and timers. Use separate
Python package directories and native libraries for the baseline and candidate.
The raw .json.gz includes stage timings and replay evidence for each worker.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import strftime, gmtime

import numpy as np

from .p2 import ROOT, digest
from . import p2_explicit, p2_fixture

SEED = 20261106


def package_source(package):
    files = sorted([*package.rglob("*.py"), package / "pandas/thresholds.json"])
    hashed = {path.relative_to(package).as_posix(): digest(path) for path in files}
    fingerprint = hashlib.sha256("".join(f"{name} {sha}\n" for name, sha in hashed.items()).encode())
    return {"python_package": str(package), "package_sha256": fingerprint.hexdigest(), "python_files": hashed}


def describe(python_dir, library):
    return dict(package_source(python_dir / "metal_arrow"), library=str(library), library_sha256=digest(library))


def worker(size, execution, repeats, python_dir, library):
    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter loaded before first timed use")
    report = p2_explicit.measure(size, execution, repeats)
    import metal_arrow

    package = Path(metal_arrow.__file__).resolve().parent
    loaded_lib = Path(metal_arrow.get_context().lib._name).resolve()
    if package != python_dir / "metal_arrow" or loaded_lib != library:
        raise RuntimeError(f"worker loaded unexpected package or library: {package}, {loaded_lib}")
    for name, module in sys.modules.items():
        if name.startswith("metal_arrow.") and not Path(module.__file__).resolve().is_relative_to(package):
            raise RuntimeError(f"unexpected import location for {name}")
    # p2_explicit normally describes the checkout containing the runner. Here
    # either arm may be an external snapshot; hash the code actually imported.
    report["source"] = describe(python_dir, loaded_lib)
    report["pid"] = os.getpid()
    return report


def summaries(pairs):
    rng = np.random.Generator(np.random.PCG64(SEED))
    # Preserve pairing and repeat correlation: each worker contributes one
    # first latency and one median of all later latencies.
    n = len(pairs)
    draws = rng.integers(0, n, size=(20_000, n))
    output = {}
    for regime in ("first", "repeated"):
        arms = {}
        for name in ("baseline", "candidate"):
            measurements = [[sample["elapsed_ms"] for sample in pair["workers"][name]["samples"]]
                            for pair in pairs]
            arms[name] = np.array([row[0] if regime == "first" else np.median(row[1:]) for row in measurements])
        before, after = arms["baseline"], arms["candidate"]
        ratios = np.median(before[draws], axis=1) / np.median(after[draws], axis=1)
        output[regime] = {"baseline_median_ms": float(np.median(before)), "candidate_median_ms": float(np.median(after)),
                          "speedup": float(np.median(before) / np.median(after)),
                          "paired_bootstrap_95pct": np.percentile(ratios, [2.5, 97.5]).tolist()}
    return output


def save(path, report):
    # A terminated study retains its verified completed pairs.
    partial = path.with_suffix(path.suffix + ".tmp")
    with gzip.GzipFile(filename=str(partial), mode="wb", mtime=0) as out:
        out.write(json.dumps(report, separators=(",", ":"), allow_nan=False).encode())
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=p2_fixture.SIZES, required=True)
    parser.add_argument("--execution", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5, help="calls per process, including its first")
    for arm in ("baseline", "candidate"):
        parser.add_argument(f"--{arm}-python", required=True, type=Path)
        parser.add_argument(f"--{arm}-library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.pairs < 1 or args.repeats < 2 or not args.out.name.endswith(".json.gz"):
        parser.error("require at least one pair, two calls per worker and a .json.gz output")

    locations = {name: (getattr(args, name + "_python").resolve(), getattr(args, name + "_library").resolve())
                 for name in ("baseline", "candidate")}
    source = {name: describe(*places) for name, places in locations.items()}
    runners = [Path(__file__), Path(p2_explicit.__file__), Path(p2_fixture.__file__), ROOT / "bench/pandas_dropin/p2.py",
               p2_fixture.MANIFEST_PATH, ROOT / "docs/adr/0008-pandas-p2-relational-pilot.md"]
    fingerprints = {p.relative_to(ROOT).as_posix(): digest(p) for p in runners}
    # The Python packages and loaded dylibs are independently fingerprinted in
    # every worker. Also fingerprint the native checkout used for the candidate.
    native_files = sorted([ROOT / "CMakeLists.txt", ROOT / "third_party/metal-cpp/PINNED_VERSION.md",
                           *(p for area in ("src", "include", "cmake") for p in (ROOT / area).rglob("*") if p.is_file())])
    native_manifest = {p.relative_to(ROOT).as_posix(): digest(p) for p in native_files}
    # Balance orientation exactly for even pair counts, then shuffle before any timings.
    first = ["baseline" if p % 2 == 0 else "candidate" for p in range(args.pairs)]
    random.Random(SEED).shuffle(first)
    report = {"complete": False, "started_utc": strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()),
              "size": args.size, "execution": args.execution, "n_pairs": args.pairs, "calls_per_process": args.repeats,
              "seed": SEED, "first_arm_schedule": first, "source": source, "runner_files": fingerprints,
              "native_checkout_files": native_manifest,
              "checkout_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "method": "Independent workers per arm, identical ordinary frames. First call includes adapter import "
              "plus compute. Later calls reuse the same ordinary frames after releasing the prior result. "
              "Speedup = ratio of arm medians. Resample whole pairs with replacement 20000 times; repeated latency "
              "is the within-worker median. Percentile intervals are pointwise and descriptive for small controls.",
              "pairs": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for i, leading in enumerate(first):
        following = "candidate" if leading == "baseline" else "baseline"
        pair = {"pair": i + 1, "order": [leading, following], "loadavg_before": os.getloadavg(), "workers": {}}
        for arm in pair["order"]:
            python_dir, library = locations[arm]
            env = {k: v for k, v in os.environ.items() if not k.startswith("MA_")}
            env.update(PYTHONPATH=str(python_dir), MA_LIBRARY=str(library))
            cmd = [sys.executable, "-B", "-m", "bench.pandas_dropin.p2_speedup", "--worker",
                   args.size, args.execution, str(args.repeats), str(python_dir), str(library)]
            run = subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE, text=True)
            data = json.loads(run.stdout)
            if data.pop("source") != source[arm]:
                raise RuntimeError(f"{arm} package or library changed during the run")
            if not all(limit["within_limit"] for limit in data["memory_budgets"].values()):
                raise RuntimeError(f"{arm} exceeds frozen memory budget")
            pair["workers"][arm] = data
        for field in ("inputs", "verified_stages", "result", "hardware", "python", "pandas", "pyarrow", "macos",
                      "runner_sha256", "manifest_sha256", "adr_sha256"):
            if pair["workers"][leading][field] != pair["workers"][following][field]:
                raise RuntimeError(f"mismatched {field} between arms")
        report["pairs"].append(pair)
        save(args.out, report)
        print(f"{args.size} {args.execution}: pair {i + 1}/{args.pairs} complete", flush=True)
    if any(digest(ROOT / path) != sha for path, sha in fingerprints.items()):
        raise RuntimeError("benchmark inputs or runner changed during the run")
    report.update(complete=True, summary=summaries(report["pairs"]))
    save(args.out, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--worker":
        print(json.dumps(worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])),
                         allow_nan=False))
    else:
        main()
