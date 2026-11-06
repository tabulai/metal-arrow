"""Paired pandas P1, real aviation and M4 relational threshold controls.

Example: python3 -B -m bench.pandas_dropin.p4_controls --r4-pilot --cases P1-257
  --regimes resident --repeat 3 --candidate-library .build/pandas-r2-opt/libmetalarrow.dylib
  --out /tmp/control.json.gz

Each case has one clean stock process and one candidate process. Both prepare
identical inputs and an unpatched pandas reference before warming their assigned
arm. Only one process measures at a time. Frozen P1/P1_REAL timings include
Arrow-to-pandas conversion and all three original dtype variants.
"""
import argparse
from contextlib import ExitStack, contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa

from bench.s0 import application_probe as real, pandas_probe as p1
from . import p2
from .p2_ablation_summary import RESAMPLES, SEED

ROOT = p2.ROOT
REGIMES = ("miss", "resident", "idle")
THRESHOLDS = {"frame_filter": 1 << 20, "left_join": 1 << 18, "group_sum": 1 << 18}
OFFSETS = {"below": -1, "at": 0, "above": 1}
P1_SIZES = {"P1-257": "smoke", "P1-100k": "medium", "P1-1M": "large"}
# P1 revision 2 oracle hashes from the accepted M4 S0 closure records.
P1_HASHES = {"P1-257": "717be3d7be79e1caf16973af5178be10e3fa8d87fddd0dae1e32f580b3333981",
             "P1-100k": "4f15b87264092387f628b97feb4d132a5e7973be5d540f078fcee0db41aeb973",
             "P1-1M": "665a49b3f5bfdf9bff84aaaca0d921da274f9b0fdd0c8924ab9446b54ed27b24"}
BOUNDARIES = {f"{op}-{position}": (op, threshold + offset) for op, threshold in THRESHOLDS.items()
              for position, offset in OFFSETS.items()}
CASE_VARIANTS = {**{name: ("arrow",) for name in BOUNDARIES},
                 **{name: ("default", "arrow", "mixed") for name in (*P1_SIZES, "P1_REAL")}}
# Preserve the S0 process envelope for P1; boundaries use the frozen 1M P2 budgets.
_SMALL_BUDGET = {"process_footprint": 1 << 30, "native_charged": 1 << 29}
_LARGE_BUDGET = {"process_footprint": 4 << 30, "native_charged": 2 << 30}
CASE_BUDGETS = {case: _SMALL_BUDGET if case in ("P1-257", "P1-100k", "P1_REAL") else _LARGE_BUDGET
                for case in CASE_VARIANTS}


def boundary(case):
    op, n = BOUNDARIES[case]
    i = np.arange(n, dtype=np.int64)
    # The cuts stay fixed at all three sizes, so the below fixture is a prefix
    # of the two larger fixtures. Independent 8-chunk columns retain NumPy owners.
    def arrow(values, offset, mask=None):
        cuts = [0, *(THRESHOLDS[op] * j // 8 + offset for j in range(1, 8)), n]
        parts = [pa.array(values[a:b], mask=None if mask is None else mask[a:b])
                 for a, b in zip(cuts, cuts[1:])]
        return pd.arrays.ArrowExtensionArray(pa.chunked_array(parts))

    dim_size = THRESHOLDS[op] // 8
    ids = i * 104729 % (dim_size + dim_size // 8)
    amounts = (i * 1031 % 8193) - 4096
    fact = pd.DataFrame({"customer_id": arrow(ids, 0), "amount": arrow(amounts, 2, i % 31 == 0)}, copy=False)
    if op == "frame_filter":
        return lambda: fact[fact["amount"] > 0]
    if op == "left_join":
        keys = np.random.default_rng(SEED).permutation(dim_size)
        dim = pd.DataFrame({"customer_id": pd.array(keys, dtype="int64[pyarrow]"),
                            "region_id": pd.array(keys % 128, dtype="int64[pyarrow]")})
        return lambda: fact.merge(dim, on="customer_id", how="left", sort=False)
    # A hot group, sparse groups, and null keys/values across separate chunks.
    regions = np.where(i % 8 == 0, i // 8 % 127 + 1, 0)
    enriched = pd.DataFrame({"region_id": arrow(regions, 1, i % 17 == 0), "amount": fact["amount"].array},
                            copy=False)
    return lambda: enriched.groupby("region_id", sort=False, dropna=True)["amount"].sum(min_count=0)


def p1_call(table):
    def run():
        ms, _, _, output, dictionary, counts, _ = p1.measure_pipeline(table, pd)
        return ms, output, dictionary, counts
    return run


def real_call(table, variant):
    return lambda: real.measure_pandas_pipeline(table, variant, {"phases_ms": {}}, pd)


def boundary_call(op):
    def run():
        start = time.perf_counter_ns()
        result = op()
        return (time.perf_counter_ns() - start) / 1e6, result, [], []
    return run


def frame_digest(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def prepare(case):
    """Build the identical ordinary sources and exact stock reference per arm."""
    if case in BOUNDARIES:
        calls = {"arrow": boundary_call(boundary(case))}
    elif case == "P1_REAL":
        manifest, airports, _, _ = real._fixture()
        real_oracle = real._pandas_oracle(airports)
        golden = real._frozen_oracle(manifest, case, real_oracle)
        fixtures = real.pandas_fixtures(airports, pd, pa)
        calls = {v: real_call(table, v) for v, (_, table) in fixtures.items()}
    else:
        manifest = p1._manifest()
        data = p1._input_data(manifest["sizes"][P1_SIZES[case]], manifest)
        calls = {}
        for variant in CASE_VARIANTS[case]:
            source = p1._frame(data, variant, pd, pa)
            calls[variant] = p1_call(pa.Table.from_pandas(source, preserve_index=True))
        golden = P1_HASHES[case]

    prepared = {}
    for variant, call in calls.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, frame, dictionary, counts = call()
        if case in BOUNDARIES:
            fingerprint = frame_digest(frame)
        else:
            normalized = ([p1._normalized(x, pd) for x in row] for row in frame.itertuples(index=True, name=None))
            if case == "P1_REAL":
                actual = {"dictionary": dictionary, "counts": counts, "rows": list(normalized)}
                fingerprint = real._digest(actual)
            else:
                fingerprint = p1._digest(normalized, dictionary, counts)
            if fingerprint != golden:
                raise ValueError(f"{case}/{variant}: stock output differs from the frozen S0 oracle")
        prepared[variant] = (call, frame, dictionary, counts,
                             {"sha256": fingerprint, "rows": len(frame), "layout": p2.layout(frame)},
                             [[w.category.__name__, str(w.message)] for w in caught])
    return prepared


def sample(case, prepared, regime, mp):
    call, expected, dictionary, counts, proof, expected_warnings = prepared
    if regime == "miss" and mp is not None:
        from metal_arrow import _residency
        _residency.clear()
    if regime == "idle":
        time.sleep(p2.IDLE_SECONDS)
    if mp is not None:
        mp.reset_stats()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        elapsed, actual, labels, frequencies = call()
    after = p2.snapshot(mp) or {}
    memory = p2.process_memory()
    emitted = [[w.category.__name__, str(w.message)] for w in caught]
    if (not actual.equals(expected) or labels != dictionary or frequencies != counts
            or actual.flags != expected.flags or actual.attrs != expected.attrs
            or p2.layout(actual) != proof["layout"] or emitted != expected_warnings
            or (case in BOUNDARIES and frame_digest(actual) != proof["sha256"])):
        raise ValueError(f"{case}: result values, schema, physical chunks, dictionary, counts or warnings differ")
    peaks = {"process_footprint": memory["lifetime_peak_footprint_bytes"],
             "native_charged": after.get("memory", {}).get("peak_bytes", 0)}
    budgets = {k: {"peak_bytes": peaks[k], "limit_bytes": limit, "within_limit": peaks[k] <= limit}
               for k, limit in CASE_BUDGETS[case].items()}
    return {"elapsed_ms": elapsed, "result": proof, "verified": True, "warnings": emitted,
            "calls": after.get("calls", {}), "fallback_reasons": after.get("fallback_reasons", {}),
            "native_memory": after.get("memory", {}), "residency": after.get("residency", {}), "memory_budgets": budgets}


def worker(case, arm, library):
    prepared = prepare(case)
    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter imported during reference preparation")
    mp = None
    if arm == "candidate":
        import metal_arrow.pandas as mp
        from metal_arrow import _ffi
        if Path(mp.__file__).resolve() != ROOT / "python/metal_arrow/pandas/__init__.py":
            raise RuntimeError("wrong candidate Python package")
        mp.enable()
        if Path(_ffi.load()._name).resolve() != library:
            raise RuntimeError("wrong candidate native library")
    for call, *_ in prepared.values():
        call()  # ordinary warmup, neither result nor native allocation retained by the driver
    print(json.dumps({"ready": True, "pid": os.getpid(), "min_rows": mp.status()["min_rows"] if mp else None,
                      "hooks": mp.status().get("relational_hooks") if mp else None}), flush=True)
    for command in sys.stdin:
        variant, regime = json.loads(command)
        row = sample(case, prepared[variant], regime, mp)
        if arm == "stock" and "metal_arrow" in sys.modules:
            raise RuntimeError("stock arm imported the adapter")
        print(json.dumps(row, allow_nan=False), flush=True)


@contextmanager
def workers(case, library, pilot):
    with ExitStack() as stack:
        procs, meta = {}, {}
        for arm in ("stock", "candidate"):
            env = {k: v for k, v in os.environ.items() if not k.startswith("MA_") and k != "PYTHONPATH"}
            if arm == "candidate":
                env.update(PYTHONPATH=str(ROOT / "python"), MA_LIBRARY=str(library))
                if pilot:
                    env["MA_PANDAS_R4_PILOT"] = "1"
            cmd = [sys.executable, "-B", "-m", "bench.pandas_dropin.p4_controls", "--worker", case, arm, str(library)]
            proc = stack.enter_context(subprocess.Popen(cmd, env=env, cwd=ROOT, stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE, text=True, bufsize=1))
            procs[arm] = proc
            # Close input before Popen.__exit__ waits, including on errors.
            stack.callback(proc.stdin.close)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{case}: {arm} preparation failed")
            meta[arm] = json.loads(line)
        yield procs, meta


def estimates(stock, candidate):
    n = len(stock)
    rank = math.ceil(.95 * n) - 1
    stock, candidate = np.asarray(stock), np.asarray(candidate)
    stats = {}
    for name, index in (("median", None), ("p95", rank)):
        def statistic(a):
            if index is None:
                return np.median(a, axis=-1)
            return np.partition(a, index, axis=-1)[..., index]
        base, cand = float(statistic(stock)), float(statistic(candidate))
        result = {"stock_ms": base, "candidate_ms": cand, "ratio": cand / base, "upper95": None}
        if n > 1:
            rng = np.random.default_rng(SEED)
            ratios = np.empty(RESAMPLES)
            for start in range(0, RESAMPLES, 1000):
                draws = rng.integers(0, n, size=(1000, n))
                ratios[start:start + 1000] = statistic(candidate[draws]) / statistic(stock[draws])
            result["upper95"] = float(np.percentile(ratios, 95))
        stats[name] = result
    stats["bounds_at_most_1_10"] = n > 1 and all(stats[k]["upper95"] <= 1.10 for k in ("median", "p95"))
    return stats


def save(path, report):
    temp = path.with_name("." + path.name + ".tmp")
    with (gzip.open if path.suffix == ".gz" else open)(temp, "wt") as out:
        json.dump(report, out, separators=(",", ":"), allow_nan=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=",".join(CASE_VARIANTS))
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--candidate-library", type=Path, required=True)
    parser.add_argument("--r4-pilot", action="store_true", help="stage candidate routes at ordinary thresholds")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    cases = p2.csv_choices(args.cases, CASE_VARIANTS)
    regimes = p2.csv_choices(args.regimes, REGIMES)
    library = args.candidate_library.resolve(strict=True)
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if chip != "Apple M4 Max":
        parser.error("controls currently target the local Apple M4 Max")
    source = p2.source_info(ROOT, library, "candidate")
    if "unavailable" in source:
        parser.error(source["unavailable"])
    manifests = [p1.MANIFEST, real.MANIFEST, ROOT / "bench/workloads/pandas-p2.json",
                 ROOT / "docs/adr/0008-pandas-p2-relational-pilot.md"]
    files = [Path(__file__), Path(p1.__file__), Path(real.__file__), Path(p2.__file__),
             ROOT / "bench/pandas_dropin/p2_ablation_summary.py", *manifests]
    hashes = {str(f.relative_to(ROOT)): p2.digest(f) for f in files}
    report = {"workload": "pandas-r4-controls", "complete": False, "chip": chip, "python": platform.python_version(),
              "system": platform.platform(), "versions": {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__},
              "requested": {"cases": cases, "regimes": regimes, "arms": ["stock", "candidate"]}, "repeat": args.repeat,
              "r4_pilot": args.r4_pilot, "source": {"candidate": source}, "runner_sha256": p2.digest(Path(__file__)),
              "manifest_sha256": p2.digest(manifests[2]), "source_hashes": hashes, "thresholds": THRESHOLDS,
              "method": "Independent persistent workers, one timed lane, balanced shuffled pairs. Miss clears adapter "
                        "residency, resident repeats ordinary inputs, idle waits >=3.5s before each arm/variant. "
                        "Exact stock output checked outside timer. Each P1 iteration sums its three dtype pipeline times. "
                        "Candidate/stock ratio; one-sided upper 95% paired percentile bootstrap, seed 20261106, "
                        "100000 draws. Nearest-rank p95. Screen-sized samples are descriptive.",
              "workers": {}, "trials": [], "summary": [], "over_budget": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    rng = random.Random(SEED)
    for case in cases:
        with workers(case, library, args.r4_pilot) as (procs, meta):
            report["workers"][case] = meta
            for regime in regimes:
                leading = ["candidate" if i % 2 else "stock" for i in range(args.repeat)]
                rng.shuffle(leading)
                times = {v: {"stock": [], "candidate": []} for v in CASE_VARIANTS[case]}
                for pair, first in enumerate(leading):
                    second = "candidate" if first == "stock" else "stock"
                    for variant in CASE_VARIANTS[case]:
                        proof = None
                        for arm in (first, second):
                            proc = procs[arm]
                            proc.stdin.write(json.dumps([variant, regime]) + "\n")
                            proc.stdin.flush()
                            line = proc.stdout.readline()
                            if not line:
                                raise RuntimeError(f"{case}/{variant}/{regime} {arm} worker exited")
                            row = json.loads(line)
                            identity = {"case": case, "variant": variant, "regime": regime, "pair": pair, "arm": arm}
                            if proof is not None and (row["result"], row["warnings"]) != proof:
                                raise ValueError(f"paired output mismatch: {identity}")
                            proof = row["result"], row["warnings"]
                            if not all(b["within_limit"] for b in row["memory_budgets"].values()):
                                report["over_budget"].append(identity)
                            times[variant][arm].append(row["elapsed_ms"])
                            report["trials"].append({**identity, **row})
                for variant, by_arm in times.items():
                    report["summary"].append({"case": case, "variant": variant, "regime": regime,
                                              **estimates(by_arm["stock"], by_arm["candidate"])})
                if len(times) > 1:
                    combined = {a: np.sum([v[a] for v in times.values()], axis=0) for a in ("stock", "candidate")}
                    report["summary"].append({"case": case, "variant": "all", "regime": regime,
                                              **estimates(combined["stock"], combined["candidate"])})
                save(args.out, report)
                print(f"{case} {regime}: {args.repeat} pairs per variant verified", flush=True)
    if p2.source_info(ROOT, library, "candidate") != source or any(p2.digest(ROOT / f) != h for f, h in hashes.items()):
        raise RuntimeError("benchmark source or candidate changed during the run")
    report["complete"] = True
    save(args.out, report)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        main()
