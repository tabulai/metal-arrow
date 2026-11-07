"""Materialized inner/semi/anti joins: one stock lazy query versus explicit native lookup.

The authoritative contract is left source order. Unordered stock inner joins are
separate diagnostics and never enter ordered speedup comparisons. Both first and
repeat timers include all lookup/import/filter/gather/result work; first use also
includes prepare_polars and lazy resolution of adapter.join.
"""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

from bench.polars_relational.baseline import environment, native_counters
from bench.pandas_dropin.p2 import process_memory


ROOT = Path(__file__).resolve().parents[2]
MODULE = "bench.polars_relational.join_modes"
HOWS = ("inner", "semi", "anti")
PRIMARY_SEED = 20270210
CONFIRMATION_SEED = 20270211
SCHEDULE_SEED = 20270212


def specifications(smoke=False):
    sizes = ["smoke"] if smoke else ["1M", "16M"]
    cases = []
    for regime, seed in [("primary", PRIMARY_SEED), ("confirmation", CONFIRMATION_SEED)]:
        cases += [{"id": f"{regime}-{size.lower()}-50", "regime": regime,
                   "size": size, "match_percent": 50, "seed": seed} for size in sizes]
    cases += [{"id": f"match-{rate}", "regime": "control", "size": sizes[0],
               "match_percent": rate, "seed": PRIMARY_SEED} for rate in (10, 90)]
    return cases


def stock_plan(left, right, how, *, unordered=False, supports_order=None):
    import polars as pl
    options = {"on": "id", "how": how}
    if supports_order is None:
        supports_order = "maintain_order" in inspect.signature(pl.LazyFrame.join).parameters
    if how == "inner" and not unordered and not supports_order:
        # Old Polars has no public left-order switch for INNER. The ordinal,
        # sort and drop are part of the requested query and remain timed.
        return (left.lazy().with_row_index("_join_source_ordinal")
                .join(right.lazy(), **options).sort("_join_source_ordinal")
                .drop("_join_source_ordinal")), "ordinal_sort_drop"
    if not unordered and supports_order:
        options["maintain_order"] = "left"
    return left.lazy().join(right.lazy(), **options), (
        "unspecified_order_diagnostic" if unordered else
        "maintain_order_left" if "maintain_order" in options else "stock_semi_anti_left_order")


def stock_query(left, right, how, *, unordered=False, supports_order=None):
    plan, policy = stock_plan(left, right, how, unordered=unordered, supports_order=supports_order)
    return plan.collect(), policy


def _fixture(case):
    from bench.polars_relational.join_modes_fixture import make_fixture
    return make_fixture(case["size"], case["match_percent"], case["seed"])


def oracle_worker(case):
    from bench.polars_relational.join_modes_fixture import oracle, verify
    fixture = _fixture(case)
    expected = oracle(fixture)
    policies, plans = {}, {}
    for how in HOWS:
        plan, policies[how] = stock_plan(fixture.left, fixture.right, how)
        plans[how] = plan.explain(optimized=True)
        result = plan.collect()
        verify(result, expected["outputs"][how])
    return {"case": case, "oracle": expected, "stock_order_policy": policies, "stock_optimized_plan": plans}


def worker(job):
    from bench.polars_relational.join_modes_fixture import frame_digest, verify
    fixture = _fixture(job["case"])
    import polars as pl
    supports_order = "maintain_order" in inspect.signature(pl.LazyFrame.join).parameters
    if "metal_arrow" in sys.modules:
        raise AssertionError("adapter/context was imported before the first timer")
    engine, how = job["engine"], job["how"]
    expected = job["oracle"]["outputs"][how]
    samples = []
    previous_counters = {}
    adapter = context = None
    for regime in ("first", "repeat"):
        start = perf_counter_ns()
        initialized = start
        if engine in ("cpu", "gpu"):
            if adapter is None:
                from metal_arrow import prepare_polars
                adapter, context = prepare_polars()
                initialized = perf_counter_ns()
                if not context.metal:
                    raise AssertionError("native comparison requires the shared Metal-capable context")
            result = adapter.join(fixture.left, fixture.right, on="id", how=how, execution=engine)
            order_policy = "adapter_left_order"
        else:
            result, order_policy = stock_query(fixture.left, fixture.right, how,
                                               unordered=engine == "stock_unordered",
                                               supports_order=supports_order)
        stop = perf_counter_ns()
        counters = native_counters() if context is not None else {}
        delta = {k: v - previous_counters.get(k, 0) for k, v in counters.items()}
        previous_counters = counters
        if context is not None:
            if bool(delta["gpu_dispatches"]) != (engine == "gpu"):
                raise AssertionError("execution counters disagree with requested route")
            if not (delta["native_allocations"] or delta["cached_reuses"]):
                raise AssertionError("native lookup did not allocate or reuse native storage")
        memory = process_memory()
        result_bytes = result.estimated_size()
        # Unordered stock is validated only after the clock by restoring its
        # known source ordinal. Its timing is not an authoritative comparator.
        checked = result.sort("row_id") if engine == "stock_unordered" else result
        digest = verify(checked, expected)
        samples.append({"regime": regime, "total_ms": (stop - start) / 1e6,
                        "startup_api_ms": (initialized - start) / 1e6,
                        "bounds_ns": {"start": start, "initialized": initialized, "stop": stop},
                        "native_counters": delta, "order_policy": order_policy,
                        "output": digest, "output_estimated_bytes": result_bytes, "memory": memory})
        del checked, result
    actual_inputs = {"left": frame_digest(fixture.left), "right": frame_digest(fixture.right)}
    if actual_inputs != job["oracle"]["inputs"]:
        raise AssertionError("worker inputs differ from the frozen oracle bank")
    if context is None and "metal_arrow" in sys.modules:
        raise AssertionError("stock worker unexpectedly imported the native adapter")
    return {"measurements": samples, "verified_input_hashes": actual_inputs,
            "native_library": str(context.lib._name) if context is not None else None}


def diagnostic_worker(job):
    """Separate warm replay; wrapper overhead never enters primary measurements."""
    from unittest.mock import patch
    from bench.polars_relational.join_modes_fixture import verify
    from metal_arrow import prepare_polars
    adapter, context = prepare_polars()
    import metal_arrow._polars_join as joins
    import polars as pl
    fixture = _fixture(job["case"])
    first = adapter.join(fixture.left, fixture.right, "id", how=job["how"], execution="gpu")
    verify(first, job["oracle"]["outputs"][job["how"]])
    del first
    timings = {"lookup_import_export_ms": 0.0, "host_filter_ms": 0.0,
               "host_gather_ms": 0.0, "host_hstack_ms": 0.0}
    counts = dict.fromkeys(timings, 0)
    def wrapped(fn, key):
        def call(*args, **kwargs):
            start = perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                timings[key] += (perf_counter_ns() - start) / 1e6
                counts[key] += 1
        return call
    before = native_counters()
    with patch.object(joins, "_lookup", wrapped(joins._lookup, "lookup_import_export_ms")), \
         patch.object(pl.DataFrame, "filter", wrapped(pl.DataFrame.filter, "host_filter_ms")), \
         patch.object(pl.Series, "gather", wrapped(pl.Series.gather, "host_gather_ms")), \
         patch.object(pl.DataFrame, "hstack", wrapped(pl.DataFrame.hstack, "host_hstack_ms")):
        start = perf_counter_ns()
        result = adapter.join(fixture.left, fixture.right, "id", how=job["how"], execution="gpu")
        end = perf_counter_ns()
    after = native_counters()
    return {"total_instrumented_ms": (end - start) / 1e6, "host_spans_ms": timings,
            "host_call_counts": counts, "native_counters": {k: after[k] - before[k] for k in after},
            "output": verify(result, job["oracle"]["outputs"][job["how"]]),
            "note": "Separate warm replay. GPU executes lookup; Polars filters/gathers/assembles output on the host. Nested host spans are not additive native-device intervals."}


def preflight(job):
    import polars as pl
    from metal_arrow import prepare_polars
    adapter, context = prepare_polars()
    if not context.metal:
        raise AssertionError("shared library must create a Metal-capable context")
    left = pl.DataFrame({"id": [1, 3, 1]})
    right = pl.DataFrame({"id": [1, 2]})
    for how in HOWS:
        result = adapter.join(left, right, "id", how=how, execution=job["engine"])
        if result["id"].to_list() != ([3] if how == "anti" else [1, 1]):
            raise AssertionError("join preflight mismatch")
    return {"version": pl.__version__, "library": str(context.lib._name), "engine": job["engine"]}


def child(python, env, action, job=None):
    proc = subprocess.run([python, "-B", "-m", MODULE, action], cwd=ROOT, env=env,
                          input=json.dumps(job), text=True, capture_output=True, timeout=180)
    if proc.returncode:
        raise RuntimeError(f"{action} failed for {job and job.get('engine', '')}:\n{proc.stderr}")
    return json.loads(proc.stdout)


def _write(path, value):
    payload = (json.dumps(value, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, mtime=0) if path.suffix == ".gz" else payload)


def _read(path):
    payload = path.read_bytes()
    return json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)


def sources():
    paths = [ROOT / "bench/polars_relational/join_modes.py",
             ROOT / "bench/polars_relational/join_modes_fixture.py",
             ROOT / "bench/polars_relational/baseline.py", ROOT / "bench/pandas_dropin/p2.py"]
    paths += list((ROOT / "python/metal_arrow").glob("*.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def summarize(samples):
    result = {}
    for case_id, version, how in sorted({(s["case"], s["version"], s["how"]) for s in samples}):
        rows = [s for s in samples if (s["case"], s["version"], s["how"]) == (case_id, version, how)]
        entry = {}
        for regime in ("first", "repeat"):
            arms = {engine: sorted([s for s in rows if s["engine"] == engine], key=lambda s: s["block"])
                    for engine in sorted({s["engine"] for s in rows})}
            values = {engine: [next(m["total_ms"] for m in s["measurements"] if m["regime"] == regime)
                               for s in arm] for engine, arm in arms.items()}
            comparisons = {}
            for engine in ("cpu", "gpu"):
                if engine not in values:
                    continue
                stock = values["stock"][:len(values[engine])]
                differences = [a - b for a, b in zip(values[engine], stock, strict=True)]
                comparisons[engine] = {"matched_blocks": len(stock), "wins_stock": sum(d < 0 for d in differences),
                                       "paired_difference_median_ms": median(differences),
                                       "matched_median_speedup": median(stock) / median(values[engine])}
            entry[regime] = {"median_ms": {k: median(v) for k, v in values.items()},
                             "samples_per_arm": {k: len(v) for k, v in values.items()},
                             "ordered_comparisons": comparisons}
        result[f"{case_id}/{version}/{how}"] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("environment", "oracle", "worker", "diagnostic", "preflight"):
        parser.add_argument("--" + flag, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--python", action="append")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--freeze-oracles", type=Path)
    parser.add_argument("--oracle-bank", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--primary-blocks", type=int, default=10)
    parser.add_argument("--confirmation-blocks", type=int, default=5)
    parser.add_argument("--diagnostic-blocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SCHEDULE_SEED)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for flag, function in [("environment", lambda _: environment()), ("oracle", oracle_worker),
                           ("worker", worker), ("diagnostic", diagnostic_worker), ("preflight", preflight)]:
        if getattr(args, flag):
            print(json.dumps(function(json.load(sys.stdin))))
            return
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POLARS_", "MA_")) and k != "PYTHONPATH"}
    env.update(POLARS_MAX_THREADS=str(args.threads), PYTHONNOUSERSITE="1", PYTHONPATH=str(ROOT / "python"))
    pythons = args.python or [sys.executable]
    runtimes, versions = {}, {}
    for python in pythons:
        python = os.path.abspath(python)
        info = child(python, env, "--environment")
        if info["polars"] in runtimes or info["threads"] != args.threads:
            raise ValueError("duplicate wheel or incorrect Polars thread count")
        runtimes[info["polars"]], versions[info["polars"]] = python, info
    cases = specifications(args.smoke)
    if args.freeze_oracles:
        if args.freeze_oracles.exists():
            raise FileExistsError(args.freeze_oracles)
        records = {}
        for case in cases:
            by_version = {version: child(python, env, "--oracle", case) for version, python in runtimes.items()}
            values = list(by_version.values())
            if any(v["oracle"] != values[0]["oracle"] for v in values[1:]):
                raise AssertionError("independent oracle or stock output differs across wheels")
            records[case["id"]] = {"case": case, "oracle": values[0]["oracle"],
                                    "stock_order_policy": {k: v["stock_order_policy"] for k, v in by_version.items()},
                                    "stock_optimized_plan": {k: v["stock_optimized_plan"] for k, v in by_version.items()}}
            print(f"Frozen {case['id']} on {list(runtimes)}", file=sys.stderr, flush=True)
        _write(args.freeze_oracles, {"schema_version": 1, "versions": versions, "cases": records,
                                     "source_sha256": sources(), "utc": datetime.now(timezone.utc).isoformat()})
        return
    if not (args.oracle_bank and args.library and args.out):
        parser.error("measurement needs --oracle-bank, --library and --out")
    if args.out.exists():
        raise FileExistsError(args.out)
    bank = _read(args.oracle_bank)
    if bank["versions"] != versions or list(bank["cases"]) != [c["id"] for c in cases]:
        raise AssertionError("oracle bank versions/cases do not match")
    for name in ("bench/polars_relational/join_modes.py", "bench/polars_relational/join_modes_fixture.py"):
        if bank["source_sha256"][name] != sources()[name]:
            raise AssertionError("oracle producer changed after freezing")
    env["MA_LIBRARY"] = str(args.library.resolve(strict=True))
    for python in runtimes.values():
        subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                        str(ROOT / "python/metal_arrow")], env=env, check=True)
    preflights = [child(python, env, "--preflight", {"engine": engine})
                  for python in runtimes.values() for engine in ("cpu", "gpu")]
    before = sources()
    library_hash = hashlib.sha256(args.library.read_bytes()).hexdigest()
    report = {"schema_version": 1, "versions": versions, "cases": bank["cases"], "source_sha256": before,
              "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "library": str(args.library.resolve()), "library_sha256": library_hash,
              "oracle_bank_sha256": hashlib.sha256(args.oracle_bank.read_bytes()).hexdigest(),
              "preflights": preflights, "schedule_seed": args.seed, "threads": args.threads,
              "primary_blocks": args.primary_blocks, "confirmation_blocks": args.confirmation_blocks,
              "diagnostic_blocks": args.diagnostic_blocks, "platform": platform.platform(),
              "utc_start": datetime.now(timezone.utc).isoformat(), "samples": [], "diagnostics": [],
              "timing_scope": "Existing ordinary frames/dependencies; first timer includes public prepare_polars and lazy join import. Repeat releases its verified first output, reuses source frames and reimports/reindexes. Native CPU uses the same Metal-capable context with execution='cpu'. Unordered stock INNER is not an ordered comparator."}
    receipt = args.library.with_name("build-receipt.json")
    if receipt.is_file():
        report["library_origin_receipt"] = {"sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
                                            "data": json.loads(receipt.read_text())}
    archive = args.library.with_name("metal_arrow_pipelines.metalarc")
    if archive.is_file():
        report["pipeline_archive"] = {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                                      "size_bytes": archive.stat().st_size}
    rng = random.Random(args.seed)
    for block in range(1, max(args.primary_blocks, args.confirmation_blocks, args.diagnostic_blocks) + 1):
        jobs = []
        for case in cases:
            limit = {"primary": args.primary_blocks, "confirmation": args.confirmation_blocks,
                     "control": args.diagnostic_blocks}[case["regime"]]
            if block <= limit:
                jobs += [(case, version, how, engine) for version, how, engine in
                         itertools.product(runtimes, HOWS, ("stock", "gpu"))]
            if case["regime"] == "primary" and block <= args.diagnostic_blocks:
                jobs += [(case, version, how, "cpu") for version, how in itertools.product(runtimes, HOWS)]
                jobs += [(case, version, "inner", "stock_unordered") for version in runtimes]
        rng.shuffle(jobs)
        for case, version, how, engine in jobs:
            job = {"case": case, "how": how, "engine": engine, "oracle": bank["cases"][case["id"]]["oracle"]}
            result = child(runtimes[version], env, "--worker", job)
            report["samples"].append({"block": block, "case": case["id"], "version": version,
                                       "how": how, "engine": engine, **result})
        print(f"Verified block {block}; {len(report['samples'])} fresh processes", file=sys.stderr, flush=True)
    for case in cases:
        if case["regime"] != "primary":
            continue
        for version, how in itertools.product(runtimes, HOWS):
            job = {"case": case, "how": how, "oracle": bank["cases"][case["id"]]["oracle"]}
            report["diagnostics"].append({"case": case["id"], "version": version, "how": how,
                                          **child(runtimes[version], env, "--diagnostic", job)})
    if sources() != before or hashlib.sha256(args.library.read_bytes()).hexdigest() != library_hash:
        raise AssertionError("measured sources or library changed")
    report["summary"] = summarize(report["samples"])
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    _write(args.out, report)


if __name__ == "__main__":
    main()
