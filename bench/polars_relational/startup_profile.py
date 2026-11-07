"""Diagnose cold adapter startup and dimension preparation in fresh processes.

These instrumented phase timings are diagnostic. Use prepared_dimension.py for
unmodified, end-to-end comparison timings. Inputs are generated before timing;
oracle computation and result validation happen in separate processes or after
all measured work. Every sample starts with an unimported adapter and library.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

from bench.polars_relational.baseline import MANIFEST, ROOT, native_counters, source_hashes
from bench.polars_relational.prepared_dimension import (
    bootstrap_provenance, bootstrap_sources, check_bootstrap_receipt, child, provenance,
    check_context_prepare_receipt, context_prepare_sources,
)

MODULE = "bench.polars_relational.startup_profile"


def profile(job):
    with ExitStack() as bootstrap_scopes:
        return _profile(job, bootstrap_scopes)


def _profile(job, bootstrap_scopes):
    from bench.polars_relational import fixture

    facts, dim = fixture.make_fact_sequence(job["size"], job["batches"], job["fact_seed"])
    if "metal_arrow" in sys.modules:
        raise RuntimeError("profiling requires a fresh adapter")
    bootstrap_receipt = None
    context_prepare_receipt = None
    startup_api_calls = []
    startup_api_boundaries = None
    calls, column_samples, queries, results = [], [], [], []
    phase = "context"
    probe_depth = 0
    context = None
    profiler_setup_ms = 0.0
    profiler_setup_intervals = []

    def measured(name, function, *, counters=False):
        def call(*args, **kwargs):
            before = native_counters() if counters else None
            begin = perf_counter_ns()
            result = function(*args, **kwargs)
            end = perf_counter_ns()
            record = {"name": name, "phase": phase, "probe": bool(probe_depth),
                      "start_ns": begin, "end_ns": end, "ms": (end - begin) / 1e6}
            if counters:
                after = native_counters()
                record["native_counters"] = {k: after[k] - before[k] for k in after}
            calls.append(record)
            return result
        return call

    with ExitStack() as patches:
        def install_native(context_module, ffi_module):
            nonlocal profiler_setup_ms, probe_depth
            setup_start = perf_counter_ns()
            Context = context_module.Context
            original_load = ffi_module.load
            loader_owner = ffi_module if hasattr(ffi_module, "_Library") else ffi_module.c
            loader_name = "_Library" if hasattr(ffi_module, "_Library") else "CDLL"
            original_cdll = getattr(loader_owner, loader_name)

            def load(*args, **kwargs):
                lib = original_load(*args, **kwargs)
                for name in ("ma_context_create", "ma_buffer_zeros", "ma_prepare_dimension_i64"):
                    if hasattr(lib, name):
                        patches.enter_context(patch.object(lib, name, measured(
                            name, getattr(lib, name), counters=name == "ma_prepare_dimension_i64")))
                return lib

            if hasattr(Context, "_metal_allocates"):
                original_probe = Context._metal_allocates
                def probe(*args, **kwargs):
                    nonlocal probe_depth
                    probe_depth += 1
                    try:
                        return measured("metal_allocation_probe", original_probe)(*args, **kwargs)
                    finally:
                        probe_depth -= 1
                patches.enter_context(patch.object(Context, "_metal_allocates", probe))
            patches.enter_context(patch.object(loader_owner, loader_name, measured("cdll_load", original_cdll)))
            patches.enter_context(patch.object(ffi_module, "load", measured("ffi_load", load)))
            setup_end = perf_counter_ns()
            profiler_setup_ms += (setup_end - setup_start) / 1e6
            profiler_setup_intervals.append({"start_ns": setup_start, "end_ns": setup_end})

        start = perf_counter_ns()
        if job.get("prepare_polars"):
            if job.get("context_prepare") or job.get("bootstrap_library"):
                raise ValueError("public startup API excludes other startup experiments")
            import metal_arrow
            root_imported = perf_counter_ns()
            from metal_arrow import prepare_polars, _startup
            api_resolved = perf_counter_ns()
            setup_start = perf_counter_ns()
            def startup_call(name, function):
                def call(*args, **kwargs):
                    begin = perf_counter_ns()
                    result = function(*args, **kwargs)
                    end = perf_counter_ns()
                    record = {"name": name, "start_ns": begin, "end_ns": end,
                              "ms": (end - begin) / 1e6}
                    if name in ("_begin_probe", "_wait_probe"):
                        record["status"] = result
                    if name == "_begin_probe":
                        record["token_owned"] = bool(args[2].value)
                    if name == "_release_probe":
                        record["token_released"] = not bool(args[1].value)
                    if name == "_load_library":
                        record["native_api_available"] = result[1]
                    if name == "_shared_context":
                        record["metal_ready"] = args[1]
                    startup_api_calls.append(record)
                    return result
                return call
            helper_names = ["_load_library", "_begin_probe", "_import_adapter", "_wait_probe",
                            "_release_probe", "_shared_context"]
            if hasattr(_startup, "_prepare_library"):
                helper_names.append("_prepare_library")
            for name in helper_names:
                patches.enter_context(patch.object(_startup, name, startup_call(name, getattr(_startup, name))))
            setup_end = perf_counter_ns()
            profiler_setup_ms += (setup_end - setup_start) / 1e6
            profiler_setup_intervals.append({"start_ns": setup_start, "end_ns": setup_end})
            api_start = perf_counter_ns()
            adapter, context = prepare_polars()
            api_end = perf_counter_ns()
            startup_api_boundaries = {"root_import_start": start, "root_import_end": root_imported,
                                      "api_resolution_start": root_imported, "api_resolution_end": api_resolved,
                                      "api_call_start": api_start, "api_call_end": api_end}
        elif job.get("context_prepare"):
            if job.get("bootstrap_library"):
                raise ValueError("context preparation and bootstrap are mutually exclusive")
            from bench.polars_relational.context_prepare import initialize_polars
            adapter, context, context_prepare_receipt = initialize_polars(
                os.environ["MA_LIBRARY"], strategy=job["context_prepare"],
                before_normal_context=install_native)
        else:
            if job.get("bootstrap_library"):
                from bench.polars_relational.bootstrap import bootstrap_context
                bootstrap_receipt = bootstrap_scopes.enter_context(bootstrap_context(job["bootstrap_library"]))
            import metal_arrow.polars as adapter
            from metal_arrow import _context, _ffi
            imported = perf_counter_ns()
            install_native(_context, _ffi)
            context_start = perf_counter_ns()
            context = _context.get_context()
            bootstrap_scopes.close()
        initialized = perf_counter_ns()
        if not context.metal:
            raise AssertionError("expected a Metal context")
        if Path(adapter.__file__).resolve().parents[1] != Path(os.environ["PYTHONPATH"]):
            raise AssertionError("worker loaded the wrong adapter")

        if job.get("prepare_polars"):
            # Startup already owns/joins its native probe. Only dimension work is
            # instrumented here, after startup; this setup stays in the gap.
            native_prepare = context.lib.ma_prepare_dimension_i64
            patches.enter_context(patch.object(context.lib, "ma_prepare_dimension_i64",
                measured("ma_prepare_dimension_i64", native_prepare, counters=True)))
        from metal_arrow import _residency
        original_columns = adapter._star_columns
        # Column hooks are installed only after startup is complete; their setup
        # remains visible in the gap before dimension preparation.
        def columns(*args, **kwargs):
            source_columns = original_columns(*args, **kwargs)
            def timed_columns():
                for col in source_columns:
                    before = native_counters()
                    packed_before = _residency.stats.get("direct_snapshot_imports", 0)
                    begin = perf_counter_ns()
                    yield col
                    end = perf_counter_ns()
                    after = native_counters()
                    column_samples.append({"name": col.name, "phase": phase,
                        "start_ns": begin, "end_ns": end, "ms": (end - begin) / 1e6,
                        "direct_imports": _residency.stats.get("direct_snapshot_imports", 0) - packed_before,
                        "native_counters": {k: after[k] - before[k] for k in after}})
            return timed_columns()
        patches.enter_context(patch.object(adapter, "_star_columns", columns))
        phase = "dimension"
        before_dimension = native_counters()
        dimension_start = perf_counter_ns()
        handle = adapter.prepare_dimension(dim)
        prepared = perf_counter_ns()
        after_dimension = native_counters()
        dimension_columns = list(column_samples)
        if [s["name"] for s in dimension_columns] != ["customer_id", "region_id"]:
            raise AssertionError("expected two dimension snapshots")
        if (handle.copied_bytes != dim.height * 16 or
                sum(c["native_counters"]["input_copy_bytes"] for c in dimension_columns) != handle.copied_bytes):
            raise AssertionError("dimension snapshot receipt differs from fixture")
        with handle:
            for index, fact in enumerate(facts):
                phase = "first_query" if index == 0 else "later_query"
                column_samples.clear()
                before = native_counters()
                start_query = perf_counter_ns()
                frame = handle.fused_star_agg(fact)
                returned = perf_counter_ns()
                results.append(frame.sort("region_id", nulls_last=True))
                finished = perf_counter_ns()
                after = native_counters()
                if index == 0:
                    cold_finished = finished
                if [s["name"] for s in column_samples] != ["customer_id", "amount"]:
                    raise AssertionError("expected two fact snapshots")
                for col in column_samples:
                    source = fact[col["name"]]
                    chunks = [source] if col["direct_imports"] else source.get_chunks()
                    payload = sum(len(chunk) * 8 + ((len(chunk) + 7) // 8 if chunk.null_count() else 0) for chunk in chunks)
                    if col["native_counters"]["input_copy_bytes"] != payload:
                        raise AssertionError("fact snapshot boundaries missed a copy")
                import_ms = sum(s["ms"] for s in column_samples)
                queries.append({"columns": list(column_samples), "fact_import_ms": import_ms,
                    "start_ns": start_query, "returned_ns": returned, "end_ns": finished,
                    "other_fused_ms": (returned - start_query) / 1e6 - import_ms,
                    "sort_ms": (finished - returned) / 1e6, "total_query_ms": (finished - start_query) / 1e6,
                    "native_counters": {k: after[k] - before[k] for k in after}})

    fixture.assert_disjoint_facts(facts)
    for result, rows, query in zip(results, job["expected_rows"], queries, strict=True):
        oracle = fixture.Oracle({}, list(map(tuple, rows)), [], "")
        query["verified_star_sha256"] = oracle.verify("star", result)["output_sha256"]
    if startup_api_boundaries is not None:
        nested = {call["name"]: call for call in startup_api_calls}
        import_start, imported = (nested["_import_adapter"][key] for key in ("start_ns", "end_ns"))
        context_start, context_end = (nested["_shared_context"][key] for key in ("start_ns", "end_ns"))
    elif context_prepare_receipt is not None:
        check_context_prepare_receipt(context_prepare_receipt, start, initialized)
        nested = {call["name"]: call for call in context_prepare_receipt["calls"]}
        import_start, imported = (nested["adapter_import"][key] for key in ("start_ns", "end_ns"))
        context_start, context_end = (nested["ordinary_context"][key] for key in ("start_ns", "end_ns"))
    else:
        import_start, context_end = start, initialized
    adapter_import = (imported - import_start) / 1e6
    context_ms = (context_end - context_start) / 1e6
    startup_wall = (initialized - start) / 1e6
    dimension_ms = (prepared - dimension_start) / 1e6
    # Partition by complete, non-overlapping stages. Import/raw probe/context
    # spans may overlap or nest and must never be added as independent costs.
    phase_sum = startup_wall + dimension_ms + queries[0]["total_query_ms"]
    cold_wall = (cold_finished - start) / 1e6
    if bootstrap_receipt is not None:
        check_bootstrap_receipt(bootstrap_receipt)
    else:
        bootstrap_receipt = getattr(sys.modules.get("metal_arrow._bootstrap_probe"), "last_status", None)
    return {"adapter_import_ms": adapter_import, "context_ms": context_ms,
            "startup_ready_wall_ms": startup_wall,
            "dimension_ms": dimension_ms, "dimension_copy_bytes": handle.copied_bytes,
            "dimension_columns": dimension_columns,
            "dimension_native_counters": {k: after_dimension[k] - before_dimension[k] for k in after_dimension},
            "native_calls": calls, "queries": queries, "bootstrap_receipt": bootstrap_receipt,
            "context_prepare_receipt": context_prepare_receipt,
            "startup_api_calls": startup_api_calls, "startup_api_boundaries_ns": startup_api_boundaries,
            "cold_phase_partition": "startup_ready_wall+dimension+first_query",
            "cold_wall_ms": cold_wall, "cold_phase_sum_ms": phase_sum,
            "cold_instrumentation_gap_ms": cold_wall - phase_sum,
            "phase_boundaries_ns": {"startup_start": start, "startup_ready": initialized,
                "adapter_import_start": import_start, "adapter_import_end": imported,
                "context_start": context_start, "context_end": context_end,
                "dimension_start": dimension_start, "dimension_end": prepared,
                "first_query_start": queries[0]["start_ns"], "first_query_end": cold_finished},
            "profiler_setup_ms": profiler_setup_ms, "profiler_setup_intervals": profiler_setup_intervals}


def run(args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POLARS_", "MA_"))}
    env.update(POLARS_MAX_THREADS=str(args.threads), PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    builds = {name: (Path(tree).resolve(strict=True), Path(lib).resolve(strict=True)) for name, tree, lib in args.build}
    if len(builds) != len(args.build):
        raise ValueError("duplicate build name")
    preparations = {}
    for name, strategy in args.context_prepare or []:
        if name not in builds or name in preparations or strategy not in ("parallel", "sequential"):
            raise ValueError("context preparation must name a distinct build and valid strategy")
        preparations[name] = strategy
    startup_apis = set(args.prepare_polars or [])
    reference_workers = set(args.reference_worker or [])
    if not startup_apis <= builds.keys() or not reference_workers <= builds.keys():
        raise ValueError("startup API/reference worker must name configured builds")
    if startup_apis & preparations.keys():
        raise ValueError("public startup API cannot share a preparation build")
    bootstraps = {}
    for name, path in args.bootstrap_library or []:
        if name not in builds or name in bootstraps:
            raise ValueError("bootstrap must name one distinct configured build")
        bootstraps[name] = Path(path).resolve(strict=True)
    build_env = {name: {} for name in builds}
    for name, key, value in args.build_env or []:
        if name not in builds or key in ("PYTHONPATH", "MA_LIBRARY") or key.startswith("POLARS_"):
            raise ValueError("build environment must name a configured build and preserve its Python/library/thread selection")
        if key in build_env[name]:
            raise ValueError("duplicate build environment variable")
        build_env[name][key] = value
    pythons, versions = {}, {}
    for exe in args.python:
        python = os.path.abspath(exe)
        metadata = child(python, env, "--environment")
        version = metadata["polars"]
        if version in pythons or metadata["threads"] != args.threads:
            raise ValueError("duplicate Polars version or incorrect thread count")
        pythons[version], versions[version] = python, metadata
        for tree, _ in builds.values():
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(tree / "python/metal_arrow")], env=env, check=True)
        if bootstraps:
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(Path(__file__).with_name("bootstrap.py"))], env=env, check=True)
    if set(preparations) & set(bootstraps):
        raise ValueError("context preparation and bootstrap are mutually exclusive")
    if preparations:
        for python in pythons.values():
            for name in preparations:
                tree = builds[name][0] if name in reference_workers else ROOT
                subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                                str(tree / "bench/polars_relational")], env=env, check=True)
    trace_manifests = {}
    trace_manifest_hashes = {}
    for name, filename in args.trace_manifest or []:
        if name not in builds or name in trace_manifests:
            raise ValueError("trace manifest must name one distinct configured build")
        manifest_path = Path(filename).resolve(strict=True)
        data = manifest_path.read_bytes()
        manifest = json.loads(data)
        if manifest["library_sha256"] != hashlib.sha256(builds[name][1].read_bytes()).hexdigest():
            raise ValueError("trace manifest and library checksum differ")
        trace_manifests[name] = manifest
        trace_manifest_hashes[manifest_path] = hashlib.sha256(data).hexdigest()
    source = source_hashes(json.loads(MANIFEST.read_text()))
    for path in (Path(__file__), Path(__file__).with_name("prepared_dimension.py")):
        source[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if bootstraps:
        source.update(bootstrap_sources())
    if set(preparations) - reference_workers:
        source.update(context_prepare_sources())
    report = {"utc_start": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(), "threads": args.threads,
              "batches": args.batches, "blocks": args.blocks, "fact_seed": args.fact_seed, "schedule_seed": args.seed,
              "worker_timeout_seconds": args.worker_timeout,
              "build_environment": build_env,
              "notes": "Fresh-process instrumented diagnostics; fixture generation excluded; cold wall includes adapter import, context, dimension and first sorted query plus diagnostic instrumentation gaps. The phase sum partitions complete startup-ready wall, dimension and first query; it excludes gaps between those stages. Adapter/raw-probe/ordinary-context/join spans are nested diagnostics and cannot be added. Native-hook setup remains inside startup-ready wall and is separately reported. End-to-end startup_ms determines qualification, not this instrumented wall. Absolute monotonic boundaries include all startup and joins. CDLL is nested in ffi_load, allocation is nested in probe, native prepare is nested in dimension. Baseline OS/Metal caches are not evicted.",
              "versions": versions, "builds": {k: provenance(*v) for k, v in builds.items()},
              "source_sha256": source, "samples": []}
    reference_sources = {name: {str(path.relative_to(builds[name][0])): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted((builds[name][0] / "bench/polars_relational").glob("*.py"))}
                         for name in reference_workers}
    if reference_sources:
        report["reference_workers"] = {name: {"cwd": str(builds[name][0]), "source_sha256": sources}
                                       for name, sources in reference_sources.items()}
    if startup_apis:
        report["startup_api_builds"] = {name: "metal_arrow.prepare_polars" for name in startup_apis}
    if bootstraps:
        report["bootstrap_builds"] = {name: bootstrap_provenance(path) for name, path in bootstraps.items()}
    if preparations:
        report["context_prepare_builds"] = preparations
    if trace_manifests:
        report["native_trace_builds"] = trace_manifests
    oracle = {size: child(next(iter(pythons.values())), env, "--oracle",
                          {"size": size, "batches": args.batches, "fact_seed": args.fact_seed}) for size in args.sizes}
    report["oracle_star_sha256"] = {size: [record["output_sha256"]["star"] for record in bank]
                                    for size, bank in oracle.items()}
    rng = random.Random(args.seed)
    for block in range(1, args.blocks + 1):
        jobs = list(itertools.product(args.sizes, pythons, builds))
        rng.shuffle(jobs)
        for size, version, build in jobs:
            tree, lib = builds[build]
            job = {"size": size, "batches": args.batches, "fact_seed": args.fact_seed,
                   "expected_rows": [record["star_rows"] for record in oracle[size]]}
            if build in bootstraps:
                job["bootstrap_library"] = str(bootstraps[build])
            if build in preparations:
                job["context_prepare"] = preparations[build]
            if build in startup_apis:
                job["prepare_polars"] = True
            worker_root = tree if build in reference_workers else ROOT
            proc = subprocess.run([pythons[version], "-B", "-m", MODULE, "--worker"],
                                  env={**env, **build_env[build], "PYTHONPATH": str(tree / "python"), "MA_LIBRARY": str(lib)},
                                  cwd=worker_root, input=json.dumps(job), text=True, capture_output=True,
                                  timeout=args.worker_timeout)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            sample = {"block": block, "size": size, "version": version, "build": build, **json.loads(proc.stdout)}
            traces = [json.loads(line[len("PI_TRACE "):]) for line in proc.stderr.splitlines()
                      if line.startswith("PI_TRACE ")]
            if build in trace_manifests:
                if not traces or any(t["elapsed_ns"] < 0 for t in traces):
                    raise RuntimeError("instrumented worker did not produce valid native trace events")
                sample["native_trace"] = traces
            elif traces:
                raise RuntimeError("native trace build needs a source manifest")
            report["samples"].append(sample)
            calls = {c["name"]: c["ms"] for c in sample["native_calls"] if not c["probe"] or c["name"] == "metal_allocation_probe"}
            print(json.dumps({k: sample[k] for k in ("block", "size", "version", "build", "adapter_import_ms", "context_ms", "dimension_ms", "cold_phase_sum_ms")} | {"calls": calls, "first_query_ms": sample["queries"][0]["total_query_ms"]}), file=sys.stderr, flush=True)
    if {k: provenance(*v) for k, v in builds.items()} != report["builds"]:
        raise RuntimeError("adapter or native binary changed during profiling")
    if bootstraps and {name: bootstrap_provenance(path) for name, path in bootstraps.items()} != report["bootstrap_builds"]:
        raise RuntimeError("bootstrap companion or build receipt changed during profiling")
    for name, sources in reference_sources.items():
        for path, digest in sources.items():
            if hashlib.sha256((builds[name][0] / path).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"reference profiling worker changed: {name}/{path}")
    for path, digest in report["source_sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"profiling source changed during the run: {path}")
    for path, digest in trace_manifest_hashes.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("native trace manifest changed during profiling")
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, indent=2) + "\n").encode()
    args.out.write_bytes(gzip.compress(data, mtime=0) if args.out.suffix == ".gz" else data)


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(profile(json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, action="append")
    parser.add_argument("--build", required=True, nargs=3, action="append", metavar=("NAME", "TREE", "LIBRARY"))
    parser.add_argument("--bootstrap-library", nargs=2, action="append", metavar=("BUILD", "LIBRARY"),
                        help="explicit benchmark-only companion for one configured build")
    parser.add_argument("--context-prepare", nargs=2, action="append", metavar=("BUILD", "STRATEGY"),
                        help="explicit benchmark-only caller probe with parallel or sequential adapter import")
    parser.add_argument("--prepare-polars", action="append", metavar="BUILD",
                        help="profile the public prepare_polars API for the configured build")
    parser.add_argument("--reference-worker", action="append", metavar="BUILD",
                        help="execute the exact configured-tree profiling worker instead of the coordinator tree")
    parser.add_argument("--build-env", nargs=3, action="append", metavar=("BUILD", "VARIABLE", "VALUE"),
                        help="explicit per-build diagnostic environment, recorded in the output")
    parser.add_argument("--trace-manifest", nargs=2, action="append", metavar=("BUILD", "MANIFEST"),
                        help="archive the scratch native instrumentation provenance and its stderr events")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", choices=("1M", "16M", "smoke"), default=["1M", "16M"])
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--fact-seed", type=int, default=20261108)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--worker-timeout", type=float, default=120.0,
                        help="maximum seconds for each diagnostic worker process")
    args = parser.parse_args()
    if min(args.batches, args.blocks, args.threads) < 1:
        parser.error("batches, blocks and threads must be positive")
    if not 0 < args.worker_timeout < float("inf"):
        parser.error("worker timeout must be positive and finite")
    run(args)


if __name__ == "__main__":
    main()
