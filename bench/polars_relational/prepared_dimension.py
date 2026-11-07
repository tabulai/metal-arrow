"""Measure cumulative time for successive fresh fact frames sharing one dimension."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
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

from bench.polars_relational.baseline import MANIFEST, ROOT, environment, native_counters, source_hashes

MODULE = "bench.polars_relational.prepared_dimension"


def fact_bank(job):
    from bench.polars_relational import fixture

    facts, dim = fixture.make_fact_sequence(job["size"], job["batches"], job["fact_seed"])
    owners = [None] * len(facts)
    if job.get("fact_import") == "immutable":
        from bench.polars_relational.fact_inputs import freeze_fact

        for i, fact in enumerate(facts):
            facts[i], owners[i] = freeze_fact(fact)
    return facts, dim, owners


def fact_bytes(frame):
    """Logical Int64 values and nullable bitmaps, including each chunk's tail byte."""
    return sum(len(chunk) * 8 + ((len(chunk) + 7) // 8 if chunk.null_count() else 0)
               for name in ("customer_id", "amount") for chunk in frame[name].get_chunks())


def check_fact_receipts(mode, facts, dim, sample, counters):
    from metal_arrow import _residency

    # The legacy PR #11 comparison exercises the loaded adapter's default route.
    if mode == "prepared" and _residency.stats.get("direct_snapshot_imports", 0):
        mode = "direct_snapshot"
    dimension_bytes = dim.height * 16  # the fixture's two non-null Int64 columns
    payload_bytes = sum(map(fact_bytes, facts))
    if "eligible_fact_bytes" in sample and sum(sample["eligible_fact_bytes"]) != payload_bytes:
        raise AssertionError("immutable witnesses do not cover the complete fact inputs")
    expected_copy = dimension_bytes
    if mode == "zero_copy":
        counters["fact_zero_copy_bytes"] = _residency.stats["zero_copy_bytes"]
        if counters["fact_zero_copy_bytes"] != payload_bytes:
            raise AssertionError(f"unexpected zero-copy fact receipt: {counters}")
    elif mode in ("direct_snapshot", "pr14", "pr15", "pr16", "pr17", "pr18", "pr19", "pr20", "pr21", "pr22", "pr23", "pr24", "pr25"):
        counters["direct_snapshot_imports"] = _residency.stats["direct_snapshot_imports"]
        counters["fact_zero_copy_bytes"] = _residency.stats["zero_copy_bytes"]
        if counters["direct_snapshot_imports"] != 2 * len(facts) or counters["fact_zero_copy_bytes"] != 0:
            raise AssertionError(f"ordinary inputs must take the owned fact snapshot path: {counters}")
        # The packed snapshot has a single validity bitmap per nullable column.
        expected_copy += sum(len(fact) * 16 + (len(fact) + 7) // 8 for fact in facts)
    else:
        expected_copy += payload_bytes
    if sample["dimension_copy_bytes"] != dimension_bytes or counters["input_copy_bytes"] != expected_copy:
        raise AssertionError(f"unexpected copy receipt: {counters}")


def oracle_bank(job):
    from bench.polars_relational import fixture

    facts, dim, _ = fact_bank(job)
    fixture.assert_disjoint_facts(facts)
    bank = []
    for i, fact in enumerate(facts):
        oracle = fixture.build_oracle(job["size"], fact, dim, frozen=i == 0)
        bank.append({**oracle.summary(), "star_rows": oracle.star_rows})
    if len({r["input_sha256"]["fact"]["customer_id"] for r in bank}) != len(bank):
        raise AssertionError("fact sequences must have distinct inputs")
    return bank


def worker(job):
    from bench.polars_relational import fixture, queries

    facts, dim, owners = fact_bank(job)
    mode = job["mode"]
    fact_import = job.get("fact_import")
    if fact_import in ("immutable", "freeze"):
        from bench.polars_relational.fact_inputs import freeze_fact, immutable_fact_bytes
    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter imported before timed interval")
    results, marks, freeze_ms, frozen_sizes = [], [], [], []
    handle = None
    bootstrap_receipt = None
    context_prepare_receipt = None
    start = perf_counter_ns()
    if job.get("prepare_polars"):
        if mode != "direct_snapshot" or job.get("context_prepare") or job.get("bootstrap_library"):
            raise AssertionError("public startup API requires an explicit direct-snapshot candidate")
        from metal_arrow import prepare_polars
        adapter, context = prepare_polars()
        if not context.metal:
            raise AssertionError("expected a Metal context")
    elif job.get("context_prepare"):
        if mode != "direct_snapshot" or job.get("bootstrap_library"):
            raise AssertionError("context preparation requires an explicit direct-snapshot candidate")
        from bench.polars_relational.context_prepare import initialize_polars
        adapter, context, context_prepare_receipt = initialize_polars(
            os.environ["MA_LIBRARY"], strategy=job["context_prepare"])
        if not context.metal:
            raise AssertionError("expected a Metal context")
    elif job.get("bootstrap_library"):
        if mode != "direct_snapshot":
            raise AssertionError("bootstrap is restricted to the explicit direct-snapshot candidate")
        from bench.polars_relational.bootstrap import bootstrap_context
        with bootstrap_context(job["bootstrap_library"]) as bootstrap_receipt:
            import metal_arrow.polars as adapter
            from metal_arrow._context import get_context
            get_context()
    elif mode != "stock":
        import metal_arrow.polars as adapter
        from metal_arrow._context import get_context
        get_context()
    initialized = perf_counter_ns()
    if mode not in ("stock", "pr11"):
        handle = adapter.prepare_dimension(dim)
    ready = perf_counter_ns()
    for fact, owner in zip(facts, owners, strict=True):
        if mode == "stock":
            result = queries.run_stock(fact, dim, "star", "lazy")
        elif mode == "pr11":
            result = adapter.fused_star_agg(fact, dim).sort("region_id", nulls_last=True)
        elif mode == "zero_copy":
            if fact_import == "freeze":
                before_freeze = perf_counter_ns()
                fact, owner = freeze_fact(fact)
                freeze_ms.append((perf_counter_ns() - before_freeze) / 1e6)
                frozen_sizes.append(sum(map(len, owner)))
            result = handle.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owner).sort(
                "region_id", nulls_last=True)
            # Charge release of temporary staging owners to this call.
            del fact, owner
        else:
            result = handle.fused_star_agg(fact).sort("region_id", nulls_last=True)
        results.append(result)
        marks.append(perf_counter_ns())

    sample = {"startup_ms": (initialized - start) / 1e6, "prepare_ms": (ready - initialized) / 1e6,
              "cumulative_ms": [(end - start) / 1e6 for end in marks],
              "query_ms": [(end - begin) / 1e6 for begin, end in zip([ready, *marks[:-1]], marks)]}
    if job.get("prepare_polars"):
        sample["startup_api"] = "metal_arrow.prepare_polars"
        sample["startup_boundaries_ns"] = {"start": start, "initialized": initialized}
    if context_prepare_receipt is not None:
        check_context_prepare_receipt(context_prepare_receipt, start, initialized)
        sample["context_prepare_receipt"] = context_prepare_receipt
        sample["startup_boundaries_ns"] = {"start": start, "initialized": initialized}
    if bootstrap_receipt is not None:
        check_bootstrap_receipt(bootstrap_receipt)
        sample["bootstrap_receipt"] = bootstrap_receipt
        sample["startup_boundaries_ns"] = {"start": start, "initialized": initialized}
    if freeze_ms:
        sample.update(freeze_ms=freeze_ms, staged_owner_bytes=frozen_sizes)
    if fact_import == "immutable":
        sample["eligible_fact_bytes"] = [immutable_fact_bytes(fact, owner)
                                         for fact, owner in zip(facts, owners, strict=True)]
        sample["source_owner_bytes"] = [sum(map(len, owner)) for owner in owners]
    if handle is not None:
        sample["dimension_copy_bytes"] = handle.copied_bytes
        before_close = perf_counter_ns()
        handle.close()
        sample["close_ms"] = (perf_counter_ns() - before_close) / 1e6
    if mode == "stock":
        if "metal_arrow" in sys.modules:
            raise AssertionError("stock process loaded the adapter")
    else:
        if Path(adapter.__file__).resolve().parents[1] != Path(os.environ["PYTHONPATH"]):
            raise AssertionError("worker loaded the wrong adapter")
        counters = native_counters()
        n = len(facts)
        expected_dispatches = 2 * n if mode == "pr11" else n + 1
        if counters["gpu_dispatches"] != expected_dispatches:
            raise AssertionError(f"unexpected dispatch count: {counters}")
        if fact_import or mode == "prepared":
            check_fact_receipts(mode, facts, dim, sample, counters)
        elif job["size"] == "16M":  # PR #11 snapshots all four columns on every call.
            expected_bytes = 304_087_042 * n
            if counters["input_copy_bytes"] != expected_bytes:
                raise AssertionError(f"unexpected input copy: {counters}")
        sample["native_counters"] = counters

    fixture.assert_disjoint_facts(facts)
    verified = []
    for rows, frame in zip(job["expected_rows"], results, strict=True):
        oracle = fixture.Oracle({}, list(map(tuple, rows)), [], "")
        verified.append(oracle.verify("star", frame)["output_sha256"])
    sample["verified_star_sha256"] = verified
    return sample


def retained_memory(job):
    """Separate worker so allocation diagnostics never run between timed queries."""
    import ctypes as c
    from bench.polars_relational import fixture
    import metal_arrow.polars as adapter
    from metal_arrow import _ffi
    from metal_arrow._context import get_context

    fact, dim = fixture.make_frames(job["size"])
    ctx = get_context()

    def snapshot():
        info = _ffi.MemoryInfo(c.sizeof(_ffi.MemoryInfo), 1)
        ctx.check(ctx.lib.ma_context_memory_info(ctx.handle, c.byref(info)))
        return {name: getattr(info, name) for name in ("owned_bytes", "cached_bytes", "total_bytes", "peak_bytes")}

    samples = {"before": snapshot()}
    with adapter.prepare_dimension(dim) as handle:
        samples["prepared"] = snapshot()
        samples["prepare_counters"] = native_counters()
        result = handle.fused_star_agg(fact).sort("region_id", nulls_last=True)
        samples["query_counters"] = native_counters()
        del result
    samples["closed"] = snapshot()
    if samples["before"]["owned_bytes"] != samples["closed"]["owned_bytes"]:
        raise AssertionError("prepared dimension or result leaked live owned bytes")
    return samples


def child(python, env, action, job=None, *, cwd=ROOT):
    proc = subprocess.run([python, "-B", "-m", MODULE, action], cwd=cwd, env=env,
                          input=json.dumps(job), text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{python} {action} {job.get('mode', '') if job else ''} failed\n{proc.stderr}")
    return json.loads(proc.stdout)


def summarize(samples, batches, reference="pr11", candidate="prepared"):
    versions = sorted({r["version"] for r in samples})
    result = {}
    for version in versions:
        by_mode = {mode: sorted((s for s in samples if s["mode"] == mode and s["version"] == version),
                                key=lambda s: s["block"]) for mode in ("stock", reference, candidate)}
        prefixes = []
        for i in range(batches):
            times = {mode: [s["cumulative_ms"][i] for s in rows] for mode, rows in by_mode.items()}
            wins = {ref: sum(a < b for a, b in zip(times[candidate], times[ref], strict=True))
                    for ref in ("stock", reference)}
            prefixes.append({"queries": i + 1, "median_ms": {m: median(v) for m, v in times.items()},
                             f"{candidate}_wins": wins})
        break_even = {}
        for ref in ("stock", reference):
            faster = [p["median_ms"][candidate] < p["median_ms"][ref] for p in prefixes]
            break_even[ref] = next((i + 1 for i in range(batches) if all(faster[i:])), None)
        result[version] = {"prefixes": prefixes, "sustained_median_break_even": break_even}
    return result


def check_bootstrap_receipt(receipt):
    records = receipt["initializations"]
    if len(records) != 1:
        raise AssertionError("expected one bootstrap initialization")
    record = records[0]
    if not (record["started"] and record["begin_status"] == 0 and
            record["wait_status"] == 0 and record["released"]):
        raise AssertionError("bootstrap did not complete successfully")
    policy = record["policy"]
    if not (policy["status"] == 0 and policy["requested_qos"] == policy["actual_qos"] and
            policy["requested_relative"] == policy["actual_relative"]):
        raise AssertionError("bootstrap worker policy differs from the caller")


def check_context_prepare_receipt(receipt, start=None, end=None):
    if receipt["strategy"] not in ("parallel", "sequential"):
        raise AssertionError("unknown context preparation strategy")
    if not (receipt["joined"] and receipt["raw_success"] and
            receipt["worker_start_completed"] and not receipt["worker_start_ambiguous"] and
            receipt["probe_context_released"] and receipt["probe_buffer_released"] and
            receipt["probe_context_status"] == receipt["probe_buffer_status"] == 0 and
            receipt["creator_pid"] == receipt["worker_pid"] > 0 and
            receipt["caller_native_id"] > 0 and receipt["worker_native_id"] > 0 and
            receipt["caller_native_id"] != receipt["worker_native_id"] and
            receipt["caller_mask_restored"] and receipt["worker_mask_restored"]):
        raise AssertionError("caller probe or adapter worker did not complete successfully")
    if os.path.realpath(receipt["core_library"]) != os.path.realpath(os.environ["MA_LIBRARY"]):
        raise AssertionError("context preparation loaded a different core")
    names = [call["name"] for call in receipt["calls"]]
    for name in ("adapter_import", "core_load", "core_bind", "probe_create", "probe_allocate",
                 "probe_buffer_release", "probe_context_release", "worker_start", "import_go", "join", "ordinary_context"):
        if names.count(name) != 1:
            raise AssertionError(f"expected exactly one {name} interval")
    for call in receipt["calls"]:
        if not (call["start_ns"] <= call["end_ns"] and call["ms"] >= 0 and
                abs(call["ms"] - (call["end_ns"] - call["start_ns"]) / 1e6) < 1e-9):
            raise AssertionError("invalid context preparation interval")
        if start is not None and not start <= call["start_ns"] <= call["end_ns"] <= end:
            raise AssertionError("context preparation work escaped the startup timer")


def context_prepare_sources(tree=ROOT):
    path = tree / "bench/polars_relational/context_prepare.py"
    return {str(path.relative_to(tree)): hashlib.sha256(path.read_bytes()).hexdigest()}


def bootstrap_sources():
    paths = [ROOT / "bench/polars_relational/bootstrap.py"]
    directory = ROOT / "bench/polars_relational/bootstrap_native"
    paths.extend(p for p in directory.rglob("*")
                 if p.is_file() and (p.suffix in (".m", ".h", ".py") or p.name == "CMakeLists.txt"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def library_receipt(library):
    path = library.with_name("build-receipt.json")
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "text": data.decode(), "data": json.loads(data)}


def bootstrap_provenance(library):
    return {"library": str(library), "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "size_bytes": library.stat().st_size, "build_receipt": library_receipt(library)}


def provenance(tree, library):
    result = {"git_head": subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip(),
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "adapter_sha256": {str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((tree / "python/metal_arrow").glob("*.py"))}}
    archive = library.with_name("metal_arrow_pipelines.metalarc")
    if archive.is_file():
        payload = archive.read_bytes()
        result["pipeline_archive"] = {"file": archive.name, "size_bytes": len(payload),
                                      "sha256": hashlib.sha256(payload).hexdigest()}
    if library.with_name("build-receipt.json").is_file():
        result["library_origin_receipt"] = library_receipt(library)
    return result


def run(args):
    if min(args.blocks, args.batches, args.threads) < 1:
        raise ValueError("blocks, batches and threads must be positive")
    if args.bootstrap_library and args.fact_import != "direct":
        raise ValueError("bootstrap requires the direct-snapshot comparison")
    if args.context_prepare and (args.fact_import != "direct" or args.bootstrap_library):
        raise ValueError("context preparation requires direct snapshots and excludes bootstrap")
    if args.prepare_polars and (args.fact_import != "direct" or args.context_prepare or args.bootstrap_library):
        raise ValueError("public startup API requires direct snapshots and excludes other startup experiments")
    if (args.reference_context_prepare or args.reference_prepare_polars) and args.fact_import != "direct":
        raise ValueError("explicit reference startup requires direct snapshots")
    if args.reference_context_prepare and args.reference_prepare_polars:
        raise ValueError("reference startup mechanisms are mutually exclusive")
    bootstrap_library = args.bootstrap_library.resolve(strict=True) if args.bootstrap_library else None
    env = {k: v for k, v in os.environ.items() if not k.startswith(("POLARS_", "MA_"))}
    env.update(POLARS_MAX_THREADS=str(args.threads), PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    if args.fact_import == "direct":
        candidate, reference = "direct_snapshot", args.reference_label
    elif args.fact_import:
        candidate, reference = "zero_copy", "pr12"
    else:
        candidate, reference = "prepared", "pr11"
    roots = {candidate: ROOT, reference: args.reference_tree.resolve(strict=True)}
    libs = {candidate: args.library.resolve(strict=True), reference: args.reference_library.resolve(strict=True)}
    envs = {"stock": env, **{m: {**env, "PYTHONPATH": str(tree / "python"), "MA_LIBRARY": str(libs[m])}
                             for m, tree in roots.items()}}
    base = {"size": args.size, "batches": args.batches, "fact_seed": args.fact_seed}
    sources = source_hashes(json.loads(MANIFEST.read_text()))
    sources[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if bootstrap_library:
        sources.update(bootstrap_sources())
    if args.context_prepare:
        sources.update(context_prepare_sources())
    if args.fact_import:
        base["fact_import"] = args.fact_import
    if args.fact_import in ("immutable", "freeze"):
        fixture_file = Path(__file__).with_name("fact_inputs.py")
        sources[str(fixture_file.relative_to(ROOT))] = hashlib.sha256(fixture_file.read_bytes()).hexdigest()
    report = {**base, "blocks": args.blocks, "host": args.host, "platform": platform.platform(),
              "utc_start": datetime.now(timezone.utc).isoformat(), "schedule_seed": args.seed,
              "source_sha256": sources, "native_builds": {m: provenance(t, libs[m]) for m, t in roots.items()},
              "versions": {}, "samples": []}
    if bootstrap_library:
        report["bootstrap_builds"] = {candidate: bootstrap_provenance(bootstrap_library)}
    if args.context_prepare:
        report["context_prepare_builds"] = {candidate: args.context_prepare}
    if args.prepare_polars:
        report["startup_api_builds"] = {candidate: "metal_arrow.prepare_polars"}
    if args.reference_prepare_polars:
        report.setdefault("startup_api_builds", {})[reference] = "metal_arrow.prepare_polars"
    reference_worker_sources = {}
    if args.reference_context_prepare:
        report.setdefault("context_prepare_builds", {})[reference] = args.reference_context_prepare
    if args.reference_context_prepare or args.reference_prepare_polars:
        reference_worker_sources = {str(path.relative_to(roots[reference])): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in sorted((roots[reference] / "bench/polars_relational").glob("*.py"))}
        report["reference_worker"] = {"cwd": str(roots[reference]), "mode": "direct_snapshot",
                                      "source_sha256": reference_worker_sources}
    pythons = {}
    for exe in args.python:
        python = os.path.abspath(exe)
        info = child(python, env, "--environment")
        version = info["polars"]
        if version in pythons or info["threads"] != args.threads:
            raise ValueError("duplicate Polars version or incorrect thread count")
        pythons[version] = python
        report["versions"][version] = info
        for tree in roots.values():
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(tree / "python/metal_arrow")], env=env, check=True)
        if bootstrap_library:
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(Path(__file__).with_name("bootstrap.py"))], env=env, check=True)
        if args.context_prepare:
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(Path(__file__).with_name("context_prepare.py"))], env=env, check=True)
        if args.reference_context_prepare or args.reference_prepare_polars:
            subprocess.run([python, "-m", "compileall", "-q", "-f", "--invalidation-mode", "timestamp",
                            str(roots[reference] / "bench/polars_relational")], env=env, check=True)
        bank = child(python, env, "--oracle", base)
        if report.setdefault("oracle", bank) != bank:
            raise AssertionError("oracle or inputs differ between wheels")

    rng = random.Random(args.seed)
    rows = [r["star_rows"] for r in report["oracle"]]
    for block in range(1, args.blocks + 1):
        jobs = list(itertools.product(pythons, ("stock", reference, candidate)))
        rng.shuffle(jobs)
        for version, mode in jobs:
            job = {**base, "mode": mode, "expected_rows": rows}
            if mode == candidate and bootstrap_library:
                job["bootstrap_library"] = str(bootstrap_library)
            if mode == candidate and args.context_prepare:
                job["context_prepare"] = args.context_prepare
            worker_root = ROOT
            if mode == candidate and args.prepare_polars:
                job["prepare_polars"] = True
            if mode == reference and args.reference_context_prepare:
                # Run the frozen reference worker/helper, preserving its original
                # import path and clock; only the coordinator label changes.
                job.update(mode="direct_snapshot", context_prepare=args.reference_context_prepare)
                worker_root = roots[reference]
            if mode == reference and args.reference_prepare_polars:
                job.update(mode="direct_snapshot", prepare_polars=True)
                worker_root = roots[reference]
            sample = child(pythons[version], envs[mode], "--worker", job, cwd=worker_root)
            report["samples"].append({"block": block, "version": version, "mode": mode, **sample})
        print(f"Verified block {block}/{args.blocks}", file=sys.stderr, flush=True)
    report["summary"] = summarize(report["samples"], args.batches, reference, candidate)
    if not args.fact_import:
        report["retained_memory"] = {v: child(p, envs["prepared"], "--memory", base) for v, p in pythons.items()}
    if {m: provenance(t, libs[m]) for m, t in roots.items()} != report["native_builds"]:
        raise RuntimeError("adapter, native binary or pipeline archive changed during benchmarking")
    if bootstrap_library and bootstrap_provenance(bootstrap_library) != report["bootstrap_builds"][candidate]:
        raise RuntimeError("bootstrap companion or build receipt changed during benchmarking")
    for path, digest in reference_worker_sources.items():
        if hashlib.sha256((roots[reference] / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"reference worker changed during the run: {path}")
    for path, digest in sources.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"benchmark source changed during the run: {path}")
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    data = (json.dumps(report, indent=2) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(data, mtime=0) if args.out.suffix == ".gz" else data)


def main():
    actions = {"--environment": lambda _: environment(), "--oracle": oracle_bank,
               "--worker": worker, "--memory": retained_memory}
    if len(sys.argv) == 2 and sys.argv[1] in actions:
        print(json.dumps(actions[sys.argv[1]](json.load(sys.stdin))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="append", required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reference-tree", type=Path, required=True)
    parser.add_argument("--reference-library", type=Path, required=True)
    parser.add_argument("--bootstrap-library", type=Path,
                        help="explicit benchmark-only companion for the direct-snapshot candidate")
    parser.add_argument("--context-prepare", choices=("parallel", "sequential"),
                        help="explicit benchmark-only caller probe and adapter import candidate")
    parser.add_argument("--reference-context-prepare", choices=("parallel", "sequential"),
                        help="run the exact reference-tree worker and caller-probe prototype")
    parser.add_argument("--reference-prepare-polars", action="store_true",
                        help="run the exact reference-tree worker using its public prepare_polars API")
    parser.add_argument("--prepare-polars", action="store_true",
                        help="use the public prepare_polars startup API for the direct-snapshot candidate")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=("smoke", "1M", "16M", "64M"), default="16M")
    parser.add_argument("--fact-import", choices=("immutable", "freeze", "direct"),
                        help="direct compares ordinary mutable snapshots with the labeled reference and stock. "
                             "immutable and freeze compare strict fact zero-copy with PR #12 and stock.")
    parser.add_argument("--reference-label", choices=("pr13", "pr14", "pr15", "pr16", "pr17", "pr18", "pr19", "pr20", "pr21", "pr22", "pr23", "pr24", "pr25"), default="pr13",
                        help="reference build for the direct-snapshot comparison")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--fact-seed", type=int, default=20261108)
    parser.add_argument("--host", default=platform.node())
    run(parser.parse_args())


if __name__ == "__main__":
    main()
