"""Full semi/anti joins: stock, exact PR27 default fallback, and native membership.

All first native clocks precede prepare_polars import and lazy join resolution.
Both first and repeat calls include imports/indexing and full host materialization.
The reference worker imports its exact adapter tree via a separate PYTHONPATH;
its default route must pay for the failed unique lookup and stock fallback.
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
MODULE = "bench.polars_relational.duplicate_membership"
HOWS = ("semi", "anti")
PRIMARY_SEED = 20270220
CONFIRMATION_SEED = 20270221
SCHEDULE_SEED = 20270222
REFERENCE = "a8f5f543f05b390e569e8a317d31e1b1f9b7664e"


def specifications(smoke=False):
    sizes = ["smoke"] if smoke else ["1M", "16M"]
    cases = []
    def add(name, regime, size, factor=4, domain="dense", nulls=False, seed=PRIMARY_SEED):
        cases.append({"id": name, "regime": regime, "size": size,
                      "duplicate_factor": factor, "domain": domain,
                      "nulls_equal": nulls, "seed": seed})
    for regime, seed in [("primary", PRIMARY_SEED), ("confirmation", CONFIRMATION_SEED)]:
        for size in sizes:
            add(f"{regime}-{size.lower()}-d4", regime, size, seed=seed)
    for size in sizes:
        add(f"null-equal-{size.lower()}-d4", "control", size, nulls=True)
    for size in sizes:
        add(f"unique-{size.lower()}", "control", size, factor=1)
    add("dense-d16", "control", sizes[0], factor=16)
    add("sparse-d4", "control", sizes[0], domain="sparse")
    return cases


def stock_plan(left, right, how, nulls_equal, *, parameters=None):
    import polars as pl
    if parameters is None:
        parameters = inspect.signature(pl.LazyFrame.join).parameters
    options = {"on": "id", "how": how,
               "nulls_equal" if "nulls_equal" in parameters else "join_nulls": nulls_equal}
    if "maintain_order" in parameters:
        options["maintain_order"] = "left"
    return left.lazy().join(right.lazy(), **options), (
        "maintain_order_left" if "maintain_order" in options else "stock_semi_anti_left_order")


def fixture(case):
    from .duplicate_membership_fixture import make_fixture
    return make_fixture(case)


def oracle_worker(case):
    from .duplicate_membership_fixture import oracle, verify
    data = fixture(case)
    expected = oracle(data)
    policies, plans = {}, {}
    for how in HOWS:
        plan, policies[how] = stock_plan(data.left, data.right, how, case["nulls_equal"])
        plans[how] = plan.explain(optimized=True)
        verify(plan.collect(), expected["outputs"][how])
    return {"case": case, "oracle": expected, "stock_order_policy": policies, "stock_optimized_plan": plans}


def native_join(adapter, data, job):
    options = {"how": job["how"], "nulls_equal": job["case"]["nulls_equal"]}
    if job["engine"] == "cpu":
        options["execution"] = "cpu"
    # Omit execution for both public default routes, including exact PR27.
    return adapter.join(data.left, data.right, "id", **options)


def worker(job):
    from .duplicate_membership_fixture import frame_digest, verify
    import polars as pl
    data = fixture(job["case"])
    parameters = inspect.signature(pl.LazyFrame.join).parameters
    if "metal_arrow" in sys.modules:
        raise AssertionError("native import/context exists before the first timer")
    adapter = context = None
    previous = {}
    measurements = []
    for regime in ("first", "repeat"):
        start = perf_counter_ns()
        initialized = start
        if job["engine"] == "stock":
            plan, policy = stock_plan(data.left, data.right, job["how"], job["case"]["nulls_equal"],
                                      parameters=parameters)
            result = plan.collect()
        else:
            if adapter is None:
                from metal_arrow import prepare_polars
                adapter, context = prepare_polars()
                initialized = perf_counter_ns()
                if not context.metal:
                    raise AssertionError("native timing requires the Metal-capable context")
            result = native_join(adapter, data, job)
            policy = "adapter_left_order"
        stop = perf_counter_ns()
        counters = native_counters() if context is not None else {}
        delta = {k: v - previous.get(k, 0) for k, v in counters.items()}
        previous = counters
        if context is not None:
            if job["engine"] == "candidate" and not delta["gpu_dispatches"]:
                raise AssertionError("candidate default did not dispatch GPU membership")
            if job["engine"] == "cpu" and delta["gpu_dispatches"]:
                raise AssertionError("forced CPU query dispatched GPU kernels")
            if delta["input_copy_bytes"] <= 0:
                raise AssertionError("ordinary inputs were not imported afresh")
        memory = process_memory()
        result_bytes = result.estimated_size()
        output = verify(result, job["oracle"]["outputs"][job["how"]])
        measurements.append({"regime": regime, "total_ms": (stop-start)/1e6,
                             "startup_api_ms": (initialized-start)/1e6,
                             "bounds_ns": {"start": start, "initialized": initialized, "stop": stop},
                             "native_counters": delta, "order_policy": policy, "output": output,
                             "output_estimated_bytes": result_bytes, "memory": memory})
        del result
    inputs = {"left": frame_digest(data.left), "right": frame_digest(data.right)}
    if inputs != job["oracle"]["inputs"]:
        raise AssertionError("worker inputs differ from frozen independent bank")
    if context is None:
        if "metal_arrow" in sys.modules:
            raise AssertionError("stock imported the native adapter")
        origin = library = None
    else:
        origin = str(Path(adapter.__file__).resolve())
        library = str(Path(context.lib._name).resolve())
        if origin != str(Path(job["tree"]) / "python/metal_arrow/polars.py") or library != job["library"]:
            raise AssertionError("worker imported the wrong adapter tree or native library")
    return {"measurements": measurements, "verified_input_hashes": inputs,
            "adapter_origin": origin, "native_library": library}


def diagnostic_worker(job):
    """Warm host-call replay, separate from every authoritative timer."""
    from unittest.mock import patch
    from .duplicate_membership_fixture import verify
    from metal_arrow import prepare_polars
    import metal_arrow._polars_join as joins
    import polars as pl
    adapter, context = prepare_polars()
    data = fixture(job["case"])
    warm = native_join(adapter, data, job)
    verify(warm, job["oracle"]["outputs"][job["how"]])
    del warm
    native_name = "_lookup" if job["engine"] == "pr27" else "_membership"
    timings = {"native_import_operation_export_ms": 0.0, "stock_fallback_ms": 0.0, "host_filter_ms": 0.0}
    counts = dict.fromkeys(timings, 0)
    def wrap(fn, key):
        def call(*args, **kwargs):
            start = perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                timings[key] += (perf_counter_ns()-start)/1e6
                counts[key] += 1
        return call
    before = native_counters()
    with patch.object(joins, native_name, wrap(getattr(joins, native_name), "native_import_operation_export_ms")), \
         patch.object(joins, "_stock_join", wrap(joins._stock_join, "stock_fallback_ms")), \
         patch.object(pl.DataFrame, "filter", wrap(pl.DataFrame.filter, "host_filter_ms")):
        start = perf_counter_ns()
        result = native_join(adapter, data, job)
        stop = perf_counter_ns()
    after = native_counters()
    if counts["native_import_operation_export_ms"] != 1:
        raise AssertionError("native operation replay did not run once")
    if counts["stock_fallback_ms"] != (1 if job["engine"] == "pr27" else 0):
        raise AssertionError("reference/candidate fallback behavior differs from the declared path")
    if job["engine"] == "candidate" and counts["host_filter_ms"] != 1:
        raise AssertionError("candidate did not materialize with stable host filtering")
    return {"total_instrumented_ms": (stop-start)/1e6, "host_spans_ms": timings,
            "host_call_counts": counts, "native_counters": {k: after[k]-before[k] for k in after},
            "output": verify(result, job["oracle"]["outputs"][job["how"]]),
            "adapter_origin": str(Path(adapter.__file__).resolve()), "native_library": str(Path(context.lib._name).resolve()),
            "note": "Separate warm replay; host spans include native waits and are not native device timings."}


def preflight(job):
    import polars as pl
    from metal_arrow import prepare_polars
    adapter, context = prepare_polars()
    if not context.metal:
        raise AssertionError("preflight requires the Metal-capable context")
    left = pl.DataFrame({"id": [1, 3, None, 1]})
    right = pl.DataFrame({"id": [1, 1, 2, None, None]})
    for how, nulls in itertools.product(HOWS, (False, True)):
        options = {"how": how, "nulls_equal": nulls}
        if job["engine"] == "cpu":
            options["execution"] = "cpu"
        result = adapter.join(left, right, "id", **options)
        expected = ([3] if nulls else [3, None]) if how == "anti" else ([1, None, 1] if nulls else [1, 1])
        if result["id"].to_list() != expected:
            raise AssertionError("duplicate/null preflight output mismatch")
    return {"version": pl.__version__, "engine": job["engine"],
            "adapter_origin": str(Path(adapter.__file__).resolve()), "library": str(Path(context.lib._name).resolve())}


def child(python, env, action, job=None):
    proc = subprocess.run([python, "-B", "-m", MODULE, action], cwd=ROOT, env=env,
                          input=json.dumps(job), text=True, capture_output=True, timeout=180)
    if proc.returncode:
        raise RuntimeError(f"{action} failed for {job and job.get('engine', '')}:\n{proc.stderr}")
    return json.loads(proc.stdout)


def write(path, value):
    payload = (json.dumps(value, indent=2)+"\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, mtime=0) if path.suffix == ".gz" else payload)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_sources(tree):
    return {str(p.relative_to(tree)): sha(p) for p in sorted((tree/"python/metal_arrow").glob("*.py"))}


def harness_sources():
    files = ["bench/polars_relational/duplicate_membership.py", "bench/polars_relational/duplicate_membership_fixture.py",
             "bench/polars_relational/join_modes_fixture.py", "bench/polars_relational/baseline.py", "bench/pandas_dropin/p2.py"]
    return {name: sha(ROOT/name) for name in files}


def summarize(samples):
    result = {}
    for case, version, how in sorted({(s["case"],s["version"],s["how"]) for s in samples}):
        rows = [s for s in samples if (s["case"],s["version"],s["how"]) == (case,version,how)]
        entry = {}
        for phase in ("first","repeat"):
            arms = {engine: sorted((s for s in rows if s["engine"]==engine),key=lambda s:s["block"])
                    for engine in sorted({s["engine"] for s in rows})}
            values = {e:[next(m["total_ms"] for m in s["measurements"] if m["regime"]==phase) for s in arm]
                      for e,arm in arms.items()}
            comparisons = {}
            for engine, reference in [("candidate","stock"),("candidate","pr27"),("cpu","stock"),("cpu","pr27"),("cpu","candidate")]:
                if engine not in values:
                    continue
                other = values[reference][:len(values[engine])]
                differences = [a-b for a,b in zip(values[engine],other,strict=True)]
                comparisons[f"{engine}_vs_{reference}"] = {"matched_blocks":len(other),"wins":sum(d<0 for d in differences),
                    "paired_difference_median_ms":median(differences),"matched_median_speedup":median(other)/median(values[engine])}
            entry[phase] = {"median_ms":{e:median(v) for e,v in values.items()},
                            "samples_per_arm":{e:len(v) for e,v in values.items()},"comparisons":comparisons}
        result[f"{case}/{version}/{how}"] = entry
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("environment","oracle","worker","diagnostic","preflight"):
        p.add_argument("--"+name,action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--python",action="append")
    for name in ("library","reference-library","reference-tree","freeze-oracles","oracle-bank","out"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--primary-blocks",type=int,default=8)
    p.add_argument("--confirmation-blocks",type=int,default=4)
    p.add_argument("--diagnostic-blocks",type=int,default=3)
    p.add_argument("--seed",type=int,default=SCHEDULE_SEED)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    for name, fn in [("environment",lambda _:environment()),("oracle",oracle_worker),("worker",worker),
                     ("diagnostic",diagnostic_worker),("preflight",preflight)]:
        if getattr(args,name):
            print(json.dumps(fn(json.load(sys.stdin))))
            return
    env = {k:v for k,v in os.environ.items() if not k.startswith(("MA_","POLARS_")) and k!="PYTHONPATH"}
    env.update(POLARS_MAX_THREADS=str(args.threads),PYTHONNOUSERSITE="1")
    runtimes, versions = {}, {}
    for python in args.python or [sys.executable]:
        python = os.path.abspath(python)
        info = child(python,env,"--environment")
        if info["polars"] in runtimes or info["threads"] != args.threads:
            raise AssertionError("duplicate wheel or incorrect thread count")
        runtimes[info["polars"]],versions[info["polars"]] = python,info
    cases = specifications(args.smoke)
    if args.freeze_oracles:
        if args.freeze_oracles.exists():
            raise FileExistsError(args.freeze_oracles)
        records = {}
        for case in cases:
            by_version = {v:child(python,env,"--oracle",case) for v,python in runtimes.items()}
            first = next(iter(by_version.values()))
            if any(x["oracle"] != first["oracle"] for x in by_version.values()):
                raise AssertionError("oracle/stock mismatch between versions")
            records[case["id"]] = {"case":case,"oracle":first["oracle"],
                                  "stock_order_policy":{v:x["stock_order_policy"] for v,x in by_version.items()},
                                  "stock_optimized_plan":{v:x["stock_optimized_plan"] for v,x in by_version.items()}}
            print(f"Frozen {case['id']} on {list(runtimes)}",file=sys.stderr,flush=True)
        write(args.freeze_oracles,{"schema_version":1,"versions":versions,"cases":records,
                                   "harness_sha256":harness_sources(),"utc":datetime.now(timezone.utc).isoformat()})
        return
    if not all([args.library,args.reference_library,args.reference_tree,args.oracle_bank,args.out]):
        p.error("measurement requires both libraries, exact reference tree, oracle bank and output")
    if args.out.exists():
        raise FileExistsError(args.out)
    reference_tree = args.reference_tree.resolve(strict=True)
    if subprocess.check_output(["git","-C",str(reference_tree),"rev-parse","HEAD"],text=True).strip()!=REFERENCE:
        raise AssertionError("reference must be exact PR27")
    bank = read(args.oracle_bank)
    if bank["versions"]!=versions or list(bank["cases"])!=[c["id"] for c in cases] or bank["harness_sha256"]!=harness_sources():
        raise AssertionError("frozen bank environment/source/specification mismatch")
    trees = {"pr27":reference_tree,"candidate":ROOT,"cpu":ROOT}
    libraries = {"pr27":args.reference_library.resolve(strict=True),"candidate":args.library.resolve(strict=True),"cpu":args.library.resolve(strict=True)}
    environments = {e:{**env,"PYTHONPATH":str(t/"python"),"MA_LIBRARY":str(libraries[e])} for e,t in trees.items()}
    for python, tree in itertools.product(runtimes.values(),[ROOT,reference_tree]):
        subprocess.run([python,"-m","compileall","-q","-f","--invalidation-mode","timestamp",str(tree/"python/metal_arrow")],env=env,check=True)
    preflights = [child(python,environments[e],"--preflight",{"engine":e}) for python in runtimes.values() for e in trees]
    before = {"harness":harness_sources(),"candidate":adapter_sources(ROOT),"pr27":adapter_sources(reference_tree)}
    artifacts = {}
    for e in ("pr27","candidate"):
        library = libraries[e];receipt = library.with_name("build-receipt.json");archive = library.with_name("metal_arrow_pipelines.metalarc")
        artifacts[e] = {"library":str(library),"library_sha256":sha(library),
                        "origin_receipt":{"sha256":sha(receipt),"data":read(receipt)},
                        "pipeline_archive":{"sha256":sha(archive),"size_bytes":archive.stat().st_size}}
    report = {"schema_version":1,"versions":versions,"cases":bank["cases"],"source_sha256":before,
              "git_head":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
              "reference_commit":REFERENCE,"reference_tree":str(reference_tree),"artifacts":artifacts,
              "oracle_bank_sha256":sha(args.oracle_bank),"preflights":preflights,"schedule_seed":args.seed,"threads":args.threads,
              "primary_blocks":args.primary_blocks,"confirmation_blocks":args.confirmation_blocks,"diagnostic_blocks":args.diagnostic_blocks,
              "platform":platform.platform(),"utc_start":datetime.now(timezone.utc).isoformat(),"samples":[],"diagnostics":[],
              "timing_scope":"Preexisting ordinary source frames/common dependencies; first native timer before prepare_polars import and lazy join resolution. Repeat reimports/reindexes. PR27 default includes failed unique lookup and stock fallback. CPU diagnostic uses candidate Metal-capable startup with forced CPU query."}
    rng = random.Random(args.seed)
    for block in range(1,max(args.primary_blocks,args.confirmation_blocks,args.diagnostic_blocks)+1):
        jobs = []
        for case in cases:
            limit = {"primary":args.primary_blocks,"confirmation":args.confirmation_blocks,"control":args.diagnostic_blocks}[case["regime"]]
            if block<=limit:
                jobs += [(case,v,h,e) for v,h,e in itertools.product(runtimes,HOWS,("stock","pr27","candidate"))]
            if case["regime"]=="primary" and block<=args.diagnostic_blocks:
                jobs += [(case,v,h,"cpu") for v,h in itertools.product(runtimes,HOWS)]
        rng.shuffle(jobs)
        for case,v,h,e in jobs:
            job = {"case":case,"how":h,"engine":e,"oracle":bank["cases"][case["id"]]["oracle"]}
            if e!="stock":
                job.update(tree=str(trees[e]),library=str(libraries[e]))
            result = child(runtimes[v],env if e=="stock" else environments[e],"--worker",job)
            report["samples"].append({"block":block,"case":case["id"],"version":v,"how":h,"engine":e,**result})
        print(f"Verified block {block}; {len(report['samples'])} fresh processes",file=sys.stderr,flush=True)
    for case in cases:
        if case["regime"]!="primary":
            continue
        for v,h,e in itertools.product(runtimes,HOWS,("pr27","candidate")):
            job = {"case":case,"how":h,"engine":e,"oracle":bank["cases"][case["id"]]["oracle"]}
            report["diagnostics"].append({"case":case["id"],"version":v,"how":h,"engine":e,
                                          **child(runtimes[v],environments[e],"--diagnostic",job)})
    if before!={"harness":harness_sources(),"candidate":adapter_sources(ROOT),"pr27":adapter_sources(reference_tree)}:
        raise AssertionError("adapter or benchmark source changed")
    for e,a in artifacts.items():
        library=libraries[e]
        if sha(library)!=a["library_sha256"] or sha(library.with_name("build-receipt.json"))!=a["origin_receipt"]["sha256"] or sha(library.with_name("metal_arrow_pipelines.metalarc"))!=a["pipeline_archive"]["sha256"]:
            raise AssertionError("native library/receipt/archive changed")
    report["summary"] = summarize(report["samples"])
    report["utc_end"] = datetime.now(timezone.utc).isoformat()
    write(args.out,report)


if __name__ == "__main__":
    main()
