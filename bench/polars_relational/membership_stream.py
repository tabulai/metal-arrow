"""Qualify direct Polars C-stream membership imports with matched screening setup.

The original PR28 fixture/oracle and uninstrumented worker remain unchanged.
This coordinator promotes unique and duplicate inputs together, adds a matched
PR27 unique1M restoration anchor, and separates fresh confirmation inputs.
"""

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys

from . import duplicate_membership as base

ROOT = Path(__file__).resolve().parents[2]
MODULE = "bench.polars_relational.membership_stream"
REFERENCE = "8a02a5fc1bcfd6d7d0d75b2d4ecd0821071eb683"
ANCHOR = "a8f5f543f05b390e569e8a317d31e1b1f9b7664e"
PRIMARY_SEED = 20270220
CONFIRMATION_SEED = 20270320
SCHEDULE_SEED = 20270321
HOWS = ("semi", "anti")


def specifications(smoke=False):
    sizes = ["smoke"] if smoke else ["1M", "16M"]
    result = []
    def add(name, regime, size, factor, *, nulls=False, domain="dense", seed=PRIMARY_SEED):
        result.append({"id":name,"regime":regime,"size":size,"duplicate_factor":factor,
                       "domain":domain,"nulls_equal":nulls,"seed":seed})
    for regime, seed in [("primary",PRIMARY_SEED),("confirmation",CONFIRMATION_SEED)]:
        for kind, factor in [("unique",1),("d4",4)]:
            for size in sizes:
                add(f"{regime}-{size.lower()}-{kind}",regime,size,factor,seed=seed)
    for size in sizes:
        add(f"null-equal-{size.lower()}-d4","control",size,4,nulls=True)
    add("dense-d16","control",sizes[0],16)
    add("sparse-d4","control",sizes[0],4,domain="sparse")
    return result


def has_anchor(case):
    return case["regime"] in ("primary","confirmation") and case["size"] in ("1M","smoke") and case["duplicate_factor"]==1


def harness_sources():
    return {**base.harness_sources(),"bench/polars_relational/membership_stream.py":base.sha(Path(__file__))}


def child(python, env, action, job=None):
    # Preserve the original worker process prelude, not just its call sequence.
    # Coordinator-only imports/global state must not shift interpreter/GC state.
    if action not in ("--preflight", "--diagnostic"):
        return base.child(python, env, action, job)
    p = subprocess.run([python,"-B","-m",MODULE,action],cwd=ROOT,env=env,
                       input=json.dumps(job),text=True,capture_output=True,timeout=180)
    if p.returncode:
        raise RuntimeError(f"{action} failed for {job and job.get('engine','')}:\n{p.stderr}")
    return json.loads(p.stdout)


def preflight(job):
    import polars as pl
    from metal_arrow import prepare_polars
    adapter,context = prepare_polars()
    if not context.metal:
        raise AssertionError("all native comparison arms require Metal-capable startup")
    left=pl.DataFrame({"id":[1,3,None,1]})
    for keys,how,nulls in itertools.product(([1,2,None],[1,1,2,None,None]),HOWS,(False,True)):
        right=pl.DataFrame({"id":keys})
        result=adapter.join(left,right,"id",how=how,nulls_equal=nulls)
        expected=([3] if nulls else [3,None]) if how=="anti" else ([1,None,1] if nulls else [1,1])
        if result["id"].to_list()!=expected:
            raise AssertionError("preflight unique/duplicate/null mismatch")
    return {"version":pl.__version__,"engine":job["engine"],"adapter_origin":str(Path(adapter.__file__).resolve()),
            "library":str(Path(context.lib._name).resolve())}



def diagnostic_worker(job):
    """Instrument a separate verified warm replay, never an authoritative worker."""
    import ctypes as c
    from contextlib import ExitStack
    from time import perf_counter_ns
    from unittest.mock import patch
    from .duplicate_membership_fixture import verify
    from metal_arrow import prepare_polars
    import metal_arrow._polars_join as joins
    import polars as pl
    adapter,context=prepare_polars()
    data=base.fixture(job["case"])
    warm=base.native_join(adapter,data,job)
    verify(warm,job["oracle"]["outputs"][job["how"]])
    del warm
    timings={"native_import_operation_export_ms":0.0,"stock_fallback_ms":0.0,"host_filter_ms":0.0}
    counts=dict.fromkeys(timings,0)
    routes={"counted_stream_calls":0,"legacy_acquire_calls":0,"stream_copied_bytes":0}
    def timed(fn,key):
        def call(*args,**kwargs):
            start=perf_counter_ns()
            try:return fn(*args,**kwargs)
            finally:
                timings[key]+=(perf_counter_ns()-start)/1e6
                counts[key]+=1
        return call
    legacy=joins._acquire
    def acquire(*args,**kwargs):
        routes["legacy_acquire_calls"]+=1
        return legacy(*args,**kwargs)
    symbol="ma_chunked_import_stream_with_copy_count"
    stream=getattr(context.lib,symbol,None)
    def counted(*args,**kwargs):
        routes["counted_stream_calls"]+=1
        status=stream(*args,**kwargs)
        if status==0:
            routes["stream_copied_bytes"]+=c.cast(args[4],c.POINTER(c.c_uint64))[0]
        return status
    before=base.native_counters()
    with ExitStack() as patches:
        patches.enter_context(patch.object(joins,"_membership",timed(joins._membership,"native_import_operation_export_ms")))
        patches.enter_context(patch.object(joins,"_stock_join",timed(joins._stock_join,"stock_fallback_ms")))
        patches.enter_context(patch.object(pl.DataFrame,"filter",timed(pl.DataFrame.filter,"host_filter_ms")))
        patches.enter_context(patch.object(joins,"_acquire",acquire))
        if stream is not None:patches.enter_context(patch.object(context.lib,symbol,counted))
        start=perf_counter_ns()
        result=base.native_join(adapter,data,job)
        stop=perf_counter_ns()
    after=base.native_counters();counters={k:after[k]-before[k] for k in after}
    if counts!={"native_import_operation_export_ms":1,"stock_fallback_ms":0,"host_filter_ms":1}:
        raise AssertionError("membership/filter replay route changed")
    if job["engine"]=="candidate":
        if routes["counted_stream_calls"]!=2 or routes["legacy_acquire_calls"]!=0:
            raise AssertionError("candidate must import both keys through counted streams")
        if routes["stream_copied_bytes"]!=counters["input_copy_bytes"]:
            raise AssertionError("stream bytes and public residency accounting disagree")
    elif job["engine"]=="pr28":
        if routes!={"counted_stream_calls":0,"legacy_acquire_calls":2,"stream_copied_bytes":0}:
            raise AssertionError("exact PR28 must retain its generic acquisition route")
    else:raise AssertionError("unrecognized warm replay arm")
    if counters["gpu_dispatches"]<=0 or counters["input_copy_bytes"]<=0:
        raise AssertionError("warm replay must perform GPU membership and fresh key imports")
    return {"total_instrumented_ms":(stop-start)/1e6,"host_spans_ms":timings,"host_call_counts":counts,
            "import_routes":routes,"native_counters":counters,
            "output":verify(result,job["oracle"]["outputs"][job["how"]]),
            "adapter_origin":str(Path(adapter.__file__).resolve()),"native_library":str(Path(context.lib._name).resolve()),
            "note":"Separate verified warm replay with import-route wrappers; host intervals include waits and instrumentation, not native device durations or authoritative query timings."}


def summarize(samples):
    result={}
    for case,version,how in sorted({(s["case"],s["version"],s["how"]) for s in samples}):
        rows=[s for s in samples if (s["case"],s["version"],s["how"])==(case,version,how)]
        entry={}
        for phase in ("first","repeat"):
            arms={e:sorted((s for s in rows if s["engine"]==e),key=lambda s:s["block"]) for e in sorted({s["engine"] for s in rows})}
            values={e:[next(m["total_ms"] for m in s["measurements"] if m["regime"]==phase) for s in arm] for e,arm in arms.items()}
            comparisons={}
            for reference in ("stock","pr28","pr27"):
                if reference not in values:continue
                if len(values["candidate"])!=len(values[reference]):
                    raise AssertionError("reference and candidate blocks must match exactly")
                delta=[a-b for a,b in zip(values["candidate"],values[reference],strict=True)]
                comparisons[f"candidate_vs_{reference}"]={"matched_blocks":len(delta),"wins":sum(d<0 for d in delta),
                    "paired_difference_median_ms":median(delta),"matched_median_speedup":median(values[reference])/median(values["candidate"])}
            entry[phase]={"median_ms":{e:median(v) for e,v in values.items()},"samples_per_arm":{e:len(v) for e,v in values.items()},"comparisons":comparisons}
        result[f"{case}/{version}/{how}"]=entry
    return result


def assert_pr28_reuse(records, old):
    """Input/output identity proves reuse; fixture labels/scope are intentionally new."""
    mapped={}
    for name,current in records.items():
        c=current["case"]
        if c["seed"]!=PRIMARY_SEED or c["size"]=="smoke":continue
        prior=f"unique-{c['size'].lower()}" if c["regime"]=="primary" and c["duplicate_factor"]==1 else name
        previous=old["cases"][prior]
        for key in ("inputs","outputs","actual_build","actual_match_rows"):
            if current["oracle"][key]!=previous["oracle"][key]:
                raise AssertionError(f"frozen PR28 fixture changed: {name}/{key}")
        mapped[name]=prior
    return mapped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("environment","oracle","worker","diagnostic","preflight"):
        p.add_argument("--"+name,action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--python",action="append")
    for name in ("library","reference-library","reference-tree","anchor-library","anchor-tree","freeze-oracles","pr28-oracles","oracle-bank","out"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--threads",type=int,default=16)
    p.add_argument("--primary-blocks",type=int,default=6)
    p.add_argument("--confirmation-blocks",type=int,default=3)
    p.add_argument("--control-blocks",type=int,default=3)
    p.add_argument("--seed",type=int,default=SCHEDULE_SEED)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--screen",action="store_true",help="Two-block primary-only development screen using the identical formal worker launch setup")
    args=p.parse_args()
    for name,fn in [("environment",lambda _:base.environment()),("oracle",base.oracle_worker),
                    ("worker",base.worker),("diagnostic",diagnostic_worker),("preflight",preflight)]:
        if getattr(args,name):
            print(json.dumps(fn(json.load(sys.stdin))));return
    env={k:v for k,v in os.environ.items() if not k.startswith(("MA_","POLARS_")) and k!="PYTHONPATH"}
    env.update(POLARS_MAX_THREADS=str(args.threads),PYTHONNOUSERSITE="1")
    runtimes,versions={},{}
    for python in args.python or [sys.executable]:
        python=os.path.abspath(python);info=child(python,env,"--environment")
        if info["polars"] in runtimes or info["threads"]!=args.threads:raise AssertionError("duplicate version or thread mismatch")
        runtimes[info["polars"]],versions[info["polars"]]=python,info
    if args.screen and (args.smoke or args.freeze_oracles):
        p.error("screen mode requires the full frozen bank and cannot generate it")
    cases=specifications(args.smoke)
    if args.freeze_oracles:
        if args.freeze_oracles.exists():raise FileExistsError(args.freeze_oracles)
        if not args.pr28_oracles:p.error("oracle freeze requires the frozen PR28 bank")
        old=base.read(args.pr28_oracles)
        if old["versions"]!=versions:raise AssertionError("PR28 dependency identities changed")
        records={}
        for case in cases:
            by_version={v:child(py,env,"--oracle",case) for v,py in runtimes.items()};first=next(iter(by_version.values()))
            if any(x["oracle"]!=first["oracle"] for x in by_version.values()):raise AssertionError("cross-version oracle mismatch")
            records[case["id"]]={"case":case,"oracle":first["oracle"],"stock_order_policy":{v:x["stock_order_policy"] for v,x in by_version.items()},
                                  "stock_optimized_plan":{v:x["stock_optimized_plan"] for v,x in by_version.items()}}
            print(f"Frozen {case['id']} on {list(runtimes)}",file=sys.stderr,flush=True)
        reused=assert_pr28_reuse(records,old)
        base.write(args.freeze_oracles,{"schema_version":1,"versions":versions,"cases":records,"harness_sha256":harness_sources(),
          "pr28_bank_sha256":base.sha(args.pr28_oracles),"byte_identical_pr28_fixtures":reused,"utc":datetime.now(timezone.utc).isoformat()})
        return
    if not all([args.library,args.reference_library,args.reference_tree,args.anchor_library,args.anchor_tree,args.oracle_bank,args.out]):
        p.error("measurement needs candidate/reference/anchor source+libraries, frozen bank and output")
    if args.out.exists():raise FileExistsError(args.out)
    trees={"candidate":ROOT,"pr28":args.reference_tree.resolve(strict=True),"pr27":args.anchor_tree.resolve(strict=True)}
    libraries={"candidate":args.library.resolve(strict=True),"pr28":args.reference_library.resolve(strict=True),"pr27":args.anchor_library.resolve(strict=True)}
    for e,commit in [("pr28",REFERENCE),("pr27",ANCHOR)]:
        if subprocess.check_output(["git","-C",str(trees[e]),"rev-parse","HEAD"],text=True).strip()!=commit:raise AssertionError(f"wrong {e} HEAD")
    bank=base.read(args.oracle_bank)
    if bank["versions"]!=versions or list(bank["cases"])!=[c["id"] for c in cases] or bank["harness_sha256"]!=harness_sources():
        raise AssertionError("frozen bank/source/dependency mismatch")
    environments={e:{**env,"PYTHONPATH":str(t/"python"),"MA_LIBRARY":str(libraries[e])} for e,t in trees.items()}
    compile_commands=[]
    for python,tree in itertools.product(runtimes.values(),trees.values()):
        command=[python,"-m","compileall","-q","-f","--invalidation-mode","timestamp",str(tree/"python/metal_arrow")]
        subprocess.run(command,env=env,check=True)
        compile_commands.append(command)
    preflights=[child(py,environments[e],"--preflight",{"engine":e}) for py in runtimes.values() for e in trees]
    before={"harness":harness_sources(),**{e:base.adapter_sources(t) for e,t in trees.items()}}
    artifacts={}
    for e,library in libraries.items():
        receipt=library.with_name("build-receipt.json");archive=library.with_name("metal_arrow_pipelines.metalarc")
        artifacts[e]={"library":str(library),"library_sha256":base.sha(library),"origin_receipt":{"sha256":base.sha(receipt),"data":base.read(receipt)},
                      "pipeline_archive":{"sha256":base.sha(archive),"size_bytes":archive.stat().st_size}}
    report={"schema_version":1,"versions":versions,"cases":bank["cases"],"source_sha256":before,
      "git_head":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
      "reference_commit":REFERENCE,"anchor_commit":ANCHOR,"trees":{e:str(t) for e,t in trees.items()},"artifacts":artifacts,
      "measurement_mode":"development_screen" if args.screen else "correctness_smoke" if args.smoke else "formal",
      "worker_launch":{"module":"bench.polars_relational.duplicate_membership","cwd":str(ROOT),"pythonpath":"selected adapter/python only","explicit_compileall":True,"preflight_arms":list(trees),"compile_commands":compile_commands,
                       "adapter_pythonpaths":{e:x["PYTHONPATH"] for e,x in environments.items()}},
      "oracle_bank_sha256":base.sha(args.oracle_bank),"preflights":preflights,"schedule_seed":args.seed,"threads":args.threads,
      "primary_blocks":2 if args.screen else args.primary_blocks,"confirmation_blocks":0 if args.screen else args.confirmation_blocks,"control_blocks":0 if args.screen else args.control_blocks,
      "platform":platform.platform(),"utc_start":datetime.now(timezone.utc).isoformat(),"samples":[],"diagnostics":[],
      "timing_scope":"Unmodified PR28 worker: ordinary frames/common dependencies before clock; first public prepare_polars import/lazy join/full materialization timed. Repeat reimports/rebuilds. PR27 anchor only on unique1M inputs, where it succeeds natively."}
    rng=random.Random(args.seed)
    active_cases=[c for c in cases if c["regime"]=="primary"] if args.screen else cases
    for block in range(1,(2 if args.screen else max(args.primary_blocks,args.confirmation_blocks,args.control_blocks))+1):
        jobs=[]
        for case in active_cases:
            limit=2 if args.screen else {"primary":args.primary_blocks,"confirmation":args.confirmation_blocks,"control":args.control_blocks}[case["regime"]]
            if block<=limit:
                arms=("pr28","candidate") if args.screen else ("stock","pr28","candidate","pr27") if has_anchor(case) else ("stock","pr28","candidate")
                jobs += [(case,v,h,e) for v,h,e in itertools.product(runtimes,HOWS,arms)]
        rng.shuffle(jobs)
        for case,v,h,e in jobs:
            job={"case":case,"how":h,"engine":e,"oracle":bank["cases"][case["id"]]["oracle"]}
            if e!="stock":job.update(tree=str(trees[e]),library=str(libraries[e]))
            result=child(runtimes[v],env if e=="stock" else environments[e],"--worker",job)
            if e!="stock" and any(m["native_counters"]["gpu_dispatches"]<=0 for m in result["measurements"]):
                raise AssertionError("native public default must dispatch GPU work")
            report["samples"].append({"block":block,"case":case["id"],"version":v,"how":h,"engine":e,**result})
        print(f"Verified block {block}; {len(report['samples'])} fresh processes",file=sys.stderr,flush=True)
    for case in ([] if args.screen else cases):
        if case["regime"]!="primary":continue
        for v,h,e in itertools.product(runtimes,HOWS,("pr28","candidate")):
            job={"case":case,"how":h,"engine":e,"oracle":bank["cases"][case["id"]]["oracle"]}
            report["diagnostics"].append({"case":case["id"],"version":v,"how":h,"engine":e,
                                          **child(runtimes[v],environments[e],"--diagnostic",job)})
    if before!={"harness":harness_sources(),**{e:base.adapter_sources(t) for e,t in trees.items()}}:raise AssertionError("source changed")
    for e,a in artifacts.items():
        library=libraries[e]
        if base.sha(library)!=a["library_sha256"] or base.sha(library.with_name("build-receipt.json"))!=a["origin_receipt"]["sha256"] or base.sha(library.with_name("metal_arrow_pipelines.metalarc"))!=a["pipeline_archive"]["sha256"]:
            raise AssertionError("native artifact/receipt changed")
    report["summary"]=summarize(report["samples"]);report["utc_end"]=datetime.now(timezone.utc).isoformat()
    base.write(args.out,report)


if __name__=="__main__":main()
