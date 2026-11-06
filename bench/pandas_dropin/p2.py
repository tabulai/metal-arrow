"""Measure the unchanged P2 pandas pipeline in independent processes.

    python3 -B -m bench.pandas_dropin.p2 --sizes smoke --variants arrow,default \
        --arms stock,candidate --repeat 1 --out /tmp/p2-smoke.json

For the shipped adapter, add baseline to --arms and pass --baseline-root pointing
to a clean checkout at BASELINE with its own .build/s1/libmetalarrow.dylib.
All arms execute the fixture and runner from this checkout in the same Python
environment. The worker selects the requested adapter independently. A fresh
sample includes adapter import and enablement. Dependency checks use packaging
(standalone or bundled with pip in a standard venv). Other regimes warm up once with
the same two pandas frames. Input generation and verification are outside timing.

For R3 on the pinned M4 Max, include stock,candidate,no-frame-filter,no-left-join,no-group-sum
in --arms. Each trial checks the timed native-call and GPU-dispatch counters.
Use --r4-pilot for qualification on either frozen M4 Max dependency lock.
Only candidate workers opt into the staged routes, with their normal thresholds.
"""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
import tomllib
import warnings

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "3eb13c4ff2f2a02b1b101ccc595ec685948c988e"
REGIMES = ("fresh", "resident", "miss", "idle", "retained")
ABLATIONS = {"no-frame-filter": "frame_filter", "no-left-join": "left_join", "no-group-sum": "group_sum"}
ARMS = ("stock", "baseline", "candidate", *ABLATIONS)
IDLE_SECONDS = 3.5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(root, *arguments):
    return subprocess.check_output(["git", "-C", str(root), *arguments], text=True).strip()


def source_info(root, library, arm):
    try:
        from packaging.requirements import Requirement
    except ModuleNotFoundError:
        from pip._vendor.packaging.requirements import Requirement

    commit = git(root, "rev-parse", "HEAD")
    tracked = ["python/metal_arrow", "include", "src", "cmake", "third_party", "CMakeLists.txt", "pyproject.toml"]
    changes = git(root, "status", "--porcelain", "--", *tracked)
    if arm == "baseline" and (commit != BASELINE or changes):
        raise ValueError(f"baseline must be a clean adapter checkout of {BASELINE}: {root}")
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    info = {"root": str(root), "commit": commit, "adapter_changes": changes.splitlines(),
            "pyproject_sha256": digest(root / "pyproject.toml")}
    for req in map(Requirement, deps):
        version = importlib.metadata.version(req.name)
        if version not in req.specifier:
            info["unavailable"] = f"installed {req.name} {version} outside shipped {req}"
            return info
    package = root / "python/metal_arrow"
    paths = sorted([*package.rglob("*.py"), package / "pandas/thresholds.json"])
    pyhash = hashlib.sha256()
    for path in paths:
        pyhash.update(f"{path.relative_to(package)} {digest(path)}\n".encode())
    info.update(package_sha256=pyhash.hexdigest(), thresholds_sha256=digest(package / "pandas/thresholds.json"),
                library=str(library), library_sha256=digest(library))
    return info


def snapshot(mp):
    """Observe existing counters without creating a context on a fallback arm."""
    if mp is None:
        return None
    from metal_arrow import _context, _ffi

    status = mp.status()
    ctx = _context._context
    if ctx is not None and ctx.handle is not None:
        info = _ffi.MemoryInfo(ctypes.sizeof(_ffi.MemoryInfo), 1)
        ctx.check(ctx.lib.ma_context_memory_info(ctx.handle, ctypes.byref(info)))
        status["memory"] = {name: getattr(info, name) for name, _ in info._fields_
                            if name not in ("struct_size", "abi_version", "reserved")}
    return status


def process_memory():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"lifetime_peak_rss_bytes": raw if sys.platform == "darwin" else raw * 1024}
    if sys.platform == "darwin":
        # macOS <sys/resource.h>, struct rusage_info_v4. Lifetime peaks include preparation.
        class RUsageV4(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
                "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size "
                "phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time "
                "child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime "
                "diskio_bytesread diskio_byteswritten cpu_time_qos_default cpu_time_qos_maintenance "
                "cpu_time_qos_background cpu_time_qos_utility cpu_time_qos_legacy "
                "cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time "
                "serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles "
                "billed_energy serviced_energy interval_max_phys_footprint runnable_time").split()]

        info = RUsageV4()
        proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        if proc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
            raise OSError(ctypes.get_errno(), "proc_pid_rusage")
        result.update(footprint_bytes=info.phys_footprint, wired_bytes=info.wired_size,
                      lifetime_peak_footprint_bytes=info.lifetime_max_phys_footprint)
    return result


def layout(data):
    def column(array):
        chunks = getattr(array, "_pa_array", None)
        return {"dtype": str(array.dtype), "chunks": [len(c) for c in chunks.chunks] if chunks is not None else None}
    return {"index": {"class": type(data.index).__name__, "name": data.index.name, **column(data.index.array)},
            "columns": {name: column(data[name].array) for name in data.columns} if hasattr(data, "columns")
            else {data.name: column(data.array)}}


def observe_stages(fixture, size, variant, fact, dim):
    start = time.perf_counter_ns()
    selected = fact[fact["amount"] > 0]
    after_filter = time.perf_counter_ns()
    merged = selected.merge(dim, on="customer_id", how="left", sort=False)
    after_join = time.perf_counter_ns()
    totals = merged.groupby("region_id", sort=False, dropna=True)["amount"].sum(min_count=0)
    after_sum = time.perf_counter_ns()
    verified = fixture.verify_stages(size, variant, fact, dim, selected, merged)
    fixture.verify_result(size, variant, totals)
    return {"verified": verified, "layouts": [layout(obj) for obj in (selected, merged, totals)],
            "replay_ms": {"filter": (after_filter - start) / 1e6, "merge": (after_join - after_filter) / 1e6,
                          "group_sum": (after_sum - after_join) / 1e6}}


def worker(job):
    entry = time.perf_counter_ns()
    sys.path.insert(0, str(ROOT))
    from bench.pandas_dropin import p2_fixture as fixture

    arm, size, variant, regime = (job[key] for key in ("arm", "size", "variant", "regime"))
    start_prep = time.perf_counter_ns()
    fact, dim = fixture.make_frames(size, variant)
    end_prep = time.perf_counter_ns()
    if "metal_arrow" in sys.modules:
        raise RuntimeError("adapter imported during frame preparation")

    def activate():
        if arm == "stock":
            return None
        import metal_arrow.pandas as mp
        if arm in ABLATIONS:
            from metal_arrow.pandas._routing import OPERATIONS
            mp.enable(operations=set(OPERATIONS) - {ABLATIONS[arm]})
        else:
            mp.enable()  # shipped routing, never force a native call
        return mp

    mp, retained = None, None
    if regime != "fresh":
        mp = activate()
        retained = fixture.run_pipeline(fact, dim)
        if regime != "retained":
            del retained
        if regime == "miss" and mp is not None:
            from metal_arrow import _residency
            _residency.clear()
        if regime == "idle":
            time.sleep(IDLE_SECONDS)
    before = snapshot(mp)
    memory_before = process_memory()
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        start = time.perf_counter_ns()
        if regime == "fresh":
            mp = activate()
        active = time.perf_counter_ns()
        result = fixture.run_pipeline(fact, dim)
        end = time.perf_counter_ns()
    memory_after = process_memory()
    after = snapshot(mp)
    actual_adapter = None
    if mp:
        actual_adapter = Path(mp.__file__).resolve()
        expected = Path(job["adapter_root"]) / "python/metal_arrow/pandas/__init__.py"
        if actual_adapter != expected.resolve():
            raise RuntimeError(f"loaded wrong adapter {actual_adapter}")
    verification = fixture.verify_result(size, variant, result)
    output_layout = layout(result)
    del result
    inputs = fixture.verify_inputs(size, variant, fact, dim)
    stages = observe_stages(fixture, size, variant, fact, dim)
    if arm == "stock" and "metal_arrow" in sys.modules:
        raise RuntimeError("stock arm imported the adapter")
    limits = fixture.load_manifest()["cases"][size]["budget_bytes"]
    peaks = {"process_footprint": memory_after.get("lifetime_peak_footprint_bytes"),
             "native_charged": ((after or {}).get("memory") or {}).get("peak_bytes", 0)}
    budgets = {key: {"peak_bytes": peaks[key], "limit_bytes": limit,
                     "within_limit": peaks[key] <= limit if peaks[key] is not None else None}
               for key, limit in limits.items()}
    return {"pid": os.getpid(), "memory_budgets": budgets, "startup_ms": (entry - job["launched_ns"]) / 1e6,
            "fixture_import_ms": (start_prep - entry) / 1e6, "prepare_ms": (end_prep - start_prep) / 1e6,
            "elapsed_ms": (end - start) / 1e6, "import_enable_ms": (active - start) / 1e6 if regime == "fresh" and mp else 0,
            "pipeline_ms": (end - active) / 1e6, "memory_before": memory_before, "memory_through_result": memory_after,
            "adapter": str(actual_adapter) if actual_adapter else None, "before": before, "after": after,
            "warnings": [[type(w.message).__name__, str(w.message)] for w in emitted], "inputs": inputs,
            "result": verification, "result_layout": output_layout, "stages": stages}


def csv_choices(text, choices):
    values = text.split(",")
    if len(set(values)) != len(values) or any(v not in choices for v in values):
        raise ValueError(f"expected unique comma-separated choices from {', '.join(choices)}")
    return values


def launch(arm, size, variant, regime, source, *, r4_pilot=False):
    # Remove inherited overrides, including forced execution, thresholds and cache sizes.
    env = {k: v for k, v in os.environ.items() if not k.startswith("MA_") and k != "PYTHONPATH"}
    job = {"arm": arm, "size": size, "variant": variant, "regime": regime}
    if source:
        job["adapter_root"] = source["root"]
        env.update(PYTHONPATH=str(Path(source["root"]) / "python"), MA_LIBRARY=source["library"])
        if r4_pilot and arm != "baseline":
            env["MA_PANDAS_R4_PILOT"] = "1"
    job["launched_ns"] = time.perf_counter_ns()
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", json.dumps(job)]
    child = subprocess.run(command, env=env, capture_output=True, text=True)
    if child.returncode != 0:
        raise RuntimeError(f"{arm} worker exited {child.returncode}\n{child.stderr}")
    return json.loads(child.stdout)


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    temp.replace(path)


def summary(samples):
    groups = {}
    for sample in samples:
        key = (sample["size"], sample["variant"], sample["regime"], sample["arm"])
        groups.setdefault(key, []).append(sample["elapsed_ms"])
    return [{"size": size, "variant": variant, "regime": regime, "arm": arm, "n": len(values),
             "median_ms": statistics.median(values), "p95_ms": sorted(values)[math.ceil(.95 * len(values)) - 1]}
            for (size, variant, regime, arm), values in groups.items()]


def verify_routes(row, arm, size, variant):
    """Timed deltas exclude warmup and verification. Each ablation removes one route."""
    if arm in ("stock", "baseline"):
        return {}
    before = (row["before"] or {}).get("calls", {})
    after = row["after"]["calls"]
    routes = {}
    for op in ABLATIONS.values():
        if row["after"]["relational_hooks"].get(op) != "installed":
            raise RuntimeError(f"{arm}: {op} hook unavailable")
        counts = {k: after.get(op, {}).get(k, 0) - before.get(op, {}).get(k, 0)
                  for k in ("native", "gpu_dispatches", "fallback")}
        if op == "frame_filter":
            # The four frozen sizes are known even when filtering selects zero rows.
            from bench.pandas_dropin.p2_fixture import SIZES
            rows = SIZES[size]
        else:
            rows = row["inputs"]["selected_rows"]
        eligible = size == "16M" or rows >= row["after"]["min_rows"][op]
        expected = variant == "arrow" and eligible and ABLATIONS.get(arm) != op
        if counts["native"] != int(expected) or bool(counts["gpu_dispatches"]) != expected:
            raise RuntimeError(f"{arm}: unexpected timed {op} counts {counts}")
        if ABLATIONS.get(arm) == op and counts["fallback"] != 1:
            raise RuntimeError(f"{arm}: the disabled {op} hook was not exercised exactly once")
        routes[op] = counts
    return routes


def main():
    from bench.pandas_dropin import p2_fixture as fixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="smoke")
    parser.add_argument("--variants", default="arrow,default")
    parser.add_argument("--arms", default="stock,candidate")
    parser.add_argument("--regimes", default="fresh,resident")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--baseline-library", type=Path)
    parser.add_argument("--candidate-root", type=Path, default=ROOT)
    parser.add_argument("--candidate-library", type=Path)
    parser.add_argument("--r4-pilot", action="store_true", help="allow the staged candidate on a frozen M4 Max lock")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sizes = csv_choices(args.sizes, fixture.SIZES)
    variants = csv_choices(args.variants, fixture.VARIANTS)
    regimes = csv_choices(args.regimes, REGIMES)
    arms = csv_choices(args.arms, ARMS)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if "baseline" in arms and not args.baseline_root:
        parser.error("baseline requires --baseline-root at the pinned commit")
    sources = {}
    for arm in arms:
        if arm == "stock":
            continue
        root = (args.baseline_root if arm == "baseline" else args.candidate_root).resolve()
        library = args.baseline_library if arm == "baseline" else args.candidate_library
        sources[arm] = source_info(root, (library or root / ".build/s1/libmetalarrow.dylib").resolve(), arm)
    available_arms = [arm for arm in arms if "unavailable" not in sources.get(arm, {})]
    ablation = bool(set(arms).intersection(ABLATIONS))
    if ablation and not {"stock", "candidate", *ABLATIONS}.issubset(available_arms):
        parser.error("R3 attribution requires stock, candidate, and all three available single-route ablations")
    if args.r4_pilot and not {"stock", "candidate"}.issubset(available_arms):
        parser.error("R4 measurements require both stock and the installable candidate")
    if not available_arms:
        parser.error(f"no runnable comparison arms: {sources}")
    seed = 20261106
    rng = random.Random(seed)
    report = {"workload": "pandas-p2", "complete": False, "repeat": args.repeat,
              "purpose": "descriptive R0/R1 measurement; full qualification follows the frozen manifest",
              "requested": {"sizes": sizes, "variants": variants, "regimes": regimes, "arms": arms},
              "arm_order_seed": seed, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "system": platform.platform(), "machine": platform.machine(), "host": platform.node(),
              "python": sys.version, "executable": sys.executable,
              "versions": {p: importlib.metadata.version(p) for p in ("pandas", "numpy", "pyarrow")},
              "runner_commit": git(ROOT, "rev-parse", "HEAD"), "runner_sha256": digest(Path(__file__)),
              "fixture_sha256": digest(Path(fixture.__file__)), "manifest_sha256": digest(fixture.MANIFEST_PATH),
              "source": sources, "trials": [], "summary": []}
    adr = list((ROOT / "docs/adr").glob("*pandas*p2*.md"))
    if len(adr) == 1:
        report["adr"] = {"file": adr[0].relative_to(ROOT).as_posix(), "sha256": digest(adr[0])}
    if sys.platform == "darwin":
        report["chip"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if ablation or args.r4_pilot:
        baseline = fixture.load_manifest()["baseline"]
        locks = [baseline["reference"], baseline["additional_pandas_target"]]
        if report.get("chip") != "Apple M4 Max" or not any(
                platform.python_version() == lock["python_by_host"]["Apple M4 Max"]
                and all(report["versions"][p] == lock[p] for p in report["versions"]) for lock in locks):
            parser.error("pandas pilot measurements require an exact frozen M4 Max dependency lock")
        if ("baseline" in arms and "baseline" not in available_arms
                and report["versions"]["pandas"] == baseline["reference"]["pandas"]):
            parser.error("the shipped baseline is required when requested on its eligible lock")
    if ablation:
        report.update(purpose="R3 unchanged pandas route attribution", disabled_routes=ABLATIONS)
    if args.r4_pilot:
        report.update(purpose="R4 staged candidate with ordinary routing thresholds", r4_pilot=True)
    save(args.out, report)
    for size in sizes:
        for variant in variants:
            for regime in regimes:
                for pair in range(args.repeat):
                    order = available_arms.copy()
                    rng.shuffle(order)
                    group = {}
                    for arm in order:
                        print(f"{size} {variant} {regime} pair {pair + 1}/{args.repeat} {arm}", flush=True)
                        ident = {"size": size, "variant": variant, "regime": regime, "pair": pair, "arm": arm}
                        try:
                            row = launch(arm, size, variant, regime, sources.get(arm), r4_pilot=args.r4_pilot)
                            if ablation or args.r4_pilot:
                                row["relational_routes"] = verify_routes(row, arm, size, variant)
                        except RuntimeError as error:
                            report["failure"] = {**ident, "error": str(error)}
                            save(args.out, report)
                            raise
                        group[arm] = row
                        report["trials"].append({**ident, **row})
                    if "stock" in group:
                        stock = group["stock"]
                        for arm, row in group.items():
                            fields = [f for f in ("result", "result_layout", "warnings") if row[f] != stock[f]]
                            if row["stages"]["layouts"] != stock["stages"]["layouts"]:
                                fields.append("intermediate layouts")
                            if fields:
                                reason = f"{arm} diverged from stock in {', '.join(fields)}"
                                report["failure"] = {"arm": arm, "size": size, "variant": variant,
                                                     "regime": regime, "pair": pair, "error": reason}
                                save(args.out, report)
                                raise AssertionError(reason)
                    report["summary"] = summary(report["trials"])
                    save(args.out, report)
    for arm, src in sources.items():
        if "unavailable" not in src and source_info(Path(src["root"]), Path(src["library"]), arm) != src:
            report["failure"] = {"error": f"{arm} source or library changed during this run"}
            save(args.out, report)
            raise RuntimeError(report["failure"]["error"])
    report["over_budget"] = [
        {**{k: row[k] for k in ("size", "variant", "regime", "pair", "arm")}, "metric": metric, **values}
        for row in report["trials"] for metric, values in row["memory_budgets"].items()
        if values["within_limit"] is False
    ]
    if (ablation or args.r4_pilot) and report["over_budget"]:
        report["failure"] = {"error": "pandas pilot measurement exceeded a frozen memory budget"}
        save(args.out, report)
        raise RuntimeError(report["failure"]["error"])
    report["complete"] = True
    save(args.out, report)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(json.loads(sys.argv[2])), allow_nan=False))
    else:
        main()
