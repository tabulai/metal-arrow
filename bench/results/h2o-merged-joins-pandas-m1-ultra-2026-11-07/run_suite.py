"""Run the three-engine merged-version full-payload H2O joins at both sizes, serially."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import time

ROOT = Path("/Users/tunguz/Programming/metal-arrow/.build/h2o-main")
BUILD = ROOT.parent / "h2o-merged-join-native"
MERGED_COMMIT = "cb9209a1b8acf1a8328e0cff926ed029778153ac"
CONTRACT = BUILD / "metal-contract.json"
MATERIALIZER_SHA256 = "9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307"
DATA = Path("/private/tmp/metal-arrow-h2o-join-data")
OUT = ROOT / "bench/results/h2o-merged-joins-pandas-m1-ultra-2026-11-07"
SCRATCH = ROOT.parent / "h2o-join-oracles"
LIB = BUILD / "libmetalarrow.dylib"
PYTHON = ROOT.parent / "h2o-import-venv/bin/python"


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def host_load():
    raw = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-a"])
    gpu = [{k: v for k, v in item.get("PerformanceStatistics", {}).items()
            if "Utilization" in k} for item in plistlib.loads(raw)]
    cpu = command("ps", "-Ao", "pid=,%cpu=,comm=")
    lines = sorted(cpu.splitlines(), key=lambda line: float(line.split(None, 2)[1]), reverse=True)
    return {"at_utc": utc(), "load_average": os.getloadavg(), "gpu_utilization": gpu,
            "swap": command("sysctl", "vm.swapusage"), "top_cpu_processes": lines[:10]}


status = command("git", "status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)bench/results")
if status:
    raise RuntimeError("Commit implementation and harness before measurement: " + status)
OUT.mkdir(parents=True, exist_ok=False)
shutil.copyfile(Path(__file__), OUT / "run_suite.py")
shutil.copyfile(CONTRACT, OUT / "metal-contract.json")
shutil.copytree(BUILD / "qualification", OUT / "qualification")
for name in ("configure", "build"):
    shutil.copyfile(ROOT.parent / f"h2o-merged-join-{name}.log", OUT / "qualification" / f"{name}.log")
SCRATCH.mkdir(parents=True, exist_ok=True)
for name in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION", "MA_POISON_FREED", "PYTHONOPTIMIZE"):
    if os.environ.get(name) not in (None, "", "0"):
        raise RuntimeError("Benchmark instrumentation is enabled: " + name)
env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), MA_MEMORY_LIMIT="51539607552",
           POLARS_MAX_THREADS="20")
report = {"started_at_utc": utc(), "measured_commit": command("git", "rev-parse", "HEAD"),
          "base_main": command("git", "rev-parse", "origin/main"),
          "source_status": status, "runner_sha256": digest(Path(__file__)),
          "merged_commit": MERGED_COMMIT,
          "native_build_source_commit": MERGED_COMMIT,
          "warmups_per_arm": 1, "timed_rounds": 6,
          "arms": ["metal", "duckdb", "pyarrow"],
          "qualifications": "qualification/",
          "metal_contract_sha256": digest(CONTRACT),
          "materializer_source_sha256": MATERIALIZER_SHA256,
          "library": str(LIB), "library_sha256": digest(LIB),
          "metallib_sha256": digest(BUILD / "kernels/metal_arrow.metallib"),
          "build": {"MA_ENABLE_METAL": "ON", "CMAKE_BUILD_TYPE": "RelWithDebInfo"},
          "host": {"cpu": command("sysctl", "-n", "machdep.cpu.brand_string"),
                   "cpu_cores": int(command("sysctl", "-n", "hw.ncpu")),
                   "gpu_cores": 64,
                   "memory_bytes": int(command("sysctl", "-n", "hw.memsize")),
                   "macos": command("sw_vers", "-productVersion")},
          "environment": {key: env[key] for key in ("PYTHONPATH", "MA_MEMORY_LIMIT", "POLARS_MAX_THREADS")},
          "start_load": host_load(), "cases": [], "fixture_manifests": {}}
for tier in ("10m", "100m"):
    source = DATA / f"{tier}-manifest.json"
    target = OUT / source.name
    shutil.copyfile(source, target)
    report["fixture_manifests"][tier] = {"file": target.name, "sha256": digest(target)}


def save():
    stage = OUT / "run.partial"
    stage.write_text(json.dumps(report, indent=2) + "\n")
    stage.replace(OUT / "run.json")


save()
for tier in ("10m", "100m"):
    for query in ("j1", "j2", "j3", "j4", "j5"):
        result = OUT / f"{query}-{tier}.json"
        args = [str(PYTHON), "-B", "-m", "bench.h2o_join_merged", "--manifest",
                str(DATA / f"{tier}-manifest.json"), "--query", query, "--library", str(LIB),
                "--metal-contract", str(CONTRACT), "--scratch", str(SCRATCH), "--seed", "20261107", "--out", str(result)]
        case = {"query": query, "tier": tier, "argv": args, "started_at_utc": utc()}
        report["cases"].append(case)
        save()
        print(f"START {query} {tier}", flush=True)
        started = time.monotonic()
        with (BUILD / f"{query}-{tier}.log").open("w") as log:
            process = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        case.update(elapsed_seconds=time.monotonic() - started, exit_code=process.returncode,
                    completed_at_utc=utc())
        if process.returncode:
            report["failure"] = case
            save()
            print((BUILD / f"{query}-{tier}.log").read_text()[-6000:], flush=True)
            sys.exit(process.returncode)
        data = json.loads(result.read_text())
        case.update(result=result.name, result_sha256=digest(result), median_ms=data["median_ms"])
        case["host_load"] = host_load()
        save()
        print(f"DONE {query} {tier} {data['median_ms']}", flush=True)
    report[f"after_{tier}_load"] = host_load()
    save()
report["end_load"] = host_load()
report["completed_at_utc"] = utc()
save()
