"""Replay this machine's complete sequential benchmark matrix; preserve failures."""
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PY = str(ROOT / ".build/bench-venv/bin/python")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
           MA_S0_GRAPH_SOURCE=str(ROOT / ".build/deps/metal-graph"),
           MA_S0_GEOSPATIAL_SOURCE=str(ROOT / ".build/deps/mlx-spatial"),
           MA_METAL_CPP_DIR=str(ROOT / ".build/deps/metal-graph/third_party/metal-cpp"))
ENV.pop("PYTHONOPTIMIZE", None)


def now():
    return datetime.now(timezone.utc).isoformat()


def capture(args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def jobs():
    yield "s0-ctest", ["ctest", "--test-dir", ".build/s0", "--output-on-failure"], {}
    yield "s1-python", [PY, "-B", "-m", "unittest", "discover", "-s", "tests/s1", "-v"], {}
    yield "s1-python-metal", [PY, "-B", "-m", "unittest", "discover", "-s", "tests/s1", "-p", "test_native_[aest]*.py", "-v"], {"MA_S1_ARROW_STORAGE": "metal", "MA_S1_POISON": "1"}
    yield "s0-python", [PY, "-B", "-m", "unittest", "discover", "-s", "tests/s0", "-v"], {}
    for name, script in [("primitives", "gpu_primitives"), ("columns", "gpu_columns"), ("csr", "csr_build")]:
        yield f"s1-{name}", [PY, "-B", f"bench/s1/{script}.py", "--sizes", "1M,16M,64M", "--reps", "20", "--warmups", "3", "--out", str(OUT / f"s1-{name}")], {}
    for rows in [1000000, 1024]:
        for backend in ["arrow", "nullable"]:
            name = f"pandas-{backend}-{rows}"
            yield name, [PY, "-B", "-m", "examples.pandas_gpu", "--rows", str(rows), "--repeat", "20", "--backend", backend, "--output", str(OUT / f"{name}.json")], {}
    for size in ["smoke", "medium", "large"]:
        yield f"s0-{size}", [PY, "-B", "-m", "bench.s0.run", "--suite", "all", "--size", size, "--repeat", "3", "--output", str(OUT / f"s0-{size}.json")], {}
    for size in ["medium", "large"]:
        yield f"s0-profile-{size}", [PY, "-B", "-m", "bench.s0.profile", "--suite", "all", "--size", size, "--processes", "3", "--output", str(OUT / f"s0-profile-{size}.json")], {}
    yield "s0-graph-cpu-large", [PY, "-B", "-m", "bench.s0.run", "--suite", "graph", "--size", "large", "--repeat", "3", "--output", str(OUT / "s0-graph-cpu-large.json")], {"MG_FORCE_CPU": "1"}
    yield "s0-profile-graph-cpu-medium", [PY, "-B", "-m", "bench.s0.profile", "--suite", "graph", "--size", "medium", "--processes", "3", "--output", str(OUT / "s0-profile-graph-cpu-medium.json")], {"MG_FORCE_CPU": "1"}


def main():
    status_path = OUT / "run-status.json"
    if status_path.exists():
        raise SystemExit("Existing run-status.json: preserve original evidence; use a new output directory.")
    report = {"started": now(), "host": platform.node(), "platform": platform.platform(),
              "hardware": capture(["sysctl", "-n", "machdep.cpu.brand_string"]),
              "memory_bytes": int(capture(["sysctl", "-n", "hw.memsize"])),
              "commit": capture(["git", "rev-parse", "HEAD"]),
              "python": PY, "packages": {name: importlib.metadata.version(name) for name in
                  ["numpy", "pyarrow", "pandas", "mlx", "geopandas", "shapely", "nanobind"]},
              "environment_overrides": {k: v for k, v in ENV.items() if k.startswith("MA_")},
              "jobs": []}
    for name, command, overrides in jobs():
        record = {"name": name, "command": command, "environment": overrides,
                  "started": now(), "status": "running", "log": f"logs/{name}.log"}
        report["jobs"].append(record)
        status_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{now()} START {name}", flush=True)
        (OUT / f"logs/{name}-processes.txt").write_text(capture(["ps", "-Ao", "pid,pcpu,pmem,comm", "-r"]))
        start = time.monotonic()
        with (OUT / record["log"]).open("w") as log:
            result = subprocess.run(command, cwd=ROOT, env=ENV | overrides, stdout=log, stderr=subprocess.STDOUT)
        record.update(finished=now(), elapsed_seconds=time.monotonic() - start,
                      returncode=result.returncode, status="pass" if result.returncode == 0 else "fail")
        status_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{now()} END {name}: {record['status']} ({record['elapsed_seconds']:.1f}s)", flush=True)
    report["finished"] = now()
    status_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
