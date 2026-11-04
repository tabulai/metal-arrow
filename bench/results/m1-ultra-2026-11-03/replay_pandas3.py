"""Replay S0 dtype failures in a separate pandas 3.0.5 environment.

Run only after run_all.py finishes, to keep dependency installation out of timers.
PyArrow, NumPy, the native binaries, and the original environment are unchanged.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from run_all import ENV, OUT, PY, ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    original = json.loads((OUT / "run-status.json").read_text())
    if not original.get("finished"):
        raise SystemExit("The main benchmark matrix must finish first.")
    destination = OUT / "pandas3-replay"
    (destination / "logs").mkdir(parents=True, exist_ok=True)
    status_file = destination / "run-status.json"
    if status_file.exists():
        raise SystemExit("Preserve the existing replay evidence; choose a new directory.")
    venv = ROOT / ".build/s0-pandas3-venv"
    python = str(venv / "bin/python")
    subprocess.run([PY, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    site = Path(subprocess.check_output([python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
    extras = subprocess.check_output([PY, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    (site / "main-benchmark-extras.pth").write_text(extras + "\n")
    with (destination / "logs/install.log").open("w") as log:
        subprocess.run([python, "-m", "pip", "install", "--no-deps", "--only-binary=:all:", "pandas==3.0.5"],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    versions = json.loads(subprocess.check_output([python, "-c",
        "import importlib.metadata as m,json;print(json.dumps({n:m.version(n) for n in ['pandas','numpy','pyarrow','mlx','geopandas','shapely','nanobind']}))"], text=True))
    assert versions["pandas"] == "3.0.5"
    assert versions["pyarrow"] == original["packages"]["pyarrow"]
    assert versions["numpy"] == original["packages"]["numpy"]
    report = {"started": now(), "python": python, "packages": versions,
              "purpose": "Isolated replay of pandas string storage dtype failures; original evidence retained.", "jobs": []}
    jobs = [("s0-python", [python, "-B", "-m", "unittest", "discover", "-s", "tests/s0", "-v"])]
    for size in ["smoke", "medium", "large"]:
        name = f"s0-pandas-{size}"
        jobs.append((name, [python, "-B", "-m", "bench.s0.run", "--suite", "pandas", "--size", size,
                           "--repeat", "3", "--output", str(destination / f"{name}.json")]))
    jobs.append(("s0-applications", [python, "-B", "-m", "bench.s0.run", "--suite", "applications", "--repeat", "3",
                                   "--output", str(destination / "s0-applications.json")]))
    for suite in ["pandas", "applications"]:
        for size in ["medium", "large"]:
            name = f"s0-profile-{suite}-{size}"
            jobs.append((name, [python, "-B", "-m", "bench.s0.profile", "--suite", suite, "--size", size,
                               "--processes", "3", "--output", str(destination / f"{name}.json")]))
    for name, command in jobs:
        log_path = destination / "logs" / f"{name}.log"
        record = {"name": f"pandas3/{name}", "command": command, "started": now(),
                  "status": "running", "log": str(log_path.relative_to(OUT))}
        report["jobs"].append(record)
        status_file.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{now()} START {name}", flush=True)
        start = time.monotonic()
        with log_path.open("w") as log:
            result = subprocess.run(command, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        record.update(finished=now(), elapsed_seconds=time.monotonic() - start,
                      returncode=result.returncode, status="pass" if result.returncode == 0 else "fail")
        status_file.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{now()} END {name}: {record['status']}", flush=True)
    report["finished"] = now()
    status_file.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
