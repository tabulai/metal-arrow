"""Repeat the SF10 head-to-head on an otherwise quiet Mac."""

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil


ENGINES = ("metal_optimized", "quixote", "quixote_sql")
SCHEDULES = ("interleaved", "consecutive")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def wait_for_idle():
    window = deque(maxlen=6)
    while True:
        window.append(psutil.cpu_times_percent(interval=5).idle)
        if len(window) == 6 and min(window) >= 85 and sum(window) / 6 >= 90:
            return list(window)
        print(now(), "waiting for idle", list(window), flush=True)


def cpu_snapshot():
    # macOS ps reports cumulative process CPU as minutes:seconds.hundredths.
    # Read all users, including processes that psutil cannot inspect.
    ps = subprocess.check_output(["/bin/ps", "-A", "-o", "pid=,pgid=,time="], text=True)
    sample = {}
    for line in ps.splitlines():
        pid, group, elapsed = line.split()
        seconds = 0
        for part in elapsed.split(":"):
            seconds = seconds * 60 + float(part)
        sample[(int(pid), int(group))] = seconds
    if len(sample) < 2:
        raise RuntimeError("System-wide process statistics unavailable")
    return time.monotonic(), sample


def measure(command, log, samples):
    # Workers spawned by compare inherit the new group. Exclude this group
    # only, so even other python processes count towards background usage.
    start, old = cpu_snapshot()
    with subprocess.Popen(command, start_new_session=True, stdout=log, stderr=subprocess.STDOUT) as job:
        while True:
            try:
                job.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            end, new = cpu_snapshot()
            background = sum(max(0, value - old.get(key, 0)) for key, value in new.items()
                             if key[1] != job.pid)
            samples.append({"wall_s": round(end - start, 4), "other_cpu_s": round(background, 4)})
            if job.poll() is not None:
                if job.returncode:
                    raise subprocess.CalledProcessError(job.returncode, command)
                return
            start, old = end, new


def run_round(root, directory, schedule, engines, threads, repeats=5):
    idle = wait_for_idle()
    directory.mkdir(parents=True, exist_ok=False)
    print(now(), directory, "starting", engines, "idle", idle, flush=True)
    samples = []
    report = {"start": now(), "idle_percent_before": idle, "schedule": schedule,
              "engines": engines, "threads": threads, "repeats": repeats,
              "logical_cpus": psutil.cpu_count(), "samples": samples}
    common = [str(root), "--threads", str(threads), "--repeats", str(repeats), "--out"]
    with (directory / "run.log").open("w") as log:
        if schedule == "interleaved":
            measure([sys.executable, "-B", "-m", "bench.tpch.compare", *common,
                     str(directory), "--engines", *engines], log, samples)
        else:
            for engine in engines:
                measure([sys.executable, "-B", "-m", "bench.tpch.run", engine, *common,
                         str(directory / f"{engine}.json")], log, samples)
    # A short last sample can amplify clock rounding. Include it in the
    # whole-run mean, but use full intervals to test for large bursts.
    cpus = report["logical_cpus"]
    average = 100 * sum(s["other_cpu_s"] for s in samples) / (cpus * sum(s["wall_s"] for s in samples))
    peak = max(100 * s["other_cpu_s"] / (cpus * s["wall_s"]) for s in samples if s["wall_s"] >= 1)
    report.update(end=now(), other_cpu_percent=average, peak_other_cpu_percent=peak,
                  accepted=average <= 10 and peak <= 20)
    (directory / "load.json").write_text(json.dumps(report, indent=2) + "\n")
    totals = {e: round(json.loads((directory / f"{e}.json").read_text())["total_ms"], 2) for e in engines}
    print(now(), directory, "accepted", report["accepted"], "other CPU mean/peak %",
          round(average, 2), round(peak, 2), "ms", totals, flush=True)
    return report["accepted"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--engines", choices=ENGINES, nargs="+", default=ENGINES)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if len(args.engines) < 2 or len(set(args.engines)) != len(args.engines):
        parser.error("choose at least two distinct engines")
    if args.repeats < 1 or args.threads < 1:
        parser.error("threads and repeats must be positive")
    if json.loads((args.root / "manifest.json").read_text())["scale"] != 10:
        parser.error("expected SF10")
    for index in range(len(args.engines)):
        order = args.engines[index:] + args.engines[:index]
        for schedule in SCHEDULES:
            group = args.out / f"round{index+1}" / schedule
            for attempt in range(1, 6):
                directory = group / f"attempt{attempt}"
                saved = directory / "load.json"
                if saved.exists():
                    previous = json.loads(saved.read_text())
                    if (previous["engines"] != list(order) or previous.get("repeats", 5) != args.repeats
                            or previous.get("threads", 16) != args.threads):
                        parser.error("different settings in saved run, choose a new output directory")
                    if previous["accepted"]:
                        break
                elif run_round(args.root, directory, schedule, order, args.threads, args.repeats):
                    break
            else:
                raise RuntimeError(f"No quiet run for {group} after five attempts")


if __name__ == "__main__":
    main()
