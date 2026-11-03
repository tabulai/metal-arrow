"""Run fresh-process S0 baselines under explicit observation budgets.

No production allocator or kernel is implemented here. Cold wall time includes
Python/import/fixture/oracle/provenance overhead; internal pipeline time remains
separate. The driver never subtracts these costs or calls this a speedup.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

from .report import ROOT, environment, statistics_ms
from .run import _fingerprint

POLICY = ROOT / "bench/workloads/s0-profile-policy.json"
MODULES = {"pandas": "pandas_probe", "graph": "graph_probe", "geo": "geo_probe",
           "applications": "application_probe"}


def _allocator_counters():
    result = {"graph_allocator_peak_bytes": None}
    if "pyarrow" in sys.modules:
        import pyarrow as pa
        pool = pa.default_memory_pool()
        result["arrow_pool"] = dict(live_bytes=pool.bytes_allocated(), peak_bytes=pool.max_memory(),
                                    backend=pool.backend_name)
    if "mlx.core" in sys.modules:
        import mlx.core as mx
        result["mlx"] = dict(active_bytes=mx.get_active_memory(), cache_bytes=mx.get_cache_memory(),
                             peak_bytes=mx.get_peak_memory())
    result["scope"] = "allocator-specific, overlapping observations; foreign/native graph memory remains a gap"
    return result


def worker(suite, size, output):
    start = time.perf_counter()
    report = dict(status="fail", suite=suite, results=[], peak_rss_bytes=None)
    try:
        module = importlib.import_module(f".{MODULES[suite]}", __package__)
        report["results"] = module.run(1) if suite == "applications" else [module.workload(size, 1)]
        report["status"] = _aggregate([r["status"] for r in report["results"]])
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss*1024
        report["allocator_counters"] = _allocator_counters()
    except Exception as exc:
        report.update(status="fail", failure=f"{type(exc).__name__}: {exc}")
    report["worker_body_ms"] = (time.perf_counter() - start) * 1000
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return _exit_code(report["status"])


def _aggregate(statuses):
    if not statuses or any(s not in ("pass", "fail", "unavailable") for s in statuses) or "fail" in statuses:
        return "fail"
    return "unavailable" if "unavailable" in statuses else "pass"


def _exit_code(status):
    return {"pass": 0, "fail": 1, "unavailable": 2}[status]


def _positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _stop_worker(process):
    """Only signal/reap the Popen child created by this invocation."""
    try:
        process.terminate()
    except ProcessLookupError:
        pass  # The child may have exited between the sample and termination.
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def _checksums(run):
    records = run.get("results")
    if not isinstance(records, list) or not records:
        return None
    pairs = []
    for item in records:
        if not isinstance(item, dict):
            return None
        checksum, name = item.get("output_sha256"), item.get("id")
        if not isinstance(name, str) or not name or not isinstance(checksum, str) or len(checksum) != 64:
            return None
        if any(c not in "0123456789abcdef" for c in checksum):
            return None
        pairs.append((name, checksum))
    return pairs if len({name for name, _ in pairs}) == len(pairs) else None


def run_worker(suite, size, budget, timeout, interval):
    with tempfile.TemporaryDirectory(prefix="ma-s0-worker-") as folder:
        result_file = Path(folder) / "result.json"
        stdout, stderr = Path(folder)/"stdout", Path(folder)/"stderr"
        start = time.perf_counter()
        sampled_peak = None
        reason = None
        process = None
        cleanup_error = None
        with stdout.open("w") as out, stderr.open("w") as err:
            try:
                _positive_number(budget, "RSS budget")
                _positive_number(timeout, "worker timeout")
                _positive_number(interval, "RSS sampling interval")
                process = subprocess.Popen([sys.executable, "-B", "-m", "bench.s0.profile",
                                            "--worker", suite, "--size", size, "--output", str(result_file)],
                                           stdout=out, stderr=err, cwd=ROOT)
                while process.poll() is None:
                    ps = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)],
                                        text=True, capture_output=True, timeout=5)
                    if ps.returncode == 0 and ps.stdout.strip():
                        rss = int(ps.stdout.strip())*1024
                        if rss < 0:
                            raise ValueError("RSS sampler returned a negative byte count")
                        sampled_peak = max(sampled_peak or 0, rss)
                    if sampled_peak is not None and sampled_peak > budget:
                        reason = "sampled RSS exceeded the declared observation budget"
                    elif time.perf_counter() - start > timeout:
                        reason = "worker timed out"
                    if reason:
                        break
                    time.sleep(interval)
            except Exception as exc:
                reason = f"worker infrastructure failure: {type(exc).__name__}: {exc}"
            finally:
                if reason and process is not None:
                    try:
                        _stop_worker(process)
                    except Exception as exc:
                        cleanup_error = f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - start)*1000
        report = {"status": "fail", "results": []}
        try:
            if result_file.exists():
                parsed = json.loads(result_file.read_text())
                if not isinstance(parsed, dict) or not isinstance(parsed.get("results"), list):
                    raise ValueError("worker report has an invalid envelope")
                report = parsed
                expected = _aggregate([r.get("status") for r in report["results"] if isinstance(r, dict)])
                if len([r for r in report["results"] if isinstance(r, dict)]) != len(report["results"]):
                    raise ValueError("worker results contain non-record values")
                # Infrastructure/measurement errors can fail an otherwise-correct
                # workload. Preserve its successful result records in that case.
                status = report.get("status")
                if status not in ("pass", "fail", "unavailable") or (status != "fail" and status != expected):
                    raise ValueError("worker envelope and result statuses disagree")
                if report["status"] == "pass" and _checksums(report) is None:
                    raise ValueError("passing worker is missing valid output checksums")
            else:
                reason = reason or "worker produced no result report"
        except Exception as exc:
            reason = reason or f"invalid worker report: {type(exc).__name__}: {exc}"
            report = {"status": "fail", "results": [], "invalid_worker_report": report}
        recorded_peak = report.get("peak_rss_bytes")
        if recorded_peak is not None and (isinstance(recorded_peak, bool) or not isinstance(recorded_peak, int) or recorded_peak < 0):
            reason = reason or "invalid worker high-water RSS"
            recorded_peak = None
        peaks = [p for p in (sampled_peak, recorded_peak) if p is not None]
        measured_peak = max(peaks) if peaks else None
        if measured_peak is not None and measured_peak > budget:
            reason = reason or "worker high-water RSS exceeded the declared observation budget"
        if measured_peak is None:
            reason = reason or "no worker RSS observation available"
        returncode = process.returncode if process is not None else None
        report.update(process_wall_ms=elapsed, sampled_peak_rss_bytes=sampled_peak,
                      peak_rss_bytes=measured_peak, rss_limit_bytes=budget,
                      process_exit_code=returncode, stdout=stdout.read_text(), stderr=stderr.read_text())
        if cleanup_error:
            report["cleanup_error"] = cleanup_error
        unavailable_exit = report.get("status") == "unavailable" and returncode == 2
        if reason or (returncode != 0 and not unavailable_exit):
            report.update(status="fail", failure=reason or "worker returned a nonzero exit code")
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["smoke", "medium", "large"], default="medium")
    parser.add_argument("--worker", choices=list(MODULES))
    parser.add_argument("--suite", choices=["all", *MODULES], default="all")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT/"bench/results/s0-process-profile.json")
    args = parser.parse_args(argv)
    if args.output.suffix != ".json" or not 1 <= args.processes <= 20:
        parser.error("Use a .json output and 1..20 fresh processes")
    if args.worker:
        return worker(args.worker, args.size, args.output)
    selected = list(MODULES) if args.suite == "all" else [args.suite]
    report = dict(schema_version=1, created_at=datetime.now(timezone.utc).isoformat(), stage="S0",
                  size=args.size, processes=args.processes, suites={}, harness_errors=[])
    policy = None
    try:
        raw_policy = POLICY.read_bytes()
        policy = json.loads(raw_policy)
        report.update(policy=policy, policy_sha256=hashlib.sha256(raw_policy).hexdigest())
        for value, name in ((policy["sizes"][args.size]["process_rss_limit_bytes"], "RSS budget"),
                            (policy["worker_timeout_seconds"], "worker timeout"),
                            (policy["rss_sampling_interval_ms"], "RSS sampling interval")):
            _positive_number(value, name)
    except Exception as exc:
        report["harness_errors"].append(f"policy: {type(exc).__name__}: {exc}")
        policy = None
    try:
        report["provenance_before"] = _fingerprint(environment(False))
    except Exception as exc:
        report["harness_errors"].append(f"environment before: {type(exc).__name__}: {exc}")
    for suite in selected if policy is not None else []:
        print(f"S0 fresh processes: {suite} x {args.processes}", flush=True)
        runs = []
        for _ in range(args.processes):
            try:
                run = run_worker(suite, args.size, policy["sizes"][args.size]["process_rss_limit_bytes"],
                                 policy["worker_timeout_seconds"], policy["rss_sampling_interval_ms"]/1000)
            except Exception as exc:
                run = dict(status="fail", results=[], peak_rss_bytes=None, process_wall_ms=None,
                           failure=f"driver failure: {type(exc).__name__}: {exc}")
            runs.append(run)
        hashes = [_checksums(run) for run in runs]
        consistent = bool(hashes and hashes[0] is not None) and all(x == hashes[0] for x in hashes)
        status = _aggregate([r["status"] for r in runs])
        if status == "pass" and not consistent:
            status = "fail"
        peaks = [r["peak_rss_bytes"] for r in runs if r.get("peak_rss_bytes") is not None]
        report["suites"][suite] = dict(
            runs=runs, output_checksums_consistent=consistent,
            status=status,
            process_wall_summary_ms=statistics_ms([r["process_wall_ms"] for r in runs
                                                  if r.get("process_wall_ms") is not None]),
            peak_rss_bytes=max(peaks) if peaks else None)
    report["source_identity_unchanged"] = False
    try:
        report["environment"] = environment(False)
        report["source_identity_unchanged"] = ("provenance_before" in report and
            _fingerprint(report["environment"]) == report["provenance_before"])
    except Exception as exc:
        report["harness_errors"].append(f"environment after: {type(exc).__name__}: {exc}")
    report["status"] = _aggregate([s["status"] for s in report["suites"].values()])
    if report["harness_errors"] or not report["source_identity_unchanged"]:
        report["status"] = "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# S0 fresh-process and memory observations", "",
             f"Status: **{report['status']}**. Size: {args.size}. Processes per suite: {args.processes}.", "",
             "Process wall time includes Python startup/imports, input construction, oracle checks, "
             "provenance and RSS polling. Internal pipeline samples are separate in JSON. "
             "This is cold-process overhead evidence, not a speedup claim.", "",
             "| Suite | Status | Median process ms | Peak worker RSS MiB |", "|---|---|---:|---:|"]
    for suite, item in report["suites"].items():
        median = item["process_wall_summary_ms"].get("median")
        ms = "—" if median is None else f"{median:.3f}"
        rss = "—" if item["peak_rss_bytes"] is None else f"{item['peak_rss_bytes']/1048576:.1f}"
        lines.append(f"| {suite} | {item['status']} | {ms} | {rss} |")
    lines += ["", "RSS limits are observation/termination budgets. They do not implement GPU allocation "
              "admission, and overlapping Arrow/MLX/RSS counters must not be summed. Native shared "
              "allocation and reservation contracts are tested separately in the main S0 runner.", ""]
    failures = report["harness_errors"] + [
        f"{suite}: {r['failure']}" for suite, item in report["suites"].items()
        for r in item["runs"] if r.get("failure")]
    if failures:
        lines += ["## Failed checks", ""] + [f"- {failure}" for failure in failures]
    args.output.with_suffix(".md").write_text("\n".join(lines))
    print(f"S0 process profile {report['status']}: {args.output}", flush=True)
    return _exit_code(report["status"])


if __name__ == "__main__":
    raise SystemExit(main())
