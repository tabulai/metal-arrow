"""Run S0 contracts and incumbent pipelines sequentially and write JSON + Markdown."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import traceback

from .report import ROOT, environment, markdown, statistics_ms

MODULES = {"pandas": "pandas_probe", "graph": "graph_probe", "geo": "geo_probe",
           "interop": "mlx_probe", "memory": "memory_probe", "applications": "application_probe"}


def _failure(name, exc):
    return dict(name=name, status="fail",
                details={"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})


def _fingerprint(env):
    return {
        "sources": {name: item.get("source_sha256") for name, item in env.get("sources", {}).items()},
        "packages": env.get("packages"),
        "workloads": env.get("workload_manifest_sha256"),
        "native_binaries": env.get("native_probe_binaries"),
        "native_build_config": env.get("native_build_config"),
        "metal_cpp_headers": env.get("metal_cpp_headers"),
        "dlpack_header_sha256": env.get("dlpack_header_sha256"),
        "graph_build_evidence": env.get("graph_build_evidence"),
        "application_fixture_sha256": env.get("application_fixture_sha256"),
    }


def _native_validation():
    build = ROOT / ".build/s0"
    if not (build / "ma_contract_test").exists():
        return [dict(name="native_descriptor_contract", status="unavailable",
                     details={"reason": "Configure/build .build/s0 first; see README"})]
    try:
        result = subprocess.run(["ctest", "--test-dir", str(build), "--output-on-failure"],
                                text=True, capture_output=True, timeout=60)
    except OSError as exc:
        return [dict(name="native_descriptor_contract", status="unavailable",
                     details={"reason": str(exc)})]
    except subprocess.TimeoutExpired as exc:
        return [dict(name="native_descriptor_contract", status="fail",
                     details={"reason": str(exc)})]
    return [dict(name="native_descriptor_contract", status="pass" if result.returncode == 0 else "fail",
                 details={"output": result.stdout, "stderr": result.stderr})]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", *MODULES], default="all")
    parser.add_argument("--size", choices=["smoke", "medium", "large"], default="smoke")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--contracts-only", action="store_true")
    parser.add_argument("--allow-unavailable", action="store_true",
                        help="Allow missing optional dependencies; failures always exit nonzero")
    parser.add_argument("--output", type=Path, default=ROOT / "bench/results/s0-latest.json")
    args = parser.parse_args(argv)
    if not 1 <= args.repeat <= 100:
        parser.error("--repeat must be 1..100")
    if args.output.suffix != ".json":
        parser.error("--output must end in .json (a separate .md companion is generated)")
    selected = list(MODULES) if args.suite == "all" else [args.suite]
    report = dict(schema_version=1, stage="S0", created_at=datetime.now(timezone.utc).isoformat(),
                  size=args.size, repeat=args.repeat, contracts={"harness": []}, workloads=[])
    try:
        report["provenance_before"] = _fingerprint(environment(include_gpu=False))
    except Exception as exc:
        report["contracts"]["harness"].append(_failure("environment_before", exc))
    if "interop" in selected:
        report["contracts"]["native"] = _native_validation()
    for suite in selected:
        print(f"S0 {suite}: contracts", flush=True)
        try:
            module = importlib.import_module(f".{MODULES[suite]}", __package__)
        except Exception as exc:
            report["contracts"][suite] = [_failure("suite_import", exc)]
            continue
        try:
            report["contracts"][suite] = module.contracts()
        except Exception as exc:
            report["contracts"][suite] = [_failure("suite_runner", exc)]
        if not args.contracts_only and suite == "applications":
            print(f"S0 applications: pinned real data, {args.repeat} sequential reference iterations", flush=True)
            try:
                results = module.run(args.repeat)
            except Exception as exc:
                results = [dict(id="APPLICATIONS", status="fail", details=_failure("application_runner", exc)["details"])]
            for result in results:
                result["summary_ms"] = statistics_ms(result.get("iterations_ms", []))
                report["workloads"].append(result)
        elif not args.contracts_only and suite not in ("interop", "memory"):
            print(f"S0 {suite}: {args.size}, {args.repeat} sequential reference iterations", flush=True)
            try:
                result = module.workload(args.size, args.repeat)
            except Exception as exc:
                result = dict(id={"pandas": "P1", "graph": "G1", "geo": "GEO1"}[suite],
                              status="fail", details={"error": str(exc), "traceback": traceback.format_exc()})
            result["summary_ms"] = statistics_ms(result.get("iterations_ms", []))
            report["workloads"].append(result)
    if "interop" in selected and not args.contracts_only:
        try:
            from .mlx_probe import physical
            report["physical"] = physical(args.repeat)
        except Exception as exc:
            report["physical"] = _failure("physical_runner", exc)
    try:
        report["environment"] = environment(include_gpu="interop" in selected or "geo" in selected)
        unchanged = report.get("provenance_before") == _fingerprint(report["environment"])
        report["contracts"]["harness"].append(dict(
            name="source_identity_unchanged", status="pass" if unchanged else "fail",
            details={"unchanged": unchanged, "note": "Source/build/package/workload identity checked before and after execution"}))
    except Exception as exc:
        report["contracts"]["harness"].append(_failure("environment_after", exc))
        report["environment"] = {"error": str(exc)}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["process_memory"] = dict(
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        scope="cumulative process high-water; not per-suite live memory or Metal allocation tracking")
    statuses = [x["status"] for xs in report["contracts"].values() for x in xs]
    statuses += [x["status"] for x in report["workloads"]]
    if "physical" in report:
        statuses.append(report["physical"]["status"])
    report["status"] = "fail" if "fail" in statuses else ("unavailable" if "unavailable" in statuses else "pass")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    args.output.with_suffix(".md").write_text(markdown(report))
    print(f"S0 {report['status']}: {args.output}", flush=True)
    return 1 if report["status"] == "fail" else (
        2 if report["status"] == "unavailable" and not args.allow_unavailable else 0)


if __name__ == "__main__":
    raise SystemExit(main())
