#!/usr/bin/env python3
"""Summarize this run's completed benchmark JSON, without running benchmarks.

Run after the suites finish, or during a run for an explicitly partial report:
    python3 -B bench/results/m1-ultra-2026-11-03/summarize.py
By default only comparison.json and comparison.md beside this script are written.
Use --chart to also create comparison-speedup.svg and comparison-speedup.png,
--root DIR for another evidence directory, or --stdout for read-only rendering.
All ratios are reference median / candidate median; above one favors candidate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

GPU = "gpu (metal storage)"
CPU = "native cpu (cpu storage)"
METAL_CPU = "native cpu (metal storage)"
SIZES = ("1M", "16M", "64M")
PRIMITIVES = ("scan_u64", "take_i64", "take_i64_nulls", "sort_k32_positions",
              "sort_k64_positions", "invert_u64")
COLUMNS = ("column_take_i64", "chunked_take_f64", "column_filter_i64",
           "chunked_filter_bool", "chunked_combine_dictionary", "table_take",
           "table_filter", "table_combine", "column_sort_i64",
           "chunked_sort_f64_desc", "chunked_sort_dictionary", "table_sort_2key",
           "chunked_invert_i64")
CAVEATS = [
    "S1 ratios use warm resident wall-clock medians, including native output creation; "
    "input generation, imports/uploads and exports are excluded. They are not end-to-end PyArrow speedups.",
    "S1 native routes use the configured buffer cache; AUTO remains CPU. Native CPU routes are "
    "single-threaded reference implementations. PyArrow uses the recorded installed package and ambient settings.",
    "The standard S1 scripts use three native warmups and one PyArrow warmup, a fixed seed and fixed route order. "
    "Individual samples remain in source JSON. Counts of wins are descriptive, not significance tests.",
    "S1 p95 uses nearest-rank quantiles; pandas-example p95 uses NumPy linear interpolation. "
    "The comparison ratios consistently use medians.",
    "This is a measurement on the user's working machine. Background CPU activity may add contention/noise; "
    "consult the phase logs and aggregate process-load summary. Full process snapshots are retained locally. "
    "No isolation or idle-machine condition is assumed.",
    "S1 PyArrow/NumPy temporary result destruction occurs inside the timer; native result release occurs outside it.",
    "Raw scan is exclusive with an appended total; PyArrow cumulative_sum_checked is inclusive. "
    "Raw sorts return sorted keys plus positions; PyArrow returns positions only. "
    "Raw inversion uses unsigned native output versus a signed PyArrow baseline. These timings are labeled separately.",
    "Primitive scripts check native routes byte for byte but do not verify the PyArrow output in that benchmark. "
    "Column scripts check native equality and record pyarrow_agrees without asserting it; this summary audits that flag.",
    "Chunked dictionary sort has no baseline in the existing harness, which was written for PyArrow 20. "
    "An absent timing alone does not establish that the installed PyArrow version lacks the operation.",
    "Pandas examples compare pandas on the specified dtype backend, not direct PyArrow. Full GPU round trips "
    "include conversion/import/export and context lifecycle in a warmed process. Resident filtering excludes "
    "CPU predicate construction; pandas/full round trips include it.",
    "CSR compares a composition against metal-graph, not PyArrow. metal-graph also creates dangling lists, "
    "degree-bin worklists and huge-row tiles absent from the composition. CSR build-plus-IN numbers below "
    "are sums of separate medians, matching the existing report, not medians of paired sums.",
    "S0 workloads are incumbent pandas/graph/geospatial pipelines and interoperability contracts, not S1 "
    "Metal Arrow versus PyArrow comparisons. Fresh-process profile times include import/setup/checking. "
    "RSS observations and native allocation accounting have different scopes.",
    "Successful output files imply the producer's pre-timing native equality checks completed; this summary "
    "does not rerun those computations. Missing reports or failed commands remain explicit. Historical results "
    "outside the selected directory are never included.",
]


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def ratio(reference, candidate):
    return reference / candidate if number(reference) and number(candidate) and candidate > 0 else None


def median(route):
    return route.get("median_ms") if isinstance(route, dict) else None


def fmt(value, digits=3):
    return f"{value:.{digits}f}" if number(value) else "n/a"


def factor(value):
    return f"{value:.2f}×" if number(value) else "n/a"


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    lines.append("")


def classify(path, data):
    if path.name in ("gpu-primitives.json", "gpu-columns.json", "csr-build.json"):
        return {"gpu-primitives.json": "primitives", "gpu-columns.json": "columns",
                "csr-build.json": "csr"}[path.name]
    if "backend" in data and "cases" in data and "timing_scope" in data:
        return "pandas"
    if data.get("stage") == "S0":
        return "s0-profile" if "suites" in data else "s0"
    if path.name == "run-status.json":
        return "run-status"
    return None


def discover(root):
    records, errors = [], []
    for path in sorted(root.rglob("*.json")):
        if path.name == "comparison.json":
            continue
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
            if not isinstance(data, dict) and path.name != "run-status.json":
                continue
            kind = "run-status" if path.name == "run-status.json" else classify(path, data)
            if kind:
                records.append({"file": path.relative_to(root).as_posix(), "kind": kind,
                                "sha256": hashlib.sha256(raw).hexdigest(), "data": data})
        except (OSError, ValueError) as exc:
            errors.append({"file": path.relative_to(root).as_posix(), "error": str(exc)})
    return records, errors


def primitive_semantics(name):
    if name == "scan_u64":
        return "different work: exclusive+total vs inclusive scan"
    if name.startswith("sort_"):
        return "different outputs: sorted keys+positions vs positions"
    if name == "invert_u64":
        return "logical inversion; uint64 native vs int64 PyArrow"
    return "same logical take; PyArrow equality not checked by this benchmark"


def build_report(records, errors=()):
    report = {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
              "ratio_definition": "reference median / candidate median; above 1 favors candidate",
              "inputs": [], "comparisons": [], "wins_by_size": [], "highlights": [],
              "checks": [], "coverage": {}, "pandas": [], "csr": [], "s0": [],
              "profiles": [], "cold": [], "allocations": [], "run_status": [], "jobs": [],
              "read_errors": list(errors), "methodology_caveats": CAVEATS}
    observed = defaultdict(set)
    for record in records:
        filename, kind, data = record["file"], record["kind"], record["data"]
        if kind == "run-status":
            report["run_status"].append({"file": filename, "data": data})
            if isinstance(data, dict):
                report["jobs"].extend({"status_file": filename, **job} for job in data.get("jobs", [])
                                      if isinstance(job, dict))
            continue
        source = data.get("source", {})
        source_before = source.get("sha256") if isinstance(source, dict) else None
        report["inputs"].append({key: record[key] for key in ("file", "kind", "sha256")} | {
            "created_at": data.get("created_at"), "reps": data.get("reps", data.get("repeat")),
            "warmups": data.get("warmups", 2 if kind == "pandas" else None),
            "options": data.get("options"), "source": source,
            "source_after": data.get("source_after"), "environment": data.get("environment", {})})
        if source_before and "source_after" in data:
            report["checks"].append({"file": filename, "check": "source_hash_unchanged",
                                      "status": "pass" if source_before == data["source_after"] else "fail"})
        for name, value in data.get("cold", {}).items():
            report["cold"].append({"file": filename, "kind": kind, "case": name, **value})
        for value in data.get("allocation", []):
            report["allocations"].append({"file": filename, **value})
        if kind in ("columns", "primitives"):
            for case in data.get("cases", []):
                name = case.get("case", case.get("primitive"))
                routes = case.get("routes", {})
                arrow_name = next((key for key in routes if key.startswith("pyarrow")), None)
                arrow = median(routes.get(arrow_name))
                gpu, cpu, metal_cpu = (median(routes.get(key)) for key in (GPU, CPU, METAL_CPU))
                agreement = case.get("pyarrow_agrees")
                agreement_status = ("missing baseline" if arrow_name is None else
                                    "pass" if agreement is True else "fail" if agreement is False else
                                    "not checked" if kind == "primitives" else "missing check")
                compared = {"file": filename, "suite": kind, "case": name, "size": case.get("size"),
                            "rows": case.get("rows"), "description": case.get("description"),
                            "gpu_ms": gpu, "gpu_p95_ms": routes.get(GPU, {}).get("p95_ms"),
                            "native_cpu_ms": cpu, "native_cpu_metal_storage_ms": metal_cpu,
                            "pyarrow_ms": arrow, "pyarrow_route": arrow_name,
                            "pyarrow_over_gpu": ratio(arrow, gpu), "pyarrow_over_native_cpu": ratio(arrow, cpu),
                            "pyarrow_over_native_cpu_metal_storage": ratio(arrow, metal_cpu),
                            "native_cpu_over_gpu": ratio(cpu, gpu),
                            "pyarrow_agrees": agreement, "agreement_status": agreement_status,
                            "comparison_scope": "same logical work" if kind == "columns" else primitive_semantics(name),
                            "routes": routes, "output_sha256": case.get("output_sha256"),
                            "gpu_after_idle_ms": case.get("gpu_after_idle_ms")}
                report["comparisons"].append(compared)
                observed[kind].add((name, case.get("size")))
                if kind == "columns":
                    report["checks"].append({"file": filename, "case": name, "size": case.get("size"),
                                              "check": "pyarrow_agreement", "status": agreement_status})
        elif kind == "pandas":
            for case in data.get("cases", []):
                gpu = median(case.get("gpu_resident", {}).get("wall"))
                cpu = median(case.get("native_cpu_resident", {}).get("wall"))
                pandas, full = median(case.get("pandas")), median(case.get("gpu_round_trip"))
                report["pandas"].append({"file": filename, "backend": data.get("backend"),
                    **case, "resident_gpu_ms": gpu, "resident_cpu_ms": cpu, "pandas_ms": pandas,
                    "full_gpu_ms": full, "pandas_over_resident_gpu": ratio(pandas, gpu),
                    "pandas_over_full_gpu": ratio(pandas, full)})
                observed["pandas"].add((data.get("backend"), case.get("case"), case.get("input_rows")))
                report["checks"].append({"file": filename, "case": case.get("case"),
                    "check": "pandas_equality", "status": "pass" if case.get("pandas_equal") is True else "fail"})
        elif kind == "csr":
            for case in data.get("cases", []):
                reference = case.get("metal_graph", {})
                build, incoming = median(reference.get("build")), median(reference.get("in"))
                combined = build + incoming if case.get("directed") and number(build) and number(incoming) else build
                routes = case.get("routes", {})
                report["csr"].append({"file": filename, **case, "reference_build_plus_in_ms": combined,
                    "metal_graph_over_gpu": ratio(combined, median(routes.get("gpu"))),
                    "metal_graph_over_gpu_cache_off": ratio(combined, median(routes.get("gpu, cache off")))})
                observed["csr"].add((case.get("graph"), case.get("directed"), case.get("size")))
        elif kind == "s0":
            contracts = [dict(suite=suite, **check) for suite, checks in data.get("contracts", {}).items()
                         for check in checks]
            report["s0"].append({"file": filename, "size": data.get("size"), "status": data.get("status"),
                "contract_counts": dict(Counter(check.get("status", "unknown") for check in contracts)),
                "contract_issues": [check for check in contracts if check.get("status") != "pass"],
                "workloads": data.get("workloads", []), "physical": data.get("physical"),
                "process_memory": data.get("process_memory")})
            observed["s0"].add(data.get("size"))
        elif kind == "s0-profile":
            report["profiles"].append({"file": filename, "size": data.get("size"), "status": data.get("status"),
                "processes": data.get("processes"), "suites": data.get("suites", {}),
                "harness_errors": data.get("harness_errors", []),
                "source_identity_unchanged": data.get("source_identity_unchanged")})
            observed["s0-profile"].add(data.get("size"))
    expected = {"primitives": {(name, size) for name in PRIMITIVES for size in SIZES},
                "columns": {(name, size) for name in COLUMNS for size in SIZES},
                "csr": {(kind, directed, size) for kind in ("uniform", "skewed")
                        for directed in (True, False) for size in SIZES},
                "pandas": {(backend, name, rows) for backend in ("arrow", "nullable")
                           for name in ("take", "filter", "sort") for rows in (1024, 1000000)},
                "s0": {"smoke", "medium", "large"}, "s0-profile": {"medium", "large"}}
    report["coverage"] = {kind: {"expected": len(wanted), "observed_expected": len(wanted & observed[kind]),
                                "missing": sorted(wanted - observed[kind], key=str)}
                          for kind, wanted in expected.items()}
    groups = defaultdict(list)
    for comparison in report["comparisons"]:
        groups[(comparison["file"], comparison["suite"], comparison["size"])].append(comparison)
    for (filename, suite, size), cases in sorted(groups.items()):
        # Primitives remain a separately labeled timing count; no equality claim.
        usable = [case for case in cases if number(case["pyarrow_over_gpu"])
                  and (suite == "primitives" or case["pyarrow_agrees"] is True)]
        report["wins_by_size"].append({"file": filename, "suite": suite, "size": size,
            "scope": "verified logical comparisons" if suite == "columns" else "timing only; differing semantics",
            "eligible": len(usable), "gpu_wins": sum(c["pyarrow_over_gpu"] > 1 for c in usable),
            "pyarrow_wins": sum(c["pyarrow_over_gpu"] < 1 for c in usable),
            "ties": sum(c["pyarrow_over_gpu"] == 1 for c in usable),
            "native_cpu_wins": sum(number(c["pyarrow_over_native_cpu"]) and c["pyarrow_over_native_cpu"] > 1 for c in usable),
            "missing_baseline": sum(c["pyarrow_route"] is None for c in cases),
            "failed_or_missing_equality": sum(c["agreement_status"] in ("fail", "missing check") for c in cases)})
    verified = [case for case in report["comparisons"] if case["suite"] == "columns"
                and case["pyarrow_agrees"] is True and number(case["pyarrow_over_gpu"])]
    if verified:
        for label, case in (("highest_gpu_ratio", max(verified, key=lambda c: c["pyarrow_over_gpu"])),
                            ("lowest_gpu_ratio", min(verified, key=lambda c: c["pyarrow_over_gpu"]))):
            report["highlights"].append({"kind": label, **{key: case[key] for key in
                ("file", "case", "size", "gpu_ms", "pyarrow_ms", "pyarrow_over_gpu")}})
    report["complete_planned_coverage"] = all(not value["missing"] for value in report["coverage"].values())
    report["job_status_counts"] = dict(Counter(job.get("status", "unknown") for job in report["jobs"]))
    return report


def markdown(report):
    lines = ["# Metal Arrow benchmark comparison", "",
             f"Generated {report['generated_at']}. " +
             ("All planned benchmark cases have output records." if report["complete_planned_coverage"] else
              "**Partial report: some planned benchmark output records are missing.**"), "",
             "Ratios are reference median / candidate median: **above 1× favors Metal Arrow**. "
             "Times are milliseconds. Counts indicate observed median wins, not statistical significance."]
    for highlight in report["highlights"]:
        label = "Largest" if highlight["kind"] == "highest_gpu_ratio" else "Smallest"
        lines += ["", f"{label} verified column-suite PyArrow/GPU ratio: **{factor(highlight['pyarrow_over_gpu'])}** "
                  f"for `{highlight['case']}` at {highlight['size']} rows "
                  f"(GPU {fmt(highlight['gpu_ms'])} ms; PyArrow {fmt(highlight['pyarrow_ms'])} ms)."]
    failed_jobs = [job for job in report["jobs"] if job.get("status") in ("fail", "failed")
                   or (number(job.get("returncode")) and job["returncode"] != 0)]
    if failed_jobs:
        lines += ["", "**Commands with failures:** " + ", ".join(f"`{v.get('name', '?')}`" for v in failed_jobs)
                  + ". See the preserved logs and status table below; these failures are not treated as passes."]
    for entry in report["run_status"]:
        data = entry["data"]
        if entry["file"].startswith("pandas3-replay/") and data.get("finished") and data.get("jobs") \
                and all(job.get("returncode") == 0 for job in data["jobs"]):
            versions = data.get("packages", {})
            lines += ["", f"**Compatibility replay passed:** all {len(data['jobs'])} commands in the separate "
                      f"pandas {versions.get('pandas', '?')} environment passed, including the previously failing "
                      "S0 tests, workloads and profiles. Original failures remain preserved above. "
                      f"PyArrow stayed at {versions.get('pyarrow', '?')}; the main S1/pandas benchmark environment "
                      "and its timings were unchanged. See [run summary](README.md) for the dtype diagnosis."]
    if report.get("chart"):
        lines += ["", f"![Verified column-suite PyArrow/GPU ratios]({report['chart']['png']})"]
    lines += ["", "## Coverage and run status"]
    table(lines, ["Suite", "Expected cases/size runs", "Observed", "Missing"],
          [(kind, value["expected"], value["observed_expected"], len(value["missing"]))
           for kind, value in report["coverage"].items()])
    for kind, value in report["coverage"].items():
        if value["missing"]:
            lines.append(f"- {kind} missing: `{value['missing']}`")
    for entry in report["run_status"]:
        lines += ["", f"Command/run status and complete commands: [{entry['file']}]({entry['file']})."]
    if report["jobs"]:
        table(lines, ["Job", "Status", "Exit", "Elapsed seconds", "Log"],
              [(v.get("name", "?"), v.get("status", "unknown"), v.get("returncode", "—"),
                fmt(v.get("elapsed_seconds"), 1), f"[log]({v['log']})" if v.get("log") else "—")
               for v in report["jobs"]])
    if not report["run_status"]:
        lines += ["", "No run-status.json is present; command exit statuses are not inferred from missing files."]
    if report["read_errors"]:
        lines += ["", "JSON read errors:", "", "```json", json.dumps(report["read_errors"], indent=2), "```"]
    issues = [check for check in report["checks"] if check["status"] not in ("pass", "missing baseline")]
    lines += ["", f"Explicit source/equality check issues: **{len(issues)}**. "
              "Missing PyArrow baselines are listed separately in the comparison tables."]
    if issues:
        table(lines, ["File", "Case", "Size", "Check", "Status"],
              [(v["file"], v.get("case", "—"), v.get("size", "—"), v["check"], v["status"]) for v in issues])
    lines += ["", "## Wins by size"]
    table(lines, ["Source", "Suite", "Size", "Eligible", "GPU wins", "PyArrow wins", "CPU wins", "No baseline", "Scope"],
          [(v["file"], v["suite"], v["size"], v["eligible"], v["gpu_wins"], v["pyarrow_wins"],
            v["native_cpu_wins"], v["missing_baseline"], v["scope"]) for v in report["wins_by_size"]])
    for suite, title in (("columns", "Column, chunk and table comparisons"), ("primitives", "Raw primitive comparisons")):
        lines += ["", f"## {title}"]
        table(lines, ["Case", "Size", "GPU ms (p95)", "CPU ms", "CPU/Metal storage ms", "PyArrow ms",
                      "PyArrow/GPU", "PyArrow/CPU", "Equality / scope", "Source"],
              [(v["case"], v["size"], f"{fmt(v['gpu_ms'])} ({fmt(v['gpu_p95_ms'])})",
                fmt(v["native_cpu_ms"]), fmt(v["native_cpu_metal_storage_ms"]), fmt(v["pyarrow_ms"]),
                factor(v["pyarrow_over_gpu"]), factor(v["pyarrow_over_native_cpu"]),
                v["agreement_status"] + ("; " + v["comparison_scope"] if suite == "primitives" else ""),
                f"[JSON]({v['file']})") for v in report["comparisons"] if v["suite"] == suite])
    lines += ["", "## Pandas end-to-end controls", "",
              "These compare pandas on Arrow or nullable dtypes; the reference is not a direct PyArrow API call."]
    table(lines, ["Backend", "Case", "Rows", "Pandas ms", "Resident CPU ms", "Resident GPU ms", "Full GPU ms",
                  "Pandas/resident GPU", "Pandas/full GPU", "Equal", "Source"],
          [(v["backend"], v["case"], v["input_rows"], fmt(v["pandas_ms"]), fmt(v["resident_cpu_ms"]),
            fmt(v["resident_gpu_ms"]), fmt(v["full_gpu_ms"]), factor(v["pandas_over_resident_gpu"]),
            factor(v["pandas_over_full_gpu"]), v.get("pandas_equal"), f"[JSON]({v['file']})") for v in report["pandas"]])
    lines += ["", "## CSR composition against metal-graph"]
    table(lines, ["Graph", "Size", "Directed", "Graph build+IN ms", "CPU ms", "GPU ms", "GPU cache off ms",
                  "Graph/GPU", "Graph/GPU cache off", "Source"],
          [(v["graph"], v["size"], v["directed"], fmt(v["reference_build_plus_in_ms"]),
            fmt(median(v["routes"].get("cpu"))), fmt(median(v["routes"].get("gpu"))),
            fmt(median(v["routes"].get("gpu, cache off"))), factor(v["metal_graph_over_gpu"]),
            factor(v["metal_graph_over_gpu_cache_off"]), f"[JSON]({v['file']})") for v in report["csr"]])
    lines += ["", "## Cold, idle and allocation controls"]
    table(lines, ["Suite", "Case", "First GPU ms", "Second GPU ms", "Source"],
          [(v["kind"], v["case"], fmt(v.get("first_ms")), fmt(v.get("second_ms")),
            f"[JSON]({v['file']})") for v in report["cold"]])
    table(lines, ["Primitive", "Size", "GPU after idle ms", "Warm GPU ms"],
          [(v["case"], v["size"], ", ".join(fmt(x) for x in v["gpu_after_idle_ms"]), fmt(v["gpu_ms"]))
           for v in report["comparisons"] if v.get("gpu_after_idle_ms")])
    table(lines, ["Storage", "MiB", "Median ms", "GB/s", "Source"],
          [(v.get("storage"), v.get("mib"), fmt(v.get("median_ms")), fmt(v.get("gb_per_s"), 1),
            f"[JSON]({v['file']})") for v in report["allocations"]])
    lines += ["", "## S0 incumbent workloads and profiles"]
    for record in report["s0"]:
        lines += ["", f"[{record['file']}]({record['file']}): **{record['status']}**, "
                  f"contract counts `{record['contract_counts']}`."]
        table(lines, ["Workload", "Rows", "Status", "Median ms", "p95 ms"],
              [(v.get("id"), v.get("rows", "—"), v.get("status"), fmt(v.get("summary_ms", {}).get("median")),
                fmt(v.get("summary_ms", {}).get("p95"))) for v in record["workloads"]])
        for issue in record["contract_issues"]:
            lines.append(f"- {issue['suite']}/{issue.get('name')}: **{issue.get('status')}**; "
                         f"{cell(json.dumps(issue.get('details', {}), ensure_ascii=False))}")
    table(lines, ["Profile source", "Size", "Suite", "Status", "Processes", "Process median ms", "Peak RSS GiB", "Checksums consistent"],
          [(f"[JSON]({record['file']})", record["size"], name, value.get("status"), record["processes"],
            fmt(value.get("process_wall_summary_ms", {}).get("median")),
            fmt(value["peak_rss_bytes"] / (1 << 30)) if number(value.get("peak_rss_bytes")) else "n/a",
            value.get("output_checksums_consistent"))
           for record in report["profiles"] for name, value in record["suites"].items()])
    for record in report["profiles"]:
        if record["status"] != "pass" or record["harness_errors"] or record["source_identity_unchanged"] is not True:
            lines.append(f"- Profile `{record['file']}`: **{record['status']}**; "
                         f"source identity unchanged: {record['source_identity_unchanged']}; "
                         f"harness errors: {cell(record['harness_errors'])}.")
    lines += ["", "## Provenance", "",
              "The companion comparison.json includes full environment/source records and every route's original samples. "
              "Original evidence files are linked below; their SHA-256 hashes are in comparison.json."]
    table(lines, ["Source", "Hardware", "OS / platform", "Python", "Packages", "Reps", "Warmups", "Library SHA-256"],
          [(f"[{v['file']}]({v['file']})", v["environment"].get("hardware", v["environment"].get("machine", "recorded in JSON")),
            v["environment"].get("os", v["environment"].get("platform", "?")), v["environment"].get("python", "?"),
            ", ".join(f"{k} {value}" for k, value in v["environment"].get("packages", {}).items() if value),
            v["reps"], v["warmups"], v["environment"].get("library_sha256", "—")) for v in report["inputs"]])
    lines += ["", "## Methodology and limits", ""] + [f"- {note}" for note in report["methodology_caveats"]]
    return "\n".join(lines) + "\n"


def chart(report, destination):
    """Optional static plot; import Matplotlib only when requested and data exist."""
    cases = [value for value in report["comparisons"] if value["suite"] == "columns"
             and value["pyarrow_agrees"] is True and number(value["pyarrow_over_gpu"])
             and value["pyarrow_over_gpu"] > 0]
    if not cases:
        return {"status": "unavailable", "reason": "No verified column/PyArrow comparisons are present."}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"status": "unavailable", "reason": f"Optional matplotlib dependency unavailable: {exc}"}
    groups = sorted({(value["file"], value["case"]) for value in cases},
                    key=lambda item: (item[0], COLUMNS.index(item[1]) if item[1] in COLUMNS else len(COLUMNS), item[1]))
    multiple_sources = len({value["file"] for value in cases}) > 1
    labels = [(Path(filename).parent.name + ": " if multiple_sources else "") + name
              for filename, name in groups]
    indexed = {(value["file"], value["case"], value["size"]): value for value in cases}
    sizes = [size for size in SIZES if any(value["size"] == size for value in cases)]
    colors = ("#0072B2", "#D55E00", "#009E73")
    height = max(5.0, len(groups) * 0.62 + 1.7)
    fig, ax = plt.subplots(figsize=(13, height), layout="constrained")
    for index, size in enumerate(sizes):
        offset = (index - (len(sizes) - 1) / 2) * 0.23
        labeled = False
        for position, (filename, name) in enumerate(groups):
            value = indexed.get((filename, name, size))
            if value is None:
                continue
            speedup, y = value["pyarrow_over_gpu"], position + offset
            ax.barh(y, speedup - 1, left=1, height=0.20, color=colors[index], alpha=0.8,
                    label=size + " rows" if not labeled else None)
            ax.scatter([speedup], [y], s=15, color=colors[index], zorder=3)
            ax.annotate(f"{speedup:.2f}×", (speedup, y), xytext=(5 if speedup >= 1 else -5, 0),
                        textcoords="offset points", va="center", ha="left" if speedup >= 1 else "right",
                        fontsize=8, color=colors[index])
            labeled = True
    ratios = [value["pyarrow_over_gpu"] for value in cases]
    ax.set_xscale("log", base=2)
    ax.set_xlim(min(0.8, min(ratios) / 1.5), max(1.2, max(ratios) * 1.5))
    exponents = range(math.floor(math.log2(min(0.8, min(ratios) / 1.5))),
                      math.ceil(math.log2(max(1.2, max(ratios) * 1.5))) + 1)
    ticks = [2 ** exponent for exponent in exponents]
    ax.set_xticks(ticks, [f"{value:g}×" for value in ticks])
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(1, color="#424242", linestyle="--", linewidth=1)
    ax.grid(axis="x", which="major", color="#d5dce4", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("PyArrow median / forced GPU median  ·  above 1× favors Metal Arrow  ·  log scale")
    env = next((value["environment"] for value in report["inputs"] if value["kind"] == "columns"), {})
    host = env.get("hardware", "Recorded host")
    version = env.get("packages", {}).get("pyarrow", "?")
    reps = sorted({str(value.get("reps")) for value in report["inputs"] if value["kind"] == "columns"})
    ax.set_title(f"Metal Arrow GPU vs PyArrow {version} — {host}\n"
                 f"Verified column results · {', '.join(reps)} measured calls · warm resident operations; imports/exports excluded",
                 loc="left", pad=20, fontsize=12)
    ax.legend(loc="lower right", title="Input size", framealpha=0.95)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    paths = {suffix: destination / f"comparison-speedup.{suffix}" for suffix in ("svg", "png")}
    for suffix, path in paths.items():
        fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)
    return {"status": "pass", "verified_points": len(cases), **{key: path.name for key, path in paths.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--stdout", action="store_true", help="render Markdown without writing any files")
    parser.add_argument("--chart", action="store_true", help="also write a static SVG/PNG of verified column speedups")
    args = parser.parse_args()
    records, errors = discover(args.root.resolve())
    report = build_report(records, errors)
    if args.chart and not args.stdout:
        result = chart(report, args.root)
        if result["status"] == "pass":
            report["chart"] = result
        else:
            report["chart_status"] = result
            print(result["reason"])
    rendered = markdown(report)
    if args.stdout:
        print(rendered, end="")
    else:
        (args.root / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (args.root / "comparison.md").write_text(rendered)
        print(f"Wrote {args.root / 'comparison.md'} and {args.root / 'comparison.json'} "
              f"from {len(records)} evidence records; planned coverage "
              f"{'complete' if report['complete_planned_coverage'] else 'partial'}.")


if __name__ == "__main__":
    main()
