"""Source identity and transparent, dependency-light S0 reporting."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def command(args, cwd=None):
    try:
        result = subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=30)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(directory):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        return {"path": str(directory), "available": False}
    listing = command(["rg", "--files", "--hidden", "--no-ignore", "-g", "!.git", "-g", "!.build",
                       "-g", "!build", "-g", "!.venv*", "-g", "!venv", "-g", "!__pycache__",
                       "-g", "!.claude", "-g", "!.codex", "-g", "!wheel-provenance",
                       "-g", "!bench/results", "-g", "!third_party", "-g", "!*.egg-info",
                       "-g", "!docs", "-g", "!bench/compatibility"], directory)
    if listing is None:
        # Portable fallback for clean validation Macs without ripgrep installed.
        excluded = {".git", ".build", "build", "venv", "__pycache__", ".claude",
                    ".codex", "wheel-provenance", "third_party", "docs"}
        found = []
        for base, folders, files in os.walk(directory):
            folders[:] = sorted(x for x in folders if x not in excluded
                                and not x.startswith(".venv") and not x.endswith(".egg-info"))
            relative_base = Path(base).relative_to(directory)
            if relative_base.parts[:2] in (("bench", "results"), ("bench", "compatibility")):
                folders[:] = []
                continue
            found.extend(str(relative_base / name) for name in files)
        listing = "\n".join(found)
    suffixes = {".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".metal", ".toml", ".json", ".txt"}
    entries = {}
    for relative in sorted(listing.splitlines()):
        path = directory / relative
        if path.is_file() and path.suffix in suffixes:
            entries[relative] = sha256(path)
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    status = command(["git", "status", "--porcelain", "--untracked-files=all", "--", "."], directory)
    return {
        "path": str(directory), "available": True,
        "git_root": command(["git", "rev-parse", "--show-toplevel"], directory),
        "git_head": command(["git", "rev-parse", "HEAD"], directory),
        "dirty": bool(status) if status is not None else None,
        "source_sha256": digest, "file_count": len(entries),
        "files": entries,
        "identity_note": "Working-source digest is authoritative for dirty/shared-parent checkouts. "
                         "Docs, results, build output, environments and third_party are excluded. "
                         "Native dependencies and binaries are hashed separately.",
    }


def environment(include_gpu=False):
    versions = {}
    for name in ("numpy", "pandas", "pyarrow", "mlx", "geopandas", "shapely",
                 "geoarrow-pyarrow", "metal-graph", "mlx-geospatial", "nanobind"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    out = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
               machine=platform.machine(), os=command(["sw_vers"]),
               compiler=command(["xcrun", "clang++", "--version"]),
               xcode=command(["xcodebuild", "-version"]), packages=versions)
    out["thread_environment"] = {name: os.environ.get(name) for name in
                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                 "VECLIB_MAXIMUM_THREADS", "MG_FORCE_CPU")}
    out["sources"] = {
        "metal_arrow": source_identity(ROOT),
        "metal_graph": source_identity(os.environ.get("MA_S0_GRAPH_SOURCE", ROOT.parent / "metal-graph")),
        "mlx_geospatial": source_identity(os.environ.get("MA_S0_GEOSPATIAL_SOURCE", ROOT.parent / "mlx-spatial")),
    }
    out["workload_manifest_sha256"] = {
        p.name: sha256(p) for p in sorted((ROOT / "bench/workloads").glob("*.json"))
    }
    out["application_fixture_sha256"] = {
        str(p.relative_to(ROOT/"bench/data")): sha256(p)
        for p in sorted((ROOT/"bench/data").rglob("*"))
        if p.is_file() and p.suffix in (".csv", ".geojson", ".json")
    }
    native_dir = Path(os.environ.get("MA_S0_NATIVE_DIR", ROOT / ".build/s0/python"))
    out["native_probe_binaries"] = {str(p): sha256(p) for p in native_dir.glob("_ma_s0_native*.so")}
    graph_evidence = Path(os.environ.get("MA_S0_GRAPH_PROVENANCE", ROOT/".build/s0-graph/provenance.json"))
    if graph_evidence.is_file():
        out["graph_build_evidence"] = {"path": str(graph_evidence), "sha256": sha256(graph_evidence)}
    else:
        out["graph_build_evidence"] = None
    cache = ROOT / ".build/s0/CMakeCache.txt"
    build_keys = {"CMAKE_BUILD_TYPE", "CMAKE_OSX_DEPLOYMENT_TARGET", "CMAKE_CXX_FLAGS",
                  "CMAKE_CXX_FLAGS_RELWITHDEBINFO", "MA_METAL_CPP_DIR", "Python_EXECUTABLE",
                  "MA_S0_METAL_PROBE"}
    build = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if ":" in line and "=" in line and line.split(":", 1)[0] in build_keys:
                key_type, value = line.split("=", 1)
                build[key_type.split(":", 1)[0]] = value
    out["native_build_config"] = build
    out["cmake_version"] = command(["cmake", "--version"])
    headers = Path(os.environ.get("MA_METAL_CPP_DIR", build.get(
        "MA_METAL_CPP_DIR", ROOT.parent / "metal-graph/third_party/metal-cpp")))
    header_entries = {str(p.relative_to(headers)): sha256(p) for p in sorted(headers.rglob("*.hpp"))}
    out["metal_cpp_headers"] = {
        "path": str(headers), "file_count": len(header_entries),
        "sha256": hashlib.sha256(json.dumps(header_entries, sort_keys=True).encode()).hexdigest()
        if header_entries else None,
    }
    try:
        import pyarrow as pa
        out["dlpack_header_sha256"] = sha256(Path(pa.get_include()) / "arrow/c/dlpack_abi.h")
        out["arrow_cpu_count"] = pa.cpu_count()
        out["arrow_io_thread_count"] = pa.io_thread_count()
    except ImportError:
        pass
    if include_gpu:
        try:
            import mlx.core as mx
            out["metal_device"] = mx.device_info()
        except Exception as exc:
            out["metal_device_error"] = str(exc)
    return out


def statistics_ms(values):
    if not values:
        return {}
    values = sorted(values)
    return dict(count=len(values), median=statistics.median(values),
                p95=values[max(0, math.ceil(0.95 * len(values)) - 1)],
                minimum=values[0], maximum=values[-1],
                stdev=statistics.stdev(values) if len(values) > 1 else 0)


def markdown(report):
    lines = ["# Metal Arrow S0 evidence", "",
             f"Generated: {report['created_at']}. Size: **{report['size']}**. "
             f"Overall: **{report['status']}**.", "",
             "Reference pipelines and feasibility probes only. No accelerated backend or speedup "
             "is claimed. Timing includes the materialization boundaries described in each manifest.",
             "", "## Contracts", "", "| Suite | Contract | Status |",
             "|---|---|---|"]
    for suite, records in report["contracts"].items():
        for record in records:
            lines.append(f"| {suite} | {record['name']} | {record['status']} |")
    lines += ["", "## Incumbent baselines", "",
              "| Workload | Status | Rows | Iterations | Median ms | p95 ms |",
              "|---|---|---:|---:|---:|---:|"]
    for result in report["workloads"]:
        stats = statistics_ms(result.get("iterations_ms", []))
        median = f"{stats['median']:.3f}" if stats else "—"
        p95 = f"{stats['p95']:.3f}" if stats else "—"
        lines.append(f"| {result['id']} | {result['status']} | {result.get('rows', '—')} | "
                     f"{stats.get('count', '—')} | {median} | {p95} |")
    lines += ["", "P1 timings sum its three dtype variants; they are not a single-frame latency. "
              "G1 and GEO1 include the current consumer's construction and first query; reused "
              "queries are separate in JSON. Samples are sequential in one process, with no "
              "performance qualification or confidence interval for a speedup.", ""]
    for result in report["workloads"]:
        lines += [f"- {result['id']} output SHA-256: `{result.get('output_sha256', 'unavailable')}`."]
    lines += ["", "## Physical calibration", ""]
    physical = report.get("physical", {})
    lines += [f"Status: **{physical.get('status', 'not requested')}**.", ""]
    for name, values in physical.get("details", {}).items():
        if name.endswith("_ms") and isinstance(values, list):
            lines.append(f"- {name}: median {statistics.median(values):.3f} ms ({len(values)} samples).")
    lines += ["", "## Scope and remaining gates", "",
              "- Exact dependency, source, workload and native binary hashes are in the JSON companion.",
              "- The all-suite run includes frozen synthetic fixtures and pinned real aviation data. "
              "Independent cold-process/RSS observations are recorded separately by bench.s0.profile.",
              "- Native descriptor consumer prototypes and a reservation reference model are exercised; "
              "production adapters, cross-allocator admission and CPU/GPU algorithms belong to S1/S2. "
              "Optional Arrow hooks are excluded pending their safety experiments.",
              "- Older supported macOS and physically modest-memory hardware remain unqualified. "
              "Constrained-budget tests do not replace testing those environments.",
              "- Canonical immutable data requires a reported owned copy before arbitrary MLX compute: "
              "aliasing/lifetime success does not prove protection against MLX input donation.",
              "- Process RSS is a cumulative high-water observation, not per-consumer GPU or "
              "cross-allocator live memory. See the decisions document for admission requirements.", ""]
    failures = [(suite, x) for suite, xs in report["contracts"].items() for x in xs
                if x["status"] != "pass"]
    if failures:
        lines += ["## Unpassed checks", ""]
        for suite, item in failures:
            lines += [f"- {suite}/{item['name']}: {json.dumps(item['details'], ensure_ascii=False)}"]
    return "\n".join(lines)
