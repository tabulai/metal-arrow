"""S1 CSR construction (ADR 0006): metal-graph's Graph::build composed from
metal-arrow primitives, against metal-graph itself.

    python3 bench/s1/csr_build.py [--sizes 1M,16M,64M] [--reps 20] [--warmups 3]
        [--graphs uniform,skewed] [--out DIR]

Needs the metal-graph oracle (tests/oracle/build_mg_oracle.sh, or MA_MG_ORACLE).
Edge lists have float32 weights and either uniform endpoints over E/8 vertices
or Zipf-skewed sources (a few hub vertices) with uniform targets; each runs
directed and undirected. The composition runs on the native CPU route (CPU
storage) and forced on the GPU (Metal storage); before timing, both routes'
arrays must equal Graph::build's byte for byte. Timed: the composition from
uploaded inputs to released outputs, per step; Graph::build and the lazy IN
orientation of a directed graph in the oracle's own process, at metal-graph's
default thread count unless MG_THREADS is set. Graph::build also derives the
dangling list, degree-bin worklists and huge-row tiles, which the composition
does not. The GPU route is timed twice: in a context whose Metal buffer cache
serves each build from the previous one's released storage (the library
default, steady state), and in a context without the cache, allocating every
buffer anew as metal-graph and the CPU-storage route do. Peak memory: accounted
bytes above the uploaded inputs in a fresh context with the buffer cache off;
for metal-graph, the process phys_footprint peak above the footprint before
the first build. Host steps A0-A2 (limits, weight scan, out-weight sums) are
inside the timed composition on both routes.
"""
import argparse
import contextlib
import ctypes as c
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/s1"))
import mg_composition as mg  # noqa: E402
from test_native_cpu import Options  # noqa: E402
from test_native_gpu import ExecutionInfo, MemoryInfo  # noqa: E402

CPU_STORAGE, METAL_STORAGE = 1, 2
SIZES = {"1M": 1 << 20, "16M": 1 << 24, "64M": 1 << 26}
GRAPHS = {"uniform": "uniform endpoints over E/8 vertices",
          "skewed": "Zipf(1.2) sources over E/8 vertices (hubs), uniform targets"}
TIMING_KEYS = ("build_ns", "in_ns", "footprint_peak_delta")


def edges(kind, count, seed=20261022):
    rng = np.random.default_rng(seed)
    vertices = max(1, count // 8)
    if kind == "uniform":
        src = rng.integers(0, vertices, count, dtype=np.uint32)
    else:
        rank = np.minimum(rng.zipf(1.2, count) - 1, vertices - 1)
        src = rng.permutation(vertices).astype(np.uint32)[rank]
    dst = rng.integers(0, vertices, count, dtype=np.uint32)
    return src, dst, rng.random(count, dtype=np.float32), vertices


class Steps:
    """Per-step wall time of one composition."""

    def __init__(self):
        self.ns = {}

    @contextlib.contextmanager
    def step(self, name):
        start = time.perf_counter_ns()
        yield
        self.ns[name] = self.ns.get(name, 0) + time.perf_counter_ns() - start


def summary(samples_ns):
    ordered = sorted(samples_ns)
    p95 = ordered[min(len(ordered) - 1, max(0, int(np.ceil(0.95 * len(ordered))) - 1))]
    return {"median_ms": statistics.median(ordered) / 1e6, "p95_ms": p95 / 1e6, "min_ms": ordered[0] / 1e6,
            "reps": len(ordered), "samples_ms": [value / 1e6 for value in samples_ns]}


def context(lib, storage, cache=True):
    options = Options(c.sizeof(Options), 1, storage, 0, 64 << 30, 0)
    handle = c.c_void_p()
    assert lib.ma_context_create(c.byref(options), c.byref(handle)) == 0
    if not cache:
        assert lib.ma_context_set_cache_limit(handle.value, 0) == 0
    return handle.value


def info(lib, ctx, kind):
    value = kind(c.sizeof(kind), 1)
    assert getattr(lib, "ma_context_execution_info" if kind is ExecutionInfo else "ma_context_memory_info")(
        ctx, c.byref(value)) == 0
    return value


def oracle(src, dst, weights, vertices, directed, reps):
    environment = {**os.environ, "MA_MG_ORACLE_REPS": str(reps)}
    payload = struct.pack("<QIII", len(src), vertices, int(directed), 1) + src.tobytes() + dst.tobytes() + \
        weights.tobytes()
    output = subprocess.run([str(mg.ORACLE)], input=payload, capture_output=True, check=True,
                            env=environment).stdout
    return mg.parse(output)


def measure_route(lib, storage, mode, graph, directed, expected, reps, warmups, cache=True):
    src, dst, weights, vertices = graph
    ctx = context(lib, storage, cache)
    composer = mg.Composer(lib, ctx)
    inputs = (composer.upload(src), composer.upload(dst), composer.upload(weights))
    try:
        actual = composer.build(src, dst, weights, vertices, directed, mode, uploaded=inputs)
        names = [key for key in expected if key not in TIMING_KEYS]
        mismatched = [key for key in names if actual.get(key) != expected[key]]
        if mismatched or set(actual) != set(names):
            raise SystemExit(f"composition differs from Graph::build: {mismatched}")
        for _ in range(warmups):
            composer.build(src, dst, weights, vertices, directed, mode, uploaded=inputs, read=False)
        totals, steps, busy, counts = [], [], [], []
        for _ in range(reps):
            timer = Steps()
            before = info(lib, ctx, ExecutionInfo)
            start = time.perf_counter_ns()
            composer.build(src, dst, weights, vertices, directed, mode, uploaded=inputs, read=False, timer=timer)
            totals.append(time.perf_counter_ns() - start)
            after = info(lib, ctx, ExecutionInfo)
            steps.append(timer.ns)
            busy.append(after.gpu_time_ns - before.gpu_time_ns)
            counts.append({field: getattr(after, field) - getattr(before, field)
                           for field in ("gpu_operations", "gpu_command_buffers", "gpu_dispatches",
                                         "native_allocations", "cached_reuses")})
    finally:
        composer.release(*inputs)
        lib.ma_context_release(ctx)
    result = summary(totals)
    result["buffer_cache"] = cache and storage == METAL_STORAGE
    result["steps_median_ms"] = {name: statistics.median(sample[name] for sample in steps) / 1e6
                                 for name in steps[0]}
    result["per_build"] = {field: statistics.median(sample[field] for sample in counts) for field in counts[0]}
    if result["per_build"]["gpu_operations"]:
        result["gpu_busy_median_ms"] = statistics.median(busy) / 1e6
    # Peak: a fresh context without the buffer cache, above the inputs.
    ctx = context(lib, storage, cache=False)
    composer = mg.Composer(lib, ctx)
    inputs = (composer.upload(src), composer.upload(dst), composer.upload(weights))
    try:
        base = info(lib, ctx, MemoryInfo).total
        composer.build(src, dst, weights, vertices, directed, mode, uploaded=inputs, read=False)
        result["peak_above_inputs_bytes"] = info(lib, ctx, MemoryInfo).peak - base
    finally:
        composer.release(*inputs)
        lib.ma_context_release(ctx)
    return result


def source_hashes():
    paths = [ROOT / "CMakeLists.txt", ROOT / "cmake/EmbedMetallib.cmake", Path(__file__).resolve()]
    # Every module this run imported from the repository (composition, ctypes
    # layouts), and the oracle's source and build script.
    paths += [Path(module.__file__).resolve() for module in list(sys.modules.values())
              if getattr(module, "__file__", None) and Path(module.__file__).resolve().is_relative_to(ROOT)]
    paths += [ROOT / "tests/oracle/mg_build_oracle.cpp", ROOT / "tests/oracle/build_mg_oracle.sh"]
    for directory in ("include", "src"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file())
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    return {"files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def environment():
    text = lambda command: subprocess.check_output(command, text=True).strip()  # noqa: E731
    gpu = [line.strip() for line in text(["system_profiler", "SPDisplaysDataType"]).splitlines()
           if line.strip().startswith(("Chipset Model", "Total Number of Cores", "Metal Support"))]
    provenance = mg.ORACLE.parent / "provenance.txt"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "os": text(["sw_vers", "-productVersion"]),
            "hardware": text(["sysctl", "-n", "machdep.cpu.brand_string"]), "gpu": gpu,
            "cpu_cores": int(text(["sysctl", "-n", "hw.ncpu"])),
            "physical_memory_bytes": int(text(["sysctl", "-n", "hw.memsize"])),
            "packages": {"numpy": importlib.metadata.version("numpy")},
            "library": str(mg.LIBRARY), "library_sha256": hashlib.sha256(mg.LIBRARY.read_bytes()).hexdigest(),
            "oracle": str(mg.ORACLE), "oracle_sha256": hashlib.sha256(mg.ORACLE.read_bytes()).hexdigest(),
            "oracle_provenance": provenance.read_text().splitlines() if provenance.exists() else None,
            "metal_graph_threads": os.environ.get("MG_THREADS", "default")}


def gib(value):
    return f"{value / (1 << 30):.2f}"


def markdown(report):
    environment = report["environment"]
    threads = environment["metal_graph_threads"]
    threads = (f"metal-graph's default thread count ({environment['cpu_cores']} logical CPUs)" if threads == "default"
               else f"MG_THREADS={threads}")
    lines = [f"# S1 CSR construction against metal-graph: {environment['hardware']}", "",
             f"Measured {report['created_at'][:10]} with `bench/s1/csr_build.py`; source digest "
             f"`{report['source']['sha256'][:16]}`, library `{environment['library_sha256'][:16]}`, oracle "
             f"`{environment['oracle_sha256'][:16]}` ({'; '.join((environment['oracle_provenance'] or ['?'])[:2])}). "
             f"Medians of {report['reps']} warm runs after {report['warmups']} warm-ups, metal-graph at {threads}. "
             "Before timing, both routes' arrays equalled Graph::build's byte for byte.", "",
             "| Graph | Edges | Directed | Stored | metal-graph build + IN ms | Composition CPU ms | "
             "GPU ms, cache on (busy) | GPU ms, cache off | metal-graph / GPU (cache on, off) | "
             "Peak GiB: metal-graph, CPU, GPU |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for record in report["cases"]:
        graph, routes = record["metal_graph"], record["routes"]
        base = graph["build"]["median_ms"] + (graph["in"]["median_ms"] if record["directed"] else 0)
        cpu, warm, cold = routes["cpu"], routes.get("gpu"), routes.get("gpu, cache off")
        gpu_cell = "n/a" if warm is None else f"{warm['median_ms']:.1f} ({warm.get('gpu_busy_median_ms', 0):.1f})"
        cold_cell = "n/a" if cold is None else f"{cold['median_ms']:.1f}"
        ratio = "n/a" if warm is None else f"{base / warm['median_ms']:.1f}x, {base / cold['median_ms']:.1f}x"
        peaks = ", ".join([gib(graph["footprint_peak_delta"]), gib(cpu["peak_above_inputs_bytes"]),
                           "n/a" if warm is None else gib(warm["peak_above_inputs_bytes"])])
        build = f"{graph['build']['median_ms']:.1f}" + (f" + {graph['in']['median_ms']:.1f}" if record["directed"]
                                                         else "")
        lines.append(f"| {record['graph']} | {record['size']} | {'yes' if record['directed'] else 'no'} | "
                     f"{record['stored']:,} | {build} | {cpu['median_ms']:.1f} ({base / cpu['median_ms']:.2f}x) | "
                     f"{gpu_cell} | {cold_cell} | {ratio} | {peaks} |")
    largest = [record for record in report["cases"] if record["size"] == report["sizes"][-1]]
    lines += ["", f"## Steps at {report['sizes'][-1]} edges (median ms)", "",
              "| Graph | Directed | Route | " + " | ".join(mg.STEPS) + " |",
              "|---|---|---|" + "---|" * len(mg.STEPS)]
    for record in largest:
        for route, values in record["routes"].items():
            steps = values["steps_median_ms"]
            lines.append(f"| {record['graph']} | {'yes' if record['directed'] else 'no'} | {route} | " +
                         " | ".join(f"{steps.get(name, 0):.1f}" for name in mg.STEPS) + " |")
    lines += ["", "## Notes", "",
              "- Graphs: " + "; ".join(f"`{name}`: {text}" for name, text in GRAPHS.items()) + ".",
              f"- metal-graph runs Graph::build (and, for directed graphs, its lazy IN orientation) at {threads}; "
              "the native CPU primitives are single-threaded. The CPU column's ratio is metal-graph over the "
              "composition, as in the GPU ratios: above 1x the composition is faster.",
              "- Graph::build also derives the dangling list, degree-bin worklists and huge-row tiles from the CSR; "
              "the composition stops at the compared arrays and the out-weight-sum check.",
              "- GPU, cache on: the library default; after the warm-ups every build reuses the previous build's "
              "released Metal storage. GPU, cache off: every buffer is allocated anew, as metal-graph's and the "
              "CPU-storage route's buffers are. Busy is the median per-build summed command-buffer time.",
              "- Peaks: metal-graph's is the process phys_footprint peak above the footprint before its first build; "
              "the composition's is the accounted peak above its uploaded inputs, buffer cache off.",
              "- The composition's host steps (V and E limits, the weight scan, the out-weight-sum check) are "
              "inside its timings; the steps table shows their share.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="1M,16M,64M")
    parser.add_argument("--graphs", default=",".join(GRAPHS))
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    if not mg.ORACLE.exists():
        raise SystemExit(f"metal-graph oracle missing at {mg.ORACLE}: run tests/oracle/build_mg_oracle.sh")
    if arguments.reps < 20:
        print("note: fewer than 20 measured runs is a smoke run, not a measurement", flush=True)
    lib = mg.load()
    probe = context(lib, METAL_STORAGE)
    metal = lib.ma_buffer_zeros(probe, 8, c.byref(c.c_void_p())) == 0
    lib.ma_context_release(probe)
    sizes = arguments.sizes.split(",")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "reps": arguments.reps,
              "warmups": arguments.warmups, "sizes": sizes, "environment": environment(),
              "source": source_hashes(), "cases": []}
    for size in sizes:
        for kind in arguments.graphs.split(","):
            graph = edges(kind, SIZES[size])
            for directed in (True, False):
                expected, failure = oracle(*graph, directed, arguments.reps + arguments.warmups)
                if failure:
                    raise SystemExit(f"metal-graph rejected {kind} {size}: {failure}")
                build = np.frombuffer(expected["build_ns"], np.uint64)[arguments.warmups:]
                in_ns = np.frombuffer(expected["in_ns"], np.uint64)[arguments.warmups:]
                record = {"graph": kind, "size": size, "edges": SIZES[size], "vertices": graph[3],
                          "directed": directed,
                          "stored": int(np.frombuffer(expected["stored_edges"], np.uint64)[0]),
                          "metal_graph": {"build": summary(build.tolist()), "in": summary(in_ns.tolist()),
                                          "footprint_peak_delta": int(np.frombuffer(
                                              expected["footprint_peak_delta"], np.uint64)[0])},
                          "routes": {}}
                record["routes"]["cpu"] = measure_route(lib, CPU_STORAGE, mg.CPU, graph, directed, expected,
                                                        arguments.reps, arguments.warmups)
                if metal:
                    record["routes"]["gpu"] = measure_route(lib, METAL_STORAGE, mg.GPU, graph, directed, expected,
                                                            arguments.reps, arguments.warmups)
                    record["routes"]["gpu, cache off"] = measure_route(lib, METAL_STORAGE, mg.GPU, graph, directed,
                                                                       expected, arguments.reps, arguments.warmups,
                                                                       cache=False)
                report["cases"].append(record)
                cpu, gpu = record["routes"]["cpu"], record["routes"].get("gpu", {"median_ms": float("nan")})
                print(f"  {kind:8} {size:>4} {'directed' if directed else 'undirected':10} metal-graph "
                      f"{record['metal_graph']['build']['median_ms']:8.1f} ms + IN "
                      f"{record['metal_graph']['in']['median_ms']:7.1f}  CPU {cpu['median_ms']:8.1f}  "
                      f"GPU {gpu['median_ms']:8.1f}", flush=True)
                del expected
    report["source_after"] = source_hashes()["sha256"]
    if report["source_after"] != report["source"]["sha256"]:
        raise SystemExit("sources changed during the run")
    if arguments.out:
        arguments.out.mkdir(parents=True, exist_ok=True)
        (arguments.out / "csr-build.json").write_text(json.dumps(report, indent=1))
        (arguments.out / "csr-build.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
