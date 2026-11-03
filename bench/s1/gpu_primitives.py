"""S1 GPU primitive measurements: forced GPU against the native CPU route,
NumPy and PyArrow, through the C ABI.

    python3 bench/s1/gpu_primitives.py [--sizes 1M,16M,64M] [--reps 20] [--out DIR]
        [--skip-baselines] [--cache-limit BYTES]

Every case first checks that the GPU output equals the native CPU output
byte for byte, then times each route: warm-ups, then at least --reps measured
calls, reporting median and p95 wall time. GPU command-buffer time comes from
the context's execution counters and supplements wall time; it does not
replace it. Cold first use (runtime, library and pipeline creation) runs in a
fresh process per primitive; idle samples sleep past the shared-buffer unwiring
window before one call each. Native outputs are allocated inside the timed
region and released outside it, so a context's buffer cache (when the library
has one) serves the next call; --cache-limit sets it, 0 disables it. Storage
counters, when present, report new and reused buffers per call.
--skip-baselines omits NumPy and PyArrow. AUTO still selects the CPU: these
numbers are inputs to future routing constants, not release claims.
"""
import argparse
import ctypes as c
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(os.environ.get("MA_S1_LIBRARY", ROOT / ".build/s1/libmetalarrow.dylib"))
CPU, GPU = 1, 2
CPU_STORAGE, METAL_STORAGE = 1, 2
SIZES = {"1M": 1 << 20, "16M": 1 << 24, "64M": 1 << 26}


class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("storage_kind", c.c_uint32),
                ("flags", c.c_uint32), ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class View(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("values", c.c_void_p),
                ("validity", c.c_void_p), ("values_offset", c.c_uint64), ("validity_bit_offset", c.c_uint64),
                ("length", c.c_uint64), ("byte_width", c.c_uint32), ("reserved", c.c_uint32)]


class Result(c.Structure):
    _fields_ = [("values", c.c_void_p), ("validity", c.c_void_p), ("length", c.c_uint64),
                ("null_count", c.c_uint64)]


class SortPairsResult(c.Structure):
    _fields_ = [("keys", c.c_void_p), ("values", c.c_void_p), ("length", c.c_uint64)]


class ExecutionInfo(c.Structure):
    # Libraries before the buffer cache leave the storage counters zero.
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("gpu_operations", c.c_uint64),
                ("gpu_command_buffers", c.c_uint64), ("gpu_dispatches", c.c_uint64), ("gpu_time_ns", c.c_uint64),
                ("native_allocations", c.c_uint64), ("cached_reuses", c.c_uint64), ("reserved", c.c_uint64 * 2)]


def load():
    lib = c.CDLL(str(LIBRARY))
    p, v = c.POINTER, c.c_void_p
    signatures = {
        "ma_context_create": [p(Options), p(v)],
        "ma_context_execution_info": [v, p(ExecutionInfo)],
        "ma_context_error_copy": [v, c.c_char_p, c.c_uint64],
        "ma_buffer_copy_from_host": [v, v, c.c_uint64, p(v)],
        "ma_buffer_zeros": [v, c.c_uint64, p(v)],
        "ma_buffer_data": [v, p(v), p(c.c_uint64)],
        "ma_cpu_take": [v, p(View), p(View), c.c_int, p(Result)],
        "ma_cpu_exclusive_scan_u64": [v, v, c.c_uint64, c.c_uint64, c.c_uint32, c.c_int, p(v)],
        "ma_cpu_sort_pairs": [v, p(View), p(View), c.c_uint32, c.c_int, p(SortPairsResult)],
        "ma_cpu_invert_permutation": [v, p(View), c.c_int, p(v)],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, c.c_int
    for name in ("ma_context_release", "ma_buffer_release"):
        function = getattr(lib, name)
        function.argtypes, function.restype = [v], None
    if hasattr(lib, "ma_context_set_cache_limit"):
        lib.ma_context_set_cache_limit.argtypes, lib.ma_context_set_cache_limit.restype = [v, c.c_uint64], c.c_int
    return lib


def cache_supported(lib):
    return hasattr(lib, "ma_context_set_cache_limit")


class Native:
    """One context and its input buffers; calls return (outputs, checksum source)."""

    def __init__(self, lib, storage, cache_limit=None):
        self.lib, self.handles = lib, []
        options = Options(c.sizeof(Options), 1, storage, 0, 96 << 30, 0)
        handle = c.c_void_p()
        self.check(lib.ma_context_create(c.byref(options), c.byref(handle)))
        self.context = handle.value
        # None keeps the library default; a library without a cache never caches.
        if cache_limit is not None and cache_supported(lib):
            self.check(lib.ma_context_set_cache_limit(self.context, cache_limit))
        elif cache_limit:
            raise SystemExit("this library has no buffer cache")

    def check(self, status):
        if status:
            text = c.create_string_buffer(512)
            self.lib.ma_context_error_copy(self.context, text, len(text))
            raise RuntimeError(f"status {status}: {text.value.decode()}")

    def upload(self, array):
        array = np.ascontiguousarray(array)
        handle = c.c_void_p()
        self.check(self.lib.ma_buffer_copy_from_host(self.context, array.ctypes.data, array.nbytes, c.byref(handle)))
        self.handles.append(handle.value)
        return handle.value

    def view(self, array, validity=None):
        values = self.upload(array)
        bits = None if validity is None else self.upload(validity)
        return View(c.sizeof(View), 1, values, bits, 0, 0, len(array), array.itemsize, 0)

    def raw(self, handle):
        data, length = c.c_void_p(), c.c_uint64()
        self.check(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(length)))
        return c.string_at(data, length.value)

    def counters(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.check(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info

    def release(self, handles):
        for handle in handles:
            if handle:
                self.lib.ma_buffer_release(handle)

    def close(self):
        self.release(self.handles)
        self.lib.ma_context_release(self.context)


def make_case(name, n, rng):
    """Inputs shared by every route, as NumPy arrays plus a call factory."""
    if name == "scan_u64":
        values = rng.integers(0, 1 << 32, n, dtype=np.uint64)
        return {"values": values}
    if name.startswith("take_i64"):
        values = rng.integers(-(1 << 62), 1 << 62, n, dtype=np.int64)
        indices = rng.integers(0, n, n, dtype=np.int64)
        case = {"values": values, "indices": indices}
        if name.endswith("nulls"):
            case["value_valid"] = rng.random(n) > 0.1
            case["index_valid"] = rng.random(n) > 0.1
        return case
    if name.startswith("sort"):
        bits = int(name.split("_")[1][1:])  # sort_k64_positions -> 64
        dtype = np.uint32 if bits <= 32 else np.uint64
        keys = rng.integers(0, 1 << bits, n, dtype=np.uint64).astype(dtype)
        return {"keys": keys, "bits": bits}
    if name == "invert_u64":
        return {"permutation": rng.permutation(n).astype(np.uint64)}
    raise ValueError(name)


def native_call(native, name, case, execution):
    """Returns a thunk performing one call; the thunk returns output handles."""
    lib, context = native.lib, native.context
    if name == "scan_u64":
        buffer = native.upload(case["values"])
        n = len(case["values"])

        def run():
            out = c.c_void_p()
            native.check(lib.ma_cpu_exclusive_scan_u64(context, buffer, 0, n, 1, execution, c.byref(out)))
            return [out.value]
        return run
    if name.startswith("take_i64"):
        packed = lambda mask: np.packbits(mask, bitorder="little")  # noqa: E731
        values = native.view(case["values"], packed(case["value_valid"]) if "value_valid" in case else None)
        indices = native.view(case["indices"], packed(case["index_valid"]) if "index_valid" in case else None)

        def run():
            out = Result()
            native.check(lib.ma_cpu_take(context, c.byref(values), c.byref(indices), execution, c.byref(out)))
            return [out.values, out.validity]
        return run
    if name.startswith("sort"):
        keys = native.view(case["keys"])

        def run():
            out = SortPairsResult()
            native.check(lib.ma_cpu_sort_pairs(context, c.byref(keys), None, case["bits"], execution, c.byref(out)))
            return [out.keys, out.values]
        return run
    if name == "invert_u64":
        permutation = native.view(case["permutation"])

        def run():
            out = c.c_void_p()
            native.check(lib.ma_cpu_invert_permutation(context, c.byref(permutation), execution, c.byref(out)))
            return [out.value]
        return run
    raise ValueError(name)


def baselines(name, case):
    """Independent library routes for the same work (semantics noted)."""
    if name == "scan_u64":
        values = case["values"]
        array = pa.array(values)
        return {"numpy.cumsum (unchecked, inclusive)": lambda: np.cumsum(values),
                "pyarrow.cumulative_sum_checked (inclusive)": lambda: pc.cumulative_sum_checked(array)}
    if name.startswith("take_i64"):
        values, indices = case["values"], case["indices"]
        if "value_valid" in case:
            array = pa.array(values, mask=~case["value_valid"])
            selection = pa.array(indices, mask=~case["index_valid"])
            return {"pyarrow.take": lambda: pc.take(array, selection)}
        array, selection = pa.array(values), pa.array(indices)
        return {"numpy.take": lambda: np.take(values, indices), "pyarrow.take": lambda: pc.take(array, selection)}
    if name.startswith("sort"):
        keys = case["keys"]
        array = pa.array(keys)
        return {"numpy.argsort(kind=stable)": lambda: np.argsort(keys, kind="stable"),
                "pyarrow.sort_indices (stable)": lambda: pc.sort_indices(array)}
    if name == "invert_u64":
        permutation = case["permutation"]
        array = pa.array(permutation.astype(np.int64))  # PyArrow 20 has no unsigned kernel
        positions = np.arange(len(permutation), dtype=np.uint64)

        def scatter():
            result = np.empty_like(permutation)
            result[permutation] = positions
            return result
        return {"numpy scatter": scatter, "pyarrow.inverse_permutation (int64)": lambda: pc.inverse_permutation(array)}
    raise ValueError(name)


def summary(samples_ns):
    ordered = sorted(samples_ns)
    p95 = ordered[min(len(ordered) - 1, max(0, int(np.ceil(0.95 * len(ordered))) - 1))]
    return {"median_ms": statistics.median(ordered) / 1e6, "p95_ms": p95 / 1e6, "min_ms": ordered[0] / 1e6,
            "reps": len(ordered), "samples_ms": [value / 1e6 for value in samples_ns]}


def time_native(native, run, warmups, reps):
    for _ in range(warmups):
        native.release(run())
    before = native.counters()
    samples = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        outputs = run()
        samples.append(time.perf_counter_ns() - start)
        native.release(outputs)
    after = native.counters()
    result = summary(samples)
    result["native_allocations_per_call"] = (after.native_allocations - before.native_allocations) / reps
    result["cached_reuses_per_call"] = (after.cached_reuses - before.cached_reuses) / reps
    calls = after.gpu_operations - before.gpu_operations
    if calls:
        result["gpu_ms_per_call"] = (after.gpu_time_ns - before.gpu_time_ns) / calls / 1e6
        result["command_buffers_per_call"] = (after.gpu_command_buffers - before.gpu_command_buffers) / calls
        result["dispatches_per_call"] = (after.gpu_dispatches - before.gpu_dispatches) / calls
    return result


def time_baseline(function, warmups, reps):
    for _ in range(warmups):
        function()
    samples = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        function()
        samples.append(time.perf_counter_ns() - start)
    return summary(samples)


def digest(native, handles):
    return hashlib.sha256(b"".join(native.raw(handle) for handle in handles if handle)).hexdigest()


def measure(name, size_label, n, reps, warmups, idle, cache_limit, skip_baselines):
    rng = np.random.default_rng(20261021)
    case = make_case(name, n, rng)
    lib = load()
    metal, host = Native(lib, METAL_STORAGE, cache_limit), Native(lib, CPU_STORAGE, cache_limit)
    try:
        routes = {"gpu (metal storage)": (metal, native_call(metal, name, case, GPU)),
                  "native cpu (metal storage)": (metal, native_call(metal, name, case, CPU)),
                  "native cpu (cpu storage)": (host, native_call(host, name, case, CPU))}
        # Exactness first: every native route returns the same bytes.
        digests = {}
        for label, (native, run) in routes.items():
            outputs = run()
            digests[label] = digest(native, outputs)
            native.release(outputs)
        if len(set(digests.values())) != 1:
            raise AssertionError(f"{name} {size_label}: routes disagree {digests}")
        record = {"primitive": name, "size": size_label, "rows": n, "output_sha256": digests["gpu (metal storage)"],
                  "routes": {}}
        for label, (native, run) in routes.items():
            record["routes"][label] = time_native(native, run, warmups, reps)
            print(f"  {name:22} {size_label:>4} {label:28} median {record['routes'][label]['median_ms']:9.3f} ms",
                  flush=True)
        for label, function in ({} if skip_baselines else baselines(name, case)).items():
            record["routes"][label] = time_baseline(function, 1, reps)
            print(f"  {name:22} {size_label:>4} {label:28} median {record['routes'][label]['median_ms']:9.3f} ms",
                  flush=True)
        if idle:
            # After the shared-buffer unwiring window (about 2-3 s of GPU idle).
            native, run = routes["gpu (metal storage)"]
            samples = []
            for _ in range(3):
                time.sleep(3.5)
                start = time.perf_counter_ns()
                outputs = run()
                samples.append(time.perf_counter_ns() - start)
                native.release(outputs)
            record["gpu_after_idle_ms"] = [value / 1e6 for value in samples]
        return record
    finally:
        metal.close()
        host.close()


def allocation(reps, warmups):
    """Cost of a new zeroed buffer by storage kind: reservation, allocation
    and zero fill, released outside the timer. Metal storage is measured
    fresh (cache disabled) and, when the library caches, reused."""
    lib = load()
    variants = [("metal, fresh", METAL_STORAGE, 0), ("cpu", CPU_STORAGE, None)]
    if cache_supported(lib):
        variants.insert(1, ("metal, reused", METAL_STORAGE, None))
    results = []
    for label, storage, cache_limit in variants:
        native = Native(lib, storage, cache_limit)
        try:
            for mib in (128, 512, 1024):
                run = lambda: [_zeros(native, mib << 20)]  # noqa: E731
                record = time_native(native, run, warmups, reps)
                record.update(storage=label, mib=mib, gb_per_s=(mib << 20) / record["median_ms"] / 1e6)
                results.append(record)
        finally:
            native.close()
    return results


def _zeros(native, size):
    out = c.c_void_p()
    native.check(native.lib.ma_buffer_zeros(native.context, size, c.byref(out)))
    return out.value


def cold(name, n, cache_limit):
    """First and second forced-GPU calls in this fresh process."""
    rng = np.random.default_rng(7)
    case = make_case(name, n, rng)
    lib = load()
    native = Native(lib, METAL_STORAGE, cache_limit)
    run = native_call(native, name, case, GPU)
    samples = []
    for _ in range(2):
        start = time.perf_counter_ns()
        outputs = run()
        samples.append(time.perf_counter_ns() - start)
        native.release(outputs)
    native.close()
    return {"first_ms": samples[0] / 1e6, "second_ms": samples[1] / 1e6}


def source_hashes():
    paths = [ROOT / "CMakeLists.txt", ROOT / "cmake/EmbedMetallib.cmake", Path(__file__).resolve()]
    for directory in ("include", "src"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file())
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    return {"files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def environment():
    text = lambda command: subprocess.check_output(command, text=True).strip()  # noqa: E731
    gpu = [line.strip() for line in text(["system_profiler", "SPDisplaysDataType"]).splitlines()
           if line.strip().startswith(("Chipset Model", "Total Number of Cores", "Metal Support"))]
    return {"python": sys.version.split()[0], "platform": platform.platform(), "os": text(["sw_vers", "-productVersion"]),
            "hardware": text(["sysctl", "-n", "machdep.cpu.brand_string"]), "gpu": gpu,
            "physical_memory_bytes": int(text(["sysctl", "-n", "hw.memsize"])),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pyarrow")},
            "library": str(LIBRARY), "library_sha256": hashlib.sha256(LIBRARY.read_bytes()).hexdigest()}


PRIMITIVES = ["scan_u64", "take_i64", "take_i64_nulls", "sort_k32_positions", "sort_k64_positions", "invert_u64"]


def markdown(report):
    options = report["options"]
    cache = ("not in this library" if not options["buffer_cache"] else
             "library default" if options["cache_limit"] is None else
             "disabled" if options["cache_limit"] == 0 else f"{options['cache_limit']} bytes")
    lines = [f"# S1 GPU primitives: {report['environment']['hardware']}", "",
             f"Measured {report['created_at'][:10]} with `bench/s1/gpu_primitives.py`; source digest "
             f"`{report['source']['sha256'][:16]}`, library `{report['environment']['library_sha256'][:16]}`. "
             f"Buffer cache: {cache}. Medians of {report['reps']} warm calls after {report['warmups']} "
             "warm-ups (baselines: 1 warm-up)"
             + ("; NumPy and PyArrow baselines skipped" if options["skip_baselines"] else "")
             + ". GPU outputs matched the native CPU outputs byte for byte in every case before timing. "
             "AUTO still selects the CPU; this is routing input, not a release claim.", "",
             "| Primitive | Rows | GPU median (p95) ms | GPU busy ms | GPU buffers new/reused | "
             "Native CPU, Metal storage | Native CPU, CPU storage | NumPy | PyArrow |",
             "|---|---|---|---|---|---|---|---|---|"]
    for record in report["cases"]:
        routes = record["routes"]
        numpy = next((v for k, v in routes.items() if k.startswith("numpy")), None)
        arrow = next((v for k, v in routes.items() if k.startswith("pyarrow")), None)
        gpu = routes["gpu (metal storage)"]
        cell = lambda value: "n/a" if value is None else f"{value['median_ms']:.2f}"  # noqa: E731
        buffers = (f"{gpu['native_allocations_per_call']:.0f}/{gpu['cached_reuses_per_call']:.0f}"
                   if options["buffer_cache"] else "n/a")
        lines.append(f"| {record['primitive']} | {record['size']} | {gpu['median_ms']:.2f} ({gpu['p95_ms']:.2f}) | "
                     f"{gpu.get('gpu_ms_per_call', 0):.2f} | {buffers} | "
                     f"{cell(routes['native cpu (metal storage)'])} | {cell(routes['native cpu (cpu storage)'])} | "
                     f"{cell(numpy)} | {cell(arrow)} |")
    lines += ["", "## Cold first use (fresh process, smallest size)", "", "| Primitive | First call ms | Second call ms |",
              "|---|---|---|"]
    for name, sample in report["cold"].items():
        lines.append(f"| {name} | {sample['first_ms']:.2f} | {sample['second_ms']:.2f} |")
    idle = [record for record in report["cases"] if "gpu_after_idle_ms" in record]
    if idle:
        lines += ["", "## GPU call after 3.5 s idle", "", "| Primitive | Rows | Samples ms | Warm median ms |",
                  "|---|---|---|---|"]
        for record in idle:
            samples = ", ".join(f"{value:.2f}" for value in record["gpu_after_idle_ms"])
            lines.append(f"| {record['primitive']} | {record['size']} | {samples} | "
                         f"{record['routes']['gpu (metal storage)']['median_ms']:.2f} |")
    lines += ["", "## New zeroed buffer", "", "| Storage | MiB | Median ms | GB/s |", "|---|---|---|---|"]
    for record in report["allocation"]:
        lines.append(f"| {record['storage']} | {record['mib']} | {record['median_ms']:.2f} | {record['gb_per_s']:.1f} |")
    lines += ["", "Baseline semantics differ: NumPy's cumsum is inclusive and unchecked, PyArrow's "
              "cumulative_sum_checked is inclusive and checked; the native scan is exclusive, checked and "
              "appends the total. Sorts return stable uint64 positions (NumPy int64); NumPy and PyArrow sort "
              "these keys by comparison, the native routes by radix. Native routes allocate their outputs "
              "inside the timed region. The native CPU routes are single-threaded references; Polars, the "
              "plan's binding CPU baseline, is not measured here.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="1M,16M,64M")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--primitives", default=",".join(PRIMITIVES))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--cache-limit", type=int, help="buffer cache bytes per context; 0 disables")
    parser.add_argument("--cold", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.cold:
        name, size = arguments.cold.split(":")
        print(json.dumps(cold(name, SIZES[size], arguments.cache_limit)))
        return
    if arguments.reps < 20:
        print("note: fewer than 20 measured calls is a smoke run, not a measurement", flush=True)
    sizes = arguments.sizes.split(",")
    primitives = arguments.primitives.split(",")
    options = {"skip_baselines": arguments.skip_baselines, "cache_limit": arguments.cache_limit,
               "buffer_cache": cache_supported(load())}
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "reps": arguments.reps,
              "warmups": arguments.warmups, "options": options, "environment": environment(),
              "source": source_hashes(), "cases": [], "cold": {},
              "allocation": allocation(arguments.reps, arguments.warmups)}
    cold_options = [] if arguments.cache_limit is None else ["--cache-limit", str(arguments.cache_limit)]
    for name in primitives:
        output = subprocess.check_output([sys.executable, "-B", __file__, "--cold", f"{name}:{sizes[0]}"]
                                         + cold_options, text=True)
        report["cold"][name] = json.loads(output.strip().splitlines()[-1])
        print(f"  {name:22} cold first call {report['cold'][name]['first_ms']:.2f} ms", flush=True)
    for name in primitives:
        for size in sizes:
            report["cases"].append(measure(name, size, SIZES[size], arguments.reps, arguments.warmups,
                                           size == "16M", arguments.cache_limit, arguments.skip_baselines))
    report["source_after"] = source_hashes()["sha256"]
    if report["source_after"] != report["source"]["sha256"]:
        raise SystemExit("source changed during measurement")
    if arguments.out:
        arguments.out.mkdir(parents=True, exist_ok=True)
        (arguments.out / "gpu-primitives.json").write_text(json.dumps(report, indent=2) + "\n")
        (arguments.out / "gpu-primitives.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
