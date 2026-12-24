"""Run one TPC-H engine in a fresh process. See README.md for the environment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
from math import isclose
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns, sleep

import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.tpch.spec import TPCH_PRIMARY_KEYS, TPCH_SPECS

QUIXOTE_LIMITS = {"memory_limit": "16 GiB", "query_memory_limit": "8 GiB"}


def ordered_rows(table, key_positions):
    # Comparisons are positional (generated column aliases vary by engine).
    # Sort only within ties, never across distinct ORDER BY values.
    from itertools import groupby

    columns = [col.to_pylist() for col in table.columns]
    rows = zip(*columns)
    if not key_positions or len(table) <= 1:
        return rows
    groups = groupby(rows, key=lambda row: tuple(row[i] for i in key_positions))
    return (row for _, tied in groups for row in sorted(tied))


def verify(n, actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"shape {actual.shape}, expected {expected.shape}")
    spec = TPCH_SPECS[n]
    keys = [expected.column_names.index(name) for name, _ in spec.order_by]
    floats = set(spec.float_columns)
    for i, (seen, want) in enumerate(zip(ordered_rows(actual, keys), ordered_rows(expected, keys), strict=True)):
        for name, a, b in zip(expected.column_names, seen, want, strict=True):
            if a == b:
                continue
            if name in floats and a is not None and b is not None and isclose(a, b, rel_tol=1e-7, abs_tol=1e-7):
                continue
            raise ValueError(f"row {i} {name}: got {a!r}, expected {b!r}")


def engine(name, root, sql, stack, threads):
    if name == "duckdb":
        import duckdb
        con = stack.enter_context(duckdb.connect(config={"threads": threads}))
        con.execute("SET enable_progress_bar=false")
        for table in TPCH_PRIMARY_KEYS:
            con.read_parquet(str(root / f"{table}.parquet")).create_view(table)
        return duckdb.__version__, lambda n: con.sql(sql[n]).to_arrow_table(), None

    if name == "polars":
        import polars as pl
        from benchmarks.tpch.bench_polars import _build_queries
        assert pl.thread_pool_size() == threads
        plans = _build_queries(pl, root)
        return pl.__version__, lambda n: plans[n]().collect().to_arrow(), None

    if name in ("quixote", "quixote_sql"):
        import quixote as qe
        from benchmarks.tpch.queries import TPCH_QUERIES
        runtime = stack.enter_context(qe.Runtime(cpu_threads=threads, io_threads=8, memory_limit=QUIXOTE_LIMITS["memory_limit"]))
        session = stack.enter_context(qe.Session(runtime, query_memory_limit=QUIXOTE_LIMITS["query_memory_limit"]))
        if name == "quixote_sql":
            for table, keys in TPCH_PRIMARY_KEYS.items():
                session.register(table, root / f"{table}.parquet", primary_key=list(keys))
            return qe.__version__, lambda n: pa.table(session.sql(sql[n]).collect()), None
        return qe.__version__, lambda n: pa.table(TPCH_QUERIES[n](session, root).collect()), None

    import metal_arrow as ma
    from . import metal_common, metal_q01_06, metal_q07_12, metal_q13_22
    context = ma.get_context()
    if not context.metal:
        raise RuntimeError("No Metal device available. Refusing to time a CPU-only run as Metal.")
    if name in ("metal_scan", "metal_optimized"):
        from metal_arrow import parquet as mp
        if not mp.native_available():
            raise RuntimeError(f"{name} requires the native Parquet reader.")
        metal_common.scan_enabled = True
        stack.callback(setattr, metal_common, "scan_enabled", False)
    if name in ("metal_parallel", "metal_scan", "metal_optimized"):
        metal_common.input_pool = stack.enter_context(ThreadPoolExecutor(max_workers=threads))
        stack.callback(setattr, metal_common, "input_pool", None)
    plans = {n: getattr(module, f"q{n:02d}") for module, numbers in (
        (metal_q01_06, range(1, 7)), (metal_q07_12, range(7, 13)), (metal_q13_22, range(13, 23))
    ) for n in numbers}
    if name == "metal_optimized":
        from . import metal_q13, metal_q16, metal_q18
        # Keep the optimized fallback plans for these three queries. Each
        # wrapper can decline unsupported data or an older plugin.
        plans.update({13: metal_q13.q13, 16: metal_q16.q16, 18: metal_q18.q18})
        plans = {n: partial(plan, fused=True) for n, plan in plans.items()}

    def measure():
        stats = {**metal_common.input_ns, "gpu_dispatches": context.counters()["gpu_dispatches"]}
        if name in ("metal_scan", "metal_optimized"):
            stats.update(metal_common.scan_stats)
        return stats

    return ma.__version__, lambda n: plans[n](root), measure


def run(args, gate=None):
    root = args.root.resolve()
    sql = {int(n): q for n, q in json.loads((root / "queries.json").read_text()).items()}
    pa.set_cpu_count(args.threads)
    pa.set_io_thread_count(8)
    os.environ["POLARS_MAX_THREADS"] = str(args.threads)
    results = {}
    with ExitStack() as stack:
        version, execute, counters = engine(args.engine, root, sql, stack, args.threads)
        if args.engine == "metal_optimized":
            from .metal_common import take_route
        count_keys = ["gpu_dispatches"]
        if args.engine in ("metal_scan", "metal_optimized"):
            count_keys.extend(["native_scans", "fallback_scans"])
        report = dict(engine=args.engine, version=version, python=platform.python_version(),
                      pyarrow=pa.__version__, threads=args.threads, repeats=args.repeats, pause_s=args.pause,
                      dataset=json.loads((root / "manifest.json").read_text()), queries=results)
        if args.engine.startswith("quixote"):
            report.update(QUIXOTE_LIMITS)
        elif counters:
            from metal_arrow._context import _default_memory_limit
            from .metal_common import library_checksums
            report.update(memory_limit=f"{_default_memory_limit() / 2**30:g} GiB", libraries=library_checksums())
        print(args.engine, version, root.name, flush=True)
        if gate is not None:
            report["schedule"] = "interleaved"
            gate.send("ready")
        for n in args.queries:
            if gate is not None:
                gate.recv()
            expected = pq.read_table(root / f"answers/{n:02d}.parquet")
            record = results[n] = {"rows": len(expected), "ms": []}
            if counters:
                for key in count_keys:
                    record[key] = []
                record["input_ms"] = []
            try:
                for trial in range(args.repeats + 1):
                    if gate is not None and trial:
                        gate.recv()
                    if args.pause:
                        sleep(args.pause)
                    before = counters() if counters else None
                    start = perf_counter_ns()
                    table = execute(n)
                    ms = (perf_counter_ns() - start) / 1e6
                    if args.engine == "metal_optimized":
                        route = take_route(n)
                        if trial == 0:
                            record.update(warmup_route=route, routes=[])
                        else:
                            record["routes"].append(route)
                    if trial == 0:
                        record["warmup_ms"] = ms
                    else:
                        record["ms"].append(ms)
                        if counters:
                            delta = {k: v - before[k] for k, v in counters().items()}
                            for key in count_keys:
                                record[key].append(delta.pop(key))
                            record["input_ms"].append({k: v / 1e6 for k, v in delta.items()})
                    verify(n, table, expected)
                    del table
                    if gate is not None:
                        gate.send((n, trial))
                record["median_ms"] = median(record["ms"])
                routes = sorted(set(record.get("routes", [])))
                suffix = f" ({', '.join(routes)})" if routes else ""
                print(f"Q{n:02d} {record['median_ms']:9.3f} ms verified{suffix}", flush=True)
            except Exception as exc:
                if gate is not None:
                    raise
                import traceback
                record["error"] = str(exc)
                print(f"Q{n:02d} FAILED", flush=True)
                traceback.print_exc()
        if gate is not None:
            gate.recv()  # Delay teardown and output until all measurements finish.
        verified = [v["median_ms"] for v in results.values() if "median_ms" in v]
        if len(verified) == len(results) == 22:
            report["total_ms"] = sum(verified)
            print(f"All 22 verified. Sum of medians {sum(verified):.3f} ms", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        if len(verified) != len(results):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("metal", "metal_parallel", "metal_scan", "metal_optimized", "duckdb",
                                           "quixote_sql", "quixote", "polars"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--queries", nargs="+", type=int, default=list(range(1, 23)))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--pause", type=float, default=0, help="idle seconds before each execution")
    run(parser.parse_args())
