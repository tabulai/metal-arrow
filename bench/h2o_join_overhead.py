"""Full-pandas input-copy/driver comparison against merged c93d16a.

The final suite uses one warmup and all six three-engine permutations. The
separate J2/J4/J5 comparison uses one warmup and eight balanced before/after rounds.
Both Metal arms expose writable owned outputs. Fixtures, peer adapters,
validation, call timing and snapshot/GPU contracts remain unchanged.
"""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import duckdb
import metal_arrow as ma
import pyarrow as pa

from bench.h2o_input import sha256
from bench.h2o_join_j5 import (ARMS, CANDIDATE_SYMBOLS, MATERIALIZER_SHA256,
                             check_schedule, checked_contract, git,
                             module_mappings, schedule, source_provenance)
from bench.h2o_join_materialize import code_frames
from bench.h2o_join_pandas import arrow_code_query, duck_code_query, duck_sql, result_sources
from bench.h2o_join_replay import ROOT, load_package, open_context, prepare_case, record, save, utc_now
from bench.h2o_q7_import_paired import python_identity
from bench.h2o_run import timed

ALLOCATOR_SYMBOLS = (*CANDIDATE_SYMBOLS, "ma_context_memory_info", "ma_context_cache_limit",
                     "ma_context_execution_info")

BASELINE_COMMIT = "c93d16a3fa183c3276f986707c9eb4062cc52a5a"
BASELINE_LIBRARY_SHA256 = "8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa"
BASELINE_CONTRACT_SHA256 = "c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac"
BASELINE_REPORT = "bench/results/h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07"
PAIRED_QUERIES = ("j2", "j4", "j5")


def cache_snapshot(module):
    """Observe allocator state outside record() and its eager-call timer."""
    context, ffi = module.get_context(), module._ffi
    info = ffi.MemoryInfo(c.sizeof(ffi.MemoryInfo), ffi.RUNTIME_ABI_VERSION)
    context.check(context.lib.ma_context_memory_info(context.handle, c.byref(info)))
    limit = c.c_uint64()
    context.check(context.lib.ma_context_cache_limit(context.handle, c.byref(limit)))
    return {"cache_limit_bytes": limit.value,
            **{key: getattr(info, key) for key in ("limit_bytes", "owned_bytes", "borrowed_bytes",
                "reserved_bytes", "cached_bytes", "external_bytes", "total_bytes", "peak_bytes", "allocation_count")}}


def dependency_provenance(root, commit):
    """Check all vendored inputs without changing the frozen shared helper."""
    root = Path(root).resolve(strict=True)
    status = git(root, "status", "--porcelain", "--untracked-files=all", "--", "third_party").decode()
    if status:
        raise ValueError("Vendored dependencies must be clean: " + status)
    files, combined = {}, hashlib.sha256()
    for entry in git(root, "ls-tree", "-rz", "--full-tree", commit, "--", "third_party").split(b"\0"):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        name = raw_name.decode()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError("Unexpected dependency entry: " + name)
        expected = hashlib.sha256(git(root, "show", f"{commit}:{name}")).hexdigest()
        if sha256(root / name) != expected:
            raise ValueError("Vendored dependency differs from commit: " + name)
        files[name] = {"git_blob": blob, "sha256": expected}
    if not files:
        raise ValueError("Missing vendored dependency inventory")
    for name, item in sorted(files.items()):
        combined.update(name.encode() + b"\0" + bytes.fromhex(item["sha256"]))
    return {"source_commit": commit, "source_paths": ["third_party"], "source_status": status,
            "source_file_count": len(files), "source_sha256": combined.hexdigest(), "files": files}


def baseline_receipt(query, tier):
    path = f"{BASELINE_REPORT}/{query}-{tier}.json"
    raw = git(ROOT, "show", f"{BASELINE_COMMIT}:{path}")
    return json.loads(raw), {"commit": BASELINE_COMMIT, "path": path,
                             "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run without -O/-OO so all correctness and source checks stay enabled')
    parser.add_argument("--mode", choices=tuple(ARMS), default="suite")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--query", choices=("j1", "j2", "j3", "j4", "j5"), required=True)
    parser.add_argument("--source-commit", required=True, help="Full immutable candidate implementation/harness commit")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--library-sha256", required=True)
    parser.add_argument("--metal-symbol", action="append", default=[], help="Additional native entry point to verify")
    parser.add_argument("--metal-contract", type=Path, required=True)
    parser.add_argument("--metal-contract-sha256", default=BASELINE_CONTRACT_SHA256)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--baseline-library", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()
    paired = args.mode == "paired"
    if paired and (args.query not in PAIRED_QUERIES or args.baseline_root is None or args.baseline_library is None):
        parser.error("Paired diagnostics require J2/J4/J5, --baseline-root and --baseline-library")
    if not paired and (args.baseline_root is not None or args.baseline_library is not None):
        parser.error("The three-engine suite must not create a second Metal context")
    out = args.out.resolve()
    if out.exists() or out.with_suffix(".partial").exists():
        parser.error("Choose a fresh results path")
    for digest in (args.library_sha256, args.metal_contract_sha256):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            parser.error("Use full lowercase SHA-256 pins")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        parser.error("Set PYTHONPATH to the candidate checkout's python directory")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", BASELINE_COMMIT, args.source_commit], check=True)
    started = utc_now()
    provenances = {"metal": source_provenance(ROOT, args.source_commit)}
    dependencies = {"metal": dependency_provenance(ROOT, args.source_commit)}
    identities = {"metal": python_identity(ROOT)}
    pa.set_cpu_count(20)
    left, right, oracle, info, primary = prepare_case(args.manifest, args.query, args.scratch, out.stem)
    primary_path = Path(info["primary"]).relative_to(ROOT)
    if hashlib.sha256(git(ROOT, "show", f"{BASELINE_COMMIT}:{primary_path}")).hexdigest() != info["primary_sha256"]:
        raise ValueError("Original fixture/reference receipt differs from the merged archive")
    previous, previous_identity = baseline_receipt(args.query, info["tier"])
    if any(previous[key] != info[key] for key in ("fixture_manifest_sha256", "reference_sha256", "input_rows", "right_rows", "output_rows")):
        raise ValueError("Canonical fixture/reference differs from the most recent merged benchmark")
    helper_pins = {}
    for key, filename in (("harness_sha256", "h2o_join_pandas.py"),
                          ("oracle_source_sha256", "h2o_join_oracle.py")):
        digest = sha256(Path(__file__).with_name(filename))
        if digest != primary[key]:
            raise ValueError(f"Published peer/validator source changed: {filename}")
        helper_pins[filename] = digest
    if sha256(Path(__file__).with_name("h2o_join_materialize.py")) != MATERIALIZER_SHA256:
        raise ValueError("Shared peer materializer differs from the pinned merged adapter")
    helper_pins["h2o_join_materialize.py"] = MATERIALIZER_SHA256
    for filename in ("h2o_join_replay.py", "h2o_run.py", "h2o_input.py", "h2o_q7_import_paired.py", "h2o_join_j5.py"):
        expected = hashlib.sha256(git(ROOT, "show", f"{BASELINE_COMMIT}:bench/{filename}")).hexdigest()
        actual = sha256(Path(__file__).with_name(filename))
        if actual != expected:
            raise ValueError(f"Published timing/validation helper changed: {filename}")
        helper_pins[filename] = expected
    contracts = {"metal": checked_contract(args.metal_contract, args.metal_contract_sha256, args.query, info["tier"])}
    packages, native = {"metal": ma}, {}
    _, native["metal"] = open_context(ma, args.library,
        symbols=tuple(dict.fromkeys((*ALLOCATOR_SYMBOLS, *args.metal_symbol))), expected_sha256=args.library_sha256)
    if paired:
        root = args.baseline_root.resolve(strict=True)
        if git(root, "rev-parse", "HEAD").decode().strip() != BASELINE_COMMIT:
            raise ValueError("Before checkout must be exactly the merged c93d16a commit")
        provenances["before"] = source_provenance(root, BASELINE_COMMIT)
        dependencies["before"] = dependency_provenance(root, BASELINE_COMMIT)
        packages["before"], identities["before"] = load_package(root)
        if (identities["before"]["python_sha256"] != previous["source"]["metal"]["python_sha256"]
                or identities["before"]["source_status"]):
            raise ValueError("Before package differs from the merged benchmark's Python source")
        _, native["before"] = open_context(packages["before"], args.baseline_library,
            symbols=ALLOCATOR_SYMBOLS, expected_sha256=BASELINE_LIBRARY_SHA256)
        if packages["before"].get_context().handle == ma.get_context().handle:
            raise ValueError("Before and candidate must have independent native contexts")
        raw_contracts = git(ROOT, "show", f"{BASELINE_COMMIT}:{BASELINE_REPORT}/metal-contract.json")
        if hashlib.sha256(raw_contracts).hexdigest() != BASELINE_CONTRACT_SHA256:
            raise ValueError("Merged baseline native contract changed")
        contracts["before"] = json.loads(raw_contracts)[f"{args.query}-{info['tier']}"]
    orders = schedule(args.mode, args.seed)
    check_schedule(args.mode, orders)
    arms = ARMS[args.mode]
    report = {**info, "started_at_utc": started, "mode": args.mode, "arms": list(arms),
              "baseline_commit": BASELINE_COMMIT, "baseline_receipt": previous_identity,
              "source_commit": args.source_commit, "source": identities, "source_provenance": provenances,
              "dependency_provenance": dependencies, "native": native, "allow_dirty": False, "snapshot_contracts": contracts,
              "metal_contract_file": str(args.metal_contract.resolve()), "metal_contract_sha256": args.metal_contract_sha256,
              "library_expected_sha256": args.library_sha256,
              "harness_sha256": sha256(Path(__file__)),
              "replay_source_sha256": sha256(Path(__file__).with_name("h2o_join_replay.py")),
              "peer_harness_sha256": primary["harness_sha256"], "helper_pins": helper_pins,
              "materializer_source_sha256": MATERIALIZER_SHA256,
              "materializer_policy": "Unchanged pinned peer adapter from merged c93d16a",
              "oracle_source_sha256": primary["oracle_source_sha256"],
              "seed": args.seed, "schedule": "All six seeded three-arm permutations" if not paired else "Eight seeded AB/BA rounds, four of each order",
              "schedule_orders": orders, "schedule_balance": {"per_arm_per_position": 2 if not paired else 4,
                  "per_ordered_within_round_adjacent_pair": 2 if not paired else 4},
              "warmup_calls_per_arm": 1, "timed_calls_per_arm": len(orders),
              "expected_full_validations": len(arms) * (1 + len(orders)),
              "timing": {"metal": "Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction",
                         **({"before": previous["timing"]["metal"]} if paired else
                            {"duckdb": primary["timing"]["duckdb"], "pyarrow": primary["timing"]["pyarrow"]})},
              "dtype_policy": primary["dtype_policy"], "validation": primary["validation"],
              "allocator_observation": "Cache state before record() (which collects garbage) and after its result is released; both observations outside the unchanged eager-call timer",
              "warmups": {}, "rounds": []}
    kwargs = {"on": info["key"], "how": info["how"], "execution": "gpu", "output": "pandas"}
    calls = {arm: (lambda package=package: package.join_unique(left, right, **kwargs))
             for arm, package in packages.items()}
    diagnostics, connection = {}, None
    try:
        if not paired:
            setup = report["setup"]
            setup["duckdb_connect_ms"], connection = timed(lambda: duckdb.connect(":memory:", config={"threads": "20"}))
            setup["duckdb_plan_prepare_ms"], plan_frames = timed(lambda: code_frames(left, right, info["key"]))
            for side, frame in zip(("left", "right"), plan_frames):
                setup[f"duckdb_plan_register_{side}_ms"], _ = timed(
                    lambda side=side, frame=frame: connection.register("h2o_join_" + side, frame))
            sql = duck_sql(left, right, info["key"], info["how"])
            plan = "\n".join(row[1] for row in connection.execute("EXPLAIN " + sql).fetchall())
            if (connection.execute("SELECT current_setting('threads')").fetchall()[0][0] != 20
                    or plan.count("PANDAS_SCAN") < 2):
                raise RuntimeError("Expected two pandas scans and 20 DuckDB threads")
            report.update(duckdb_plan=plan, duckdb_sql=sql, duckdb_threads=20)
            sources = result_sources(left, right, info["key"])
            diagnostics = {"duckdb": {}, "pyarrow": {}}
            calls.update(duckdb=lambda: duck_code_query(connection, left, right, info["key"], info["how"], sources, diagnostics["duckdb"], sql),
                         pyarrow=lambda: arrow_code_query(left, right, info["key"], info["how"], sources, diagnostics["pyarrow"]))

        def sample(arm):
            package = packages.get(arm)
            before = cache_snapshot(package) if package is not None else None
            result = record(calls[arm], oracle, module=package,
                            contract=contracts.get(arm), diagnostics=diagnostics.get(arm))
            if package is not None:
                result.update(cache_before_record=before, cache_after_record=cache_snapshot(package))
            return result

        report["runtime_module_mappings"] = module_mappings(args.baseline_root)
        save(report, out)
        for arm in arms:
            report["warmups"][arm] = sample(arm)
            print(f"warm-up {arm}: {report['warmups'][arm]['ms']:.2f} ms", flush=True)
            save(report, out)
        for order in orders:
            row = {"order": order, "arms": {}}
            report["rounds"].append(row)
            for arm in order:
                row["arms"][arm] = sample(arm)
                save(report, out)
            print("  ".join(f"{arm} {row['arms'][arm]['ms']:.2f} ms" for arm in order), flush=True)
        report["median_ms"] = {arm: median(row["arms"][arm]["ms"] for row in report["rounds"]) for arm in arms}
        report["range_ms"] = {arm: {"min": min(row["arms"][arm]["ms"] for row in report["rounds"]),
                                     "max": max(row["arms"][arm]["ms"] for row in report["rounds"])} for arm in arms}
        report["metal_paired_comparison"] = {
            peer: {"wins": sum(row["arms"]["metal"]["ms"] < row["arms"][peer]["ms"] for row in report["rounds"]),
                   "median_peer_over_metal_ratio": median(row["arms"][peer]["ms"] / row["arms"]["metal"]["ms"] for row in report["rounds"]),
                   "min_peer_over_metal_ratio": min(row["arms"][peer]["ms"] / row["arms"]["metal"]["ms"] for row in report["rounds"]),
                   "max_peer_over_metal_ratio": max(row["arms"][peer]["ms"] / row["arms"]["metal"]["ms"] for row in report["rounds"])}
            for peer in arms if peer != "metal"}
        if not paired:
            report["median_materialization_ms"] = {
                arm: {key: median(row["arms"][arm]["materialization"][key] for row in report["rounds"])
                      for key, value in report["rounds"][0]["arms"][arm]["materialization"].items()
                      if key.endswith("_ms") and isinstance(value, (int, float))}
                for arm in ("duckdb", "pyarrow")}
        report["completed_full_validations"] = len(report["warmups"]) + sum(len(row["arms"]) for row in report["rounds"])
        if report["completed_full_validations"] != report["expected_full_validations"]:
            raise AssertionError("Incomplete full-output validation count")
        for arm, package in packages.items():
            before = provenances[arm]
            after = source_provenance(before["checkout"], before["source_commit"])
            if dependency_provenance(before["checkout"], before["source_commit"]) != dependencies[arm]:
                raise ValueError(f"{arm} vendored dependencies changed during measurement")
            if after["source_sha256"] != before["source_sha256"]:
                raise ValueError(f"{arm} implementation changed during measurement")
            if sha256(Path(native[arm]["library"])) != native[arm]["library_sha256"]:
                raise ValueError(f"{arm} native image changed during measurement")
        if sha256(Path(__file__)) != report["harness_sha256"]:
            raise ValueError("Harness changed during measurement")
        report["runtime_module_mappings"] = module_mappings(args.baseline_root)
        report["timed_sources_rechecked_at_completion"] = True
        report["completed_at_utc"] = utc_now()
        save(report, out, final=True)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    main()
