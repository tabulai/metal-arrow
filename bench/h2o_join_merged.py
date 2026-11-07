"""Rerun merged H2O J1--J5 with full pandas inputs and eager pandas outputs.

One warmup and six timed calls per engine give 21 fully validated outputs per
case. All six permutations balance arm positions and ordered within-round
adjacency. The timed implementation and shared helpers must be byte-identical
to the pinned merged commit; this additional orchestration file is permitted.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

import duckdb
import metal_arrow as ma
import pyarrow as pa

from bench.h2o_input import sha256
from bench.h2o_join_materialize import code_frames
from bench.h2o_join_pandas import arrow_code_query, duck_code_query, duck_sql, result_sources
from bench.h2o_join_replay import ROOT, open_context, prepare_case, record, save, utc_now
from bench.h2o_q7_import_paired import python_identity
from bench.h2o_run import timed

MERGED_COMMIT = "cb9209a1b8acf1a8328e0cff926ed029778153ac"
MATERIALIZER_SHA256 = "9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307"
CONTRACT_SHA256 = "c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac"
ARMS = ("metal", "duckdb", "pyarrow")
SYMBOLS = ("ma_chunked_inner_gather_i32", "ma_chunked_left_lookup_i32", "ma_chunked_left_lookup_i64")
SOURCE_PATHS = ("CMakeLists.txt", "CMakePresets.json", "cmake", "include", "src", "python", "bench")
HARNESS_PATH = "bench/h2o_join_merged.py"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def checked_source_path(name):
    return not name.startswith("bench/results/") and name != HARNESS_PATH


def merged_source_provenance():
    """Hash current source bytes against merged Git blobs, including peer code.

    Documentation/results and this new orchestration file may differ. Existing
    package, native/build and benchmark helper sources may not. New source files
    in those directories are rejected as well, preventing a shadow module from
    escaping the tracked-file comparison.
    """
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", MERGED_COMMIT, "HEAD"],
                   check=True)
    object_format = git("rev-parse", "--show-object-format").decode().strip()
    expected = {}
    for entry in git("ls-tree", "-rz", "--full-tree", MERGED_COMMIT, "--", *SOURCE_PATHS).split(b"\0"):
        if not entry:
            continue
        metadata, raw_name = entry.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        name = raw_name.decode()
        if checked_source_path(name):
            if kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(f"Unsupported source entry: {name} ({mode}, {kind})")
            expected[name] = blob
    current = {name.decode() for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard",
                                            "--", *SOURCE_PATHS).split(b"\0")
               if name and checked_source_path(name.decode())}
    if current != set(expected):
        raise ValueError(f"Merged source file set changed: missing={sorted(set(expected) - current)}, "
                         f"extra={sorted(current - set(expected))}")
    files, combined = {}, hashlib.sha256()
    for name, blob in sorted(expected.items()):
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f"Merged source was replaced by a symlink: {name}")
        data = path.read_bytes()
        actual_blob = hashlib.new(object_format, b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual_blob != blob:
            raise ValueError(f"Source differs from merged commit {MERGED_COMMIT}: {name}")
        digest = hashlib.sha256(data).hexdigest()
        files[name] = {"git_blob": blob, "sha256": digest}
        combined.update(name.encode() + b"\0" + bytes.fromhex(digest))
    status = git("status", "--short", "--untracked-files=all", "--", *SOURCE_PATHS).decode().strip()
    return {"merged_commit": MERGED_COMMIT, "checkout_head": git("rev-parse", "HEAD").decode().strip(),
            "source_paths": list(SOURCE_PATHS), "source_file_count": len(files),
            "source_sha256": combined.hexdigest(), "files": files,
            "timed_implementation_matches_merged": True,
            "policy": "Byte-identical merged Python/native/build/benchmark sources; added harness and results permitted",
            "allowed_new_harness": HARNESS_PATH, "checkout_status": status}


def module_mappings():
    mappings = {}
    for name, module in sorted(sys.modules.items()):
        if not (name == "metal_arrow" or name.startswith("metal_arrow.") or name.startswith("bench.")):
            continue
        filename = getattr(module, "__file__", None)
        if filename is None:
            continue
        path = Path(filename).resolve(strict=True)
        base = ROOT / ("python/metal_arrow" if name.startswith("metal_arrow") else "bench")
        if not path.is_relative_to(base):
            raise ValueError(f"Unexpected runtime module mapping: {name}: {path}")
        mappings[name] = {"path": str(path), "sha256": sha256(path)}
    return mappings


def schedule(seed):
    rows = [list(row) for row in itertools.permutations(ARMS)]
    random.Random(seed).shuffle(rows)
    return rows


def check_schedule(rows):
    if len(rows) != 6 or {tuple(row) for row in rows} != set(itertools.permutations(ARMS)):
        raise AssertionError("Expected all six three-arm permutations exactly once")
    for arm in ARMS:
        for position in range(3):
            if sum(row[position] == arm for row in rows) != 2:
                raise AssertionError("Unbalanced arm positions")
    for pair in itertools.permutations(ARMS, 2):
        if sum(tuple(row[i:i + 2]) == pair for row in rows for i in range(2)) != 2:
            raise AssertionError("Unbalanced ordered within-round adjacent pairs")


def metal_contract(path, query, tier):
    if sha256(path) != CONTRACT_SHA256:
        raise ValueError("Native contract differs from the pinned, schema-derived merged contract")
    contract = json.loads(Path(path).read_text())[f"{query}-{tier}"]
    for name in ("unregistered_imports", "imported_bytes"):
        value = contract.get("residency", {}).get(name)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"Metal contract requires a positive exact {name}")
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--query", choices=("j1", "j2", "j3", "j4", "j5"), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--metal-contract", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or out.with_suffix(".partial").exists():
        parser.error("Choose a fresh results path")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        parser.error("Set PYTHONPATH to the merged checkout's python directory")
    started = utc_now()
    provenance = merged_source_provenance()
    identity = python_identity(ROOT)
    pa.set_cpu_count(20)
    left, right, oracle, info, primary = prepare_case(args.manifest, args.query, args.scratch, out.stem)
    primary_path = Path(info["primary"]).relative_to(ROOT)
    if hashlib.sha256(git("show", f"{MERGED_COMMIT}:{primary_path}")).hexdigest() != info["primary_sha256"]:
        raise ValueError("Original fixture/reference receipt differs from the merged archive")
    for key, filename in (("harness_sha256", "h2o_join_pandas.py"),
                          ("oracle_source_sha256", "h2o_join_oracle.py")):
        if sha256(Path(__file__).with_name(filename)) != primary[key]:
            raise ValueError(f"The published peer/validator source changed: {filename}")
    materializer = sha256(Path(__file__).with_name("h2o_join_materialize.py"))
    if materializer != MATERIALIZER_SHA256:
        raise ValueError("Shared peer materializer differs from the explicitly pinned merged adapter")
    contract = metal_contract(args.metal_contract, args.query, info["tier"])
    _, native = open_context(ma, args.library, symbols=SYMBOLS)
    orders = schedule(args.seed)
    check_schedule(orders)
    report = {**info, "started_at_utc": started, "arms": list(ARMS),
              "merged_source_commit": MERGED_COMMIT, "source": {"metal": identity},
              "merged_source_provenance": provenance, "runtime_module_mappings": module_mappings(),
              "native": {"metal": native}, "allow_dirty": False,
              "snapshot_contracts": {"metal": contract},
              "metal_contract_file": str(args.metal_contract.resolve()),
              "metal_contract_sha256": CONTRACT_SHA256,
              "harness_sha256": sha256(Path(__file__)),
              "replay_source_sha256": sha256(Path(__file__).with_name("h2o_join_replay.py")),
              "peer_harness_sha256": primary["harness_sha256"],
              "materializer_source_sha256": materializer,
              "materializer_expected_sha256": MATERIALIZER_SHA256,
              "original_materializer_source_sha256": primary["materializer_source_sha256"],
              "materializer_policy": "Explicitly pinned final merged peer adapter; identical to final optimized comparison",
              "oracle_source_sha256": primary["oracle_source_sha256"],
              "seed": args.seed, "schedule": "All six seeded three-arm permutations",
              "schedule_orders": orders, "schedule_balance": {"per_arm_per_position": 2,
                  "per_ordered_within_round_adjacent_pair": 2},
              "warmup_calls_per_arm": 1, "timed_calls_per_arm": 6,
              "expected_full_validations": 21,
              "timing": {"metal": "Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction",
                         "duckdb": primary["timing"]["duckdb"], "pyarrow": primary["timing"]["pyarrow"]},
              "dtype_policy": primary["dtype_policy"], "validation": primary["validation"],
              "warmups": {}, "rounds": []}
    setup = report["setup"]
    setup["duckdb_connect_ms"], connection = timed(lambda: duckdb.connect(":memory:", config={"threads": "20"}))
    try:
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
        kwargs = {"on": info["key"], "how": info["how"], "execution": "gpu", "output": "pandas"}
        calls = {"metal": lambda: ma.join_unique(left, right, **kwargs),
                 "duckdb": lambda: duck_code_query(connection, left, right, info["key"], info["how"], sources, diagnostics["duckdb"], sql),
                 "pyarrow": lambda: arrow_code_query(left, right, info["key"], info["how"], sources, diagnostics["pyarrow"])}

        def sample(arm):
            return record(calls[arm], oracle, module=ma if arm == "metal" else None,
                          contract=contract if arm == "metal" else None, diagnostics=diagnostics.get(arm))

        save(report, out)
        for arm in ARMS:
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
        report["median_ms"] = {arm: median(r["arms"][arm]["ms"] for r in report["rounds"]) for arm in ARMS}
        report["range_ms"] = {arm: {"min": min(r["arms"][arm]["ms"] for r in report["rounds"]),
                                     "max": max(r["arms"][arm]["ms"] for r in report["rounds"])} for arm in ARMS}
        report["median_materialization_ms"] = {
            arm: {key: median(r["arms"][arm]["materialization"][key] for r in report["rounds"])
                  for key, value in report["rounds"][0]["arms"][arm]["materialization"].items()
                  if key.endswith("_ms") and isinstance(value, (int, float))}
            for arm in ("duckdb", "pyarrow")}
        report["metal_paired_comparison"] = {
            peer: {"wins": sum(r["arms"]["metal"]["ms"] < r["arms"][peer]["ms"] for r in report["rounds"]),
                   "median_peer_over_metal_ratio": median(r["arms"][peer]["ms"] / r["arms"]["metal"]["ms"] for r in report["rounds"]),
                   "min_peer_over_metal_ratio": min(r["arms"][peer]["ms"] / r["arms"]["metal"]["ms"] for r in report["rounds"]),
                   "max_peer_over_metal_ratio": max(r["arms"][peer]["ms"] / r["arms"]["metal"]["ms"] for r in report["rounds"])}
            for peer in ("duckdb", "pyarrow")}
        report["completed_full_validations"] = len(report["warmups"]) + sum(len(r["arms"]) for r in report["rounds"])
        if report["completed_full_validations"] != report["expected_full_validations"]:
            raise AssertionError("Incomplete full-output validation count")
        final_provenance = merged_source_provenance()
        if final_provenance["source_sha256"] != provenance["source_sha256"]:
            raise ValueError("Timed implementation changed during the run")
        if sha256(Path(__file__)) != report["harness_sha256"] or sha256(args.library) != native["library_sha256"]:
            raise ValueError("Harness or native library changed during the run")
        report["runtime_module_mappings"] = module_mappings()
        report["timed_sources_rechecked_at_completion"] = True
        report["completed_at_utc"] = utc_now()
        save(report, out, final=True)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
