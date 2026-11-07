"""Paired before/candidate/DuckDB/PyArrow full-pandas H2O joins.

Two randomized Williams cycles give eight rounds: each arm occupies every
position twice and each ordered adjacent pair occurs twice. One warm-up per
arm plus eight timed calls produce 36 independently validated outputs per case.
Peer SQL/join queries are unchanged. The shared materializer defaults to the
published digest; an intentional update requires an explicit pinned digest.
"""
import argparse
import itertools
import json
from pathlib import Path
import random
from statistics import median
import subprocess

import duckdb
import metal_arrow as ma
import pyarrow as pa

from bench.h2o_input import sha256
from bench.h2o_join_materialize import code_frames
from bench.h2o_join_pandas import arrow_code_query, duck_code_query, duck_sql, result_sources
from bench.h2o_join_replay import (ROOT, baseline_contract, load_package, open_context,
                                  prepare_case, record, save, utc_now)
from bench.h2o_q7_import_paired import python_identity
from bench.h2o_run import timed

ARMS = ("before", "candidate", "duckdb", "pyarrow")
IMPLEMENTATION_PATHS = ("CMakeLists.txt", "CMakePresets.json", "cmake", "include", "src",
                        "python", "tests", "bench", ":(exclude)bench/results")


def implementation_status(root):
    return subprocess.check_output(
        ["git", "-C", str(root), "status", "--short", "--untracked-files=all", "--", *IMPLEMENTATION_PATHS],
        text=True).strip()


def schedule(cycles, seed):
    rng = random.Random(seed)
    for _ in range(cycles):
        treatments = list(ARMS)
        rng.shuffle(treatments)
        shifts = list(range(4))
        rng.shuffle(shifts)
        for shift in shifts:
            yield [treatments[(i + shift) % 4] for i in (0, 1, 3, 2)]


def check_schedule(rows, cycles):
    for arm in ARMS:
        for position in range(4):
            if sum(row[position] == arm for row in rows) != cycles:
                raise AssertionError("Unbalanced arm positions")
    for pair in itertools.permutations(ARMS, 2):
        if sum(tuple(row[i:i + 2]) == pair for row in rows for i in range(3)) != cycles:
            raise AssertionError("Unbalanced adjacent-arm pairs")


def candidate_contract(path, query, tier):
    document = json.loads(Path(path).read_text())
    contract = document if "residency" in document else document[f"{query}-{tier}"]
    for name in ("unregistered_imports", "imported_bytes"):
        value = contract.get("residency", {}).get(name)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"Candidate contract requires a positive exact {name}")
    return contract


def materializer_provenance(primary, override=None):
    previous = primary["materializer_source_sha256"]
    expected = previous if override is None else override.lower()
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("Expected a complete materializer SHA-256 digest")
    actual = sha256(Path(__file__).with_name("h2o_join_materialize.py"))
    if actual != expected:
        raise ValueError("Shared materializer differs from its pinned digest; an intentional update requires --materializer-sha256")
    return {"materializer_source_sha256": actual,
            "previous_materializer_source_sha256": previous,
            "materializer_expected_sha256": expected,
            "materializer_override_requested": override is not None,
            "materializer_policy": ("published-primary" if override is None
                                    else "explicitly-pinned-shared-materializer; SQL/join harness and oracle unchanged")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--query", choices=("j1", "j2", "j3", "j4", "j5"), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--candidate-contract", type=Path, required=True,
                        help="JSON with exact residency/counter expectations, or a mapping by j1-10m etc.")
    parser.add_argument("--candidate-symbol", action="append", help="Mapped native symbol(s); defaults to fused gather")
    parser.add_argument("--materializer-sha256", help="Explicit digest pin for an intentional shared peer materializer update")
    parser.add_argument("--primary", type=Path, help="Override published receipt for tiny smoke fixtures")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=2, help="Four Williams rounds per cycle")
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--allow-dirty", action="store_true", help="Development smoke only; recorded in output")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    out = args.out.resolve()
    if out.exists() or out.with_suffix(".partial").exists():
        parser.error("Choose a fresh results path")
    if Path(ma.__file__).resolve().parent != ROOT / "python/metal_arrow":
        parser.error("Set PYTHONPATH to the candidate checkout's python directory")
    code_status = implementation_status(ROOT)
    if code_status and not args.allow_dirty:
        raise ValueError("Commit all implementation and harness changes before final measurements:\n" + code_status)
    started = utc_now()
    pa.set_cpu_count(20)
    left, right, oracle, info, primary = prepare_case(
        args.manifest, args.query, args.scratch, out.stem, primary_path=args.primary)
    # Prevent silent changes to the comparison's established peer endpoints.
    for key, filename in (("harness_sha256", "h2o_join_pandas.py"),
                          ("oracle_source_sha256", "h2o_join_oracle.py")):
        if sha256(Path(__file__).with_name(filename)) != primary[key]:
            raise ValueError(f"The published peer/validator source changed: {filename}")
    materializer = materializer_provenance(primary, args.materializer_sha256)
    before_package, before_identity = load_package(args.baseline_root, expected=primary)
    candidate_identity = python_identity(ROOT)
    if candidate_identity["source_status"] and not args.allow_dirty:
        raise ValueError("Commit the candidate Python source before final measurements")
    before_context, before_native = open_context(
        before_package, args.baseline_library, expected_sha256=primary["library_sha256"])
    candidate_context, candidate_native = open_context(
        ma, args.library, symbols=args.candidate_symbol or ("ma_chunked_inner_gather_i32",))
    if before_context.handle == candidate_context.handle:
        raise RuntimeError("Before and candidate must have separate native contexts")
    packages = {"before": before_package, "candidate": ma}
    contracts = {"before": baseline_contract(left, right),
                 "candidate": candidate_contract(args.candidate_contract, args.query, info["tier"])}
    orders = list(schedule(args.cycles, args.seed))
    check_schedule(orders, args.cycles)
    report = {**info, "started_at_utc": started, "arms": list(ARMS),
              "source": {"before": before_identity, "candidate": candidate_identity},
              "native": {"before": before_native, "candidate": candidate_native},
              "allow_dirty": args.allow_dirty, "snapshot_contracts": contracts,
              "implementation_status": code_status,
              "implementation_status_paths": list(IMPLEMENTATION_PATHS),
              "candidate_contract_file": str(args.candidate_contract.resolve()),
              "candidate_contract_sha256": sha256(args.candidate_contract),
              "harness_sha256": sha256(Path(__file__)),
              "replay_source_sha256": sha256(Path(__file__).with_name("h2o_join_replay.py")),
              "peer_harness_sha256": primary["harness_sha256"],
              **materializer,
              "oracle_source_sha256": primary["oracle_source_sha256"],
              "cycles": args.cycles, "seed": args.seed, "schedule": "randomized Williams design",
              "timing": {"before": primary["timing"]["metal"],
                         "candidate": "Public join_unique from the same complete pandas inputs through its eager pandas result, including every per-call input snapshot, native operation and output construction",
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
        calls = {"before": lambda: before_package.join_unique(left, right, **kwargs),
                 "candidate": lambda: ma.join_unique(left, right, **kwargs),
                 "duckdb": lambda: duck_code_query(connection, left, right, info["key"], info["how"], sources, diagnostics["duckdb"], sql),
                 "pyarrow": lambda: arrow_code_query(left, right, info["key"], info["how"], sources, diagnostics["pyarrow"])}

        def sample(arm):
            result = record(calls[arm], oracle, module=packages.get(arm),
                            contract=contracts.get(arm), diagnostics=diagnostics.get(arm))
            if arm in packages and arm in report["warmups"]:
                for key in ("gpu_operations", "gpu_dispatches", "gpu_command_buffers"):
                    if result["counters"][key] != report["warmups"][arm]["counters"][key]:
                        raise AssertionError(f"{arm} changed its native route after warm-up: {key}")
            return result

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
        report["candidate_paired_comparison"] = {
            peer: {"wins": sum(r["arms"]["candidate"]["ms"] < r["arms"][peer]["ms"] for r in report["rounds"]),
                   "median_peer_over_candidate_ratio": median(r["arms"][peer]["ms"] / r["arms"]["candidate"]["ms"] for r in report["rounds"]),
                   "min_peer_over_candidate_ratio": min(r["arms"][peer]["ms"] / r["arms"]["candidate"]["ms"] for r in report["rounds"]),
                   "max_peer_over_candidate_ratio": max(r["arms"][peer]["ms"] / r["arms"]["candidate"]["ms"] for r in report["rounds"])}
            for peer in ("before", "duckdb", "pyarrow")}
        report["completed_at_utc"] = utc_now()
        save(report, out, final=True)
        print(json.dumps(report["median_ms"]), flush=True)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
