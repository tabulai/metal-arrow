"""Read-only audit of the complete four-arm H2O join suite.

Print JSON to stdout; never imports the benchmark, opens Metal, or rewrites
receipts. By default compare large input/reference hash chains without rereading
those files. --rehash-large additionally streams their bytes once per file.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

SCRIPT = Path(__file__).resolve()
BUILD_ROOT = SCRIPT.parent.parent / "h2o-main"
ROOT = (BUILD_ROOT if (BUILD_ROOT / "python/metal_arrow").is_dir() else
        next((parent for parent in SCRIPT.parents if (parent / "python/metal_arrow").is_dir()), BUILD_ROOT))
NAME = "h2o-fused-joins-pandas-m1-ultra-2026-11-07"
PRIOR_NAME = "h2o-joins-pandas-m1-ultra-2026-11-07"
BASELINE = "985f8f0b86c868d4cf043ffc2db2d6aba647bac9"
CANDIDATE = "df86a295adb8316ecfec45a7b2395176434916f9"
CANDIDATE_LIBRARY_SHA256 = "0d992ac1c2ae533bb42b8885750a5a056680ea7f477c41af55fb56e0658505c6"
CONTRACT_SHA256 = "c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac"
MATERIALIZER_SHA256 = "9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307"
MATERIALIZER_POLICY = "explicitly-pinned-shared-materializer; SQL/join harness and oracle unchanged"
ARMS = ("before", "candidate", "duckdb", "pyarrow")
METAL = ARMS[:2]
QUERIES = {"j1": ("small", "id1", "inner"), "j2": ("medium", "id2", "inner"),
           "j3": ("medium", "id2", "left"), "j4": ("medium", "id5", "inner"),
           "j5": ("big", "id3", "inner")}
CASES = tuple((q, tier) for tier in ("10m", "100m") for q in QUERIES)
WIDTH = {"int8": 1, "int16": 2, "int32": 4, "float64": 8}
IMPORTS = {"j1-10m": (10, 270000130), "j2-10m": (12, 270190000),
           "j3-10m": (2, 40040000), "j4-10m": (13, 310210000), "j5-10m": (14, 540000000),
           "j1-100m": (10, 2900001300), "j2-100m": (12, 2902100000),
           "j3-100m": (2, 400400000), "j4-100m": (12, 2902100000), "j5-100m": (14, 5800000000)}
VERSIONS = ("python", "pandas", "numpy", "pyarrow", "duckdb", "polars")


def need(value, message):
    if not value:
        raise ValueError(message)


def equal(actual, expected, message):
    need(actual == expected, f"{message}: {actual!r} != {expected!r}")


def positive(value, message, zero=False):
    need(isinstance(value, (int, float)) and not isinstance(value, bool)
         and math.isfinite(value) and (value >= 0 if zero else value > 0), message)


def read(path):
    return json.loads(Path(path).read_text())


class Evidence:
    def __init__(self, root):
        self.root, self.digests, self.blobs, self.packages = root, {}, {}, {}

    def sha(self, path):
        path = Path(path).resolve(strict=True)
        if path not in self.digests:
            with path.open("rb") as stream:
                self.digests[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        return self.digests[path]

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], stderr=subprocess.PIPE)

    def blob(self, commit, path):
        key = commit, path
        if key not in self.blobs:
            self.blobs[key] = self.git("show", f"{commit}:{path}")
        return self.blobs[key]

    def source_sha(self, commit, path):
        return hashlib.sha256(self.blob(commit, path)).hexdigest()

    def package(self, commit):
        if commit not in self.packages:
            names = sorted(n for n in self.git("ls-tree", "-r", "--name-only", commit, "--", "python/metal_arrow").decode().splitlines()
                           if n.endswith(".py"))
            need(names, f"No Python sources at {commit}")
            digest = hashlib.sha256()
            for name in names:
                digest.update(name.encode() + b"\0" + hashlib.sha256(self.blob(commit, name)).digest())
            self.packages[commit] = len(names), digest.hexdigest()
        return self.packages[commit]


def output_schema(receipt):
    key = receipt["key"]
    left, right = receipt["input_dtypes"]["left"], receipt["input_dtypes"]["right"]
    overlap = (set(left) & set(right)) - {key}
    dtypes, categorical = {}, {}
    for side, columns, suffix in (("left", left, "_x"), ("right", right, "_y")):
        for name, dtype in columns.items():
            if side == "right" and name == key:
                continue
            out = name + suffix if name in overlap else name
            if side == "right" and dtype == "int32" and receipt["null_right_rows"]:
                dtype = "float64"
            dtypes[out] = dtype
            if dtype == "category":
                categorical[out] = True
    equal(list(dtypes), receipt["output_columns"], "Schema-derived output names")
    return {"dtypes": dtypes, "categorical_dictionaries_equal": categorical}


def snapshot_contract(primary, candidate_contract):
    """Independent byte derivation; no observed execution counters are used."""
    left, right = primary["input_rows"], primary["right_rows"]
    key, query = primary["key"], primary["query"]
    base = {"unregistered_imports": 2, "imported_bytes": 4 * (left + right)}
    if primary["how"] == "left":
        equal(query, "j3", "Only canonical J3 is a left join")
        return base, base.copy(), 3, False
    payload_bytes = 0
    count = right_fields = 0
    key_width = None
    for side, rows in (("left", left), ("right", right)):
        for name, dtype in primary["input_dtypes"][side].items():
            if side == "right" and name == key:
                continue
            physical = primary["category_code_dtypes"][side][name] if dtype == "category" else dtype
            need(physical in WIDTH, f"Unknown canonical physical type {physical}")
            width = WIDTH[physical]
            count += 1
            right_fields += side == "right"
            payload_bytes += rows * width
            if side == "left" and name == key:
                key_width = width
    reuse = key_width == 4
    derived = {"unregistered_imports": 2 + count - int(reuse),
               "imported_bytes": 4 * (left + right) + payload_bytes - (4 * left if reuse else 0)}
    eligibility = (right >= 2**20 and primary["output_rows"] >= (right + 1) // 2 and right_fields >= 3)
    derivation = candidate_contract["derivation"]
    equal(derivation["rhs_packing_eligible"], eligibility, "RHS packing eligibility from shapes")
    need(bool(derivation.get("packing_policy")), "Missing packing-policy provenance")
    packing = eligibility
    return base, derived, 7 if packing else 6, packing


def winners(values):
    low = min(values.values())
    return [a for a in values if values[a] == low]


def audit(root, out, published, rehash_large=False):
    evidence = Evidence(root)
    run = read(out / "run.json")
    old_run = read(published / "run.json")
    need(run.get("completed_at_utc") and not run.get("failure"), "Full run is not successfully complete")
    equal(run.get("source_status"), "", "Runner implementation status")
    cases = run["cases"]
    equal(len(cases), 10, "Full-suite case count")
    equal(Counter((c["query"], c["tier"]) for c in cases), Counter(CASES), "Exactly all ten canonical cases")
    candidate_commit = run["measured_commit"]
    equal(run["library_sha256"], CANDIDATE_LIBRARY_SHA256, "Frozen selected native image")
    equal(run["candidate_contract_sha256"], CONTRACT_SHA256, "Frozen schema-derived contract")
    equal(run["materializer_source_sha256"], MATERIALIZER_SHA256, "Frozen shared materializer")
    equal(candidate_commit, CANDIDATE, "Frozen measured commit (independent of current documentation HEAD)")
    equal(evidence.sha(out / "run_suite.py"), run["runner_sha256"], "Archived runner SHA")
    contract_path = out / "candidate-contract.json"
    equal(evidence.sha(contract_path), run["candidate_contract_sha256"], "Archived contract SHA")
    contracts = read(contract_path)
    equal(set(contracts), {f"{q}-{t}" for q, t in CASES}, "Ten candidate contracts")
    manifests = {}
    for tier in ("10m", "100m"):
        item = run["fixture_manifests"][tier]
        need(item["file"] == f"{tier}-manifest.json", "Unexpected manifest filename")
        path = out / item["file"]
        equal(evidence.sha(path), item["sha256"], f"{tier} archived manifest SHA")
        equal(item["sha256"], old_run["fixture_manifests"][tier]["sha256"], f"{tier} canonical manifest unchanged")
        manifests[tier] = read(path)
    old_entries = {(c["query"], c["tier"]): c for c in old_run["cases"]}
    checked = 0
    case_wins, round_wins = Counter(), Counter()
    current_case_wins, current_round_wins = Counter(), Counter()
    current_case_ties = current_round_ties = 0
    case_ties = round_ties = 0
    candidate_wins = Counter()
    records = []
    bindings_mode = set()
    helper_fields = {"harness_sha256": "h2o_join_paired.py", "replay_source_sha256": "h2o_join_replay.py",
                     "peer_harness_sha256": "h2o_join_pandas.py", "materializer_source_sha256": "h2o_join_materialize.py",
                     "oracle_source_sha256": "h2o_join_oracle.py"}
    for entry in sorted(cases, key=lambda c: CASES.index((c["query"], c["tier"]))):
        q, tier = entry["query"], entry["tier"]
        label = f"{q}-{tier}"
        need(entry.get("exit_code") == 0 and entry.get("completed_at_utc"), f"{label}: case did not finish")
        equal(entry["result"], label + ".json", f"{label}: final receipt name")
        argv = entry["argv"]
        equal(argv.count("--materializer-sha256"), 1, f"{label}: explicit materializer CLI pin")
        equal(argv[argv.index("--materializer-sha256") + 1], MATERIALIZER_SHA256,
              f"{label}: selected materializer CLI digest")
        path = out / entry["result"]
        need(not path.with_suffix(".partial").exists(), f"{label}: unfinished stage remains")
        equal(evidence.sha(path), entry["result_sha256"], f"{label}: receipt SHA")
        receipt = read(path)
        need(receipt.get("completed_at_utc"), f"{label}: receipt unfinished")
        equal((receipt["query"], receipt["tier"]), (q, tier), f"{label}: identity")
        equal(receipt["arms"], list(ARMS), f"{label}: four arms")
        equal(receipt.get("allow_dirty"), False, f"{label}: development flag")
        equal(receipt.get("implementation_status"), "", f"{label}: full implementation cleanliness")
        status_paths = receipt.get("implementation_status_paths", [])
        need(all(p in status_paths for p in ("include", "src", "python", "tests", "bench")),
             f"{label}: implementation status scope is incomplete")
        primary_path = published / (label + ".json")
        primary_sha = evidence.sha(primary_path)
        equal(primary_sha, old_entries[(q, tier)]["result_sha256"], f"{label}: published receipt SHA")
        equal(receipt["primary_sha256"], primary_sha, f"{label}: pinned primary receipt")
        primary = read(primary_path)
        equal(primary["query"], q, f"{label}: published query")
        for arm in METAL:
            source = receipt["source"][arm]
            commit = BASELINE if arm == "before" else candidate_commit
            equal(source["commit"], commit, f"{label}: {arm} commit")
            equal(source["source_status"], "", f"{label}: {arm} Python cleanliness")
            count, digest = evidence.package(commit)
            equal((source["python_files"], source["python_sha256"]), (count, digest), f"{label}: {arm} committed Python bytes")
            native = receipt["native"][arm]
            expected_sha = run["baseline_library_sha256"] if arm == "before" else run["library_sha256"]
            equal(native["library_sha256"], expected_sha, f"{label}: {arm} native digest")
            equal(evidence.sha(native["library"]), expected_sha, f"{label}: {arm} native image bytes")
            equal(native["build"]["MA_ENABLE_METAL"], "ON", f"{label}: {arm} Metal build")
            equal(native["build"]["CMAKE_BUILD_TYPE"], "RelWithDebInfo", f"{label}: {arm} build mode")
            metallib = Path(native["library"]).parent / "kernels/metal_arrow.metallib"
            equal(evidence.sha(metallib), native["build"]["metallib_sha256"], f"{label}: {arm} shader digest")
            expected_symbols = {"ma_chunked_left_lookup_i32", "ma_chunked_left_lookup_i64"} if arm == "before" else {"ma_chunked_inner_gather_i32"}
            need(expected_symbols.issubset(set(native["symbols"])), f"{label}: {arm} required bindings missing")
            equal(native.get("context_is_metal"), True, f"{label}: {arm} Metal storage evidence")
            need("bindings" in native, f"{label}: {arm} recorded dladdr bindings missing")
            equal(set(native["bindings"]), set(native["symbols"]), f"{label}: all native binding records")
            for symbol, mapped in native["bindings"].items():
                equal(Path(mapped).resolve(), Path(native["library"]).resolve(), f"{label}: {arm} {symbol} dladdr")
            bindings_mode.add("recorded dladdr paths")
            positive(native["context_setup_ms"], f"{label}: context setup timing", zero=True)
        equal(receipt["source"]["before"]["python_sha256"], primary["python_source"]["python_sha256"], f"{label}: historical Python unchanged")
        equal(receipt["native"]["before"]["library_sha256"], primary["library_sha256"], f"{label}: historical library unchanged")
        need(receipt["native"]["before"]["library_sha256"] != receipt["native"]["candidate"]["library_sha256"], f"{label}: distinct native images")
        equal(receipt["native"]["candidate"]["build"]["metallib_sha256"], run["metallib_sha256"], f"{label}: runner shader digest")
        for field, filename in helper_fields.items():
            equal(receipt[field], evidence.source_sha(candidate_commit, "bench/" + filename), f"{label}: committed {filename}")
        for field, old_field in (("peer_harness_sha256", "harness_sha256"),
                                 ("oracle_source_sha256", "oracle_source_sha256")):
            equal(receipt[field], primary[old_field], f"{label}: unchanged peer/validator source")
        equal(receipt["materializer_source_sha256"], MATERIALIZER_SHA256,
              f"{label}: actual updated shared materializer")
        equal(receipt["previous_materializer_source_sha256"], primary["materializer_source_sha256"],
              f"{label}: published materializer predecessor")
        equal(receipt["materializer_expected_sha256"], MATERIALIZER_SHA256,
              f"{label}: expected updated shared materializer")
        equal(receipt["materializer_override_requested"], True,
              f"{label}: explicit materializer override")
        equal(receipt["materializer_policy"], MATERIALIZER_POLICY,
              f"{label}: shared materializer policy")
        need(receipt["materializer_source_sha256"] != receipt["previous_materializer_source_sha256"],
             f"{label}: updated materializer must differ from its predecessor")
        equal(receipt["candidate_contract_sha256"], run["candidate_contract_sha256"], f"{label}: selected contract file")
        equal(receipt["snapshot_contracts"]["candidate"], contracts[label], f"{label}: recorded candidate contract")
        manifest = manifests[tier]
        spec = manifest["queries"][q]
        right_name, key, how = QUERIES[q]
        equal((spec["right"], spec["key"], spec["how"]), (right_name, key, how), f"{label}: canonical operation")
        equal((receipt["key"], receipt["how"]), (key, how), f"{label}: measured operation")
        equal(receipt["input_rows"], 10_000_000 if tier == "10m" else 100_000_000, f"{label}: canonical size")
        for field in ("input_rows", "right_rows", "output_rows", "output_columns", "null_right_rows", "input_dtypes", "upstream_commit", "fixture_manifest_sha256"):
            equal(receipt[field], primary[field], f"{label}: canonical {field}")
        for field in ("output_rows", "output_columns", "null_right_rows"):
            equal(receipt[field], spec[field], f"{label}: manifest {field}")
        equal(receipt["fixture_manifest_sha256"], run["fixture_manifests"][tier]["sha256"], f"{label}: selected fixture manifest")
        for side, table in (("left", "left"), ("right", right_name)):
            info = receipt["inputs"][side]
            equal(info["sha256"], primary["inputs"][side]["sha256"], f"{label}: historical {side} input SHA")
            equal(info["sha256"], manifest["tables"][table]["feather_sha256"], f"{label}: manifest {side} input SHA")
            equal(info["rows"], manifest["tables"][table]["rows"], f"{label}: {side} input rows")
            if rehash_large:
                equal(evidence.sha(info["path"]), info["sha256"], f"{label}: {side} input bytes")
        if receipt["reference_origin"] == "published-index":
            equal(receipt["reference_sha256"], primary["reference_sha256"], f"{label}: pinned oracle digest")
        else:
            equal(receipt["reference_origin"], "regenerated-independent-polars-index", f"{label}: oracle origin")
        if rehash_large:
            equal(evidence.sha(receipt["polars_reference"]), receipt["reference_sha256"], f"{label}: oracle bytes")
        for version in VERSIONS:
            equal(receipt[version], primary[version], f"{label}: {version} version")
        for thread_field in ("pyarrow_threads", "duckdb_threads", "polars_oracle_threads"):
            equal(receipt[thread_field], 20, f"{label}: {thread_field}")
        need(receipt["duckdb_plan"].count("PANDAS_SCAN") >= 2, f"{label}: expected two DuckDB pandas scans")
        equal(receipt["memory_limit_setting"], run["environment"]["MA_MEMORY_LIMIT"], f"{label}: memory budget")
        schema = output_schema(primary)
        equal(receipt["expected_output_representation"], schema, f"{label}: strict expected representation")
        base, candidate, dispatches, packing = snapshot_contract(primary, contracts[label])
        equal(tuple(candidate[n] for n in ("unregistered_imports", "imported_bytes")), IMPORTS[label], f"{label}: independently derived imports")
        equal(contracts[label]["residency"], candidate, f"{label}: candidate byte contract")
        equal(contracts[label]["counters"], {"gpu_operations": 1, "gpu_dispatches": dispatches, "gpu_command_buffers": 3}, f"{label}: candidate execution contract")
        equal(receipt["snapshot_contracts"]["before"]["residency"], base, f"{label}: baseline import contract")
        equal(receipt["cycles"], 2, f"{label}: cycles")
        rounds = receipt["rounds"]
        equal(len(rounds), 8, f"{label}: eight timed rounds")
        for row in rounds:
            equal(Counter(row["order"]), Counter(ARMS), f"{label}: each round has each arm once")
        for cycle in (rounds[:4], rounds[4:]):
            for arm in ARMS:
                for position in range(4):
                    equal(sum(row["order"][position] == arm for row in cycle), 1, f"{label}: balanced positions per cycle")
            for pair in itertools.permutations(ARMS, 2):
                equal(sum(tuple(row["order"][i:i+2]) == pair for row in cycle for i in range(3)), 1,
                      f"{label}: balanced adjacent ordered pairs per cycle")
        for sample in [receipt["warmups"], *(r["arms"] for r in rounds)]:
            equal(set(sample), set(ARMS), f"{label}: complete sample")
            for arm in ARMS:
                item, validation = sample[arm], sample[arm]["validation"]
                positive(item["ms"], f"{label}: {arm} positive timing")
                positive(item["validation_ms"], f"{label}: {arm} validation timing", zero=True)
                equal(validation.get("exact"), True, f"{label}: {arm} exact full-payload validation")
                equal(validation["matches"], "polars-index-reference-and-complete-source-payloads", f"{label}: independent oracle")
                for field, expected in (("rows", receipt["output_rows"]), ("columns_checked", len(receipt["output_columns"])), ("null_right_rows", receipt["null_right_rows"])):
                    equal(validation[field], expected, f"{label}: {arm} validation {field}")
                for field, expected in schema.items():
                    equal(validation[field], expected, f"{label}: {arm} exact {field}")
                checked += 1
                if arm in METAL:
                    imports = base if arm == "before" else candidate
                    for field, expected in imports.items():
                        equal(item["residency"][field], expected, f"{label}: {arm} {field}")
                    for field in ("hits", "native_hit_bytes", "registered"):
                        equal(item["residency"][field], 0, f"{label}: {arm} fresh snapshots {field}")
                    equal(item["residency"]["misses"], imports["unregistered_imports"], f"{label}: {arm} snapshot misses")
                    expected_counters = {"gpu_operations": 1, "gpu_command_buffers": 3,
                                         "gpu_dispatches": 3 if arm == "before" else dispatches}
                    for field, expected in expected_counters.items():
                        equal(item["counters"][field], expected, f"{label}: {arm} {field}")
                    for field in ("gpu_time_ns", "host_wait_ns"):
                        positive(item["counters"][field], f"{label}: {arm} {field}", zero=True)
                    memory = item["native_memory_with_result"]
                    need(memory["peak_bytes"] >= memory["total_bytes"] >= memory["owned_bytes"] >= 0,
                         f"{label}: {arm} native memory accounting")
                else:
                    material = item["materialization"]
                    expected_route = "aligned-categorical-code-arrow" if arm == "pyarrow" else "aligned-categorical-code-pandas"
                    equal(material["route"], expected_route, f"{label}: {arm} adapter route")
                    stages = ("input_preparation_ms", "arrow_conversion_ms", "join_ms", "numeric_to_pandas_ms", "pandas_assembly_ms") if arm == "pyarrow" else ("input_preparation_ms", "registration_ms", "query_and_fetch_ms", "pandas_assembly_ms")
                    for field in stages:
                        positive(material[field], f"{label}: {arm} timed {field}", zero=True)
                    need(sum(material[field] for field in stages) <= item["ms"] + 0.01,
                         f"{label}: {arm} stage timings exceed full call")
        stats = {arm: {"median": median(r["arms"][arm]["ms"] for r in rounds),
                       "min": min(r["arms"][arm]["ms"] for r in rounds),
                       "max": max(r["arms"][arm]["ms"] for r in rounds)} for arm in ARMS}
        medians = {a: v["median"] for a, v in stats.items()}
        equal(medians, receipt["median_ms"], f"{label}: raw medians")
        equal(medians, entry["median_ms"], f"{label}: run medians")
        case_best = winners(medians)
        case_wins.update(case_best)
        case_ties += len(case_best) > 1
        current_best = winners({a: medians[a] for a in ARMS[1:]})
        current_case_wins.update(current_best)
        current_case_ties += len(current_best) > 1
        round_best = Counter()
        current_round_best = Counter()
        local_ties = 0
        current_local_ties = 0
        for row in rounds:
            best = winners({a: row["arms"][a]["ms"] for a in ARMS})
            if len(best) == 1:
                round_best[best[0]] += 1
                round_wins[best[0]] += 1
            else:
                local_ties += 1
                round_ties += 1
            current_best_round = winners({a: row["arms"][a]["ms"] for a in ARMS[1:]})
            if len(current_best_round) == 1:
                current_round_best[current_best_round[0]] += 1
                current_round_wins[current_best_round[0]] += 1
            else:
                current_local_ties += 1
                current_round_ties += 1
        comparisons = {}
        for peer in ("before", "duckdb", "pyarrow"):
            ratios = [r["arms"][peer]["ms"] / r["arms"]["candidate"]["ms"] for r in rounds]
            wins = sum(r["arms"]["candidate"]["ms"] < r["arms"][peer]["ms"] for r in rounds)
            candidate_wins[peer] += wins
            recorded = {"wins": wins, "median_peer_over_candidate_ratio": median(ratios),
                        "min_peer_over_candidate_ratio": min(ratios), "max_peer_over_candidate_ratio": max(ratios)}
            equal(receipt["candidate_paired_comparison"][peer], recorded, f"{label}: recorded paired comparison with {peer}")
            comparisons[peer] = {**recorded, "ratio_of_medians": medians[peer] / medians["candidate"],
                                 "ties": sum(r["arms"][peer]["ms"] == r["arms"]["candidate"]["ms"] for r in rounds)}
        records.append({"case": label, "stats_ms": stats, "case_winners": case_best,
                        "sole_fastest_rounds": {a: round_best[a] for a in ARMS}, "tied_rounds": local_ties,
                        "current_engine_case_winners": current_best,
                        "current_engine_sole_fastest_rounds": {a: current_round_best[a] for a in ARMS[1:]},
                        "current_engine_tied_rounds": current_local_ties,
                        "candidate_paired_comparison": comparisons, "candidate_imports": candidate,
                        "candidate_gpu_dispatches": dispatches, "rhs_packing_selected": packing,
                        "native_accounting_peak_bytes": {
                            arm: {"warmup": receipt["warmups"][arm]["native_memory_with_result"]["peak_bytes"],
                                  "timed_min": min(r["arms"][arm]["native_memory_with_result"]["peak_bytes"] for r in rounds),
                                  "timed_max": max(r["arms"][arm]["native_memory_with_result"]["peak_bytes"] for r in rounds)}
                            for arm in METAL},
                        "validated_outputs": 36})
    equal(checked, 360, "Full-suite exact validation total")
    equal(sum(round_wins.values()) + round_ties, 80, "Full-suite paired round total")
    equal(sum(current_round_wins.values()) + current_round_ties, 80, "Current-engine paired round total")
    return {"audit_passed": True, "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "report_directory": str(out), "candidate_commit": candidate_commit, "baseline_commit": BASELINE,
            "materializer_source_sha256": MATERIALIZER_SHA256, "materializer_policy": MATERIALIZER_POLICY,
            "cases": 10, "validated_outputs": checked, "paired_rounds": 80,
            "case_wins_including_ties": {a: case_wins[a] for a in ARMS}, "tied_case_medians": case_ties,
            "sole_fastest_rounds": {a: round_wins[a] for a in ARMS}, "tied_rounds": round_ties,
            "current_engine_case_wins_including_ties": {a: current_case_wins[a] for a in ARMS[1:]},
            "current_engine_tied_case_medians": current_case_ties,
            "current_engine_sole_fastest_rounds": {a: current_round_wins[a] for a in ARMS[1:]},
            "current_engine_tied_rounds": current_round_ties,
            "candidate_pairwise_wins": {a: candidate_wins[a] for a in ("before", "duckdb", "pyarrow")},
            "native_memory_scope": "Allocator accounting including resident inputs, cached buffers and pending output reservations; not simultaneous physical allocation or process RSS",
            "hashes_read": len(evidence.digests), "native_binding_evidence": sorted(bindings_mode),
            "large_files": "bytes rehashed" if rehash_large else "pinned input/reference hash chains compared; large bytes not reread",
            "results": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--published-dir", type=Path)
    parser.add_argument("--rehash-large", action="store_true", help="Also stream canonical input/oracle bytes; potentially expensive I/O")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = (args.report_dir or root / "bench/results" / NAME).resolve(strict=True)
    published = (args.published_dir or root / "bench/results" / PRIOR_NAME).resolve(strict=True)
    print(json.dumps(audit(root, out, published, args.rehash_large), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError, TypeError, subprocess.CalledProcessError) as error:
        print(json.dumps({"audit_passed": False, "error": str(error)}), file=sys.stderr)
        raise SystemExit(1) from error
