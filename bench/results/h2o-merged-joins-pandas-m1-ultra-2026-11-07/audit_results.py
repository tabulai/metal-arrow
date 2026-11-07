"""Read-only audit of the merged three-engine H2O join suite.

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
import random
from pathlib import Path
from statistics import median
import subprocess
import sys

SCRIPT = Path(__file__).resolve()
BUILD_ROOT = SCRIPT.parent.parent / "h2o-main"
ROOT = (BUILD_ROOT if (BUILD_ROOT / "python/metal_arrow").is_dir() else
        next((parent for parent in SCRIPT.parents if (parent / "python/metal_arrow").is_dir()), BUILD_ROOT))
NAME = "h2o-merged-joins-pandas-m1-ultra-2026-11-07"
PRIOR_NAME = "h2o-joins-pandas-m1-ultra-2026-11-07"
MERGED = "cb9209a1b8acf1a8328e0cff926ed029778153ac"
MEASURED = "b84b157faef1ac1dd508549e7b9f59ad9c651054"
LIBRARY_SHA256 = "635748fee55fc3f84698ecd89f28952d8a400cd385ec59a859533c275dd50e12"
METALLIB_SHA256 = "cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294"
CONTRACT_SHA256 = "c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac"
MATERIALIZER_SHA256 = "9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307"
MATERIALIZER_POLICY = "Explicitly pinned final merged peer adapter; identical to final optimized comparison"
SOURCE_SHA256 = "15b68ff9ac0e94488169f4ee12632c35ce86ed23b5f3696a4ab98ce54984a76e"
RUNNER_SHA256 = "3e0080d315f86f0b2d331a3c52afae09b0adde879479b7802826a5fa80be992c"
SOURCE_PATHS = ("CMakeLists.txt", "CMakePresets.json", "cmake", "include", "src", "python", "bench")
HARNESS = "bench/h2o_join_merged.py"
ARMS = ("metal", "duckdb", "pyarrow")
STAGES = {
    "pyarrow": ("input_preparation_ms", "arrow_conversion_ms", "join_ms", "numeric_to_pandas_ms", "pandas_assembly_ms"),
    "duckdb": ("input_preparation_ms", "registration_ms", "query_and_fetch_ms", "pandas_assembly_ms"),
}
MANIFEST_SHA256 = {
    "10m": "68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34",
    "100m": "59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6",
}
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


def source_manifest(evidence):
    """Derive all implementation hashes from the merged Git objects, independently."""
    files, combined = {}, hashlib.sha256()
    entries = evidence.git("ls-tree", "-rz", "--full-tree", MERGED, "--", *SOURCE_PATHS)
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        name = name.decode()
        if name.startswith("bench/results/") or name == HARNESS:
            continue
        need(kind == "blob" and mode in ("100644", "100755"), "Unexpected merged source entry")
        files[name] = {"git_blob": blob, "sha256": evidence.source_sha(MERGED, name)}
    for name, item in sorted(files.items()):
        combined.update(name.encode() + b"\0" + bytes.fromhex(item["sha256"]))
    equal(len(files), 189, "Pinned merged implementation file count")
    equal(combined.hexdigest(), SOURCE_SHA256, "Pinned merged implementation digest")
    equal(evidence.git("diff", "--name-only", MERGED, MEASURED).decode().splitlines(),
          [HARNESS], "Measured commit adds only the orchestration harness")
    return files


def source_check(receipt, run, evidence, files, label):
    source = receipt["source"]["metal"]
    equal(set(receipt["source"]), {"metal"}, f"{label}: only merged Metal source")
    equal(source["commit"], MEASURED, f"{label}: measured Python checkout")
    equal(source["source_status"], "", f"{label}: clean Python sources")
    equal((source["python_files"], source["python_sha256"]), evidence.package(MERGED),
          f"{label}: Python bytes equal merged implementation")
    provenance = receipt["merged_source_provenance"]
    equal(receipt["merged_source_commit"], MERGED, f"{label}: merged source pin")
    equal(provenance["merged_commit"], MERGED, f"{label}: provenance source pin")
    equal(provenance["checkout_head"], MEASURED, f"{label}: provenance checkout")
    equal(provenance["source_paths"], list(SOURCE_PATHS), f"{label}: source scope")
    equal(provenance["source_file_count"], len(files), f"{label}: source count")
    equal(provenance["source_sha256"], SOURCE_SHA256, f"{label}: source digest")
    equal(provenance["files"], files, f"{label}: every merged Git blob and SHA256")
    equal(provenance["timed_implementation_matches_merged"], True, f"{label}: merged byte equality")
    equal(provenance["allowed_new_harness"], HARNESS, f"{label}: only allowed new harness")
    for line in provenance["checkout_status"].splitlines():
        need(line.startswith("?? bench/results/"), f"{label}: unexpected source status: {line}")
    equal(receipt["timed_sources_rechecked_at_completion"], True, f"{label}: end-of-case source check")
    equal(receipt["allow_dirty"], False, f"{label}: no development override")
    checkout = Path(source["checkout"])
    modules = receipt["runtime_module_mappings"]
    required = {"metal_arrow", "metal_arrow._join", "metal_arrow._ffi", "metal_arrow._residency",
                "bench.h2o_join_replay", "bench.h2o_join_materialize", "bench.h2o_join_oracle", "bench.h2o_join_pandas"}
    need(required.issubset(modules), f"{label}: required runtime mappings")
    for name, item in modules.items():
        path = Path(item["path"])
        relative = path.relative_to(checkout).as_posix()
        stem = ("python/" if name.startswith("metal_arrow") else "") + name.replace(".", "/")
        need(relative in (stem + ".py", stem + "/__init__.py"), f"{label}: runtime module name/path mismatch")
        need(relative in files, f"{label}: unmapped merged module {relative}")
        equal(item["sha256"], files[relative]["sha256"], f"{label}: loaded {name} bytes")
    helpers = {"harness_sha256": "h2o_join_merged.py", "replay_source_sha256": "h2o_join_replay.py",
               "peer_harness_sha256": "h2o_join_pandas.py", "materializer_source_sha256": "h2o_join_materialize.py",
               "oracle_source_sha256": "h2o_join_oracle.py"}
    for field, filename in helpers.items():
        commit = MEASURED if field == "harness_sha256" else MERGED
        equal(receipt[field], evidence.source_sha(commit, "bench/" + filename), f"{label}: committed {filename}")
    native = receipt["native"]["metal"]
    equal(set(receipt["native"]), {"metal"}, f"{label}: only merged native image")
    equal(native["library"], run["library"], f"{label}: selected library path")
    equal(native["library_sha256"], LIBRARY_SHA256, f"{label}: pinned native digest")
    equal(evidence.sha(native["library"]), LIBRARY_SHA256, f"{label}: native image bytes")
    equal(native["build"]["MA_ENABLE_METAL"], "ON", f"{label}: Metal build")
    equal(native["build"]["CMAKE_BUILD_TYPE"], "RelWithDebInfo", f"{label}: build mode")
    equal(native["build"]["metallib_sha256"], METALLIB_SHA256, f"{label}: pinned shader digest")
    equal(evidence.sha(Path(native["library"]).parent / "kernels/metal_arrow.metallib"), METALLIB_SHA256,
          f"{label}: shader bytes")
    symbols = {"ma_chunked_inner_gather_i32", "ma_chunked_left_lookup_i32", "ma_chunked_left_lookup_i64"}
    equal(set(native["symbols"]), symbols, f"{label}: required native symbols")
    equal(set(native["bindings"]), symbols, f"{label}: all binding records")
    for symbol, mapped in native["bindings"].items():
        equal(Path(mapped).resolve(), Path(native["library"]).resolve(), f"{label}: {symbol} dladdr")
    equal(native["context_is_metal"], True, f"{label}: Metal context")
    positive(native["context_setup_ms"], f"{label}: context setup time", zero=True)


def audit(root, out, published, rehash_large=False, completed_only=False):
    evidence = Evidence(root)
    run, old_run = read(out / "run.json"), read(published / "run.json")
    need(not run.get("failure"), "Runner recorded a failure")
    if not completed_only:
        need(run.get("completed_at_utc"), "Full run has not completed")
    equal(run["measured_commit"], MEASURED, "Pinned orchestration commit")
    for field in ("merged_commit", "native_build_source_commit", "base_main"):
        equal(run[field], MERGED, "Pinned runner " + field)
    equal(run["source_status"], "", "Runner starts from clean sources")
    equal(run["library_sha256"], LIBRARY_SHA256, "Frozen native image")
    equal(run["metallib_sha256"], METALLIB_SHA256, "Frozen embedded shader")
    equal(run["metal_contract_sha256"], CONTRACT_SHA256, "Frozen independent contract")
    equal(run["materializer_source_sha256"], MATERIALIZER_SHA256, "Frozen shared materializer")
    equal(run["runner_sha256"], RUNNER_SHA256, "Frozen runner")
    equal(evidence.sha(out / "run_suite.py"), RUNNER_SHA256, "Archived runner bytes")
    equal(run["arms"], list(ARMS), "Three engine runner")
    equal(run["warmups_per_arm"], 1, "One warmup per arm")
    equal(run["timed_rounds"], 6, "Six timed rounds")
    equal(run["environment"]["MA_MEMORY_LIMIT"], "51539607552", "48 GiB native budget")
    equal(run["environment"]["POLARS_MAX_THREADS"], "20", "Polars thread environment")
    equal(run["host"]["cpu"], "Apple M1 Ultra", "Host CPU")
    equal((run["host"]["cpu_cores"], run["host"]["gpu_cores"], run["host"]["memory_bytes"]),
          (20, 64, 137438953472), "Host cores and memory")
    equal(run["build"], {"MA_ENABLE_METAL": "ON", "CMAKE_BUILD_TYPE": "RelWithDebInfo"}, "Runner build flags")
    files = source_manifest(evidence)
    equal(evidence.sha(out / "metal-contract.json"), CONTRACT_SHA256, "Archived contract bytes")
    contracts = read(out / "metal-contract.json")
    equal(set(contracts), {f"{q}-{tier}" for q, tier in CASES}, "All ten contracts")
    manifests = {}
    for tier in ("10m", "100m"):
        item = run["fixture_manifests"][tier]
        equal(item["file"], f"{tier}-manifest.json", "Manifest filename")
        equal(item["sha256"], MANIFEST_SHA256[tier], "Pinned manifest digest")
        equal(item["sha256"], old_run["fixture_manifests"][tier]["sha256"], "Original manifest digest")
        equal(evidence.sha(out / item["file"]), item["sha256"], "Archived manifest bytes")
        manifests[tier] = read(out / item["file"])
    qualifications = {}
    for name in ("configure.log", "build.log", "ctest.log", "python-joins.log"):
        path = out / "qualification" / name
        qualifications[name] = evidence.sha(path)
    need("100% tests passed, 0 tests failed out of 7" in (out / "qualification/ctest.log").read_text(), "Seven native qualifications passed")
    python_log = (out / "qualification/python-joins.log").read_text()
    need("Ran 25 tests" in python_log and python_log.rstrip().endswith("OK"), "25 Python qualifications passed")
    all_cases = run["cases"]
    equal([(c["query"], c["tier"]) for c in all_cases], list(CASES[:len(all_cases)]), "Serial canonical case order")
    if completed_only:
        cases = [c for c in all_cases if c.get("exit_code") == 0 and c.get("result_sha256")]
        need(cases, "No completed cases available")
    else:
        equal(len(all_cases), 10, "All ten cases")
        cases = all_cases
    old_entries = {(c["query"], c["tier"]): c for c in old_run["cases"]}
    checked = case_ties = round_ties = 0
    case_wins, round_wins, metal_wins = Counter(), Counter(), Counter()
    records = []
    previous_end = None
    for entry in cases:
        q, tier = entry["query"], entry["tier"]
        label = f"{q}-{tier}"
        equal(entry.get("exit_code"), 0, f"{label}: successful exit")
        start, end = (datetime.fromisoformat(entry[k]) for k in ("started_at_utc", "completed_at_utc"))
        need(end > start and (previous_end is None or start >= previous_end), f"{label}: sequential non-overlapping processes")
        previous_end = end
        positive(entry["elapsed_seconds"], f"{label}: process elapsed time")
        need(abs((end - start).total_seconds() - entry["elapsed_seconds"]) < 2, f"{label}: wall/monotonic duration agreement")
        argv = entry["argv"]
        for flag, value in (("--query", q), ("--library", run["library"]), ("--seed", "20261107")):
            equal(argv.count(flag), 1, f"{label}: CLI {flag}")
            equal(argv[argv.index(flag) + 1], value, f"{label}: CLI {flag} value")
        equal(argv[argv.index("-m") + 1], "bench.h2o_join_merged", f"{label}: correct harness module")
        equal(Path(argv[argv.index("--metal-contract") + 1]).name, "metal-contract.json", f"{label}: contract CLI")
        equal(entry["result"], label + ".json", f"{label}: final receipt name")
        path = out / entry["result"]
        need(not path.with_suffix(".partial").exists(), f"{label}: no incomplete stage")
        equal(evidence.sha(path), entry["result_sha256"], f"{label}: receipt bytes")
        receipt = read(path)
        receipt_start, receipt_end = (datetime.fromisoformat(receipt[k]) for k in ("started_at_utc", "completed_at_utc"))
        need(start <= receipt_start < receipt_end <= end, f"{label}: receipt within process times")
        equal((receipt["query"], receipt["tier"]), (q, tier), f"{label}: identity")
        equal(receipt["arms"], list(ARMS), f"{label}: only three engines")
        source_check(receipt, run, evidence, files, label)
        primary_path = published / (label + ".json")
        primary_sha = evidence.sha(primary_path)
        equal(primary_sha, old_entries[(q, tier)]["result_sha256"], f"{label}: original receipt digest")
        equal(primary_sha, evidence.source_sha(MERGED, str(primary_path.relative_to(root))), f"{label}: committed original receipt")
        equal(receipt["primary_sha256"], primary_sha, f"{label}: pinned original receipt")
        primary = read(primary_path)
        equal(receipt["peer_harness_sha256"], primary["harness_sha256"], f"{label}: original peer joins")
        equal(receipt["oracle_source_sha256"], primary["oracle_source_sha256"], f"{label}: original independent validator")
        equal(receipt["original_materializer_source_sha256"], primary["materializer_source_sha256"], f"{label}: original adapter provenance")
        equal(receipt["materializer_source_sha256"], MATERIALIZER_SHA256, f"{label}: actual merged adapter")
        equal(receipt["materializer_expected_sha256"], MATERIALIZER_SHA256, f"{label}: expected merged adapter")
        equal(receipt["materializer_policy"], MATERIALIZER_POLICY, f"{label}: adapter policy")
        equal(receipt["metal_contract_sha256"], CONTRACT_SHA256, f"{label}: recorded contract pin")
        equal(receipt["snapshot_contracts"], {"metal": contracts[label]}, f"{label}: recorded contract")
        manifest, (right_name, key, how) = manifests[tier], QUERIES[q]
        spec = manifest["queries"][q]
        equal((spec["right"], spec["key"], spec["how"]), (right_name, key, how), f"{label}: canonical operation")
        equal((receipt["key"], receipt["how"]), (key, how), f"{label}: measured operation")
        equal(receipt["input_rows"], 10_000_000 if tier == "10m" else 100_000_000, f"{label}: canonical size")
        for field in ("input_rows", "right_rows", "output_rows", "output_columns", "null_right_rows", "input_dtypes", "upstream_commit", "fixture_manifest_sha256"):
            equal(receipt[field], primary[field], f"{label}: canonical {field}")
        for field in ("output_rows", "output_columns", "null_right_rows"):
            equal(receipt[field], spec[field], f"{label}: manifest {field}")
        equal(receipt["fixture_manifest_sha256"], MANIFEST_SHA256[tier], f"{label}: selected manifest")
        for side, table in (("left", "left"), ("right", right_name)):
            info = receipt["inputs"][side]
            equal(info["sha256"], primary["inputs"][side]["sha256"], f"{label}: original {side} input SHA")
            equal(info["sha256"], manifest["tables"][table]["feather_sha256"], f"{label}: manifest {side} input SHA")
            equal(info["rows"], manifest["tables"][table]["rows"], f"{label}: {side} input rows")
            if rehash_large:
                equal(evidence.sha(info["path"]), info["sha256"], f"{label}: {side} input bytes")
        if receipt["reference_origin"] == "published-index":
            equal(receipt["reference_sha256"], primary["reference_sha256"], f"{label}: original oracle digest")
        else:
            equal(receipt["reference_origin"], "regenerated-independent-polars-index", f"{label}: oracle origin")
        if rehash_large:
            equal(evidence.sha(receipt["polars_reference"]), receipt["reference_sha256"], f"{label}: oracle bytes")
        for version in VERSIONS:
            equal(receipt[version], primary[version], f"{label}: unchanged {version} version")
        for field in ("pyarrow_threads", "duckdb_threads", "polars_oracle_threads"):
            equal(receipt[field], 20, f"{label}: {field}")
        need(receipt["duckdb_plan"].count("PANDAS_SCAN") >= 2, f"{label}: two DuckDB scans")
        equal(receipt["memory_limit_setting"], "51539607552", f"{label}: memory budget")
        for field in ("dtype_policy", "validation"):
            equal(receipt[field], primary[field], f"{label}: unchanged {field}")
        for arm in ("duckdb", "pyarrow"):
            equal(receipt["timing"][arm], primary["timing"][arm], f"{label}: unchanged {arm} timing boundary")
        equal(receipt["timing"]["metal"], "Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction", f"{label}: Metal timing boundary")
        for field, elapsed in receipt["setup"].items():
            if field.endswith("_ms"):
                positive(elapsed, f"{label}: setup {field}", zero=True)
        schema = output_schema(primary)
        equal(receipt["expected_output_representation"], schema, f"{label}: independently derived full output schema")
        _, imports, dispatches, packing = snapshot_contract(primary, contracts[label])
        equal(tuple(imports[n] for n in ("unregistered_imports", "imported_bytes")), IMPORTS[label], f"{label}: derived import totals")
        equal(contracts[label]["residency"], imports, f"{label}: exact snapshot contract")
        expected_counters = {"gpu_operations": 1, "gpu_dispatches": dispatches, "gpu_command_buffers": 3}
        equal(contracts[label]["counters"], expected_counters, f"{label}: exact execution contract")
        equal(receipt["seed"], 20261107, f"{label}: schedule seed")
        orders = [list(order) for order in itertools.permutations(ARMS)]
        random.Random(20261107).shuffle(orders)
        equal(receipt["schedule_orders"], orders, f"{label}: seeded six permutations")
        equal(receipt["schedule_balance"], {"per_arm_per_position": 2, "per_ordered_within_round_adjacent_pair": 2}, f"{label}: balance metadata")
        equal((receipt["warmup_calls_per_arm"], receipt["timed_calls_per_arm"]), (1, 6), f"{label}: repetition counts")
        equal((receipt["expected_full_validations"], receipt["completed_full_validations"]), (21, 21), f"{label}: full validation counts")
        rounds = receipt["rounds"]
        equal([row["order"] for row in rounds], orders, f"{label}: executed seeded order")
        for row in rounds:
            equal(list(row["arms"]), row["order"], f"{label}: actual insertion order")
        for arm in ARMS:
            for position in range(3):
                equal(sum(row["order"][position] == arm for row in rounds), 2, f"{label}: balanced positions")
        for pair in itertools.permutations(ARMS, 2):
            equal(sum(tuple(row["order"][i:i+2]) == pair for row in rounds for i in range(2)), 2, f"{label}: balanced adjacent pairs")
        measured_total = 0
        for sample in [receipt["warmups"], *(row["arms"] for row in rounds)]:
            equal(set(sample), set(ARMS), f"{label}: complete sample")
            for arm, item in sample.items():
                validation = item["validation"]
                positive(item["ms"], f"{label}: {arm} positive time")
                positive(item["validation_ms"], f"{label}: {arm} validation time", zero=True)
                measured_total += item["ms"] + item["validation_ms"]
                equal(validation["exact"], True, f"{label}: {arm} exact output")
                equal(validation["matches"], "polars-index-reference-and-complete-source-payloads", f"{label}: independent full-output oracle")
                for field, expected in (("rows", receipt["output_rows"]), ("columns_checked", len(receipt["output_columns"])), ("null_right_rows", receipt["null_right_rows"])):
                    equal(validation[field], expected, f"{label}: {arm} {field}")
                for field, expected in schema.items():
                    equal(validation[field], expected, f"{label}: {arm} strict {field}")
                checked += 1
                if arm == "metal":
                    for field, expected in imports.items():
                        equal(item["residency"][field], expected, f"{label}: {field}")
                    for field in ("hits", "native_hit_bytes", "registered"):
                        equal(item["residency"][field], 0, f"{label}: fresh snapshots {field}")
                    equal(item["residency"]["misses"], imports["unregistered_imports"], f"{label}: snapshot misses")
                    for field, expected in expected_counters.items():
                        equal(item["counters"][field], expected, f"{label}: {field}")
                    positive(item["counters"]["gpu_time_ns"], f"{label}: positive measured GPU time")
                    positive(item["counters"]["host_wait_ns"], f"{label}: host wait", zero=True)
                    memory = item["native_memory_with_result"]
                    need(memory["peak_bytes"] >= memory["total_bytes"] >= memory["owned_bytes"] >= 0, f"{label}: native memory accounting")
                else:
                    material = item["materialization"]
                    route = "aligned-categorical-code-arrow" if arm == "pyarrow" else "aligned-categorical-code-pandas"
                    equal(material["route"], route, f"{label}: {arm} optimized adapter route")
                    for stage in STAGES[arm]:
                        positive(material[stage], f"{label}: {arm} {stage}", zero=True)
                    need(sum(material[stage] for stage in STAGES[arm]) <= item["ms"] + 0.01, f"{label}: {arm} stage timing bound")
        need(measured_total < entry["elapsed_seconds"] * 1000, f"{label}: timed work within process wall time")
        stats = {arm: {"median": median(r["arms"][arm]["ms"] for r in rounds),
                       "min": min(r["arms"][arm]["ms"] for r in rounds),
                       "max": max(r["arms"][arm]["ms"] for r in rounds)} for arm in ARMS}
        medians = {arm: values["median"] for arm, values in stats.items()}
        equal(medians, receipt["median_ms"], f"{label}: recomputed medians")
        equal(medians, entry["median_ms"], f"{label}: runner medians")
        equal({arm: {key: stats[arm][key] for key in ("min", "max")} for arm in ARMS}, receipt["range_ms"], f"{label}: recomputed ranges")
        stage_medians = {arm: {stage: median(r["arms"][arm]["materialization"][stage] for r in rounds)
                              for stage in STAGES[arm]} for arm in ("duckdb", "pyarrow")}
        equal(stage_medians, receipt["median_materialization_ms"], f"{label}: recomputed stage medians")
        best = winners(medians)
        case_wins.update(best)
        case_ties += len(best) > 1
        local_wins, local_ties = Counter(), 0
        for row in rounds:
            fastest = winners({arm: row["arms"][arm]["ms"] for arm in ARMS})
            if len(fastest) == 1:
                round_wins.update(fastest)
                local_wins.update(fastest)
            else:
                round_ties += 1
                local_ties += 1
        comparisons = {}
        for peer in ("duckdb", "pyarrow"):
            ratios = [r["arms"][peer]["ms"] / r["arms"]["metal"]["ms"] for r in rounds]
            wins = sum(r["arms"]["metal"]["ms"] < r["arms"][peer]["ms"] for r in rounds)
            metal_wins[peer] += wins
            comparison = {"wins": wins, "median_peer_over_metal_ratio": median(ratios),
                          "min_peer_over_metal_ratio": min(ratios), "max_peer_over_metal_ratio": max(ratios)}
            equal(receipt["metal_paired_comparison"][peer], comparison, f"{label}: recomputed comparison with {peer}")
            comparisons[peer] = {**comparison, "ratio_of_medians": medians[peer] / medians["metal"],
                                 "ties": sum(r["arms"][peer]["ms"] == r["arms"]["metal"]["ms"] for r in rounds)}
        records.append({"case": label, "stats_ms": stats, "median_materialization_ms": stage_medians,
                        "case_winners": best, "sole_fastest_rounds": {a: local_wins[a] for a in ARMS},
                        "tied_rounds": local_ties, "metal_paired_comparison": comparisons,
                        "metal_imports": imports, "metal_gpu_dispatches": dispatches,
                        "rhs_packing_selected": packing, "validated_outputs": 21})
    equal(checked, len(cases) * 21, "Complete checked-output total")
    equal(sum(round_wins.values()) + round_ties, len(cases) * 6, "Complete checked-round total")
    return {"audit_passed": True, "audit_scope": "completed cases only" if completed_only else "complete ten-case suite",
            "audited_at_utc": datetime.now(timezone.utc).isoformat(), "report_directory": str(out),
            "merged_commit": MERGED, "measured_commit": MEASURED, "merged_source_sha256": SOURCE_SHA256,
            "library_sha256": LIBRARY_SHA256, "metallib_sha256": METALLIB_SHA256,
            "materializer_source_sha256": MATERIALIZER_SHA256, "metal_contract_sha256": CONTRACT_SHA256,
            "cases": len(cases), "validated_outputs": checked, "paired_rounds": len(cases) * 6,
            "case_wins_including_ties": {a: case_wins[a] for a in ARMS}, "tied_case_medians": case_ties,
            "sole_fastest_rounds": {a: round_wins[a] for a in ARMS}, "tied_rounds": round_ties,
            "metal_pairwise_wins": {a: metal_wins[a] for a in ("duckdb", "pyarrow")},
            "qualification_log_sha256": qualifications, "native_tests_passed": 7, "python_tests_passed": 25,
            "hashes_read": len(evidence.digests), "native_binding_evidence": "all three recorded dladdr paths match selected image",
            "large_files": "bytes rehashed once per distinct path" if rehash_large else "pinned input/reference hash chains compared; large bytes not reread",
            "results": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--published-dir", type=Path)
    parser.add_argument("--rehash-large", action="store_true", help="Also stream input/oracle bytes; expensive I/O, use after measurements")
    parser.add_argument("--completed-only", action="store_true", help="Audit only finished receipts while measurement continues; never claims a full-suite pass")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = (args.report_dir or root / "bench/results" / NAME).resolve(strict=True)
    published = (args.published_dir or root / "bench/results" / PRIOR_NAME).resolve(strict=True)
    print(json.dumps(audit(root, out, published, args.rehash_large, args.completed_only), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError, TypeError, subprocess.CalledProcessError) as error:
        print(json.dumps({"audit_passed": False, "error": str(error)}), file=sys.stderr)
        raise SystemExit(1) from error
