"""Independent read-only audit of the complete merged input-copy/driver suite.

Does not import benchmark code or open Metal. Source, receipt and native-image
hashes are checked against explicit pins. Large fixture/reference bytes are
optional because every benchmark case already rehashed its complete inputs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys
import xml.etree.ElementTree as ET

SCRIPT = Path(__file__).resolve()
BUILD_ROOT = SCRIPT.parent.parent / "h2o-main"
ROOT = (BUILD_ROOT if (BUILD_ROOT / "python/metal_arrow").is_dir() else
        next((p for p in SCRIPT.parents if (p / "python/metal_arrow").is_dir()), BUILD_ROOT))
NAME = "h2o-merged-input-driver-joins-pandas-m1-ultra-2026-11-07"
ORIGINAL_NAME = "h2o-joins-pandas-m1-ultra-2026-11-07"
BASELINE_NAME = "h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07"
BASELINE = "c93d16a3fa183c3276f986707c9eb4062cc52a5a"
BASELINE_LIBRARY = "8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa"
BASELINE_METALLIB = "cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294"
CONTRACT_SHA256 = "c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac"
MATERIALIZER_SHA256 = "9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307"
# Freeze these once the final implementation build and serial runner are fixed.
PINNED_SOURCE_COMMIT = 'af4289401eff7402d848c707bc38ab6c6828ca5e'
PINNED_LIBRARY_SHA256 = '44543760c4f72be347028bd71afbe94d888835daa2b1a70b61506cafe9b32784'
PINNED_METALLIB_SHA256 = 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
PINNED_RUNNER_SHA256 = '6fdd815e8ea6e320982556f8e042c4d2bb0e2f662bcf2561c98de6ca34ce6920'
PINNED_SOURCE_EQUALITY_SHA256 = 'f08b9fcff7eea40c9da21aecb2eaface34f686d99935bfff52f568c57dbcf8cb'
PINNED_QUALIFICATION_GATE_SHA256 = '9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a'
SOURCE_PATHS = ("CMakeLists.txt", "CMakePresets.json", "cmake", "include", "src", "python", "tests", "bench")
ARMS = {"suite": ("metal", "duckdb", "pyarrow")}
SYMBOLS = {"ma_chunked_inner_gather_i32", "ma_chunked_left_lookup_i32", "ma_chunked_left_lookup_i64"}
WRITABLE_SYMBOLS = {"ma_chunked_inner_gather_i32_writable", "ma_writable_buffer_data",
                    "ma_writable_buffer_retain", "ma_writable_buffer_release"}
ALLOCATOR_SYMBOLS = {"ma_context_memory_info", "ma_context_cache_limit", "ma_context_execution_info"}
STAGES = {
    "pyarrow": ("input_preparation_ms", "arrow_conversion_ms", "join_ms", "numeric_to_pandas_ms", "pandas_assembly_ms"),
    "duckdb": ("input_preparation_ms", "registration_ms", "query_and_fetch_ms", "pandas_assembly_ms"),
}
HELPERS = ("h2o_join_pandas.py", "h2o_join_oracle.py", "h2o_join_materialize.py", "h2o_join_replay.py",
           "h2o_run.py", "h2o_input.py", "h2o_q7_import_paired.py", "h2o_join_j5.py")
MANIFEST_SHA256 = {
    "10m": "68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34",
    "100m": "59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6",
}
QUERIES = {"j1": ("small", "id1", "inner"), "j2": ("medium", "id2", "inner"),
           "j3": ("medium", "id2", "left"), "j4": ("medium", "id5", "inner"),
           "j5": ("big", "id3", "inner")}
ALL_CASES = tuple((q, tier) for tier in ("10m", "100m") for q in QUERIES)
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


def source_manifest(evidence, commit):
    """Reconstruct source metadata independently from immutable Git blobs."""
    files, combined = {}, hashlib.sha256()
    for entry in evidence.git('ls-tree', '-rz', '--full-tree', commit, '--', *SOURCE_PATHS).split(b'\0'):
        if not entry:
            continue
        metadata, raw_name = entry.split(b'\t', 1)
        mode, kind, blob = metadata.decode().split()
        name = raw_name.decode()
        if name.startswith('bench/results/'):
            continue
        need(kind == 'blob' and mode in ('100644', '100755'), 'Unexpected source entry: ' + name)
        files[name] = {'git_blob': blob, 'sha256': evidence.source_sha(commit, name)}
    for name, item in sorted(files.items()):
        combined.update(name.encode() + b'\0' + bytes.fromhex(item['sha256']))
    need(files, 'Empty source manifest')
    return files, combined.hexdigest()


def source_check(receipt, run, evidence, manifests, commits, library_sha, metallib_sha, label):
    metal_arms = {'metal', 'before'} if run['mode'] == 'paired' else {'metal'}
    for field in ('source', 'source_provenance', 'native'):
        equal(set(receipt[field]), metal_arms, f'{label}: exactly required native {field} entries')
    equal(receipt['source_commit'], commits['metal'], f'{label}: candidate source commit')
    equal(receipt['baseline_commit'], BASELINE, f'{label}: merged baseline commit')
    equal(receipt['timed_sources_rechecked_at_completion'], True, f'{label}: completion source check')
    equal(receipt['allow_dirty'], False, f'{label}: no development override')
    for arm in metal_arms:
        files, digest = manifests[arm]
        source, provenance, native = (receipt[name][arm] for name in ('source', 'source_provenance', 'native'))
        equal(source['commit'], commits[arm], f'{label}: {arm} package checkout commit')
        equal(source['source_status'], '', f'{label}: {arm} clean package')
        equal((source['python_files'], source['python_sha256']), evidence.package(commits[arm]),
              f'{label}: {arm} exact Python package bytes')
        equal(provenance['source_commit'], commits[arm], f'{label}: {arm} source pin')
        equal(provenance['checkout_head'], commits[arm], f'{label}: {arm} checkout pin')
        equal(provenance['checkout'], source['checkout'], f'{label}: {arm} checkout path')
        equal(provenance['source_paths'], list(SOURCE_PATHS), f'{label}: {arm} full source scope')
        equal(provenance['source_file_count'], len(files), f'{label}: {arm} source count')
        equal(provenance['source_sha256'], digest, f'{label}: {arm} source tree digest')
        equal(provenance['files'], files, f'{label}: {arm} every source blob and hash')
        equal(provenance['source_status'], '', f'{label}: {arm} clean source tree')
        equal(provenance['timed_implementation_matches_commit'], True, f'{label}: {arm} source equality')
        expected_library = library_sha if arm == 'metal' else BASELINE_LIBRARY
        expected_shader = metallib_sha if arm == 'metal' else BASELINE_METALLIB
        library_field = 'library' if arm == 'metal' else 'baseline_library'
        equal(native['library'], run[library_field], f'{label}: {arm} selected native image')
        equal(native['library_sha256'], expected_library, f'{label}: {arm} image digest')
        equal(evidence.sha(native['library']), expected_library, f'{label}: {arm} actual native bytes')
        equal(native['build']['MA_ENABLE_METAL'], 'ON', f'{label}: {arm} Metal build')
        equal(native['build']['CMAKE_BUILD_TYPE'], 'RelWithDebInfo', f'{label}: {arm} build mode')
        equal(native['build']['metallib_sha256'], expected_shader, f'{label}: {arm} shader digest')
        equal(evidence.sha(Path(native['library']).parent / 'kernels/metal_arrow.metallib'), expected_shader,
              f'{label}: {arm} actual shader bytes')
        expected_symbols = SYMBOLS | WRITABLE_SYMBOLS | ALLOCATOR_SYMBOLS | (set(run['extra_metal_symbols']) if arm == 'metal' else set())
        equal(set(native['symbols']), expected_symbols, f'{label}: {arm} mapped entry points')
        equal(set(native['bindings']), expected_symbols, f'{label}: {arm} complete bindings')
        for symbol, path in native['bindings'].items():
            equal(Path(path).resolve(), Path(native['library']).resolve(), f'{label}: {arm} {symbol} dladdr')
        equal(native['context_is_metal'], True, f'{label}: {arm} positive Metal context')
        positive(native['context_setup_ms'], f'{label}: {arm} context creation time', zero=True)
    equal(set(receipt['dependency_provenance']), metal_arms, f'{label}: complete dependency arm inventory')
    for arm in metal_arms:
        files, combined = {}, hashlib.sha256()
        for raw in evidence.git('ls-tree', '-rz', '--full-tree', commits[arm], '--', 'third_party').split(b'\0'):
            if not raw:
                continue
            metadata, raw_name = raw.split(b'\t', 1)
            mode, kind, blob = metadata.decode().split()
            name = raw_name.decode()
            need(kind == 'blob' and mode in ('100644', '100755'), f'{label}: dependency entry type')
            files[name] = {'git_blob': blob, 'sha256': evidence.source_sha(commits[arm], name)}
            equal(evidence.sha(Path(receipt['source'][arm]['checkout']) / name), files[name]['sha256'], f'{label}: actual dependency ' + name)
        for name, item in sorted(files.items()):
            combined.update(name.encode() + b'\0' + bytes.fromhex(item['sha256']))
        equal(receipt['dependency_provenance'][arm], {'source_commit': commits[arm], 'source_paths': ['third_party'],
              'source_status': '', 'source_file_count': len(files), 'source_sha256': combined.hexdigest(), 'files': files},
              f'{label}: complete vendored dependency provenance')
    modules = receipt['runtime_module_mappings']
    required = {'metal_arrow', 'metal_arrow._join', 'metal_arrow._ffi', 'metal_arrow._residency',
                'bench.h2o_join_replay', 'bench.h2o_join_materialize', 'bench.h2o_join_oracle', 'bench.h2o_join_pandas'}
    if 'before' in metal_arms:
        required |= {'metal_arrow_join_before', 'metal_arrow_join_before._join', 'metal_arrow_join_before._ffi'}
    need(required.issubset(modules), f'{label}: required runtime module mappings')
    for name, item in modules.items():
        if name == 'metal_arrow_join_before' or name.startswith('metal_arrow_join_before.'):
            arm, normal = 'before', name.replace('metal_arrow_join_before', 'metal_arrow', 1)
        else:
            arm, normal = 'metal', name
        need(arm in metal_arms, f'{label}: unexpected baseline package mapping')
        relative = Path(item['path']).relative_to(receipt['source'][arm]['checkout']).as_posix()
        stem = ('python/' if normal.startswith('metal_arrow') else '') + normal.replace('.', '/')
        need(relative in (stem + '.py', stem + '/__init__.py'), f'{label}: module name/path mismatch for {name}')
        files = manifests[arm][0]
        need(relative in files, f'{label}: unmapped source {relative}')
        equal(item['sha256'], files[relative]['sha256'], f'{label}: loaded {name} bytes')
    helpers = {'harness_sha256': 'h2o_join_overhead.py', 'replay_source_sha256': 'h2o_join_replay.py',
               'peer_harness_sha256': 'h2o_join_pandas.py', 'materializer_source_sha256': 'h2o_join_materialize.py',
               'oracle_source_sha256': 'h2o_join_oracle.py'}
    for field, filename in helpers.items():
        commit = commits['metal'] if field == 'harness_sha256' else BASELINE
        equal(receipt[field], evidence.source_sha(commit, 'bench/' + filename), f'{label}: committed {filename}')
    pins = {name: evidence.source_sha(BASELINE, 'bench/' + name) for name in HELPERS}
    equal(receipt['helper_pins'], pins, f'{label}: explicit unchanged peer/timing/validation helpers')
    for name, digest in pins.items():
        equal(evidence.source_sha(commits['metal'], 'bench/' + name), digest, f'{label}: candidate keeps {name} unchanged')


CHECK_SCOPES = {
    'ctest-metal': 'all configured CTest tests',
    'ctest-cpu': 'all configured CTest tests',
    's1-metal': 'unittest discovery: tests/s1',
    's1-cpu': 'unittest discovery: tests/s1',
    'pandas-metal': 'unittest discovery: tests/pandas',
    'polars-metal': 'unittest discovery: tests/polars',
    'previous-native-compat': 'unittest: test_join_unique test_join_writable',
    'pre-writable-compat': 'unittest: test_join_unique',
}
COMPATIBLE_NATIVE_SHA256 = {
    'previous-native-compat': '8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa',
    'pre-writable-compat': '635748fee55fc3f84698ecd89f28952d8a400cd385ec59a859533c275dd50e12',
}
QUALIFICATION_RUNNER_SHA256 = '5bcd17a7ff05f56c24543ee91f70c5011eb4b26c5071ba1a0dd17113f0a7ee26'


def qualification_check(directory, root, source_commit, library_sha, metallib_sha, before_utc):
    """Validate fresh source-bound checks; test totals are derived from logs."""
    directory, root = Path(directory).resolve(strict=True), Path(root).resolve(strict=True)

    def need(condition, message):
        if not condition:
            raise ValueError('Qualification: ' + message)

    def digest(path):
        with Path(path).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    def within(name):
        value = (directory / name).resolve(strict=True)
        need(value.is_relative_to(directory), 'path escapes archive: ' + name)
        return value

    def read(name):
        return json.loads(within(name).read_text())

    tree = lambda name: subprocess.check_output(
        ['git', '-C', str(root), 'rev-parse', source_commit + ':' + name], text=True).strip()
    build, cpu = read('build-source.json'), read('cpu/build-source.json')
    for identity, metal in ((build, True), (cpu, False)):
        expected = {'source_commit': source_commit, 'MA_ENABLE_METAL': 'ON' if metal else 'OFF',
                    'CMAKE_BUILD_TYPE': 'RelWithDebInfo', 'native_source_tree': tree('src'),
                    'header_source_tree': tree('include'), 'third_party_source_tree': tree('third_party')}
        need(all(identity.get(k) == v for k, v in expected.items()), 'native build source/flags differ')
    need(build['library_sha256'] == library_sha and build['metallib_sha256'] == metallib_sha,
         'candidate image/shader differs')
    record = read('checks.json')
    need(record['schema_version'] == 1 and record['source_commit'] == source_commit, 'check identity differs')
    need(record.get('passed') is True and 'failed_step' not in record, 'qualification incomplete or failed')
    worker = within('qualify_candidate.py')
    need(QUALIFICATION_RUNNER_SHA256 is not None, 'qualification runner source must be frozen')
    need(digest(worker) == record['runner_sha256'] == QUALIFICATION_RUNNER_SHA256, 'qualification worker source differs')
    snapshot = read('source-snapshot.json')
    names = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', '--name-only', source_commit, '--',
        'CMakeLists.txt', 'CMakePresets.json', 'cmake', 'include', 'src', 'python', 'tests', 'bench', 'third_party'], text=True).splitlines()
    files = {}
    for name in names:
        if name.startswith('bench/results/'):
            continue
        blob = subprocess.check_output(['git', '-C', str(root), 'show', source_commit + ':' + name])
        files[name] = hashlib.sha256(blob).hexdigest()
        need(digest(root / name) == files[name], 'qualified source differs: ' + name)
    combined = hashlib.sha256()
    for name, sha in sorted(files.items()):
        combined.update(name.encode() + b'\0' + bytes.fromhex(sha))
    need(snapshot == {'source_commit': source_commit, 'source_file_count': len(files),
        'source_sha256': combined.hexdigest(), 'files': files}, 'complete qualification source manifest differs')
    need(record['source_sha256'] == combined.hexdigest(), 'qualification source pin differs')
    start, end = (datetime.fromisoformat(record[k]) for k in ('started_at_utc', 'completed_at_utc'))
    need(start < end <= datetime.fromisoformat(before_utc), 'checks did not finish before measurement')
    capability = record['metal_capability']
    need(capability == {'context_is_metal': True, 'writable_abi': True, 'library_sha256': library_sha},
         'missing positive Metal/writable proof')
    checks = record['checks']
    need(len(checks) == len(CHECK_SCOPES) and {row['id'] for row in checks} == set(CHECK_SCOPES),
         'required check inventory differs')
    result = {}
    for row in checks:
        name = row['id']
        need(row['source_commit'] == source_commit and row['exit_code'] == 0, name + ': source/exit differs')
        need(row['scope'] == CHECK_SCOPES[name], name + ': full check scope differs')
        t0, t1 = (datetime.fromisoformat(row[k]) for k in ('started_at_utc', 'completed_at_utc'))
        need(start <= t0 < t1 <= end, name + ': timestamp outside fresh run')
        need(Path(row['cwd']).resolve() == root, name + ': wrong working source')
        argv, env = row['argv'], row['environment']
        need(isinstance(argv, list) and argv and all(isinstance(v, str) for v in argv), name + ': missing exact command')
        need(not any(v in ('-O', '-OO') for v in argv) and env.get('PYTHONOPTIMIZE') in (None, '', '0'),
             name + ': Python assertions disabled')
        need(row['tests_run'] > 0 and row['tests_passed'] > 0
             and row['tests_failed'] == row['tests_errors'] == 0
             and row['tests_run'] == sum(row[k] for k in ('tests_passed', 'tests_skipped', 'tests_failed', 'tests_errors')),
             name + ': unsuccessful/inconsistent test counts')
        image = Path(row['library']).resolve(strict=True)
        expected_sha = (cpu['library_sha256'] if name.endswith('-cpu') else library_sha)
        if name in ('previous-native-compat', 'pre-writable-compat'):
            expected_sha = COMPATIBLE_NATIVE_SHA256[name]
            need(row['library_sha256'] == expected_sha, name + ': wrong previous image role')
        need(row['library_sha256'] == expected_sha == digest(image), name + ': native image differs')
        log_path = within(row['log'])
        need(digest(log_path) == row['log_sha256'], name + ': log bytes differ')
        log = log_path.read_text(errors='replace')
        if name.startswith('ctest-'):
            need(Path(argv[0]).name == 'ctest' and '--test-dir' in argv,
                 name + ': CTest invocation missing')
            need(not any(v in ('-R', '-E', '-L', '-LE', '-I', '--tests-regex', '--exclude-regex',
                              '--label-regex', '--label-exclude', '--tests-information', '--rerun-failed') for v in argv),
                 name + ': filtered CTest run')
            need(Path(argv[argv.index('--test-dir') + 1]).resolve() == image.parent,
                 name + ': CTest build differs from image')
            counts = re.findall(r'100% tests passed, 0 tests failed out of (\d+)', log)
            need(counts == [str(row['tests_run'])], name + ': CTest count differs from saved log')
            junit_path = within(row['junit'])
            need(digest(junit_path) == row['junit_sha256'], name + ': JUnit bytes differ')
            tests = ET.parse(junit_path).getroot().findall('.//testcase')
            need(len(tests) == row['tests_run'] and sum(test.find('skipped') is not None for test in tests) == row['tests_skipped']
                 and not any(test.find('failure') is not None or test.find('error') is not None for test in tests),
                 name + ': JUnit outcome/count differs')
        else:
            need(env.get('MA_LIBRARY') == str(image) and env.get('MA_S1_LIBRARY') == str(image),
                 name + ': package/test native bindings differ')
            storage = 'cpu' if name.endswith('-cpu') else 'metal'
            need(env.get('MA_S1_ARROW_STORAGE') == storage, name + ': storage route differs')
            need('--unittest-worker' in argv and Path(argv[2]).name == worker.name,
                 name + ': wrong qualification worker')
            need(digest(Path(argv[2])) == QUALIFICATION_RUNNER_SHA256, name + ': actual worker changed')
            for flag, value in (('--root', str(root)), ('--commit', source_commit), ('--library', str(image)),
                                ('--library-sha256', expected_sha), ('--kind', storage),
                                ('--writable', 'no' if name == 'pre-writable-compat' else 'yes')):
                need(argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value, name + ': wrong worker flag ' + flag)
            target = CHECK_SCOPES[name].split(': ', 1)[1]
            if 'discovery:' in CHECK_SCOPES[name]:
                need(argv.count('--discover') == 1 and argv[argv.index('--discover') + 1] == target
                     and '--module' not in argv, name + ': missing full unittest discovery')
            else:
                modules = [argv[index + 1] for index, value in enumerate(argv) if value == '--module']
                need('--discover' not in argv and modules == target.split(), name + ': compatibility modules differ')
            proofs = re.findall(r'^QUALIFICATION_CAPABILITY (.+)$', log, re.M)
            need(len(proofs) == 1 and json.loads(proofs[0]) == row['capability'], name + ': capability log differs')
            proof = row['capability']
            need(proof['context_is_metal'] == (storage == 'metal')
                 and proof['writable_abi'] == (name != 'pre-writable-compat')
                 and proof['library_sha256'] == expected_sha and Path(proof['library']).resolve() == image,
                 name + ': positive native capability differs')
            need(Path(proof['python_package']).resolve() == root / 'python/metal_arrow/__init__.py'
                 and all(Path(value).resolve() == image for value in proof['bindings'].values()),
                 name + ': package/native symbol binding differs')
            machine_counts = re.findall(r'^QUALIFICATION_COUNTS (.+)$', log, re.M)
            need(len(machine_counts) == 1, name + ': missing machine counts')
            counts = json.loads(machine_counts[0])
            need(all(row[key] == value for key, value in counts.items()), name + ': machine counts differ')
            pattern = r'Ran (\d+) tests? in [^\n]+\n\s*OK(?: \(skipped=(\d+)\))?'
            matches = re.findall(pattern, log)
            need(len(matches) == 1 and int(matches[0][0]) == row['tests_run']
                 and int(matches[0][1] or 0) == row['tests_skipped'],
                 name + ': successful unittest count differs from saved log')
            if name == 's1-metal':
                need('Positive Metal context and writable' in log, name + ': missing positive runtime proof')
        result[name] = {key: row[key] for key in ('scope', 'tests_run', 'tests_passed', 'tests_skipped',
                                                 'library_sha256', 'log', 'log_sha256')}
    return {'source_snapshot_sha256': digest(within('source-snapshot.json')),
            'qualification_runner_sha256': QUALIFICATION_RUNNER_SHA256, 'checks_sha256': digest(within('checks.json')), 'build_source_sha256': digest(within('build-source.json')),
            'cpu_build_source_sha256': digest(within('cpu/build-source.json')), 'checks': result,
            'completed_at_utc': record['completed_at_utc']}


def merged_source_equality(evidence, out, source_commit):
    """Independently reconstruct the merged-versus-measured Git file identity."""
    path = out / 'qualification/merged-source-equality.json'
    equal(evidence.sha(path), PINNED_SOURCE_EQUALITY_SHA256, 'Frozen merged source-equality receipt')
    record = read(path)
    previous = '689637981c449bf319280cfb7c12a35282078a50'
    protected = [*SOURCE_PATHS, 'third_party']
    def entries(commit):
        result = {}
        for line in evidence.git('ls-tree', '-r', commit, '--', *protected).splitlines():
            metadata, raw_name = line.split(b'\t', 1)
            mode, kind, blob = metadata.decode().split()
            name = raw_name.decode()
            if name.startswith('bench/results/'):
                continue
            equal(kind, 'blob', 'Protected source is a committed blob: ' + name)
            result[name] = {'mode': mode, 'blob': blob}
        return result
    files = entries(source_commit)
    equal(files, entries(previous), 'Merged protected source modes/blob IDs equal prior measured version')
    trees = {name: {'previous': evidence.git('rev-parse', previous+':'+name).decode().strip(),
                    'merged': evidence.git('rev-parse', source_commit+':'+name).decode().strip()}
             for name in ('src', 'include', 'third_party', 'python', 'tests', 'cmake')}
    need(all(value['previous'] == value['merged'] for value in trees.values()), 'Merged protected tree identity differs')
    equal(record, {'schema_version': 1, 'source_commit': source_commit, 'previous_source_commit': previous,
                   'compared_paths': protected, 'excluded_paths': ['bench/results'],
                   'compared_file_count': len(files), 'identical': True, 'files': files, 'trees': trees,
                   'qualification_runner_sha256': QUALIFICATION_RUNNER_SHA256,
                   'metal_contract_sha256': CONTRACT_SHA256}, 'Reconstructed merged source-equality evidence')
    return {'sha256': PINNED_SOURCE_EQUALITY_SHA256, 'compared_file_count': len(files),
            'source_commit': source_commit, 'previous_source_commit': previous, 'identical': True}


def audit(root, out, source_commit, library_sha, metallib_sha=None, runner_sha=None,
          rehash_large=False, completed_only=False, selected_cases=None, qualification_gate_sha=None):
    evidence = Evidence(root)
    run = read(out / 'run.json')
    mode = run['mode']
    equal(mode, 'suite', 'Merged rerun supports the complete suite only')
    need(not completed_only and selected_cases is None, 'Partial or selected-case audits are not supported for this merged rerun')
    arms = ARMS[mode]
    metal_arms = tuple(a for a in arms if a in ('before', 'metal'))
    cases_expected = ALL_CASES
    need(len(set(cases_expected)) == len(cases_expected) and all(case in ALL_CASES for case in cases_expected), 'Invalid selected cases')
    need(mode != 'paired' or all(q in ('j2', 'j4', 'j5') for q, _ in cases_expected), 'Unsupported paired query')
    equal(run['case_plan'], [{'query': q, 'tier': tier} for q, tier in cases_expected], 'Explicit complete case plan')
    equal(run['complete_ten_case_suite'], mode == 'suite' and cases_expected == ALL_CASES, 'Full suite scope metadata')
    rounds_expected, samples_expected, balance = (6, 21, 2) if mode == 'suite' else (8, 18, 4)
    need(not run.get('failure'), 'Runner recorded a failure')
    if not completed_only:
        need(run.get('completed_at_utc'), 'Run has not completed')
    equal(run['measured_commit'], source_commit, 'Explicit candidate source commit')
    equal(run['baseline_commit'], BASELINE, 'Frozen merged baseline')
    equal(source_commit, PINNED_SOURCE_COMMIT, 'Pinned merged source commit')
    equal(run['base_main'], PINNED_SOURCE_COMMIT, 'Pinned merged origin/main')
    equal(run['source_role'], 'merged-main-rerun', 'Merged rerun identity')
    equal(run['merged_main_commit'], PINNED_SOURCE_COMMIT, 'Merged main source identity')
    equal(run['source_status'], '', 'Runner starts from clean source')
    equal(run['library_sha256'], library_sha, 'Explicit candidate native digest')
    metallib_sha = metallib_sha or run['metallib_sha256']
    equal(run['metallib_sha256'], metallib_sha, 'Expected shader digest')
    equal(run['metal_contract_sha256'], CONTRACT_SHA256, 'Unchanged schema-derived contract')
    equal(run['materializer_source_sha256'], MATERIALIZER_SHA256, 'Unchanged shared adapter')
    if runner_sha is not None:
        equal(run['runner_sha256'], runner_sha, 'Explicit runner digest')
    equal(evidence.sha(out / 'run_suite.py'), run['runner_sha256'], 'Archived runner bytes')
    need(qualification_gate_sha is not None, 'Explicit qualification gate pin required until frozen')
    equal(evidence.sha(out / 'qualification_gate.py'), run['qualification_gate_sha256'], 'Archived qualification gate bytes')
    equal(run['qualification_gate_sha256'], qualification_gate_sha, 'Explicit qualification gate pin')
    equal(run['production_image'], {'diagnostic_symbols_absent': True, 'diagnostic_trace_markers_absent': True}, 'Uninstrumented production image proof')
    equal(run['diagnostic_environment_absent'], True, 'Diagnostic environment absent')
    native_symbols = subprocess.check_output(['nm', '-gU', run['library']], text=True)
    need('ma_probe_' not in native_symbols and b'MA_PROBE_' not in Path(run['library']).read_bytes(), 'Diagnostic native code remains')
    equal(run['arms'], list(arms), 'Required measured arms')
    equal(run['warmups_per_arm'], 1, 'One warmup per arm')
    equal(run['timed_rounds'], rounds_expected, 'Balanced timed-round count')
    equal(run['environment']['MA_MEMORY_LIMIT'], '51539607552', '48 GiB native context budget')
    equal(run['environment']['POLARS_MAX_THREADS'], '20', 'Polars thread environment')
    equal(run['host']['cpu'], 'Apple M1 Ultra', 'Host CPU')
    equal((run['host']['cpu_cores'], run['host']['gpu_cores'], run['host']['memory_bytes']),
          (20, 64, 137438953472), 'Host cores and memory')
    equal(run['build'], {'MA_ENABLE_METAL': 'ON', 'CMAKE_BUILD_TYPE': 'RelWithDebInfo'}, 'Native build flags')
    if mode == 'paired':
        equal(run['baseline_library_sha256'], BASELINE_LIBRARY, 'Frozen before native image')
    commits = {'metal': source_commit, **({'before': BASELINE} if mode == 'paired' else {})}
    manifests = {arm: source_manifest(evidence, commit) for arm, commit in commits.items()}
    # The selected current checkout must retain the actual measured source bytes.
    for name, item in manifests['metal'][0].items():
        equal(evidence.sha(root / name), item['sha256'], 'Current candidate source bytes: ' + name)
    equal(evidence.sha(out / 'metal-contract.json'), CONTRACT_SHA256, 'Archived contract bytes')
    contracts = read(out / 'metal-contract.json')
    equal(set(contracts), {f'{q}-{tier}' for q, tier in ALL_CASES}, 'All ten independent contracts')
    fixtures = {}
    for tier in ('10m', '100m'):
        item = run['fixture_manifests'][tier]
        equal(item['file'], f'{tier}-manifest.json', 'Manifest filename')
        equal(item['sha256'], MANIFEST_SHA256[tier], 'Frozen canonical manifest digest')
        equal(evidence.sha(out / item['file']), item['sha256'], 'Archived fixture manifest bytes')
        fixtures[tier] = read(out / item['file'])
    qual = qualification_check(out / 'qualification', root, source_commit, library_sha, metallib_sha, run['started_at_utc'])
    equal(run['qualification'], qual, 'Runner and independent qualification checks agree')
    equality = merged_source_equality(evidence, out, source_commit)
    equal(run['merged_source_equality_sha256'], equality['sha256'], 'Runner source-equality receipt identity')
    all_cases = run['cases']
    equal([(c['query'], c['tier']) for c in all_cases], list(cases_expected[:len(all_cases)]), 'Serial case order')
    if completed_only:
        cases = [c for c in all_cases if c.get('exit_code') == 0 and c.get('result_sha256')]
        need(cases, 'No completed cases available')
    else:
        equal(len(all_cases), len(cases_expected), 'All required cases complete')
        cases = all_cases
    checked = case_ties = round_ties = 0
    case_wins, round_wins, metal_wins = Counter(), Counter(), Counter()
    records, previous_end = [], None
    for entry in cases:
        q, tier = entry['query'], entry['tier']
        label = f'{q}-{tier}'
        equal(entry.get('exit_code'), 0, f'{label}: successful child exit')
        log_path = (out / entry['log']).resolve(strict=True)
        need(log_path.is_relative_to(out), f'{label}: log escaped report')
        equal(evidence.sha(log_path), entry['log_sha256'], f'{label}: archived full execution log')
        need('MA_PROBE_' not in log_path.read_text(errors='replace'), f'{label}: native diagnostic tracing active')
        start, end = (datetime.fromisoformat(entry[key]) for key in ('started_at_utc', 'completed_at_utc'))
        need(end > start and (previous_end is None or start >= previous_end), f'{label}: sequential child processes')
        previous_end = end
        positive(entry['elapsed_seconds'], f'{label}: process elapsed time')
        need(abs((end-start).total_seconds()-entry['elapsed_seconds']) < 2, f'{label}: wall/monotonic duration agreement')
        argv = entry['argv']
        for flag, value in (('--mode', mode), ('--query', q), ('--library', run['library']),
                            ('--library-sha256', library_sha), ('--source-commit', source_commit),
                            ('--metal-contract-sha256', CONTRACT_SHA256), ('--seed', '20261107')):
            equal(argv.count(flag), 1, f'{label}: CLI {flag} occurrence')
            equal(argv[argv.index(flag)+1], value, f'{label}: CLI {flag} value')
        equal(argv[argv.index('-m')+1], 'bench.h2o_join_overhead', f'{label}: harness module')
        equal(Path(argv[argv.index('--metal-contract')+1]).name, 'metal-contract.json', f'{label}: CLI contract')
        if mode == 'paired':
            for flag, value in (('--baseline-root', run['baseline_root']), ('--baseline-library', run['baseline_library'])):
                equal(argv.count(flag), 1, f'{label}: CLI {flag} occurrence')
                equal(argv[argv.index(flag)+1], value, f'{label}: CLI {flag} value')
        else:
            need('--baseline-root' not in argv and '--baseline-library' not in argv, f'{label}: suite has one native context')
        equal(entry['result'], label+'.json', f'{label}: receipt filename')
        path = out / entry['result']
        need(not path.with_suffix('.partial').exists(), f'{label}: no incomplete receipt')
        equal(evidence.sha(path), entry['result_sha256'], f'{label}: receipt bytes')
        receipt = read(path)
        receipt_start, receipt_end = (datetime.fromisoformat(receipt[k]) for k in ('started_at_utc','completed_at_utc'))
        need(start <= receipt_start < receipt_end <= end, f'{label}: receipt within process wall times')
        equal((receipt['query'],receipt['tier'],receipt['mode']), (q,tier,mode), f'{label}: case identity')
        equal(receipt['arms'], list(arms), f'{label}: measured arms')
        equal(receipt['library_expected_sha256'], library_sha, f'{label}: expected native digest')
        source_check(receipt,run,evidence,manifests,commits,library_sha,metallib_sha,label)
        primary_relative = f'bench/results/{ORIGINAL_NAME}/{label}.json'
        primary_raw = evidence.blob(BASELINE,primary_relative)
        primary_sha = hashlib.sha256(primary_raw).hexdigest()
        equal(evidence.sha(root/primary_relative),primary_sha,f'{label}: preserved original receipt')
        equal(receipt['primary_sha256'],primary_sha,f'{label}: pinned original receipt')
        primary = json.loads(primary_raw)
        previous_relative = f'bench/results/{BASELINE_NAME}/{label}.json'
        previous_raw = evidence.blob(BASELINE,previous_relative)
        equal(receipt['baseline_receipt'], {'commit':BASELINE,'path':previous_relative,
              'sha256':hashlib.sha256(previous_raw).hexdigest()},f'{label}: pinned merged receipt')
        previous = json.loads(previous_raw)
        equal(receipt['peer_harness_sha256'],primary['harness_sha256'],f'{label}: original peer joins')
        equal(receipt['oracle_source_sha256'],primary['oracle_source_sha256'],f'{label}: original validator')
        equal(receipt['materializer_source_sha256'],MATERIALIZER_SHA256,f'{label}: unchanged shared materializer')
        equal(receipt['materializer_policy'],'Unchanged pinned peer adapter from merged c93d16a',f'{label}: peer policy')
        equal(receipt['metal_contract_sha256'],CONTRACT_SHA256,f'{label}: contract digest')
        equal(receipt['snapshot_contracts'],{arm:contracts[label] for arm in metal_arms},f'{label}: exact contracts for both optimized and merged paths')
        manifest = fixtures[tier]
        right_name,key,how = QUERIES[q]
        spec = manifest['queries'][q]
        equal((spec['right'],spec['key'],spec['how']),(right_name,key,how),f'{label}: fixture operation')
        equal((receipt['key'],receipt['how']),(key,how),f'{label}: measured operation')
        equal(receipt['input_rows'],10_000_000 if tier=='10m' else 100_000_000,f'{label}: canonical size')
        for field in ('input_rows','right_rows','output_rows','output_columns','null_right_rows','input_dtypes','upstream_commit','fixture_manifest_sha256'):
            equal(receipt[field],primary[field],f'{label}: original canonical {field}')
            equal(receipt[field],previous[field],f'{label}: merged canonical {field}')
        for field in ('output_rows','output_columns','null_right_rows'):
            equal(receipt[field],spec[field],f'{label}: manifest {field}')
        equal(receipt['fixture_manifest_sha256'],MANIFEST_SHA256[tier],f'{label}: selected fixture')
        for side,table in (('left','left'),('right',right_name)):
            info=receipt['inputs'][side]
            equal(info['sha256'],primary['inputs'][side]['sha256'],f'{label}: original {side} input hash')
            equal(info['sha256'],manifest['tables'][table]['feather_sha256'],f'{label}: manifest {side} input hash')
            equal(info['rows'],manifest['tables'][table]['rows'],f'{label}: {side} row count')
            if rehash_large:
                equal(evidence.sha(info['path']),info['sha256'],f'{label}: actual {side} fixture bytes')
        equal(receipt['reference_sha256'],previous['reference_sha256'],f'{label}: merged full reference digest')
        equal(receipt['reference_sha256'],primary['reference_sha256'],f'{label}: original full reference digest')
        equal(receipt['reference_origin'],'published-index',f'{label}: retained independent reference')
        if rehash_large:
            equal(evidence.sha(receipt['polars_reference']),receipt['reference_sha256'],f'{label}: actual reference bytes')
        for version in VERSIONS:
            equal(receipt[version],primary[version],f'{label}: pinned {version} version')
        for field in ('pyarrow_threads','polars_oracle_threads'):
            equal(receipt[field],20,f'{label}: {field}')
        if mode=='suite':
            equal(receipt['duckdb_threads'],20,f'{label}: DuckDB thread count')
            need(receipt['duckdb_plan'].count('PANDAS_SCAN')>=2,f'{label}: two pandas scans')
            for arm in ('duckdb','pyarrow'):
                equal(receipt['timing'][arm],primary['timing'][arm],f'{label}: unchanged peer timing boundary')
        else:
            equal(receipt['timing']['before'],previous['timing']['metal'],f'{label}: merged Metal timing boundary')
        equal(receipt['timing']['metal'],'Public join_unique from complete pandas inputs through an eager pandas result, including every per-call input snapshot, native operation and output construction',f'{label}: candidate timing boundary')
        equal(receipt['memory_limit_setting'],'51539607552',f'{label}: native memory limit')
        equal(receipt['allocator_observation'], 'Cache state before record() (which collects garbage) and after its result is released; both observations outside the unchanged eager-call timer', f'{label}: allocator observation boundary')
        for field in ('dtype_policy','validation'):
            equal(receipt[field],primary[field],f'{label}: unchanged {field}')
        for field,elapsed in receipt['setup'].items():
            if field.endswith('_ms'):
                positive(elapsed,f'{label}: setup {field}',zero=True)
        schema=output_schema(primary)
        equal(receipt['expected_output_representation'],schema,f'{label}: independently derived output schema')
        _,imports,dispatches,packing=snapshot_contract(primary,contracts[label])
        equal(tuple(imports[n] for n in ('unregistered_imports','imported_bytes')),IMPORTS[label],f'{label}: independent snapshot totals')
        equal(contracts[label]['residency'],imports,f'{label}: independent import contract')
        counters={'gpu_operations':1,'gpu_dispatches':dispatches,'gpu_command_buffers':3}
        equal(contracts[label]['counters'],counters,f'{label}: independent GPU contract')
        equal(receipt['seed'],20261107,f'{label}: schedule seed')
        orders=[list(order) for order in itertools.permutations(arms)] if mode=='suite' else [list(order) for order in itertools.permutations(arms) for _ in range(4)]
        random.Random(20261107).shuffle(orders)
        equal(receipt['schedule_orders'],orders,f'{label}: independently generated schedule')
        equal(receipt['schedule_balance'],{'per_arm_per_position':balance,'per_ordered_within_round_adjacent_pair':balance},f'{label}: schedule balance metadata')
        equal((receipt['warmup_calls_per_arm'],receipt['timed_calls_per_arm']),(1,rounds_expected),f'{label}: repeat counts')
        equal((receipt['expected_full_validations'],receipt['completed_full_validations']),(samples_expected,samples_expected),f'{label}: output validation counts')
        rounds=receipt['rounds']
        equal([row['order'] for row in rounds],orders,f'{label}: executed schedule')
        for row in rounds:
            equal(list(row['arms']),row['order'],f'{label}: actual sample insertion order')
        for arm in arms:
            for position in range(len(arms)):
                equal(sum(row['order'][position]==arm for row in rounds),balance,f'{label}: arm-position balance')
        for pair in itertools.permutations(arms,2):
            equal(sum(tuple(row['order'][i:i+2])==pair for row in rounds for i in range(len(arms)-1)),balance,f'{label}: ordered-pair balance')
        measured_total=0
        owned_ranges={arm:[] for arm in metal_arms}
        for sample in [receipt['warmups'],*(row['arms'] for row in rounds)]:
            equal(set(sample),set(arms),f'{label}: all arms sampled')
            for arm,item in sample.items():
                positive(item['ms'],f'{label}: {arm} elapsed time')
                positive(item['validation_ms'],f'{label}: {arm} validation time',zero=True)
                measured_total+=item['ms']+item['validation_ms']
                validation=item['validation']
                equal(validation['exact'],True,f'{label}: {arm} exact result')
                equal(validation['matches'],'polars-index-reference-and-complete-source-payloads',f'{label}: {arm} full independent oracle')
                for field,expected in (('rows',receipt['output_rows']),('columns_checked',len(receipt['output_columns'])),('null_right_rows',receipt['null_right_rows'])):
                    equal(validation[field],expected,f'{label}: {arm} {field}')
                for field,expected in schema.items():
                    equal(validation[field],expected,f'{label}: {arm} strict {field}')
                checked+=1
                if arm in metal_arms:
                    for field,expected in imports.items():
                        equal(item['residency'][field],expected,f'{label}: {arm} snapshot {field}')
                    for field in ('hits','native_hit_bytes','registered'):
                        equal(item['residency'][field],0,f'{label}: {arm} fresh snapshots {field}')
                    equal(item['residency']['misses'],imports['unregistered_imports'],f'{label}: {arm} snapshot misses')
                    for field,expected in counters.items():
                        equal(item['counters'][field],expected,f'{label}: {arm} GPU {field}')
                    for field in ('native_allocations', 'cached_reuses'):
                        value = item['counters'][field]
                        need(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                             f'{label}: {arm} nonnegative native counter {field}')
                    positive(item['counters']['gpu_time_ns'],f'{label}: {arm} positive GPU time')
                    positive(item['counters']['host_wait_ns'],f'{label}: {arm} host wait',zero=True)
                    for stage in ('cache_before_record', 'cache_after_record'):
                        cache = item[stage]
                        for field, value in cache.items():
                            need(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                                 f'{label}: {arm} {stage}.{field} unsigned')
                        equal(cache['limit_bytes'], 51539607552, f'{label}: {arm} {stage} budget')
                        need(cache['total_bytes'] <= cache['peak_bytes'] <= cache['limit_bytes'], f'{label}: {arm} {stage} budget respected')
                        need(cache['cached_bytes'] <= cache['cache_limit_bytes'] <= cache['limit_bytes'], f'{label}: {arm} {stage} cache bound')
                        equal(cache['total_bytes'], sum(cache[field] for field in ('owned_bytes', 'borrowed_bytes', 'reserved_bytes', 'cached_bytes', 'external_bytes')),
                              f'{label}: {arm} {stage} complete accounting')
                        need(51539607552 // 4 <= cache['cache_limit_bytes'] <= 51539607552 // 2,
                             f'{label}: {arm} default cache remains within adaptive bounds')
                    memory=item['native_memory_with_result']
                    need(memory['peak_bytes']>=memory['total_bytes']>=memory['owned_bytes']>=0,f'{label}: {arm} native memory ordering')
                    equal(memory['total_bytes'],memory['owned_bytes']+memory['cached_bytes'],f'{label}: {arm} owned/cached accounting')
                    if how=='inner':
                        positive(memory['owned_bytes'],f'{label}: writable result retains native-owned storage')
                    owned_ranges[arm].append(memory['owned_bytes'])
                else:
                    material=item['materialization']
                    equal(material['route'],'aligned-categorical-code-arrow' if arm=='pyarrow' else 'aligned-categorical-code-pandas',f'{label}: {arm} peer route')
                    for stage in STAGES[arm]:
                        positive(material[stage],f'{label}: {arm} {stage}',zero=True)
                    need(sum(material[stage] for stage in STAGES[arm])<=item['ms']+0.01,f'{label}: {arm} stage timing bound')
        need(measured_total<entry['elapsed_seconds']*1000,f'{label}: sampled work within process wall time')
        native_stats = {arm: {field: {'median': median(row['arms'][arm]['counters'][field] for row in rounds),
                             'min': min(row['arms'][arm]['counters'][field] for row in rounds),
                             'max': max(row['arms'][arm]['counters'][field] for row in rounds)}
                             for field in ('native_allocations', 'cached_reuses', 'gpu_time_ns', 'host_wait_ns')}
                        for arm in metal_arms}
        stats={arm:{'median':median(row['arms'][arm]['ms'] for row in rounds),'min':min(row['arms'][arm]['ms'] for row in rounds),'max':max(row['arms'][arm]['ms'] for row in rounds)} for arm in arms}
        medians={arm:values['median'] for arm,values in stats.items()}
        equal(medians,receipt['median_ms'],f'{label}: recomputed medians')
        equal(medians,entry['median_ms'],f'{label}: runner medians')
        equal({arm:{k:stats[arm][k] for k in ('min','max')} for arm in arms},receipt['range_ms'],f'{label}: recomputed ranges')
        stage_medians={}
        if mode=='suite':
            stage_medians={arm:{stage:median(row['arms'][arm]['materialization'][stage] for row in rounds) for stage in STAGES[arm]} for arm in ('duckdb','pyarrow')}
            equal(stage_medians,receipt['median_materialization_ms'],f'{label}: recomputed peer stage medians')
        best=winners(medians)
        case_wins.update(best)
        case_ties+=len(best)>1
        local_wins,local_ties=Counter(),0
        for row in rounds:
            fastest=winners({arm:row['arms'][arm]['ms'] for arm in arms})
            if len(fastest)==1:
                round_wins.update(fastest); local_wins.update(fastest)
            else:
                round_ties+=1; local_ties+=1
        comparisons={}
        for peer in arms:
            if peer=='metal':
                continue
            ratios=[row['arms'][peer]['ms']/row['arms']['metal']['ms'] for row in rounds]
            wins=sum(row['arms']['metal']['ms']<row['arms'][peer]['ms'] for row in rounds)
            metal_wins[peer]+=wins
            comparison={'wins':wins,'median_peer_over_metal_ratio':median(ratios),'min_peer_over_metal_ratio':min(ratios),'max_peer_over_metal_ratio':max(ratios)}
            equal(receipt['metal_paired_comparison'][peer],comparison,f'{label}: recomputed pairwise comparison')
            comparisons[peer]={**comparison,'ratio_of_medians':medians[peer]/medians['metal'],
                               'ties':sum(row['arms'][peer]['ms']==row['arms']['metal']['ms'] for row in rounds)}
        records.append({'case':label,'stats_ms':stats,'median_materialization_ms':stage_medians,
                        'native_counter_stats':native_stats,
                        'cache_after_record':{arm:{field:{'min':min(row['arms'][arm]['cache_after_record'][field] for row in rounds),
                                                            'max':max(row['arms'][arm]['cache_after_record'][field] for row in rounds)}
                                                       for field in ('cache_limit_bytes','cached_bytes','owned_bytes','peak_bytes')}
                                              for arm in metal_arms},
                        'case_winners':best,'sole_fastest_rounds':{a:local_wins[a] for a in arms},
                        'tied_rounds':local_ties,'metal_paired_comparison':comparisons,
                        'native_owned_bytes_with_result':{arm:{'min':min(values),'max':max(values)} for arm,values in owned_ranges.items()},
                        'metal_imports':imports,'metal_gpu_dispatches':dispatches,'rhs_packing_selected':packing,
                        'validated_outputs':samples_expected})
    equal(checked,len(cases)*samples_expected,'Complete checked-output total')
    equal(sum(round_wins.values())+round_ties,len(cases)*rounds_expected,'Complete checked-round total')
    return {'audit_passed':True,'audit_scope':'completed cases only' if completed_only else ('complete ten-case suite' if mode=='suite' and cases_expected == ALL_CASES else f'complete selected {len(cases_expected)}-case {mode} comparison'),
            'audited_at_utc':datetime.now(timezone.utc).isoformat(),'report_directory':str(out),'mode':mode,
            'baseline_commit':BASELINE,'measured_commit':source_commit,
            'source_role':'merged-main-rerun','merged_main_commit':source_commit,
            'merged_source_equality':equality,'merged_source_equality_sha256':equality['sha256'],
            'candidate_source_sha256':manifests['metal'][1],'library_sha256':library_sha,'metallib_sha256':metallib_sha,
            'materializer_source_sha256':MATERIALIZER_SHA256,'metal_contract_sha256':CONTRACT_SHA256,
            'cases':len(cases),'validated_outputs':checked,'paired_rounds':len(cases)*rounds_expected,
            'case_wins_including_ties':{a:case_wins[a] for a in arms},'tied_case_medians':case_ties,
            'sole_fastest_rounds':{a:round_wins[a] for a in arms},'tied_rounds':round_ties,
            'metal_pairwise_wins':{a:metal_wins[a] for a in arms if a!='metal'},
            'qualification':qual,'hashes_read':len(evidence.digests),
            'native_binding_evidence':'All recorded dladdr paths match selected images; candidate writable API entries required',
            'large_files':'bytes rehashed once per distinct path' if rehash_large else 'pinned input/reference hash chains compared; large bytes not reread',
            'results':records}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run without -O/-OO so audit assertions remain enabled')
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--mode',choices=tuple(ARMS),default='suite')
    parser.add_argument('--report-dir',type=Path)
    parser.add_argument('--source-commit',choices=(PINNED_SOURCE_COMMIT,),default=PINNED_SOURCE_COMMIT)
    parser.add_argument('--library-sha256',default=PINNED_LIBRARY_SHA256)
    parser.add_argument('--metallib-sha256',default=PINNED_METALLIB_SHA256)
    parser.add_argument('--runner-sha256',default=PINNED_RUNNER_SHA256)
    parser.add_argument('--qualification-gate-sha256',default=PINNED_QUALIFICATION_GATE_SHA256)
    parser.add_argument('--rehash-large',action='store_true',help='Also stream large input/reference bytes; use only after timings')
    args=parser.parse_args()
    if any(value is None for value in (args.source_commit,args.library_sha256,args.metallib_sha256,args.runner_sha256,args.qualification_gate_sha256)):
        parser.error('Explicit candidate source, library, metallib, runner and qualification-gate pins are required until frozen')
    for digest in (args.library_sha256,args.metallib_sha256,args.runner_sha256,args.qualification_gate_sha256):
        if digest is not None and (len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
            parser.error('Expected a complete lowercase SHA-256 pin')
    root=args.root.resolve(strict=True)
    out=(args.report_dir or root/'bench/results'/NAME).resolve(strict=True)
    equal(read(out/'run.json')['mode'],args.mode,'Selected mode matches run')
    print(json.dumps(audit(root,out,args.source_commit,args.library_sha256,args.metallib_sha256,args.runner_sha256,
                           args.rehash_large,False,None,
                           args.qualification_gate_sha256),indent=2))


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,FileNotFoundError,TypeError,subprocess.CalledProcessError) as error:
        print(json.dumps({'audit_passed':False,'error':str(error)}),file=sys.stderr)
        raise SystemExit(1) from error
