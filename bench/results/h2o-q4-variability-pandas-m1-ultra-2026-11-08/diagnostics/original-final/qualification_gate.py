"""Read-only, standard-library qualification gate for the production run."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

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
