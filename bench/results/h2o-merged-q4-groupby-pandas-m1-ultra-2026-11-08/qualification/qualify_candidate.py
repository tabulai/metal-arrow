"""Fresh CPU/Metal qualification of a committed candidate; run only when scheduled.

No prior test logs are inherited. --describe-plan performs no builds or tests.
The same archived script is the subprocess worker for Python unittest suites.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

BASE = Path('/Users/tunguz/Programming/metal-arrow/.build')
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'include', 'src', 'python', 'tests', 'bench', 'third_party')
PREVIOUS = BASE / 'h2o-j5-allocation-merged-native/libmetalarrow.dylib'
PREVIOUS_SHA = '8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa'
OLD = BASE / 'h2o-merged-join-native/libmetalarrow.dylib'
OLD_SHA = '635748fee55fc3f84698ecd89f28952d8a400cd385ec59a859533c275dd50e12'
REMOVED_ENV = ('PYTHONOPTIMIZE', 'PYTHONHOME', 'MA_PROBE_BATCH_TRACE', 'MA_PROBE_OUTPUT_PREFAULT',
               'MA_TEST_POISON_UNWRITTEN', 'MA_POISON_FREED', 'MA_PANDAS_R4_PILOT',
               'MTL_SHADER_VALIDATION', 'MTL_SHADER_VALIDATION_REPORT_TO_STDERR', 'MTL_DEBUG_LAYER',
               'MA_LIBRARY', 'MA_S1_LIBRARY', 'MA_S1_ARROW_STORAGE', 'MA_S1_POISON', 'PYTHONPATH',
               'DYLD_INSERT_LIBRARIES', 'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH',
               'CTEST_PARALLEL_LEVEL', 'CTEST_TEST_LOAD')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root).decode().strip()


def source_snapshot(root, commit):
    require(git(root, 'rev-parse', 'HEAD') == commit, 'Candidate HEAD changed')
    changes = git(root, 'status', '--porcelain', '--untracked-files=all', '--',
                  *SOURCE_PATHS, ':(exclude)bench/results')
    require(not changes, 'Candidate source must be clean and committed: ' + changes)
    names = git(root, 'ls-tree', '-r', '--name-only', commit, '--', *SOURCE_PATHS).splitlines()
    files = {name: sha(root / name) for name in names if not name.startswith('bench/results/')}
    digest = hashlib.sha256()
    for name, value in sorted(files.items()):
        digest.update(name.encode() + b'\0' + bytes.fromhex(value))
    return {'source_commit': commit, 'source_file_count': len(files),
            'source_sha256': digest.hexdigest(), 'files': files}


def worker(args):
    require(not sys.flags.optimize, 'Qualification requires assertions enabled')
    root, library = args.root.resolve(strict=True), args.library.resolve(strict=True)
    require(sha(library) == args.library_sha256, 'Worker image hash mismatch')
    require(Path.cwd().resolve() == root, 'Worker cwd does not match candidate')
    require(git(root, 'rev-parse', 'HEAD') == args.commit, 'Worker candidate HEAD mismatch')
    sys.path[:0] = [str(root), str(root / 'python'), str(root / 'tests/s1')]
    import metal_arrow as ma
    from bench.h2o_group_sum_replay import loaded_library
    require(Path(ma.__file__).resolve().parent == root / 'python/metal_arrow', 'Wrong Python package')
    context = ma.get_context()
    is_metal = args.kind == 'metal'
    writable = hasattr(context.lib, 'ma_chunked_inner_gather_i32_writable')
    require(context.metal == is_metal, 'Positive storage-kind qualification failed')
    require(Path(context.lib._name).resolve() == library, 'Python bound wrong native image')
    require(writable == (args.writable == 'yes'), 'Unexpected writable ABI capability')
    bindings = {'ma_context_create': str(loaded_library(context.lib.ma_context_create))}
    if writable:
        bindings['ma_chunked_inner_gather_i32_writable'] = str(
            loaded_library(context.lib.ma_chunked_inner_gather_i32_writable))
    require(all(Path(path).resolve() == library for path in bindings.values()), 'Symbol belongs to wrong image')
    for name in ('ma_probe_set_copy_lanes', 'ma_probe_set_output_prefault', 'ma_probe_set_residency'):
        require(not hasattr(context.lib, name), 'Experimental probe leaked into qualification image')
    capability = {'context_is_metal': context.metal, 'writable_abi': writable,
                  'library_sha256': args.library_sha256, 'library': str(library),
                  'python_package': str(Path(ma.__file__).resolve()), 'bindings': bindings}
    print('QUALIFICATION_CAPABILITY ' + json.dumps(capability, sort_keys=True), flush=True)
    print('Positive ' + ('Metal' if is_metal else 'CPU') + ' context' + (' and writable' if writable else '')
          + '; writable ABI=' + str(writable)
          + '; pinned image=' + str(library), flush=True)
    if args.discover:
        suite = unittest.defaultTestLoader.discover(args.discover)
    else:
        suite = unittest.defaultTestLoader.loadTestsFromNames(args.module)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    counts = {'tests_run': result.testsRun, 'tests_skipped': len(result.skipped),
              'tests_failed': len(result.failures), 'tests_errors': len(result.errors),
              'expected_failures': len(result.expectedFailures),
              'unexpected_successes': len(result.unexpectedSuccesses)}
    counts['tests_passed'] = (counts['tests_run'] - counts['tests_skipped'] - counts['tests_failed']
                              - counts['tests_errors'] - counts['expected_failures'] - counts['unexpected_successes'])
    print('QUALIFICATION_COUNTS ' + json.dumps(counts, sort_keys=True), flush=True)
    require(result.wasSuccessful() and not counts['expected_failures'] and not counts['unexpected_successes'],
            'Suite had failures, errors, expected failures or unexpected successes')
    require(counts['tests_run'] > 0 and counts['tests_passed'] > 0, 'Empty/all-skipped suite')
    require(sha(library) == args.library_sha256, 'Worker image changed during suite')


def successful_counts(log):
    match = re.findall(r'^QUALIFICATION_COUNTS (.+)$', log, re.M)
    require(len(match) == 1, 'Missing/duplicate machine-readable unittest counts')
    counts = json.loads(match[0])
    summary = re.findall(r'^Ran (\d+) tests? in [\d.]+s$', log, re.M)
    require(summary == [str(counts['tests_run'])], 'Normal unittest summary differs from count receipt')
    require(re.search(r'^OK(?: \([^\n]*\))?$', log, re.M), 'Missing successful unittest summary')
    skipped = re.findall(r'^OK \(skipped=(\d+)\)$', log, re.M)
    require((int(skipped[0]) if skipped else 0) == counts['tests_skipped'], 'Unittest skip count mismatch')
    require(not counts['tests_failed'] and not counts['tests_errors'], 'Unittest failure count nonzero')
    require(counts['tests_run'] == counts['tests_passed'] + counts['tests_skipped'], 'Unittest count mismatch')
    return counts


def main(args):
    plan = [
        ('ctest-metal', 'all configured CTest tests'),
        ('ctest-cpu', 'all configured CTest tests'),
        ('s1-metal', 'unittest discovery: tests/s1'),
        ('s1-cpu', 'unittest discovery: tests/s1'),
        ('pandas-metal', 'unittest discovery: tests/pandas'),
        ('polars-metal', 'unittest discovery: tests/polars'),
        ('previous-native-compat', 'unittest: test_join_unique test_join_writable'),
        ('pre-writable-compat', 'unittest: test_join_unique'),
    ]
    if args.describe_plan:
        print(json.dumps({'checks': [{'id': name, 'scope': scope} for name, scope in plan],
                          'build_type': 'RelWithDebInfo', 'fresh_builds': ['Metal ON', 'Metal OFF'],
                          'previous_native': {'path': str(PREVIOUS), 'sha256': PREVIOUS_SHA},
                          'pre_writable_native': {'path': str(OLD), 'sha256': OLD_SHA}}, indent=2))
        return
    require(not sys.flags.optimize, 'Qualification runner requires assertions enabled')
    require(args.commit and args.out and args.metal_build and args.cpu_build,
            'Specify --commit, --out, --metal-build and --cpu-build')
    root = args.root.resolve(strict=True)
    commit = git(root, 'rev-parse', args.commit + '^{commit}')
    require(commit == args.commit, 'Pin a full source commit')
    out, metal_build, cpu_build = (path.resolve() for path in (args.out, args.metal_build, args.cpu_build))
    require(len({out, metal_build, cpu_build}) == 3, 'Qualification/build directories must differ')
    for path in (out, metal_build, cpu_build):
        require(not path.exists(), 'Use a fresh directory: ' + str(path))
    require(sha(PREVIOUS) == PREVIOUS_SHA and sha(OLD) == OLD_SHA, 'Compatibility image pin mismatch')
    initial = source_snapshot(root, commit)
    out.mkdir(parents=True)
    (out / 'cpu').mkdir()
    archived_script = out / Path(__file__).name
    shutil.copy2(__file__, archived_script)
    write_json(out / 'source-snapshot.json', initial)
    report = {'schema_version': 1, 'source_commit': commit, 'started_at_utc': utc(),
              'runner_sha256': sha(archived_script), 'source_sha256': initial['source_sha256'],
              'checks': [], 'build_commands': []}
    clean_env = dict(os.environ)
    removed = {name: clean_env.pop(name, None) for name in REMOVED_ENV}
    removed = sorted(name for name, value in removed.items() if value is not None)

    def save():
        write_json(out / 'checks.json', report)

    def run(label, argv, overrides, library=None, scope=None):
        require(source_snapshot(root, commit) == initial, 'Candidate source changed during qualification')
        if library:
            library, expected_sha = library
            require(sha(library) == expected_sha, 'Native image changed before check')
        relative = ('cpu/' if label.endswith('-cpu') or label.startswith('cpu-') else '') + label + '.log'
        log = out / relative
        env = dict(clean_env, **overrides)
        record = {'id': label, 'argv': [str(value) for value in argv], 'cwd': str(root),
                  'environment': overrides, 'environment_removed': removed, 'source_commit': commit,
                  'started_at_utc': utc(), 'log': relative}
        if library:
            record.update(library=str(library), library_sha256=expected_sha, scope=scope)
        print('START', label, record['started_at_utc'], flush=True)
        with log.open('x') as stream:
            result = subprocess.run(record['argv'], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
        record.update(completed_at_utc=utc(), exit_code=result.returncode, log_sha256=sha(log))
        print('DONE', label, result.returncode, record['completed_at_utc'], flush=True)
        if result.returncode:
            report['failed_step'] = record
            save()
            print(log.read_text()[-8000:], flush=True)
            raise RuntimeError('Qualification step failed: ' + label)
        if library:
            require(sha(library) == expected_sha, 'Native image changed during check')
        else:
            report['build_commands'].append(record)
            save()
        return record, log.read_text()

    identities = {}
    libraries = {}
    for kind, build in (('metal', metal_build), ('cpu', cpu_build)):
        enabled = 'ON' if kind == 'metal' else 'OFF'
        run(kind + '-configure', ['cmake', '-S', root, '-B', build,
                                 '-DMA_ENABLE_METAL=' + enabled, '-DCMAKE_BUILD_TYPE=RelWithDebInfo'], {})
        run(kind + '-build', ['cmake', '--build', build, '-j', '8'], {})
        cache = (build / 'CMakeCache.txt').read_text()
        require('MA_ENABLE_METAL:BOOL=' + enabled in cache, 'CMake Metal option mismatch')
        require('CMAKE_BUILD_TYPE:STRING=RelWithDebInfo' in cache, 'CMake build type mismatch')
        library = build / 'libmetalarrow.dylib'
        symbols = subprocess.check_output(['nm', '-gU', str(library)], text=True)
        require(not re.search(r'\b_ma_probe_', symbols), 'Probe symbols leaked into fresh image')
        identity = {'source_commit': commit, 'MA_ENABLE_METAL': enabled, 'CMAKE_BUILD_TYPE': 'RelWithDebInfo',
                    'library_sha256': sha(library), 'native_source_tree': git(root, 'rev-parse', commit + ':src'),
                    'header_source_tree': git(root, 'rev-parse', commit + ':include'),
                    'third_party_source_tree': git(root, 'rev-parse', commit + ':third_party')}
        if kind == 'metal':
            identity['metallib_sha256'] = sha(build / 'kernels/metal_arrow.metallib')
        identities[kind], libraries[kind] = identity, (library, identity['library_sha256'])
        write_json(out / ('build-source.json' if kind == 'metal' else 'cpu/build-source.json'), identity)

    def environment(kind, library):
        values = {'PYTHONPATH': os.pathsep.join(map(str, (root, root / 'python', root / 'tests/s1'))),
                  'MA_LIBRARY': str(library), 'MA_S1_LIBRARY': str(library), 'MA_S1_ARROW_STORAGE': kind,
                  'MA_S1_POISON': '1', 'MA_MEMORY_LIMIT': '51539607552', 'POLARS_MAX_THREADS': '20'}
        if kind == 'metal':
            values['MTL_DEBUG_LAYER'] = '1'
        return values

    for kind, build in (('metal', metal_build), ('cpu', cpu_build)):
        label = 'ctest-' + kind
        junit = out / ('ctest-metal.xml' if kind == 'metal' else 'cpu/ctest-cpu.xml')
        record, log = run(label, ['ctest', '--test-dir', build, '--output-on-failure', '-j', '1',
                                  '--output-junit', junit], environment(kind, libraries[kind][0]),
                          libraries[kind], 'all configured CTest tests')
        tests = ET.parse(junit).getroot().findall('.//testcase')
        skipped = sum(test.find('skipped') is not None for test in tests)
        failed = sum(test.find('failure') is not None for test in tests)
        errors = sum(test.find('error') is not None for test in tests)
        record.update(tests_run=len(tests), tests_skipped=skipped, tests_failed=failed,
                      tests_errors=errors, tests_passed=len(tests) - skipped - failed - errors,
                      junit=str(junit.relative_to(out)), junit_sha256=sha(junit))
        require(len(tests) > 0 and record['tests_passed'] > 0 and not failed and not errors,
                'CTest had no passes or a failure')
        require('100% tests passed, 0 tests failed out of ' + str(len(tests)) in log,
                'CTest summary differs from JUnit')
        report['checks'].append(record)
        save()

    specifications = [
        ('s1-metal', 'metal', libraries['metal'], 'tests/s1', [], True),
        ('s1-cpu', 'cpu', libraries['cpu'], 'tests/s1', [], True),
        ('pandas-metal', 'metal', libraries['metal'], 'tests/pandas', [], True),
        ('polars-metal', 'metal', libraries['metal'], 'tests/polars', [], True),
        ('previous-native-compat', 'metal', (PREVIOUS, PREVIOUS_SHA), None,
         ['test_join_unique', 'test_join_writable'], True),
        ('pre-writable-compat', 'metal', (OLD, OLD_SHA), None, ['test_join_unique'], False),
    ]
    for label, kind, library, discovery, modules, writable in specifications:
        argv = [args.python, '-B', archived_script, '--unittest-worker', '--root', root, '--commit', commit,
                '--library', library[0], '--library-sha256', library[1], '--kind', kind,
                '--writable', 'yes' if writable else 'no']
        if discovery:
            argv += ['--discover', discovery]
        for module in modules:
            argv += ['--module', module]
        record, log = run(label, argv, environment(kind, library[0]), library, dict(plan)[label])
        record.update(successful_counts(log))
        proofs = re.findall(r'^QUALIFICATION_CAPABILITY (.+)$', log, re.M)
        require(len(proofs) == 1, 'Missing/duplicate positive capability proof')
        record['capability'] = json.loads(proofs[0])
        if label == 's1-metal':
            report['metal_capability'] = {name: record['capability'][name] for name in
                                          ('context_is_metal', 'writable_abi', 'library_sha256')}
        elif label == 's1-cpu':
            report['cpu_capability'] = record['capability']
        report['checks'].append(record)
        save()
    require(source_snapshot(root, commit) == initial, 'Candidate source changed during qualification')
    for kind, (library, expected) in libraries.items():
        require(sha(library) == expected, 'Final library hash changed: ' + kind)
    require(sha(archived_script) == report['runner_sha256'], 'Archived runner changed')
    require(sha(metal_build / 'kernels/metal_arrow.metallib') == identities['metal']['metallib_sha256'],
            'Final shader hash changed')
    report['completed_at_utc'] = utc()
    report['passed'] = True
    save()
    print('QUALIFICATION_PASSED ' + json.dumps({'source_commit': commit, 'checks': len(report['checks']),
                                               'checks_sha256': sha(out / 'checks.json')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe-plan', action='store_true')
    parser.add_argument('--root', type=Path, default=BASE / 'h2o-main')
    parser.add_argument('--commit')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--metal-build', type=Path)
    parser.add_argument('--cpu-build', type=Path)
    parser.add_argument('--python', type=Path, default=BASE / 'h2o-import-venv/bin/python')
    parser.add_argument('--unittest-worker', dest='worker', action='store_true')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--library-sha256')
    parser.add_argument('--kind', choices=('cpu', 'metal'))
    parser.add_argument('--writable', choices=('yes', 'no'))
    parser.add_argument('--discover')
    parser.add_argument('--module', action='append', default=[])
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        main(options)
