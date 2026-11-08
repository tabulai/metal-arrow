"""Fresh M4 current/baseline builds and host-specific qualification; no timing."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

BASE = Path('/Users/tunguz/Programming/metal-arrow/.build')
ROOT = BASE / 'h2o-m4-main-2026-11-08'
BASELINE = BASE / 'h2o-m4-baseline-2026-11-08'
VENV = BASE / 'h2o-m4-venv-2026-11-08'
BUILD = BASE / 'h2o-m4-native-2026-11-08/build-metal'
BASE_BUILD = BASE / 'h2o-m4-baseline-native-2026-11-08'
OUT = BASE / 'h2o-m4-native-2026-11-08/qualification'
COMMIT = '2b931173d73b14ff437ff680ba8146436f4524f3'
BASE_COMMIT = '540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89'
QUALIFIER = ROOT / 'bench/results/h2o-merged-q4-groupby-pandas-m1-ultra-2026-11-08/qualification/qualify_candidate.py'
PROTECTED = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'include', 'src', 'python', 'tests', 'bench', 'third_party')


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def capture(argv, cwd=None, env=None):
    return subprocess.check_output([str(x) for x in argv], cwd=cwd, env=env, text=True).strip()


def git(root, *args):
    return capture(['git', '-C', root, *args])


def source(root, commit):
    need(git(root, 'rev-parse', 'HEAD') == commit, 'Wrong source HEAD: ' + str(root))
    status = git(root, 'status', '--porcelain', '--untracked-files=all', '--', '.', ':(exclude)bench/results')
    need(not status, 'Source changed: ' + status)
    files = {}
    for line in git(root, 'ls-tree', '-r', commit, '--', *PROTECTED).splitlines():
        meta, name = line.split('\t', 1)
        if name.startswith('bench/results/'):
            continue
        mode, kind, blob = meta.split()
        need(kind == 'blob', 'Non-blob source entry')
        digest = sha(root / name)
        raw = subprocess.check_output(['git', '-C', str(root), 'show', commit + ':' + name])
        need(digest == hashlib.sha256(raw).hexdigest(), 'Source blob differs: ' + name)
        files[name] = {'mode': mode, 'blob': blob, 'sha256': digest}
    return {'source_commit': commit, 'source_status': status, 'files': files, 'file_count': len(files)}


def main():
    need(not sys.flags.optimize, 'Assertions must remain enabled')
    need(capture(['sysctl', '-n', 'machdep.cpu.brand_string']) == 'Apple M4 Max', 'Wrong host')
    for path in (BUILD, BASE_BUILD, OUT):
        need(not path.exists(), 'Use fresh build/output directories: ' + str(path))
    current_source, baseline_source = source(ROOT, COMMIT), source(BASELINE, BASE_COMMIT)
    clean_env = dict(os.environ)
    removed = []
    for name in list(clean_env):
        if (name.startswith(('MA_', 'MTL_', 'DYLD_')) or name in
                ('PYTHONOPTIMIZE', 'PYTHONHOME', 'PYTHONPATH', 'CTEST_PARALLEL_LEVEL', 'CTEST_TEST_LOAD')):
            removed.append(name)
            clean_env.pop(name)
    clean_env['PATH'] = str(VENV / 'bin') + ':/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin'
    OUT.mkdir(parents=True)
    shutil.copyfile(__file__, OUT / 'qualify_m4.py')
    shutil.copyfile(QUALIFIER, OUT / 'unittest_worker.py')
    for name, data in (('source-start.json', current_source), ('baseline-source-start.json', baseline_source)):
        (OUT / name).write_text(json.dumps(data, indent=2) + '\n')
    report = {'source_commit': COMMIT, 'baseline_commit': BASE_COMMIT, 'fresh_build': True,
              'passed': False, 'started_at_utc': utc(), 'checks': [], 'build_commands': [],
              'runner_sha256': sha(OUT / 'qualify_m4.py'), 'unittest_worker_sha256': sha(OUT / 'unittest_worker.py'),
              'environment_removed': sorted(removed), 'build_environment': {'PATH': clean_env['PATH']},
              'source_snapshot_sha256': sha(OUT / 'source-start.json'),
              'baseline_source_snapshot_sha256': sha(OUT / 'baseline-source-start.json'),
              'host': {'cpu': capture(['sysctl', '-n', 'machdep.cpu.brand_string']),
                       'cpu_cores': int(capture(['sysctl', '-n', 'hw.ncpu'])),
                       'memory_bytes': int(capture(['sysctl', '-n', 'hw.memsize'])),
                       'os': capture(['sw_vers']), 'uname': capture(['uname', '-a'])},
              'toolchain': {'cmake': capture([VENV / 'bin/cmake', '--version']),
                            'clang': capture(['xcrun', 'clang++', '--version']),
                            'metal': capture(['xcrun', '-sdk', 'macosx', 'metal', '--version']),
                            'metallib_path': capture(['xcrun', '-sdk', 'macosx', '-find', 'metallib']),
                            'sdk': capture(['xcrun', '-sdk', 'macosx', '--show-sdk-version']),
                            'developer_path': capture(['xcode-select', '-p'])}}
    versions = capture([VENV / 'bin/python', '-B', '-c',
        'import json,platform,numpy,pandas,pyarrow,duckdb,polars;print(json.dumps(dict(python=platform.python_version(),numpy=numpy.__version__,pandas=pandas.__version__,pyarrow=pyarrow.__version__,duckdb=duckdb.__version__,polars=polars.__version__)))'], env=clean_env)
    report['package_versions'] = json.loads(versions)

    def save():
        temporary = OUT / 'checks.partial'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(OUT / 'checks.json')

    def run(label, argv, root, overrides=None, check=False):
        argv = [str(x) for x in argv]
        overrides = overrides or {}
        record = {'id': label, 'argv': argv, 'cwd': str(root), 'environment': overrides,
                  'source_commit': COMMIT if root == ROOT else BASE_COMMIT,
                  'role': 'current' if root == ROOT else 'historical_baseline',
                  'started_at_utc': utc(), 'log': label + '.log'}
        print('START ' + label + ' ' + record['started_at_utc'], flush=True)
        started = time.monotonic()
        with (OUT / record['log']).open('x') as log:
            child = subprocess.run(argv, cwd=root, env=dict(clean_env, **overrides), stdout=log, stderr=subprocess.STDOUT)
        record.update(exit_code=child.returncode, completed_at_utc=utc(), elapsed_seconds=time.monotonic() - started,
                      log_sha256=sha(OUT / record['log']))
        report['checks' if check else 'build_commands'].append(record)
        save()
        print('DONE ' + label + ' exit=' + str(child.returncode), flush=True)
        if child.returncode:
            print((OUT / record['log']).read_text()[-12000:], flush=True)
            report['failed_step'] = label
            save()
            raise RuntimeError(label + ' failed')
        return record

    save()
    images = {}
    for label, root, build, commit in (('current', ROOT, BUILD, COMMIT), ('baseline', BASELINE, BASE_BUILD, BASE_COMMIT)):
        run(label + '-configure', [VENV / 'bin/cmake', '-S', root, '-B', build,
            '-DMA_ENABLE_METAL=ON', '-DCMAKE_BUILD_TYPE=RelWithDebInfo'], root)
        run(label + '-build', [VENV / 'bin/cmake', '--build', build, '-j', '8'], root)
        cache = (build / 'CMakeCache.txt').read_text()
        need('MA_ENABLE_METAL:BOOL=ON' in cache and 'CMAKE_BUILD_TYPE:STRING=RelWithDebInfo' in cache, 'Wrong build configuration')
        library = build / 'libmetalarrow.dylib'
        symbols = capture(['nm', '-gU', library])
        need('ma_probe_' not in symbols and b'MA_PROBE_' not in library.read_bytes(), 'Diagnostic instrumentation in native image')
        images[label] = {'source_commit': commit, 'library': str(library), 'library_sha256': sha(library),
                         'metallib': str(build / 'kernels/metal_arrow.metallib'),
                         'metallib_sha256': sha(build / 'kernels/metal_arrow.metallib'),
                         'MA_ENABLE_METAL': 'ON', 'CMAKE_BUILD_TYPE': 'RelWithDebInfo'}
        report['images'] = images
        save()
    report.update(library_sha256=images['current']['library_sha256'], metallib_sha256=images['current']['metallib_sha256'])
    save()
    for label, root, build in (('current', ROOT, BUILD), ('baseline', BASELINE, BASE_BUILD)):
        image = images[label]
        test_env = {'PYTHONPATH': ':'.join(map(str, (root, root / 'python', root / 'tests/s1'))),
                    'MA_LIBRARY': image['library'], 'MA_S1_LIBRARY': image['library'],
                    'MA_S1_ARROW_STORAGE': 'metal', 'MA_S1_POISON': '1', 'MTL_DEBUG_LAYER': '1',
                    'MA_MEMORY_LIMIT': '51539607552', 'POLARS_MAX_THREADS': '20'}
        junit = OUT / (label + '-ctest.xml')
        record = run('ctest-metal' if label == 'current' else 'baseline-ctest-metal', [VENV / 'bin/ctest', '--test-dir', build,
            '--output-on-failure', '-j', '1', '--output-junit', junit], root, test_env, True)
        tests = ET.parse(junit).getroot().findall('.//testcase')
        skipped = sum(t.find('skipped') is not None for t in tests)
        failed = sum(t.find('failure') is not None for t in tests)
        errors = sum(t.find('error') is not None for t in tests)
        record.update(tests_run=len(tests), tests_skipped=skipped, tests_failed=failed, tests_errors=errors,
                      tests_passed=len(tests) - skipped - failed - errors, junit=junit.name, junit_sha256=sha(junit))
        need(record['tests_passed'] > 0 and not failed and not errors, 'CTest failure/all-skipped')
        need('100% tests passed, 0 tests failed out of ' + str(len(tests)) in (OUT / record['log']).read_text(), 'CTest counts differ')
        save()
        if label == 'current':
            record = run('s1-metal', [VENV / 'bin/python', '-B', OUT / 'unittest_worker.py',
                '--unittest-worker', '--root', ROOT, '--commit', COMMIT, '--library', image['library'],
                '--library-sha256', image['library_sha256'], '--kind', 'metal', '--writable', 'yes',
                '--discover', 'tests/s1'], ROOT, test_env, True)
            log = (OUT / record['log']).read_text()
            counts = re.findall(r'^QUALIFICATION_COUNTS (.+)$', log, re.M)
            capability = re.findall(r'^QUALIFICATION_CAPABILITY (.+)$', log, re.M)
            need(len(counts) == len(capability) == 1, 'Missing unittest counts/capability proof')
            record.update(json.loads(counts[0]))
            record['capability'] = json.loads(capability[0])
            need(record['capability']['context_is_metal'] and record['capability']['library_sha256'] == image['library_sha256'], 'Wrong positive Metal proof')
            need(record['tests_passed'] > 0 and not record['tests_failed'] and not record['tests_errors'], 'Unittest failures/all-skipped')
            save()
    need(source(ROOT, COMMIT) == current_source and source(BASELINE, BASE_COMMIT) == baseline_source, 'Source changed during qualification')
    for item in images.values():
        need(sha(item['library']) == item['library_sha256'] and sha(item['metallib']) == item['metallib_sha256'], 'Native artifacts changed during qualification')
    for name, data in (('source-end.json', current_source), ('baseline-source-end.json', baseline_source)):
        (OUT / name).write_text(json.dumps(data, indent=2) + '\n')
    report['totals_by_role'] = {role: {key: sum(c[key] for c in report['checks'] if c['role'] == role)
        for key in ('tests_passed', 'tests_skipped', 'tests_failed', 'tests_errors')}
        for role in ('current', 'historical_baseline')}
    report.update(passed=True, completed_at_utc=utc())
    save()
    print('QUALIFICATION_PASSED ' + json.dumps({'receipt': str(OUT / 'checks.json'),
        'sha256': sha(OUT / 'checks.json'), 'totals': report['totals_by_role'], 'images': images}), flush=True)


if __name__ == '__main__':
    main()
