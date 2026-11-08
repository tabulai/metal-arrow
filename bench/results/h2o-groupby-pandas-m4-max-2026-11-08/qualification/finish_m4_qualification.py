"""Continue qualification after accepting CMake 4.4's successful CTest summary."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from qualify_m4 import BASE, ROOT, BASELINE, VENV, BUILD, BASE_BUILD, OUT, COMMIT, BASE_COMMIT, need, sha, utc, source


def main():
    report = json.loads((OUT / 'checks.json').read_text())
    need(report['passed'] is False and report['source_commit'] == COMMIT, 'Unexpected prior state')
    need([c['id'] for c in report['checks']] == ['ctest-metal'], 'Unexpected completed checks')
    need(all(c['exit_code'] == 0 for c in report['build_commands']), 'Prior build failed')
    images = report['images']
    for image in images.values():
        need(sha(image['library']) == image['library_sha256'] and sha(image['metallib']) == image['metallib_sha256'], 'Native artifact changed')
    need(source(ROOT, COMMIT) == json.loads((OUT / 'source-start.json').read_text()), 'Current source changed')
    need(source(BASELINE, BASE_COMMIT) == json.loads((OUT / 'baseline-source-start.json').read_text()), 'Baseline source changed')
    shutil.copyfile(__file__, OUT / 'finish_m4_qualification.py')
    report['continuation'] = {'script': 'finish_m4_qualification.py', 'sha256': sha(OUT / 'finish_m4_qualification.py'),
        'started_at_utc': utc(), 'reason': 'CTest 4.4 reports 100% tests passed out of 45; original parser expected older wording with 0 tests failed. Existing successful JUnit/log verified, then remaining checks executed. No builds/tests repeated.'}

    def save():
        temp = OUT / 'checks.partial'
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(OUT / 'checks.json')

    def ctest_counts(record, junit):
        need(record['exit_code'] == 0 and sha(OUT / record['log']) == record['log_sha256'], 'CTest execution/log differs')
        tests = ET.parse(junit).getroot().findall('.//testcase')
        skipped = sum(t.find('skipped') is not None for t in tests)
        failed = sum(t.find('failure') is not None for t in tests)
        errors = sum(t.find('error') is not None for t in tests)
        record.update(tests_run=len(tests), tests_skipped=skipped, tests_failed=failed, tests_errors=errors,
                      tests_passed=len(tests) - skipped - failed - errors, junit=junit.name, junit_sha256=sha(junit))
        need(record['tests_passed'] > 0 and not failed and not errors, 'CTest failure/all-skipped')
        summary = re.findall(r'^100% tests passed(?:, 0 tests failed)? out of (\d+)$', (OUT / record['log']).read_text(), re.M)
        need(summary == [str(len(tests))], 'CTest summary differs from JUnit')

    ctest_counts(report['checks'][0], OUT / 'current-ctest.xml')
    save()
    clean_env = dict(os.environ)
    for name in list(clean_env):
        if name.startswith(('MA_', 'MTL_', 'DYLD_')) or name in ('PYTHONOPTIMIZE', 'PYTHONHOME', 'PYTHONPATH', 'CTEST_PARALLEL_LEVEL', 'CTEST_TEST_LOAD'):
            clean_env.pop(name)
    clean_env['PATH'] = str(VENV / 'bin') + ':/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin'

    def run(label, argv, root, image):
        env = {'PYTHONPATH': ':'.join(map(str, (root, root / 'python', root / 'tests/s1'))),
               'MA_LIBRARY': image['library'], 'MA_S1_LIBRARY': image['library'], 'MA_S1_ARROW_STORAGE': 'metal',
               'MA_S1_POISON': '1', 'MTL_DEBUG_LAYER': '1', 'MA_MEMORY_LIMIT': '51539607552', 'POLARS_MAX_THREADS': '20'}
        record = {'id': label, 'argv': [str(x) for x in argv], 'cwd': str(root), 'environment': env,
                  'source_commit': COMMIT if root == ROOT else BASE_COMMIT,
                  'role': 'current' if root == ROOT else 'historical_baseline',
                  'started_at_utc': utc(), 'log': label + '.log'}
        print('START ' + label + ' ' + record['started_at_utc'], flush=True)
        t = time.monotonic()
        with (OUT / record['log']).open('x') as log:
            proc = subprocess.run(record['argv'], cwd=root, env=dict(clean_env, **env), stdout=log, stderr=subprocess.STDOUT)
        record.update(exit_code=proc.returncode, completed_at_utc=utc(), elapsed_seconds=time.monotonic() - t,
                      log_sha256=sha(OUT / record['log']))
        report['checks'].append(record)
        save()
        print('DONE ' + label + ' exit=' + str(proc.returncode), flush=True)
        if proc.returncode:
            print((OUT / record['log']).read_text()[-15000:], flush=True)
            report['failed_step'] = label
            save()
            raise RuntimeError(label + ' failed')
        return record

    image = images['current']
    record = run('s1-metal', [VENV / 'bin/python', '-B', OUT / 'unittest_worker.py',
        '--unittest-worker', '--root', ROOT, '--commit', COMMIT, '--library', image['library'],
        '--library-sha256', image['library_sha256'], '--kind', 'metal', '--writable', 'yes', '--discover', 'tests/s1'], ROOT, image)
    log = (OUT / record['log']).read_text()
    counts = re.findall(r'^QUALIFICATION_COUNTS (.+)$', log, re.M)
    caps = re.findall(r'^QUALIFICATION_CAPABILITY (.+)$', log, re.M)
    need(len(counts) == len(caps) == 1, 'Missing unittest counts/capability proof')
    record.update(json.loads(counts[0]))
    record['capability'] = json.loads(caps[0])
    need(record['capability']['context_is_metal'] and record['capability']['library_sha256'] == image['library_sha256'], 'Wrong positive Metal proof')
    need(record['tests_passed'] > 0 and not record['tests_failed'] and not record['tests_errors'], 'Unittest failure/all-skipped')
    need(re.findall(r'^Ran (\d+) tests? in [\d.]+s$', log, re.M) == [str(record['tests_run'])], 'Unittest counts differ')
    need(re.search(r'^OK(?: \([^\n]*\))?$', log, re.M) is not None, 'Missing unittest successful summary')
    save()
    junit = OUT / 'baseline-ctest.xml'
    record = run('baseline-ctest-metal', [VENV / 'bin/ctest', '--test-dir', BASE_BUILD,
        '--output-on-failure', '-j', '1', '--output-junit', junit], BASELINE, images['baseline'])
    ctest_counts(record, junit)
    save()
    for root, commit, filename in ((ROOT, COMMIT, 'source'), (BASELINE, BASE_COMMIT, 'baseline-source')):
        snapshot = source(root, commit)
        need(snapshot == json.loads((OUT / (filename + '-start.json')).read_text()), 'Source changed')
        (OUT / (filename + '-end.json')).write_text(json.dumps(snapshot, indent=2) + '\n')
    for image in images.values():
        need(sha(image['library']) == image['library_sha256'] and sha(image['metallib']) == image['metallib_sha256'], 'Native artifact changed')
    report['totals_by_role'] = {role: {key: sum(c[key] for c in report['checks'] if c['role'] == role)
        for key in ('tests_passed', 'tests_skipped', 'tests_failed', 'tests_errors')}
        for role in ('current', 'historical_baseline')}
    report.update(passed=True, completed_at_utc=utc())
    save()
    print('QUALIFICATION_PASSED ' + json.dumps({'receipt': str(OUT / 'checks.json'), 'sha256': sha(OUT / 'checks.json'),
        'totals': report['totals_by_role'], 'images': images}), flush=True)


if __name__ == '__main__':
    main()
