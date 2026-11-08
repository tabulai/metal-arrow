"""Run the pinned20-case H2O suite serially on M4 through a thread-only host shim."""
import argparse
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import time
from evidence import *
import thread_shim

SCRIPTS = ('run_suite.py', 'evidence.py', 'thread_shim.py')
FORBIDDEN = ('PYTHONOPTIMIZE', 'MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_POISON_FREED', 'MA_S1_POISON', 'MA_TEST_POISON_UNWRITTEN')


def host():
    graphics = json.loads(subprocess.check_output(['system_profiler', 'SPDisplaysDataType', '-json'], text=True))
    rows = graphics['SPDisplaysDataType']
    gpu = next(row for row in rows if 'Apple M4 Max' in str(row))
    count = gpu.get('sppci_cores', gpu.get('spdisplays_cores'))
    need(count is not None, 'GPU core count unavailable; inspect system_profiler output')
    record = {'cpu': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
              'cpu_cores': int(subprocess.check_output(['sysctl', '-n', 'hw.ncpu'])),
              'gpu_cores': int(count), 'memory_bytes': int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'])),
              'macos': subprocess.check_output(['sw_vers', '-productVersion'], text=True).strip(),
              'graphics': graphics}
    need(record['cpu'] == 'Apple M4 Max' and record['cpu_cores'] == 16 and record['gpu_cores'] == 40, 'Unexpected benchmark host')
    need(record['memory_bytes'] == 128 * 2**30, 'Unexpected host memory')
    return record


def host_load():
    raw = subprocess.check_output(['ioreg', '-r', '-c', 'IOAccelerator', '-a'])
    return {'at_utc': utc(), 'load_average': os.getloadavg(),
            'gpu_utilization': [{k: v for k, v in row.get('PerformanceStatistics', {}).items() if 'Utilization' in k} for row in plistlib.loads(raw)],
            'swap': subprocess.check_output(['sysctl', 'vm.swapusage'], text=True).strip(),
            'power_source': subprocess.check_output(['pmset', '-g', 'batt'], text=True).strip(),
            'power_configuration': subprocess.check_output(['pmset', '-g', 'custom'], text=True).strip()}


def staged_stats(staging):
    stats = []
    for row in staging['files']:
        stat = Path(row['path']).stat()
        need((stat.st_size, stat.st_mtime_ns, stat.st_ino) == (row['size_bytes'], row['mtime_ns'], row['inode']), 'Staged artifact changed: ' + row['path'])
        stats.append({'path': row['path'], 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino})
    return stats


def qualification(config):
    path = Path(config['qualification_receipt'])
    need(digest(path) == config['qualification_sha256'], 'Qualification receipt changed')
    value = read(path)
    need(value['source_commit'] == SOURCE and value['passed'] is True and value['fresh_build'] is True, 'Fresh M4 qualification required')
    need(value['library_sha256'] == config['library_sha256'] and value['metallib_sha256'] == config['metallib_sha256'], 'Qualification image bindings differ')
    checks = value['checks']
    need({'ctest-metal', 's1-metal'} <= {row['id'] for row in checks}, 'Missing agreed qualification scopes')
    need(len({row['id'] for row in checks}) == len(checks), 'Duplicate qualification scopes')
    for row in checks:
        need(row['exit_code'] == row['tests_failed'] == row['tests_errors'] == 0 and row['tests_passed'] > 0 and row['tests_skipped'] >= 0, 'Failed or empty qualification')
        log = (path.parent / row['log']).resolve(strict=True)
        need(log.is_relative_to(path.parent), 'Qualification log escapes archive')
        if 'log_sha256' in row: need(digest(log) == row['log_sha256'], 'Qualification log changed')
    return value


def preflight(config, out):
    root = Path(config['source_root']).resolve(strict=True)
    base = Path(config['baseline_root']).resolve(strict=True)
    need(config['source_commit'] == SOURCE and config['baseline_commit'] == BASE and config['threads'] == 16, 'Wrong source/thread configuration')
    need(Path(sys.executable).resolve() == Path(config['python']).resolve(), 'Wrong orchestration interpreter')
    source = source_snapshot(root, SOURCE)
    baseline = source_snapshot(base, BASE)
    versions = package_versions(config['python'], config['threads'])
    images = {key: config[key + '_sha256'] for key in ('library', 'metallib', 'baseline_library', 'baseline_metallib')}
    for key, pin in images.items(): need(digest(config[key]) == pin, 'Native/shader identity differs: ' + key)
    for key in ('library', 'baseline_library'):
        symbols = subprocess.check_output(['nm', '-gU', config[key]], text=True)
        need('ma_probe_' not in symbols and b'MA_PROBE_' not in Path(config[key]).read_bytes(), 'Diagnostic native library')
    qualified = qualification(config)
    prior_path = root / 'bench/results' / PRIOR_NAME / 'run.json'
    prior = immutable(root, str(prior_path.relative_to(root)))
    need(digest(prior_path) == PRIOR_RUN, 'Prior command receipt differs')
    for case in prior['cases']:
        relative = case['argv'][3].replace('.', '/') + '.py'
        raw = immutable(root, 'bench/results/' + PRIOR_NAME + '/' + case['result'])
        need(source['files'][relative]['sha256'] == raw['harness_sha256'], 'Worker changed since prior suite')
    staging_path = Path(config['input_staging_receipt'])
    need(digest(staging_path) == config['input_staging_sha256'], 'Staging receipt changed')
    staging = read(staging_path)
    need(staging['passed'] is True and staging['completed_at_utc'], 'Complete successful staging required')
    expected = expected_inputs(root, Path(config['data_root']), prior)
    need(len(staging['files']) == len(expected) == 56, 'Staging inventory differs')
    actual = {row['path']: row['sha256'] for row in staging['files']}
    need(actual == expected, 'Staged hashes differ from immutable canonical evidence')
    staged_stats(staging)
    return {'source': source, 'baseline': baseline, 'versions': versions, 'qualification': qualified,
            'staging': staging, 'host': host(), 'prior': prior,
            'plan': plan(config, prior, out, Path(__file__).with_name('thread_shim.py').resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true', help='Validate setup and print a compact plan; do not run queries or create outputs')
    args = parser.parse_args()
    need(not sys.flags.optimize, 'Assertions must be enabled')
    for key, value in os.environ.items():
        if key in FORBIDDEN or key.startswith('MA_PROBE_'): need(value in ('', '0'), 'Instrumentation environment active: ' + key)
    config_path = args.config.resolve(strict=True)
    config = read(config_path)
    out = args.out.resolve()
    need(not out.exists(), 'Fresh output directory required')
    prepared = preflight(config, out)
    # Compile and inspect all ported sources without importing native modules.
    for module in thread_shim.MODULES: thread_shim.transformed(Path(config['source_root']), module, config['threads'])
    if args.preflight_only:
        print(json.dumps({'preflight_passed': True, 'host': prepared['host'], 'versions': prepared['versions'],
                          'cases': len(prepared['plan']), 'timed_rounds': 144, 'reported_outputs': 492, 'historical_outputs': 136, 'total_outputs': 628}, indent=2))
        return
    root = Path(config['source_root'])
    out.mkdir(parents=True)
    (out / 'logs').mkdir()
    (out / 'prior-evidence').mkdir()
    for name in SCRIPTS: shutil.copyfile(Path(__file__).with_name(name), out / name)
    shutil.copyfile(config_path, out / 'config.json')
    shutil.copytree(Path(config['qualification_receipt']).parent, out / 'qualification')
    shutil.copyfile(config['input_staging_receipt'], out / 'input-staging.json')
    prior_dir = root / 'bench/results' / PRIOR_NAME
    shutil.copyfile(prior_dir / 'run.json', out / 'prior-evidence/run.json')
    for case in prepared['prior']['cases']: shutil.copyfile(prior_dir / case['result'], out / 'prior-evidence' / case['result'])
    for tier in ('10m', '100m'): shutil.copyfile(prior_dir / ('q10-' + tier + '-oracle-manifest.json'), out / ('q10-' + tier + '-oracle-manifest.json'))
    write(out / 'source-start.json', prepared['source'])
    write(out / 'baseline-source-start.json', prepared['baseline'])
    ports = thread_shim.archive(root, out / 'worker-port', config['threads'])
    env = dict(os.environ, PYTHONPATH=str(root / 'python'), MA_MEMORY_LIMIT='51539607552', POLARS_MAX_THREADS=str(config['threads']))
    report = {'started_at_utc': utc(), 'measured_commit': SOURCE, 'baseline_commit': BASE,
              'config_sha256': digest(out / 'config.json'), 'config': config,
              'library_sha256': config['library_sha256'], 'metallib_sha256': config['metallib_sha256'],
              'baseline_library_sha256': config['baseline_library_sha256'], 'baseline_metallib_sha256': config['baseline_metallib_sha256'],
              'qualification_checks_sha256': config['qualification_sha256'], 'qualification': prepared['qualification'],
              'build_reused': False, 'fresh_m4_build': True, 'input_staging_sha256': config['input_staging_sha256'],
              'package_versions': prepared['versions'], 'host': prepared['host'], 'threads': config['threads'],
              'tools': {name: digest(out / name) for name in SCRIPTS}, 'thread_port': ports,
              'thread_port_manifest_sha256': digest(out / 'worker-port/manifest.json'),
              'source_snapshot_sha256': digest(out / 'source-start.json'),
              'baseline_source_snapshot_sha256': digest(out / 'baseline-source-start.json'),
              'prior_run_sha256': PRIOR_RUN, 'case_plan': prepared['plan'],
              'expected_cases': 20, 'expected_timed_rounds': 144, 'expected_reported_outputs': 492,
              'expected_historical_outputs': 136, 'expected_total_outputs': 628,
              'timing_policy': 'Original query/validation/timing functions and schedules; only CPU-thread configuration20 to16 and verified native/input/output paths differ. DuckDB registration outside clock; Metal/PyArrow conversion and pandas output inside.',
              'source_transport': config.get('source_transport', 'Verified Git source at pinned merged commit; remote origin/main is not an execution guard'),
              'environment': {key: env[key] for key in ('PYTHONPATH', 'MA_MEMORY_LIMIT', 'POLARS_MAX_THREADS')},
              'worker_environment': {key: env[key] for key in ('PATH', 'HOME', 'TMPDIR', 'LANG', 'LC_ALL', 'LC_CTYPE', 'PYTHONPATH', 'MA_MEMORY_LIMIT', 'POLARS_MAX_THREADS') if key in env},
              'inherited_environment_keys': sorted(os.environ), 'start_load': host_load(), 'cases': []}
    report['input_stats_start'] = staged_stats(prepared['staging'])
    def save():
        write(out / 'run.partial', report)
        (out / 'run.partial').replace(out / 'run.json')
    save()
    for command in prepared['plan']:
        item = {**command, 'started_at_utc': utc()}
        report['cases'].append(item)
        save()
        label = command['query'] + '-' + command['tier']
        print('START ' + label, flush=True)
        log = out / 'logs' / (label + '.log')
        start = time.monotonic()
        with log.open('w') as stream: child = subprocess.run(command['argv'], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
        item.update(exit_code=child.returncode, completed_at_utc=utc(), elapsed_seconds=time.monotonic() - start,
                    log=str(log.relative_to(out)), log_sha256=digest(log))
        if child.returncode:
            report['failure'] = item
            save()
            print(log.read_text()[-6000:], flush=True)
            raise SystemExit(child.returncode)
        result = out / (label + '.json')
        raw = read(result)
        need(raw['query'] == command['query'] and raw['tier'] == command['tier'], 'Worker case mismatch')
        need(raw['pyarrow_threads'] == raw['duckdb_threads'] == config['threads'], 'Wrong actual peer thread count')
        need(len(raw['rounds']) == (6 if command['query'] in ('q6', 'q9') else 4 if command['query'] == 'q10' else 8), 'Incomplete round inventory')
        item.update(result=result.name, result_sha256=digest(result), median_ms=raw['median_ms'])
        if command['query'] in ('q6', 'q9'):
            reference = out / raw['polars_reference']
            need(digest(reference) == raw['reference_sha256'], 'Generated reference mismatch')
            item['generated_oracle'] = {'file': reference.name, 'sha256': digest(reference)}
        save()
        print('DONE ' + label + ' ' + str(raw['median_ms']), flush=True)
    after = source_snapshot(root, SOURCE)
    baseline_after = source_snapshot(Path(config['baseline_root']), BASE)
    need(after == prepared['source'] and baseline_after == prepared['baseline'], 'Source changed during measurements')
    need(digest(config_path) == report['config_sha256'], 'Configuration changed during measurements')
    for name in SCRIPTS: need(digest(Path(__file__).with_name(name)) == report['tools'][name], 'External tool changed')
    for key in ('library', 'metallib', 'baseline_library', 'baseline_metallib'): need(digest(config[key]) == config[key + '_sha256'], 'Native/shader changed')
    need(digest(config['qualification_receipt']) == config['qualification_sha256'], 'Qualification receipt changed')
    need(digest(config['input_staging_receipt']) == config['input_staging_sha256'], 'Input staging receipt changed')
    report['input_stats_end'] = staged_stats(prepared['staging'])
    write(out / 'source-end.json', after)
    write(out / 'baseline-source-end.json', baseline_after)
    report.update(source_end_sha256=digest(out / 'source-end.json'), baseline_source_end_sha256=digest(out / 'baseline-source-end.json'),
                  completed_at_utc=utc(), end_load=host_load())
    save()


if __name__ == '__main__': main()
