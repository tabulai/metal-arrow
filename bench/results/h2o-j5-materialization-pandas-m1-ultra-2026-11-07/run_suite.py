"""Run fresh-process J5 before/after diagnostics or the full three-engine suite."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import time

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
BUILD = ROOT.parent / 'h2o-j5-native'
PYTHON = ROOT.parent / 'h2o-import-venv/bin/python'
DATA = Path('/private/tmp/metal-arrow-h2o-join-data')
SCRATCH = ROOT.parent / 'h2o-join-oracles'
LIBRARY = BUILD / 'libmetalarrow.dylib'
CONTRACT = BUILD / 'metal-contract.json'
BASELINE = ROOT.parent / 'h2o-j5-before'
BASELINE_LIBRARY = ROOT.parent / 'h2o-merged-join-native/libmetalarrow.dylib'
BASELINE_COMMIT = '7100577b8c96fe8e15b22ea84e7747619bde7c18'
MATERIALIZER_SHA256 = '9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307'
NAME = 'h2o-j5-materialization-pandas-m1-ultra-2026-11-07'


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def host_load():
    raw = subprocess.check_output(['ioreg', '-r', '-c', 'IOAccelerator', '-a'])
    gpu = [{k: v for k, v in item.get('PerformanceStatistics', {}).items() if 'Utilization' in k}
           for item in plistlib.loads(raw)]
    lines = command('ps', '-Ao', 'pid=,%cpu=,comm=').splitlines()
    lines.sort(key=lambda line: float(line.split(None, 2)[1]), reverse=True)
    return {'at_utc': utc(), 'load_average': os.getloadavg(), 'gpu_utilization': gpu,
            'swap': command('sysctl', 'vm.swapusage'), 'top_cpu_processes': lines[:10]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('suite', 'paired'), default='suite')
    parser.add_argument('--out', type=Path, help='Fresh output directory; defaults to the named report or separate paired report')
    parser.add_argument('--metal-symbol', action='append', default=[], help='Additional native binding to verify in every case')
    parser.add_argument('--seed', type=int, default=20261107)
    args = parser.parse_args()
    out = (args.out or ROOT / 'bench/results' / (NAME if args.mode == 'suite' else NAME + '-paired')).resolve()
    status = command('git', 'status', '--porcelain', '--untracked-files=all', '--', '.', ':(exclude)bench/results')
    if status:
        raise RuntimeError('Commit implementation and harness before measurement: ' + status)
    for name in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_POISON_FREED', 'PYTHONOPTIMIZE'):
        if os.environ.get(name) not in (None, '', '0'):
            raise RuntimeError('Benchmark instrumentation is enabled: ' + name)
    source_commit = command('git', 'rev-parse', 'HEAD')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASELINE_COMMIT, source_commit], cwd=ROOT, check=True)
    library_sha, contract_sha = digest(LIBRARY), digest(CONTRACT)
    if digest(ROOT / 'bench/h2o_join_materialize.py') != MATERIALIZER_SHA256:
        raise ValueError('Peer adapter differs from the pinned merged comparison')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), out / 'run_suite.py')
    shutil.copyfile(CONTRACT, out / 'metal-contract.json')
    if (BUILD / 'qualification').is_dir():
        shutil.copytree(BUILD / 'qualification', out / 'qualification')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'python'), MA_MEMORY_LIMIT='51539607552', POLARS_MAX_THREADS='20')
    report = {'started_at_utc': utc(), 'mode': args.mode, 'measured_commit': source_commit,
              'baseline_commit': BASELINE_COMMIT, 'base_main': command('git', 'rev-parse', 'origin/main'),
              'source_status': status, 'runner_sha256': digest(Path(__file__)),
              'metal_contract_sha256': contract_sha, 'materializer_source_sha256': MATERIALIZER_SHA256,
              'library': str(LIBRARY), 'library_sha256': library_sha,
              'metallib_sha256': digest(BUILD / 'kernels/metal_arrow.metallib'),
              'build': {'MA_ENABLE_METAL': 'ON', 'CMAKE_BUILD_TYPE': 'RelWithDebInfo'},
              'extra_metal_symbols': args.metal_symbol,
              'warmups_per_arm': 1, 'timed_rounds': 6 if args.mode == 'suite' else 8,
              'arms': ['metal', 'duckdb', 'pyarrow'] if args.mode == 'suite' else ['before', 'metal'],
              'host': {'cpu': command('sysctl', '-n', 'machdep.cpu.brand_string'),
                       'cpu_cores': int(command('sysctl', '-n', 'hw.ncpu')), 'gpu_cores': 64,
                       'memory_bytes': int(command('sysctl', '-n', 'hw.memsize')),
                       'macos': command('sw_vers', '-productVersion')},
              'environment': {key: env[key] for key in ('PYTHONPATH', 'MA_MEMORY_LIMIT', 'POLARS_MAX_THREADS')},
              'start_load': host_load(), 'fixture_manifests': {}, 'cases': []}
    if args.mode == 'paired':
        report.update(baseline_root=str(BASELINE), baseline_library=str(BASELINE_LIBRARY),
                      baseline_library_sha256=digest(BASELINE_LIBRARY))
    for tier in ('10m', '100m'):
        source = DATA / f'{tier}-manifest.json'
        shutil.copyfile(source, out / source.name)
        report['fixture_manifests'][tier] = {'file': source.name, 'sha256': digest(source)}

    def save():
        partial = out / 'run.partial'
        partial.write_text(json.dumps(report, indent=2) + '\n')
        partial.replace(out / 'run.json')

    save()
    for tier in ('10m', '100m'):
        for query in (('j1', 'j2', 'j3', 'j4', 'j5') if args.mode == 'suite' else ('j5',)):
            result = out / f'{query}-{tier}.json'
            argv = [str(PYTHON), '-B', '-m', 'bench.h2o_join_j5', '--mode', args.mode,
                    '--manifest', str(DATA / f'{tier}-manifest.json'), '--query', query,
                    '--source-commit', source_commit, '--library', str(LIBRARY), '--library-sha256', library_sha,
                    '--metal-contract', str(CONTRACT), '--metal-contract-sha256', contract_sha,
                    '--scratch', str(SCRATCH), '--seed', str(args.seed), '--out', str(result)]
            for symbol in args.metal_symbol:
                argv += ['--metal-symbol', symbol]
            if args.mode == 'paired':
                argv += ['--baseline-root', str(BASELINE), '--baseline-library', str(BASELINE_LIBRARY)]
            case = {'query': query, 'tier': tier, 'argv': argv, 'started_at_utc': utc()}
            report['cases'].append(case)
            save()
            print(f'START {args.mode} {query} {tier}', flush=True)
            started = time.monotonic()
            log_path = BUILD / f'{args.mode}-{query}-{tier}.log'
            with log_path.open('w') as log:
                child = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            case.update(elapsed_seconds=time.monotonic()-started, exit_code=child.returncode, completed_at_utc=utc())
            if child.returncode:
                report['failure'] = case
                save()
                print(log_path.read_text()[-6000:], flush=True)
                raise SystemExit(child.returncode)
            receipt = json.loads(result.read_text())
            case.update(result=result.name, result_sha256=digest(result), median_ms=receipt['median_ms'],
                        host_load=host_load())
            save()
            print(f"DONE {query} {tier} {receipt['median_ms']}", flush=True)
        report[f'after_{tier}_load'] = host_load()
        save()
    report.update(end_load=host_load(), completed_at_utc=utc())
    save()


if __name__ == '__main__':
    main()
