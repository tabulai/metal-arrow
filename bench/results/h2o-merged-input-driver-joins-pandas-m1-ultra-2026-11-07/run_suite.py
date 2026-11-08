"""Run the complete three-engine join suite on the pinned merged version."""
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

from qualification_gate import qualification_check

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
BUILD = ROOT.parent / 'h2o-join-overhead-merged-native'
PYTHON = ROOT.parent / 'h2o-import-venv/bin/python'
DATA = Path('/private/tmp/metal-arrow-h2o-join-data')
SCRATCH = ROOT.parent / 'h2o-join-oracles'
LIBRARY = BUILD / 'build-metal/libmetalarrow.dylib'
CONTRACT = BUILD / 'metal-contract.json'
BASELINE_COMMIT = 'c93d16a3fa183c3276f986707c9eb4062cc52a5a'
MATERIALIZER_SHA256 = '9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307'
NAME = 'h2o-merged-input-driver-joins-pandas-m1-ultra-2026-11-07'
PINNED_SOURCE_COMMIT = 'af4289401eff7402d848c707bc38ab6c6828ca5e'
PINNED_LIBRARY_SHA256 = '44543760c4f72be347028bd71afbe94d888835daa2b1a70b61506cafe9b32784'
PINNED_SOURCE_EQUALITY_SHA256 = 'f08b9fcff7eea40c9da21aecb2eaface34f686d99935bfff52f568c57dbcf8cb'
SUITE_CASES = tuple((q, tier) for tier in ('10m', '100m') for q in ('j1', 'j2', 'j3', 'j4', 'j5'))
FORBIDDEN_ENV = ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_POISON_FREED', 'MA_S1_POISON',
                 'MA_TEST_POISON_UNWRITTEN', 'PYTHONOPTIMIZE')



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


def production_image(library):
    symbols = subprocess.check_output(['nm', '-gU', str(library)], text=True)
    if any('ma_probe_' in line for line in symbols.splitlines()):
        raise ValueError('Diagnostic native symbols remain in production image')
    payload = library.read_bytes()
    if any(marker in payload for marker in (b'MA_PROBE_', b'MA_PROBE_BATCH', b'MA_PROBE_PREFAULT')):
        raise ValueError('Diagnostic tracing remains in production image')
    return {'diagnostic_symbols_absent': True, 'diagnostic_trace_markers_absent': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run without -O/-OO so all correctness and source checks stay enabled')
    parser.add_argument('--mode', choices=('suite',), default='suite')
    parser.add_argument('--out', type=Path, help='Fresh output directory; defaults to the named complete merged suite')
    parser.add_argument('--metal-symbol', action='append', default=[], help='Additional native binding to verify in every case')
    parser.add_argument('--seed', type=int, choices=(20261107,), default=20261107)
    parser.add_argument('--source-commit', choices=(PINNED_SOURCE_COMMIT,), default=PINNED_SOURCE_COMMIT)
    parser.add_argument('--library-sha256', default=PINNED_LIBRARY_SHA256)
    args = parser.parse_args()
    if args.source_commit is None or args.library_sha256 is None:
        parser.error('Explicit candidate --source-commit and --library-sha256 pins required until frozen')
    cases = SUITE_CASES
    out = (args.out or ROOT / 'bench/results' / NAME).resolve()
    status = command('git', 'status', '--porcelain', '--untracked-files=all', '--', '.', ':(exclude)bench/results')
    if status:
        raise RuntimeError('Commit implementation and harness before measurement: ' + status)
    for name in (*FORBIDDEN_ENV, *(key for key in os.environ if key.startswith('MA_PROBE_'))):
        if os.environ.get(name) not in (None, '', '0'):
            raise RuntimeError('Benchmark instrumentation is enabled: ' + name)
    source_commit = command('git', 'rev-parse', 'HEAD')
    if source_commit != PINNED_SOURCE_COMMIT or command('git', 'rev-parse', 'origin/main') != PINNED_SOURCE_COMMIT:
        raise ValueError('HEAD and origin/main must be exactly the pinned merged af42894')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASELINE_COMMIT, source_commit], cwd=ROOT, check=True)
    library_sha, contract_sha = digest(LIBRARY), digest(CONTRACT)
    if library_sha != args.library_sha256:
        raise ValueError('Fresh native image differs from its explicit pin')
    if contract_sha != 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac':
        raise ValueError('Schema-derived contracts changed')
    build_identity = json.loads((BUILD / 'qualification/build-source.json').read_text())
    if build_identity['source_commit'] != source_commit or build_identity['library_sha256'] != library_sha:
        raise ValueError('Fresh build source/native identity mismatch')
    if build_identity['metallib_sha256'] != digest(LIBRARY.parent / 'kernels/metal_arrow.metallib'):
        raise ValueError('Fresh shader identity mismatch')
    if digest(ROOT / 'bench/h2o_join_materialize.py') != MATERIALIZER_SHA256:
        raise ValueError('Peer adapter differs from the pinned merged comparison')
    started_at = utc()
    qualification = qualification_check(BUILD / 'qualification', ROOT, source_commit, library_sha,
                                        digest(LIBRARY.parent / 'kernels/metal_arrow.metallib'), started_at)
    production = production_image(LIBRARY)
    source_equality_path = BUILD / 'qualification/merged-source-equality.json'
    if digest(source_equality_path) != PINNED_SOURCE_EQUALITY_SHA256:
        raise ValueError('Merged source-equality supporting receipt differs')
    source_equality = json.loads(source_equality_path.read_text())
    if (source_equality['source_commit'] != source_commit or
            source_equality['previous_source_commit'] != '689637981c449bf319280cfb7c12a35282078a50' or
            source_equality['identical'] is not True):
        raise ValueError('Merged source-equality identities differ')
    if any(symbol.startswith('ma_probe_') for symbol in args.metal_symbol):
        parser.error('Diagnostic entry points cannot be selected for an official run')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'logs').mkdir()
    shutil.copyfile(Path(__file__), out / 'run_suite.py')
    gate_path = Path(__file__).with_name('qualification_gate.py')
    shutil.copyfile(gate_path, out / gate_path.name)
    shutil.copyfile(CONTRACT, out / 'metal-contract.json')
    shutil.copytree(BUILD / 'qualification', out / 'qualification')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'python'), MA_MEMORY_LIMIT='51539607552', POLARS_MAX_THREADS='20')
    report = {'started_at_utc': started_at, 'mode': args.mode, 'measured_commit': source_commit,
              'baseline_commit': BASELINE_COMMIT, 'base_main': command('git', 'rev-parse', 'origin/main'),
              'source_role': 'merged-main-rerun', 'merged_main_commit': PINNED_SOURCE_COMMIT,
              'merged_source_equality_sha256': PINNED_SOURCE_EQUALITY_SHA256,
              'source_status': status, 'runner_sha256': digest(Path(__file__)),
              'qualification_gate_sha256': digest(gate_path), 'qualification': qualification,
              'production_image': production, 'diagnostic_environment_absent': True,
              'case_plan': [{'query': q, 'tier': tier} for q, tier in cases],
              'complete_ten_case_suite': True,
              'metal_contract_sha256': contract_sha, 'materializer_source_sha256': MATERIALIZER_SHA256,
              'library': str(LIBRARY), 'library_sha256': library_sha,
              'metallib_sha256': digest(LIBRARY.parent / 'kernels/metal_arrow.metallib'),
              'build': {'MA_ENABLE_METAL': 'ON', 'CMAKE_BUILD_TYPE': 'RelWithDebInfo'},
              'extra_metal_symbols': args.metal_symbol,
              'warmups_per_arm': 1, 'timed_rounds': 6,
              'arms': ['metal', 'duckdb', 'pyarrow'],
              'host': {'cpu': command('sysctl', '-n', 'machdep.cpu.brand_string'),
                       'cpu_cores': int(command('sysctl', '-n', 'hw.ncpu')), 'gpu_cores': 64,
                       'memory_bytes': int(command('sysctl', '-n', 'hw.memsize')),
                       'macos': command('sw_vers', '-productVersion')},
              'environment': {key: env[key] for key in ('PYTHONPATH', 'MA_MEMORY_LIMIT', 'POLARS_MAX_THREADS')},
              'start_load': host_load(), 'fixture_manifests': {}, 'cases': []}
    for tier in ('10m', '100m'):
        source = DATA / f'{tier}-manifest.json'
        shutil.copyfile(source, out / source.name)
        report['fixture_manifests'][tier] = {'file': source.name, 'sha256': digest(source)}

    def save():
        partial = out / 'run.partial'
        partial.write_text(json.dumps(report, indent=2) + '\n')
        partial.replace(out / 'run.json')

    save()
    for query, tier in cases:
        result = out / f'{query}-{tier}.json'
        argv = [str(PYTHON), '-B', '-m', 'bench.h2o_join_overhead', '--mode', args.mode,
                '--manifest', str(DATA / f'{tier}-manifest.json'), '--query', query,
                '--source-commit', source_commit, '--library', str(LIBRARY), '--library-sha256', library_sha,
                '--metal-contract', str(CONTRACT), '--metal-contract-sha256', contract_sha,
                '--scratch', str(SCRATCH), '--seed', str(args.seed), '--out', str(result)]
        for symbol in args.metal_symbol:
            argv += ['--metal-symbol', symbol]
        case = {'query': query, 'tier': tier, 'argv': argv, 'started_at_utc': utc()}
        report['cases'].append(case)
        save()
        print(f'START {args.mode} {query} {tier}', flush=True)
        started = time.monotonic()
        log_path = out / 'logs' / f'{query}-{tier}.log'
        with log_path.open('w') as log:
            child = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        case.update(elapsed_seconds=time.monotonic()-started, exit_code=child.returncode, completed_at_utc=utc(),
                    log=str(log_path.relative_to(out)), log_sha256=digest(log_path))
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
    if digest(Path(__file__)) != report['runner_sha256'] or digest(gate_path) != report['qualification_gate_sha256']:
        raise ValueError('Runner or qualification gate changed during measurement')
    if digest(LIBRARY) != library_sha or digest(LIBRARY.parent / 'kernels/metal_arrow.metallib') != report['metallib_sha256']:
        raise ValueError('Native image or shader changed during measurement')
    report.update(end_load=host_load(), completed_at_utc=utc())
    save()


if __name__ == '__main__':
    main()
