"""Rerun all five H2O joins on merged 013f324 in fresh serial processes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import time

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
BUILD = ROOT.parent / 'h2o-j5-allocation-merged-native'
PYTHON = ROOT.parent / 'h2o-import-venv/bin/python'
DATA = Path('/private/tmp/metal-arrow-h2o-join-data')
SCRATCH = ROOT.parent / 'h2o-join-oracles'
LIBRARY = BUILD / 'libmetalarrow.dylib'
CONTRACT = BUILD / 'metal-contract.json'
BASELINE_COMMIT = 'ad62b1549b498a5221629045035189865dd78062'
MATERIALIZER_SHA256 = '9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307'
NAME = 'h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07'
MERGED_COMMIT = '013f32478a5f002c0b9b259798a3b7d4227543f3'
QUALIFIED_COMMIT = '2036ba24fccc1c998a20a1fb73322fccbc2e7c3e'
PRIOR_QUALIFICATION = 'bench/results/h2o-j5-allocation-pandas-m1-ultra-2026-11-07/qualification'
PINNED_LIBRARY_SHA256 = '8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa'
PINNED_METALLIB_SHA256 = 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'include', 'src', 'python', 'tests', 'bench')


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



def qualification_inheritance():
    """Preserve old qualification only with exact implementation source equality."""
    def source_manifest(commit):
        rows = command('git', 'ls-tree', '-r', '--name-only', commit, '--', *SOURCE_PATHS).splitlines()
        files = {name: hashlib.sha256(subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)).hexdigest()
                 for name in rows if not name.startswith('bench/results/')}
        combined = hashlib.sha256()
        for name, sha in sorted(files.items()):
            combined.update(name.encode() + b'\0' + bytes.fromhex(sha))
        return files, combined.hexdigest()
    old, old_sha = source_manifest(QUALIFIED_COMMIT)
    new, new_sha = source_manifest(MERGED_COMMIT)
    if old != new or old_sha != new_sha:
        raise ValueError('Prior qualification cannot be inherited across changed source files')
    for name in command('git', 'ls-tree', '-r', '--name-only', MERGED_COMMIT, '--', PRIOR_QUALIFICATION).splitlines():
        committed = subprocess.check_output(['git', 'show', f'{MERGED_COMMIT}:{name}'], cwd=ROOT)
        if (ROOT / name).read_bytes() != committed:
            raise ValueError('Prior qualification archive was altered: ' + name)
    required = ('configure.log', 'build.log', 'ctest.log', 'python-s1-metal.log', 'build-source.json')
    for name in required:
        if not (BUILD / 'qualification' / name).is_file():
            raise ValueError('Missing fresh qualification: ' + name)
    ctest = (BUILD / 'qualification/ctest.log').read_text()
    if re.findall(r'100% tests passed, 0 tests failed out of (\d+)', ctest) != ['43']:
        raise ValueError('Fresh Metal CTest qualification did not pass all 43 tests')
    s1 = (BUILD / 'qualification/python-s1-metal.log').read_text()
    if (re.findall(r'Ran (\d+) tests? in [^\n]+\n\s*OK(?:\s*\([^\n]*\))?', s1) != ['333']
            or not s1.rstrip().endswith('OK (skipped=2)')
            or 'Positive Metal context and writable ' + str(LIBRARY) not in s1):
        raise ValueError('Fresh Metal S1 qualification lacks its positive image binding or expected success')
    build = json.loads((BUILD / 'qualification/build-source.json').read_text())
    if build['source_commit'] != MERGED_COMMIT or build['library_sha256'] != digest(LIBRARY):
        raise ValueError('Fresh build identity differs from measured code or native image')
    return {'qualified_source_commit': QUALIFIED_COMMIT, 'measured_source_commit': MERGED_COMMIT,
            'archive_commit': MERGED_COMMIT, 'archive_path': PRIOR_QUALIFICATION,
            'source_paths': list(SOURCE_PATHS), 'source_file_count': len(new), 'source_sha256': new_sha,
            'source_bytes_equal': True,
            'fresh_checks': ['Metal CTest', 'Python S1 Metal'],
            'inherited_checks': ['CPU CTest', 'Python S1 CPU', 'pandas Metal', 'Polars Metal', 'previous native library compatibility'],
            'policy': 'Fresh Metal build, CTest and S1; prior CPU and integration checks retained only for byte-identical implementation sources'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('suite',), default='suite')
    parser.add_argument('--out', type=Path, help='Fresh output directory; defaults to the named merged report')
    parser.add_argument('--metal-symbol', action='append', default=[], help='Additional native binding to verify in every case')
    parser.add_argument('--seed', type=int, choices=(20261107,), default=20261107)
    parser.add_argument('--library-sha256', default=PINNED_LIBRARY_SHA256)
    args = parser.parse_args()
    out = (args.out or ROOT / 'bench/results' / NAME).resolve()
    status = command('git', 'status', '--porcelain', '--untracked-files=all', '--', '.', ':(exclude)bench/results')
    if status:
        raise RuntimeError('Commit implementation and harness before measurement: ' + status)
    for name in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_POISON_FREED', 'MA_S1_POISON', 'MA_TEST_POISON_UNWRITTEN', 'PYTHONOPTIMIZE'):
        if os.environ.get(name) not in (None, '', '0'):
            raise RuntimeError('Benchmark instrumentation is enabled: ' + name)
    source_commit = command('git', 'rev-parse', 'HEAD')
    if source_commit != MERGED_COMMIT or command('git', 'rev-parse', 'origin/main') != MERGED_COMMIT:
        raise ValueError('Select exactly merged main 013f324 before measurement')
    library_sha, contract_sha = digest(LIBRARY), digest(CONTRACT)
    if args.library_sha256 is None or library_sha != args.library_sha256:
        raise ValueError('Fresh native library must match an explicit SHA-256 pin')
    if digest(BUILD / 'kernels/metal_arrow.metallib') != PINNED_METALLIB_SHA256:
        raise ValueError('Fresh shader binary differs from pinned implementation')
    if contract_sha != 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac':
        raise ValueError('Unexpected schema-derived native contract')
    inheritance = qualification_inheritance()
    if digest(ROOT / 'bench/h2o_join_materialize.py') != MATERIALIZER_SHA256:
        raise ValueError('Peer adapter differs from the pinned merged comparison')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), out / 'run_suite.py')
    shutil.copyfile(CONTRACT, out / 'metal-contract.json')
    shutil.copytree(BUILD / 'qualification', out / 'qualification')
    shutil.copytree(ROOT / PRIOR_QUALIFICATION, out / 'qualification/prior-implementation')
    (out / 'qualification/inheritance.json').write_text(json.dumps(inheritance, indent=2) + '\n')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'python'), MA_MEMORY_LIMIT='51539607552', POLARS_MAX_THREADS='20')
    report = {'started_at_utc': utc(), 'mode': args.mode, 'measured_commit': source_commit,
              'baseline_commit': BASELINE_COMMIT, 'base_main': command('git', 'rev-parse', 'origin/main'),
              'baseline_scope': 'Historical immutable fixture/reference and peer-adapter contract only; no before arm is measured',
              'qualification_inheritance': inheritance,
              'source_status': status, 'runner_sha256': digest(Path(__file__)),
              'metal_contract_sha256': contract_sha, 'materializer_source_sha256': MATERIALIZER_SHA256,
              'library': str(LIBRARY), 'library_sha256': library_sha,
              'metallib_sha256': digest(BUILD / 'kernels/metal_arrow.metallib'),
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
    for tier in ('10m', '100m'):
        for query in ('j1', 'j2', 'j3', 'j4', 'j5'):
            result = out / f'{query}-{tier}.json'
            argv = [str(PYTHON), '-B', '-m', 'bench.h2o_join_allocation', '--mode', args.mode,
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
