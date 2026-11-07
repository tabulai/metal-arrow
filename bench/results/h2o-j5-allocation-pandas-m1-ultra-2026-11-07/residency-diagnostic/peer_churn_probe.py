"""Instrumented J5/100M residency reversal under CPU-peer memory churn.

This is an isolated native prototype diagnostic, not an official benchmark.
All outputs are validated; warmups, cold calls and transitions remain in the
record. Residency toggles and allocator observations are outside call timers.
"""
import argparse
from contextlib import contextmanager
import ctypes as c
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import plistlib
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import traceback

BASE = Path('/Users/tunguz/Programming/metal-arrow/.build')
COMMIT = '2036ba24fccc1c998a20a1fb73322fccbc2e7c3e'
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'src', 'include', 'python', 'tests', 'bench')
PINS = {
    'manifest': '59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6',
    'contract': 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac',
    'materializer': '9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307',
}
ORDERS = (('duckdb', 'pyarrow', 'metal'), ('pyarrow', 'duckdb', 'metal'))


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def source_snapshot(root):
    names = git(root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', *SOURCE_PATHS).split(b'\0')
    files = {name.decode(): digest(root / name.decode()) for name in names
             if name and not name.decode().startswith('bench/results/')}
    combined = hashlib.sha256()
    for name, value in sorted(files.items()):
        combined.update(name.encode() + b'\0' + bytes.fromhex(value))
    return {'checkout': str(root), 'head': git(root, 'rev-parse', 'HEAD').decode().strip(),
            'status': git(root, 'status', '--short', '--untracked-files=all').decode(),
            'source_sha256': combined.hexdigest(), 'files': files,
            'native_patch': git(root, 'diff', '--binary', 'HEAD', '--', 'src', 'include', 'cmake', 'CMakeLists.txt').decode()}


def usage():
    value = resource.getrusage(resource.RUSAGE_SELF)
    return {key: getattr(value, key) for key in ('ru_utime', 'ru_stime', 'ru_minflt', 'ru_majflt',
            'ru_inblock', 'ru_oublock', 'ru_nvcsw', 'ru_nivcsw')}


def host_state():
    raw = subprocess.check_output(['ioreg', '-r', '-c', 'IOAccelerator', '-a'])
    gpu = [{key: value for key, value in item.get('PerformanceStatistics', {}).items() if 'Utilization' in key}
           for item in plistlib.loads(raw)]
    return {'at_utc': utc(), 'load_average': list(os.getloadavg()), 'gpu_utilization': gpu,
            'swap': subprocess.check_output(['sysctl', 'vm.swapusage'], text=True).strip()}


@contextmanager
def captured_stderr(capture):
    """Capture native fprintf(stderr) into the owning sample, including raw lines."""
    sys.stderr.flush()
    previous = os.dup(2)
    with tempfile.TemporaryFile(mode='w+b') as stream:
        os.dup2(stream.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(previous, 2)
            os.close(previous)
            stream.seek(0)
            capture["raw"] = stream.read().decode(errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE / 'h2o-j5-residency-probe')
    parser.add_argument('--library', type=Path, default=BASE / 'h2o-j5-residency-native/libmetalarrow.dylib')
    parser.add_argument('--library-sha256')
    parser.add_argument('--source-sha256')
    parser.add_argument('--describe-source', action='store_true')
    parser.add_argument('--manifest', type=Path, default=Path('/private/tmp/metal-arrow-h2o-join-data/100m-manifest.json'))
    parser.add_argument('--scratch', type=Path, default=BASE / 'h2o-join-oracles')
    parser.add_argument('--out', type=Path, default=BASE / 'h2o-j5-residency-profile/peer-churn.json')
    args = parser.parse_args()
    root, library, out = args.root.resolve(strict=True), args.library.resolve(), args.out.resolve()
    snapshot = source_snapshot(root)
    if args.describe_source:
        print(json.dumps(snapshot, indent=2))
        return
    if snapshot['head'] != COMMIT or snapshot['source_sha256'] != args.source_sha256:
        parser.error('Pin the exact isolated 2036ba24 prototype source bytes with --source-sha256')
    if args.library_sha256 is None or digest(library) != args.library_sha256:
        parser.error('Pin the freshly built prototype image with --library-sha256')
    if out.exists() or out.with_suffix('.partial').exists():
        parser.error('Choose a fresh diagnostic output path')
    for name in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_POISON_FREED', 'MA_S1_POISON', 'MA_TEST_POISON_UNWRITTEN', 'PYTHONOPTIMIZE'):
        if os.environ.get(name) not in (None, '', '0'):
            parser.error('Unexpected validation/poison instrumentation: ' + name)
    # Native tracing and residency instrumentation are deliberate and recorded.
    os.environ['MA_PROBE_BATCH_TRACE'] = '1'
    os.environ['MA_PROBE_RESIDENCY'] = '0'
    os.environ['MA_MEMORY_LIMIT'] = '51539607552'
    os.environ['POLARS_MAX_THREADS'] = '20'
    sys.path[:0] = [str(root), str(root / 'python')]
    import duckdb
    import metal_arrow as ma
    import pyarrow as pa
    from bench.h2o_group_sum_replay import loaded_library
    from bench.h2o_join_allocation import ALLOCATOR_SYMBOLS, cache_snapshot
    from bench.h2o_join_materialize import code_frames
    from bench.h2o_join_pandas import arrow_code_query, duck_code_query, duck_sql, result_sources
    from bench.h2o_join_profile import StageTrace
    from bench.h2o_join_replay import ROOT, open_context, prepare_case, record
    from bench.h2o_q7_import_paired import python_identity
    from bench.h2o_run import timed
    assert ROOT.resolve() == root and Path(ma.__file__).resolve().parent == root / 'python/metal_arrow'
    # The experiment changes native code only; Python/benchmark paths stay frozen.
    for name, value in snapshot['files'].items():
        if name.startswith(('python/', 'bench/')):
            expected = hashlib.sha256(git(root, 'show', f'{COMMIT}:{name}')).hexdigest()
            if value != expected:
                raise ValueError('Prototype changed timed Python/benchmark helper: ' + name)
    assert digest(args.manifest) == PINS['manifest']
    assert digest(root / 'bench/h2o_join_materialize.py') == PINS['materializer']
    contract_path = root / 'bench/results/h2o-merged-j5-joins-pandas-m1-ultra-2026-11-07/metal-contract.json'
    assert digest(contract_path) == PINS['contract']
    contract = json.loads(contract_path.read_text())['j5-100m']
    started = utc()
    pa.set_cpu_count(20)
    left, right, oracle, info, _ = prepare_case(args.manifest, 'j5', args.scratch, out.stem)
    context, native = open_context(ma, library, symbols=ALLOCATOR_SYMBOLS, expected_sha256=args.library_sha256)
    setter = context.lib.ma_probe_set_residency
    setter.argtypes, setter.restype = [c.c_int], c.c_int
    getter = context.lib.ma_probe_residency_info
    getter.argtypes = [c.POINTER(c.c_uint64)] * 3 + [c.POINTER(c.c_uint32)] * 2
    getter.restype = c.c_int
    for name, function in (('ma_probe_set_residency', setter), ('ma_probe_residency_info', getter)):
        assert loaded_library(function) == library
        native['bindings'][name] = str(library)
        native['symbols'].append(name)
    def residency():
        count, owned, allocated = c.c_uint64(), c.c_uint64(), c.c_uint64()
        enabled, requested = c.c_uint32(), c.c_uint32()
        context.check(getter(c.byref(count), c.byref(owned), c.byref(allocated), c.byref(enabled), c.byref(requested)))
        return {'allocation_count': count.value, 'owned_capacity_bytes': owned.value,
                'set_allocated_bytes': allocated.value, 'enabled': enabled.value, 'requested': requested.value}
    def toggle(enabled):
        before = residency()
        start = time.perf_counter_ns()
        context.check(setter(int(enabled)))
        elapsed = (time.perf_counter_ns()-start)/1e6
        after = residency()
        assert after['enabled'] == int(enabled)
        return {'enabled': bool(enabled), 'ms': elapsed, 'before': before, 'after': after}
    report = {**info, 'started_at_utc': started, 'instrumentation': __doc__, 'source': snapshot,
              'python_source': python_identity(root), 'native': native, 'script_sha256': digest(__file__),
              'cycles_per_phase': 2, 'phase_modes': [False, True, False, True],
              'peer_orders': [list(row) for row in ORDERS], 'expected_full_validations': 27,
              'environment': {name: os.environ.get(name) for name in ('MA_PROBE_BATCH_TRACE', 'MA_PROBE_RESIDENCY', 'MA_MEMORY_LIMIT', 'POLARS_MAX_THREADS')},
              'timing_policy': 'Instrumented complete pandas calls; residency toggle and allocator snapshots outside call timers; no official medians',
              'start_host': host_state(), 'warmups': {}, 'phases': []}
    out.parent.mkdir(parents=True, exist_ok=True)
    def save(final=False):
        partial = out.with_suffix('.partial')
        partial.write_text(json.dumps(report, indent=2)+'\n')
        if final:
            partial.replace(out)
    setup = report['setup']
    setup['duckdb_connect_ms'], connection = timed(lambda: duckdb.connect(':memory:', config={'threads': '20'}))
    setup['duckdb_plan_prepare_ms'], frames = timed(lambda: code_frames(left, right, info['key']))
    for side, frame in zip(('left', 'right'), frames):
        connection.register('h2o_join_'+side, frame)
    sql = duck_sql(left, right, info['key'], info['how'])
    plan = '\n'.join(row[1] for row in connection.execute('EXPLAIN '+sql).fetchall())
    assert plan.count('PANDAS_SCAN') >= 2 and connection.execute("SELECT current_setting('threads')").fetchall()[0][0] == 20
    report.update(duckdb_sql=sql, duckdb_plan=plan, duckdb_threads=20)
    sources = result_sources(left, right, info['key'])
    diagnostics = {'duckdb': {}, 'pyarrow': {}}
    calls = {
        'metal': lambda: ma.join_unique(left, right, on='id3', how='inner', execution='gpu', output='pandas'),
        'duckdb': lambda: duck_code_query(connection, left, right, 'id3', 'inner', sources, diagnostics['duckdb'], sql),
        'pyarrow': lambda: arrow_code_query(left, right, 'id3', 'inner', sources, diagnostics['pyarrow']),
    }
    def sample(arm):
        if arm != 'metal':
            return record(calls[arm], oracle, diagnostics=diagnostics[arm])
        cache_before, residency_before, stages = cache_snapshot(ma), residency(), {}
        def instrumented():
            before_usage = usage()
            start = time.perf_counter_ns()
            with StageTrace(context, ('import_chunked', 'release')) as imports, \
                 StageTrace(context.lib, ('ma_chunked_inner_gather_i32_writable',)) as native_trace, \
                 StageTrace(ma._join, ('_pandas_keys', '_fixed_payloads', '_writable_numpy')) as python_trace:
                answer = calls[arm]()
            wall = (time.perf_counter_ns()-start)/1e6
            stages.update(wall_ms=wall, imports=imports.summary(wall)['functions'],
                          native=native_trace.summary(wall)['functions'], python=python_trace.summary(wall)['functions'],
                          usage_delta={key: value-before_usage[key] for key, value in usage().items()})
            return answer
        capture = {}
        try:
            with captured_stderr(capture):
                result = record(instrumented, oracle, module=ma, contract=contract)
        except BaseException:
            report['failed_native_stderr'] = capture.get('raw', '')
            raise
        raw = capture['raw']
        report['last_native_stderr'] = raw
        traces = []
        other = []
        for line in raw.splitlines():
            if line.startswith('MA_PROBE_BATCH '):
                traces.append(json.loads(line[len('MA_PROBE_BATCH '):]))
            else:
                other.append(line)
        result.update(stages=stages, cache_before_record=cache_before, cache_after_record=cache_snapshot(ma),
                      residency_before_record=residency_before, residency_after_record=residency(),
                      batch_traces=traces, native_stderr=raw, other_native_stderr=other)
        if len(traces) != 3:
            report['failed_native_sample'] = result
            raise RuntimeError(f'Expected all three J5 command-buffer traces; observed {len(traces)}')
        assert sum(trace['dispatches'] for trace in traces) == 7
        for trace in traces:
            assert trace['pid'] == os.getpid() and trace['status'] == 4
            for key in ('residency_prepare_ms', 'host_commit_ms', 'host_wait_ms', 'host_total_ms',
                        'driver_ms', 'gpu_ms', 'driver_to_gpu_ms', 'kernel_start_s', 'kernel_end_s', 'gpu_start_s', 'gpu_end_s'):
                assert math.isfinite(trace[key]), (key, trace[key])
        return result
    try:
        report['initial_toggle'] = toggle(False)
        save()
        for arm in ('metal', 'duckdb', 'pyarrow'):
            report['warmups'][arm] = sample(arm)
            save()
            print(json.dumps({'warmup': arm, 'ms': report['warmups'][arm]['ms']}), flush=True)
        for mode in (False, True, False, True):
            phase = {'started_at_utc': utc(), 'start_host': host_state(), 'toggle': toggle(mode), 'cycles': []}
            report['phases'].append(phase)
            save()
            for order in ORDERS:
                cycle = {'order': list(order), 'arms': {}}
                phase['cycles'].append(cycle)
                for arm in order:
                    cycle['arms'][arm] = sample(arm)
                    save()
                    item = cycle['arms'][arm]
                    print(json.dumps({'phase': len(report['phases']), 'residency': mode,
                                      'cycle': len(phase['cycles']), 'arm': arm, 'ms': item['ms'],
                                      **({'counters': item['counters'], 'batch_traces': item['batch_traces'],
                                          'residency_state': item['residency_after_record']} if arm == 'metal' else {})}), flush=True)
            phase.update(completed_at_utc=utc(), end_host=host_state())
            save()
        report['cleanup_toggle'] = toggle(False)
        report['completed_full_validations'] = len(report['warmups']) + sum(len(cycle['arms']) for phase in report['phases'] for cycle in phase['cycles'])
        assert report['completed_full_validations'] == report['expected_full_validations']
        assert source_snapshot(root)['source_sha256'] == snapshot['source_sha256']
        assert digest(library) == args.library_sha256
        assert digest(__file__) == report['script_sha256']
        report.update(completed_at_utc=utc(), end_host=host_state())
        save(final=True)
        print('COMPLETE: 27 fully validated instrumented outputs', flush=True)
    except BaseException as error:
        report['failure'] = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()}
        save()
        raise
    finally:
        try:
            setter(0)
        finally:
            connection.close()


if __name__ == '__main__':
    main()
