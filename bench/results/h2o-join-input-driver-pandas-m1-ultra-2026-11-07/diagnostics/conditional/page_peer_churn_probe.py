"""Instrumented page-metadata-gated idle-cache discard under CPU-peer churn.

Every complete output, cold call, transition and slow sample is retained. Copy
lanes stay four and output prefault stays off. Mode two queries eight interior
pages of owned cached Metal buffers of at least 256 MiB, and resets storage only
when at least two pages explicitly report PAGED_OUT and all eight observations
are known and successful. Failed or ambiguous queries skip the reset. All actual
metadata queries, state changes, copies and diagnostic traces remain inside the
complete join timer. Control setters/counter resets and host/cache observations
stay outside and record their own costs. API observations do not establish a
particular OS mechanism or guarantee a later physical residency state.
"""
import argparse
from contextlib import contextmanager
import ctypes as c
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import re
import resource
import subprocess
import sys
import tempfile
import time
import traceback

BASE = Path('/Users/tunguz/Programming/metal-arrow/.build')
COMMIT = 'c93d16a3fa183c3276f986707c9eb4062cc52a5a'
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'src', 'include',
                'python', 'tests', 'bench', 'third_party')
PINS = {
    'manifest_10m': '68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34',
    'manifest_100m': '59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6',
    'contract': 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac',
    'materializer': '9540e25029d8f700773dc1ee3a42316050722b2e7a131a45bb096b938dcd4307',
    'metallib': 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294',
}
ORDERS = (('duckdb', 'pyarrow', 'metal'), ('pyarrow', 'duckdb', 'metal'))
DEFAULT_PHASES = (0, 2, 0, 2)
DISCARD_COUNTERS = ('attempts', 'completed', 'capacity_bytes', 'elapsed_ns', 'before_nonvolatile',
                    'empty_previous_nonvolatile', 'empty_observed', 'restore_previous_empty',
                    'after_nonvolatile', 'failures')
DISCARD_STATES = DISCARD_COUNTERS[4:9]
PAGE_COUNTERS = ('eligible', 'queries', 'present', 'paged_out', 'other', 'query_failures',
                 'query_ns', 'triggered', 'skipped', 'below_threshold')
PAGE_MIN_CAPACITY = 268435456
PAGE_SAMPLES = 8
PAGE_MIN_PAGED_OUT = 2
PAGE_PRESENT = 0x1
PAGE_PAGED_OUT = 0x10
PAGE_ALLOWED_MASK = 0x3d
BATCH_FIELDS = ('host_commit_ms', 'host_wait_ms', 'host_total_ms', 'driver_ms',
                'gpu_ms', 'driver_to_gpu_ms', 'kernel_start_s', 'kernel_end_s',
                'gpu_start_s', 'gpu_end_s')


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def source_snapshot(root):
    names = git(root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard',
                '--', *SOURCE_PATHS).split(b'\0')
    names = sorted({name.decode() for name in names if name
                    and not name.decode().startswith('bench/results/')})
    files = {name: digest(root / name) for name in names}
    combined = hashlib.sha256()
    for name, value in files.items():
        combined.update(name.encode() + b'\0' + bytes.fromhex(value))
    untracked = git(root, 'ls-files', '-z', '--others', '--exclude-standard',
                    '--', *SOURCE_PATHS).split(b'\0')
    return {'checkout': str(root), 'head': git(root, 'rev-parse', 'HEAD').decode().strip(),
            'status': git(root, 'status', '--short', '--untracked-files=all').decode(),
            'source_paths': list(SOURCE_PATHS), 'source_file_count': len(files),
            'source_sha256': combined.hexdigest(), 'files': files,
            'native_patch': git(root, 'diff', '--binary', 'HEAD', '--',
                                'src', 'include', 'cmake', 'CMakeLists.txt',
                                'CMakePresets.json', 'third_party').decode(),
            'untracked_source': {name.decode(): (root / name.decode()).read_text()
                                 for name in untracked if name
                                 and not name.decode().startswith('bench/results/')}}


def usage():
    value = resource.getrusage(resource.RUSAGE_SELF)
    return {key: getattr(value, key) for key in (
        'ru_utime', 'ru_stime', 'ru_minflt', 'ru_majflt', 'ru_inblock',
        'ru_oublock', 'ru_nvcsw', 'ru_nivcsw')}


def host_state():
    raw = subprocess.check_output(['ioreg', '-r', '-c', 'IOAccelerator', '-a'])
    gpu = [{key: value for key, value in item.get('PerformanceStatistics', {}).items()
            if 'Utilization' in key} for item in plistlib.loads(raw)]
    vm = subprocess.check_output(['vm_stat'], text=True)
    match = re.search(r'page size of (\d+) bytes', vm)
    counters = {key.strip().strip('"'): int(value)
                for key, value in re.findall(r'^([^:\n]+):\s*(\d+)\.', vm, re.M)}
    return {'at_utc': utc(), 'load_average': list(os.getloadavg()),
            'gpu_utilization': gpu,
            'swap': subprocess.check_output(['sysctl', 'vm.swapusage'], text=True).strip(),
            'process_resident_bytes': 1024 * int(subprocess.check_output(
                ['ps', '-o', 'rss=', '-p', str(os.getpid())], text=True).strip()),
            'process_max_resident_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'vm_stat': {'page_size_bytes': int(match.group(1)) if match else None,
                        'counters': counters, 'raw': vm}}


@contextmanager
def captured_stderr(capture):
    """Capture all native stderr, including deliberately emitted JSON traces."""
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
            capture['raw'] = stream.read().decode(errors='replace')


def parse_phase(value):
    if value not in ('off', 'conditional', '0', '2'):
        raise argparse.ArgumentTypeError('A page-discard phase is off/conditional or 0/2')
    return 2 if value in ('conditional', '2') else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run without -O/-OO so source, mode, counter and validation assertions stay enabled')
    parser.add_argument('--root', type=Path, default=BASE / 'h2o-join-overhead-page-probe')
    parser.add_argument('--library', type=Path, default=BASE / 'h2o-join-overhead-page-probe-native/libmetalarrow.dylib')
    parser.add_argument('--library-sha256')
    parser.add_argument('--source-sha256')
    parser.add_argument('--describe-source', action='store_true')
    parser.add_argument('--describe-plan', action='store_true')
    parser.add_argument('--query', choices=('j2', 'j4', 'j5'), default='j4')
    parser.add_argument('--phase', action='append', type=parse_phase,
                        help='Repeat 0(off)/2(conditional); default 0,2,0,2')
    parser.add_argument('--manifest', type=Path, default=Path('/private/tmp/metal-arrow-h2o-join-data/100m-manifest.json'))
    parser.add_argument('--scratch', type=Path, default=BASE / 'h2o-join-oracles')
    parser.add_argument('--out', type=Path, required=False)
    args = parser.parse_args()
    phases = args.phase or list(DEFAULT_PHASES)
    expected = 3 + len(phases) * len(ORDERS) * 3
    if args.describe_plan:
        print(json.dumps({'query': args.query, 'phases': [
            {'copy_lanes': 4, 'prefault_workers': 0, 'cache_discard': discard} for discard in phases],
            'orders_per_phase': ORDERS, 'warmups': ['metal', 'duckdb', 'pyarrow'],
            'expected_full_validations': expected}, indent=2))
        return
    root, library = args.root.resolve(strict=True), args.library.resolve()
    snapshot = source_snapshot(root)
    if args.describe_source:
        print(json.dumps(snapshot, indent=2))
        return
    if not args.out:
        parser.error('Choose a fresh explicit --out path')
    out = args.out.resolve()
    if snapshot['head'] != COMMIT or snapshot['source_sha256'] != args.source_sha256:
        parser.error('Pin the exact isolated c93d16a prototype source with --source-sha256')
    if args.library_sha256 is None or digest(library) != args.library_sha256:
        parser.error('Pin the freshly built prototype image with --library-sha256')
    metallib = library.parent / 'kernels/metal_arrow.metallib'
    if digest(metallib) != PINS['metallib']:
        parser.error('This diagnostic must retain the unchanged Metal kernels')
    if out.exists() or out.with_suffix('.partial').exists():
        parser.error('Choose a fresh diagnostic output path')
    for name in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_POISON_FREED',
                 'MA_S1_POISON', 'MA_TEST_POISON_UNWRITTEN', 'PYTHONOPTIMIZE', 'MA_PROBE_CACHE_DISCARD'):
        if os.environ.get(name) not in (None, '', '0'):
            parser.error('Unexpected validation/poison instrumentation: ' + name)
    os.environ['MA_PROBE_BATCH_TRACE'] = '1'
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
    for name, value in snapshot['files'].items():
        if name.startswith(('python/', 'bench/', 'third_party/')):
            expected_sha = hashlib.sha256(git(root, 'show', f'{COMMIT}:{name}')).hexdigest()
            if value != expected_sha:
                raise ValueError('Prototype changed a frozen Python/benchmark/dependency file: ' + name)
    manifest = json.loads(args.manifest.read_text())
    assert digest(args.manifest) == PINS['manifest_' + manifest['tier']]
    assert digest(root / 'bench/h2o_join_materialize.py') == PINS['materializer']
    contract_path = root / 'bench/results/h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07/metal-contract.json'
    assert digest(contract_path) == PINS['contract']
    contract = json.loads(contract_path.read_text())[args.query + '-' + manifest['tier']]
    started = utc()
    pa.set_cpu_count(20)
    left, right, oracle, info, _ = prepare_case(args.manifest, args.query, args.scratch, out.stem)
    context, native = open_context(ma, library, symbols=ALLOCATOR_SYMBOLS,
                                   expected_sha256=args.library_sha256)
    specifications = (
        ('ma_probe_set_cache_discard', [c.c_uint32]),
        ('ma_probe_page_info', [c.POINTER(c.c_uint64), c.c_uint64]),
        ('ma_probe_set_cache_discard_failure', [c.c_uint32]),
        ('ma_probe_cache_discard_failure_info', [c.POINTER(c.c_uint32)]),
        ('ma_probe_cache_discard_info', [c.POINTER(c.c_uint32), c.POINTER(c.c_uint64), c.c_uint64]),
        ('ma_probe_set_copy_lanes', [c.c_uint32]),
        ('ma_probe_copy_lanes_info', [c.POINTER(c.c_uint32)] * 2),
        ('ma_probe_set_output_prefault', [c.c_uint32]),
        ('ma_probe_output_prefault_info', [c.POINTER(c.c_uint32),
                                         c.POINTER(c.c_uint64), c.POINTER(c.c_uint64)]),
    )
    api = {}
    for name, signature in specifications:
        function = getattr(context.lib, name)
        function.argtypes, function.restype = signature, c.c_int
        assert loaded_library(function) == library
        native['bindings'][name] = str(library)
        native['symbols'].append(name)
        api[name] = function

    def mode_state():
        copy, used, prefault = c.c_uint32(), c.c_uint32(), c.c_uint32()
        calls, pages, discard, failure = c.c_uint64(), c.c_uint64(), c.c_uint32(), c.c_uint32()
        discard_counts = (c.c_uint64 * len(DISCARD_COUNTERS))()
        page_counts = (c.c_uint64 * len(PAGE_COUNTERS))()
        context.check(api['ma_probe_copy_lanes_info'](c.byref(copy), c.byref(used)))
        context.check(api['ma_probe_output_prefault_info'](c.byref(prefault), c.byref(calls), c.byref(pages)))
        context.check(api['ma_probe_cache_discard_info'](c.byref(discard), discard_counts, len(DISCARD_COUNTERS)))
        context.check(api['ma_probe_cache_discard_failure_info'](c.byref(failure)))
        context.check(api['ma_probe_page_info'](page_counts, len(PAGE_COUNTERS)))
        return {'cache_discard': discard.value, 'cache_discard_failure_stage': failure.value,
                'cache_discard_counters': dict(zip(DISCARD_COUNTERS, discard_counts)),
                'page_counters': dict(zip(PAGE_COUNTERS, page_counts)),
                'copy_lanes': copy.value, 'max_copy_lanes_since_set': used.value,
                'prefault_workers': prefault.value, 'prefault_calls_since_set': calls.value,
                'prefault_pages_since_set': pages.value}

    def toggle(discard):
        copy, prefault = 4, 0
        before = mode_state()
        start = time.perf_counter_ns()
        context.check(api['ma_probe_set_copy_lanes'](copy))
        context.check(api['ma_probe_set_output_prefault'](prefault))
        context.check(api['ma_probe_set_cache_discard_failure'](0))
        context.check(api['ma_probe_set_cache_discard'](discard))
        elapsed = (time.perf_counter_ns() - start) / 1e6
        after = mode_state()
        assert (after['copy_lanes'], after['prefault_workers'], after['cache_discard']) == (copy, prefault, discard)
        assert after['cache_discard_failure_stage'] == 0
        assert all(value == 0 for value in after['cache_discard_counters'].values())
        assert all(value == 0 for value in after['page_counters'].values())
        assert after['max_copy_lanes_since_set'] == after['prefault_calls_since_set'] == after['prefault_pages_since_set'] == 0
        return {'copy_lanes': copy, 'prefault_workers': prefault, 'cache_discard': discard, 'ms': elapsed,
                'before': before, 'after': after}

    report = {**info, 'started_at_utc': started, 'instrumentation': __doc__, 'source': snapshot,
              'python_source': python_identity(root), 'native': native,
              'metallib_sha256': digest(metallib), 'script_sha256': digest(__file__),
              'phase_modes': [{'copy_lanes': 4, 'prefault_workers': 0, 'cache_discard': discard} for discard in phases],
              'discard_counter_order': list(DISCARD_COUNTERS), 'page_counter_order': list(PAGE_COUNTERS),
              'page_policy': {'mode': 2, 'min_capacity_bytes': PAGE_MIN_CAPACITY, 'samples': PAGE_SAMPLES,
                              'min_paged_out': PAGE_MIN_PAGED_OUT, 'kern_success': 0,
                              'present_bit': PAGE_PRESENT, 'paged_out_bit': PAGE_PAGED_OUT,
                              'allowed_disposition_mask': PAGE_ALLOWED_MASK,
                              'unknown_or_failure': 'skip buffer',
                              'sampling': 'floor_to_actual_page(host + floor(capacity * (i+1) / 9)), i=0..7; interior pages'},
              'cycles_per_phase': len(ORDERS), 'peer_orders': [list(row) for row in ORDERS],
              'expected_full_validations': expected,
              'environment': {name: os.environ.get(name) for name in (
                  'MA_PROBE_BATCH_TRACE', 'MA_MEMORY_LIMIT', 'POLARS_MAX_THREADS')},
              'timing_policy': 'Instrumented complete pandas calls; all actual snapshot copies, page-metadata queries and conditional cached-buffer discard/reactivation work inside call; policy toggles, unchanged-policy copy-counter resets, phase host observations and allocator snapshots outside call timers; no official benchmark medians',
              'start_host': host_state(), 'warmups': {}, 'phases': []}
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(final=False):
        partial = out.with_suffix('.partial')
        partial.write_text(json.dumps(report, indent=2) + '\n')
        if final:
            partial.replace(out)

    setup = report['setup']
    setup['duckdb_connect_ms'], connection = timed(lambda: duckdb.connect(':memory:', config={'threads': '20'}))
    setup['duckdb_plan_prepare_ms'], frames = timed(lambda: code_frames(left, right, info['key']))
    for side, frame in zip(('left', 'right'), frames):
        connection.register('h2o_join_' + side, frame)
    sql = duck_sql(left, right, info['key'], info['how'])
    plan = '\n'.join(row[1] for row in connection.execute('EXPLAIN ' + sql).fetchall())
    assert plan.count('PANDAS_SCAN') >= 2
    assert connection.execute("SELECT current_setting('threads')").fetchall()[0][0] == 20
    report.update(duckdb_sql=sql, duckdb_plan=plan, duckdb_threads=20)
    sources = result_sources(left, right, info['key'])
    diagnostics = {'duckdb': {}, 'pyarrow': {}}
    calls = {
        'metal': lambda: ma.join_unique(left, right, on=info['key'], how=info['how'], execution='gpu', output='pandas'),
        'duckdb': lambda: duck_code_query(connection, left, right, info['key'], info['how'], sources, diagnostics['duckdb'], sql),
        'pyarrow': lambda: arrow_code_query(left, right, info['key'], info['how'], sources, diagnostics['pyarrow']),
    }

    def sample(arm):
        if arm != 'metal':
            return record(calls[arm], oracle, diagnostics=diagnostics[arm])
        reset_before = mode_state()
        reset_start = time.perf_counter_ns()
        context.check(api['ma_probe_set_copy_lanes'](reset_before['copy_lanes']))
        reset_ms = (time.perf_counter_ns() - reset_start) / 1e6
        mode_before = mode_state()
        assert mode_before == {**reset_before, 'max_copy_lanes_since_set': 0}
        cache_before, stages = cache_snapshot(ma), {}

        def instrumented():
            before_usage = usage()
            start = time.perf_counter_ns()
            with StageTrace(context, ('import_chunked', 'release')) as imports, \
                 StageTrace(context.lib, ('ma_chunked_inner_gather_i32_writable',)) as native_trace, \
                 StageTrace(ma._join, ('_pandas_keys', '_fixed_payloads', '_writable_numpy')) as python_trace:
                answer = calls[arm]()
            wall = (time.perf_counter_ns() - start) / 1e6
            stages.update(wall_ms=wall, imports=imports.summary(wall)['functions'],
                          native=native_trace.summary(wall)['functions'],
                          python=python_trace.summary(wall)['functions'],
                          usage_delta={key: value - before_usage[key] for key, value in usage().items()})
            return answer

        capture = {}
        try:
            with captured_stderr(capture):
                result = record(instrumented, oracle, module=ma, contract=contract)
        except BaseException:
            report['failed_native_stderr'] = capture.get('raw', '')
            raise
        raw = capture['raw']
        batches, prefaults, page_traces, other = [], [], [], []
        for line in raw.splitlines():
            if line.startswith('MA_PROBE_BATCH '):
                batches.append(json.loads(line[len('MA_PROBE_BATCH '):]))
            elif line.startswith('MA_PROBE_PAGE '):
                page_traces.append(json.loads(line[len('MA_PROBE_PAGE '):]))
            elif line.startswith('MA_PROBE_PREFAULT '):
                prefaults.append(json.loads(line[len('MA_PROBE_PREFAULT '):]))
            else:
                other.append(line)
        after = mode_state()
        discard_delta = {key: after['cache_discard_counters'][key] - mode_before['cache_discard_counters'][key]
                         for key in DISCARD_COUNTERS}
        page_delta = {key: after['page_counters'][key] - mode_before['page_counters'][key]
                      for key in PAGE_COUNTERS}
        result.update(stages=stages, cache_before_record=cache_before,
                      cache_after_record=cache_snapshot(ma), mode_before_record=mode_before,
                      mode_after_record=after, batch_traces=batches, prefault_traces=prefaults,
                      cache_discard_delta=discard_delta, cache_discard_ms=discard_delta['elapsed_ns'] / 1e6,
                      page_delta=page_delta, page_query_ms=page_delta['query_ns'] / 1e6,
                      page_policy_ms=(discard_delta['elapsed_ns'] + page_delta['query_ns']) / 1e6,
                      page_traces=page_traces,
                      copy_counter_reset={'ms': reset_ms, 'before': reset_before,
                                          'after': mode_before},
                      native_stderr=raw, other_native_stderr=other)
        report['last_native_sample'] = result
        assert mode_before['copy_lanes'] == after['copy_lanes'] == 4
        assert mode_before['prefault_workers'] == after['prefault_workers'] == 0
        assert mode_before['cache_discard'] == after['cache_discard']
        assert mode_before['cache_discard_failure_stage'] == after['cache_discard_failure_stage'] == 0
        assert all(isinstance(value, int) and value >= 0 for value in (*discard_delta.values(), *page_delta.values()))
        if not mode_before['cache_discard']:
            assert all(value == 0 for value in (*discard_delta.values(), *page_delta.values())), 'Disabled policy did work'
            assert not page_traces, 'Disabled policy emitted metadata-query events'
            result['page_decisions'] = []
        else:
            completed = discard_delta['completed']
            assert mode_before['cache_discard'] == 2
            assert discard_delta['attempts'] == completed == page_delta['triggered']
            assert completed <= page_delta['eligible'] <= result['counters']['cached_reuses']
            assert page_delta['eligible'] + page_delta['below_threshold'] == result['counters']['cached_reuses']
            assert page_delta['eligible'] == page_delta['triggered'] + page_delta['skipped']
            assert page_delta['queries'] == PAGE_SAMPLES * page_delta['eligible']
            assert page_delta['queries'] == sum(page_delta[key] for key in ('present', 'paged_out', 'other', 'query_failures'))
            assert len(page_traces) == page_delta['eligible']
            traced = {key: 0 for key in ('present', 'paged_out', 'other', 'query_failures', 'query_ns', 'triggered')}
            triggered_capacity = 0
            decisions = []
            result['page_decisions'] = decisions
            for event in page_traces:
                assert event['capacity_bytes'] >= PAGE_MIN_CAPACITY
                page_size = event['page_size']
                assert page_size == report['start_host']['vm_stat']['page_size_bytes'] == 16384
                assert event['capacity_bytes'] % page_size == 0
                host_offset = event['host_page_offset']
                assert isinstance(host_offset, int) and 0 <= host_offset < page_size
                expected_offsets = [((host_offset + event['capacity_bytes'] * (index + 1) // 9) // page_size)
                                    * page_size - host_offset for index in range(PAGE_SAMPLES)]
                assert event['offsets'] == expected_offsets and len(set(event['offsets'])) == PAGE_SAMPLES
                assert all(0 < offset < event['capacity_bytes'] - page_size
                           and (offset + host_offset) % page_size == 0 for offset in event['offsets'])
                assert len(event['statuses']) == len(event['dispositions']) == PAGE_SAMPLES
                observed = {key: 0 for key in ('present', 'paged_out', 'other', 'query_failures')}
                for status, disposition in zip(event['statuses'], event['dispositions']):
                    assert isinstance(status, int) and not isinstance(status, bool)
                    assert isinstance(disposition, int) and not isinstance(disposition, bool)
                    state = disposition & (PAGE_PRESENT | PAGE_PAGED_OUT)
                    if status != 0:
                        kind = 'query_failures'
                    elif disposition & ~PAGE_ALLOWED_MASK or state not in (PAGE_PRESENT, PAGE_PAGED_OUT):
                        kind = 'other'
                    else:
                        kind = 'present' if state == PAGE_PRESENT else 'paged_out'
                    observed[kind] += 1
                assert all(event[key] == value for key, value in observed.items())
                triggered = not observed['other'] and not observed['query_failures'] and observed['paged_out'] >= PAGE_MIN_PAGED_OUT
                assert isinstance(event['triggered'], bool) and event['triggered'] == triggered
                assert isinstance(event['query_ns'], int) and not isinstance(event['query_ns'], bool) and event['query_ns'] >= 0
                decision = ('query_failure_skip' if observed['query_failures'] else
                            'ambiguous_metadata_skip' if observed['other'] else
                            'reset' if triggered else 'insufficient_paged_out_skip')
                decisions.append({'event_index': len(decisions), 'queried_samples': PAGE_SAMPLES,
                                  'decision': decision, 'capacity_bytes': event['capacity_bytes'],
                                  'query_ns': event['query_ns'], **observed, 'triggered': triggered})
                for key in traced:
                    traced[key] += int(event[key])
                if triggered:
                    triggered_capacity += event['capacity_bytes']
            assert all(traced[key] == page_delta[key] for key in traced)
            assert triggered_capacity == discard_delta['capacity_bytes']
            assert all(discard_delta[key] == completed for key in DISCARD_STATES)
            assert discard_delta['failures'] == 0
            assert completed == 0 or (discard_delta['capacity_bytes'] > 0 and discard_delta['elapsed_ns'] > 0)
            assert discard_delta['capacity_bytes'] % 16384 == 0
            assert discard_delta['capacity_bytes'] >= completed * PAGE_MIN_CAPACITY
            policy_ms = (discard_delta['elapsed_ns'] + page_delta['query_ns']) / 1e6
            assert policy_ms <= stages['wall_ms'] + 0.001
            assert policy_ms <= (stages['imports']['import_chunked']['inclusive_ms']
                                  + stages['native']['ma_chunked_inner_gather_i32_writable']['inclusive_ms'] + 0.01)
        assert len(batches) == 3 and len(prefaults) == 1, 'Incomplete command-buffer/prefault trace'
        assert sum(row['dispatches'] for row in batches) == contract['counters']['gpu_dispatches']
        for row in batches:
            assert row['pid'] == os.getpid() and row['status'] == 4
            assert row['first_kernel']
            assert all(math.isfinite(row[key]) for key in BATCH_FIELDS)
            assert all(row[key] >= 0 for key in ('host_commit_ms', 'host_wait_ms', 'host_total_ms', 'driver_ms', 'gpu_ms'))
        assert math.isclose(sum(row['gpu_ms'] for row in batches), result['counters']['gpu_time_ns'] / 1e6, abs_tol=0.01)
        event = prefaults[0]
        assert event['requested_workers'] == mode_before['prefault_workers'] == after['prefault_workers']
        assert after['copy_lanes'] == mode_before['copy_lanes']
        assert after['max_copy_lanes_since_set'] == after['copy_lanes']
        assert after['prefault_calls_since_set'] - mode_before['prefault_calls_since_set'] == 1
        assert after['prefault_pages_since_set'] - mode_before['prefault_pages_since_set'] == event['pages']
        assert math.isfinite(event['ms']) and event['ms'] >= 0
        assert all(event[key] >= 0 for key in ('buffers', 'logical_bytes', 'touched_bytes', 'pages', 'effective_workers'))
        if event['requested_workers'] == 0:
            assert all(event[key] == 0 for key in ('buffers', 'logical_bytes', 'touched_bytes', 'pages', 'effective_workers'))
        else:
            assert 0 < event['effective_workers'] <= event['requested_workers']
            assert event['buffers'] > 0 and event['logical_bytes'] > 0 and event['pages'] > 0
        return result

    try:
        report['initial_toggle'] = toggle(phases[0])
        save()
        for arm in ('metal', 'duckdb', 'pyarrow'):
            report['warmups'][arm] = sample(arm)
            save()
            print(json.dumps({'warmup': arm, 'ms': report['warmups'][arm]['ms']}), flush=True)
        for discard in phases:
            phase = {'started_at_utc': utc(), 'start_host': host_state(),
                     'toggle': toggle(discard), 'cycles': []}
            report['phases'].append(phase)
            save()
            for order in ORDERS:
                cycle = {'order': list(order), 'arms': {}}
                phase['cycles'].append(cycle)
                for arm in order:
                    cycle['arms'][arm] = sample(arm)
                    save()
                    item = cycle['arms'][arm]
                    print(json.dumps({'phase': len(report['phases']), 'copy_lanes': 4,
                                      'prefault_workers': 0, 'cache_discard': discard, 'cycle': len(phase['cycles']),
                                      'arm': arm, 'ms': item['ms'],
                                      **({'counters': item['counters'], 'mode_state': item['mode_after_record'],
                                          'batch_traces': item['batch_traces'],
                                          'prefault_traces': item['prefault_traces'],
                                          'cache_discard_delta': item['cache_discard_delta'],
                                          'page_delta': item['page_delta']}
                                         if arm == 'metal' else {})}), flush=True)
            phase.update(completed_at_utc=utc(), end_host=host_state())
            save()
        report['cleanup_toggle'] = toggle(0)
        report['completed_full_validations'] = len(report['warmups']) + sum(
            len(cycle['arms']) for phase in report['phases'] for cycle in phase['cycles'])
        assert report['completed_full_validations'] == expected
        assert source_snapshot(root)['source_sha256'] == snapshot['source_sha256']
        assert digest(library) == args.library_sha256 and digest(metallib) == PINS['metallib']
        assert digest(__file__) == report['script_sha256']
        report.update(completed_at_utc=utc(), end_host=host_state())
        save(final=True)
        print(f'COMPLETE: {expected} fully validated instrumented outputs', flush=True)
    except BaseException as error:
        report['failure'] = {'type': type(error).__name__, 'message': str(error),
                             'traceback': traceback.format_exc()}
        save()
        raise
    finally:
        try:
            api['ma_probe_set_cache_discard_failure'](0)
            api['ma_probe_set_cache_discard'](0)
            api['ma_probe_set_copy_lanes'](4)
            api['ma_probe_set_output_prefault'](0)
        finally:
            connection.close()


if __name__ == '__main__':
    main()
