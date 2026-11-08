"""Audit a complete isolated peer-churn receipt without loading native code.

Every expected warmup/cycle/output is checked. This verifies saved evidence,
not the already-released DataFrames a second time. Large fixtures are checked
through their pinned manifest; this audit does not reread multi-GB inputs.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys


BASE = Path('/Users/tunguz/Programming/metal-arrow/.build')
COMMIT = 'c93d16a3fa183c3276f986707c9eb4062cc52a5a'
CONTRACT_SHA = 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac'
METALLIB_SHA = 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
MANIFESTS = {'10m': '68bdc53c23328b03dac8d623cf3e5768460502baa6ff2cf89f5a0f42f4d3ff34',
             '100m': '59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6'}
ORDERS = [['duckdb', 'pyarrow', 'metal'], ['pyarrow', 'duckdb', 'metal']]
BATCH_FIELDS = ('host_commit_ms', 'host_wait_ms', 'host_total_ms', 'driver_ms',
                'gpu_ms', 'driver_to_gpu_ms', 'kernel_start_s', 'kernel_end_s',
                'gpu_start_s', 'gpu_end_s')
METRICS = ('whole_ms', 'import_ms', 'native_ms', 'prefault_ms', 'driver_ms',
           'gpu_ms', 'system_cpu_ms', 'minor_faults')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def finite(value, label, nonnegative=True):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (not nonnegative or value >= 0), label)


def phase_arg(value):
    try:
        copy, prefault = map(int, value.split(':'))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('Use COPY_LANES:PREFAULT_WORKERS') from None
    if copy not in (1, 2, 4, 8) or prefault not in (0, 1, 4):
        raise argparse.ArgumentTypeError('Copy lanes 1/2/4/8; prefault workers 0/1/4')
    return {'copy_lanes': copy, 'prefault_workers': prefault}


def audit_pins(report, probe_script, qualification_path):
    source = report['source']
    root = Path(source['checkout']).resolve(strict=True)
    require(source['head'] == COMMIT == git(root, 'rev-parse', 'HEAD').decode().strip(), 'Source base differs')
    files = source['files']
    require(source['source_file_count'] == len(files), 'Source file count differs')
    actual_names = git(root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard',
                       '--', *source['source_paths']).split(b'\0')
    actual_names = {name.decode() for name in actual_names if name
                    and not name.decode().startswith('bench/results/')}
    require(actual_names == set(files), 'Source inventory differs')
    combined = hashlib.sha256()
    for name, sha in sorted(files.items()):
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root) and digest(path) == sha, 'Source hash differs: ' + name)
        combined.update(name.encode() + b'\0' + bytes.fromhex(sha))
        if name.startswith(('python/', 'bench/', 'third_party/')):
            require(hashlib.sha256(git(root, 'show', f'{COMMIT}:{name}')).hexdigest() == sha,
                    'Frozen Python/benchmark/dependency changed: ' + name)
    require(combined.hexdigest() == source['source_sha256'], 'Combined source hash differs')
    require(git(root, 'diff', '--binary', 'HEAD', '--', 'src', 'include', 'cmake',
                'CMakeLists.txt', 'CMakePresets.json', 'third_party').decode() == source['native_patch'],
            'Native patch differs')
    require(digest(probe_script) == report['script_sha256'], 'Probe script hash differs')
    native = report['native']
    library = Path(native['library']).resolve(strict=True)
    require(digest(library) == native['library_sha256'] and native['context_is_metal'], 'Native image/path differs')
    qualification = json.loads(qualification_path.read_text())
    require(qualification['head'] == COMMIT
            and qualification['library_sha256'] == native['library_sha256']
            and qualification['source_snapshot_sha256'] == source['source_sha256']
            and qualification['metallib_sha256'] == report['metallib_sha256'],
            'Diagnostic does not match the qualified source/native image')
    require(all(row['passed'] > 0 and row['failed'] == 0 for row in qualification['qualification']),
            'Native qualification did not pass')
    for name, sha in qualification['frozen_source_files'].items():
        require(files[name] == sha, 'Qualified source differs: ' + name)
    require(all(Path(value).resolve() == library for value in native['bindings'].values()), 'Native symbol image differs')
    require(set(native['symbols']) == set(native['bindings']), 'Native symbol inventory differs')
    require(digest(library.parent / 'kernels/metal_arrow.metallib') == report['metallib_sha256'] == METALLIB_SHA,
            'Metal kernel image differs')
    contract_path = root / 'bench/results/h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07/metal-contract.json'
    require(digest(contract_path) == CONTRACT_SHA, 'Canonical snapshot contract differs')
    contract = json.loads(contract_path.read_text())[report['query'] + '-' + report['tier']]
    require(digest(report['fixture_manifest']) == report['fixture_manifest_sha256'] == MANIFESTS[report['tier']],
            'Fixture manifest differs')
    require(digest(report['primary']) == report['primary_sha256'], 'Primary receipt differs')
    primary = json.loads(Path(report['primary']).read_text())
    for key in ('query', 'tier', 'key', 'how', 'input_rows', 'right_rows', 'output_rows',
                'output_columns', 'null_right_rows', 'input_dtypes'):
        require(report[key] == primary[key], 'Canonical input/output metadata differs: ' + key)
    require(report['reference_sha256'] == primary['reference_sha256'], 'Canonical oracle digest differs')
    for side in ('left', 'right'):
        require(report['inputs'][side]['sha256'] == primary['inputs'][side]['sha256'], 'Canonical input pin differs')
        expected_rows = report['input_rows'] if side == 'left' else report['right_rows']
        require(report['inputs'][side]['rows'] == expected_rows, 'Input metadata row count differs')
    reference = primary['warmups']['metal']['validation']
    require(report['expected_output_representation'] == {key: reference[key] for key in
            ('dtypes', 'categorical_dictionaries_equal')}, 'Canonical output representation differs')
    return contract


def check_toggle(toggle, mode):
    require({key: toggle[key] for key in mode} == mode, 'Wrong policy toggle')
    finite(toggle['ms'], 'Invalid toggle cost')
    after = toggle['after']
    require({key: after[key] for key in mode} == mode, 'Wrong policy state after toggle')
    require(all(after[key] == 0 for key in ('max_copy_lanes_since_set',
                'prefault_calls_since_set', 'prefault_pages_since_set')), 'Toggle did not reset counters')


def check_validation(sample, report, label):
    finite(sample['ms'], label + ': invalid whole-call time')
    finite(sample['validation_ms'], label + ': invalid validation time')
    v = sample['validation']
    require(v['exact'] is True and v['matches'] == 'polars-index-reference-and-complete-source-payloads',
            label + ': missing exact complete validation')
    require(v['rows'] == report['output_rows'] and v['columns_checked'] == len(report['output_columns'])
            and v['null_right_rows'] == report['null_right_rows'], label + ': incomplete output validation')
    for key, expected in report['expected_output_representation'].items():
        require(v[key] == expected, label + ': representation differs')
    require(all(value is True for value in v['categorical_dictionaries_equal'].values()),
            label + ': categorical dictionary mismatch')


def expected_prefault(contract, report, page_size):
    payloads = contract['derivation']['payload_columns']
    sizes = [report['output_rows'] * column['bytes_per_row'] for column in payloads]
    if contract['derivation']['rhs_packing_eligible']:
        width = sum(column['bytes_per_row'] for column in payloads if column['side'] == 'right')
        sizes.append(report['right_rows'] * ((width + 7) & ~7))
    # Trace does not include allocation base addresses. An unaligned span can
    # touch one extra page; retain rigorous bounds instead of assuming alignment.
    return (len(sizes), sum(sizes), sum((size + page_size - 1) // page_size for size in sizes),
            sum((size + 2 * page_size - 2) // page_size for size in sizes))


def check_metal(sample, report, contract, mode, label, sequences, pids):
    counters, residency = sample['counters'], sample['residency']
    for group, expected in contract.items():
        if group in ('counters', 'residency'):
            require(all(sample[group][key] == value for key, value in expected.items()),
                    label + ': execution/snapshot contract differs')
    require(residency['hits'] == residency['native_hit_bytes'] == 0, label + ': retained input values reused')
    before, after = sample['mode_before_record'], sample['mode_after_record']
    require(all(before[key] == after[key] == value for key, value in mode.items()), label + ': wrong active mode')
    require(before['max_copy_lanes_since_set'] == 0 and after['max_copy_lanes_since_set'] == mode['copy_lanes'],
            label + ': actual copy lanes were not demonstrated in this call')
    reset = sample['copy_counter_reset']
    finite(reset['ms'], label + ': invalid copy reset time')
    require(reset['after'] == before == {**reset['before'], 'max_copy_lanes_since_set': 0},
            label + ': copy reset changed more than its diagnostic counter')
    batches, prefaults, other = [], [], []
    for line in sample['native_stderr'].splitlines():
        if line.startswith('MA_PROBE_BATCH '):
            batches.append(json.loads(line[len('MA_PROBE_BATCH '):]))
        elif line.startswith('MA_PROBE_PREFAULT '):
            prefaults.append(json.loads(line[len('MA_PROBE_PREFAULT '):]))
        else:
            other.append(line)
    require(batches == sample['batch_traces'] and prefaults == sample['prefault_traces']
            and other == sample['other_native_stderr'], label + ': raw/parsed traces differ')
    require(len(batches) == 3 and len(prefaults) == 1, label + ': traces are missing or duplicated')
    require(sum(row['dispatches'] for row in batches) == counters['gpu_dispatches'], label + ': dispatch count differs')
    for row in batches:
        require(row['status'] == 4 and row['first_kernel'] and row['pid'] > 0, label + ': command failed')
        sequences.append(row['sequence'])
        pids.add(row['pid'])
        for key in BATCH_FIELDS:
            finite(row[key], label + ': invalid trace ' + key, key != 'driver_to_gpu_ms')
        require(math.isclose(row['host_commit_ms'] + row['host_wait_ms'], row['host_total_ms'], abs_tol=0.001),
                label + ': host trace components differ')
        # Absolute timestamps are printed to nine decimals; allow 10 us for
        # subtraction at long uptime while checking each derived interval.
        for metric, end, start in (('driver_ms', 'kernel_end_s', 'kernel_start_s'),
                                   ('gpu_ms', 'gpu_end_s', 'gpu_start_s'),
                                   ('driver_to_gpu_ms', 'gpu_start_s', 'kernel_end_s')):
            require(math.isclose(row[metric], (row[end] - row[start]) * 1000, abs_tol=0.01),
                    label + ': inconsistent timestamp interval ' + metric)
    require(math.isclose(sum(row['gpu_ms'] for row in batches), counters['gpu_time_ns'] / 1e6, abs_tol=0.01),
            label + ': GPU trace/counter differs')
    require(math.isclose(sum(row['host_total_ms'] for row in batches), counters['host_wait_ns'] / 1e6, abs_tol=0.01),
            label + ': host wait trace/counter differs')
    event = prefaults[0]
    require(event['requested_workers'] == mode['prefault_workers'], label + ': wrong prefault mode')
    finite(event['ms'], label + ': invalid prefault cost')
    require(after['prefault_calls_since_set'] - before['prefault_calls_since_set'] == 1
            and after['prefault_pages_since_set'] - before['prefault_pages_since_set'] == event['pages'],
            label + ': prefault counters differ')
    if mode['prefault_workers'] == 0:
        require(all(event[key] == 0 for key in ('effective_workers', 'buffers', 'logical_bytes', 'touched_bytes', 'pages')),
                label + ': disabled prefault touched storage')
    else:
        page_size = report['start_host']['vm_stat']['page_size_bytes']
        buffers, logical_bytes, minimum_pages, maximum_pages = expected_prefault(contract, report, page_size)
        require((event['buffers'], event['logical_bytes']) == (buffers, logical_bytes)
                and minimum_pages <= event['pages'] <= maximum_pages,
                label + ': prefault destination count/bytes/page bounds differ')
        require(event['touched_bytes'] == event['pages'] and event['effective_workers'] == mode['prefault_workers'],
                label + ': incorrect prefault work/lanes')
    stages = sample['stages']
    finite(stages['wall_ms'], label + ': invalid instrumented wall')
    require(stages['wall_ms'] <= sample['ms'] + 0.001, label + ': work moved outside whole-call timer')
    imports = stages['imports']['import_chunked']
    native = stages['native']['ma_chunked_inner_gather_i32_writable']
    require(imports['calls'] == contract['residency']['unregistered_imports'] and native['calls'] == 1,
            label + ': missing import/native stage calls')
    for family in ('imports', 'native', 'python'):
        for name, row in stages[family].items():
            finite(row['inclusive_ms'], label + ': invalid stage ' + name)
            finite(row['exclusive_ms'], label + ': invalid exclusive stage ' + name)
            require(row['exclusive_ms'] <= row['inclusive_ms'] + 0.001, label + ': invalid nested stages')
    require(imports['inclusive_ms'] + native['inclusive_ms'] <= stages['wall_ms'] + 0.001,
            label + ': copy/native stages overlap or exceed call')
    require(event['ms'] + sum(row['host_total_ms'] for row in batches) <= native['inclusive_ms'] + 0.01,
            label + ': prefault/driver work is outside native timer')
    usage = stages['usage_delta']
    for name, value in usage.items():
        finite(value, label + ': invalid process rusage ' + name)
    return {'label': label, **mode, 'whole_ms': sample['ms'], 'import_ms': imports['inclusive_ms'],
            'native_ms': native['inclusive_ms'], 'prefault_ms': event['ms'],
            'driver_ms': sum(row['driver_ms'] for row in batches),
            'gpu_ms': sum(row['gpu_ms'] for row in batches),
            'system_cpu_ms': usage['ru_stime'] * 1000, 'minor_faults': usage['ru_minflt'],
            'native_allocations': counters['native_allocations'], 'cached_reuses': counters['cached_reuses']}


def aggregate(rows):
    return {'samples': len(rows), **{key: {'median': statistics.median(row[key] for row in rows),
            'min': min(row[key] for row in rows), 'max': max(row[key] for row in rows)} for key in METRICS}}


def audit(report, phases, script, qualification):
    require('failure' not in report and 'completed_at_utc' in report, 'Receipt is incomplete or failed')
    contract = audit_pins(report, script, qualification)
    require(report['phase_modes'] == phases and len(report['phases']) == len(phases), 'Exact phase plan differs')
    require(report['peer_orders'] == ORDERS and report['cycles_per_phase'] == len(ORDERS), 'Peer cycle plan differs')
    expected = 3 + 3 * len(ORDERS) * len(phases)
    require(report['expected_full_validations'] == report['completed_full_validations'] == expected,
            'Expected/complete output counts differ')
    require(set(report['warmups']) == {'metal', 'duckdb', 'pyarrow'}, 'Warmups missing or duplicated')
    check_toggle(report['initial_toggle'], phases[0])
    check_toggle(report['cleanup_toggle'], {'copy_lanes': 4, 'prefault_workers': 0})
    require(report['duckdb_threads'] == report['pyarrow_threads'] == 20, 'CPU peer thread count differs')
    require(report['environment']['MA_PROBE_BATCH_TRACE'] == '1', 'Native tracing was disabled')
    sequences, pids, rows = [], set(), []
    count = 0
    for arm, sample in report['warmups'].items():
        check_validation(sample, report, 'warmup/' + arm)
        count += 1
    warmup = check_metal(report['warmups']['metal'], report, contract, phases[0], 'warmup/metal', sequences, pids)
    require(report['warmups']['metal']['copy_counter_reset']['before'] == report['initial_toggle']['after'],
            'Warmup mode/counter continuity differs')
    previous_mode = report['warmups']['metal']['mode_after_record']
    previous_time = datetime.fromisoformat(report['started_at_utc'])
    phase_summary = []
    for index, (mode, phase) in enumerate(zip(phases, report['phases']), 1):
        check_toggle(phase['toggle'], mode)
        require(phase['toggle']['before'] == previous_mode, 'Phase toggle continuity differs')
        require(datetime.fromisoformat(phase['started_at_utc']) >= previous_time, 'Phase timestamps go backward')
        previous_time = datetime.fromisoformat(phase['completed_at_utc'])
        require(previous_time >= datetime.fromisoformat(phase['started_at_utc']), 'Phase end precedes start')
        require(len(phase['cycles']) == len(ORDERS), 'Cycle missing or duplicated')
        local = []
        previous_mode = phase['toggle']['after']
        for cycle_number, (cycle, order) in enumerate(zip(phase['cycles'], ORDERS), 1):
            require(cycle['order'] == order and list(cycle['arms']) == order, 'Peer order or sample inventory differs')
            for arm, sample in cycle['arms'].items():
                label = f'phase{index}/cycle{cycle_number}/{arm}'
                check_validation(sample, report, label)
                count += 1
                if arm == 'metal':
                    require(sample['copy_counter_reset']['before'] == previous_mode, 'Mode/counter continuity differs')
                    item = check_metal(sample, report, contract, mode, label, sequences, pids)
                    previous_mode = sample['mode_after_record']
                    rows.append(item)
                    local.append(item)
        phase_summary.append({'phase': index, **mode, **aggregate(local)})
    require(datetime.fromisoformat(report['completed_at_utc']) >= previous_time, 'Completion timestamp precedes phases')
    require(count == expected, 'An expected output sample was discarded')
    require(report['cleanup_toggle']['before'] == previous_mode, 'Cleanup toggle continuity differs')
    require(sequences == list(range(1, 3 * (len(rows) + 1) + 1)) and len(pids) == 1,
            'Native command traces are missing, duplicated or from multiple processes')
    require(report['last_native_sample'] == report['phases'][-1]['cycles'][-1]['arms']['metal'],
            'Final sample was not retained')
    groups = defaultdict(list)
    for row in rows:
        groups[(row['copy_lanes'], row['prefault_workers'])].append(row)
    return {'status': 'passed', 'query': report['query'], 'tier': report['tier'],
            'full_validations': count, 'native_calls': len(rows) + 1, 'command_buffers': len(sequences),
            'scope': __doc__, 'warmup_metal': warmup, 'phases': phase_summary,
            'modes': [{'copy_lanes': key[0], 'prefault_workers': key[1], **aggregate(value)}
                      for key, value in groups.items()], 'all_timed_metal_samples': rows,
            'metric_notes': {'import_ms': 'Complete import_chunked stage, including allocation/accounting and memcpy',
                'driver_ms': 'Sum of Metal kernelEndTime minus kernelStartTime; not an identified OS lock',
                'system_cpu_ms': 'Process RUSAGE_SELF system CPU across all threads; may exceed wall time',
                'mode_summary': 'All timed samples retained; warmup is separate; two-sample policies are a screening experiment'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run without -O or PYTHONOPTIMIZE')
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--phase', action='append', required=True, type=phase_arg)
    parser.add_argument('--probe-script', type=Path, default=BASE / 'h2o-join-overhead-profile/peer_churn_probe.py')
    parser.add_argument('--qualification', type=Path, default=BASE / 'h2o-join-overhead-profile/native-qualification.json')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error('Choose a fresh audit output path')
    report = json.loads(args.receipt.read_text())
    result = audit(report, args.phase, args.probe_script, args.qualification)
    result.update(receipt=str(args.receipt.resolve()), receipt_sha256=digest(args.receipt),
                  audit_script_sha256=digest(__file__), probe_script_sha256=digest(args.probe_script),
                  qualification_sha256=digest(args.qualification))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(f"PASS: {result['full_validations']} complete outputs; {result['native_calls']} native calls; {result['command_buffers']} command buffers")
    print('Mode copy/prefault; n; whole/import/native/prefault/driver/GPU/system CPU ms; minor faults (median [min,max])')
    for row in result['modes']:
        values = '; '.join(f"{row[key]['median']:.3f} [{row[key]['min']:.3f},{row[key]['max']:.3f}]" for key in METRICS)
        print(f"{row['copy_lanes']}/{row['prefault_workers']}; {row['samples']}; {values}")


if __name__ == '__main__':
    main()
