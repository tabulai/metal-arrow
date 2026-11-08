"""Audit a conditional page-metadata cache-discard receipt without loading native code.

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
QUALIFICATION_SHA256 = '3bf9bdb5b7def692b711ccc0d2ed670ce6dfcca138ff624a4d2a1a68f38b5900'
PROBE_SCRIPT_SHA256 = 'e2f2ccde2c91772251ceb3231b271ec9bf20490166531633d4e20c608704ccc2'
SOURCE_SHA256 = '4333e3288f11e17b60ee6c334804caa1a5c3eb918420f523cac39331be8beddd'
LIBRARY_SHA256 = 'f6178d8dd379e9b475fd45c0af6d0b03400e6bffd39cad7e4d656dd8224020de'
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'src', 'include',
                'python', 'tests', 'bench', 'third_party')
DISCARD_COUNTERS = ('attempts', 'completed', 'capacity_bytes', 'elapsed_ns', 'before_nonvolatile',
                    'empty_previous_nonvolatile', 'empty_observed', 'restore_previous_empty',
                    'after_nonvolatile', 'failures')
DISCARD_STATES = DISCARD_COUNTERS[4:9]
PAGE_COUNTERS = ('eligible', 'queries', 'present', 'paged_out', 'other', 'query_failures',
                 'query_ns', 'triggered', 'skipped', 'below_threshold')
PAGE_POLICY = {'mode': 2, 'min_capacity_bytes': 268435456, 'samples': 8, 'min_paged_out': 2,
               'kern_success': 0, 'present_bit': 1, 'paged_out_bit': 16,
               'allowed_disposition_mask': 61, 'unknown_or_failure': 'skip buffer',
               'sampling': 'floor_to_actual_page(host + floor(capacity * (i+1) / 9)), i=0..7; interior pages'}
PURGE_SYMBOLS = {'ma_probe_set_cache_discard', 'ma_probe_cache_discard_info',
                 'ma_probe_set_cache_discard_failure', 'ma_probe_cache_discard_failure_info', 'ma_probe_page_info'}
METRICS = ('whole_ms', 'import_ms', 'native_ms', 'discard_ms', 'driver_ms',
           'gpu_ms', 'system_cpu_ms', 'minor_faults', 'discard_buffers', 'discard_capacity_bytes',
           'native_allocations', 'cached_reuses', 'query_ms', 'policy_ms', 'eligible_buffers',
           'queried_pages', 'present_pages', 'paged_out_pages', 'unknown_pages', 'query_failures',
           'triggered_buffers', 'skipped_buffers', 'below_threshold_buffers')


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
    if value not in ('off', 'conditional', '0', '2'):
        raise argparse.ArgumentTypeError('Use off/conditional or 0/2 for the page policy')
    return {'copy_lanes': 4, 'prefault_workers': 0, 'cache_discard': 2 if value in ('conditional', '2') else 0}


def audit_pins(report, probe_script, qualification_path, source_pin, library_pin):
    source = report['source']
    root = Path(source['checkout']).resolve(strict=True)
    require(source['head'] == COMMIT == git(root, 'rev-parse', 'HEAD').decode().strip(), 'Source base differs')
    require(source['source_paths'] == list(SOURCE_PATHS), 'Complete source scope differs')
    require(source['source_sha256'] == source_pin, 'Explicit source pin differs')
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
    require(digest(probe_script) == report['script_sha256'] == PROBE_SCRIPT_SHA256, 'Frozen probe script hash differs')
    native = report['native']
    library = Path(native['library']).resolve(strict=True)
    require(digest(library) == native['library_sha256'] == library_pin and native['context_is_metal'], 'Native image/path differs')
    require(digest(qualification_path) == QUALIFICATION_SHA256, 'Frozen complete qualification receipt differs')
    qualification = json.loads(qualification_path.read_text())
    require(qualification['head'] == COMMIT
            and qualification['library_sha256'] == native['library_sha256']
            and qualification['source_snapshot_sha256'] == source['source_sha256']
            and qualification['metallib_sha256'] == report['metallib_sha256'],
            'Diagnostic does not match the qualified source/native image')
    require(qualification['qualification'] and all(row['passed'] > 0 and row['failed'] == 0 for row in qualification['qualification']),
            'Native qualification did not pass')
    for name, sha in qualification['frozen_source_files'].items():
        require(files[name] == sha, 'Qualified source differs: ' + name)
    require(all(Path(value).resolve() == library for value in native['bindings'].values()), 'Native symbol image differs')
    require(set(native['symbols']) == set(native['bindings']) and PURGE_SYMBOLS.issubset(native['symbols']), 'Native symbol inventory differs')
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
    observed = qualification['observed_os_page_metadata']
    require(observed['actual_paged_out_observed'] is False
            and observed['actual_mode2_triggered_reset_observed'] is False, 'Qualification evidence boundary differs')
    return contract, observed


def check_toggle(toggle, mode):
    require({key: toggle[key] for key in mode} == mode, 'Wrong policy toggle')
    finite(toggle['ms'], 'Invalid toggle cost')
    after = toggle['after']
    require({key: after[key] for key in mode} == mode, 'Wrong policy state after toggle')
    require(all(after[key] == 0 for key in ('max_copy_lanes_since_set',
                'prefault_calls_since_set', 'prefault_pages_since_set')), 'Toggle did not reset counters')
    require(after['cache_discard_failure_stage'] == 0, 'Failure injection was not disabled')
    require(set(after['cache_discard_counters']) == set(DISCARD_COUNTERS)
            and all(value == 0 for value in after['cache_discard_counters'].values()), 'Discard counters were not reset')
    require(set(after['page_counters']) == set(PAGE_COUNTERS)
            and all(value == 0 for value in after['page_counters'].values()), 'Page counters were not reset')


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


def classify_page(status, disposition):
    require(isinstance(status, int) and not isinstance(status, bool)
            and isinstance(disposition, int) and not isinstance(disposition, bool), 'Noninteger raw page metadata')
    if status != 0:
        return 'query_failures'
    state = disposition & 0x11
    if disposition & ~0x3d or state not in (1, 16):
        return 'other'
    return 'present' if state == 1 else 'paged_out'


def check_page_policy(sample, report, mode, discard, events, label):
    before, after = sample['mode_before_record']['page_counters'], sample['mode_after_record']['page_counters']
    require(set(before) == set(after) == set(PAGE_COUNTERS), label + ': page counter inventory differs')
    require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                for values in (before, after) for value in values.values()), label + ': invalid cumulative page counters')
    delta = {key: after[key] - before[key] for key in PAGE_COUNTERS}
    require(delta == sample['page_delta'] and all(value >= 0 for value in delta.values()), label + ': page deltas differ')
    query_ms = delta['query_ns'] / 1e6
    policy_ms = query_ms + discard['elapsed_ns'] / 1e6
    require(query_ms == sample['page_query_ms']
            and math.isclose(policy_ms, sample['page_policy_ms'], abs_tol=1e-9), label + ': query/reset times differ')
    decisions, totals, reset_capacity = [], {key: 0 for key in ('present', 'paged_out', 'other', 'query_failures', 'query_ns', 'triggered')}, 0
    if mode['cache_discard'] == 0:
        require(all(value == 0 for value in delta.values()) and not events, label + ': off mode queried pages')
    else:
        require(mode['cache_discard'] == 2, label + ': unsupported conditional mode')
        require(delta['eligible'] + delta['below_threshold'] == sample['counters']['cached_reuses'],
                label + ': cached checkout eligibility does not conserve counts')
        require(delta['eligible'] == delta['triggered'] + delta['skipped'] == len(events), label + ': decision inventory differs')
        require(delta['queries'] == 8 * delta['eligible']
                == sum(delta[key] for key in ('present', 'paged_out', 'other', 'query_failures')), label + ': query classifications do not conserve counts')
        require(discard['completed'] == delta['triggered'] <= delta['eligible'], label + ': reset is not exactly the triggered subset')
    for index, event in enumerate(events):
        capacity, page_size, host_offset = (event[key] for key in ('capacity_bytes', 'page_size', 'host_page_offset'))
        require(all(isinstance(value, int) and not isinstance(value, bool) for value in (capacity, page_size, host_offset)),
                label + ': invalid page geometry types')
        require(capacity >= 268435456 and page_size == report['start_host']['vm_stat']['page_size_bytes'] == 16384
                and capacity % page_size == 0 and 0 <= host_offset < page_size and host_offset % 64 == 0, label + ': buffer below threshold or invalid page geometry')
        offsets = [((host_offset + capacity * (i + 1) // 9) // page_size) * page_size - host_offset for i in range(8)]
        require(event['offsets'] == offsets and len(set(offsets)) == 8
                and all(0 < offset < capacity - page_size and (offset + host_offset) % page_size == 0 for offset in offsets),
                label + ': sampled offsets are not the eight required interior pages')
        require(len(event['statuses']) == len(event['dispositions']) == 8, label + ': missing page query')
        counts = {key: 0 for key in ('present', 'paged_out', 'other', 'query_failures')}
        for status, disposition in zip(event['statuses'], event['dispositions']):
            counts[classify_page(status, disposition)] += 1
        require(all(event[key] == value for key, value in counts.items()), label + ': raw metadata classification differs')
        triggered = counts['paged_out'] >= 2 and not counts['other'] and not counts['query_failures']
        require(isinstance(event['triggered'], bool) and event['triggered'] == triggered, label + ': late unknown/failure or threshold predicate violated')
        require(isinstance(event['query_ns'], int) and not isinstance(event['query_ns'], bool) and event['query_ns'] >= 0,
                label + ': invalid query duration')
        decision = ('query_failure_skip' if counts['query_failures'] else
                    'ambiguous_metadata_skip' if counts['other'] else
                    'reset' if triggered else 'insufficient_paged_out_skip')
        decisions.append({'event_index': index, 'queried_samples': 8, 'decision': decision,
                          'capacity_bytes': capacity, 'query_ns': event['query_ns'], **counts, 'triggered': triggered})
        for key in totals:
            totals[key] += int(event[key])
        if triggered:
            reset_capacity += capacity
    require(decisions == sample['page_decisions'], label + ': saved page decisions differ')
    require(all(totals[key] == delta[key] for key in totals), label + ': raw event totals differ from counters')
    require(reset_capacity == discard['capacity_bytes'], label + ': reset capacities do not match triggered events')
    return {'query_ms': query_ms, 'policy_ms': policy_ms, 'eligible_buffers': delta['eligible'],
            'queried_pages': delta['queries'], 'present_pages': delta['present'], 'paged_out_pages': delta['paged_out'],
            'unknown_pages': delta['other'], 'query_failures': delta['query_failures'],
            'triggered_buffers': delta['triggered'], 'skipped_buffers': delta['skipped'],
            'below_threshold_buffers': delta['below_threshold'], 'page_decisions': decisions, 'page_counters': delta}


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
    require(mode['copy_lanes'] == 4 and mode['prefault_workers'] == 0, label + ': fixed copy/prefault policy differs')
    require(before['cache_discard_failure_stage'] == after['cache_discard_failure_stage'] == 0, label + ': failure injection active')
    require(set(before['cache_discard_counters']) == set(after['cache_discard_counters']) == set(DISCARD_COUNTERS),
            label + ': discard counter inventory differs')
    for state in (before, after):
        require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                    for value in state['cache_discard_counters'].values()), label + ': invalid cumulative discard counter')
    discard = {key: after['cache_discard_counters'][key] - before['cache_discard_counters'][key]
               for key in DISCARD_COUNTERS}
    require(discard == sample['cache_discard_delta'] and all(value >= 0 for value in discard.values()),
            label + ': discard delta differs')
    page_size = report['start_host']['vm_stat']['page_size_bytes']
    require(page_size == 16384 and f'page size of {page_size} bytes' in report['start_host']['vm_stat']['raw'],
            label + ': canonical host page-size observation differs')
    require(discard['capacity_bytes'] % page_size == 0
            and discard['capacity_bytes'] >= discard['completed'] * page_size,
            label + ': discarded Metal capacity is not whole allocated pages')
    discard_ms = discard['elapsed_ns'] / 1e6
    require(discard_ms == sample['cache_discard_ms'], label + ': actual discard time differs')
    if not mode['cache_discard']:
        require(all(value == 0 for value in discard.values()), label + ': disabled discard did work')
    else:
        completed = discard['completed']
        require(mode['cache_discard'] == 2 and discard['attempts'] == completed <= counters['cached_reuses']
                and all(discard[key] == completed for key in DISCARD_STATES) and discard['failures'] == 0,
                label + ': discard state/counts do not match the successful triggered subset')
        require((completed == 0 and discard['capacity_bytes'] == discard['elapsed_ns'] == 0)
                or (completed > 0 and discard['capacity_bytes'] >= completed and discard['elapsed_ns'] > 0),
                label + ': discard capacity/time does not match actual work')
    reset = sample['copy_counter_reset']
    finite(reset['ms'], label + ': invalid copy reset time')
    require(reset['after'] == before == {**reset['before'], 'max_copy_lanes_since_set': 0},
            label + ': copy reset changed more than its diagnostic counter')
    batches, prefaults, page_events, other = [], [], [], []
    for line in sample['native_stderr'].splitlines():
        if line.startswith('MA_PROBE_BATCH '):
            batches.append(json.loads(line[len('MA_PROBE_BATCH '):]))
        elif line.startswith('MA_PROBE_PAGE '):
            page_events.append(json.loads(line[len('MA_PROBE_PAGE '):]))
        elif line.startswith('MA_PROBE_PREFAULT '):
            prefaults.append(json.loads(line[len('MA_PROBE_PREFAULT '):]))
        else:
            other.append(line)
    require(batches == sample['batch_traces'] and prefaults == sample['prefault_traces']
            and page_events == sample['page_traces'] and other == sample['other_native_stderr'], label + ': raw/parsed traces differ')
    page_info = check_page_policy(sample, report, mode, discard, page_events, label)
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
    require(page_info['policy_ms'] <= imports['inclusive_ms'] + native['inclusive_ms'] + 0.01
            and page_info['policy_ms'] <= stages['wall_ms'] + 0.001, label + ': query/reset work moved outside call timer')
    require(imports['inclusive_ms'] + native['inclusive_ms'] <= stages['wall_ms'] + 0.001,
            label + ': copy/native stages overlap or exceed call')
    require(event['ms'] + sum(row['host_total_ms'] for row in batches) <= native['inclusive_ms'] + 0.01,
            label + ': prefault/driver work is outside native timer')
    usage = stages['usage_delta']
    for name, value in usage.items():
        finite(value, label + ': invalid process rusage ' + name)
    return {'label': label, **mode, **page_info, 'whole_ms': sample['ms'], 'import_ms': imports['inclusive_ms'],
            'native_ms': native['inclusive_ms'], 'prefault_ms': event['ms'],
            'discard_ms': discard_ms, 'discard_buffers': discard['completed'],
            'discard_capacity_bytes': discard['capacity_bytes'], 'discard_counters': discard,
            'driver_ms': sum(row['driver_ms'] for row in batches),
            'gpu_ms': sum(row['gpu_ms'] for row in batches),
            'system_cpu_ms': usage['ru_stime'] * 1000, 'minor_faults': usage['ru_minflt'],
            'native_allocations': counters['native_allocations'], 'cached_reuses': counters['cached_reuses']}


def aggregate(rows):
    return {'samples': len(rows), **{key: {'median': statistics.median(row[key] for row in rows),
            'min': min(row[key] for row in rows), 'max': max(row[key] for row in rows)} for key in METRICS}}


def audit(report, phases, script, qualification, source_pin, library_pin):
    require('failure' not in report and 'completed_at_utc' in report, 'Receipt is incomplete or failed')
    contract, qualification_observations = audit_pins(report, script, qualification, source_pin, library_pin)
    require(report['page_counter_order'] == list(PAGE_COUNTERS) and report['page_policy'] == PAGE_POLICY, 'Exact conditional policy/ABI differs')
    require(report['discard_counter_order'] == list(DISCARD_COUNTERS), 'Discard counter ABI order differs')
    require(report['phase_modes'] == phases and len(report['phases']) == len(phases), 'Exact phase plan differs')
    require(report['peer_orders'] == ORDERS and report['cycles_per_phase'] == len(ORDERS), 'Peer cycle plan differs')
    expected = 3 + 3 * len(ORDERS) * len(phases)
    require(report['expected_full_validations'] == report['completed_full_validations'] == expected,
            'Expected/complete output counts differ')
    require(set(report['warmups']) == {'metal', 'duckdb', 'pyarrow'}, 'Warmups missing or duplicated')
    check_toggle(report['initial_toggle'], phases[0])
    check_toggle(report['cleanup_toggle'], {'copy_lanes': 4, 'prefault_workers': 0, 'cache_discard': 0})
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
        groups[(row['copy_lanes'], row['prefault_workers'], row['cache_discard'])].append(row)
    return {'status': 'passed', 'query': report['query'], 'tier': report['tier'],
            'source_sha256': source_pin, 'library_sha256': library_pin,
            'source_file_count': report['source']['source_file_count'],
            'qualification_page_observations': qualification_observations,
            'benchmark_page_evidence': {'timed_queries': sum(x['queried_pages'] for x in rows),
                'timed_explicit_paged_out_pages': sum(x['paged_out_pages'] for x in rows),
                'timed_present_pages': sum(x['present_pages'] for x in rows),
                'timed_unknown_pages': sum(x['unknown_pages'] for x in rows),
                'timed_failed_queries': sum(x['query_failures'] for x in rows),
                'timed_triggered_resets': sum(x['triggered_buffers'] for x in rows),
                'timed_calls_with_paged_out': sum(x['paged_out_pages'] > 0 for x in rows),
                'timed_calls_with_resets': sum(x['triggered_buffers'] > 0 for x in rows)},
            'full_validations': count, 'native_calls': len(rows) + 1, 'command_buffers': len(sequences),
            'scope': __doc__, 'warmup_metal': warmup, 'phases': phase_summary,
            'modes': [{'copy_lanes': key[0], 'prefault_workers': key[1], 'cache_discard': key[2], **aggregate(value)}
                      for key, value in groups.items()], 'all_timed_metal_samples': rows,
            'metric_notes': {'import_ms': 'Complete import_chunked stage, including allocation/accounting and memcpy',
                'driver_ms': 'Sum of Metal kernelEndTime minus kernelStartTime; not an identified OS lock',
                'system_cpu_ms': 'Process RUSAGE_SELF system CPU across all threads; may exceed wall time',
                'discard_ms': 'Elapsed time of actual cached-buffer Empty and NonVolatile transitions, contained within the complete call',
                'discard_capacity_bytes': 'Sum of buffer capacities across actual discarded cached checkouts; not unique physical resident bytes',
                'discard_states': 'Actual reset state observations for the triggered cached subset; do not establish a later physical residency state or an OS cause',
                'page_query': 'All eight raw self-task metadata observations checked per eligible buffer; failed or ambiguous observations veto the reset',
                'policy_ms': 'Sum of measured metadata-query and reset durations; complete call also includes trace formatting and other policy overhead',
                'mode_summary': 'All timed samples retained; warmup separate; two samples per phase are a screening experiment'}}


def summary_markdown(result):
    def span(row, key):
        item = row[key]
        return f"{item['median']:.3f} [{item['min']:.3f}, {item['max']:.3f}]"

    evidence = result['benchmark_page_evidence']
    lines = [f"PASS: {result['full_validations']} complete outputs, {result['native_calls']} native calls, "
             f"{result['command_buffers']} command buffers ({result['query'].upper()}, {result['tier']}).", '',
             'All timed samples are retained; the initial warmup is separate. '
             'Qualification exercised synthetic trigger predicates and actual resident/unknown skip paths. '
             'Real PAGED_OUT observations and triggered resets below come only from this benchmark receipt.', '',
             f"Timed evidence: {evidence['timed_queries']} page queries; {evidence['timed_explicit_paged_out_pages']} "
             f"known PAGED_OUT observations; {evidence['timed_triggered_resets']} completed conditional resets; "
             f"{evidence['timed_present_pages']} present, {evidence['timed_unknown_pages']} unknown, "
             f"and {evidence['timed_failed_queries']} failed observations.", '',
             '| Phase | Mode | n | Whole ms: median [min, max] | Queries | PAGED_OUT | Resets | Skipped | Query ms | Reset ms |',
             '|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['phases']:
        lines.append(f"| {row['phase']} | {'conditional' if row['cache_discard'] else 'off'} | {row['samples']} | "
                     f"{span(row, 'whole_ms')} | {row['queried_pages']['median']:g} | {row['paged_out_pages']['median']:g} | "
                     f"{row['triggered_buffers']['median']:g} | {row['skipped_buffers']['median']:g} | "
                     f"{row['query_ms']['median']:.3f} | {row['discard_ms']['median']:.3f} |")
    lines += ['', 'Count/cost columns above are per-call medians within each phase.', '',
              '| Mode | n | Whole ms: median [min, max] | Import ms | Native ms | Scheduling ms | GPU ms | Query ms | Reset ms |',
              '|:---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['modes']:
        lines.append(f"| {'conditional' if row['cache_discard'] else 'off'} | {row['samples']} | {span(row, 'whole_ms')} | "
                     + ' | '.join(f"{row[key]['median']:.3f}" for key in
                                  ('import_ms', 'native_ms', 'driver_ms', 'gpu_ms', 'query_ms', 'discard_ms')) + ' |')
    lines += ['', '| Call | Mode | Eligible | PAGED_OUT | Resets | Skipped | Unknown / failed | Query ms | Reset ms | Reset GiB |',
              '|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in [result['warmup_metal'], *result['all_timed_metal_samples']]:
        lines.append(f"| {row['label']} | {row['cache_discard']} | {row['eligible_buffers']} | {row['paged_out_pages']} | "
                     f"{row['triggered_buffers']} | {row['skipped_buffers']} | {row['unknown_pages']} / {row['query_failures']} | "
                     f"{row['query_ms']:.3f} | {row['discard_ms']:.3f} | {row['discard_capacity_bytes'] / 2**30:.3f} |")
    if not evidence['timed_explicit_paged_out_pages']:
        conclusion = 'No actual known PAGED_OUT observation or conditional reset occurred; this run exercises skip paths only.'
    elif not evidence['timed_triggered_resets']:
        conclusion = 'Known PAGED_OUT observations occurred, but no buffer satisfied the complete reset predicate; the conditional reset path was not exercised.'
    else:
        conclusion = 'Actual qualifying metadata observations and completed conditional resets were observed in this run.'
    lines += ['', conclusion, '', 'Every reset requires a capacity of at least 256 MiB and at least 2 of 8 known PAGED_OUT samples, '
              'with no failed or ambiguous query. Reset capacity sums checkouts, not unique resident memory. '
              'Query/reset cost is included in complete-call timing. Results remain an instrumented screening experiment.']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run without -O or PYTHONOPTIMIZE')
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--phase', action='append', required=True, type=phase_arg)
    parser.add_argument('--probe-script', type=Path, default=BASE / 'h2o-join-overhead-profile/page_peer_churn_probe.py')
    parser.add_argument('--qualification', type=Path, default=BASE / 'h2o-join-overhead-profile/page-native-qualification.json')
    parser.add_argument('--source-sha256', default=SOURCE_SHA256)
    parser.add_argument('--library-sha256', default=LIBRARY_SHA256)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--summary', type=Path, help='Write compact Markdown tables to a fresh path')
    args = parser.parse_args()
    if any(value is None or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
           for value in (args.source_sha256, args.library_sha256)):
        parser.error('Pin the exact qualified source and library with full --source-sha256 and --library-sha256')
    if args.summary and args.summary.exists():
        parser.error('Choose a fresh summary output path')
    if args.out and args.out.exists():
        parser.error('Choose a fresh audit output path')
    report = json.loads(args.receipt.read_text())
    result = audit(report, args.phase, args.probe_script, args.qualification, args.source_sha256, args.library_sha256)
    result.update(receipt=str(args.receipt.resolve()), receipt_sha256=digest(args.receipt),
                  audit_script_sha256=digest(__file__), probe_script_sha256=digest(args.probe_script),
                  qualification_sha256=digest(args.qualification))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
    summary = summary_markdown(result)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(summary + '\n')
    print(summary)



if __name__ == '__main__':
    main()
