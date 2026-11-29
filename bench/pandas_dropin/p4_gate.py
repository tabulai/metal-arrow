"""Audit staged pandas R4 raw evidence without executing a benchmark.

    python -m bench.pandas_dropin.p4_gate r4-*.json.gz --out gate.json
    python -m bench.pandas_dropin.p4_gate --historical r3-binding.json.gz

Historical reports are audited separately and never count toward a staged decision.
Missing evidence is reported. A malformed, unpaired or inconsistent report is rejected.

Without --policy only the two measured M4 locks can supply evidence. An explicit
JSON policy replaces that allowlist. It has "manifest_sha256" and a "cells" list.
Each cell declares chip, pandas, python, min_rows (all seven switches), source
(R4_SOURCE_KEYS), runners (workload names -> SHA-256), baseline ("eligible",
"version_excluded", "oracle_failed", or "unknown") and r0_sha256 (the frozen
baseline-decision evidence digest, or null for unknown). Paths to reports are
local. The evaluator never starts measurement workers or contacts either host.
The output's policy list shows this shape. Explicit declarations must fill in
the measured source identity for each permitted cell.
"""
import argparse
import gzip
import json
import math
import re
from itertools import product
from pathlib import Path

import numpy as np

from .p2 import ABLATIONS, ROOT, digest
from .p2_ablation_summary import RESAMPLES, SEED

MANIFEST = ROOT / 'bench/workloads/pandas-p2.json'
ADR = ROOT / 'docs/adr/0008-pandas-p2-relational-pilot.md'
SPEC = json.loads(MANIFEST.read_text())
CONTROL_REGIMES = ('miss', 'resident', 'idle')
BINDING_REGIMES = ('fresh', 'resident')
MIN_PAIRS = 20
SOURCE_KEYS = ('commit', 'package_sha256', 'thresholds_sha256', 'library_sha256')
R4_SOURCE_KEYS = (*SOURCE_KEYS, 'pyproject_sha256')
LEGACY = {'take', 'filter', 'argsort', 'lexsort'}
OPS = set(ABLATIONS.values())
PILOT_MIN_ROWS = {'frame_filter': 1 << 20, 'left_join': 1 << 18, 'group_sum': 1 << 18}
# The archived reports predate operations added to the thresholds file later.
LEGACY_MIN_ROWS = {op: rows for op, rows in json.loads(
    (ROOT / 'python/metal_arrow/pandas/thresholds.json').read_text())['Apple M4 Max'].items() if op in LEGACY}
TARGETS = tuple(product(SPEC['timing']['hosts'], SPEC['timing']['pandas_versions']))
LOCKS = {lock['pandas']: lock for lock in (SPEC['baseline']['reference'], SPEC['baseline']['additional_pandas_target'])}
RUNNERS = {'pandas-p2': digest(ROOT / 'bench/pandas_dropin/p2.py'),
           'pandas-r4-controls': digest(ROOT / 'bench/pandas_dropin/p4_controls.py')}
M4 = 'Apple M4 Max'
DEFAULT_POLICY = {
    (M4, version): {'chip': M4, 'pandas': version, 'python': lock['python_by_host'][M4],
                    'min_rows': LEGACY_MIN_ROWS | PILOT_MIN_ROWS, 'source': None, 'runners': RUNNERS,
                    'baseline': 'version_excluded' if 'existing_adapter' in lock else 'eligible',
                    'r0_sha256': digest(ROOT / f'bench/results/pandas-dropin/r0-r1-2026-11-06/m4-max-{version}.json.gz')}
    for version, lock in LOCKS.items()
}
R3_RUNNER = '8d05e11b9cf5030524713f676ab1b923e95f93402e7f622f0c169f71d3b5ec04'
# Keep the required controls independent of which cases a submitted report happens to contain.
STANDALONE = {name: ('default', 'arrow', 'mixed') for name in ('P1-257', 'P1-100k', 'P1-1M', 'P1_REAL')}
STANDALONE.update({f'{op}-{point}': ('arrow',) for op in OPS for point in ('below', 'at', 'above')})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_hash(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf'[0-9a-f]{{{length}}}', value) is not None


def read_policy(path):
    raw = json.loads(path.read_text())
    require(raw['manifest_sha256'] == digest(MANIFEST), 'policy uses a different workload manifest')
    require(isinstance(raw['cells'], list) and raw['cells'], 'policy has no declared cells')
    cells = {}
    for cell in raw['cells']:
        key = chip, version = cell['chip'], cell['pandas']
        require(key in TARGETS and key not in cells, f'unrecognized or duplicate policy cell {key}')
        lock = LOCKS[version]
        require(cell['python'] == lock['python_by_host'][chip], f'{key}: wrong frozen Python version')
        thresholds = cell['min_rows']
        require(set(thresholds) == LEGACY | OPS and all(type(v) is int and v >= 0 for v in thresholds.values()),
                f'{key}: declare all seven measured routing cutoffs')
        src = cell['source']
        require(set(R4_SOURCE_KEYS) <= set(src) and all(valid_hash(src[k], 40 if k == 'commit' else 64)
                for k in R4_SOURCE_KEYS), f'{key}: invalid candidate source declaration')
        require(set(cell['runners']) == set(RUNNERS) and all(valid_hash(h) for h in cell['runners'].values()),
                f'{key}: declare the approved P2 and control runner digests')
        state = cell['baseline']
        allowed = {'version_excluded'} if 'existing_adapter' in lock else {'eligible', 'oracle_failed', 'unknown'}
        require(state in allowed, f'{key}: baseline decision contradicts frozen package eligibility')
        require((state == 'unknown' and cell['r0_sha256'] is None) or valid_hash(cell['r0_sha256']),
                f'{key}: known baseline decisions require an R0 evidence digest')
        if key in DEFAULT_POLICY:
            frozen = DEFAULT_POLICY[key]
            require((state, cell['r0_sha256']) == (frozen['baseline'], frozen['r0_sha256']),
                    f'{key}: baseline decision differs from the published R0 record')
        cells[key] = cell
    return cells


def family_size(policy):
    # Unresolved reference-version R0s retain both possible B/C contrasts.
    count = len(TARGETS) * len(BINDING_REGIMES)
    for target in TARGETS:
        _, version = target
        if 'existing_adapter' not in LOCKS[version] and policy.get(target, {}).get('baseline') != 'oracle_failed':
            count += len(BINDING_REGIMES)
    return count


def validate_header(report, historical, policy):
    require(report.get('complete') is True and 'failure' not in report and report.get('over_budget') == [],
            'incomplete report, worker failure or recorded memory violation')
    standalone = report['workload'] == 'pandas-r4-controls'
    require(standalone or report['workload'] == 'pandas-p2', 'unrecognized workload')
    chip, versions = report['chip'], report['versions']
    version = versions['pandas']
    require((chip, version) in policy, f'{chip}/{version} withheld: no declared qualification policy')
    cell = policy[chip, version]
    pinned = LOCKS[version]
    require(all(versions.get(k) == pinned[k] for k in ('pandas', 'numpy', 'pyarrow'))
            and report['python'].split()[0] == pinned['python_by_host'][chip], 'dependency lock differs from manifest')
    require(historical or report.get('r4_pilot') is True, 'staged candidate flag missing; submit R3 separately as historical')
    require(valid_hash(report['runner_sha256']), 'missing or invalid runner digest')
    require(report['runner_sha256'] == cell['runners'][report['workload']] or
            (historical and chip == M4 and not standalone and report['runner_sha256'] == R3_RUNNER),
            'unrecognized measurement runner hash')
    if not standalone:
        require(report['manifest_sha256'] == digest(MANIFEST) and report['adr']['sha256'] == digest(ADR)
                and report['fixture_sha256'] == digest(ROOT / 'bench/pandas_dropin/p2_fixture.py'),
                'P2 manifest, scope ADR or fixture digest mismatch')
        require(report.get('arm_order_seed') == SEED, 'paired order seed differs from the frozen protocol')
        require(report.get('machine') == 'arm64' and report.get('system', '').startswith('macOS-'), 'unexpected platform')
    return standalone, cell


def available_arms(report, cell, historical):
    requested = report['requested']['arms']
    require(isinstance(requested, list) and len(set(requested)) == len(requested)
            and {'stock', 'candidate'} <= set(requested) <= {'stock', 'candidate', 'baseline', *ABLATIONS},
            'invalid requested arms')
    sources = report['source']
    candidate = sources['candidate']
    for arm in requested:
        if arm == 'stock':
            continue
        source = sources[arm]
        require(valid_hash(source['commit'], 40), f'invalid {arm} commit')
        if not historical:
            require(valid_hash(source['pyproject_sha256']), f'invalid {arm} package configuration identity')
        if arm == 'baseline':
            require(source['commit'] == SPEC['baseline']['adapter_commit'] and source['adapter_changes'] == [],
                    'shipped adapter must be clean and pinned')
            if cell['baseline'] == 'version_excluded':
                require('pandas' in source.get('unavailable', '') and cell['pandas'] in source['unavailable'],
                        'shipped adapter needs its dependency exclusion on this version')
                continue
            require(cell['baseline'] != 'oracle_failed', 'a failed R0 baseline cannot supply a timing contrast')
        require('unavailable' not in source and all(valid_hash(source[k]) for k in SOURCE_KEYS[1:]),
                f'invalid or unavailable {arm} source')
        if arm in ABLATIONS:
            keys = SOURCE_KEYS if historical else R4_SOURCE_KEYS
            require(all(source[k] == candidate[k] for k in keys), f'{arm} uses a different candidate')
    if set(requested) & ABLATIONS.keys():
        require(report.get('disabled_routes') == ABLATIONS and set(ABLATIONS) <= set(requested),
                'incomplete or unrecognized ablation definitions')
    return [arm for arm in requested if 'unavailable' not in sources.get(arm, {})]


def audit_budgets(row, limits):
    for metric, limit in limits.items():
        info = row['memory_budgets'][metric]
        peak = info['peak_bytes']
        require(type(peak) is int and 0 <= peak <= limit and (peak > 0 or metric == 'native_charged')
                and info['limit_bytes'] == limit and info['within_limit'] is True,
                f'missing or exceeded {metric} budget')


def audit_p2(row, case, variant, arm, arm_source, cutoffs):
    expected = case['expected']
    require(row['inputs'] == {k: v for k, v in expected.items() if not k.startswith('ordered_')},
            'frozen input/oracle digest or cardinality mismatch')
    dtype, index_dtype = SPEC['variants'][variant]['result_dtypes']
    require(row['result'] == {'output_sha256': expected['output_sha256'], 'groups': expected['groups'],
                              'dtype': dtype, 'index_dtype': index_dtype, 'name': 'amount', 'index_name': 'region_id'},
            'frozen result digest, dtype, name or group count mismatch')
    stages = row['stages']
    require(stages['verified'] == {k: expected[k] for k in ('selected_rows', 'matched_rows', 'unmatched_rows')},
            'intermediate verification missing or incorrect')
    require(len(stages['layouts']) == 3 and stages['layouts'][-1] == row['result_layout']
            and isinstance(row['warnings'], list), 'missing intermediate, output or warning metadata')
    require([list(layout['columns']) for layout in stages['layouts']] ==
            [['customer_id', 'amount'], ['customer_id', 'amount', 'region_id'], ['amount']], 'wrong frame schema')
    require(stages['layouts'][-1]['index']['dtype'] == index_dtype and stages['layouts'][-1]['index']['name'] == 'region_id'
            and stages['layouts'][-1]['columns']['amount']['dtype'] == dtype, 'inconsistent result layout')
    require(all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0
                for k in ('startup_ms', 'prepare_ms', 'import_enable_ms', 'pipeline_ms'))
            and 0 < row['pipeline_ms'] <= row['elapsed_ms'] and type(row['pid']) is int and row['pid'] > 0,
            'missing or inconsistent worker preparation and timing evidence')
    require(row['regime'] != 'fresh' or row['before'] is None, 'fresh trial has an active pre-timing adapter')
    audit_budgets(row, case['budget_bytes'])
    after = row['after'] or {}
    require(row['memory_budgets']['process_footprint']['peak_bytes'] == row['memory_through_result']['lifetime_peak_footprint_bytes']
            and row['memory_budgets']['native_charged']['peak_bytes'] == (after.get('memory') or {}).get('peak_bytes', 0),
            'recorded peaks disagree with worker telemetry')
    if arm == 'stock':
        require(row['adapter'] is None and row['after'] is None and row['before'] is None, 'stock activated the adapter')
        return
    if row['regime'] == 'fresh':
        require(row['import_enable_ms'] > 0 and math.isclose(row['import_enable_ms'] + row['pipeline_ms'],
                row['elapsed_ms'], abs_tol=1e-5), 'fresh adapter activation absent from the timed call')
    else:
        require(row['before'] is not None, 'non-fresh adapter has no pre-timing snapshot')
    require(after['enabled'] is True and after['installed'] is True and row['adapter'] ==
            str(Path(arm_source['root']) / 'python/metal_arrow/pandas/__init__.py'), 'unexpected adapter/settings')
    operations = LEGACY if arm == 'baseline' else (LEGACY | OPS) - {ABLATIONS.get(arm)}
    require(set(after['operations']) == operations, f'{arm} operation switches differ from protocol')
    require(all(after['min_rows'].get(op) == cutoffs[op] for op in LEGACY),
            'legacy thresholds differ from ordinary routing')
    if arm == 'baseline':
        return
    require(all(after['min_rows'].get(op) == limit for op, limit in cutoffs.items()),
            'forced routing or unrecognized pilot thresholds')
    before = (row['before'] or {}).get('calls', {})
    dispatched = 0
    for op in OPS:
        calls = after['calls'].get(op, {})
        previous = before.get(op, {})
        counts = {k: calls.get(k, 0) - previous.get(k, 0) for k in ('native', 'gpu_dispatches', 'fallback')}
        require(all(type(v) is int and v >= 0 for v in counts.values()), f'invalid {op} timed delta')
        require(after['relational_hooks'].get(op) == 'installed', f'{op} was not installed')
        input_rows = case['fact_rows'] if op == 'frame_filter' else expected['selected_rows']
        binding = row['size'] == '16M' and row['regime'] in BINDING_REGIMES
        should_run = variant == 'arrow' and (binding or input_rows >= cutoffs[op]) and op != ABLATIONS.get(arm)
        require(counts['native'] == int(should_run) and bool(counts['gpu_dispatches']) == should_run,
                f'{arm}/{op} timed counters contradict expected route')
        if op == ABLATIONS.get(arm):
            require(counts['fallback'] == 1, f'{op} ablation did not exercise fallback')
        if 'relational_routes' in row:
            require(row['relational_routes'][op] == counts, f'{op} attributed counters disagree with snapshots')
        dispatched += counts['gpu_dispatches']
    total = (after.get('native') or {}).get('gpu_dispatches', 0) - ((row['before'] or {}).get('native') or {}).get('gpu_dispatches', 0)
    require(total >= dispatched, 'aggregate timed GPU counters contradict per-operation counts')


def binding_effects(times, family):
    """Use the same paired draws for all arms and adjust the two binding contrasts."""
    candidate = times['candidate']
    n = len(candidate)
    results = {}
    for arm, values in times.items():
        if arm == 'candidate':
            continue
        item = {'median_ratio_to_candidate': float(np.median(values) / np.median(candidate)),
                'pointwise_95pct_ci': None}
        if arm in ('stock', 'baseline'):
            item['bonferroni_95pct_ci'] = None
        results[arm] = item
    if n < 2:
        return results
    rng = np.random.Generator(np.random.PCG64(SEED))
    distributions = {arm: np.empty(RESAMPLES) for arm in results}
    for start in range(0, RESAMPLES, 1000):
        end = min(start + 1000, RESAMPLES)
        draw = rng.integers(0, n, size=(end-start, n))
        denom = np.median(candidate[draw], axis=1)
        for arm, values in distributions.items():
            values[start:end] = np.median(times[arm][draw], axis=1) / denom
    for arm, values in distributions.items():
        results[arm]['pointwise_95pct_ci'] = np.percentile(values, [2.5, 97.5]).tolist()
        if arm in ('stock', 'baseline'):
            tail = 2.5 / family
            results[arm]['bonferroni_95pct_ci'] = np.percentile(values, [tail, 100-tail]).tolist()
    return results


def control_effect(stock, candidate):
    """One-sided 95% upper bounds from complete paired blocks for two latency ratios."""
    n = len(stock)
    k = math.ceil(.95 * n) - 1
    def estimates(a, b):
        return np.median(a, axis=-1) / np.median(b, axis=-1), np.partition(a, k, axis=-1)[..., k] / np.partition(b, k, axis=-1)[..., k]
    med, tail = estimates(candidate, stock)
    result = {'median_candidate_over_stock': float(med), 'p95_candidate_over_stock': float(tail),
              'median_upper_95': None, 'p95_upper_95': None, 'status': 'insufficient_pairs'}
    if n < 2:
        return result
    rng = np.random.Generator(np.random.PCG64(SEED))
    ratios = np.empty((2, RESAMPLES))
    for start in range(0, RESAMPLES, 1000):
        end = min(start + 1000, RESAMPLES)
        draw = rng.integers(0, n, size=(end - start, n))
        ratios[:, start:end] = estimates(candidate[draw], stock[draw])
    upper = np.percentile(ratios, 95, axis=1)
    result.update(median_upper_95=float(upper[0]), p95_upper_95=float(upper[1]))
    if max(upper) > 1.10:
        result['status'] = 'failed' if n >= MIN_PAIRS else 'failed_screen'
    elif n >= MIN_PAIRS:
        result['status'] = 'passed'
    return result


def audit_standalone(row, case, variant):
    from .p4_controls import CASE_BUDGETS, P1_HASHES

    audit_budgets(row, CASE_BUDGETS[case])
    require(row['verified'] is True and isinstance(row['warnings'], list) and valid_hash(row['result']['sha256'])
            and isinstance(row['result']['layout'], dict) and bool(row['result']['layout'])
            and type(row['result']['rows']) is int and row['result']['rows'] >= 0, 'invalid standalone oracle evidence')
    if case in P1_HASHES or case == 'P1_REAL':
        golden = (P1_HASHES[case] if case in P1_HASHES else
                  json.loads((ROOT / 'bench/data/aviation/manifest.json').read_text())['workloads'][case]['output_sha256'])
        require(row['result']['sha256'] == golden, 'standalone P1 result differs from independently frozen checksum')
    require(row['memory_budgets']['native_charged']['peak_bytes'] == row['native_memory'].get('peak_bytes', 0),
            'standalone native peak contradicts memory telemetry')
    if row['arm'] == 'stock':
        require(not row['calls'] and not row['native_memory'], 'stock control reports native activity')
    elif case.split('-')[0] in OPS:
        op, edge = case.split('-')
        counter = row['calls'].get(op, {})
        require(counter.get('native', 0) == int(edge != 'below') and
                (counter.get('gpu_dispatches', 0) > 0) == (edge != 'below'), 'incorrect route at threshold boundary')


def audit_report(report, historical=False, policy=None):
    policy = DEFAULT_POLICY if policy is None else policy
    standalone, cell = validate_header(report, historical, policy)
    arms = available_arms(report, cell, historical)
    cutoffs = cell['min_rows']
    if not historical and cell['source']:
        require(all(report['source']['candidate'].get(k) == cell['source'][k] for k in R4_SOURCE_KEYS),
                'candidate differs from that host/version policy source')
    req, n = report['requested'], report['repeat']
    require(type(n) is int and n >= 1, 'invalid report repeat')
    regimes = req['regimes']
    require(bool(regimes) and len(set(regimes)) == len(regimes) and set(regimes) <= set(SPEC['timing']['regimes']),
            'invalid timing regimes')
    if standalone:
        require(report['manifest_sha256'] == digest(MANIFEST), 'standalone P2 contract hash mismatch')
        require(report['thresholds'] == {op: cutoffs[op] for op in OPS}, 'standalone threshold positions differ from policy')
        source_files = ('bench/pandas_dropin/p4_controls.py', 'bench/pandas_dropin/p2.py', 'bench/s0/pandas_probe.py',
                        'bench/s0/application_probe.py', 'bench/pandas_dropin/p2_ablation_summary.py',
                        'bench/workloads/pandas-p1.json', 'bench/data/aviation/manifest.json',
                        'bench/workloads/pandas-p2.json', 'docs/adr/0008-pandas-p2-relational-pilot.md')
        expected_files = {f: digest(ROOT / f) for f in source_files}
        expected_files.update({'bench/pandas_dropin/p4_controls.py': cell['runners']['pandas-r4-controls'],
                               'bench/pandas_dropin/p2.py': cell['runners']['pandas-p2']})
        require(all(report['source_hashes'].get(f) == h for f, h in expected_files.items()),
                'standalone runner, fixture or reference manifest hash mismatch')
        cases = req['cases']
        require(bool(cases) and len(cases) == len(set(cases)) and set(cases) <= set(STANDALONE), 'invalid control cases')
        for case in cases:
            workers = report['workers'][case]
            require(workers['stock']['ready'] is True and workers['stock']['hooks'] is None
                    and workers['candidate']['ready'] is True and workers['candidate']['hooks'] == dict.fromkeys(OPS, 'installed')
                    and workers['candidate']['min_rows'] == cutoffs, 'control worker policy mismatch')
        keys = [(case, variant, regime) for case in cases for variant in STANDALONE[case] for regime in regimes]
    else:
        sizes, variants = req['sizes'], req['variants']
        require(bool(sizes) and len(sizes) == len(set(sizes)) and set(sizes) <= set(SPEC['cases']) and bool(variants)
                and len(variants) == len(set(variants)) and set(variants) <= set(SPEC['variants']), 'invalid P2 cases')
        keys = list(product(sizes, variants, regimes))
    cells = {key: {arm: {} for arm in arms} for key in keys}
    for row in report['trials']:
        case = row['case' if standalone else 'size']
        variant, regime, arm, pair = (row[k] for k in ('variant', 'regime', 'arm', 'pair'))
        key = (case, variant, regime)
        require(key in cells and arm in arms and type(pair) is int and 0 <= pair < n and pair not in cells[key][arm],
                f'unexpected or duplicate trial {(key, arm, pair)}')
        elapsed = row['elapsed_ms']
        require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0, 'invalid trial timing')
        try:
            if standalone:
                audit_standalone(row, case, variant)
            else:
                audit_p2(row, SPEC['cases'][case], variant, arm, report['source'].get(arm), cutoffs)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f'{key}/{arm}/pair {pair}: {error}') from error
        cells[key][arm][pair] = row
    summaries = {}
    combined = {}
    for key, datasets in cells.items():
        require(all(len(samples) == n for samples in datasets.values()), f'{key}: incomplete paired block(s)')
        for pair in range(n):
            stock = datasets['stock'][pair]
            if not standalone:
                require(len({data[pair]['pid'] for data in datasets.values()}) == len(arms),
                        'paired arms unexpectedly share a process')
            for arm, samples in datasets.items():
                row = samples[pair]
                require(row['result'] == stock['result'] and row['warnings'] == stock['warnings'],
                        f'{key}/{arm}/pair {pair}: result metadata or warnings differ from stock')
                if not standalone:
                    require(row['result_layout'] == stock['result_layout'] and row['stages']['layouts'] == stock['stages']['layouts'],
                            f'{key}/{arm}/pair {pair}: chunk, index or intermediate layout differs from stock')
        times = {arm: np.array([samples[i]['elapsed_ms'] for i in range(n)]) for arm, samples in datasets.items()}
        if standalone and len(STANDALONE[key[0]]) > 1:
            # The original P1 metric adds the three variant times *within*
            # each block. Rebuild it from raw rows before resampling pairs.
            totals = combined.setdefault((key[0], 'all', key[2]), {arm: np.zeros(n) for arm in arms})
            for arm in arms:
                totals[arm] += times[arm]
        summary = {'case': key[0], 'variant': key[1], 'regime': key[2], 'pairs': n, 'arm_median_ms': {},
                   'arm_p95_ms': {}, 'peak_bytes_by_arm': {}}
        for arm, elapsed in times.items():
            summary['arm_median_ms'][arm] = float(np.median(elapsed))
            summary['arm_p95_ms'][arm] = float(np.partition(elapsed, math.ceil(.95*n)-1)[math.ceil(.95*n)-1])
            samples = datasets[arm].values()
            summary['peak_bytes_by_arm'][arm] = {metric: max(row['memory_budgets'][metric]['peak_bytes'] for row in samples)
                                                 for metric in ('process_footprint', 'native_charged')}
            if not standalone and arm not in ('stock', 'baseline'):
                route_counts = {}
                for op in sorted(OPS):
                    deltas = [row['after']['calls'].get(op, {}).get('gpu_dispatches', 0)
                              - (row['before'] or {}).get('calls', {}).get(op, {}).get('gpu_dispatches', 0)
                              for row in samples]
                    route_counts[op] = [min(deltas), max(deltas)]
                summary.setdefault('timed_gpu_dispatches_min_max', {})[arm] = route_counts
        case, variant, regime = key
        if case == '16M' and variant == 'arrow' and regime in BINDING_REGIMES:
            summary['binding'] = binding_effects(times, family_size(policy))
            require(set(arms) >= {'stock', 'candidate'}, 'binding requires a stock reference')
            failures = []
            stock = summary['binding']['stock']
            if stock['median_ratio_to_candidate'] < 1.25:
                failures.append('stock/candidate median below 1.25')
            for arm in ('stock', 'baseline'):
                interval = summary['binding'].get(arm, {}).get('bonferroni_95pct_ci')
                if interval is not None and interval[0] <= 1:
                    failures.append(f'{arm}/candidate simultaneous CI includes or falls below parity')
            missing = []
            if n < MIN_PAIRS:
                missing.append('20 binding pairs')
            if cell['baseline'] == 'unknown':
                missing.append('frozen R0 shipped-baseline oracle decision')
            if cell['baseline'] in ('version_excluded', 'eligible') and 'baseline' not in req['arms']:
                missing.append('shipped baseline trials or frozen version-exclusion record')
            if not set(ABLATIONS) <= set(arms):
                missing.append('three matched single-switch ablations')
            summary.update(failures=failures, missing=missing)
            summary['binding_status'] = ('failed' if failures else 'incomplete' if missing else 'passed')
        elif regime in CONTROL_REGIMES and (standalone or case in ('smoke', '1M') or (case, variant) == ('16M', 'default')):
            summary['control'] = control_effect(times['stock'], times['candidate'])
        summaries[key] = summary
    for key, totals in combined.items():
        summaries[key] = {'case': key[0], 'variant': 'all', 'regime': key[2], 'pairs': n,
                          'control': control_effect(totals['stock'], totals['candidate']),
                          'definition': 'sum of three frozen variant times within each paired block'}
    return summaries


def required_cases():
    binding = {('16M', 'arrow', regime) for regime in BINDING_REGIMES}
    controls = dict(STANDALONE, smoke=('arrow', 'default'), **{'1M': ('arrow', 'default'), '16M': ('default',)})
    controls.update({case: (*variants, 'all') for case, variants in STANDALONE.items() if len(variants) > 1})
    required = {(case, variant, regime) for case, variants in controls.items() for variant in variants for regime in CONTROL_REGIMES}
    diag = {('16M', 'arrow', regime) for regime in ('miss', 'idle', 'retained')}
    return binding, required, diag


def judge(staged, errors):
    binding, controls, diagnostics = required_cases()
    failed, missing = [], []
    for key in sorted(binding | controls | diagnostics):
        label = '/'.join(key)
        if key not in staged:
            missing.append(label)
            continue
        item = staged[key]
        if key in binding:
            failed.extend(f'{label}: {reason}' for reason in item['failures'])
            missing.extend(f'{label}: {reason}' for reason in item['missing'])
        elif key in controls:
            status = item['control']['status']
            if status in ('failed', 'failed_screen'):
                failed.append(f'{label}: {status}, upper latency bound exceeds 1.10')
            if item['pairs'] < MIN_PAIRS:
                missing.append(f'{label}: preliminary p95 screen ({item["pairs"]}/{MIN_PAIRS} pairs)')
    if not any(case == '64M' and variant == 'arrow' for case, variant, _ in staged):
        missing.append('64M/arrow scaling diagnostic within budget')
    observed = controls.intersection(staged)
    coverage = {'binding_cells': len(binding.intersection(staged)), 'required_binding_cells': len(binding),
                'control_cells': len(observed), 'required_control_cells': len(controls),
                'control_cells_with_20_pairs': sum(staged[key]['pairs'] >= MIN_PAIRS for key in observed),
                'required_diagnostics_seen': len(diagnostics.intersection(staged)), 'required_16M_diagnostics': len(diagnostics)}
    return {'status': 'invalid' if errors else 'failed' if failed else 'incomplete' if missing else 'passed',
            'staged_performance_pass': not (failed or missing or errors), 'failed': failed, 'missing': missing,
            'invalid_reports': list(errors), 'coverage': coverage, 'measurements': list(staged.values())}


def performance_decision(cells, errors):
    passed = {(c['chip'], c['pandas']) for c in cells
              if c['status'] == 'passed' and c['staged_performance_pass'] is True}
    complete = not errors and len(cells) == len(TARGETS) and passed == set(TARGETS)
    if complete:
        return {'full_performance_gate_pass': True, 'release_qualified': None,
                'release_status': 'eligible_for_human_release_review',
                'release_reason': 'All four timing cells passed. Production release requires separate safety and ABI review.'}
    return {'full_performance_gate_pass': False, 'release_qualified': False, 'release_status': 'performance_gate_not_met',
            'release_reason': 'All four host/version cells must pass with accepted evidence.'}


def evaluate(paths, historical_paths=(), expected_source=None, policy=None):
    policy = DEFAULT_POLICY if policy is None else policy
    staged, sources, issues = {}, {}, {}
    historical, inputs, errors = [], [], []
    for is_history, path in [(False, p) for p in paths] + [(True, p) for p in historical_paths]:
        target = None
        try:
            with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as stream:
                report = json.load(stream)
            target = (str(report['chip']), str(report['versions']['pandas']))
            cells = audit_report(report, historical=is_history, policy=policy)
            keys = SOURCE_KEYS if is_history else R4_SOURCE_KEYS
            src = {k: report['source']['candidate'][k] for k in keys}
            provenance = {'file': str(path), 'sha256': digest(path), 'chip': target[0], 'pandas': target[1],
                          'runner_sha256': report['runner_sha256'], 'source': src, 'historical': is_history,
                          'r4_pilot': report.get('r4_pilot', False)}
            baseline = report['source'].get('baseline')
            if baseline:
                provenance['shipped_baseline'] = {k: baseline[k] for k in (*keys, 'unavailable') if k in baseline}
            if is_history:
                historical.append({**provenance, 'measurements': list(cells.values())})
            else:
                require(expected_source is None or src == expected_source, 'candidate differs from supplied policy source')
                # Implicit local M4 locks measure one shared implementation.
                # Explicit policies pin the allowed identity for each cell.
                require(target not in sources or src == sources[target], 'candidate source/library/threshold mismatch across reports')
                if policy[target]['source'] is None:
                    require(all(src == other for t, other in sources.items() if t[0] == target[0]),
                            'candidate source/library/threshold mismatch across local locks')
                current = staged.setdefault(target, {})
                overlap = current.keys() & cells.keys()
                require(not overlap, f'overlapping experiments cannot be pooled or selected: {sorted(overlap)}')
                current.update(cells)
                sources[target] = src
            inputs.append(provenance)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError, OSError, EOFError) as error:
            issue = f'{path}: {error}'
            errors.append(issue)
            if not is_history and target:
                issues.setdefault(target, []).append(issue)
    output = []
    for chip, version in TARGETS:
        target = chip, version
        if target not in policy:
            result = {'status': 'withheld', 'staged_performance_pass': False, 'reason': 'No declared offline evidence policy'}
        else:
            result = judge(staged.get(target, {}), issues.get(target, []))
        output.append({'chip': chip, 'pandas': version, 'source': sources.get(target), **result})
    return {'workload': 'pandas-r4-gate', **performance_decision(output, errors),
            'policy': list(policy.values()),
            'scope': 'Raw timing, parity, peak budgets and dispatch attribution. Oversize/pressure and compatibility QA are separate.',
            'pointwise_confidence': 0.95, 'binding_simultaneous_family': family_size(policy),
            'family_basis': 'Eight stock contrasts plus two per eligible or unresolved reference-version baseline.',
            'paired_resamples': RESAMPLES, 'seed': SEED, 'manifest_sha256': digest(MANIFEST),
            'control_method': 'One-sided percentile 95% upper bounds of candidate/stock median and nearest-rank p95; '
                              '20 matched blocks required for affirmative p95 screening, in addition to the frozen binding minimum.',
            'inputs': inputs, 'invalid_reports': errors, 'cells': output, 'historical': historical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='*')
    parser.add_argument('--historical', type=Path, nargs='+', default=[])
    parser.add_argument('--source', type=Path, help='optional predeclared R4 candidate source_info JSON to pin staged reports')
    parser.add_argument('--policy', type=Path, help='predeclared offline host/version evidence policy (see module docstring)')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() in {p.resolve() for p in [*args.reports, *args.historical, args.source, args.policy] if p}:
        parser.error('output must differ from inputs')
    expected = None
    if args.source:
        try:
            source = json.loads(args.source.read_text())
            expected = {k: source[k] for k in R4_SOURCE_KEYS}
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(f'invalid source declaration: {error}')
    try:
        policy = read_policy(args.policy) if args.policy else None
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(f'invalid offline evidence policy: {error}')
    report = evaluate(args.reports, args.historical, expected, policy)
    data = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(data)
    else:
        print(data, end='')
    if report['invalid_reports']:
        parser.exit(2, '\n'.join(report['invalid_reports']) + '\n')


if __name__ == '__main__':
    main()
