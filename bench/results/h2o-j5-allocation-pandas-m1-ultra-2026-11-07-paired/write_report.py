"""Generate allocation/reuse reports only after the complete suite and paired audits.

Default mode verifies evidence and prints a summary. --write updates the README
and adds reports/diagnostic copies; immutable receipts and logs are never edited.
The isolated residency diagnostic was reviewed and rejected for production.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import median, pstdev

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
BUILD = ROOT.parent / 'h2o-j5-allocation-native'
PROFILE = ROOT.parent / 'h2o-j5-allocation-profile'
NAME = 'h2o-j5-allocation-pandas-m1-ultra-2026-11-07'
PRIOR = 'h2o-merged-j5-joins-pandas-m1-ultra-2026-11-07'
BEFORE = 'ad62b1549b498a5221629045035189865dd78062'
BEFORE_LIBRARY = 'c11a35227822666291e0754b12b78083b398c073a53352d1203d85a4922ce16c'
SOURCE = '2036ba24fccc1c998a20a1fb73322fccbc2e7c3e'
LIBRARY_SHA256 = '6431926e972a21553ab5526aec38b58b0d3be971ff503d36a49080b495fdb5ae'
# The completed independent diagnostic audit and root review authorize final
# documentation. Cache-only benchmark receipts remain immutable.
FINAL_REPORT_READY = True
RESIDENCY_PROFILE = ROOT.parent / 'h2o-j5-residency-profile'
RESIDENCY_BUILD = ROOT.parent / 'h2o-j5-residency-native'
ARMS = ('metal', 'duckdb', 'pyarrow')
NAMES = {'metal': 'Metal Arrow', 'duckdb': 'DuckDB', 'pyarrow': 'PyArrow', 'before': 'Previous Metal'}
QUERIES = {'j1': 'Small inner join on id1', 'j2': 'Medium inner join on id2',
           'j3': 'Medium left join on id2', 'j4': 'Medium inner join on categorical id5',
           'j5': 'Large inner join on id3'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ms(value):
    return f'{value:,.2f}'


def row(cells):
    return '| ' + ' | '.join(str(cell) for cell in cells) + ' |'


def values(receipt, arm, *keys):
    result = []
    for sample in receipt['rounds']:
        value = sample['arms'][arm]
        for key in keys:
            value = value[key]
        result.append(value)
    return result


def span(numbers, scale=1, digits=2):
    low, high = min(numbers)/scale, max(numbers)/scale
    return f'{low:,.{digits}f}' if low == high else f'{low:,.{digits}f}–{high:,.{digits}f}'


def statistics(numbers):
    return {'median': median(numbers), 'min': min(numbers), 'max': max(numbers),
            'population_sd': pstdev(numbers), 'cv_percent': 100*pstdev(numbers)/(sum(numbers)/len(numbers))}


def residency_diagnostic(profile_dir=RESIDENCY_PROFILE, build_dir=RESIDENCY_BUILD):
    """Prepare a text-only archive after the independent diagnostic audit passes."""
    audit_path = profile_dir/'residency-audit.json'
    if not audit_path.exists():
        return None
    audit = read(audit_path)
    assert audit['audit_passed'] and audit['validated_outputs'] == 27
    assert audit['audit_scope'] == 'Complete instrumented residency reversal; not official benchmark results'
    receipt_path = profile_dir/'peer-churn-v2.json'
    receipt = read(receipt_path)
    assert receipt.get('completed_at_utc') and 'failure' not in receipt
    assert receipt['completed_full_validations'] == receipt['expected_full_validations'] == 27
    assert digest(receipt_path) == audit['receipt_sha256']
    assert digest(profile_dir/'peer-churn-v2.log') == audit['log_sha256']
    assert digest(profile_dir/'peer_churn_probe.py') == receipt['script_sha256'] == audit['driver_sha256']
    source = read(profile_dir/'source.json')
    assert source == receipt['source'] and source['head'] == SOURCE
    assert source['source_sha256'] == audit['source_sha256']
    assert receipt['native']['library_sha256'] == audit['library_sha256']
    assert hashlib.sha256(source['native_patch'].encode()).hexdigest() == digest(build_dir/'probe.patch')
    assert [p['requested'] for p in audit['phases']] == [False,True,False,True]
    assert len(audit['matched_predecessor_comparisons']) == 4
    failed = audit['failed_attempt']
    assert failed['validated_warmups'] == 1 and failed['included_in_final_statistics'] is False
    assert failed['failure'] == 'ResourceInUseException'
    assert digest(profile_dir/'peer-churn.partial') == failed['receipt_sha256']
    assert digest(profile_dir/'peer-churn.log') == failed['log_sha256']
    assert digest(profile_dir/'peer_churn_probe_attempt1.py') == failed['script_sha256']
    qualification = audit['qualification']
    assert qualification['ctest-residency.log']['tests_passed'] == 43
    assert qualification['probe-lifetime.log']['validated_residency_lifecycle_passed']
    files = {
        'peer-churn-v2.json':receipt_path,
        'peer-churn-v2.log':profile_dir/'peer-churn-v2.log',
        'peer_churn_probe.py':profile_dir/'peer_churn_probe.py',
        'audit.json':audit_path,
        'audit_peer_churn.py':profile_dir/'audit_peer_churn.py',
        'source.json':profile_dir/'source.json',
        'probe.patch':build_dir/'probe.patch',
        'peer-churn.partial':profile_dir/'peer-churn.partial',
        'peer-churn.log':profile_dir/'peer-churn.log',
        'peer_churn_probe_attempt1.py':profile_dir/'peer_churn_probe_attempt1.py',
        'source-description-prebuild.json':profile_dir/'source-description-prebuild.json',
        'duckdb_setup_preflight.py':profile_dir/'duckdb_setup_preflight.py',
        'duckdb_setup_preflight.log':profile_dir/'duckdb_setup_preflight.log',
        'duckdb_setup_preflight.recorded-note.txt':profile_dir/'duckdb_setup_preflight.recorded-note.txt',
    }
    for name in ('duckdb_setup_preflight.py','duckdb_setup_preflight.log','duckdb_setup_preflight.recorded-note.txt'):
        evidence = audit['post_run_preflight'][name]
        assert (profile_dir/name).resolve() == Path(evidence['path']).resolve()
        assert digest(profile_dir/name) == evidence['sha256']
    for name in ('build.log','ctest-residency.log','probe-lifetime.log','probe_lifetime_test.cpp'):
        p = build_dir/name
        assert p.resolve() == Path(qualification[name]['path']).resolve()
        assert digest(p) == qualification[name]['sha256']
        files['qualification/'+name] = p
    # The independent audit records hashes of the library and focused-test
    # executable, but binary images are deliberately not copied into Git.
    file_manifest = {name:{'source':str(path),'sha256':digest(path),'bytes':path.stat().st_size}
                     for name,path in files.items()}
    cycles = [c for phase in audit['phases'] for c in phase['cycles']]
    assert len(cycles) == 8
    rows = ['| Phase / request | Immediate CPU peer | Complete Metal join, ms | Imports, ms | Native call, ms | GPU execution, ms | Driver timestamp interval, ms | Host commit + wait, ms | New allocations / reuses |',
            '|---|---|---:|---:|---:|---:|---:|---:|---|']
    toggles = ['| Phase | Request enabled | Toggle cost, ms | Tracked owned allocations | Set allocation accounting, GB |',
               '|---|---|---:|---:|---:|']
    for phase in audit['phases']:
        after = phase['toggle_after']
        toggles.append(row([phase['phase'],str(phase['requested']).lower(),ms(phase['toggle_ms']),
                            after['allocation_count'],f'{after["set_allocated_bytes"]/1e9:.3f}']))
        for cycle in phase['cycles']:
            rows.append(row([f'{phase["phase"]} / '+('on' if phase['requested'] else 'off'),
                NAMES[cycle['immediate_peer']],ms(cycle['wall_ms']),ms(cycle['import_ms']),
                ms(cycle['native_call_ms']),ms(cycle['gpu_ms']),ms(cycle['driver_ms']),
                ms(cycle['host_commit_ms']+cycle['host_wait_ms']),
                f'{cycle["native_allocations"]} / {cycle["cached_reuses"]}']))
    modes = audit['all_on_off_statistics']
    off, on = modes['off']['wall_ms'], modes['on']['wall_ms']
    warmup = audit['warmup_metal']
    report = f'''# Isolated residency diagnostic: rejected prototype

This is a separately instrumented experiment, **not a production feature or an official benchmark result**. It used the automatic-cache implementation at `{SOURCE}` plus the four-file [native prototype patch](probe.patch). The requested owned-buffer residency set did not eliminate the long J5/100M calls after DuckDB and PyArrow. No residency feature from this prototype is included in the production implementation.

All **27 outputs in the completed run** validated exactly: one warmup for each of three engines and eight three-engine cycles. Those checks are distinct from the 246 official benchmark outputs and 12 cache-cap diagnostic outputs. The failed first attempt's one validated Metal warmup is preserved separately and is not added to these totals or statistics. All diagnostic samples are excluded from the official benchmark medians.

## Complete wall times and reversal order

The run used one context and four phases in fixed **off/on/off/on** order. Each phase ran `DuckDB → PyArrow → Metal` and `PyArrow → DuckDB → Metal`, so both CPU peers immediately preceded Metal in every request mode. Complete Metal wall times with requests off had median **{ms(off['median'])} ms**, range **{ms(off['min'])}–{ms(off['max'])} ms**; with requests on, median **{ms(on['median'])} ms**, range **{ms(on['min'])}–{ms(on['max'])} ms**. These are descriptive summaries of four instrumented calls per mode, not official benchmark estimates or confidence intervals.

{chr(10).join(rows)}

The initial Metal warmup took {ms(warmup['wall_ms'])} ms, with {warmup['native_allocations']} new allocations and {warmup['cached_reuses']} reuses. DuckDB and PyArrow warmups took {ms(audit['warmup_peers_ms']['duckdb'])} and {ms(audit['warmup_peers_ms']['pyarrow'])} ms respectively. All three warmups and all peer timings remain in the raw receipt. Phase timing and complete join wall time include tracing; stage and command-buffer intervals are nested and must not be added together.

{chr(10).join(toggles)}

Before the first request, no residency set exists: phase 1 reports the tracked owned-buffer count and zero set allocation bytes. After creating the set, the probe verifies that its actual allocation count matches the owned registry. Toggle costs were observed separately from complete joins and are not hidden in a host-wait comparison. The initial setup can initialize the Metal device before its toggle timer. Per-allocation set updates remain in their actual allocation/destruction paths. The experiment retains every call and both reversals rather than selecting a fast request-on sample.

## What the probe establishes

The probe verifies actual set membership, matching owned-buffer accounting and request state. Cached owned buffers remain registered; eviction, trimming and final owner release remove allocations before releasing buffers. Foreign buffers are excluded, existing tracked-resource hazard declarations remain enabled, and the context budget is unchanged.

An enabled request and a populated set do **not** prove physical residency or guaranteed page pinning. Metal's request is advisory and may be deferred under competing memory needs; `allocatedSize` is allocation accounting, not measured resident memory or RSS. See Apple's [requestResidency documentation](https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency()) and [residency-set documentation](https://developer.apple.com/documentation/metal/mtlresidencyset).

The driver timestamp interval is `kernelEndTime - kernelStartTime`, not GPU execution; GPU execution uses `GPUEndTime - GPUStartTime`. Native host commit/wait and full join wall time are retained separately. The traces help localize observed delays but do not identify an underlying OS cause. The rejected prototype provides no basis for claiming that host scheduling or physical page residency explains all remaining variability.

## Qualification, provenance and failed attempt

The isolated prototype passed **43 native Metal CTests** with its request enabled, plus the focused lifecycle test under Metal API and GPU validation. That test checks actual set membership, cache retention, trimming, eviction, budget rejection, exported-view survival after context closure, foreign exclusion and first-batch setup. These prototype checks are separate from the full production qualification reported in the [main report](../README.md).

The first driver attempt stopped with `ResourceInUseException` during DuckDB setup after one fully validated Metal warmup. The corrected driver fully consumes the thread-setting query before registering inputs again. The preserved tiny CPU-only setup check was rerun **after** the completed diagnostic with stdout captured; it verifies the correction and is not evidence of a separately captured pre-run execution. The earlier transcribed note is retained and explicitly labeled as a note, separate from the actual captured post-run output.

| Artifact | SHA-256 |
|---|---|
| Completed diagnostic receipt | `{audit['receipt_sha256']}` |
| Frozen driver | `{audit['driver_sha256']}` |
| Prototype source manifest | `{audit['source_sha256']}` |
| Prototype native library (external, not archived) | `{audit['library_sha256']}` |
| Unchanged Metal shader library | `{receipt['native']['build']['metallib_sha256']}` |

[Raw completed receipt](peer-churn-v2.json) · [Console log](peer-churn-v2.log) · [Frozen driver](peer_churn_probe.py) · [Independent audit](audit.json) · [Auditor](audit_peer_churn.py) · [Source snapshot](source.json) · [Native patch](probe.patch) · [Archive hashes](archive-manifest.json)

[Build log](qualification/build.log) · [43 CTests](qualification/ctest-residency.log) · [Focused validation log](qualification/probe-lifetime.log) · [Focused test source](qualification/probe_lifetime_test.cpp) · [Failed receipt](peer-churn.partial) · [Failed log](peer-churn.log) · [First driver](peer_churn_probe_attempt1.py) · [Prebuild source description](source-description-prebuild.json) · [Post-run CPU check](duckdb_setup_preflight.py) · [Captured check output](duckdb_setup_preflight.log) · [Earlier transcribed note](duckdb_setup_preflight.recorded-note.txt)

The archive contains text evidence and source, no native binaries. The read-only auditor can replay against the completed receipt and retained external checkout, native image, qualification executable and canonical fixtures using `python3 -B audit_peer_churn.py --receipt /absolute/path/to/peer-churn-v2.json`. Its original artifact paths and pinned hashes identify that measured environment. Source patch and build logs describe reconstruction; rebuilding alone is not a claim of reproducing the original binary or timings.
'''
    section = f'''## Isolated residency experiment

The separately instrumented off/on/off/on prototype also retained long J5/100M calls: request-off median {ms(off['median'])} ms (range {ms(off['min'])}–{ms(off['max'])}), request-on median {ms(on['median'])} ms (range {ms(on['min'])}–{ms(on['max'])}). All 27 completed outputs validated. The prototype is rejected for production and archived with every sample, command-buffer trace, request toggle, source patch, qualification and failed first attempt. Its timings are excluded from the benchmark medians. Actual requested set membership does not establish physical residency or identify the OS cause of the remaining delays. [Separate diagnostic evidence](residency-diagnostic/README.md)
'''
    return {'report':report,'section':section,'files':files,'manifest':file_manifest,
            'summary':{'validated_outputs':27,'receipt_sha256':audit['receipt_sha256'],
                       'audit_sha256':digest(audit_path),'source_sha256':audit['source_sha256'],
                       'library_sha256':audit['library_sha256'],'official_benchmark':False}}


def checked_report(directory, mode, count, checks):
    run, audit = read(directory / 'run.json'), read(directory / 'audit.json')
    source = run['measured_commit']
    assert source == SOURCE
    assert run.get('completed_at_utc') and not run.get('failure')
    assert run['mode'] == mode and run['baseline_commit'] == run['base_main'] == BEFORE
    scope = 'complete ten-case suite' if mode == 'suite' else 'complete two-case paired diagnostic'
    assert audit['audit_passed'] and audit['audit_scope'] == scope
    assert audit['mode'] == mode and audit['cases'] == count and audit['validated_outputs'] == checks
    assert audit['measured_commit'] == source and audit['baseline_commit'] == BEFORE
    assert run['library_sha256'] == audit['library_sha256'] == LIBRARY_SHA256
    assert run['metallib_sha256'] == audit['metallib_sha256']
    assert read(directory/'qualification/build-source.json')['source_commit'] == source
    audited = {item['case']: item for item in audit['results']}
    receipts = {}
    for case in run['cases']:
        path = directory / case['result']
        assert digest(path) == case['result_sha256'], path
        receipt = read(path)
        assert case['exit_code'] == 0 and receipt.get('completed_at_utc')
        assert receipt['timed_sources_rechecked_at_completion'] and receipt['source_commit'] == source
        assert receipt['median_ms'] == case['median_ms']
        for arm, value in receipt['median_ms'].items():
            assert value == median(values(receipt, arm, 'ms')) == audited[path.stem]['stats_ms'][arm]['median']
        receipts[receipt['query'], receipt['tier']] = receipt
    expected = {(q,t) for t in ('10m','100m') for q in (QUERIES if mode == 'suite' else ('j5',))}
    assert set(receipts) == expected and len(receipts) == count
    assert sum(r['completed_full_validations'] for r in receipts.values()) == checks
    return run, audit, receipts


def diagnostic(profile_dir):
    profile = read(profile_dir/'cache-probe.json')
    assert profile.get('completed_at_utc') and profile['source']['commit'] == BEFORE
    assert profile['native']['library_sha256'] == BEFORE_LIBRARY
    assert profile['native']['context_is_metal'] and not profile['source']['source_status']
    assert digest(profile_dir/'cache_probe.py') == profile['script_sha256']
    assert [p['cache_limit_gib'] for p in profile['phases']] == [12,20,12,20]
    phase_rows = ['| Phase | Explicit cache limit | All three diagnostic calls, ms | Native allocations / call | Cache reuses / call | Retained idle storage after output release, GB |',
                  '|---|---:|---|---|---|---:|']
    checked = 0
    for index, phase in enumerate(profile['phases'], 1):
        samples = phase['samples']
        assert len(samples) == 3
        expected_idle = 11_498_078_208 if phase['cache_limit_gib'] == 12 else 14_723_121_152
        assert all(s['memory_after_result_release']['cached_bytes'] == expected_idle for s in samples)
        for sample in samples:
            validation = sample['validation']
            assert validation['exact'] and validation['rows'] == 90_000_000 and validation['columns_checked'] == 13
            assert all(validation['categorical_dictionaries_equal'].values())
            assert sample['residency']['hits'] == sample['residency']['native_hit_bytes'] == 0
            assert sample['residency']['imported_bytes'] == 5_800_000_000
            assert sample['residency']['unregistered_imports'] == 14
            assert [sample['counters'][k] for k in ('gpu_operations','gpu_command_buffers','gpu_dispatches')] == [1,3,7]
            assert sample['memory_after_result_release']['owned_bytes'] == 0
            assert sample['memory_after_result_release']['cached_bytes'] <= phase['cache_limit_gib']*2**30
            checked += 1
        phase_rows.append(row([index, f"{phase['cache_limit_gib']} GiB", ', '.join(ms(s['ms']) for s in samples),
                               ', '.join(str(s['counters']['native_allocations']) for s in samples),
                               ', '.join(str(s['counters']['cached_reuses']) for s in samples),
                               span([s['memory_after_result_release']['cached_bytes'] for s in samples],1e9,3)]))
    assert checked == 12
    warm12 = profile['phases'][0]['samples'][1:] + profile['phases'][2]['samples']
    settled20 = [s for p in profile['phases'] if p['cache_limit_gib'] == 20 for s in p['samples']
                 if s['counters']['native_allocations'] == 0]
    assert len(settled20) >= 4
    for s in warm12:
        assert (s['counters']['native_allocations'],s['counters']['cached_reuses']) == (3,48)
    for s in settled20:
        assert s['counters']['cached_reuses'] == 51
    summary = {'validated_outputs':checked, 'baseline_commit':BEFORE,
               'profile_sha256':digest(profile_dir/'cache-probe.json'), 'script_sha256':profile['script_sha256'],
               'phase_limits_gib':[12,20,12,20], 'warm_12_ms':statistics([s['ms'] for s in warm12]),
               'settled_20_ms':statistics([s['ms'] for s in settled20]),
               'scope':'Instrumented serial baseline cache-cap intervention; not paired implementation benchmark'}
    text = f'''# J5/100M cache-cap intervention

This diagnostic ran the unchanged merged baseline `{BEFORE}` and native library `{BEFORE_LIBRARY}`. Its four consecutive phases set explicit cache limits of 12, 20, 12 and 20 GiB in one context; each phase made three complete joins. All **12 outputs** passed the canonical full-column oracle. The script and raw profile are archived unchanged.

{chr(10).join(phase_rows)}

The first call is cold. Subsequent 12 GiB calls ranged **{span([s['ms'] for s in warm12])} ms** and made three native allocations and 48 cache reuses each. Settled 20 GiB calls with zero new allocations ranged **{span([s['ms'] for s in settled20])} ms**, with 51 reuses. The first call after raising the cap may need allocations to repopulate storage; every such sample is retained above. Lowering the cap restores the three-allocation pattern.

After output release, the 12 GiB phases retained **11,498,078,208 bytes**, while settled 20 GiB phases retained **14,723,121,152 bytes**: **3,225,042,944 bytes (3.00 GiB)** more idle native storage. These are allocator cache charges, not measured RSS. Whole-buffer eviction explains why the retained cache can be below its configured cap.

This intervention supports cache-capacity churn as a repeatable cost and shows how retaining the full recurring working set removes fresh allocations. It does **not** by itself explain the roughly five-second tails in the earlier interleaved three-engine run: those tails were not reproduced by the serial warm diagnostic. GPU time, host wait, stage wrappers and process resource-usage deltas are preserved in the raw profile; resource-usage deltas cover the instrumented call only. Python input/output stages remain separate from native call timing. No diagnostic timings enter the final benchmark medians.

[Raw profile](cache-probe.json) · [Diagnostic script](cache_probe.py) · [Console log](cache-probe.log) · [Evidence checks](evidence.json)

To repeat, use the baseline checkout and binary, the same canonical inputs/reference files and a fresh output path in the script. Its original absolute paths identify the measured environment. Run `python -B` without Metal validation or poison instrumentation; the Python stage wrappers are intentional. The script records the selected library hash and mapped bindings. The baseline is separate from the optimized implementation measured in the [main report](../README.md).
'''
    return text, summary


def render(root, out, paired, profile_dir):
    run, audit, receipts = checked_report(out,'suite',10,210)
    pair_run, pair_audit, pairs = checked_report(paired,'paired',2,36)
    residency = residency_diagnostic()
    residency_section = residency['section'] if residency else ''
    residency_root_note = (' A separate instrumented residency prototype adds 27 checked outputs; '
        'it did not remove the long calls and is not included in production. '
        f'[Rejected prototype and evidence](bench/results/{NAME}/residency-diagnostic/README.md).') if residency else ''
    residency_report_note = (' The separately instrumented rejected residency prototype adds '
        '27 checked outputs; its timings are also excluded from all benchmark medians.') if residency else ''
    source = run['measured_commit']
    assert pair_run['measured_commit'] == source and pair_run['library_sha256'] == run['library_sha256']
    assert pair_run['baseline_library_sha256'] == BEFORE_LIBRARY
    first = receipts['j1','10m']
    versions = {k:first[k] for k in ('python','pandas','numpy','duckdb','pyarrow','polars')}
    assert all({k:r[k] for k in versions} == versions for r in [*receipts.values(),*pairs.values()])
    source_files = first['source_provenance']['metal']['source_file_count']
    table = ['| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for query, operation in QUERIES.items():
        cells = [query.upper(),operation]
        for tier in ('10m','100m'):
            medians = receipts[query,tier]['median_ms']
            cells.extend(f'**{ms(medians[a])}**' if medians[a] == min(medians.values()) else ms(medians[a]) for a in ARMS)
        table.append(row(cells))
    table = '\n'.join(table)
    case_wins, round_wins = audit['case_wins_including_ties']['metal'], audit['sole_fastest_rounds']['metal']
    case_text = 'all ten cases' if case_wins == 10 else f'{case_wins} of ten cases'
    win_text = f'Metal Arrow had the lowest median in **{case_text}** and finished first in **{round_wins} of 60 timed rounds**.'
    if audit['tied_case_medians']:
        win_text += f' The case count includes {audit["tied_case_medians"]} tied medians.'
    if audit['tied_rounds']:
        win_text += f' Another {audit["tied_rounds"]} rounds had tied fastest times.'
    ranges = ['| Case / receipt | Metal range, ms | DuckDB range, ms | PyArrow range, ms | DuckDB / Metal median | PyArrow / Metal median |',
              '|---|---:|---:|---:|---:|---:|']
    counter_table = ['| Case | Fresh native allocations / timed call | Cache reuses / timed call | Cache limit after call, GiB | Idle cache after output release, GB |',
                     '|---|---:|---:|---:|---:|']
    for tier in ('10m','100m'):
        for query in QUERIES:
            r = receipts[query,tier]; m = r['median_ms']
            ranges.append(row([f'[{query.upper()} · {tier.upper()}]({query}-{tier}.json)',
                               *(span(values(r,a,'ms')) for a in ARMS),f'{m["duckdb"]/m["metal"]:.2f}×',f'{m["pyarrow"]/m["metal"]:.2f}×']))
            counter_table.append(row([f'{query.upper()} · {tier.upper()}',
                span(values(r,'metal','counters','native_allocations'),digits=0),
                span(values(r,'metal','counters','cached_reuses'),digits=0),
                span(values(r,'metal','cache_after_record','cache_limit_bytes'),2**30,3),
                span(values(r,'metal','cache_after_record','cached_bytes'),1e9,3)]))
    pair_table = ['| J5 size | Previous Metal, ms | Current Metal, ms | Previous / current median | Current paired wins | Previous range, ms | Current range, ms |',
                  '|---|---:|---:|---:|---:|---:|---:|']
    pair_counter_table = ['| J5 size / version | Native allocations / call | Cache reuses / call | GPU time range, ms | Host wait range, ms | Idle cache after output release, GB |',
                          '|---|---:|---:|---:|---:|---:|']
    for tier in ('10m','100m'):
        r = pairs['j5',tier]; m = r['median_ms']; comp = r['metal_paired_comparison']['before']
        pair_table.append(row([tier.upper(),ms(m['before']),ms(m['metal']),f'{m["before"]/m["metal"]:.2f}×',
                               f'{comp["wins"]}/8',span(values(r,'before','ms')),span(values(r,'metal','ms'))]))
        for arm in ('before','metal'):
            pair_counter_table.append(row([tier.upper()+' / '+NAMES[arm],
                span(values(r,arm,'counters','native_allocations'),digits=0),
                span(values(r,arm,'counters','cached_reuses'),digits=0),
                span(values(r,arm,'counters','gpu_time_ns'),1e6),span(values(r,arm,'counters','host_wait_ns'),1e6),
                span(values(r,arm,'cache_after_record','cached_bytes'),1e9,3)]))
    pair_table, pair_counter_table = '\n'.join(pair_table), '\n'.join(pair_counter_table)
    pair_summary = 'In the separate paired J5 comparison, previous/current median ratios were '
    pair_summary += ' and '.join(f'**{pairs["j5",t]["median_ms"]["before"]/pairs["j5",t]["median_ms"]["metal"]:.2f}× at {t.upper()}**' for t in ('10m','100m'))
    pair_summary += '; ratios above 1 favor the new version.'
    historical = read(root/'bench/results'/PRIOR/'j5-100m.json')
    previous_stats = statistics(values(historical,'metal','ms'))
    current_stats = statistics(values(receipts['j5','100m'],'metal','ms'))
    current_j5 = receipts['j5','100m']
    paired_j5 = pairs['j5','100m']['median_ms']
    assert set(values(current_j5,'metal','counters','native_allocations')) == {0}
    assert set(values(current_j5,'metal','counters','cached_reuses')) == {51}
    remaining_variability = (
        f'**J5 at 100M still has timing tails:** its three-engine median was '
        f'**{current_stats["median"]/1000:.3f} s**, with a '
        f'**{span(values(current_j5,"metal","ms"),1000)} s** range, despite '
        'zero fresh native allocations and 51 cache reuses in every timed call. '
        f'The separate paired before/after medians were '
        f'**{paired_j5["before"]/1000:.2f} → {paired_j5["metal"]/1000:.2f} s '
        f'({paired_j5["before"]/paired_j5["metal"]:.2f}×)**. '
        'The paired improvement does not establish that variability in the '
        'three-engine workload has been resolved.')
    engine_variability = [
        '| Current J5/100M engine | Median, ms | Range, ms | Population SD, ms | Coefficient of variation |',
        '|---|---:|---:|---:|---:|']
    current_engine_stats = {arm:statistics(values(current_j5,arm,'ms')) for arm in ARMS}
    for arm,stats in current_engine_stats.items():
        engine_variability.append(row([NAMES[arm],ms(stats['median']),
            f'{ms(stats["min"])}–{ms(stats["max"])}',ms(stats['population_sd']),
            f'{stats["cv_percent"]:.1f}%']))
    variability = ['| J5/100M three-engine run | Metal median, ms | Metal range, ms | Population SD, ms | Coefficient of variation |',
                   '|---|---:|---:|---:|---:|']
    for name,stats in [('Previous merged run (separate session)',previous_stats),('Current full suite',current_stats)]:
        variability.append(row([name,ms(stats['median']),f'{ms(stats["min"])}–{ms(stats["max"])}',ms(stats['population_sd']),f'{stats["cv_percent"]:.1f}%']))
    loads = [run['start_load'],run['end_load'],run['after_10m_load'],run['after_100m_load'],*(c['host_load'] for c in run['cases'])]
    load_range = min(x['load_average'][0] for x in loads),max(x['load_average'][0] for x in loads)
    peak = max(s['native_memory_with_result']['peak_bytes'] for r in receipts.values() for s in [r['warmups']['metal'],*(x['arms']['metal'] for x in r['rounds'])])
    host = run['host']
    assert host['cpu'] == 'Apple M1 Ultra' and host['cpu_cores'] == 20 and host['gpu_cores'] == 64 and host['memory_bytes'] == 128*2**30
    qual = audit['qualification_logs']
    for name,count in (('ctest.log',43),('cpu/ctest.log',22)):
        assert qual[name]['ctest_pass_counts'] == [count]
    expected_python = [('python-s1-metal.log',333,2),('cpu/python-s1-cpu.log',330,59),('python-pandas-metal.log',65,32),('python-polars-metal.log',33,0),('python-old-library-compat.log',18,0)]
    qual_rows = ['| Check | Passed | Skipped | Log |','|---|---:|---:|---|',
                 '| Native Metal CTest | 43 | 0 | [ctest.log](ctest.log) |', '| Native CPU CTest | 22 | 0 | [cpu/ctest.log](cpu/ctest.log) |']
    labels = ['Python S1, Metal','Python S1, CPU','pandas, Metal','Polars, Metal','Public joins with previous native library']
    for (name,total,skipped),label in zip(expected_python,labels):
        assert qual[name]['unittest_pass_counts'] == [total]
        qual_rows.append(row([label,total-skipped,skipped,f'[{name}]({name})']))
    qualification = f'''# Qualification for bounded allocation-cache growth

These checks ran on implementation `{source}` before benchmark timing. Skipped tests are not counted as passes.

{chr(10).join(qual_rows)}

The native cache tests cover recurring multiphase working sets, exclusion of reservations and foreign storage, failed admission, the half-budget ceiling, external headroom, explicit limits including zero, trimming and live exports. Existing ownership tests cover retained pandas/NumPy views, independent columns, context closure and cleanup on failure. Positive backend/library checks ensure the Metal and CPU tests used their respective builds. Metal validation and poison instrumentation are separate from the performance runs.

[Build/source identity](build-source.json) · [Metal configure](configure.log) · [Metal build](build.log) · [CPU configure](cpu/configure.log) · [CPU build](cpu/build.log) · [Schema-derived contracts](contracts.log)
'''
    method = '''The full suite runs each query and size sequentially in a fresh process. Each engine has one warmup and six timed calls, covering all six engine permutations: every engine occupies each position twice, and every ordered within-round adjacent pair occurs twice. That yields 21 checked outputs per case and 210 overall.

The separate paired J5 run uses one warmup and eight balanced AB/BA rounds per arm at each size, four of each order: 18 checked outputs per size and 36 overall. Before and current packages have separate Python namespaces, native contexts and explicitly verified native binaries. Each context has a 48 GiB budget. Two Metal contexts in the paired process have a different footprint from the one-context three-engine suite, so their absolute timings are not interchangeable.

Timing starts with the same prepared pandas frames and ends with a complete eager pandas result. It includes fresh key snapshots and fused-inner payload snapshots, categorical key alignment, native execution and output construction. DuckDB registration, SQL execution, numeric `.df()` export and category reconstruction are inside timing. PyArrow numeric `Table.from_pandas`, the full-payload join, `.to_pandas()` and category reconstruction are inside timing. File reads, common categorical preparation, context creation, garbage collection and full validation are outside timing. Peer adapters and the underlying timing helper are unchanged. Added allocator snapshots occur outside the timer.

Every case rehashes the canonical input and independent Polars row-index reference. Every full result is compared against complete source payloads in bounded batches: values, null masks, columns, row count, unique-left-row coverage, pandas dtypes and categorical dictionaries must match. J3 uses float64/NaN for missing right integer payloads in every engine. Row ordering is reconciled for validation; Metal preserves left order.

Each Metal call must show the schema-derived fresh-import count and byte total, zero residency hits, one GPU operation and three command buffers: six dispatches for J1/J2/J4, seven for packed J5, and three for J3. Both versions use writable output owners. Live pandas/NumPy views remain owned and budgeted until release; cache snapshots after validation must show no remaining owned result storage. Source/native hashes, runtime module paths and actual native symbol bindings are checked. No slow sample is discarded.'''
    policy = '''The automatic context cache starts at one quarter of the memory budget after external reservations. After each successful owned allocation it can grow to the observed owned-plus-cached physical storage, capped at one half of that available budget. Idle scratch from earlier phases counts toward the recurring working set; pending reservations and borrowed storage do not. This avoids repeatedly evicting large buffers between J5 calls when the full working set is larger than the initial cache target.

The hard context budget, admission-before-reuse policy, exact-capacity matching, least-recently-cached eviction and buffer initialization remain unchanged. Explicit `ma_context_set_cache_limit` values disable automatic growth permanently for that context, including zero; trimming frees idle storage without changing the limit or policy. Varying shapes can grow retained idle storage toward the half-budget cap. This trades more retained memory for fewer allocations. The baseline intervention retained 14.723 GB instead of 11.498 GB after releasing the result, an increase of about 3.00 GiB; the benchmark tables show the actual new-policy retention. Cached bytes remain charged and yield to new admissions. Live outputs are never recycled. No process-wide pool or persistent input residency is introduced; J5/100M still imports 5.8 GB per call. Python ownership, grouped kernels and join kernels are unchanged.'''
    diagnostics_text, diagnostic_summary = diagnostic(profile_dir)
    for checked_audit in (audit, pair_audit):
        assert checked_audit['diagnostic_audit']['validated_outputs'] == 12
        assert checked_audit['diagnostic_audit']['source_commit'] == BEFORE
        assert checked_audit['diagnostic_audit']['files'] == {
            'cache-probe.json': diagnostic_summary['profile_sha256'],
            'cache_probe.py': diagnostic_summary['script_sha256']}
    historical_run = read(root/'bench/results'/PRIOR/'run.json')
    historical_case = next(c for c in historical_run['cases'] if c['query'] == 'j5' and c['tier'] == '100m')
    assert digest(root/'bench/results'/PRIOR/'j5-100m.json') == historical_case['result_sha256']
    root_section = f'''## H2O join benchmarks on M1 Ultra

The November 7, 2026 run measured bounded allocation-cache growth at `{source[:7]}` against DuckDB and PyArrow at 10M and 100M rows. {win_text} Times are median wall-clock **milliseconds** from the same prepared pandas frames through complete pandas results. Bold marks each size's fastest engine; every join returns all 9–13 output columns.

{table}

{remaining_variability}

The automatic Metal buffer cache now grows from a quarter of the available context budget toward its observed recurring working set, capped at half. Explicit cache limits remain fixed; cached buffers stay budgeted and live pandas/NumPy outputs remain protected. Retaining the complete J5/100M working set uses about **3.00 GiB more idle native storage** (14.723 GB versus 11.498 GB); these are allocator charges, not measured RSS. The hard context budget is unchanged. The report records retained memory, fresh allocations and every timing range. {pair_summary}

The M1 Ultra had 20 CPU cores, 64 GPU cores and 128 GiB memory. The environment used pandas {versions['pandas']}, DuckDB {versions['duckdb']} and PyArrow {versions['pyarrow']}; both peers used 20 compute threads. Inputs are unchanged unsorted H2O fixtures with unique right keys, no missing source values and 90% shared key domains. String columns are pandas categoricals.

Timing includes fresh input snapshots or conversion, key alignment, registration, joining and pandas output construction. File reads, common input preparation, context creation, garbage collection and validation are excluded. One warmup plus six timed calls per engine cover all six engine-order permutations. All **210 suite outputs** validated exactly; the paired J5 comparison adds **36 checked outputs**. The separate instrumented cache-cap diagnostic adds 12 checks and is excluded from benchmark medians.{residency_root_note}

Background workloads remained active. The report separates paired implementation gains from historical run-to-run variation and preserves all samples. The serial cache diagnostic identifies allocation churn but does not establish the complete cause of the five-second tails that remain in the fresh full-suite run.

[Current results, J5 variability and replay](bench/results/{NAME}/README.md) · [Paired J5 comparison](bench/results/{NAME}-paired/README.md) · [Previous merged run](bench/results/{PRIOR}/README.md)

'''
    report = f'''# J5 allocation and buffer reuse on M1 Ultra

This run measures implementation **`{source}`** against merged baseline **`{BEFORE}`**. It includes all five joins at 10M/100M against unchanged DuckDB/PyArrow adapters and a separate paired J5 before/after comparison. All **246 benchmark outputs** passed full validation; the separately instrumented cache-cap diagnostic adds 12 checked outputs.{residency_report_note}

{win_text} Times are median wall-clock **milliseconds** from pandas inputs through complete pandas output.

{table}

## Paired J5 before and after

{pair_summary}

{pair_table}

{pair_counter_table}

Ratios above 1 favor current Metal. The displayed ratio divides medians; raw receipts also preserve every per-round ratio. The paired run contains eight rounds and two independently verified Metal contexts. Its current-version times differ from the three-engine suite because interleaving, retained memory and host conditions differ. Use the paired data for implementation gains. [Paired report](../{NAME}-paired/README.md) · [Paired audit](../{NAME}-paired/audit.json)

## Variability and the allocation diagnosis

{remaining_variability}

The earlier merged J5/100M run had three fresh native allocations and 48 reuses in every timed call, while GPU time stayed near 0.58 s. Its Metal wall times ranged from about 1.13 to 5.34 s; the slower samples also had larger host waits. Other warm query/size cases had zero new native allocations. The fixed 12 GiB cache could not retain J5's complete recurring buffer set.

The baseline 12/20/12/20 GiB intervention restores allocation churn when shrinking and removes it after the larger cache fills. It does not reproduce the earlier five-second warm tails, so it establishes an allocation cost without claiming all driver, paging or host-load causes have been isolated. [Instrumented diagnostic, all phases and checks](diagnostics/README.md)

{chr(10).join(variability)}

These are descriptive statistics over six timed samples per run, collected in different sessions. Population SD and coefficient of variation summarize those samples; they are not confidence intervals or a controlled historical speedup. All samples, including tails, remain in the medians. The paired table supplies the controlled before/after comparison.

{chr(10).join(engine_variability)}

This second table describes all three engines in the same current six-round run. Metal GPU execution ranged {span(values(current_j5,'metal','counters','gpu_time_ns'),1e6)} ms while its synchronous host waits ranged {span(values(current_j5,'metal','counters','host_wait_ns'),1e6)} ms. GPU execution remained stable as wall time and host wait varied. These observations do not isolate driver scheduling, paging or competing host activity as the remaining cause. The allocation improvement is verified; the residual timing variation remains unresolved.

{residency_section}

## Full-suite ranges and allocation behavior

{chr(10).join(ranges)}

Peer/Metal ratios divide medians. All six timed calls are retained. The raw receipts include native GPU/host-wait counters, per-call allocations and reuses, peer materialization stages, cache snapshots before and after each record, and complete validation results.

{chr(10).join(counter_table)}

GB means 10^9 bytes; GiB means 2^30 bytes. Cache measurements are after validation and output release, outside timing. Retained idle buffers are accounted native storage, not process RSS. [Audit](audit.json) · [Audit code](audit_results.py) · [Run and host snapshots](run.json)

## Implementation and memory tradeoff

{policy}

[Cache contract](../../../docs/s1/buffer-cache.md) · [Design amendment](../../../docs/adr/0004-context-buffer-cache.md) · [Public API](../../../include/ma_runtime.h)

## Timing and validation

{method}

[Harness](../../h2o_join_allocation.py) · [Shared timed boundary and validation](../../h2o_join_replay.py) · [Peer adapters](../../h2o_join_pandas.py) · [Materializer](../../h2o_join_materialize.py) · [Schema-derived contracts](metal-contract.json)

## Build, environment and provenance

The source gate verifies **{source_files}** native/build, Python, test and benchmark files before and after each case. The native build is `RelWithDebInfo` with `MA_ENABLE_METAL=ON`. Fresh qualification passed 43 Metal and 22 CPU native CTests; Python S1 passed 331 Metal tests with two skipped and 271 CPU tests with 59 skipped. pandas passed 33 with 32 skipped, Polars 33, and compatibility with the previous native library 18. [Qualification logs and counts](qualification/README.md)

| Artifact | SHA-256 |
|---|---|
| Current native library | `{run['library_sha256']}` |
| Previous native library | `{BEFORE_LIBRARY}` |
| Current Metal shader library | `{run['metallib_sha256']}` |
| Current source manifest | `{audit['candidate_source_sha256']}` |
| Shared peer materializer | `{run['materializer_source_sha256']}` |
| Schema-derived contracts | `{run['metal_contract_sha256']}` |
| 10M fixture manifest | `{run['fixture_manifests']['10m']['sha256']}` |
| 100M fixture manifest | `{run['fixture_manifests']['100m']['sha256']}` |

Host: Apple M1 Ultra, 20 CPU cores, 64 GPU cores, 128 GiB memory, macOS {host['macos']}. Versions: Python {versions['python']}, pandas {versions['pandas']}, NumPy {versions['numpy']}, DuckDB {versions['duckdb']}, PyArrow {versions['pyarrow']}, Polars {versions['polars']}. CPU peers use 20 threads; each native context has a 48 GiB budget. Background CPU and desktop workloads stayed active. Recorded one-minute load averages ranged {load_range[0]:.2f}–{load_range[1]:.2f}. The largest recorded native allocator peak was {peak/2**30:.2f} GiB; accounting includes cached buffers and pending reservations, so this is not process RSS or simultaneous physical storage.

Canonical fixtures remain unsorted, unique on the right, with no missing source values and 90% common key domains. Results are complete payload joins, with about 90M output rows at the larger size (100M for J3). Arbitrary duplicate-right and missing-source workloads are outside this benchmark's scope. [Original fixture definitions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md) · [Previous merged report](../{PRIOR}/README.md)

## Replay

Use `{source}` or a descendant retaining its source bytes, the pinned packages and canonical fixtures. Set absolute `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` paths for the interpreter, fixture directory, fresh native build, references and fresh results. Keep the baseline checkout at `{BEFORE}` and use its pinned native image for the paired run.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED MA_S1_POISON MA_TEST_POISON_UNWRITTEN PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
SOURCE_COMMIT={source}
LIBRARY_SHA256=$(shasum -a 256 "$BUILD/libmetalarrow.dylib" | cut -d ' ' -f 1)
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_allocation --mode suite \\
      --source-commit "$SOURCE_COMMIT" --manifest "$DATA/$tier-manifest.json" --query "$query" \\
      --library "$BUILD/libmetalarrow.dylib" --library-sha256 "$LIBRARY_SHA256" \\
      --metal-contract "$BUILD/metal-contract.json" --scratch "$CHECKS" \\
      --seed 20261107 --out "$OUT/$query-$tier.json" || exit
  done
done
```

For J5 pairs, use `--mode paired --query j5` with `--baseline-root` and `--baseline-library` and separate fresh output paths. [Archived runner](run_suite.py) preserves the measured original paths and writes run/host manifests. The audit requires the recorded native binaries and baseline checkout; large fixtures/reference files remain external. Normal auditing follows the already-verified large-file hash chains; `--rehash-large` rehashes those bytes after timing.

```bash
python3 -B bench/results/{NAME}/audit_results.py --root "$PWD"
python3 -B bench/results/{NAME}-paired/audit_results.py --root "$PWD" --mode paired
```
'''
    paired_report = f'''# Paired J5 allocation comparison on M1 Ultra

Current implementation `{source}` versus merged baseline `{BEFORE}`. One warmup and eight balanced AB/BA timed rounds per arm at each size give **36 fully validated outputs**. Times are end-to-end wall-clock milliseconds, including fresh pandas snapshots and complete pandas output.

{pair_table}

{pair_counter_table}

Every sample is retained. Ratio-of-median summaries above differ from the median per-round ratios stored in the receipts. Separate native contexts and module namespaces keep both implementations isolated. Each context has its own 48 GiB budget. Their combined retained memory and interleaving differ from the three-engine suite, so absolute times across reports are not interchangeable.

[10M receipt](j5-10m.json) · [100M receipt](j5-100m.json) · [Audit](audit.json) · [Audit code](audit_results.py) · [Run/host snapshots](run.json) · [Qualification](qualification/README.md) · [Complete methodology and full suite](../{NAME}/README.md)
'''
    summary = {'source':source,'benchmark_validated_outputs':246,'diagnostic_validated_outputs':12,
               'residency_diagnostic':residency['summary'] if residency else None,
               'suite_case_wins':case_wins,'suite_round_wins':round_wins,'paired_medians_ms':{t:pairs['j5',t]['median_ms'] for t in ('10m','100m')},
               'historical_j5_100m_statistics_ms':previous_stats,'current_j5_100m_statistics_ms':current_stats,
               'current_j5_100m_engine_statistics_ms':current_engine_stats,
               'native_peak_bytes':peak,'load_range':load_range}
    return root_section, report, paired_report, qualification, diagnostics_text, diagnostic_summary, summary


def main():
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--report-dir',type=Path)
    parser.add_argument('--paired-dir',type=Path)
    parser.add_argument('--profile-dir',type=Path,default=PROFILE)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    if args.write and not FINAL_REPORT_READY:
        raise RuntimeError('Final report writing is pending the isolated residency diagnostic outcome')
    root = args.root.resolve(strict=True)
    out = (args.report_dir or root/'bench/results'/NAME).resolve(strict=True)
    paired = (args.paired_dir or out.with_name(NAME+'-paired')).resolve(strict=True)
    section, report, pair_report, qual, diag_text, diag_summary, summary = render(root,out,paired,args.profile_dir)
    if args.write:
        residency = residency_diagnostic()
        if residency is None:
            raise RuntimeError('The completed residency audit is required before final report writing')
        original = (root/'README.md').read_text()
        begin = original.index('## H2O join benchmarks on M1 Ultra\n')
        end = original.index('## Benchmarks against PyArrow\n',begin)
        (out/'README.md').write_text(report)
        (paired/'README.md').write_text(pair_report)
        for directory in (out,paired):
            (directory/'qualification/README.md').write_text(qual)
            shutil.copyfile(BUILD/'audit_results.py',directory/'audit_results.py')
            if Path(__file__).resolve() != (directory/'write_report.py').resolve():
                shutil.copyfile(Path(__file__),directory/'write_report.py')
        diagnostics = out/'diagnostics'
        diagnostics.mkdir(exist_ok=True)
        for name in ('cache-probe.json','cache_probe.py','cache-probe.log'):
            shutil.copyfile(args.profile_dir/name,diagnostics/name)
        (diagnostics/'README.md').write_text(diag_text)
        (diagnostics/'evidence.json').write_text(json.dumps(diag_summary,indent=2)+'\n')
        residency_dir = out/'residency-diagnostic'
        for name,path in residency['files'].items():
            target = residency_dir/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
        (residency_dir/'README.md').write_text(residency['report'])
        (residency_dir/'archive-manifest.json').write_text(json.dumps({
            'scope':'Text-only archive of a rejected, instrumented prototype; no benchmark samples replaced',
            'validated_outputs':27,'failed_attempt_warmups_excluded':1,
            'binaries_archived':False,'files':residency['manifest']},indent=2)+'\n')
        (root/'README.md').write_text(original[:begin]+section+original[end:])
    print(json.dumps({**summary,'final_report_ready':FINAL_REPORT_READY,'written':args.write},indent=2))


if __name__ == '__main__':
    main()
