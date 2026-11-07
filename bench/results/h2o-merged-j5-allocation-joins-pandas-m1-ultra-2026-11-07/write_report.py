"""Render the merged-version join report after the complete receipt audit passes.

Run with --write only when all ten cases and the independent audit are complete.
Without --write, this validates the evidence and prints the resulting summary.
Receipts, manifests, native artifacts and qualification logs are never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import median, pstdev

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
BUILD = ROOT.parent / 'h2o-j5-allocation-merged-native'
NAME = 'h2o-merged-j5-allocation-joins-pandas-m1-ultra-2026-11-07'
SOURCE = '013f32478a5f002c0b9b259798a3b7d4227543f3'
IMPLEMENTATION = '2036ba24fccc1c998a20a1fb73322fccbc2e7c3e'
PRIOR = 'h2o-j5-allocation-pandas-m1-ultra-2026-11-07'
HISTORICAL_BASELINE = 'ad62b1549b498a5221629045035189865dd78062'
PINNED_LIBRARY_SHA256 = '8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa'
FINAL_REPORT_READY = True  # Complete 210-output audit passed; root authorized final documentation.
ARMS = ('metal', 'duckdb', 'pyarrow')
NAMES = {'metal': 'Metal Arrow', 'duckdb': 'DuckDB', 'pyarrow': 'PyArrow'}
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


def stats(numbers):
    return {'median': median(numbers), 'min': min(numbers), 'max': max(numbers),
            'population_sd': pstdev(numbers), 'cv_percent': 100*pstdev(numbers)/(sum(numbers)/len(numbers))}


def render(root, out):
    run, audit = read(out / 'run.json'), read(out / 'audit.json')
    assert run.get('completed_at_utc') and not run.get('failure')
    assert run['mode'] == 'suite' and run['measured_commit'] == SOURCE
    assert run['base_main'] == SOURCE, 'The rerun must identify the verified merged main'
    assert run['baseline_commit'] == HISTORICAL_BASELINE
    assert audit['audit_passed'] and audit['audit_scope'] == 'complete ten-case suite'
    assert audit['mode'] == 'suite' and audit['cases'] == 10
    assert audit['validated_outputs'] == 210 and audit['measured_commit'] == SOURCE
    assert PINNED_LIBRARY_SHA256 is not None
    assert run['library_sha256'] == audit['library_sha256'] == PINNED_LIBRARY_SHA256
    assert run['metallib_sha256'] == audit['metallib_sha256']
    build = read(out / 'qualification/build-source.json')
    assert build['source_commit'] == SOURCE and build['library_sha256'] == PINNED_LIBRARY_SHA256
    assert build['metallib_sha256'] == run['metallib_sha256']
    audited = {item['case']: item for item in audit['results']}
    receipts = {}
    for case in run['cases']:
        path = out / case['result']
        assert digest(path) == case['result_sha256'], path
        receipt = read(path)
        assert case['exit_code'] == 0 and receipt.get('completed_at_utc')
        assert receipt['timed_sources_rechecked_at_completion']
        assert receipt['source_commit'] == SOURCE
        assert receipt['median_ms'] == case['median_ms']
        for arm, value in receipt['median_ms'].items():
            assert value == median(values(receipt, arm, 'ms')) == audited[path.stem]['stats_ms'][arm]['median']
            assert receipt['range_ms'][arm] == {'min': min(values(receipt, arm, 'ms')), 'max': max(values(receipt, arm, 'ms'))}
        receipts[receipt['query'], receipt['tier']] = receipt
    assert set(receipts) == {(q, t) for q in QUERIES for t in ('10m', '100m')}
    assert sum(r['completed_full_validations'] for r in receipts.values()) == 210
    first = receipts['j1', '10m']
    inheritance = read(out / 'qualification/inheritance.json')
    assert inheritance == run['qualification_inheritance']
    assert inheritance['qualified_source_commit'] == IMPLEMENTATION
    assert inheritance['measured_source_commit'] == inheritance['archive_commit'] == SOURCE
    assert inheritance['source_bytes_equal']
    version_keys = ('python', 'pandas', 'numpy', 'duckdb', 'pyarrow', 'polars')
    versions = {k: first[k] for k in version_keys}
    assert all({k: receipt[k] for k in version_keys} == versions for receipt in receipts.values())
    source_files = first['source_provenance']['metal']['source_file_count']
    assert all(r['source_provenance']['metal']['source_file_count'] == source_files for r in receipts.values())
    assert inheritance['source_file_count'] == source_files

    table = ['| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for query, operation in QUERIES.items():
        cells = [query.upper(), operation]
        for tier in ('10m', '100m'):
            medians = receipts[query, tier]['median_ms']
            cells.extend(f'**{ms(medians[a])}**' if medians[a] == min(medians.values()) else ms(medians[a]) for a in ARMS)
        table.append(row(cells))
    table = '\n'.join(table)
    case_wins, round_wins = audit['case_wins_including_ties']['metal'], audit['sole_fastest_rounds']['metal']
    case_text = 'all ten cases' if case_wins == 10 else f'{case_wins} of ten cases'
    win_text = f'Metal Arrow had the lowest median in **{case_text}** and finished first in **{round_wins} of 60 timed rounds**.'
    if audit['tied_case_medians']:
        win_text += f' The case count includes ties; {audit["tied_case_medians"]} cases had tied medians.'
    if audit['tied_rounds']:
        win_text += f' Another {audit["tied_rounds"]} rounds had tied fastest times.'
    for arm in ('duckdb', 'pyarrow'):
        count = audit['case_wins_including_ties'][arm]
        if count:
            win_text += f' {NAMES[arm]} had the lowest median in {count} cases.'

    ranges = ['| Case / raw receipt | Metal Arrow range, ms | DuckDB range, ms | PyArrow range, ms | Metal wins vs DuckDB / PyArrow |',
              '|---|---:|---:|---:|---:|']
    ratios = ['| Case | DuckDB / Metal median | PyArrow / Metal median | Output rows |', '|---|---:|---:|---:|']
    cache_rows = ['| Case | New native allocations / timed call | Buffer reuses / timed call | Cache limit, GiB | Idle cache after output release, GB |',
                  '|---|---:|---:|---:|---:|']
    peer_faster_cases = []
    for tier in ('10m', '100m'):
        for query in QUERIES:
            receipt = receipts[query, tier]
            comparisons, medians = receipt['metal_paired_comparison'], receipt['median_ms']
            spans = [f'{ms(receipt["range_ms"][a]["min"])}–{ms(receipt["range_ms"][a]["max"])}' for a in ARMS]
            ranges.append(row([f'[{query.upper()} · {tier.upper()}]({query}-{tier}.json)', *spans,
                               f'{comparisons["duckdb"]["wins"]}/6 / {comparisons["pyarrow"]["wins"]}/6']))
            ratios.append(row([f'{query.upper()} · {tier.upper()}', f'{medians["duckdb"]/medians["metal"]:.2f}×',
                               f'{medians["pyarrow"]/medians["metal"]:.2f}×', f'{receipt["output_rows"]:,}']))
            cache_rows.append(row([f'{query.upper()} · {tier.upper()}',
                                   span(values(receipt, 'metal', 'counters', 'native_allocations'), digits=0),
                                   span(values(receipt, 'metal', 'counters', 'cached_reuses'), digits=0),
                                   span(values(receipt, 'metal', 'cache_after_record', 'cache_limit_bytes'), 2**30, 3),
                                   span(values(receipt, 'metal', 'cache_after_record', 'cached_bytes'), 1e9, 3)]))
            faster = {arm: sum(sample['arms'][arm]['ms'] < sample['arms']['metal']['ms']
                               for sample in receipt['rounds']) for arm in ('duckdb', 'pyarrow')}
            if any(faster.values()):
                peer_text = ' and '.join(f'{NAMES[arm]} was faster in {count}/6 rounds'
                                         for arm, count in faster.items() if count)
                peer_faster_cases.append(
                    f'{query.upper()}/{tier.upper()} Metal ranged **{span(values(receipt, "metal", "ms"))} ms**; {peer_text}')
    round_variability = ''
    if peer_faster_cases:
        round_variability = ('Individual rounds also varied: ' + '. '.join(peer_faster_cases) +
                             '. All samples remain in the medians and ranges. These observations do not isolate a code regression from differences in host conditions between runs.')
    j5 = receipts['j5', '100m']
    j5_stats = {arm: stats(values(j5, arm, 'ms')) for arm in ARMS}
    j5_gpu = span(values(j5, 'metal', 'counters', 'gpu_time_ns'), 1e6)
    j5_wait = span(values(j5, 'metal', 'counters', 'host_wait_ns'), 1e6)
    j5_alloc = span(values(j5, 'metal', 'counters', 'native_allocations'), digits=0)
    j5_reuse = span(values(j5, 'metal', 'counters', 'cached_reuses'), digits=0)
    j5_idle = span(values(j5, 'metal', 'cache_after_record', 'cached_bytes'), 1e9, 3)
    j5_summary = (f'J5 at 100M had a **{j5["median_ms"]["metal"]/1000:.3f} s** Metal median and a '
                  f'**{span(values(j5, "metal", "ms"), 1000)} s** range. Every timed call made '
                  f'**{j5_alloc} new native allocations** and **{j5_reuse} buffer reuses**. '
                  'These six samples describe this rerun; they do not establish that the previously observed variability has been eliminated.')
    variability = ['| J5/100M engine | Median, ms | Range, ms | Population SD, ms | Coefficient of variation |',
                   '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        s = j5_stats[arm]
        variability.append(row([NAMES[arm], ms(s['median']), f'{ms(s["min"])}–{ms(s["max"])}',
                                ms(s['population_sd']), f'{s["cv_percent"]:.1f}%']))
    loads = [run['start_load'], run['end_load'], run['after_10m_load'], run['after_100m_load'],
             *(case['host_load'] for case in run['cases'])]
    load_min, load_max = min(x['load_average'][0] for x in loads), max(x['load_average'][0] for x in loads)
    match = re.search(r'used = ([0-9.]+)([MG])', run['start_load']['swap'])
    assert match, 'Expected recorded macOS swap occupancy'
    swap_start_gib = float(match.group(1)) / (1024 if match.group(2) == 'M' else 1)
    peak = max(sample['native_memory_with_result']['peak_bytes'] for receipt in receipts.values()
               for sample in [receipt['warmups']['metal'], *(item['arms']['metal'] for item in receipt['rounds'])])
    host = run['host']
    assert host['cpu'] == 'Apple M1 Ultra' and host['cpu_cores'] == 20 and host['gpu_cores'] == 64
    assert host['memory_bytes'] == 128 * 2**30
    assert all(receipt['pyarrow_threads'] == 20 and receipt['polars_oracle_threads'] == 20 for receipt in receipts.values())
    source_gate = audit['candidate_source_sha256']
    assert inheritance['source_sha256'] == source_gate
    qual = audit['qualification_logs']
    assert qual['ctest.log']['ctest_pass_counts'] == [43]
    s1 = qual['python-s1-metal.log']
    assert (s1['tests_run'], s1['tests_passed'], s1['tests_skipped']) == (333, 331, 2)
    assert (out / 'qualification/inheritance.json').is_file()
    assert qual['prior-implementation/cpu/ctest.log']['ctest_pass_counts'] == [22]
    inherited_counts = (
        ('Python S1, CPU', 'cpu/python-s1-cpu.log', 330, 271, 59),
        ('pandas, Metal', 'python-pandas-metal.log', 65, 33, 32),
        ('Polars, Metal', 'python-polars-metal.log', 33, 33, 0),
        ('Previous native library compatibility', 'python-old-library-compat.log', 18, 18, 0),
    )
    inherited_rows = ['| Inherited check from the identical implementation | Passed | Skipped | Original log |',
                      '|---|---:|---:|---|',
                      '| Native CPU CTest | 22 | 0 | [cpu/ctest.log](prior-implementation/cpu/ctest.log) |']
    for label, filename, total, passed, skipped in inherited_counts:
        evidence = qual['prior-implementation/' + filename]
        assert (evidence['tests_run'], evidence['tests_passed'], evidence['tests_skipped']) == (total, passed, skipped)
        inherited_rows.append(row([label, passed, skipped, f'[{filename}](prior-implementation/{filename})']))
    qualification = f'''# Qualification for the merged-version rerun

These checks were run again on the freshly built merged revision `{SOURCE}` before performance measurement. Skipped tests are not counted as passes.

| Fresh check | Passed | Skipped | Log |
|---|---:|---:|---|
| Native Metal CTest | 43 | 0 | [ctest.log](ctest.log) |
| Python S1, Metal | 331 | 2 | [python-s1-metal.log](python-s1-metal.log) |

The S1 suite ran 333 tests with a positively verified Metal context and the selected new native library. It includes writable-output lifetime, mutation, independent-column ownership, context closure, failure cleanup, ABI and prior-library fallback coverage. Native cache checks cover bounded automatic growth, multiphase reuse, explicit limits, trimming, budget admission and live exports. Instrumented qualification is separate from the uninstrumented benchmark processes.

[Build/source identity](build-source.json) · [Configure](configure.log) · [Build](build.log)

The broader prior qualification is preserved under [prior-implementation/](prior-implementation/README.md). Those CPU, pandas, Polars and old-library checks were run on implementation `{IMPLEMENTATION}` before the previous benchmark, and were **not repeated for this rerun**. [Inheritance and source-equivalence evidence](inheritance.json) identifies their origin and verifies that the {source_files} relevant source files are unchanged in the merged revision. The audit hashes fresh and inherited evidence separately.

{chr(10).join(inherited_rows)}
'''
    root_section = f'''## H2O join benchmarks on M1 Ultra

The November 7, 2026 fresh rerun measured merged version `{SOURCE[:7]}` against DuckDB and PyArrow at 10M and 100M rows. {win_text} Times are median wall-clock **milliseconds**, starting with the same prepared pandas frames and ending with complete pandas results. Bold marks the fastest engine at each size; every join returns all 9–13 result columns.

{table}

{j5_summary}

{round_variability}

The merged automatic Metal buffer cache grows from a quarter of the available context budget toward the observed owned-plus-cached working set, capped at half. Explicit cache limits stay fixed; cached buffers stay budgeted and live pandas/NumPy outputs remain protected. J5/100M retained {j5_idle} GB of idle storage after output release. Fresh input snapshots, categorical validation and complete pandas output construction remain inside timing.

The M1 Ultra had 20 CPU cores, 64 GPU cores and 128 GiB memory. The environment used pandas {versions['pandas']}, DuckDB {versions['duckdb']} and PyArrow {versions['pyarrow']}; both peers used 20 compute threads. Inputs are the unchanged, unsorted H2O fixtures with unique right keys, no missing source values and 90% shared key domains. String columns are pandas categoricals. The 100M cases return roughly 90M rows, or all 100M for J3.

Timing includes input snapshots or conversion, categorical key alignment, registration, the full join and pandas output construction. File reads, preparing common pandas frames, creating contexts, garbage collection and validation are outside timing. Each engine ran one warmup and six timed calls per case, covering all six engine-order permutations. All **210 outputs** passed exact full-column, missing-value, dtype and categorical-dictionary checks.

Background CPU and desktop workloads remained active; the report retains every sample, range, allocation counter and host-load snapshot. This rerun changes no implementation. The earlier controlled J5 before/after comparison and rejected residency experiment remain separate historical evidence; differences between runs do not establish a code improvement or regression.

[Merged-version results and replay](bench/results/{NAME}/README.md) · [Previous allocation investigation](bench/results/{PRIOR}/README.md) · [Earlier paired J5 comparison](bench/results/{PRIOR}-paired/README.md) · [Earlier residency experiment](bench/results/{PRIOR}/residency-diagnostic/README.md)

'''
    report = fr'''# Merged J5 allocation reuse: H2O joins on M1 Ultra

This fresh November 7, 2026 rerun measures all five H2O joins at 10M and 100M rows on merged revision **`{SOURCE}`**, verified against `origin/main` before measurement. The implementation, shared peer adapters and validator are unchanged from `{IMPLEMENTATION}`; the source gate verifies all **{source_files}** relevant native/build, Python, test and benchmark files against the merged Git blobs before and after every case.

{win_text} All **210 warmup and timed outputs** passed complete validation. Times are median wall-clock **milliseconds** from prepared pandas inputs through complete pandas outputs, with the fastest engine at each size bolded.

{table}

Peer/Metal ratios divide the medians, rather than taking the median of per-round ratios. Ratios above 1 favor Metal Arrow. Every result includes all 9–13 output columns.

{chr(10).join(ratios)}

## Sample ranges

{chr(10).join(ranges)}

All six timed calls are retained for every engine and case; no slow samples were excluded. The receipts preserve every sample, engine order, peer materialization stage, native counters and paired-ratio summary. [Complete audit](audit.json) · [Audit code](audit_results.py) · [Run and host snapshots](run.json)

{round_variability}

## J5 variability and allocation reuse

{j5_summary}

{chr(10).join(variability)}

Population SD and coefficient of variation are descriptive summaries of six timed samples per engine, not confidence intervals. Metal GPU execution ranged **{j5_gpu} ms** while synchronous host commit/wait ranged **{j5_wait} ms**. Those counters distinguish GPU execution from host-side elapsed time; they do not identify an underlying OS cause for timing differences. All samples remain in the medians.

{chr(10).join(cache_rows)}

GB means 10^9 bytes; GiB means 2^30 bytes. Cache observations occur outside the call timer, after validation and output release. Retained cache is accounted native storage, not measured RSS or physical residency. Live outputs remain charged and cannot be reused until their last owner releases them.

The merged automatic cache starts at a quarter of the memory budget after external reservations. Successful owned allocations can grow its limit to the observed owned-plus-cached storage, capped at half the available budget. Pending reservations and borrowed storage do not grow the target. Explicit limits disable automatic growth, including zero; trimming frees idle storage without changing policy. Cached bytes remain subject to the hard context budget and can be evicted for new admissions. [Cache contract](../../../docs/s1/buffer-cache.md) · [Design amendment](../../../docs/adr/0004-context-buffer-cache.md)

The previous [controlled J5 comparison](../{PRIOR}-paired/README.md), [cache-cap intervention](../{PRIOR}/diagnostics/README.md) and [rejected residency prototype](../{PRIOR}/residency-diagnostic/README.md) are historical evidence preserved separately. They were not rerun here and their outputs are not included in this run's 210 checks. The prototype is not part of the measured production library.

## Timing and validation

Each query and size runs sequentially in a fresh process. Every engine runs one warmup and six timed calls, covering all six engine permutations exactly once. Every engine occupies each position twice, and every ordered within-round adjacent pair occurs twice. This yields 21 checked outputs per case and 210 overall. [Harness](../../h2o_join_allocation.py) · [Serial runner](run_suite.py)

Timing starts with the same prepared pandas frames and ends with an eager, complete pandas result. It includes fresh key snapshots and, for fused inner joins, payload snapshots, plus key-label alignment, native execution and pandas output construction. DuckDB registration, SQL execution, numeric `.df()` export and category reconstruction are timed. PyArrow's numeric `Table.from_pandas`, full-payload join, `.to_pandas()` and category reconstruction are timed. The peer adapters and read-only `Series.array.codes` access are unchanged. File reads, common categorical preparation, native/DuckDB context creation, garbage collection and validation are excluded. [Peer adapters](../../h2o_join_pandas.py) · [Shared materialization](../../h2o_join_materialize.py)

For J1, J2, J4 and J5, completed GPU output buffers transfer directly into writable pandas storage through independent column owners. Retained pandas/NumPy views keep their columns alive and included in the native allocation budget; they cannot be reused by the allocation cache while still live. Fresh input snapshots and normal categorical-code validation remain in the timed call. J5 at 100M still imports 5.8 GB per call. J3 retains the existing left-join route, including pandas copy-on-write sharing of unchanged left payloads. [Python ownership adapter](../../../python/metal_arrow/_join.py) · [Native public contract](../../../include/ma_arrow.h)

Each case rehashes the canonical inputs and independent Polars row-index reference. Every complete output is compared with all input payloads in bounded batches: every value, null mask, column, row count, unique-left-row coverage, pandas dtype and categorical dictionary must match. J3 uses float64/NaN for missing right integer payloads in every engine. Row ordering is reconciled for validation; Metal preserves left order. [Full-output replay](../../h2o_join_replay.py)

All Metal calls require the exact schema-derived number and byte total of fresh imports, with zero residency hits. Native counters must show one GPU operation and three command buffers per call, with six dispatches for J1/J2/J4, seven for packed J5 and three for J3. Source files and native library bytes are verified before and after each case; recorded runtime module mappings and native bindings are checked against the selected images. The writable gather/data/retain/release symbols must map to the new binary. [Snapshot contracts](metal-contract.json) · [Independent receipt audit](audit.json)

The unchanged harness retains `{HISTORICAL_BASELINE}` as its historical fixture/reference baseline. The measured merged revision is `{SOURCE}`, verified against `origin/main` before the run. These identities serve different purposes; the historical baseline does not identify the library timed in this rerun.

## Build and qualification

The fresh build uses `RelWithDebInfo`, `MA_ENABLE_METAL=ON`. All **43 native Metal CTests passed**. Fresh Python S1 qualification ran **333 tests: 331 passed and two skipped**, with a positively verified Metal context and library identity. The wider prior CPU, pandas, Polars and old-library qualification remains historical evidence for the identical source files; it was not rerun or relabeled as fresh. [Qualification counts, provenance and logs](qualification/README.md)

| Artifact | SHA-256 |
|---|---|
| Fresh native library | `{run['library_sha256']}` |
| Metal shader library | `{run['metallib_sha256']}` |
| Relevant source manifest | `{source_gate}` |
| Shared peer materializer | `{run['materializer_source_sha256']}` |
| Schema-derived contracts | `{run['metal_contract_sha256']}` |
| 10M fixture manifest | `{run['fixture_manifests']['10m']['sha256']}` |
| 100M fixture manifest | `{run['fixture_manifests']['100m']['sha256']}` |

The benchmark runs without Metal API/shader validation or poison instrumentation. The library's actual mapped path and bytes are recorded rather than inferred from a version string.

## Host and scope

The host was an Apple M1 Ultra with 20 CPU cores, 64 GPU cores, 128 GiB unified memory and macOS {host['macos']}. Versions were Python {versions['python']}, pandas {versions['pandas']}, NumPy {versions['numpy']}, DuckDB {versions['duckdb']}, PyArrow {versions['pyarrow']} and Polars {versions['polars']}. Both CPU peers used 20 compute threads. The native context had a 48 GiB allocation limit.

Background CPU and desktop workloads remained active. Recorded one-minute load averages ranged from **{load_min:.2f} to {load_max:.2f}**. Swap already in use at the start was **{swap_start_gib:.2f} GiB**; this occupancy does not measure per-call swap I/O. The largest recorded native allocator peak was **{peak/2**30:.2f} GiB**. Native accounting includes cached buffers and pending reservations; it is not process RSS or simultaneous physical storage. [Host snapshots](run.json)

The canonical fixtures remain unsorted, with unique right keys, no missing source values and 90% common key domains. This measures prepared-pandas, full-payload joins on those fixtures. File loading and arbitrary duplicate-right or missing-source workloads are outside its scope. [Original fixtures and query definitions](../h2o-joins-pandas-m1-ultra-2026-11-07/README.md)

No implementation changed for this rerun. The [previous three-engine suite](../{PRIOR}/README.md) and [controlled J5 before/after comparison](../{PRIOR}-paired/README.md) are preserved. Fresh host conditions and allocation-cache histories can change absolute times. The paired comparison uses two independently verified Metal contexts, unlike this suite's single Metal context. Cross-run differences do not isolate a code improvement or regression.

## Replay

Start from `{SOURCE}` or a descendant retaining the same source bytes. Use the pinned package environment and original canonical manifests. Set `PY`, `DATA`, `BUILD`, `CHECKS` and `OUT` to the interpreter, existing fixture directory, a fresh build directory, external reference directory and a fresh result directory. Use absolute paths and the actual rebuilt library digest; never relabel new bytes with the archived digest.

```bash
cmake -S . -B "$BUILD" -DMA_ENABLE_METAL=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$BUILD" --target macore -j 8
unset MTL_DEBUG_LAYER MTL_SHADER_VALIDATION MA_POISON_FREED MA_S1_POISON MA_TEST_POISON_UNWRITTEN PYTHONOPTIMIZE
export PYTHONPATH="$PWD/python" POLARS_MAX_THREADS=20 MA_MEMORY_LIMIT=51539607552
"$PY" -B -m bench.h2o_join_contract --out "$BUILD/metal-contract.json"
SOURCE_COMMIT={SOURCE}
LIBRARY_SHA256=$(shasum -a 256 "$BUILD/libmetalarrow.dylib" | cut -d ' ' -f 1)
mkdir -p "$CHECKS" "$OUT"
for tier in 10m 100m; do
  for query in j1 j2 j3 j4 j5; do
    "$PY" -B -m bench.h2o_join_allocation --mode suite \
      --source-commit "$SOURCE_COMMIT" \
      --manifest "$DATA/$tier-manifest.json" --query "$query" \
      --library "$BUILD/libmetalarrow.dylib" --library-sha256 "$LIBRARY_SHA256" \
      --metal-symbol ma_chunked_inner_gather_i32_writable \
      --metal-symbol ma_writable_buffer_data \
      --metal-symbol ma_writable_buffer_retain \
      --metal-symbol ma_writable_buffer_release \
      --metal-contract "$BUILD/metal-contract.json" \
      --scratch "$CHECKS" --seed 20261107 --out "$OUT/$query-$tier.json" || exit
  done
done
```

The archived [runner](run_suite.py) also records host snapshots and case hashes; it preserves the original local paths as provenance. The [audit](audit_results.py) requires the retained original native library and metallib at their recorded paths. Large fixture/reference files remain external; normal auditing follows their recorded verified hash chain. Add `--rehash-large` to stream those bytes again. From the repository root:

```bash
python3 -B bench/results/{NAME}/audit_results.py --root "$PWD"
```
'''
    summary = {'source': SOURCE, 'validated_outputs': 210, 'case_wins': case_wins,
               'round_wins': round_wins, 'load_range': [load_min, load_max],
               'native_peak_bytes': peak, 'versions': versions,
               'j5_100m_ms': j5_stats, 'j5_100m_allocations': j5_alloc,
               'j5_100m_reuses': j5_reuse}
    return root_section, report, qualification, summary


def main():
    if not __debug__:
        raise RuntimeError('Run this evidence checker without Python optimization')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--report-dir', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = (args.report_dir or root / 'bench/results' / NAME).resolve(strict=True)
    section, report, qualification, summary = render(root, out)
    if args.write and not FINAL_REPORT_READY:
        raise RuntimeError('Final documentation awaits root review of the complete audit')
    if args.write:
        readme = root / 'README.md'
        current = readme.read_text()
        begin = current.index('## H2O join benchmarks on M1 Ultra\n')
        end = current.index('## Benchmarks against PyArrow\n', begin)
        (out / 'README.md').write_text(report)
        (out / 'qualification/README.md').write_text(qualification)
        shutil.copyfile(BUILD / 'audit_results.py', out / 'audit_results.py')
        if Path(__file__).resolve() != (out / 'write_report.py').resolve():
            shutil.copyfile(Path(__file__), out / 'write_report.py')
        readme.write_text(current[:begin] + section + current[end:])
    print(json.dumps({**summary, 'final_report_ready': FINAL_REPORT_READY, 'written': args.write}, indent=2))


if __name__ == '__main__':
    main()
