"""Render additional M4 evidence without changing the existing M1 benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

SOURCE = '2b931173d73b14ff437ff680ba8146436f4524f3'
ENGINES = ('metal', 'duckdb', 'pyarrow')
LABELS = ('Metal Arrow', 'DuckDB', 'PyArrow')
OPERATIONS = (
    'Sum v1 by id1', 'Sum v1 by id1, id2',
    'Sum v1 and mean v3 by id3', 'Mean of v1, v2, v3 by id4',
    'Sum of v1, v2, v3 by id6', 'Median and sample std of v3 by id4, id5',
    'Max v1 − min v2 by id3', 'Top two v3 by id6',
    'Squared Pearson correlation of v1 and v2 by id2, id4',
    'Sum v3 and count rows by all six IDs',
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(out):
    audit, run = read(out / 'audit.json'), read(out / 'run.json')
    assert audit['audit_passed'] is True
    assert audit['measured_commit'] == SOURCE
    assert audit['run_sha256'] == sha(out / 'run.json')
    assert (audit['reported_validations'], audit['historical_validations'], audit['timed_rounds']) == (492, 136, 144)
    assert run['host']['cpu'] == 'Apple M4 Max' and run['host']['cpu_cores'] == 16
    assert run['host']['gpu_cores'] == 40 and run['host']['memory_bytes'] == 128 * 2**30
    assert run['host']['macos'] == '26.6.2' and run['threads'] == 16
    assert run['package_versions'] == {'python': '3.14.2', 'numpy': '2.3.5', 'pandas': '3.0.5', 'duckdb': '2.0.0', 'pyarrow': '23.0.0', 'polars': '1.40.0'}
    cases = {r['case']: r for r in audit['results']}
    assert set(cases) == {f'q{q}-{tier}' for tier in ('10m', '100m') for q in range(1, 11)}
    counts = audit['case_wins_including_ties']
    round_counts = audit['sole_fastest_rounds']
    summary = '; '.join(f'{label} {counts[engine]}/20' for engine, label in zip(ENGINES, LABELS))
    rounds = '; '.join(f'{label} {round_counts[engine]}/144' for engine, label in zip(ENGINES, LABELS))
    table = ['| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for q, operation in enumerate(OPERATIONS, 1):
        cells = []
        for tier in ('10m', '100m'):
            values = [cases[f'q{q}-{tier}']['stats_ms'][e]['median'] for e in ENGINES]
            best = min(values)
            cells.extend(f'**{v:,.2f}**' if v == best else f'{v:,.2f}' for v in values)
        table.append(f'| Q{q} | {operation} | ' + ' | '.join(cells) + ' |')
    table = '\n'.join(table)
    timing = ('Metal Arrow includes fresh pandas input snapshots, native execution and fully materialized pandas output. '
              'PyArrow includes pandas-to-Arrow conversion and pandas output. **DuckDB registration is outside the timer**; '
              'the timed call executes the registered pandas scan and returns `.df()`. Shared input loading, frame/context setup, '
              'garbage collection, oracle preparation and validation are outside timing.')
    schedule = ('Q1–Q5, Q7 and Q8 use eight balanced timed rounds; Q10 uses four; Q6 and Q9 use all six three-engine permutations. '
                'One separately recorded warmup per arm is excluded from medians. The original schedules retain a historical Metal '
                '`540fdc2` arm for eight queries, built afresh on the M4 and excluded from the displayed results and winner counts. '
                'All **492 outputs from the three reported engines** passed full validation; **136 historical outputs** also passed '
                '(**628 total**). All samples are retained.')
    methods = ('The same canonical unsorted fixtures use seed 108, K=100 and no source missing values. Q10 has one distinct six-key '
               'tuple per input row and materializes all 10M/100M rows. Keys, integer results, Q8 top-two values and Q6 medians are exact; '
               'other floating aggregates use the existing tolerances. Q9 is checked against Polars and exact rational centered moments.')
    adapters = ('Q6 uses GPU grouping with a native CPU exact-median/sample-standard-deviation finisher. PyArrow Q6 uses grouped lists '
                'and per-group exact quantiles (2 workers at 10M, 8 at 100M); Q8 retains its top-two adapter, and Q9 its streaming Acero '
                'integer-moment composition. An archived, checked shim changes only CPU thread settings and related diagnostic messages '
                'from 20 to 16; the Q6 quantile task partitioning follows that setting. Query logic, timing boundaries, validation and '
                'execution order are unchanged. Production Metal Arrow source is unmodified.')
    qualification = read(out / 'qualification' / 'checks.json')
    assert qualification['passed'] and qualification['fresh_build']
    assert qualification['source_commit'] == SOURCE
    scopes = '; '.join(f"{c['id']}: {c['tests_passed']} passed, {c['tests_skipped']} skipped" for c in qualification['checks'])
    q10 = cases['q10-100m']['stats_ms']
    q10_range = 'Q10/100M ranges: ' + '; '.join(f"{label} **{q10[e]['min']:,.2f}–{q10[e]['max']:,.2f} ms**" for e, label in zip(ENGINES, LABELS)) + '.'
    environment = ('Apple M4 Max: 16 CPU cores, 40 GPU cores, 128 GiB RAM, macOS 26.6.2. Python 3.14.2, NumPy 2.3.5, '
                   'pandas 3.0.5, DuckDB 2.0.0, PyArrow 23.0.0 and Polars oracle 1.40.0. DuckDB, PyArrow and Polars use 16 threads; '
                   'Metal has a 48 GiB native memory budget.')
    caution = ('This was a shared, unisolated machine. The M1 and M4 tables are separate measurements with host-specific CPU thread '
               'counts (20 and 16); their differences do not isolate hardware effects. Raw timings, ranges and host load/power/GPU/swap '
               'snapshots are retained in the report.')
    snippet = f'''## H2O group-by benchmarks on M4 Max

The November 8, 2026 run measured merged main `2b93117` with a fresh M4 native build. Times are median end-to-end wall-clock **milliseconds**, from prepared pandas inputs to fully materialized pandas results. Bold marks every engine tied for the fastest median at each size.

{table}

Lowest case medians, including ties: {summary}. Sole-fastest timed rounds: {rounds}. Tied case medians: {audit['tied_case_medians']}; tied rounds: {audit['tied_rounds']}.

{environment}

{timing}

{schedule}

{q10_range}

{adapters}

{caution}

[Full M4 results, ranges, validation and replay](bench/results/{out.name}/README.md)

'''
    detailed = ['# H2O group-by results on M4 Max — November 8, 2026', '',
        f'Measured merged source: `{SOURCE}`. Fresh M4 builds and validation precede this run.', '',
        environment, '', f"Run interval (UTC): {run['started_at_utc']} through {run['completed_at_utc']}.", '',
        timing, '', schedule, '', methods, '', adapters, '',
        f'Lowest case medians, including ties: {summary}. Sole-fastest timed rounds: {rounds}. '
        f"Tied cases: {audit['tied_case_medians']}; tied rounds: {audit['tied_rounds']}.", '',
        'Times below are milliseconds: median [minimum, maximum]. Historical-arm samples remain in the raw receipts.', '',
        '| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB / Metal | PyArrow / Metal |',
        '|---|---|---:|---:|---:|---:|---:|']
    for tier in ('10m', '100m'):
        for q in range(1, 11):
            row = cases[f'q{q}-{tier}']['stats_ms']
            values = [f"{row[e]['median']:,.3f} [{row[e]['min']:,.3f}, {row[e]['max']:,.3f}]" for e in ENGINES]
            ratios = [row[e]['median'] / row['metal']['median'] for e in ('duckdb', 'pyarrow')]
            detailed.append(f"| Q{q} | {tier.upper()} | " + ' | '.join(values) + f' | {ratios[0]:.3f}× | {ratios[1]:.3f}× |')
    detailed += ['', 'Ratios above 1 favor Metal Arrow.', '', caution, '',
        f'Fresh qualification: {scopes}. See [checks and build provenance](qualification/checks.json). '
        'No M1 qualification is substituted for M4 testing.', '',
        'The [independent audit](audit.json) recomputes statistics and checks all recorded full-output validations, '
        'source/native identities, imported input bytes, CPU thread settings and execution schedules. '
        'The query workers performed full output validation during the run; the audit checks the receipts rather than claiming to rerun saved output arrays.', '',
        '| Evidence | SHA-256 |', '|---|---|',
        f"| Run receipt | `{sha(out / 'run.json')}` |",
        f"| Audit receipt | `{sha(out / 'audit.json')}` |",
        f"| Fresh qualification | `{sha(out / 'qualification/checks.json')}` |",
        f"| Current native library | `{qualification['library_sha256']}` |",
        f"| Current Metal shaders | `{qualification['metallib_sha256']}` |", '',
        'Replay uses [run_suite.py](run_suite.py), [config.json](config.json), the archived source/thread shim and the exact commands in '
        '[run.json](run.json). Paths refer to the isolated M4 checkout, fresh builds and canonical staged fixtures. '
        'Use a fresh output directory; restore and verify the pinned source, package versions, fixture hashes and native/qualification identities before executing. '
        'The runner rejects a different host, dirty source, mismatched artifacts or active diagnostic instrumentation.', '',
        '```sh', 'python -B run_suite.py --config config.json --out /absolute/path/to/new-report', '```', '',
        'The [thread shim manifest](worker-port/manifest.json) records original/executed hashes and exact differences. '
        'See [write_report.py](write_report.py) for deterministic rendering; `--check --main-readme /absolute/path/to/README.md` verifies the documents without editing them.', '']
    return snippet, '\n'.join(detailed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--main-readme', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    out = args.report_dir.resolve()
    snippet, detail = render(out)
    targets = {out / 'README.md': detail, out / 'main-readme-section.md': snippet.rstrip() + '\n'}
    if args.main_readme:
        path = args.main_readme.resolve()
        original = subprocess.check_output(['git', '-C', str(path.parent), 'show', SOURCE + ':README.md'], text=True)
        anchor = '## H2O group-by benchmarks on M1 Ultra\n'
        assert original.count(anchor) == 1
        desired = original.replace(anchor, snippet + anchor)
        assert path.read_text() in (original, desired), 'Unexpected README edits; preserve them before rendering'
        targets[path] = desired
    for path, content in targets.items():
        if args.check:
            assert path.read_text() == content, f'Stale generated document: {path}'
        else:
            path.write_text(content)
    print('Report and README checks passed.' if args.check else 'Rendered M4 report and README section.')


if __name__ == '__main__':
    main()
