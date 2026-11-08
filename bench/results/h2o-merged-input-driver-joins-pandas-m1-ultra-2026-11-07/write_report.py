"""Render the completed, audited merged-version join suite as Markdown.

This performs only small receipt/script integrity and arithmetic checks; the
separate frozen auditor owns source, native, fixture and full-payload validation.
It never launches a benchmark, imports Metal Arrow, or reads fixture/native bytes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

SOURCE = 'af4289401eff7402d848c707bc38ab6c6828ca5e'
BASELINE = 'c93d16a3fa183c3276f986707c9eb4062cc52a5a'
LIBRARY = '44543760c4f72be347028bd71afbe94d888835daa2b1a70b61506cafe9b32784'
BASELINE_LIBRARY = '8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa'
SHADERS = 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
RUNNER = '6fdd815e8ea6e320982556f8e042c4d2bb0e2f662bcf2561c98de6ca34ce6920'
AUDITOR = '4dae2086e7b682c40e15dc8073e3ca217d22a23c96aeacfd4c47632c0d11630e'
GATE = '9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a'
QUALIFICATION = '85190f55ae87e173b3af4d7ad194ea0a6bafc995db3f57f8b18f2d90923588a3'
SOURCE_EQUALITY = 'f08b9fcff7eea40c9da21aecb2eaface34f686d99935bfff52f568c57dbcf8cb'
NAME = 'h2o-merged-input-driver-joins-pandas-m1-ultra-2026-11-07'
HISTORICAL_NAME = 'h2o-join-input-driver-pandas-m1-ultra-2026-11-07'
SUITE = tuple(f'{q}-{tier}' for tier in ('10m','100m') for q in ('j1','j2','j3','j4','j5'))
LABELS = {'metal':'Metal Arrow','duckdb':'DuckDB','pyarrow':'PyArrow','before':'Previous Metal Arrow'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def safe_child(root, name):
    path = (root / name).resolve(strict=True)
    need(path.is_relative_to(root), 'Receipt path escaped report directory')
    return path


def checked_inputs(root, audit_path):
    """Bind a complete successful audit to the archived run and raw case timings."""
    run, audit = read(root/'run.json'), read(audit_path)
    mode = run['mode']
    need(mode == 'suite', 'Only the complete merged suite is supported')
    plan = SUITE
    arms = ('metal','duckdb','pyarrow')
    rounds = 6
    expected_outputs = len(plan)*(rounds+1)*len(arms)
    need('completed_at_utc' in run and not run.get('failure'), 'Run is incomplete or failed')
    need(audit['audit_passed'] is True and audit['mode']==mode, 'Require a successful matching audit')
    need(audit['audit_scope'] == 'complete ten-case suite', 'Require the complete ten-case audit')
    need(run['base_main']==SOURCE and run['merged_main_commit']==audit['merged_main_commit']==SOURCE, 'Merged main identity differs')
    need(run['source_role']==audit['source_role']=='merged-main-rerun', 'Merged rerun role differs')
    need([x['case'] for x in audit['results']]==list(plan), 'Audit must contain the complete planned inventory')
    need([(x['query']+'-'+x['tier']) for x in run['case_plan']]==list(plan), 'Runner inventory differs')
    need(len(run['cases'])==len(plan)==audit['cases'], 'Case counts differ')
    need(audit['validated_outputs']==expected_outputs, 'Full-output validation count differs')
    need(audit['paired_rounds']==len(plan)*rounds, 'Timed round count differs')
    for key, expected in [('measured_commit',SOURCE),('baseline_commit',BASELINE),('library_sha256',LIBRARY),('metallib_sha256',SHADERS)]:
        need(run[key]==audit[key]==expected, 'Wrong '+key)
    for file, expected in [('run_suite.py',RUNNER),('audit_results.py',AUDITOR),('qualification_gate.py',GATE),('qualification/checks.json',QUALIFICATION),('qualification/merged-source-equality.json',SOURCE_EQUALITY)]:
        need(sha(safe_child(root,file))==expected, 'Archived identity differs: '+file)
    need(run['runner_sha256']==RUNNER and run['qualification_gate_sha256']==GATE,'Runner pin differs')
    need(run['qualification']['checks_sha256']==audit['qualification']['checks_sha256']==QUALIFICATION,'Qualification receipt differs')
    need(run['merged_source_equality_sha256']==audit['merged_source_equality_sha256']==SOURCE_EQUALITY,'Source-equality receipt differs')
    need(all(run['production_image'].get(k) is True for k in ('diagnostic_symbols_absent','diagnostic_trace_markers_absent')),
         'Official image has not passed instrumentation exclusion')
    need(run['diagnostic_environment_absent'] is True, 'Diagnostic environment not excluded')
    shared_metadata=None
    result=[]; aggregate=Counter(); pairwins=Counter(); casewins=Counter(); ties=0; case_ties=0
    for entry, audited, label in zip(run['cases'],audit['results'],plan):
        need(entry['query']+'-'+entry['tier']==label and entry['exit_code']==0,'Incomplete case '+label)
        path=safe_child(root,entry['result']); need(sha(path)==entry['result_sha256'],'Case receipt digest differs '+label)
        raw=read(path)
        need(raw['query']+'-'+raw['tier']==label, 'Raw query/tier differs '+label)
        shared={key:raw[key] for key in ('pandas','numpy','duckdb','pyarrow','polars','timing','dtype_policy')}
        if shared_metadata is None: shared_metadata=shared
        need(shared==shared_metadata, 'Versions or shared timing/dtype policy differ '+label)
        need(raw['mode']==mode and raw['source_commit']==SOURCE and raw['completed_at_utc'],'Wrong case identity '+label)
        need(raw['arms']==list(arms) and len(raw['rounds'])==rounds,'Wrong round/arm inventory '+label)
        need(set(raw['warmups'])==set(arms),'Warmup inventory differs '+label)
        need(raw['completed_full_validations']==audited['validated_outputs']==(rounds+1)*len(arms),'Output count differs '+label)
        local=Counter(); local_ties=0
        for row in raw['rounds']:
            need(set(row['arms'])==set(arms),'Incomplete round '+label)
            times={arm:row['arms'][arm]['ms'] for arm in arms}
            need(all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) and v>0 for v in times.values()),'Invalid or nonpositive timing '+label)
            winners=[arm for arm in arms if times[arm]==min(times.values())]
            if len(winners)==1: local[winners[0]]+=1; aggregate[winners[0]]+=1
            else: local_ties+=1; ties+=1
        stats={arm:{'median':median(row['arms'][arm]['ms'] for row in raw['rounds']),
                    'min':min(row['arms'][arm]['ms'] for row in raw['rounds']),
                    'max':max(row['arms'][arm]['ms'] for row in raw['rounds'])} for arm in arms}
        need(stats==audited['stats_ms'],'Recomputed statistics differ '+label)
        need({arm:stats[arm]['median'] for arm in arms}==raw['median_ms']==entry['median_ms'],'Median chain differs '+label)
        best=min(x['median'] for x in stats.values()); winners=[arm for arm in arms if stats[arm]['median']==best]
        casewins.update(winners); case_ties+=len(winners)>1
        need(sorted(winners)==sorted(audited['case_winners']),'Case winner differs '+label)
        need({arm:local[arm] for arm in arms}==audited['sole_fastest_rounds'] and local_ties==audited['tied_rounds'],'Round wins differ '+label)
        for peer in arms:
            if peer=='metal': continue
            ratios=[row['arms'][peer]['ms']/row['arms']['metal']['ms'] for row in raw['rounds']]
            wins=sum(row['arms']['metal']['ms']<row['arms'][peer]['ms'] for row in raw['rounds']); pairwins[peer]+=wins
            check={'wins':wins,'median_peer_over_metal_ratio':median(ratios),'min_peer_over_metal_ratio':min(ratios),
                   'max_peer_over_metal_ratio':max(ratios),'ratio_of_medians':stats[peer]['median']/stats['metal']['median'],
                   'ties':sum(row['arms'][peer]['ms']==row['arms']['metal']['ms'] for row in raw['rounds'])}
            need(check==audited['metal_paired_comparison'][peer],'Pairwise arithmetic differs '+label)
        result.append((label,raw,audited))
    need({arm:aggregate[arm] for arm in arms}==audit['sole_fastest_rounds'] and ties==audit['tied_rounds'],'Aggregate round wins differ')
    need({arm:casewins[arm] for arm in arms}==audit['case_wins_including_ties'] and case_ties==audit['tied_case_medians'],'Aggregate case wins differ')
    need(dict(pairwins)==audit['metal_pairwise_wins'],'Aggregate pairwise wins differ')
    return run,audit,result


def cell(stats):
    return f"{stats['median']:.3f} [{stats['min']:.3f}, {stats['max']:.3f}]"


def case_label(label):
    query,tier=label.split('-')
    return query.upper(),tier.upper()


def render(root,run,audit,cases,audit_name):
    first=cases[0][1]
    qual=read(root/'qualification/checks.json')
    out=['Merged H2O join rerun — M1 Ultra, November 7, 2026','',
         f"Merged version `{SOURCE[:7]}` completed J1–J5 at 10M and 100M rows against DuckDB and PyArrow. All **{audit['validated_outputs']} complete outputs** passed validation. Metal Arrow had the lowest median in **{audit['case_wins_including_ties']['metal']}/10** cases (including ties) and was the sole fastest engine in **{audit['sole_fastest_rounds']['metal']}/60** timed rounds. Case-median ties: {audit['tied_case_medians']}; timed-round ties: {audit['tied_rounds']}.",'',
         'This is a fresh measurement of the merged implementation with a newly qualified native build. The join code, committed benchmark worker, shared peer adapter, canonical fixtures and validation rules are unchanged from the preceding optimization run. The [independently reconstructed source-equality receipt](qualification/merged-source-equality.json) binds all protected file modes and Git blobs across the prior measured and merged commits. Fresh qualification binds the actual current build. Historical before/after and diagnostic evidence remains linked separately below; differences between full-suite runs do not isolate an implementation improvement or regression.','',
         'Times are complete-call wall milliseconds from prepared pandas inputs through ordinary eager pandas outputs. Every engine has six timed samples per case. Tables show median [minimum, maximum]; all slow and transition calls are retained. Ratios are peer median divided by Metal median, so a value above 1 favors Metal.','',
         '| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |',
         '|:---:|:---:|---:|---:|---:|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label); st=a['stats_ms']
        out.append(f"| {q} | {t} | {cell(st['metal'])} | {cell(st['duckdb'])} | {cell(st['pyarrow'])} | {st['duckdb']['median']/st['metal']['median']:.3f}× | {st['pyarrow']['median']/st['metal']['median']:.3f}× |")
    out += ['', 'Matched-round comparisons retain the effect of each round’s shared conditions. Their median ratios differ from ratios of engine medians. Faster-round counts exclude ties.','',
            '| Query | Rows | Comparator | Same-round peer/Metal ratio: median [min, max] | Metal faster | Tied |',
            '|:---:|:---:|:---|---:|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label)
        for peer,c in a['metal_paired_comparison'].items():
            out.append(f"| {q} | {t} | {LABELS[peer]} | {c['median_peer_over_metal_ratio']:.3f} [{c['min_peer_over_metal_ratio']:.3f}, {c['max_peer_over_metal_ratio']:.3f}] | {c['wins']}/6 | {c['ties']} |")
    out += ['', '| Query | Rows | Sole-fastest rounds: Metal / DuckDB / PyArrow | Tied rounds | Full validations |',
            '|:---:|:---:|---:|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label)
        out.append(f"| {q} | {t} | "+' / '.join(str(a['sole_fastest_rounds'][arm]) for arm in ('metal','duckdb','pyarrow'))+f" | {a['tied_rounds']} | {a['validated_outputs']} |")
    out += ['', 'All outputs contain the complete join payload. The independent Polars oracle checks every value and null mask against original source rows, exact dtypes and categorical dictionaries, and complete unique left-row coverage. Output order is not compared. Warmups are separately timed and validated but excluded from reported timing statistics.','',
            '| Query | Rows | Join / key | Output rows / columns | Fresh imports / bytes | New allocations: min–max | Cached reuses: min–max |',
            '|:---:|:---:|:---|---:|---:|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label); imp=a['metal_imports']; counters=a['native_counter_stats']['metal']
        out.append(f"| {q} | {t} | {raw['how']} / `{raw['key']}` | {raw['output_rows']:,} / {len(raw['output_columns'])} | {imp['unregistered_imports']} / {imp['imported_bytes']:,} | {counters['native_allocations']['min']}–{counters['native_allocations']['max']} | {counters['cached_reuses']['min']}–{counters['cached_reuses']['max']} |")
    out += ['', 'Every timed Metal call imports fresh input values with zero input-value cache hits. Allocation-cache reuse stays within the native memory budget; it does not cache values or query answers. The merged conditional policy may inspect eight interior pages of an exclusively owned idle cached Metal buffer of at least 256 MiB. A reset requires all samples to be unambiguous and at least two explicit PAGED_OUT observations. Failed/ambiguous queries skip the reset, and live outputs remain protected. All query/reset work remains inside the timed call.','',
            'The unchanged per-engine timing boundaries are:','']
    for arm in ('metal','duckdb','pyarrow'):
        out.append(f"- **{LABELS[arm]}:** {first['timing'][arm]}.")
    out += ['',first['dtype_policy'],'',
            'File loading, preparing common pandas frames and contexts, garbage collection, oracle preparation, hashing and validation are outside timing. Each case uses one warmup per engine followed by all six seeded engine-order permutations: each engine occupies each position twice. DuckDB and PyArrow use 20 threads, as does the independent Polars oracle. All three engines return the same documented eager pandas representation.','',
            f"Host: {run['host']['cpu']}, {run['host']['cpu_cores']} CPU cores, {run['host']['gpu_cores']} GPU cores, {run['host']['memory_bytes']/2**30:g} GiB unified memory, macOS {run['host']['macos']}; native context budget 48 GiB. Packages: pandas {first['pandas']}, NumPy {first['numpy']}, DuckDB {first['duckdb']}, PyArrow {first['pyarrow']}, Polars {first['polars']}. UTC run interval: {run['started_at_utc']} through {run['completed_at_utc']}.",'',
            'These samples describe the observed M1 Ultra load and memory state. Their ranges preserve variability and do not establish identical latency under other conditions. Background CPU and desktop workloads remained active. The official image has no diagnostic probe APIs or trace markers; diagnostic environment flags were excluded. The instrumented policy-selection experiments are separate from this uninstrumented rerun.','',
            f"The [complete independent audit]({audit_name}) passed all {audit['validated_outputs']} output validations. Large-file verification policy: **{audit['large_files']}**. [run.json](run.json) and the raw case receipts preserve every command, sample, log hash, input/reference identity and host observation. The source checks include vendored dependencies. No new paired before/after experiment was performed in this rerun.",'',
            '| Fresh qualification check | Passed | Skipped | Failed / errors |','|:---|---:|---:|---:|']
    for c in qual['checks']:
        out.append(f"| {c['id']} | {c['tests_passed']} | {c['tests_skipped']} | {c['tests_failed']} / {c['tests_errors']} |")
    out += ['', 'The [fresh qualification receipt](qualification/checks.json) preserves exact commands, unfiltered discovery scopes, skip reasons, positive CPU/Metal/native-image bindings and logs. Skips are explicit and do not count as passes. Compatibility checks use their designated historical native images; the suite measures only the newly built merged Metal image.','',
            '| Evidence | Identity / SHA-256 |','|:---|:---|']
    pins=[('Merged source and origin/main',SOURCE),('Historical fixture/adapter baseline',BASELINE),('Fresh merged native image',LIBRARY),('Metal shaders',SHADERS),('Complete measured source manifest',audit['candidate_source_sha256']),('Runner',RUNNER),('Auditor',AUDITOR),('Qualification gate',GATE),('Qualification checks receipt',QUALIFICATION),('Merged source-equality receipt',SOURCE_EQUALITY),('Shared materializer',audit['materializer_source_sha256']),('Metal contract',audit['metal_contract_sha256']),('Run receipt',sha(root/'run.json')),('Audit receipt',sha(root/audit_name)),('Report writer',sha(Path(__file__)))]
    out += [f'| {name} | `{value}` |' for name,value in pins]
    out += ['', 'Replay the archived commands with the pinned checkout, packages, native image and canonical fixtures. From this report directory on the original machine, select a new output directory:','', '```sh',
            '/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --mode suite --out /absolute/path/to/fresh-report',
            '/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --mode suite --report-dir /absolute/path/to/fresh-report --rehash-large > /absolute/path/to/fresh-report/audit.json',
            '```','',
            'The runner retains the original absolute checkout/build/fixture paths and requires the pinned merged HEAD and origin/main. Relocation requires equivalent external path scaffolding while preserving immutable identities. Archive the frozen auditor beside a fresh run before rendering its README. Each case hashes its input and oracle files during preparation, outside the per-call timers. The optional auditor `--rehash-large` command shown above repeats byte verification after the benchmark has finished. Recreate this report with `python -B write_report.py --report-dir REPORT_DIR --out REPORT_DIR/README.md`; the writer refuses an existing output and does not execute queries or reread native/fixture bytes.','',
            f'Historical evidence: [previous optimization suite](../{HISTORICAL_NAME}/README.md) · [previous/candidate comparison](../{HISTORICAL_NAME}-paired/README.md) · [controlled diagnostics](../{HISTORICAL_NAME}/diagnostics/README.md).']
    return '\n'.join(out)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize: parser.error('Run without -O/-OO')
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--audit',default='audit.json',help='Complete successful audit inside report directory')
    parser.add_argument('--out',type=Path,help='New Markdown destination; omit to print to stdout')
    args=parser.parse_args()
    if any(value is None for value in (LIBRARY,RUNNER,AUDITOR,QUALIFICATION)):
        parser.error('Fresh merged build/qualification/script pins must be frozen first')
    root=args.report_dir.resolve(strict=True); audit_path=safe_child(root,args.audit)
    run,audit,cases=checked_inputs(root,audit_path)
    text=render(root,run,audit,cases,audit_path.relative_to(root).as_posix())
    if args.out:
        with args.out.open('x') as stream: stream.write(text)
        print('Wrote '+str(args.out))
    else: print(text,end='')


if __name__=='__main__':
    try: main()
    except (ValueError,KeyError,OSError,TypeError) as exc:
        raise SystemExit(str(exc)) from exc
