"""Render the completed, audited production suite or paired comparison as Markdown.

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

SOURCE = '689637981c449bf319280cfb7c12a35282078a50'
BASELINE = 'c93d16a3fa183c3276f986707c9eb4062cc52a5a'
LIBRARY = '0f163da0c04d43f0578c089503337900cd2a22fd81c599f83a45055656eca6e3'
BASELINE_LIBRARY = '8bfc141a9382b4201a24fb0a05064442ff8bca401495acd64b40e70ac2b26aaa'
SHADERS = 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
RUNNER = 'ba360867ca904b3bdbefb54306e98300d24a2c1386e6752d89458bd7f4376026'
AUDITOR = '605e82ed5c056bde52b23ad44cb8f7f5e29cd5e7b47cffada70a53a8fe83e5de'
GATE = '9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a'
QUALIFICATION = '1ab4d2b3591f5bd0d0c1a53203672bd9ebaf216a634ad53c0dd0102a9e01b586'
NAME = 'h2o-join-input-driver-pandas-m1-ultra-2026-11-07'
SUITE = tuple(f'{q}-{tier}' for tier in ('10m','100m') for q in ('j1','j2','j3','j4','j5'))
PAIRED = ('j2-100m','j4-100m','j5-100m')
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
    need(mode in ('suite','paired'), 'Unknown report mode')
    plan = SUITE if mode == 'suite' else PAIRED
    arms = ('metal','duckdb','pyarrow') if mode == 'suite' else ('before','metal')
    rounds = 6 if mode == 'suite' else 8
    expected_outputs = len(plan)*(rounds+1)*len(arms)
    need('completed_at_utc' in run and not run.get('failure'), 'Run is incomplete or failed')
    need(audit['audit_passed'] is True and audit['mode']==mode, 'Require a successful matching audit')
    need(audit['audit_scope'] != 'completed cases only', 'A partial audit cannot publish a final report')
    need([x['case'] for x in audit['results']]==list(plan), 'Audit must contain the complete planned inventory')
    need([(x['query']+'-'+x['tier']) for x in run['case_plan']]==list(plan), 'Runner inventory differs')
    need(len(run['cases'])==len(plan)==audit['cases'], 'Case counts differ')
    need(audit['validated_outputs']==expected_outputs, 'Full-output validation count differs')
    need(audit['paired_rounds']==len(plan)*rounds, 'Timed round count differs')
    for key, expected in [('measured_commit',SOURCE),('baseline_commit',BASELINE),('library_sha256',LIBRARY),('metallib_sha256',SHADERS)]:
        need(run[key]==audit[key]==expected, 'Wrong '+key)
    for file, expected in [('run_suite.py',RUNNER),('audit_results.py',AUDITOR),('qualification_gate.py',GATE),('qualification/checks.json',QUALIFICATION)]:
        need(sha(safe_child(root,file))==expected, 'Archived identity differs: '+file)
    need(run['runner_sha256']==RUNNER and run['qualification_gate_sha256']==GATE,'Runner pin differs')
    need(run['qualification']['checks_sha256']==audit['qualification']['checks_sha256']==QUALIFICATION,'Qualification receipt differs')
    need(all(run['production_image'].get(k) is True for k in ('diagnostic_symbols_absent','diagnostic_trace_markers_absent')),
         'Official image has not passed instrumentation exclusion')
    need(run['diagnostic_environment_absent'] is True, 'Diagnostic environment not excluded')
    if mode=='paired': need(run['baseline_library_sha256']==BASELINE_LIBRARY,'Wrong baseline image')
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


def render(root,run,audit,cases,audit_name,qualification=None):
    mode=run['mode']; paired=mode=='paired'; n=8 if paired else 6
    arms=('before','metal') if paired else ('metal','duckdb','pyarrow')
    first=cases[0][1]
    qualification=qualification if qualification is not None else read(root/'qualification/checks.json')
    title='H2O joins — input-copy and driver optimization, M1 Ultra, 2026-11-07'
    if paired: title+=' — paired previous/candidate comparison'
    out=[title,'']
    if paired:
        out += [f"The pinned production candidate was compared with merged `{BASELINE[:7]}` on J2, J4 and J5 at 100M rows using eight balanced before/after rounds per query. All **{audit['validated_outputs']} complete outputs** passed validation, including one warmup for each version and query. The candidate was faster in **{audit['metal_pairwise_wins']['before']}/{audit['paired_rounds']}** same-round comparisons. The per-query results below retain gains, regressions and every timing range.",'']
    else:
        out += [f"The pinned production candidate completed all five H2O joins at 10M and 100M rows against DuckDB and PyArrow. All **{audit['validated_outputs']} complete outputs** passed validation. Metal Arrow had the lowest median in **{audit['case_wins_including_ties']['metal']}/{audit['cases']}** cases (including ties) and was the sole fastest engine in **{audit['sole_fastest_rounds']['metal']}/{audit['paired_rounds']}** timed rounds. Case-median ties: {audit['tied_case_medians']}; timed-round ties: {audit['tied_rounds']}.",'']
    out += ['The candidate checks eight interior page dispositions only when reusing an exclusively owned cached Metal buffer of at least 256 MiB. If all samples are unambiguous and at least two explicitly report PAGED_OUT, it resets that idle resource to Empty and restores NonVolatile before initializing its new contents. Failed or ambiguous queries decline the reset. This targets the cost of reusing old backing storage after CPU-peer churn while avoiding unconditional reset work for small or observed-resident buffers. All policy work remains inside the measured call.', '', 'All times are end-to-end milliseconds from complete pandas inputs through ordinary eager pandas results. Tables show median [minimum, maximum] across every timed call; warmups are validated and retained separately. Ratios divide the peer or previous-version time by Metal Arrow time: values above 1 favor the candidate. No slow or transition sample is discarded.','']
    if paired:
        out += ['| Query | Rows | Previous ms: median [min, max] | Candidate ms: median [min, max] | Previous/candidate medians | Candidate latency change | Faster rounds |',
                '|:---:|:---:|---:|---:|---:|---:|---:|']
        for label,raw,a in cases:
            q,t=case_label(label); st=a['stats_ms']; ratio=st['before']['median']/st['metal']['median']; change=(st['metal']['median']/st['before']['median']-1)*100
            word='lower' if change<0 else ('higher' if change>0 else 'unchanged')
            out.append(f"| {q} | {t} | {cell(st['before'])} | {cell(st['metal'])} | {ratio:.3f}× | {abs(change):.2f}% {word} | {a['metal_paired_comparison']['before']['wins']}/{n} |")
    else:
        out += ['| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |',
                '|:---:|:---:|---:|---:|---:|---:|---:|']
        for label,raw,a in cases:
            q,t=case_label(label); st=a['stats_ms']
            out.append(f"| {q} | {t} | {cell(st['metal'])} | {cell(st['duckdb'])} | {cell(st['pyarrow'])} | {st['duckdb']['median']/st['metal']['median']:.3f}× | {st['pyarrow']['median']/st['metal']['median']:.3f}× |")
    out += ['', 'A ratio of medians and the median of same-round ratios answer different questions. Both are retained; the following table uses individual matched rounds. “Faster” excludes equal times.','',
            '| Query | Rows | Comparator | Same-round ratio: median [min, max] | Candidate faster | Tied |',
            '|:---:|:---:|:---|---:|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label)
        for peer,c in a['metal_paired_comparison'].items():
            out.append(f"| {q} | {t} | {LABELS[peer]} | {c['median_peer_over_metal_ratio']:.3f} [{c['min_peer_over_metal_ratio']:.3f}, {c['max_peer_over_metal_ratio']:.3f}] | {c['wins']}/{n} | {c['ties']} |")
    out += ['', '| Query | Rows | '+ ' | '.join(LABELS[x]+' sole-fastest rounds' for x in arms)+' | Tied rounds | Complete validations |',
            '|:---:|:---:|'+ '---:|'*(len(arms)+2)]
    for label,raw,a in cases:
        q,t=case_label(label)
        out.append(f'| {q} | {t} | '+' | '.join(str(a['sole_fastest_rounds'][x]) for x in arms)+f" | {a['tied_rounds']} | {a['validated_outputs']} |")
    out += ['', 'Every call returns the full joined payload. The independent Polars oracle verifies every output value and null mask against original source rows, all dtypes and categorical dictionaries, and complete unique left-row coverage; output order is not compared. Validation, fixture loading, oracle preparation and hashing are outside the measured call. Each measured Metal input is freshly imported, with zero input-value cache hits. Native allocation-cache reuse is allowed; it does not cache input values or query answers.','',
            '| Query | Rows | Join / key | Right rows | Output rows | Payload columns | Fresh imports / bytes per Metal call | GPU dispatches |',
            '|:---:|:---:|:---|---:|---:|---:|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label); imp=a['metal_imports']
        out.append(f"| {q} | {t} | {raw['how']} / `{raw['key']}` | {raw['right_rows']:,} | {raw['output_rows']:,} | {len(raw['output_columns'])} | {imp['unregistered_imports']} / {imp['imported_bytes']:,} | {a['metal_gpu_dispatches']} |")
    out += ['', 'Timed native allocation counters remain visible; ranges below cover every timed call and do not include warmups.','',
            '| Query | Rows | Version | New native allocations: min–max | Cached reuses: min–max |',
            '|:---:|:---:|:---|---:|---:|']
    for label,raw,a in cases:
        q,t=case_label(label)
        for arm,st in a['native_counter_stats'].items():
            out.append(f"| {q} | {t} | {LABELS[arm]} | {st['native_allocations']['min']}–{st['native_allocations']['max']} | {st['cached_reuses']['min']}–{st['cached_reuses']['max']} |")
    out += ['', 'Timing boundaries are fixed by the archived harness and shared peer adapter:','']
    for arm in ('metal',) if paired else ('metal','duckdb','pyarrow'):
        out.append(f"- **{LABELS[arm]}:** {first['timing'][arm]}.")
    if paired: out.append('- **Previous Metal Arrow:** the same public pandas operation, timer and full-output validation, using the pinned merged Python checkout and native library in its own context.')
    out += ['',first['dtype_policy'],'']
    if paired:
        out += ['Each query uses one separately timed and validated warmup per version, excluded from the reported statistics, followed by eight seeded rounds: four previous→candidate and four candidate→previous. The shared process keeps both version contexts alive, so this targeted experiment has a different memory environment from the three-engine suite. It measures relative behavior in that schedule; it must not be substituted for the suite’s Metal/DuckDB/PyArrow timings.','']
    else:
        out += ['Each query uses one separately timed and validated warmup per engine, excluded from the reported statistics, followed by all six seeded permutations of the three engines. Each engine occupies each position twice. DuckDB and PyArrow use 20 threads; the independent Polars oracle uses 20 threads. Peer adapters include per-call category alignment, registration/import, native join, materialization and reconstruction of the common pandas representation. The comparison is scoped to these documented adapters and eager pandas output semantics.','']
    out += [f"Host: {run['host']['cpu']}, {run['host']['cpu_cores']} CPU cores, {run['host']['gpu_cores']} GPU cores, {run['host']['memory_bytes']/2**30:g} GiB unified memory, macOS {run['host']['macos']}. Native memory budget: 48 GiB. Packages: pandas {first['pandas']}, NumPy {first['numpy']}, DuckDB {first['duckdb']}, PyArrow {first['pyarrow']}, Polars {first['polars']}. Run interval: {run['started_at_utc']} through {run['completed_at_utc']}.",'',
            'These results describe this M1 Ultra and its observed memory/load state. Ranges and same-round comparisons preserve variability; they do not establish identical latency on another host, OS, dataset, or memory-pressure pattern. The production image contains no diagnostic probe APIs or trace markers, and diagnostic instrumentation/environment flags were excluded. Earlier instrumented copy/prefault/reset screens explain policy selection separately; none of their samples is pooled into these tables.','',
            f"The [independent audit]({audit_name}) passed with scope `{audit['audit_scope']}` and {audit['validated_outputs']} complete output validations. Its large-file policy was: **{audit['large_files']}**. [run.json](run.json) records every child command, result/log hash, source pin and host observation. All raw case receipts and complete logs remain in this directory; warmups and all slow calls are preserved.",'',
            'Fresh production qualification passed CPU and Metal CTest, CPU and Metal S1 tests, pandas and Polars integration, current previous-native compatibility, and pre-writable-native compatibility. Exact commands, positive device/image bindings, counts and logs are in [qualification/checks.json](qualification/checks.json). The source manifest includes vendored dependencies. Build and source checks are separate from timing and full-payload correctness checks.','',
            '| Evidence | Identity / SHA-256 |','|:---|:---|']
    pins=[('Candidate commit',SOURCE),('Merged previous commit',BASELINE),('Candidate native image',LIBRARY),('Previous native image',BASELINE_LIBRARY),('Unchanged Metal shaders',SHADERS),('Complete candidate source manifest',audit['candidate_source_sha256']),('Runner',RUNNER),('Auditor',AUDITOR),('Qualification gate',GATE),('Qualification checks receipt',QUALIFICATION),('Materializer',audit['materializer_source_sha256']),('Metal contract',audit['metal_contract_sha256']),('Run receipt',sha(root/'run.json')),('Audit receipt',sha(root/audit_name)),('Report generator',sha(Path(__file__)))]
    out += [f'| {name} | `{value}` |' for name,value in pins]
    out += ['', '| Fresh qualification check | Passed | Skipped | Failed / errors |', '|:---|---:|---:|---:|']
    for check in qualification['checks']:
        out.append(f"| {check['id']} | {check['tests_passed']} | {check['tests_skipped']} | {check['tests_failed']} / {check['tests_errors']} |")
    out += ['', 'Skipped tests remain explicit and are not counted as passes; their reasons and the full unfiltered discovery scopes are preserved in the qualification logs.']
    out += ['', 'Replay the recorded worker commands in `run.json` with the pinned source, Python environment, native images and canonical fixtures. For a fresh full run on the original machine, use the archived runner with a new destination directory; it refuses to overwrite an existing report. From this archived report directory on the original machine:','', '```sh',
            f'/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B run_suite.py --mode {mode} --out /absolute/path/to/fresh-report',
            f'/Users/tunguz/Programming/metal-arrow/.build/h2o-import-venv/bin/python -B audit_results.py --mode {mode} --report-dir /absolute/path/to/fresh-report --rehash-large > /absolute/path/to/fresh-report/audit.json',
            '```','',
            'The runner uses the original absolute checkout/build/fixture paths; relocating the experiment requires preserving the same immutable identities and updating only external path scaffolding. Archive the frozen auditor alongside a fresh run before rendering its README. Full fixture/oracle rehashing is performed only after timing. Recreate this Markdown from the complete archived run and audit with `python -B write_report.py --report-dir REPORT_DIR --out REPORT_DIR/README.md`; the generator does not execute queries or reread fixture/native bytes.','']
    other=NAME if paired else NAME+'-paired'
    out.append(f"Related evidence: [the {'three-engine suite' if paired else 'targeted previous/candidate comparison'}](../{other}/README.md).")
    return '\n'.join(out)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize: parser.error('Run without -O/-OO')
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--audit',default='audit.json',help='Successful complete audit filename inside report directory')
    parser.add_argument('--out',type=Path,help='New Markdown destination; omit to print to stdout')
    args=parser.parse_args()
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
