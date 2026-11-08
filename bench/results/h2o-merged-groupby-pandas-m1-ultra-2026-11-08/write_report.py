"""Render the audited20-case group-by report and optionally replace only its main README section."""
import argparse,hashlib,json,math,re,shutil,sys
from pathlib import Path
from statistics import median
from evidence import *

AUDITOR_SHA='1e62574bb3da0e19aad49bd9867ee06200ccec67db7c236c418ea61b53d1baa9'
OPERATIONS={'q1': 'Sum v1 by id1', 'q2': 'Sum v1 by id1, id2', 'q3': 'Sum v1 and mean v3 by id3', 'q4': 'Mean of v1, v2, v3 by id4', 'q5': 'Sum of v1, v2, v3 by id6', 'q6': 'Median and sample std of v3 by id4, id5', 'q7': 'Max v1 − min v2 by id3', 'q8': 'Top two v3 by id6', 'q9': 'Squared Pearson correlation of v1 and v2 by id2, id4', 'q10': 'Sum v3 and count rows by all six IDs'}


def load_complete(out):
    need(AUDITOR_SHA is not None,'Freeze reviewed auditor before reporting')
    run,audit=read(out/'run.json'),read(out/'audit.json')
    need(audit['audit_passed'] is True and run.get('completed_at_utc') and not run.get('failure'),'Complete successful audit/run required')
    need(run['measured_commit']==audit['measured_commit']==SOURCE and run['library_sha256']==audit['library_sha256']==NATIVE,'Wrong measured identities')
    need(audit['audit_script_sha256']==AUDITOR_SHA==digest(out/'audit_results.py'),'Wrong archived auditor')
    need(audit['run_sha256']==digest(out/'run.json'),'Run changed after audit')
    need((audit['reported_validations'],audit['historical_validations'],audit['total_validations'],audit['timed_rounds'])==(492,136,628,144),'Incomplete output/round inventory')
    need([x['case'] for x in audit['results']]==[q+'-'+t for q,t in CASES],'Incomplete audited cases')
    need(run['qualification_checks_sha256']==QUAL==digest(out/'qualification/checks.json'),'Qualification identity differs')
    for name,pin in run['tools'].items():need(digest(out/name)==pin,'Archived tool differs: '+name)
    raw={};casewins={a:0 for a in ('metal','duckdb','pyarrow')};roundwins={a:0 for a in casewins};pairwins={'duckdb':0,'pyarrow':0};case_ties=round_ties=0
    for entry,a in zip(run['cases'],audit['results']):
        label=entry['query']+'-'+entry['tier'];need(label==a['case'],'Wrong runner case');need(entry['result']==label+'.json','Unexpected case path')
        need(digest(out/entry['result'])==entry['result_sha256'],'Raw receipt changed');r=read(out/entry['result']);raw[label]=r;metal='metal' if entry['query'] in ('q6','q9') else 'candidate'
        stats={target:{'median':median(row['arms'][source]['ms'] for row in r['rounds']),'min':min(row['arms'][source]['ms'] for row in r['rounds']),'max':max(row['arms'][source]['ms'] for row in r['rounds'])} for target,source in (('metal',metal),('duckdb','duckdb'),('pyarrow','pyarrow'))}
        need(stats==a['stats_ms'],'Raw statistics differ')
        n=len(r['rounds']);special=entry['query'] in ('q6','q9')
        need(n==a['timed_rounds'] and a['reported_validations']==3*(n+1) and a['historical_validations']==(0 if special else n+1),'Case counts differ')
        for peer in ('duckdb','pyarrow'):
            ratios=[row['arms'][peer]['ms']/row['arms'][metal]['ms'] for row in r['rounds']]
            comparison={'wins':sum(row['arms'][metal]['ms']<row['arms'][peer]['ms'] for row in r['rounds']),
                        'ties':sum(row['arms'][metal]['ms']==row['arms'][peer]['ms'] for row in r['rounds']),
                        'ratio_of_medians':stats[peer]['median']/stats['metal']['median'],
                        'median_round_ratio':median(ratios),'min_round_ratio':min(ratios),'max_round_ratio':max(ratios)}
            need(comparison==a['peer_comparison'][peer],'Per-case matched ratios/wins/ties differ')
        best=min(x['median'] for x in stats.values());w=[arm for arm,x in stats.items() if x['median']==best];case_ties+=len(w)>1
        for arm in w:casewins[arm]+=1
        for row in r['rounds']:
            t={'metal':row['arms'][metal]['ms'],'duckdb':row['arms']['duckdb']['ms'],'pyarrow':row['arms']['pyarrow']['ms']};winner=[arm for arm,x in t.items() if x==min(t.values())]
            if len(winner)==1:roundwins[winner[0]]+=1
            else:round_ties+=1
            for peer in pairwins:pairwins[peer]+=t['metal']<t[peer]
    need(casewins==audit['case_wins_including_ties'] and roundwins==audit['sole_fastest_rounds'] and pairwins==audit['metal_pairwise_wins'],'Recomputed headline wins differ')
    need(case_ties==audit['tied_case_medians'] and round_ties==audit['tied_rounds'],'Recomputed ties differ')
    return run,audit,raw


def fmt(x):return f"{x['median']:.3f} [{x['min']:.3f}, {x['max']:.3f}]"

def main_section(run,audit,raw):
    by={a['case']:a for a in audit['results']};first=raw['q1-10m']
    lines=['## H2O group-by benchmarks on M1 Ultra','',
           f"The November 8, 2026 rerun measured current main `{SOURCE[:7]}` on an M1 Ultra with 20 CPU cores, 64 GPU cores and 128 GiB memory. Metal Arrow had the lowest median in **{audit['case_wins_including_ties']['metal']}/20 cases** and was the sole fastest of the three reported engines in **{audit['sole_fastest_rounds']['metal']}/144 timed rounds**. Timings are median wall-clock **milliseconds**, starting with prepared pandas inputs and ending with fully materialized pandas results; bold marks the fastest engine at each size.",'',
           '| Query | Operation | 10M Metal Arrow | 10M DuckDB | 10M PyArrow | 100M Metal Arrow | 100M DuckDB | 100M PyArrow |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for q in (f'q{i}' for i in range(1,11)):
        cells=[]
        for tier in ('10m','100m'):
            stats=by[q+'-'+tier]['stats_ms'];best=min(x['median'] for x in stats.values())
            for arm in ('metal','duckdb','pyarrow'):
                s=f"{stats[arm]['median']:,.2f}";cells.append('**'+s+'**' if stats[arm]['median']==best else s)
        lines.append(f'| {q.upper()} | {OPERATIONS[q]} | '+' | '.join(cells)+' |')
    q10=by['q10-100m']['stats_ms']
    lines += ['', 'Inputs use the canonical unsorted H2O fixtures with seed 108, K=100 and no source missing values. Both Q10 fixtures have one distinct six-key tuple per input row, so Q10 materializes 10M/100M output rows and exercises the unique-group path.', '',
              f"Q10/100M ranges were Metal **{q10['metal']['min']:,.2f}–{q10['metal']['max']:,.2f} ms**, DuckDB **{q10['duckdb']['min']:,.2f}–{q10['duckdb']['max']:,.2f} ms**, and PyArrow **{q10['pyarrow']['min']:,.2f}–{q10['pyarrow']['max']:,.2f} ms**.", '',f"The environment used pandas {first['pandas']}, DuckDB {first['duckdb']} and PyArrow {first['pyarrow']}; both peers used 20 threads. Metal timings include fresh input snapshots, native work and pandas output construction. PyArrow timings include pandas-to-Arrow conversion and pandas output. **DuckDB registration is outside the timer**; its timed work starts from the registered pandas scan and includes query execution and `.df()`. Input loading, preparing shared frames/contexts, garbage collection and validation are also outside timing.",'',
              'Q1–Q5, Q7 and Q8 use eight timed rounds; Q10 uses four; Q6 and Q9 use six three-engine permutations. One separately recorded warmup per arm is excluded from medians. To preserve the original schedule, eight queries also execute a historical Metal `before` arm from `540fdc2`; it is excluded from the displayed three-engine medians and winner counts and is not the immediately previous rerun. All **492 outputs from the three reported engines** passed full validation, with **136 additional historical outputs** validated separately (**628 total**). Floating aggregates use documented tolerances; Q6 medians and integer/key results are exact. Q9 is checked against both Polars and exact rational centered moments.','',
              'Q6 uses GPU grouping followed by a native CPU exact-median/sample-standard-deviation finisher; PyArrow uses grouped lists plus exact per-group quantiles because it lacks the matching grouped exact-median operation. Q8 uses the preserved PyArrow top-two adapter. Q9 uses the preserved streaming Acero integer-moment composition. These adapters and timing boundaries are unchanged from the preceding published run.','',
              'This is a fresh measurement on a shared, unisolated machine. All samples and ranges remain in the report, together with load/GPU/swap snapshots. Differences from earlier runs do not isolate an implementation gain or regression. The recorded historical arm and earlier optimization evidence remain separate.','',
              f'[All results, ranges, validation and replay](bench/results/{NAME}/README.md) · [Previous all-ten-query run](bench/results/{PRIOR_NAME}/README.md)']
    return '\n'.join(lines)+'\n'

def render(run,audit,raw):
    lines=['H2O group-by rerun — current main on M1 Ultra, November 8, 2026','',
           f"Source `{SOURCE}` completed all ten queries at 10M and 100M rows. The three requested engines produced **492 validated outputs**, including 60 warmups, across **144 timed rounds**. The unchanged four-arm schedules also produced **136 historical Metal outputs**, for 628 validations in total. Current Metal Arrow led {audit['case_wins_including_ties']['metal']}/20 medians and was sole fastest in {audit['sole_fastest_rounds']['metal']}/144 rounds. Case-median ties: {audit['tied_case_medians']}; timed-round ties: {audit['tied_rounds']}.",'',
           'Every table below compares only current Metal Arrow, DuckDB and PyArrow. The historical before arm is preserved in raw receipts to retain the original execution schedule; it is from commit 540fdc2, not the immediately previous suite. Times are complete-call wall milliseconds; brackets contain minimum and maximum. All timed calls are retained and warmups are separate.','',
           '| Query | Rows | Metal Arrow ms | DuckDB ms | PyArrow ms | DuckDB/Metal medians | PyArrow/Metal medians |',
           '|:---:|:---:|---:|---:|---:|---:|---:|']
    for a in audit['results']:
        q,t=a['case'].split('-');s=a['stats_ms']
        lines.append(f"| {q.upper()} | {t.upper()} | {fmt(s['metal'])} | {fmt(s['duckdb'])} | {fmt(s['pyarrow'])} | {s['duckdb']['median']/s['metal']['median']:.3f}× | {s['pyarrow']['median']/s['metal']['median']:.3f}× |")
    lines += ['', 'Ratios above 1 favor Metal Arrow. Ratios of medians differ from matched-round ratios; the latter retain all ordering effects in the original schedule.','',
              '| Query | Rows | Rounds | Metal faster vs DuckDB / PyArrow | Median round ratio vs DuckDB / PyArrow | Current input snapshots / bytes | Validations: requested / historical |',
              '|:---:|:---:|---:|---:|---:|---:|---:|']
    for a in audit['results']:
        q,t=a['case'].split('-');c=a['peer_comparison']
        lines.append(f"| {q.upper()} | {t.upper()} | {a['timed_rounds']} | {c['duckdb']['wins']} / {c['pyarrow']['wins']} | {c['duckdb']['median_round_ratio']:.3f} / {c['pyarrow']['median_round_ratio']:.3f} | {a['input_imports']} / {a['input_snapshot_bytes']:,} | {a['reported_validations']} / {a['historical_validations']} |")
    lines += ['', 'Canonical input scope: seed 108, K=100, unsorted and no source missing values. Each Q10 row has a unique six-key tuple: the 10M and 100M fixtures therefore return 10M and 100M rows and exercise the unique-group path. All Q10 timings include full output materialization; ranges appear in the main table.', '', 'Q1–Q5, Q7 and Q8 use two balanced four-arm cycles (eight rounds); Q10 uses one cycle (four). These schedules retain historical before, current candidate, DuckDB and PyArrow. Q6/Q9 use all six permutations of three arms. Every case uses one separately timed and validated warmup per arm. The original seed 20261106, exact per-case scratch paths, historical checkout/native image and committed workers are preserved. Only current native-library and output paths were substituted in the archived prior command plan.','',
              '**Timing boundary:** Metal includes fresh snapshots and fully materialized pandas output; PyArrow includes pandas-to-Arrow conversion and output materialization. DuckDB frame registration happens once outside timing; each timed call executes the query on that registered PANDAS_SCAN and returns `.df()`. This is the original group-by protocol and differs from the join benchmark’s registration boundary. Common input loading, frame/context preparation, garbage collection, oracle preparation and validation are outside timing. All three engines finish with materialized pandas outputs.','',
              'The unchanged worker verifies every result against the full Polars oracle, including keys, output rows and dtypes. Q10 checks all six key values, counts, sums and complete group coverage through 16 partitioned reference shards and three exact dictionaries. Integer/key and Q8 top-two results are exact. Floating sums/means/std use absolute and relative tolerances 1e-11; finite recorded maximum errors are retained rather than incorrectly treating absolute 1e-11 as the full tolerance. Q6 medians are exact. Q9 verifies the Pearson domain and NaN mask, compares |r| with absolute 2e-14/relative 1e-11 tolerances, and independently compares exact rational centered integer moments. The audit verifies these complete recorded checks and unchanged validator source; it does not claim to rerun output arrays from timing JSON.','',
              'All current Metal calls make the required fresh input snapshots and perform positive GPU work. Q8’s two registered temporary inputs are part of its preserved adapter, not cached pandas input values; input-value hits remain zero. Q6 performs GPU grouping and a native CPU median/std finisher. PyArrow Q6 uses grouped lists/stddev plus exact per-group quantiles (2 workers at 10M, 8 at 100M); PyArrow Q8 and Q9 retain their published top-two and streaming Acero adapters.','',
              f"Host: {run['host']['cpu']}, {run['host']['cpu_cores']} CPU cores, {run['host']['gpu_cores']} GPU cores, {run['host']['memory_bytes']/2**30:g} GiB RAM, macOS {run['host']['macos']}. Native budget 48 GiB; DuckDB, PyArrow and Polars oracle threads 20. Packages: pandas {raw['q1-10m']['pandas']}, NumPy {raw['q1-10m']['numpy']}, DuckDB {raw['q1-10m']['duckdb']}, PyArrow {raw['q1-10m']['pyarrow']}. UTC interval: {run['started_at_utc']} through {run['completed_at_utc']}.",'',
              'The host was shared and unisolated. Start/end load averages, aggregate GPU utilization and swap snapshots are retained; no specific background-process counts are inferred. Ranges and all slow calls remain visible. This rerun does not isolate the cause of differences from an earlier run.','',
              f"[Independent audit](audit.json): {audit['total_validations']} complete recorded validations. Large-file policy: {audit['large_file_policy']}. The [preflight](input-preflight.json) verified canonical fixture/reference/native bytes before timing. The [qualification](qualification/checks.json) records fresh CPU/Metal builds, full tests, bindings and compatibility. Source snapshots at both endpoints include runtime, Python, workers, tests and vendored dependencies. [run.json](run.json) stores exact argv, declared/inherited environment information, log/result hashes and source/native pins. Logs and raw receipts retain every warmup, round, validation and historical control.",'',
              '| Identity | Commit / SHA-256 |','|:---|:---|']
    for name,value in [('Current source',SOURCE),('Current native',NATIVE),('Current shaders',SHADER),('Qualification checks',QUAL),('Source manifest',audit['source_sha256']),('Historical source',BASE),('Historical native',BASE_NATIVE),('Prior command receipt',PRIOR_RUN),('Input preflight',PREFLIGHT_SHA),('Run receipt',audit['run_sha256']),('Auditor',AUDITOR_SHA),('Report writer',digest(Path(__file__)))]:lines.append(f'| {name} | `{value}` |')
    lines += ['', 'For replay, use the exact worker commands recorded in run.json with checked-out source `4bf3f08`, verified native/fixture paths and the recorded environment, selecting fresh output paths. The archived serial runner preserves the original orchestration and requires both HEAD and origin/main to equal `4bf3f08`. After a later merge advances origin/main, that historical-main guard intentionally prevents a literal runner replay; do not alter remote refs. The original orchestration and post-run audit commands, applicable while those pinned checkout conditions hold, are:','', '```sh',
              f'{PYTHON} -B run_suite.py --out /absolute/path/to/fresh-report',
              f'{PYTHON} -B audit_results.py --report-dir /absolute/path/to/fresh-report > /absolute/path/to/fresh-report/audit.json',
              '```','',
              'The scripts retain original absolute source/build/input locations. Archive the reviewed auditor with its digest before rendering. Optional `--rehash-large` rechecks payload bytes after timing. The writer creates the report README and can replace only the H2O group-by section of the main README when explicitly invoked with `--update-main-readme`. All join and other benchmark sections remain outside that replacement.','',
              f'[Previous all-ten-query measurements](../{PRIOR_NAME}/README.md).']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:parser.error('Run without -O/-OO')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'bench/results'/NAME)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--update-main-readme',action='store_true')
    mode.add_argument('--check',action='store_true',help='Validate and render in memory without any mutation')
    args=parser.parse_args();out=args.report_dir.resolve(strict=True);run,audit,raw=load_complete(out)
    for tier in ('10m','100m'):
        receipt=raw['q10-'+tier];source=Path(receipt['polars_reference'])/'manifest.json'
        need(digest(source)==receipt['reference_sha256'],'Q10 manifest differs before archival')
        target=out/('q10-'+tier+'-oracle-manifest.json')
        if target.exists():need(digest(target)==receipt['reference_sha256'],'Existing archived Q10 manifest differs')
        elif not args.check:shutil.copyfile(source,target)
    report=render(run,audit,raw)
    section=main_section(run,audit,raw)
    if args.check:
        if (out/'README.md').exists():need((out/'README.md').read_text()==report,'Existing report differs from audited rendering')
        print('Validated complete receipts and rendered report/main section in memory; no files changed')
        return
    with (out/'README.md').open('x') as f:f.write(report)
    # This insertion draft lives outside the published archive; its links are absolute.
    (TOOLS/'main-groupby-section.md').write_text(section.replace('(bench/results/', '('+str(ROOT)+'/bench/results/'))
    if args.update_main_readme:
        path=ROOT/'README.md';original=path.read_text();pattern=r'(?ms)^## H2O group-by benchmarks on M1 Ultra\n.*?(?=^## )'
        need(len(re.findall(pattern,original))==1,'Exactly one bounded group-by section required')
        updated=re.sub(pattern,lambda match:section+'\n',original,count=1);path.write_text(updated)
    print('Wrote audited group-by report'+(' and replaced only main README group-by section' if args.update_main_readme else ' and separate main-section draft'))


if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError,TypeError) as error:raise SystemExit(str(error)) from error
