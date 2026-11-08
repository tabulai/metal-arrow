"""Render the audited Q4 follow-up; preserve the earlier all-query table and totals."""
import argparse,hashlib,json,math,sys
from pathlib import Path
from statistics import median
from q4_evidence import *
from audit_q4 import stats,compare

def complete(out):
    run=read(out/'run.json');audit=read(out/'audit.json');need(audit['passed'] is True and audit['run_sha256']==digest(out/'run.json') and audit['full_validations']==136 and audit['timed_rounds']==32,'Completed matching audit required');need(digest(out/'audit_q4.py')==audit['auditor_sha256'],'Auditor bytes differ')
    cases={};common=None
    for item in run['cases']:
        tier=item['tier'];need(item['query']=='q4' and item['result']==f'q4-{tier}.json' and digest(out/item['result'])==item['result_sha256']==audit['cases'][tier]['raw_sha256'],'Raw receipt identity differs');raw=read(out/item['result']);need(raw['query']=='q4' and raw['tier']==tier and len(raw['rounds'])==16,'Raw case binding differs')
        need(all(isinstance(v['ms'],(int,float)) and not isinstance(v['ms'],bool) and math.isfinite(v['ms']) and v['ms']>0 for r in raw['rounds'] for v in r['arms'].values()),'Invalid times')
        expected={a:stats([r['arms'][a]['ms'] for r in raw['rounds']]) for a in ARMS};need(expected==audit['cases'][tier]['statistics'],'Audited statistics differ');need({a:compare(raw['rounds'],a) for a in ('before','duckdb','pyarrow')}==audit['cases'][tier]['comparisons'],'Audited paired ratios/wins differ');need(audit['cases'][tier]['timed_rounds']==16 and audit['cases'][tier]['full_validations']==68 and set(raw['warmups'])==set(ARMS),'Validation counts differ')
        meta={k:raw[k] for k in ('pandas','numpy','duckdb','pyarrow','timing','cycles','seed')}
        if common is None:common=meta
        need(meta==common==audit['versions_and_method'],'Package/method metadata differ');cases[tier]=raw
    need(set(cases)=={'10m','100m'},'Exactly two Q4 cases required');return run,audit,cases

def diagnostic_details(out):
    d=out/'diagnostics';a=read(d/'ancillary-audit.json');need(a['passed'] and a['candidate_commit']==CANDIDATE and a['full_validations']==56 and digest(d/'audit_q4_ancillary.py')==a['auditor_sha256'],'Completed ancillary audit required')
    records={}
    for role,folder in (('baseline','original-baseline'),('first','original-first-prototype'),('final','original-final')):
        raw=read(d/folder/'q4-100m.json');meta=read(d/folder/'run.json');need(digest(d/folder/'q4-100m.json')==meta['result_sha256'],'Diagnostic raw hash differs');values=[r['arms']['candidate']['ms'] for r in raw['rounds']];need(len(values)==8 and raw['median_ms']['candidate']==median(values),'Diagnostic arithmetic differs');records[role]={'statistics':stats(values),'wait_ms':[r['arms']['candidate']['counters']['host_wait_ns']/1e6 for r in raw['rounds']]}
        if role=='final':need(meta['result_sha256']==a['original_schedule']['receipt_sha256'] and records[role]['statistics']==a['original_schedule']['selected_public_arm'],'Final replay differs from audit')
    for q in ('j4','j5'):need(digest(d/'join-guards'/f'{q}-100m.json')==a['join_guards'][q]['receipt_sha256'],'Join guard raw differs from audit')
    return records,a

def diagnostic_text(out):
    records,a=diagnostic_details(out);lines=['## Historical-setting replay and bounded join checks','','The original eight-round Q4 schedule includes its historical `540fd` raw-sort control, which exercises a different memory/order setting from the current-baseline paired comparison. Separate replays retained all outputs; their medians are not pooled with the official table.','','| Public Metal arm | 100M median ms | Minimum–maximum ms | Host-wait minimum–maximum ms |','|---|---:|---:|---:|']
    for role,label in (('baseline','Previous c865'),('first','First float-resource prototype af2'),('final','Final optimized b63')):
        r=records[role];v=r['statistics'];w=r['wait_ms'];lines.append(f"| {label} | {v['median_ms']:.3f} | {v['min_ms']:.3f}–{v['max_ms']:.3f} | {min(w):.3f}–{max(w):.3f} |")
    w=records['final']['wait_ms'];lines+=['',f"The final replay still had **{sum(x>=20 for x in w)}/8 host waits of at least 20 ms**. The earlier baseline replay reproduced the original warm wait tail. The first float-resource prototype shortened its slow-wait intervals but did not improve the separate-run median; the final combined change improved the observed whole-call times while leaving a long-wait regime. This evidence does not identify a specific page, compression, disk or driver-lock cause.",'','The initial single-context instrumented profiles and short current-baseline four-arm screen had not reproduced the tail; these negative findings remain archived. A separate 44-output instrumented same-image copy-cap reversal (4→8→16→4) found whole-call medians 50.072→45.090→35.268→49.125 ms and import medians 29.103→23.811→14.591→28.175 ms. Those fixed-order diagnostic samples are separate from the uninstrumented final comparison.','','The shared copy change also received a bounded two-Metal-arm check on J4/J5 at 100M rows: one warmup per arm plus four balanced AB/BA rounds per query, **20 complete payload validations**. These checks are scoped to gross regressions and do not replace the full join suite.','','| Join | Previous median ms | Optimized median ms | Previous / optimized ranges ms | Optimized wins |','|---|---:|---:|---:|---:|']
    for q in ('j4','j5'):
        z=a['join_guards'][q];b=z['statistics']['before'];n=z['statistics']['candidate'];lines.append(f"| {q.upper()} /100M | {b['median_ms']:,.3f} | {n['median_ms']:,.3f} | {b['min_ms']:,.3f}–{b['max_ms']:,.3f} / {n['min_ms']:,.3f}–{n['max_ms']:,.3f} | {z['candidate_wins']}/4 |")
    lines+=['','[All diagnostic controls, qualifications, raw calls and replay](diagnostics/README.md)',''];return '\n'.join(lines)

def timing_table(audit):
    lines=['| Rows | Previous Metal Arrow | Optimized Metal Arrow | DuckDB | PyArrow |','|---|---:|---:|---:|---:|']
    for t in ('10m','100m'):
        s=audit['cases'][t]['statistics'];values=[s[a]['median_ms'] for a in ARMS];m=min(values);cells=[f'**{v:,.2f}**' if v==m else f'{v:,.2f}' for v in values];lines.append('| '+t.upper()+' | '+' | '.join(cells)+' |')
    return '\n'.join(lines)
def spread_table(audit):
    lines=['| Rows | Engine | Median ms | Minimum–maximum ms | IQR ms | MAD ms |','|---|---|---:|---:|---:|---:|']
    labels={'before':'Previous Metal','candidate':'Optimized Metal','duckdb':'DuckDB','pyarrow':'PyArrow'}
    for t in ('10m','100m'):
        for arm in ARMS:
            s=audit['cases'][t]['statistics'][arm];lines.append(f"| {t.upper()} | {labels[arm]} | {s['median_ms']:,.3f} | {s['min_ms']:,.3f}–{s['max_ms']:,.3f} | {s['iqr_ms']:,.3f} | {s['mad_ms']:,.3f} |")
    return '\n'.join(lines)
def comparison_table(audit):
    lines=['| Rows | Compared with | Other/candidate median-time ratio | Median matched ratio | Optimized wins/ties/losses | Optimized latency change |','|---|---|---:|---:|---:|---:|']
    for t in ('10m','100m'):
        for arm,label in (('before','Previous Metal'),('duckdb','DuckDB'),('pyarrow','PyArrow')):
            c=audit['cases'][t]['comparisons'][arm];lines.append(f"| {t.upper()} | {label} | {c['ratio_of_medians']:.3f}× | {c['median_matched_speedup']:.3f}× | {c['candidate_wins']}/{c['ties']}/{c['peer_wins']} | {c['candidate_latency_change_pct']:+.2f}% |")
    return '\n'.join(lines)
def followup(run,audit,out):
    name=out.name;details,_=diagnostic_details(out)
    text=['### Q4 follow-up: current-version comparison','',f"A separate November 8 comparison measured Q4 (mean of v1, v2 and v3 by id4) with previous-main `{BEFORE[:7]}` and optimized `{run['candidate_commit'][:7]}`, alongside DuckDB and PyArrow. The earlier all-ten-query table and its winner counts remain the results of the separate `4bf3f08` run. The new table reports median end-to-end milliseconds over **16 balanced rounds per size**; both Metal arms use the public pandas API and independent contexts.",'',timing_table(audit),'','Large Metal input copies now use up to 16 workers for payloads of at least 256 MiB; smaller copies retain the existing policy. For small dense grouped reductions, the GPU no longer binds or reads the float64 operand for NaN validation. The required CPU scan checks NaNs and retains the same exact floating-point reduction order; all four input snapshots remain fresh.','']
    for t in ('10m','100m'):
        c=audit['cases'][t]['comparisons']['before'];s=audit['cases'][t]['statistics'];b,n=s['before'],s['candidate'];text.append(f"At {t.upper()}, previous/optimized ranges were {b['min_ms']:,.2f}–{b['max_ms']:,.2f} / {n['min_ms']:,.2f}–{n['max_ms']:,.2f} ms; IQRs were {b['iqr_ms']:,.2f} / {n['iqr_ms']:,.2f} ms. Optimized median latency changed by {c['candidate_latency_change_pct']:+.2f}% and it won {c['candidate_wins']}/16 matched rounds against the previous version.")
    b=details['baseline']['statistics'];n=details['final']['statistics'];w=details['final']['wait_ms'];text+=['',f"In the separately retained historical-control schedule, optimized 100M Q4 still ranged **{n['min_ms']:.2f}–{n['max_ms']:.2f} ms** (median {n['median_ms']:.2f}), with {sum(x>=20 for x in w)}/8 host waits of at least 20 ms. The earlier baseline replay ranged {b['min_ms']:.2f}–{b['max_ms']:.2f} ms (median {b['median_ms']:.2f}). These separate eight-round replays are not pooled with the paired table; timing variability remains."]
    text+=['','All **136 outputs**, including separately retained warmups, passed full Polars-oracle, dtype and fresh-input validation. Every Metal call snapshots four columns (20 bytes per row). DuckDB registration stays outside timing; Metal/PyArrow conversion and fully materialized pandas outputs stay inside. All samples remain included. These shared-machine measurements do not establish an OS-level cause for timing variability.','',f'[Q4 results, ranges, validation, diagnostics and replay](bench/results/{name}/README.md)','']
    return '\n'.join(text)
def render(run,audit,cases,out):
    q=run['qualification']['checks'];passed=sum(x['tests_passed'] for x in q.values());skipped=sum(x['tests_skipped'] for x in q.values());versions=audit['versions_and_method']
    lines=['# H2O Q4 current-version comparison on M1 Ultra','',f"Measured optimized version `{run['candidate_commit']}` against previous-main `{BEFORE}` and CPU peers on November 8, 2026. This is a separate paired experiment; the earlier all-ten-query results are not pooled or revised. Times are wall-clock milliseconds from a prepared pandas frame through a fully materialized pandas result.",'',timing_table(audit),'','The production change uses up to 16 copy workers for Metal payloads of at least 256 MiB, retaining the existing policy for smaller copies. Small dense grouped reductions omit the float64 operand from GPU resources and GPU NaN validation. The mandatory CPU scan validates NaNs and keeps the same exact floating-point reduction order; snapshots and public pandas semantics remain unchanged.','','All four arms ran 16 balanced Williams rounds at each size, plus one retained warmup per arm: **128 timed outputs + 8 warmups =136 full validations**. All samples are retained; warmups are excluded from the statistics below.','',spread_table(audit),'','![All 16 timed previous and optimized Metal calls at each size](q4-latency.svg)','','IQR uses inclusive linear quartiles; MAD is the median absolute deviation from the sample median. These descriptive statistics summarize this run, not a population confidence interval.','',comparison_table(audit),'','Ratios above 1 favor the optimized version; positive latency changes mean slower. Matched ratios compare calls in the same scheduled round. Engine calls are sequential, not simultaneous.','', '## Method and validation','',f"The M1 Ultra has 20 CPU cores, 64 GPU cores and 128 GiB memory. Packages: pandas {versions['pandas']}, NumPy {versions['numpy']}, DuckDB {versions['duckdb']}, PyArrow {versions['pyarrow']}; both peers use 20 threads. The machine is shared and unisolated. The [run manifest](run.json) retains load, aggregate GPU utilization and swap snapshots; no specific background-process count is inferred.",'','Canonical unsorted H2O fixtures use seed 108, K=100 and no source missing values. Q4 groups by int32 id4 and computes means of int32 v1, v2 and float64 v3, returning 100 groups. Both Metal arms use `group_aggregate(...,execution="gpu",output="pandas")` on the same frame, in separate Python namespaces and native contexts. Each call imports four fresh snapshots totaling 200 MB at 10M or 2 GB at 100M; zero input-value cache hits are required. Native allocation reuse does not reuse input values or answers.','', 'Timing reuses the unchanged committed `public_call`, `arrow_call`, `duck_sql`, `record`, `SuiteOracle` and Williams schedule helpers. Metal snapshots/native work/pandas construction and PyArrow pandas-to-Arrow conversion/query/pandas output are timed. **DuckDB registration is outside timing**; its 20-thread pandas scan/query/`.df()` is timed. Fixture reads, common-frame/context setup, garbage collection and full validation are outside timing. No Python timing wrappers or native diagnostic instrumentation are present in official calls.','', 'Each complete output is compared with the pinned Polars oracle. Keys/schema/dtypes are exact; means use the existing `atol=rtol=1e-11` check. Each Metal output also requires one GPU operation, one command buffer, two dispatches, four fresh imports, 20 bytes/row and zero input-value cache hits. The independent [audit](audit.json) checks every recorded validation, schedules, source/native identities and recomputes medians, spreads and paired comparisons.','',f"Fresh candidate qualification recorded **{passed} passes, {skipped} explicit skips and no failures/errors**, across all eight CPU/Metal/native/Python/integration/compatibility scopes. Previous-main Python `{BEFORE[:7]}` reuses the qualified native image built from `{BEFORE_BUILD_COMMIT[:7]}`; exact Git mode/blob equality across runtime, Python, test, benchmark and vendored sources (excluding result archives) justifies that reuse. It is not described as a native build from `{BEFORE[:7]}`.",'',diagnostic_text(out),'','## Provenance and replay','',f"Candidate library SHA-256: `{run['library_sha256']}`. Candidate shader SHA-256: `{run['metallib_sha256']}`. Previous library SHA-256: `{BEFORE_NATIVE}`. Previous shader SHA-256: `{BEFORE_SHADER}`. Candidate qualification SHA-256: `{run['qualification_checks_sha256']}`.",'','The [serial runner](run_q4.py), [worker](q4_worker.py), [pins](q4_evidence.py), [auditor](audit_q4.py), [candidate qualification](qualification/checks.json), [baseline qualification](baseline-qualification/checks.json) and exact start/end source snapshots are archived. `run.json` records every exact worker argv, environment settings, source/native/tool hashes, and logs. Replay requires the pinned source checkouts, native images and canonical fixtures at verified paths; the source and qualification guards must pass. Use a fresh output directory.','', '```sh', 'python -B audit_q4.py /absolute/path/to/report --rehash-large > /absolute/path/to/report/audit.json','python -B write_q4_report.py /absolute/path/to/report --check','```','', '[Earlier all-query suite](../h2o-merged-groupby-pandas-m1-ultra-2026-11-08/README.md)','']
    if (out/'diagnostics').is_dir():lines.insert(-2,'[Retained diagnostic history](diagnostics/README.md)')
    return '\n'.join(lines)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--update-main-readme',action='store_true');a=p.parse_args()
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    out=a.report.resolve(strict=True);run,audit,cases=complete(out);body=render(run,audit,cases,out);section=followup(run,audit,out)
    if a.check:
        if (out/'README.md').exists():need((out/'README.md').read_text()==body,'Report differs from recomputed rendering')
        print(json.dumps({'passed':True,'full_validations':136,'report_sha256':hashlib.sha256(body.encode()).hexdigest()}));return
    (out/'README.md').write_text(body);draft=Path(__file__).resolve().parent/'main-q4-followup.md';need(draft.parent!=out,'Run mutating writer from external tools directory');draft.write_text(section)
    if a.update_main_readme:
        p=ROOT/'README.md';s=p.read_text();heading='### Q4 follow-up: current-version comparison\n';boundary='## H2O join benchmarks on M1 Ultra\n';need(s.count(boundary)==1,'Main README boundary ambiguous')
        if heading in s:
            need(s.count(heading)==1,'Duplicate Q4 section');start=s.index(heading);end=s.index(boundary,start);s=s[:start]+section+'\n'+s[end:]
        else:s=s.replace(boundary,section+'\n'+boundary)
        link='A later Q4 optimization comparison is reported [below](#q4-follow-up-current-version-comparison); the table and counts above remain the dated all-query measurement.'
        if link not in s:
            anchor='[All results, ranges, validation and replay](bench/results/h2o-merged-groupby-pandas-m1-ultra-2026-11-08/README.md)'
            need(s.count(anchor)==1,'Dated group-by link ambiguous');s=s.replace(anchor,link+'\n\n'+anchor)
        p.write_text(s)
    print(json.dumps({'report':str(out/'README.md'),'main_section_draft':str(draft),'updated_main':a.update_main_readme}))
if __name__=='__main__':main()
