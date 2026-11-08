"""Audit the final historical-setting replay and bounded J4/J5 paired guard receipts."""
import argparse,hashlib,json,math,random,sys,subprocess
from datetime import datetime
from pathlib import Path
from statistics import median
from q4_evidence import *
from audit_q4 import stats
NATIVE='f7ae2b7251d4715e13ab2986da4eb778609897ed55104720f17666edb32a3f26'
SHADER='a81962de7e14510e62905467d735f153e15b720f9e6339e90ddfa3a4fdf7a0ba'
QUAL='e07fa750a123252a1a02e08dc585121e1a8d6320a3a403b68a4ceea89ceb83e4'

def number(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0
def q4_schedule():
    rng=random.Random(20261106);result=[]
    for _ in range(2):
        labels=list(ARMS);rng.shuffle(labels);shifts=list(range(4));rng.shuffle(shifts)
        result.extend([[labels[(i+s)%4] for i in (0,1,3,2)] for s in shifts])
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--official',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--join',type=Path,action='append',required=True);a=p.parse_args()
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    official=a.official.resolve();oa=read(official/'audit.json');run=read(official/'run.json');need(oa['passed'] and oa['run_sha256']==digest(official/'run.json') and run['candidate_commit']==CANDIDATE and run['library_sha256']==NATIVE and run['metallib_sha256']==SHADER and run['qualification_checks_sha256']==QUAL,'Matching final official audit required');source=read(official/'source-start.json');baseline=read(official/'baseline-source-start.json');need(source==source_snapshot(ROOT,CANDIDATE) and baseline==source_snapshot(BEFORE_ROOT,BEFORE),'Current source differs')
    directory=a.original.resolve();meta=read(directory/'run.json');raw=read(directory/'q4-100m.json');need(meta['kind']=='final-original-schedule-diagnostic' and meta['source_commit']==CANDIDATE and meta['source_start']==meta['source_end']==source and meta['library_sha256']==NATIVE and meta['metallib_sha256']==SHADER and meta['qualification_checks_sha256']==QUAL and meta['qualification']==run['qualification'],'Final historical-setting source/image differs');need(meta['exit_code']==0 and meta['full_validations']==36 and digest(directory/'q4-100m.json')==meta['result_sha256'] and digest(directory/'worker.log')==meta['log_sha256'],'Original-setting output/log incomplete')
    for name,sha in meta['tools'].items():need(digest(directory/name)==sha,'Original-setting frozen tool differs')
    prior=Path(meta['original_run']);need(digest(prior)==meta['original_run_sha256']==hashlib.sha256(__import__('subprocess').check_output(['git','-C',str(BEFORE_ROOT),'show',BEFORE+':'+str(prior.relative_to(BEFORE_ROOT))])).hexdigest(),'Original schedule provenance differs')
    prior_run=read(prior);original_case=next(x for x in prior_run['cases'] if (x['query'],x['tier'])==('q4','100m'));need(meta['original_case']==original_case,'Original case metadata differs');expected_argv=list(original_case['argv']);expected_argv[expected_argv.index('--library')+1]=str(Path(meta['library']));recorded_out=Path(meta['argv'][meta['argv'].index('--out')+1]);need(recorded_out.is_absolute() and recorded_out.name=='q4-100m.json','Unexpected original output destination');expected_argv[expected_argv.index('--out')+1]=str(recorded_out);need(meta['argv']==expected_argv and meta['cwd']==str(ROOT),'Original command substitutions differ')
    immutable_raw=subprocess.check_output(['git','-C',str(BEFORE_ROOT),'show',BEFORE+':'+str((prior.parent/original_case['result']).relative_to(BEFORE_ROOT))]);need(hashlib.sha256(immutable_raw).hexdigest()==original_case['result_sha256'],'Immutable original raw receipt differs');old=json.loads(immutable_raw)
    for k in ('input','input_sha256','input_rows','output_rows','columns','polars_reference','reference_sha256','reference_digest_file','harness_sha256','oracle_source_sha256','baseline_route','legacy','python','numpy','pandas','pyarrow','duckdb','pyarrow_threads','duckdb_threads','duckdb_sql','duckdb_plan','input_dtypes','categorical_code_width','memory_limit_setting','seed','cycles'):
        need(raw[k]==old[k],'Original fixed input/method/helper binding differs: '+k)
    need({k:raw[k] for k in VERSIONS}==VERSIONS,'Original package/interpreter differs')
    previous_end=datetime.fromisoformat(run['completed_at_utc']);original_start,original_end=(datetime.fromisoformat(meta[k]) for k in ('started_at','finished_at'));need(previous_end<=original_start<original_end,'Original wrapper overlaps official run');previous_end=original_end
    # The unchanged historical worker has no raw wall-clock start/end fields.
    # Its frozen wrapper records the complete child interval; do not invent per-call timestamps.
    measured_ms=sum(v['ms'] for group in [raw['warmups']]+[r['arms'] for r in raw['rounds']] for v in group.values());need(0<measured_ms<=1000*(original_end-original_start).total_seconds(),'Original timed durations exceed wrapper interval')
    historical_root=Path(meta['argv'][meta['argv'].index('--baseline-checkout')+1]);need(meta['historical_source_start']==meta['historical_source_end']==source_snapshot(historical_root,'540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89'),'Historical raw-sort source differs')
    for arm,snapshot,root,commit in (('before',meta['historical_source_start'],historical_root,'540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89'),('candidate',source,ROOT,CANDIDATE)):
        files={k:v['sha256'] for k,v in snapshot['files'].items() if k.startswith('python/metal_arrow/') and k.endswith('.py')};h=hashlib.sha256()
        for name,sha in sorted(files.items()):h.update(name.encode()+b'\0'+bytes.fromhex(sha))
        need(raw['python_sources'][arm]=={'checkout':str(root),'commit':commit,'python_files':len(files),'python_sha256':h.hexdigest(),'source_status':''},'Original package identity differs')
    need(raw['query']=='q4' and raw['tier']=='100m' and raw['input_rows']==100000000 and raw['candidate_library_sha256']==NATIVE and raw['baseline_library_sha256']=='d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0' and raw['python_sources']['candidate']['commit']==CANDIDATE,'Selected public-arm identity differs');need(raw['cycles']==2 and raw['seed']==20261106 and [r['order'] for r in raw['rounds']]==q4_schedule() and set(raw['warmups'])==set(ARMS),'Original schedule inventory differs')
    expected={'id4':'int32','v1':'float64','v2':'float64','v3':'float64'}
    for group in [raw['warmups']]+[r['arms'] for r in raw['rounds']]:
        need(set(group)==set(ARMS),'Original arm missing')
        for arm,v in group.items():
            val=v['validation'];need(number(v['ms']) and v['ms']>0 and v['output_dtypes']==expected and val['matches']=='polars' and val['rows']==100 and val['dtypes']==expected and set(val['max_abs_float_error'])=={'v1','v2','v3'} and all(number(x) for x in val['max_abs_float_error'].values()),'Original output validation differs')
            if arm in ('before','candidate'):
                need(v['input_snapshot_bytes']==2000000000 and v['counters']['gpu_operations']>0 and v['counters']['gpu_dispatches']>0,'Original Metal contract differs')
                if arm=='candidate':need(v['residency']=={'hits':0,'misses':4,'imported_bytes':2000000000,'unregistered_imports':4,'native_hit_bytes':0,'registered':0,'evictions':0} and v['counters']['gpu_operations']==v['counters']['gpu_command_buffers']==1 and v['counters']['gpu_dispatches']==2,'Final original-setting fresh/fused route differs')
                else:need(all(x==0 for x in v['residency'].values()),'Historical raw route differs')
    med={arm:median(r['arms'][arm]['ms'] for r in raw['rounds']) for arm in ARMS};need(med==raw['median_ms']==meta['median_ms'],'Original medians differ')
    original_summary={'receipt_sha256':digest(directory/'q4-100m.json'),'manifest_sha256':digest(directory/'run.json'),'full_validations':36,'selected_public_arm':stats([r['arms']['candidate']['ms'] for r in raw['rounds']]),'selected_host_wait_ms':[r['arms']['candidate']['counters']['host_wait_ns']/1e6 for r in raw['rounds']],'selected_gpu_ms':[r['arms']['candidate']['counters']['gpu_time_ns']/1e6 for r in raw['rounds']],'all_median_ms':med,'historical_control_is_previous_main':False,'timestamp_scope':'Frozen wrapper child interval; unchanged historical worker emits no raw per-case wall timestamps'}
    joins={};need(len(a.join)==2,'Exactly J4/J5 guards required')
    for path in a.join:
        r=read(path);q=r['query'];need(q in ('j4','j5') and q not in joins and r['tier']=='100m' and r['kind']=='bounded-join-regression-guard','Wrong join guard case');need(r['candidate_commit']==CANDIDATE and r['baseline_commit']==BEFORE and r['source_start']==r['source_end']==source and r['baseline_source_start']==r['baseline_source_end']==baseline,'Join source identity differs');need(r['qualification']==run['qualification'] and r['qualification_checks_sha256']==QUAL and r['native']['candidate']['library_sha256']==NATIVE and r['native']['before']['library_sha256']==BEFORE_NATIVE and r['metallib_sha256']==SHADER and r['baseline_metallib_sha256']==BEFORE_SHADER,'Join image/qualification differs');need(digest(Path(__file__).with_name('join_guard.py'))==r['script_sha256'] and digest(Path(__file__).with_name('q4_evidence.py'))==r['evidence_sha256'],'Join guard tool differs');need('completed_at_utc' in r and r['full_validations']==10 and set(r['warmups'])=={'before','candidate'} and [x['order'] for x in r['rounds']]==[['before','candidate'],['candidate','before']]*2,'Join AB/BA inventory differs')
        start,end=(datetime.fromisoformat(r[k]) for k in ('started_at_utc','completed_at_utc'));need(previous_end<=start<end,'Ancillary guards are not serial after original replay');previous_end=end
        contract_path=BEFORE_ROOT/'bench/results/h2o-merged-input-driver-joins-pandas-m1-ultra-2026-11-07/metal-contract.json';need(digest(contract_path)==r['contract_sha256']=='c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac' and r['contract']==read(contract_path)[q+'-100m'],'Join fixed snapshot contract differs')
        primary=read(Path(r['primary']));need(digest(Path(r['primary']))==r['primary_sha256']==hashlib.sha256(__import__('subprocess').check_output(['git','-C',str(BEFORE_ROOT),'show',BEFORE+':'+str(Path(r['primary']).relative_to(ROOT))])).hexdigest(),'Join canonical receipt differs');expected=primary['warmups']['metal']['validation'];need(r['fixture_manifest_sha256']==primary['fixture_manifest_sha256'] and r['reference_sha256']==primary['reference_sha256'],'Join canonical input/oracle binding differs')
        manifest=read(Path(r['fixture_manifest']));need(digest(Path(r['fixture_manifest']))==r['fixture_manifest_sha256'],'Join manifest bytes differ');spec=manifest['queries'][q];need((r['key'],r['how'],r['output_rows'],r['null_right_rows'])==(spec['key'],spec['how'],spec['output_rows'],spec['null_right_rows']),'Join query dimensions differ')
        for side,name in (('left','left'),('right',spec['right'])):
            inp=r['inputs'][side];canonical=manifest['tables'][name];expected_path=Path(canonical['feather']);expected_path=(expected_path if expected_path.is_absolute() else Path(r['fixture_manifest']).parent/expected_path).resolve();need(inp['sha256']==primary['inputs'][side]['sha256']==canonical['feather_sha256'] and inp['rows']==primary['input_rows' if side=='left' else 'right_rows']==r['input_rows' if side=='left' else 'right_rows']==canonical['rows'] and Path(inp['path']).resolve()==expected_path,'Join input binding differs')
        for group in [r['warmups']]+[x['arms'] for x in r['rounds']]:
            need(set(group)=={'before','candidate'},'Missing join arm')
            for arm,v in group.items():
                need(number(v['ms']) and v['ms']>0 and v['validation']==expected,'Full join payload validation differs');res=v['residency'];need(res['hits']==res['native_hit_bytes']==0 and all(res[k]==value for k,value in r['contract']['residency'].items()),'Join fresh-input contract differs');need(all(v['counters'][k]==value for k,value in r['contract']['counters'].items()),'Join GPU contract differs')
        summaries={arm:stats([x['arms'][arm]['ms'] for x in r['rounds']]) for arm in ('before','candidate')};need(r['median_ms']=={arm:s['median_ms'] for arm,s in summaries.items()},'Join median arithmetic differs');wins=sum(x['arms']['candidate']['ms']<x['arms']['before']['ms'] for x in r['rounds']);ties=sum(x['arms']['candidate']['ms']==x['arms']['before']['ms'] for x in r['rounds'])
        joins[q]={'receipt_sha256':digest(path),'full_validations':10,'statistics':summaries,'candidate_wins':wins,'ties':ties,'before_wins':4-wins-ties,'candidate_latency_change_pct':100*(summaries['candidate']['median_ms']/summaries['before']['median_ms']-1)}
    need(set(joins)=={'j4','j5'},'Missing join guard')
    print(json.dumps({'passed':True,'auditor_sha256':digest(Path(__file__)),'official_audit_sha256':digest(official/'audit.json'),'candidate_commit':CANDIDATE,'full_validations':56,'original_schedule':original_summary,'join_guards':joins,'scope':'36 outputs under historical raw-sort-control schedule plus20bounded join-regression outputs; separate from136official Q4 outputs and its medians.'},indent=2))
if __name__=='__main__':main()
