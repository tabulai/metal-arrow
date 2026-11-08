"""Independent stdlib audit of Q4 provenance, schedules, all validations, and statistics."""
import argparse,hashlib,json,math,random,subprocess,sys
from pathlib import Path
from statistics import median,quantiles
from datetime import datetime
from q4_evidence import *
from qualification_gate import qualification_check,QUALIFICATION_RUNNER_SHA256,CHECK_SCOPES

def numeric(v,integer=False):return not isinstance(v,bool) and isinstance(v,int if integer else (int,float)) and math.isfinite(v) and v>=0
def stats(xs):
    q=quantiles(xs,n=4,method='inclusive');m=median(xs)
    return {'n':len(xs),'median_ms':m,'min_ms':min(xs),'max_ms':max(xs),'q1_ms':q[0],'q3_ms':q[2],'iqr_ms':q[2]-q[0],'mad_ms':median(abs(x-m) for x in xs)}
def schedule():
    rng=random.Random(SEED);result=[]
    for _ in range(CYCLES):
        treatments=list(ARMS);rng.shuffle(treatments);shifts=list(range(4));rng.shuffle(shifts)
        result.extend([[treatments[(i+s)%4] for i in (0,1,3,2)] for s in shifts])
    return result
def compare(rows,peer):
    a=[r['arms']['candidate']['ms'] for r in rows];b=[r['arms'][peer]['ms'] for r in rows]
    return {'ratio_of_medians':median(b)/median(a),'median_matched_speedup':median(y/x for x,y in zip(a,b)),'candidate_wins':sum(x<y for x,y in zip(a,b)),'ties':sum(x==y for x,y in zip(a,b)),'peer_wins':sum(x>y for x,y in zip(a,b)),'candidate_latency_change_pct':100*(median(a)/median(b)-1)}
def baseline_qualification(directory):
    q=Path(directory);need(digest(q/'checks.json')==BEFORE_QUAL,'Baseline qualification pin mismatch');r=read(q/'checks.json');need(r['source_commit']==BEFORE_BUILD_COMMIT and r['passed'] is True,'Baseline qualification failed')
    need(digest(q/'qualify_candidate.py')==r['runner_sha256']==QUALIFICATION_RUNNER_SHA256,'Baseline qualification worker differs')
    need({x['id'] for x in r['checks']}==set(CHECK_SCOPES) and len(r['checks'])==8,'Baseline checks incomplete')
    for row in r['checks']:
        need(row['scope']==CHECK_SCOPES[row['id']] and row['exit_code']==row['tests_failed']==row['tests_errors']==0,'Baseline test failed')
        for key in ('log','junit'):
            if key in row:
                f=(q/row[key]).resolve();need(f.is_relative_to(q.resolve()) and digest(f)==row[key+'_sha256'],'Baseline '+key+' bytes differ')
    b=read(q/'build-source.json');cpu=read(q/'cpu/build-source.json');need(b['source_commit']==BEFORE_BUILD_COMMIT and b['library_sha256']==BEFORE_NATIVE and b['metallib_sha256']==BEFORE_SHADER,'Baseline build binding differs')
    cpu_checks=[x for x in r['checks'] if x['id'].endswith('-cpu')];need(len(cpu_checks)==2 and all(x['library_sha256']==cpu['library_sha256']==digest(Path(x['library'])) for x in cpu_checks),'Baseline CPU image binding differs')
    for build,metal in ((b,True),(cpu,False)):
        need(build['source_commit']==BEFORE_BUILD_COMMIT and build['MA_ENABLE_METAL']==('ON' if metal else 'OFF') and build['CMAKE_BUILD_TYPE']=='RelWithDebInfo','Baseline build flags/source differ')
        for label,path in (('native_source_tree','src'),('header_source_tree','include'),('third_party_source_tree','third_party')):need(build[label]==git(BEFORE_ROOT,'rev-parse',BEFORE_BUILD_COMMIT+':'+path),'Baseline build tree differs')
    s=read(q/'source-snapshot.json');files={}
    for line in git(BEFORE_ROOT,'ls-tree','-r',BEFORE_BUILD_COMMIT,'--',*PATHS).splitlines():
        _,name=line.split('\t',1)
        if not name.startswith('bench/results/'):files[name]=hashlib.sha256(subprocess.check_output(['git','-C',str(BEFORE_ROOT),'show',BEFORE_BUILD_COMMIT+':'+name])).hexdigest()
    h=hashlib.sha256()
    for name,sha in sorted(files.items()):h.update(name.encode()+b'\0'+bytes.fromhex(sha))
    need(s=={'source_commit':BEFORE_BUILD_COMMIT,'source_file_count':len(files),'source_sha256':h.hexdigest(),'files':files} and r['source_sha256']==h.hexdigest(),'Baseline qualified source snapshot differs')
    return {'passed':sum(x['tests_passed'] for x in r['checks']),'skipped':sum(x['tests_skipped'] for x in r['checks']),'failed':0}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('--rehash-large',action='store_true');a=p.parse_args()
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    out=a.report.resolve(strict=True);run=read(out/'run.json');need('completed_at_utc' in run and 'failure' not in run,'Run incomplete');need(run['candidate_commit']==CANDIDATE,'Wrong final production candidate');need(run['baseline_commit']==BEFORE and run['baseline_qualified_commit']==BEFORE_BUILD_COMMIT,'Wrong baseline role')
    need(run['expected_cases']==2 and run['expected_rounds']==32 and run['expected_validations']==136 and run['cycles']==CYCLES and run['seed']==SEED,'Wrong run inventory')
    for name,sha in run['tools'].items():need(digest(out/name)==sha,'Frozen tool differs: '+name)
    need(set(run['tools'])=={'run_q4.py','q4_worker.py','q4_evidence.py','qualification_gate.py'},'Wrong frozen tool inventory');need(run['tools']['qualification_gate.py']==GATE,'Gate pin differs')
    for prefix,root,commit in (('',ROOT,run['candidate_commit']),('baseline-',BEFORE_ROOT,BEFORE)):
        start=read(out/(prefix+'source-start.json'));end=read(out/(prefix+'source-end.json'));need(start==end==source_snapshot(root,commit),'Source snapshot mismatch')
        k='baseline_source_snapshot_sha256' if prefix else 'source_snapshot_sha256';ek='baseline_source_end_sha256' if prefix else 'source_end_sha256';need(digest(out/(prefix+'source-start.json'))==run[k] and digest(out/(prefix+'source-end.json'))==run[ek],'Source snapshot digest mismatch')
    need(read(out/'baseline-source-equality.json')==equal_source(BEFORE_ROOT,BEFORE_BUILD_COMMIT,BEFORE) and digest(out/'baseline-source-equality.json')==run['baseline_source_equality_sha256'],'Baseline qualified/current equality differs')
    library=Path(run['library']);need(digest(library)==run['library_sha256'] and digest(library.parent/'kernels/metal_arrow.metallib')==run['metallib_sha256'],'Candidate image/shader differs');need(digest(BEFORE_LIBRARY)==BEFORE_NATIVE and digest(BEFORE_LIBRARY.parent/'kernels/metal_arrow.metallib')==BEFORE_SHADER,'Baseline image/shader differs')
    need(run['baseline_library_sha256']==BEFORE_NATIVE and run['baseline_metallib_sha256']==BEFORE_SHADER,'Baseline native metadata differs')
    need(digest(out/'qualification/checks.json')==run['qualification_checks_sha256'],'Candidate qualification digest differs');qualified=qualification_check(out/'qualification',ROOT,run['candidate_commit'],run['library_sha256'],run['metallib_sha256'],run['started_at_utc']);need(qualified==run['qualification'],'Qualification summary differs');bqualified=baseline_qualification(out/'baseline-qualification')
    expected_schedule=schedule();need([(x['query'],x['tier']) for x in run['case_plan']]==[('q4','10m'),('q4','100m')],'Case plan differs');need(len(run['cases'])==2,'Wrong completed case count');summaries={};total=0;common=None;previous_end=datetime.fromisoformat(run['started_at_utc']);run_end=datetime.fromisoformat(run['completed_at_utc'])
    for item,planned in zip(run['cases'],run['case_plan']):
        tier=item['tier'];need(item['query']==planned['query']=='q4' and tier==planned['tier'] and item['argv']==planned['argv'] and item['exit_code']==0,'Worker command/status differs');path,ref=paths(tier);_,ih,rh,n=INPUTS[tier]
        argv=[str(PYTHON),'-B',str(out/'q4_worker.py'),'--root',str(ROOT),'--commit',run['candidate_commit'],'--library',str(library),'--library-sha256',run['library_sha256'],'--tier',tier,'--out',str(out/f'q4-{tier}.json')];need(item['argv']==argv,'Unexpected worker argv')
        need(item['result']==f'q4-{tier}.json' and digest(out/item['result'])==item['result_sha256'] and digest(out/item['log'])==item['log_sha256'],'Worker result/log bytes differ');raw=read(out/item['result'])
        need(raw['query']=='q4' and raw['tier']==tier and raw['candidate_commit']==run['candidate_commit'] and raw['baseline_commit']==BEFORE,'Worker query/source identity differs');
        case_start,case_end=(datetime.fromisoformat(item[k]) for k in ('started_at_utc','completed_at_utc'));raw_start,raw_end=(datetime.fromisoformat(raw[k]) for k in ('started_at_utc','completed_at_utc'));need(previous_end<=case_start<=raw_start<raw_end<=case_end<=run_end,'Case execution order/time bounds differ');previous_end=case_end
        need({k:raw[k] for k in VERSIONS}==VERSIONS,'Pinned package/interpreter versions differ')
        for arm,prefix,root,commit in (('before','baseline-',BEFORE_ROOT,BEFORE),('candidate','',ROOT,run['candidate_commit'])):
            snap=read(out/(prefix+'source-start.json'));py={k:v['sha256'] for k,v in snap['files'].items() if k.startswith('python/metal_arrow/') and k.endswith('.py')};h=hashlib.sha256()
            for name,sha in sorted(py.items()):h.update(name.encode()+b'\0'+bytes.fromhex(sha))
            need(raw['python_sources'][arm]=={'checkout':str(root),'commit':commit,'python_files':len(py),'python_sha256':h.hexdigest(),'source_status':''},'Python package identity differs')
        need(raw['candidate_library_sha256']==run['library_sha256'] and raw['baseline_library_sha256']==BEFORE_NATIVE,'Worker image differs')
        need(raw['harness_sha256']==run['tools']['q4_worker.py'] and raw['evidence_sha256']==run['tools']['q4_evidence.py'] and raw['frozen_helpers']==FROZEN_HELPERS,'Worker/helper source pins differ')
        need(raw['input']==str(path) and raw['input_sha256']==ih and raw['polars_reference']==str(ref) and raw['reference_sha256']==rh and raw['input_rows']==n and raw['output_rows']==100,'Canonical fixture binding differs')
        if a.rehash_large:need(digest(path)==ih,'Canonical input changed')
        need(digest(ref)==rh,'Canonical oracle changed');need(raw['input_dtypes']=={'id4':'int32','v1':'int32','v2':'int32','v3':'float64'},'Input dtypes differ');need(raw['duckdb_threads']==raw['pyarrow_threads']==20 and 'PANDAS_SCAN' in raw['duckdb_plan'] and raw['memory_limit_setting']=='51539607552','Execution setup differs')
        metadata={k:raw[k] for k in ('pandas','numpy','duckdb','pyarrow','timing','cycles','seed')}
        if common is None:common=metadata
        need(metadata==common and raw['cycles']==CYCLES and raw['seed']==SEED,'Cross-case package/method differs');need(set(raw['warmups'])==set(ARMS) and [x['order'] for x in raw['rounds']]==expected_schedule and raw['full_validations']==68,'Warmups/rounds differ')
        all_rows=[raw['warmups']]+[x['arms'] for x in raw['rounds']];counters={a:[] for a in ('before','candidate')}
        for group in all_rows:
            need(set(group)==set(ARMS),'Missing arm')
            for arm,v in group.items():
                need(numeric(v['ms']) and v['ms']>0,'Invalid time');wanted={'id4':'int32','v1':'float64','v2':'float64','v3':'float64'};need(v['output_dtypes']==wanted,'Output dtypes differ');valid=v['validation'];need(valid['matches']=='polars' and valid['rows']==100 and valid['dtypes']==wanted,'Full output validation failed');errors=valid['max_abs_float_error'];need(set(errors)=={'v1','v2','v3'} and all(numeric(x) for x in errors.values()),'Invalid numerical validation evidence')
                if arm in counters:
                    need(v['residency']=={'hits':0,'misses':4,'imported_bytes':20*n,'unregistered_imports':4,'native_hit_bytes':0,'registered':0,'evictions':0} and v['input_snapshot_bytes']==20*n,'Fresh inputs contract differs');need(numeric(v['native_peak_bytes'],True) and v['native_peak_bytes']<=51539607552,'Native budget exceeded');c=v['counters'];need(all(numeric(x,True) for x in c.values()),'Invalid execution counter');need(c['gpu_operations']==1 and c['gpu_command_buffers']==1 and c['gpu_dispatches']==2 and c['gpu_time_ns']>0,'Fused GPU route differs');counters[arm].append(c)
                total+=1
        s={arm:stats([x['arms'][arm]['ms'] for x in raw['rounds']]) for arm in ARMS};need(raw['median_ms']==item['median_ms']=={a:v['median_ms'] for a,v in s.items()},'Recorded medians differ')
        summaries[tier]={'raw_sha256':item['result_sha256'],'timed_rounds':16,'full_validations':68,'statistics':s,'comparisons':{a:compare(raw['rounds'],a) for a in ('before','duckdb','pyarrow')},'counter_summary':{arm:{key:{'min':min(c[key] for c in cs[1:]),'median':median(c[key] for c in cs[1:]),'max':max(c[key] for c in cs[1:]),'warmup':cs[0][key]} for key in cs[0]} for arm,cs in counters.items()}}
    need(total==136,'Full output count differs')
    result={'passed':True,'auditor_sha256':digest(Path(__file__)),'run_sha256':digest(out/'run.json'),'candidate_commit':run['candidate_commit'],'baseline_commit':BEFORE,'library_sha256':run['library_sha256'],'metallib_sha256':run['metallib_sha256'],'qualification_checks_sha256':run['qualification_checks_sha256'],'qualification':qualified,'baseline_qualification':bqualified,'rehash_large':a.rehash_large,'full_validations':total,'timed_rounds':32,'versions_and_method':common,'cases':summaries,'boundary':'Recomputes source bindings, recorded full-output check contracts, schedule and arithmetic. Complete outputs were independently compared to the pinned Polars oracle by the unchanged worker at each call; this audit does not rerun the query.'}
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
