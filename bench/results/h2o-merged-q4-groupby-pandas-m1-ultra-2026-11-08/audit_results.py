"""Independent standard-library audit of completed merged-Q4 H2O group-by receipts.

Does not import benchmark workers or native/dataframe libraries. Recomputes all
statistics and inventories; validates the recorded full-output checks performed
by unchanged pinned workers. Optional payload rehashing occurs after timing.
"""
import argparse,itertools,json,math,random,subprocess,sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from evidence import *
from qualification_gate import qualification_check

RUNNER_SHA='b4cbca1df13fe79d375ee30b5f1cb556f61153269da178b066fdbb629a368f5e'
EVIDENCE_SHA='1f9be4c3f36b16075e4494ab9bc9a18320e0dad13d7ae0a6c404e3dcca401eae'
PREFLIGHT_SCRIPT_SHA='c054ed4dd7ba5f6dfc5be8b12c0db51fa0346915636ee5195502624546e44ac1'
IMPORTS={'q1':(2,5),'q2':(3,6),'q3':(3,16),'q4':(4,20),'q5':(4,20),'q6':(3,16),'q7':(3,12),'q8':(2,12),'q9':(4,13),'q10':(7,26)}
FLOAT_FIELDS={'q1':[],'q2':[],'q3':['v3'],'q4':['v1','v2','v3'],'q5':['v3'],'q7':[],'q8':[],'q10':['v3']}
REPORTED=('metal','duckdb','pyarrow')
EXPECTED_GPU={'q1':(1,1,1),'q2':(1,1,1),'q3':(6,37,14),'q4':(1,2,1),'q5':(1,6,1),'q6':(1,13,4),'q7':(1,6,2),'q8':(2,10,4),'q9':(1,1,1)}


def equal(a,b,why):need(a==b,f'{why}: {a!r} != {b!r}')
def number(x,why,zero=False):need(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and (x>=0 if zero else x>0),why)
def schedules(query):
    rng=random.Random(20261106)
    if query in ('q6','q9'):
        rows=list(itertools.permutations(REPORTED));rng.shuffle(rows);return [list(x) for x in rows]
    result=[];mapping={'sort':'before','direct':'candidate','duckdb':'duckdb','pyarrow':'pyarrow'}
    for _ in range(1 if query=='q10' else 2):
        treatments=list(mapping);rng.shuffle(treatments);shifts=list(range(4));rng.shuffle(shifts)
        result += [[mapping[treatments[(i+shift)%4]] for i in (0,1,3,2)] for shift in shifts]
    return result

def validate_record(query,sample,prior,rows,label):
    number(sample['ms'],label+' positive elapsed')
    v=sample['validation'];template=prior['validation']
    equal(set(v),set(template),label+' validation fields');equal(v['matches'],'polars',label+' independent oracle')
    equal(v['rows'],rows,label+' full output rows');equal(v['dtypes'],template['dtypes'],label+' exact dtypes')
    if query not in ('q6','q9'):equal(sample['output_dtypes'],v['dtypes'],label+' returned pandas schema')
    if query in FLOAT_FIELDS:
        equal(set(v['max_abs_float_error']),set(FLOAT_FIELDS[query]),label+' floating result fields')
        for x in v['max_abs_float_error'].values():number(x,label+' finite recorded error',True)
    elif query=='q6':
        equal(v['max_abs_median_error'],0.,label+' exact median');number(v['max_abs_std_error'],label+' std error',True)
    else:
        delta=1e-11+2e-14
        for errors in (v,v['vs_exact_rational']):
            for field in ('max_abs_r2_error','max_abs_r_magnitude_error'):number(errors[field],label+' correlation error',True)
            need(errors['max_abs_r_magnitude_error']<=delta and errors['max_abs_r2_error']<=2*delta+delta*delta,label+' correlation domain/tolerance upper bound')

def source_equality():
    """Reconstruct immutable mode/kind/blob equality independently of runner."""
    def entries(commit):
        result={}
        raw=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r',commit,'--',*PATHS],text=True)
        for row in raw.splitlines():
            meta,name=row.split('\t',1)
            if name.startswith('bench/results/'):continue
            mode,kind,blob=meta.split();equal(kind,'blob','Protected object kind')
            result[name]={'mode':mode,'kind':kind,'blob':blob}
        return result
    qualified,measured=entries(QUALIFIED_SOURCE),entries(SOURCE)
    equal(qualified,measured,'Qualified and measured protected mode/blob maps')
    return {'qualified_commit':QUALIFIED_SOURCE,'measured_commit':SOURCE,
            'protected_paths':list(PATHS),'excluded_prefixes':['bench/results/'],
            'file_count':len(measured),'files':measured}


def validate_preflight(out,run,prior,equality):
    """Independently rebuild the complete payload inventory from pinned receipts."""
    p=read(out/'input-preflight.json')
    for key,value in [('preflight_passed',True),('candidate_commit',SOURCE),('qualified_commit',QUALIFIED_SOURCE),('build_reused',True),('prior_measured_commit',prior['measured_commit']),('prior_run_sha256',PRIOR_RUN),('script_sha256',PREFLIGHT_SCRIPT_SHA),('package_versions',VERSIONS),('source_equality',equality),('library_sha256',NATIVE),('metallib_sha256',SHADER),('qualification_checks_sha256',QUAL),('file_count',64),('expected_full_outputs',628),('expected_reported_engine_outputs',492),('expected_historical_control_outputs',136),('expected_reported_timed_outputs',432),('expected_reported_warmups',60),('expected_rounds',144)]:equal(p[key],value,'Preflight '+key)
    p0,p1=(datetime.fromisoformat(p[k]) for k in ('started_at_utc','completed_at_utc'))
    need(datetime.fromisoformat(prior['completed_at_utc'])<p0<p1<=datetime.fromisoformat(run['started_at_utc']),'Fresh preflight interval before timing')
    number(p['elapsed_seconds'],'Positive preflight duration')
    need(abs((p1-p0).total_seconds()-p['elapsed_seconds'])<2,'Preflight monotonic/wall interval')
    expected={}
    def add(path,pin,role):
        key=str(Path(path).resolve(strict=True))
        if key not in expected:expected[key]={'sha256':pin,'roles':set()}
        equal(expected[key]['sha256'],pin,'Consistent input identity')
        expected[key]['roles'].add(role)
    equal([(x['query'],x['tier']) for x in p['cases']],list(CASES),'Preflight complete case inventory')
    for entry,case in zip(prior['cases'],p['cases']):
        q,t=entry['query'],entry['tier'];label=q+'-'+t
        rawpath=out/'prior-evidence'/entry['result'];equal(digest(rawpath),entry['result_sha256'],'Preflight prior receipt '+label);r=read(rawpath)
        for key,value in [('prior_result',entry['result']),('prior_result_sha256',entry['result_sha256']),('input',str(Path(r['input']).resolve())),('input_sha256',r['input_sha256']),('input_rows',r['input_rows']),('output_rows',r['output_rows']),('original_argv',entry['argv']),('reference_sha256',r['reference_sha256'])]:equal(case[key],value,'Preflight case '+label+'/'+key)
        add(r['input'],r['input_sha256'],'canonical_input')
        ref=Path(r['polars_reference']);ref=ref if ref.is_absolute() else PRIOR/ref
        equal(case['reference'],str(ref.resolve()),'Preflight reference path '+label)
        if q=='q10':
            equal(case['reference_role'],'partitioned_q10','Q10 reference role')
            manifest=read(ref/'manifest.json');equal(digest(ref/'manifest.json'),r['reference_sha256'],'Pinned Q10 manifest')
            equal(case['q10_manifest'],manifest,'Preflight full Q10 manifest')
            add(ref/'manifest.json',r['reference_sha256'],'q10_manifest')
            equal(len(manifest['shards']),16,'All Q10 shards');equal(set(manifest['dictionaries']),{'id1','id2','id3'},'All Q10 dictionaries')
            for shard in manifest['shards']:add(ref/shard['file'],shard['sha256'],'q10_shard')
            for name,pin in manifest['dictionaries'].items():add(ref/(name+'.arrow'),pin,'q10_dictionary')
        else:
            role='prior_generated_reference' if q in ('q6','q9') else 'ordinary_reference';equal(case['reference_role'],role,'Preflight reference role '+label);add(ref,r['reference_sha256'],role)
        argv=entry['argv']
        if '--baseline-library' in argv:add(argv[argv.index('--baseline-library')+1],BASE_NATIVE,'baseline_library')
    add(LIBRARY,NATIVE,'selected_native_library');add(LIBRARY.parent/'kernels/metal_arrow.metallib',SHADER,'selected_metallib');add(BUILD/'qualification/checks.json',QUAL,'reused_qualification')
    equal(len(expected),64,'Independent preflight unique file count')
    equal(len(p['files']),64,'No duplicated preflight rows');equal({x['path'] for x in p['files']},set(expected),'Complete preflight payload inventory')
    roles=Counter();total=0
    for row in p['files']:
        want=expected[row['path']];equal(row['actual_sha256'],want['sha256'],'Actual preflight SHA');equal(row['expected_sha256'],want['sha256'],'Expected preflight SHA');equal(set(row['roles']),want['roles'],'Preflight artifact roles')
        need(len(row['roles'])==len(want['roles']),'Duplicate preflight role');roles.update(row['roles'])
        stat=Path(row['path']).stat();equal((stat.st_size,stat.st_mtime_ns,stat.st_ino),(row['size_bytes'],row['mtime_ns'],row['inode']),'Unchanged preflight artifact metadata')
        total+=row['size_bytes']
    equal(p['total_bytes_hashed'],total,'Preflight bytes');equal(p['role_counts'],dict(roles),'Preflight role counts')
    return p


def audit(out,rehash_large=False):
    run=read(out/'run.json');equal(run['measured_commit'],SOURCE,'Current measured commit');equal(run['remote_main'],SOURCE,'Current main')
    equal(run['source_status'],'','Clean source');need(run.get('completed_at_utc') and not run.get('failure'),'Completed successful suite required')
    run_start,run_end=(datetime.fromisoformat(run[k]) for k in ('started_at_utc','completed_at_utc'))
    need(run_start<run_end,'Positive complete run interval')
    equal(run['qualified_commit'],QUALIFIED_SOURCE,'Actual qualified source commit')
    equal(run['build_reused'],True,'Qualified image reused, not relabeled as a new build')
    need(isinstance(run['qualification_reuse_reason'],str) and run['qualification_reuse_reason'],'Explicit qualification reuse explanation')
    equality=source_equality()
    for name,field in [('source-equality-start.json','source_equality_start_sha256'),('source-equality-end.json','source_equality_end_sha256')]:
        equal(read(out/name),equality,'Independently reconstructed '+name)
        equal(digest(out/name),run[field],'Bound '+name)
    for key,value in [('expected_cases',20),('expected_reported_outputs',492),('expected_historical_outputs',136),('expected_total_outputs',628),('expected_timed_rounds',144)]:equal(run[key],value,key)
    for key,value in [('library_sha256',NATIVE),('metallib_sha256',SHADER),('baseline_commit',BASE),('baseline_library_sha256',BASE_NATIVE),('prior_run_sha256',PRIOR_RUN),('qualification_checks_sha256',QUAL),('input_preflight_sha256',PREFLIGHT_SHA)]:equal(run[key],value,key)
    equal(run['tools'],{'run_suite.py':RUNNER_SHA,'evidence.py':EVIDENCE_SHA,'qualification_gate.py':GATE,'preflight.py':PREFLIGHT_SCRIPT_SHA},'Frozen external tools')
    for name,pin in run['tools'].items():equal(digest(out/name),pin,'Archived '+name)
    equal(digest(out/'prior-evidence/run.json'),PRIOR_RUN,'Archived historical command receipt')
    equal(digest(out/'input-preflight.json'),PREFLIGHT_SHA,'Archived canonical preflight')
    equal(digest(out/'qualification/checks.json'),QUAL,'Archived complete qualification')
    prior=read(out/'prior-evidence/run.json');preflight=validate_preflight(out,run,prior,equality);expected_plan=plan(prior,out,Path(run['library']));equal(run['case_plan'],expected_plan,'Exact prior commands with only output/library substitutions')
    equal([(x['query'],x['tier']) for x in run['cases']],list(CASES),'Complete serial20-case inventory')
    equal(run['package_versions'],VERSIONS,'Pinned package/interpreter versions');equal(run['preflight_script_sha256'],PREFLIGHT_SCRIPT_SHA,'Pinned preflight script')
    equal(run['environment'],{'PYTHONPATH':str(ROOT/'python'),'MA_MEMORY_LIMIT':'51539607552','POLARS_MAX_THREADS':'20'},'Pinned environment')
    equal(run['host']['cpu'],'Apple M1 Ultra','Host');equal((run['host']['cpu_cores'],run['host']['gpu_cores'],run['host']['memory_bytes']),(20,64,137438953472),'Host cores/memory')
    equal(run['build'],{'MA_ENABLE_METAL':'ON','CMAKE_BUILD_TYPE':'RelWithDebInfo'},'Build flags')
    equal(run['diagnostic_environment_absent'],True,'No diagnostic environment');equal(run['production_image_uninstrumented'],True,'No diagnostic image')
    equal(digest(run['library']),NATIVE,'Measured native bytes');equal(digest(run['baseline_library']),BASE_NATIVE,'Historical native bytes')
    equal(digest(Path(run['library']).parent/'kernels/metal_arrow.metallib'),SHADER,'Measured shader bytes')
    need('ma_probe_' not in subprocess.check_output(['nm','-gU',run['library']],text=True) and b'MA_PROBE_' not in Path(run['library']).read_bytes(),'Diagnostic native code present')
    source=source_snapshot(ROOT,SOURCE);baseline_root=Path(expected_plan[0]['argv'][expected_plan[0]['argv'].index('--baseline-checkout')+1]);baseline=source_snapshot(baseline_root,BASE)
    for start,end,snapshot,sha1,sha2 in [('source-start.json','source-end.json',source,'source_snapshot_sha256','source_end_sha256'),('baseline-source-start.json','baseline-source-end.json',baseline,'baseline_source_snapshot_sha256','baseline_source_end_sha256')]:
        equal(read(out/start),snapshot,'Start source snapshot');equal(read(out/end),snapshot,'End source snapshot');equal(digest(out/start),run[sha1],'Start source receipt');equal(digest(out/end),run[sha2],'End source receipt')
    qualification=qualification_check(out/'qualification',ROOT,QUALIFIED_SOURCE,NATIVE,SHADER,run['started_at_utc']);equal(qualification,run['qualification'],'Original reused qualification independently replayed')
    equal((sum(x['tests_passed'] for x in qualification['checks'].values()),sum(x['tests_skipped'] for x in qualification['checks'].values())),(787,95),'Complete original qualification totals')
    expected_package=package(source,ROOT);expected_before=package(baseline,baseline_root)
    reported=historical=round_count=0;round_wins=Counter();case_wins=Counter();pairwins=Counter();round_ties=case_ties=0;results=[];last_end=None
    large_seen={}
    def hash_if(path,pin,always=False):
        path=Path(path).resolve(strict=True)
        if always or rehash_large:
            if path not in large_seen:large_seen[path]=digest(path)
            equal(large_seen[path],pin,'Actual bytes '+str(path))
    if rehash_large:
        for row in preflight['files']:hash_if(row['path'],row['actual_sha256'])
    for entry,previous,command in zip(run['cases'],prior['cases'],expected_plan):
        q,t=entry['query'],entry['tier'];label=q+'-'+t;special=q in ('q6','q9');metal='metal' if special else 'candidate';arms=['metal','duckdb','pyarrow'] if special else ['before','candidate','duckdb','pyarrow'];orders=schedules(q)
        equal(entry['argv'],command['argv'],label+' exact command');equal(entry['exit_code'],0,label+' successful worker')
        a,b=(datetime.fromisoformat(entry[k]) for k in ('started_at_utc','completed_at_utc'));need(run_start<=a<b<=run_end and (last_end is None or a>=last_end),label+' sequential timing within complete run');last_end=b
        number(entry['elapsed_seconds'],label+' process walltime');need(abs((b-a).total_seconds()-entry['elapsed_seconds'])<2,label+' monotonic wall consistency')
        log=(out/entry['log']).resolve(strict=True);need(log.is_relative_to(out),label+' log path');equal(digest(log),entry['log_sha256'],label+' complete log');need('MA_PROBE_' not in log.read_text(errors='replace'),label+' diagnostic trace')
        equal(entry['result'],label+'.json',label+' result name');need(not (out/(label+'.partial')).exists(),label+' completed receipt')
        equal(digest(out/entry['result']),entry['result_sha256'],label+' result bytes');r=read(out/entry['result'])
        prevfile=out/'prior-evidence'/previous['result'];equal(digest(prevfile),previous['result_sha256'],label+' previous receipt identity');old=read(prevfile)
        for field in ('query','tier','input','input_sha256','input_rows','output_rows','input_dtypes','python','platform','numpy','pandas','pyarrow','duckdb','pyarrow_threads','duckdb_threads','duckdb_sql','seed','cycles','memory_limit_setting','harness_sha256'):
            equal(r[field],old[field],label+' canonical '+field)
        for name in ('numpy','pandas','pyarrow','duckdb'):equal(r[name],VERSIONS[name],label+' pinned '+name+' version')
        equal(r['python'].split()[0],VERSIONS['python'],label+' pinned Python version')
        if special:equal(r['polars'],VERSIONS['polars'],label+' pinned Polars version')
        equal(r['input_rows'],10_000_000 if t=='10m' else 100_000_000,label+' canonical rows')
        equal(r['memory_limit_setting'],'51539607552',label+' budget');equal(r['pyarrow_threads'],20,label+' Arrow threads');equal(r['duckdb_threads'],20,label+' DuckDB threads');need('PANDAS_SCAN' in r['duckdb_plan'],label+' registered pandas scan')
        number(r['setup']['duckdb_register_ms'],label+' outside-timer registration',True)
        worker=entry['argv'][entry['argv'].index('-m')+1].replace('.','/')+'.py';equal(source['files'][worker]['sha256'],r['harness_sha256'],label+' unchanged committed worker')
        hash_if(r['input'],r['input_sha256'])
        if special:
            equal(r['python_source'],expected_package,label+' selected Python source');equal(r['library'],run['library'],label+' selected native path');equal(r['library_sha256'],NATIVE,label+' native image');equal(r['build']['metallib_sha256'],SHADER,label+' shader')
            for field in ('timing','prior_input_receipt','prior_input_receipt_sha256','polars','polars_oracle_threads'):
                equal(r[field],old[field],label+' pinned '+field)
            equal(digest(ROOT/r['prior_input_receipt']),r['prior_input_receipt_sha256'],label+' original input receipt')
            ref=(out/r['polars_reference']).resolve(strict=True);need(ref.is_relative_to(out),label+' generated oracle path');hash_if(ref,r['reference_sha256'],True)
            equal(entry['generated_oracle'],{'file':ref.name,'sha256':r['reference_sha256']},label+' archived generated oracle')
            if q=='q6':
                for f in ('native_segment_symbol','native_layout_symbol','arrow_quantile_workers'):equal(r[f],old[f],label+' native/peer route')
            else:
                for f in ('candidate_symbol','category_code_dtype','integer_measure_bounds'):equal(r[f],old[f],label+' correlation route')
                for f in ('absolute_r_tolerance','relative_r_tolerance','exact_zero_r2_groups','smallest_positive_r2'):equal(r['reference_check'][f],old['reference_check'][f],label+' reference check')
                for value in r['reference_check']['polars_vs_exact_rational'].values():number(value,label+' exact oracle comparison',True)
        else:
            equal(r['python_sources'],{'before':expected_before,'candidate':expected_package},label+' isolated source identities')
            equal(r['candidate_library'],run['library'],label+' selected native path');equal(r['candidate_library_sha256'],NATIVE,label+' current native image')
            for f in ('baseline_library','baseline_library_sha256','baseline_route','legacy','columns','categorical_code_width','polars_reference','reference_sha256','reference_digest_file','oracle_source_sha256'):
                equal(r[f],old[f],label+' historical/canonical '+f)
            equal(source['files']['bench/h2o_suite_oracle.py']['sha256'],r['oracle_source_sha256'],label+' unchanged full validator')
            ref=Path(r['polars_reference']);hash_if(ref/r['reference_digest_file'] if ref.is_dir() else ref,r['reference_sha256'],q=='q10')
            if q=='q10':
                archived_manifest=out/(label+'-oracle-manifest.json')
                if archived_manifest.exists():equal(digest(archived_manifest),r['reference_sha256'],label+' archived Q10 manifest bytes')
                manifest=read(ref/'manifest.json');equal(manifest['input_sha256'],r['input_sha256'],label+' partitioned input');equal(manifest['rows'],r['output_rows'],label+' partitioned rows');equal(sum(x['rows'] for x in manifest['shards']),r['output_rows'],label+' all partition rows')
                equal(len(manifest['shards']),16,label+' all partitions');equal(set(manifest['dictionaries']),{'id1','id2','id3'},label+' full dictionaries')
                for shard in manifest['shards']:hash_if(ref/shard['file'],shard['sha256'])
                for k,pin in manifest['dictionaries'].items():hash_if(ref/(k+'.arrow'),pin)
        equal([x['order'] for x in r['rounds']],orders,label+' independently reconstructed schedule');equal(set(r['warmups']),set(arms),label+' all warmups')
        for x in r['rounds']:equal(list(x['arms']),x['order'],label+' executed order')
        elapsed=0.;imports,bytes_per_row=IMPORTS[q];native=[]
        for sample_index,row in enumerate([r['warmups']]+[x['arms'] for x in r['rounds']]):
            equal(set(row),set(arms),label+' complete sample arms')
            for arm,sample in row.items():
                validate_record(q,sample,old['warmups'][arm],r['output_rows'],label+'/'+arm);elapsed+=sample['ms']
                if arm=='before':historical+=1
                else:reported+=1
                if arm in ('before',metal):
                    count=sample['counters']
                    for f in ('gpu_operations','gpu_dispatches','gpu_command_buffers'):number(count[f],label+' positive '+f)
                    for f,v in count.items():number(v,label+' finite nonnegative '+f,True)
                    peak=sample['native_peak_bytes'];need(isinstance(peak,int) and not isinstance(peak,bool) and 0<=peak<=51539607552,label+' finite integer native peak within budget')
                    imp=sample['residency'];expected_imp=old['warmups'][arm]['residency']
                    for f in ('hits','misses','imported_bytes','unregistered_imports','native_hit_bytes','registered','evictions'):equal(imp[f],expected_imp[f],label+'/'+arm+' fresh import '+f)
                    if arm==metal:
                        if q in EXPECTED_GPU:equal(tuple(count[f] for f in ('gpu_operations','gpu_dispatches','gpu_command_buffers')),EXPECTED_GPU[q],label+' supported GPU operation route')
                        equal((imp['unregistered_imports'],imp['imported_bytes']),(imports,bytes_per_row*r['input_rows']),label+' independent import contract')
                        equal(imp['hits'],0,label+' no cached input values')
                        if not special:equal(sample['input_snapshot_bytes'],imp['imported_bytes'],label+' copied input bytes')
                        if sample_index:native.append(count)
                    elif 'input_snapshot_bytes' in sample:equal(sample['input_snapshot_bytes'],old['warmups'][arm]['input_snapshot_bytes'],label+' historical snapshots')
        need(elapsed<entry['elapsed_seconds']*1000,label+' measured calls inside process walltime')
        stats={arm:{'median':median(x['arms'][arm]['ms'] for x in r['rounds']),'min':min(x['arms'][arm]['ms'] for x in r['rounds']),'max':max(x['arms'][arm]['ms'] for x in r['rounds'])} for arm in arms}
        equal({a:v['median'] for a,v in stats.items()},r['median_ms'],label+' recomputed medians');equal(r['median_ms'],entry['median_ms'],label+' runner medians')
        mapped={('metal' if a==metal else a):v for a,v in stats.items()};reported_stats={a:mapped[a] for a in REPORTED}
        best=min(x['median'] for x in reported_stats.values());winners=[a for a,v in reported_stats.items() if v['median']==best];case_wins.update(winners);case_ties+=len(winners)>1
        local=Counter();comparisons={}
        for row in r['rounds']:
            times={'metal':row['arms'][metal]['ms'],'duckdb':row['arms']['duckdb']['ms'],'pyarrow':row['arms']['pyarrow']['ms']};fast=[a for a,v in times.items() if v==min(times.values())]
            if len(fast)==1:local.update(fast);round_wins.update(fast)
            else:round_ties+=1
        for peer in ('duckdb','pyarrow'):
            ratios=[x['arms'][peer]['ms']/x['arms'][metal]['ms'] for x in r['rounds']];wins=sum(x['arms'][metal]['ms']<x['arms'][peer]['ms'] for x in r['rounds']);pairwins[peer]+=wins
            comparisons[peer]={'wins':wins,'ties':sum(x['arms'][metal]['ms']==x['arms'][peer]['ms'] for x in r['rounds']),'ratio_of_medians':stats[peer]['median']/stats[metal]['median'],'median_round_ratio':median(ratios),'min_round_ratio':min(ratios),'max_round_ratio':max(ratios)}
        round_count+=len(r['rounds'])
        results.append({'case':label,'stats_ms':reported_stats,'historical_before_stats_ms':stats.get('before'),'timed_rounds':len(orders),'case_winners':winners,'sole_fastest_rounds':{a:local[a] for a in REPORTED},'peer_comparison':comparisons,'reported_validations':3*(len(orders)+1),'historical_validations':0 if special else len(orders)+1,'output_rows':r['output_rows'],'output_dtypes':r['warmups'][metal]['validation']['dtypes'],'input_imports':imports,'input_snapshot_bytes':bytes_per_row*r['input_rows'],'native_counter_ranges':{f:{'min':min(x[f] for x in native),'max':max(x[f] for x in native)} for f in native[0]}})
    equal((reported,historical,round_count),(492,136,144),'Complete reported/historical/round totals')
    equal(sum(round_wins.values())+round_ties,144,'Complete reported round wins')
    return {'audit_passed':True,'audited_at_utc':utc(),'scope':'complete20cases; three reported engines plus separate historical controls','measured_commit':SOURCE,'qualified_commit':QUALIFIED_SOURCE,'build_reused':True,'source_equality_sha256':run['source_equality_start_sha256'],'library_sha256':NATIVE,'metallib_sha256':SHADER,'reported_validations':reported,'historical_validations':historical,'total_validations':reported+historical,'timed_rounds':round_count,'case_wins_including_ties':{a:case_wins[a] for a in REPORTED},'sole_fastest_rounds':{a:round_wins[a] for a in REPORTED},'tied_case_medians':case_ties,'tied_rounds':round_ties,'metal_pairwise_wins':dict(pairwins),'source_sha256':source['source_sha256'],'qualification':qualification,'run_sha256':digest(out/'run.json'),'audit_script_sha256':digest(Path(__file__)),'preflight_sha256':PREFLIGHT_SHA,'large_file_policy':'rehashed during audit' if rehash_large else 'full independent preflight plus unchanged workers; recorded hash chains checked','results':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:parser.error('Run without -O/-OO')
    parser.add_argument('--report-dir',type=Path,default=ROOT/'bench/results'/NAME)
    parser.add_argument('--rehash-large',action='store_true')
    args=parser.parse_args();print(json.dumps(audit(args.report_dir.resolve(strict=True),args.rehash_large),indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError,TypeError,subprocess.CalledProcessError) as error:
        print(json.dumps({'audit_passed':False,'error':str(error)}),file=sys.stderr);raise SystemExit(1) from error
