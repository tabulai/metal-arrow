"""Offline, independent audit of the fresh M4 H2O all-ten-query receipts.

Uses immutable local Git objects and archived metadata/logs only. It does not
import native/dataframe libraries or read the remote11GB fixture payloads.
"""
import argparse,difflib,hashlib,itertools,json,math,random,re,subprocess,sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET
from evidence import SOURCE,BASE,PRIOR_NAME,PRIOR_RUN,PATHS,CASES,VERSIONS,need,read,digest,utc,plan

LOCAL_REPO=Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
TOOLS_SHA={'run_suite.py': '1590601ef711cdff6d372ae3a3bb04b62931a87542cd212657bb7344ee3dd0fd', 'evidence.py': '84f0dea2a5698e93c1f32fee0aa17dda89f988ce691725d5358990dec9f3774f', 'thread_shim.py': 'd32a71f4ad5795fa00374b2447edf438a4cd195e4fcf6a9c2e9f276755488dff'}
CONFIG_SHA='d05df4ac2f50401b64007ca24709fbccb37b4f4fcadea4b16bb654f56f645c80'
QUALIFIER_SHA='3c9d58c284f51dadcfed41898779cfefeb1e8eaee4c11cee1ceebc55e0e0bdfa'
CONTINUATION_SHA='694313d024c7505c0137af985daa3fd19b20b50e8b1c868c3142dfd09f38aeb6'
STAGING_SHA='eccf1e8ff2087b3c3bbfe7c2845a5251c0df09245b8ebb95ad12980661815b2d'
UNITTEST_WORKER_SHA='5bcd17a7ff05f56c24543ee91f70c5011eb4b26c5071ba1a0dd17113f0a7ee26'
IMPORTS={'q1':(2,5),'q2':(3,6),'q3':(3,16),'q4':(4,20),'q5':(4,20),'q6':(3,16),'q7':(3,12),'q8':(2,12),'q9':(4,13),'q10':(7,26)}
FLOAT_FIELDS={'q1':[],'q2':[],'q3':['v3'],'q4':['v1','v2','v3'],'q5':['v3'],'q7':[],'q8':[],'q10':['v3']}
REPORTED=('metal','duckdb','pyarrow')
EXPECTED_GPU={'q1':(1,1,1),'q2':(1,1,1),'q3':(6,37,14),'q4':(1,2,1),'q5':(1,6,1),'q6':(1,13,4),'q7':(1,6,2),'q8':(2,10,4),'q9':(1,1,1)}
THREAD_EDITS={
 'bench.h2o_suite_pandas': [('pa.set_cpu_count(20)','pa.set_cpu_count(16)'),('config={"threads": "20"}','config={"threads": "16"}'),('if threads != 20 or','if threads != 16 or'),('Expected a 20-thread DuckDB pandas scan','Expected a 16-thread DuckDB pandas scan')],
 'bench.h2o_q6_pandas': [('THREADS = 20','THREADS = 16'),('Expected a 20-thread DuckDB pandas scan','Expected a 16-thread DuckDB pandas scan')],
 'bench.h2o_q9_pandas': [('Expected 20-thread DuckDB query on the registered pandas frame','Expected 16-thread DuckDB query on the registered pandas frame')]}

def equal(a,b,why):need(a==b,f'{why}: {a!r} != {b!r}')
def number(x,why,zero=False):need(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and (x>=0 if zero else x>0),why)
def sha_bytes(value):return hashlib.sha256(value).hexdigest()
def blob(repo,commit,name):return subprocess.check_output(['git','-C',str(repo),'show',commit+':'+name])
def at(root,name):
    p=(root/name).resolve(strict=True);need(p.is_relative_to(root),'Archive path escapes report: '+str(name));return p

def git_files(repo,commit):
    rows=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r',commit,'--',*PATHS],text=True).splitlines();files={}
    for row in rows:
        meta,name=row.split('\t',1)
        if name.startswith('bench/results/'):continue
        mode,kind,oid=meta.split();equal(kind,'blob','Protected Git object')
        files[name]={'mode':mode,'blob':oid,'sha256':sha_bytes(blob(repo,commit,name))}
    return files

def source_digest(files):
    h=hashlib.sha256()
    for name,row in sorted(files.items()):h.update(name.encode()+b'\0'+bytes.fromhex(row['sha256']))
    return h.hexdigest()

def package(files,root,commit):
    rows={k:v for k,v in files.items() if k.startswith('python/metal_arrow/') and k.endswith('.py')}
    return {'checkout':root,'commit':commit,'python_files':len(rows),'python_sha256':source_digest(rows),'source_status':''}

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

def check_qualification(out,run,config,current_files,baseline_files):
    directory=out/'qualification';q=read(directory/'checks.json')
    equal(digest(directory/'checks.json'),config['qualification_sha256'],'Fresh qualification receipt pin')
    equal(q,run['qualification'],'Archived qualification equals run binding')
    equal(q['source_commit'],SOURCE,'Qualification current source');equal(q['baseline_commit'],BASE,'Qualification historical source')
    need(q['passed'] is True and q['fresh_build'] is True and 'failed_step' not in q,'Successful fresh M4 qualification required')
    equal(digest(directory/'qualify_m4.py'),QUALIFIER_SHA,'Reviewed M4 qualifier')
    equal(q['runner_sha256'],QUALIFIER_SHA,'Qualification executed source pin')
    equal(q['continuation']['script'],'finish_m4_qualification.py','Reviewed format-only qualification continuation')
    equal(digest(directory/q['continuation']['script']),CONTINUATION_SHA,'Reviewed continuation bytes')
    equal(q['continuation']['sha256'],CONTINUATION_SHA,'Executed continuation pin')
    equal(digest(directory/'unittest_worker.py'),UNITTEST_WORKER_SHA,'Unchanged unittest worker')
    equal(q['unittest_worker_sha256'],UNITTEST_WORKER_SHA,'Executed unittest worker pin')
    equal(q['package_versions'],VERSIONS,'Qualification package versions')
    equal((q['host']['cpu'],q['host']['cpu_cores'],q['host']['memory_bytes']),('Apple M4 Max',16,128*2**30),'Qualification actual host')
    q0,q1=(datetime.fromisoformat(q[k]) for k in ('started_at_utc','completed_at_utc'))
    need(q0<q1<=datetime.fromisoformat(run['started_at_utc']),'Fresh qualification completed before timing')
    for prefix,commit,files in [('',SOURCE,current_files),('baseline-',BASE,baseline_files)]:
        expected={'source_commit':commit,'source_status':'','files':files,'file_count':len(files)}
        for phase in ('start','end'):equal(read(directory/(prefix+'source-'+phase+'.json')),expected,'Qualification complete immutable source snapshot')
        equal(digest(directory/(prefix+'source-start.json')),q[prefix.replace('-','_')+'source_snapshot_sha256'],'Qualification source pin')
    equal(set(q['images']),{'current','baseline'},'Fresh image inventory')
    for role,commit,prefix in [('current',SOURCE,''),('baseline',BASE,'baseline_')]:
        image=q['images'][role]
        equal(image['source_commit'],commit,'Fresh image source')
        equal((image['MA_ENABLE_METAL'],image['CMAKE_BUILD_TYPE']),('ON','RelWithDebInfo'),'Fresh image build flags')
        for key in ('library','metallib'):
            equal(image[key],config[prefix+key],'Fresh image path');equal(image[key+'_sha256'],config[prefix+key+'_sha256'],'Fresh image SHA')
    equal(q['library_sha256'],config['library_sha256'],'Qualified current image');equal(q['metallib_sha256'],config['metallib_sha256'],'Qualified current shader')
    expected_builds=['current-configure','current-build','baseline-configure','baseline-build']
    equal([x['id'] for x in q['build_commands']],expected_builds,'Fresh unfiltered build command inventory')
    all_steps=q['build_commands']+q['checks'];previous=None
    for step in sorted(all_steps,key=lambda x:x['started_at_utc']):
        a,b=(datetime.fromisoformat(step[k]) for k in ('started_at_utc','completed_at_utc'))
        need(q0<=a<b<=q1 and (previous is None or a>=previous),'Sequential fresh qualification timestamps');previous=b
        equal(step['exit_code'],0,'Successful qualification step')
        equal(digest(at(directory,step['log'])),step['log_sha256'],'Complete qualification log bytes')
        role=step['role'];need(role in ('current','historical_baseline'),'Known qualification role')
        equal(step['source_commit'],SOURCE if role=='current' else BASE,'Qualification step source')
        equal(step['cwd'],config['source_root'] if role=='current' else config['baseline_root'],'Qualification working source')
    for step in q['build_commands']:
        argv=step['argv'];role='current' if step['id'].startswith('current-') else 'baseline'
        root=config['source_root'] if role=='current' else config['baseline_root'];build=str(Path(q['images'][role]['library']).parent)
        if step['id'].endswith('configure'):
            equal(argv[1:],['-S',root,'-B',build,'-DMA_ENABLE_METAL=ON','-DCMAKE_BUILD_TYPE=RelWithDebInfo'],'Exact fresh configure command')
        else:equal(argv[1:],['--build',build,'-j','8'],'Exact fresh build command')
    equal([x['id'] for x in q['checks']],['ctest-metal','s1-metal','baseline-ctest-metal'],'Agreed complete M4 test scopes')
    for row in q['checks']:
        name=row['id'];argv=row['argv'];env=row['environment'];log=at(directory,row['log']).read_text(errors='replace')
        role='baseline' if name=='baseline-ctest-metal' else 'current';image=q['images'][role]
        equal((env['MA_LIBRARY'],env['MA_S1_LIBRARY']),(image['library'],image['library']),'Positive native test bindings')
        equal(env['MA_S1_ARROW_STORAGE'],'metal','Metal test route')
        need(row['tests_passed']>0 and row['tests_skipped']>=0 and row['tests_failed']==row['tests_errors']==0,'Successful nonempty qualification counts')
        equal(row['tests_run'],sum(row[k] for k in ('tests_passed','tests_skipped','tests_failed','tests_errors')),'Qualification count arithmetic')
        if name.endswith('ctest-metal'):
            equal(Path(argv[0]).name,'ctest','CTest executable')
            equal(argv[1:],['--test-dir',str(Path(image['library']).parent),'--output-on-failure','-j','1','--output-junit',str(Path(config['qualification_receipt']).parent/row['junit'])],'Unfiltered CTest command')
            equal(re.findall(r'^100% tests passed(?:, 0 tests failed)? out of (\d+)$',log,re.M),[str(row['tests_run'])],'CTest saved summary')
            junit=at(directory,row['junit']);equal(digest(junit),row['junit_sha256'],'CTest JUnit bytes')
            tests=ET.parse(junit).getroot().findall('.//testcase')
            equal(len(tests),row['tests_run'],'JUnit complete test count');equal(sum(x.find('skipped') is not None for x in tests),row['tests_skipped'],'JUnit skip count')
            need(not any(x.find('failure') is not None or x.find('error') is not None for x in tests),'No JUnit failures/errors')
        else:
            equal(argv[:2],[config['python'],'-B'],'Assertion-enabled qualification interpreter')
            equal(Path(argv[2]).name,'unittest_worker.py','Pinned unittest worker')
            equal(argv[3:],['--unittest-worker','--root',config['source_root'],'--commit',SOURCE,'--library',image['library'],'--library-sha256',image['library_sha256'],'--kind','metal','--writable','yes','--discover','tests/s1'],'Full S1 discovery command')
            caps=re.findall(r'^QUALIFICATION_CAPABILITY (.+)$',log,re.M);counts=re.findall(r'^QUALIFICATION_COUNTS (.+)$',log,re.M)
            need(len(caps)==len(counts)==1,'One positive S1 capability/count proof')
            equal(json.loads(caps[0]),row['capability'],'S1 capability log')
            for key,value in json.loads(counts[0]).items():equal(row[key],value,'S1 machine counts')
            proof=row['capability'];need(proof['context_is_metal'] is True and proof['writable_abi'] is True,'Actual Metal/writable capability')
            equal(proof['library_sha256'],image['library_sha256'],'Runtime Metal image proof')
            equal(proof['library'],image['library'],'Runtime image path')
            need(all(x==image['library'] for x in proof['bindings'].values()),'All runtime FFI bindings match')
            equal(proof['python_package'],str(Path(config['source_root'])/'python/metal_arrow/__init__.py'),'Runtime Python package')
            summary=re.findall(r'Ran (\d+) tests? in [^\n]+\n\s*OK(?: \(skipped=(\d+)\))?',log)
            equal(summary,[(str(row['tests_run']),str(row['tests_skipped']) if row['tests_skipped'] else '')],'Successful full S1 summary')
    totals={role:{key:sum(x[key] for x in q['checks'] if x['role']==role) for key in ('tests_passed','tests_skipped','tests_failed','tests_errors')} for role in ('current','historical_baseline')}
    equal(q['totals_by_role'],totals,'Fresh qualification totals by role')
    return {'checks_sha256':digest(directory/'checks.json'),'runner_sha256':QUALIFIER_SHA,'completed_at_utc':q['completed_at_utc'],'totals_by_role':totals}

def check_ports(out,run,config,repo):
    manifest=read(out/'worker-port/manifest.json')
    equal(manifest,run['thread_port'],'Executed worker port manifest')
    equal(digest(out/'worker-port/manifest.json'),run['thread_port_manifest_sha256'],'Executed port manifest pin')
    equal((manifest['source_commit'],manifest['threads']),(SOURCE,16),'Thread-only port source/host')
    equal([x['module'] for x in manifest['files']],list(THREAD_EDITS),'Exactly three ported workers')
    expected={}
    for row in manifest['files']:
        module=row['module'];relative=module.replace('.','/')+'.py';name=module.split('.')[-1]
        original=blob(repo,SOURCE,relative);text=original.decode()
        equal(row['edits'],[{'original':a,'executed':b} for a,b in THREAD_EDITS[module]],'Reviewed thread-only transformations')
        for a,b in THREAD_EDITS[module]:
            equal(text.count(a),1,'Exactly one immutable thread-setting replacement');text=text.replace(a,b)
        executed=text.encode()
        equal((out/'worker-port'/f'{name}.original.py').read_bytes(),original,'Archived original worker equals immutable Git bytes')
        equal((out/'worker-port'/f'{name}.executed.py').read_bytes(),executed,'Archived executed worker equals only reviewed16-thread edits')
        patch=''.join(difflib.unified_diff(original.decode().splitlines(True),text.splitlines(True),fromfile=name+'.original.py',tofile=name+'.executed.py')).encode()
        equal((out/'worker-port'/f'{name}.diff').read_bytes(),patch,'Exact thread-port diff')
        for key,value in [('relative_path',relative),('source_path',str(Path(config['source_root'])/relative)),('original_sha256',sha_bytes(original)),('executed_sha256',sha_bytes(executed)),('diff_sha256',sha_bytes(patch))]:equal(row[key],value,'Port '+key)
        expected[module]=row
    return expected

def check_staging(out,run,config,prior):
    staging=read(out/'input-staging.json')
    equal(digest(out/'input-staging.json'),STAGING_SHA,'Independently verified remote input receipt')
    equal(config['input_staging_sha256'],STAGING_SHA,'Configured staging pin');equal(run['input_staging_sha256'],STAGING_SHA,'Run staging pin')
    need(staging['passed'] is True,'Successful remote checksums')
    equal(staging['remote_host'],'tunguz@192.168.1.14','Actual remote host endpoint')
    equal(staging['remote_directory'],config['data_root'],'Isolated data root')
    need(datetime.fromisoformat(staging['started_at_utc'])<datetime.fromisoformat(staging['completed_at_utc'])<=datetime.fromisoformat(run['started_at_utc']),'Remote full checksum verification before timing')
    expected={};cases={}
    def add(path,sha):
        key=str(path);need(key not in expected or expected[key]==sha,'Consistent canonical identity');expected[key]=sha
    for item in prior['cases']:
        label=item['query']+'-'+item['tier'];p=out/'prior-evidence'/item['result'];equal(digest(p),item['result_sha256'],'Pinned prior case bytes')
        old=read(p);cases[label]=old
        stem='G1_'+('1e7' if item['tier']=='10m' else '1e8')+'_1e2_0_0';data=Path(config['data_root'])
        add(data/(stem+'.feather'),old['input_sha256'])
        if item['query'] in ('q6','q9'):continue
        ref=data/(stem+'-'+item['query']+'-polars'+('' if item['query']=='q10' else '.feather'))
        if item['query']!='q10':add(ref,old['reference_sha256']);continue
        path=out/('q10-'+item['tier']+'-oracle-manifest.json');equal(digest(path),old['reference_sha256'],'Canonical Q10 complete manifest')
        manifest=read(path);equal((manifest['input_sha256'],manifest['rows']),(old['input_sha256'],old['output_rows']),'Q10 manifest input/output binding')
        equal(len(manifest['shards']),16,'All16 Q10 partitions');equal(set(manifest['dictionaries']),{'id1','id2','id3'},'All3 Q10 dictionaries')
        equal(sum(x['rows'] for x in manifest['shards']),old['output_rows'],'All Q10 output rows')
        add(ref/'manifest.json',old['reference_sha256'])
        for x in manifest['shards']:add(ref/x['file'],x['sha256'])
        for name,sha in manifest['dictionaries'].items():add(ref/(name+'.arrow'),sha)
    equal(len(expected),56,'Required remote payload inventory')
    equal(len(staging['files']),56,'Exactly56 verified remote artifacts')
    equal({x['path']:x['sha256'] for x in staging['files']},expected,'Remote payload hashes match immutable canonical evidence')
    equal(staging['total_bytes_hashed'],sum(x['size_bytes'] for x in staging['files']),'All verified byte counts')
    return staging,cases

def audit(out,repo):
    out=out.resolve(strict=True);run=read(out/'run.json');config=read(out/'config.json')
    equal(digest(out/'config.json'),CONFIG_SHA,'Frozen execution configuration');equal(run['config_sha256'],CONFIG_SHA,'Run configuration pin');equal(run['config'],config,'Archived execution configuration')
    equal(run['measured_commit'],SOURCE,'Measured merged source');equal(run['baseline_commit'],BASE,'Historical control source')
    need(run.get('completed_at_utc') and not run.get('failure'),'Completed successful20-case run required')
    equal((run['fresh_m4_build'],run['build_reused']),(True,False),'Fresh actual-M4 builds, not reused M1 images')
    run_start,run_end=(datetime.fromisoformat(run[k]) for k in ('started_at_utc','completed_at_utc'));need(run_start<run_end,'Positive complete measurement interval')
    equal(run['threads'],16,'M4 peer thread count');equal(config['threads'],16,'Configured peer thread count');equal(run['package_versions'],VERSIONS,'Pinned actual package versions')
    equal((run['host']['cpu'],run['host']['cpu_cores'],run['host']['gpu_cores'],run['host']['memory_bytes']),('Apple M4 Max',16,40,128*2**30),'Actual M4 host inventory')
    for name in ('start_load','end_load'):
        row=run[name];need(row['power_source'] and row['power_configuration'] and row['swap'],'Recorded host power/swap metadata')
    for key in ('library','metallib','baseline_library','baseline_metallib'):equal(run[key+'_sha256'],config[key+'_sha256'],'Run native/shader pin')
    equal(run['qualification_checks_sha256'],config['qualification_sha256'],'Fresh qualification binding')
    equal(run['tools'],TOOLS_SHA,'Frozen orchestration and shim tools')
    for name,pin in TOOLS_SHA.items():equal(digest(out/name),pin,'Archived executed tool '+name)
    equal(run['environment'],{'PYTHONPATH':str(Path(config['source_root'])/'python'),'MA_MEMORY_LIMIT':'51539607552','POLARS_MAX_THREADS':'16'},'Recorded timing environment')
    equal(run['prior_run_sha256'],PRIOR_RUN,'Original schedule receipt');equal(digest(out/'prior-evidence/run.json'),PRIOR_RUN,'Archived prior run')
    equal((out/'prior-evidence/run.json').read_bytes(),blob(repo,SOURCE,'bench/results/'+PRIOR_NAME+'/run.json'),'Prior receipt equals immutable merged source')
    prior=read(out/'prior-evidence/run.json');equal([(x['query'],x['tier']) for x in prior['cases']],list(CASES),'Original20-case inventory')
    equal([(x['query'],x['tier']) for x in run['cases']],list(CASES),'Completed20-case inventory')
    for key,value in [('expected_cases',20),('expected_timed_rounds',144),('expected_reported_outputs',492),('expected_historical_outputs',136),('expected_total_outputs',628)]:equal(run[key],value,'Declared '+key)
    files=git_files(repo,SOURCE);basefiles=git_files(repo,BASE)
    for prefix,commit,rows in [('',SOURCE,files),('baseline-',BASE,basefiles)]:
        expected={'source_commit':commit,'source_status':'','source_file_count':len(rows),'source_sha256':source_digest(rows),'files':rows}
        for phase in ('start','end'):
            p=out/(prefix+'source-'+phase+'.json');equal(read(p),expected,'Immutable remote protected source '+prefix+phase)
            field=prefix.replace('-','_')+('source_snapshot_sha256' if phase=='start' else 'source_end_sha256');equal(digest(p),run[field],'Source snapshot receipt')
    qualification=check_qualification(out,run,config,files,basefiles)
    ports=check_ports(out,run,config,repo);staging,old_cases=check_staging(out,run,config,prior)
    expected_stats=[{k:x[k] for k in ('path','size_bytes','mtime_ns','inode')} for x in staging['files']]
    equal(run['input_stats_start'],expected_stats,'Verified remote payload stats before timing');equal(run['input_stats_end'],expected_stats,'Verified remote payload stats after timing')
    first=run['case_plan'][0];remote_out=Path(first['worker_argv'][first['worker_argv'].index('--out')+1]).parent;shim=Path(first['argv'][2])
    equal(shim.name,'thread_shim.py','Reviewed launch shim')
    expected_plan=plan(config,prior,remote_out,shim);equal(run['case_plan'],expected_plan,'Only reviewed host/path/thread changes to original commands')
    current_package=package(files,config['source_root'],SOURCE);before_package=package(basefiles,config['baseline_root'],BASE)
    reported=historical=round_count=0;round_wins=Counter();case_wins=Counter();pairwins=Counter();round_ties=case_ties=0;results=[];last_end=None
    for entry,command in zip(run['cases'],expected_plan):
        q,t=entry['query'],entry['tier'];label=q+'-'+t;special=q in ('q6','q9');metal='metal' if special else 'candidate';arms=['metal','duckdb','pyarrow'] if special else ['before','candidate','duckdb','pyarrow'];orders=schedules(q)
        for key in ('argv','worker_argv','worker_module'):equal(entry[key],command[key],label+' executed '+key)
        equal(entry['exit_code'],0,label+' successful worker');a,b=(datetime.fromisoformat(entry[k]) for k in ('started_at_utc','completed_at_utc'))
        need(run_start<=a<b<=run_end and (last_end is None or a>=last_end),label+' sequential case timing');last_end=b
        number(entry['elapsed_seconds'],label+' process duration');need(abs((b-a).total_seconds()-entry['elapsed_seconds'])<2,label+' wall/monotonic duration')
        log=at(out,entry['log']);equal(digest(log),entry['log_sha256'],label+' complete worker log');need('MA_PROBE_' not in log.read_text(errors='replace'),label+' no diagnostic traces')
        equal(entry['result'],label+'.json',label+' result path');result=out/entry['result'];equal(digest(result),entry['result_sha256'],label+' raw receipt pin')
        need(not (out/(label+'.partial')).exists(),label+' no unfinished receipt')
        r=read(result);old=old_cases[label];module=entry['worker_module'];equal(r['harness_sha256'],ports[module]['original_sha256'],label+' original immutable worker identity')
        for field in ('query','tier','input_sha256','input_rows','output_rows','input_dtypes','duckdb_sql','seed','cycles','memory_limit_setting','harness_sha256'):equal(r[field],old[field],label+' unchanged workload '+field)
        stem='G1_'+('1e7' if t=='10m' else '1e8')+'_1e2_0_0';equal(r['input'],str(Path(config['data_root'])/(stem+'.feather')),label+' staged canonical input')
        equal(r['input_rows'],10_000_000 if t=='10m' else 100_000_000,label+' exact input rows')
        equal(r['python'].split()[0],VERSIONS['python'],label+' Python version')
        for name in ('numpy','pandas','pyarrow','duckdb'):equal(r[name],VERSIONS[name],label+' package version')
        need(r['platform'].startswith('macOS-') and 'arm64' in r['platform'],label+' native Apple platform')
        equal((r['pyarrow_threads'],r['duckdb_threads']),(16,16),label+' actual peer threads');need('PANDAS_SCAN' in r['duckdb_plan'],label+' registered pandas scan')
        equal(r['memory_limit_setting'],'51539607552',label+' native48GiB budget');number(r['setup']['duckdb_register_ms'],label+' outside-clock registration',True)
        if special:
            equal(r['python_source'],current_package,label+' current Python package');equal(r['library'],config['library'],label+' current native path');equal(r['library_sha256'],config['library_sha256'],label+' current native image');equal(r['build']['metallib_sha256'],config['metallib_sha256'],label+' current shader')
            equal(r['polars'],VERSIONS['polars'],label+' oracle version');equal(r['polars_oracle_threads'],16,label+' oracle16-thread port')
            for field in ('timing','prior_input_receipt','prior_input_receipt_sha256'):equal(r[field],old[field],label+' unchanged '+field)
            equal(sha_bytes(blob(repo,SOURCE,r['prior_input_receipt'])),r['prior_input_receipt_sha256'],label+' immutable original input receipt')
            ref=at(out,r['polars_reference']);equal(digest(ref),r['reference_sha256'],label+' generated full local oracle bytes')
            equal(entry['generated_oracle'],{'file':ref.name,'sha256':r['reference_sha256']},label+' generated oracle binding')
            if q=='q6':
                for field in ('native_segment_symbol','native_layout_symbol','arrow_quantile_workers'):equal(r[field],old[field],label+' unchanged native/peer operation')
            else:
                for field in ('candidate_symbol','category_code_dtype','integer_measure_bounds'):equal(r[field],old[field],label+' exact correlation route')
                for field in ('absolute_r_tolerance','relative_r_tolerance','exact_zero_r2_groups'):equal(r['reference_check'][field],old['reference_check'][field],label+' correlation validation contract')
                number(r['reference_check']['smallest_positive_r2'],label+' retained small nonzero correlation')
                for value in r['reference_check']['polars_vs_exact_rational'].values():number(value,label+' finite actual-M4 oracle error',True)
        else:
            equal(r['python_sources'],{'before':before_package,'candidate':current_package},label+' isolated current/historical packages')
            equal((r['candidate_library'],r['candidate_library_sha256']),(config['library'],config['library_sha256']),label+' fresh current M4 image')
            equal((r['baseline_library'],r['baseline_library_sha256']),(config['baseline_library'],config['baseline_library_sha256']),label+' fresh historical M4 image')
            equal(entry['worker_argv'][entry['worker_argv'].index('--baseline-sha256')+1],config['baseline_library_sha256'],label+' explicit rebuilt historical image override')
            for field in ('baseline_route','legacy','columns','categorical_code_width','reference_sha256','reference_digest_file','oracle_source_sha256'):equal(r[field],old[field],label+' unchanged route/oracle '+field)
            equal(r['oracle_source_sha256'],files['bench/h2o_suite_oracle.py']['sha256'],label+' immutable full validator')
            ref=Path(config['data_root'])/(stem+'-'+q+'-polars'+('' if q=='q10' else '.feather'));equal(r['polars_reference'],str(ref),label+' staged canonical reference')
        equal([x['order'] for x in r['rounds']],orders,label+' independently reconstructed schedule');equal(set(r['warmups']),set(arms),label+' all warmups')
        for row in r['rounds']:equal(list(row['arms']),row['order'],label+' actual executed order')
        elapsed=0.;imports,bytes_per_row=IMPORTS[q];native=[]
        for index,row in enumerate([r['warmups']]+[x['arms'] for x in r['rounds']]):
            equal(set(row),set(arms),label+' complete arm inventory')
            for arm,sample in row.items():
                validate_record(q,sample,old['warmups'][arm],r['output_rows'],label+'/'+arm);elapsed+=sample['ms']
                if arm=='before':historical+=1
                else:reported+=1
                if arm in ('before',metal):
                    count=sample['counters']
                    for field in ('gpu_operations','gpu_dispatches','gpu_command_buffers'):number(count[field],label+' positive '+field)
                    for field,value in count.items():number(value,label+' finite nonnegative '+field,True)
                    peak=sample['native_peak_bytes'];need(isinstance(peak,int) and not isinstance(peak,bool) and 0<=peak<=51539607552,label+' integer native peak within budget')
                    imp=sample['residency'];expected_imp=old['warmups'][arm]['residency']
                    for field in ('hits','misses','imported_bytes','unregistered_imports','native_hit_bytes','registered','evictions'):equal(imp[field],expected_imp[field],label+' fresh import '+field)
                    if arm==metal:
                        if q in EXPECTED_GPU:equal(tuple(count[k] for k in ('gpu_operations','gpu_dispatches','gpu_command_buffers')),EXPECTED_GPU[q],label+' supported GPU route')
                        equal((imp['unregistered_imports'],imp['imported_bytes']),(imports,bytes_per_row*r['input_rows']),label+' independent input copy contract');equal(imp['hits'],0,label+' no cached input values')
                        if not special:equal(sample['input_snapshot_bytes'],imp['imported_bytes'],label+' copied input bytes')
                        if index:native.append(count)
                    elif 'input_snapshot_bytes' in sample:equal(sample['input_snapshot_bytes'],old['warmups'][arm]['input_snapshot_bytes'],label+' historical snapshot contract')
        need(elapsed<entry['elapsed_seconds']*1000,label+' all complete calls inside worker walltime')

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
    return {'audit_passed':True,'audited_at_utc':utc(),'scope':'actual M4 Max;20cases;3reported engines plus separate historical controls',
        'measured_commit':SOURCE,'fresh_m4_build':True,'build_reused':False,'host':run['host'],'threads':16,
        'library_sha256':config['library_sha256'],'metallib_sha256':config['metallib_sha256'],
        'reported_validations':reported,'historical_validations':historical,'total_validations':reported+historical,'timed_rounds':round_count,
        'case_wins_including_ties':{a:case_wins[a] for a in REPORTED},'sole_fastest_rounds':{a:round_wins[a] for a in REPORTED},
        'tied_case_medians':case_ties,'tied_rounds':round_ties,'metal_pairwise_wins':dict(pairwins),
        'source_sha256':source_digest(files),'qualification':qualification,'run_sha256':digest(out/'run.json'),
        'audit_script_sha256':digest(Path(__file__)),'config_sha256':CONFIG_SHA,'input_staging_sha256':STAGING_SHA,
        'thread_port_manifest_sha256':run['thread_port_manifest_sha256'],
        'large_file_policy':'All56 remote canonical payloads received full SHA-256 before timing and identical start/end stat guards. Offline audit checks canonical hash chains; no remote payload reread.',
        'results':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:parser.error('Run without -O/-OO')
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--source-repo',type=Path,default=LOCAL_REPO)
    args=parser.parse_args()
    print(json.dumps(audit(args.report_dir,args.source_repo),indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError,TypeError,subprocess.CalledProcessError) as error:
        print(json.dumps({'audit_passed':False,'error':str(error)}),file=sys.stderr);raise SystemExit(1) from error
