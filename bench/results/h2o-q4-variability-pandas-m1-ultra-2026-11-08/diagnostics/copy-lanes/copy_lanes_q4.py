"""Isolated Q4 copy-lane screen; all stages instrumented and never official benchmark timings."""
import argparse,ctypes as c,gc,hashlib,json,os,platform,resource,subprocess,sys
from contextlib import AbstractContextManager
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from provenance import digest,git,need,source_snapshot,utc

BASE=Path('/Users/tunguz/Programming/metal-arrow/.build')
BEFORE='c865a2beb6a2ecfc2cfd066379331bac29c68672'
NATIVE='c1e8826152c5a5b9cc9ff3753939702a00b70fad629761db85b8511bbe3f53cf'
INPUTS={'10m':('1e7','ad0a5577fc1d5f44597732f7074e261724b7f962239c622f581a520a44f40d6f','087cdc51c2a585ec75db3e5835346c3888b06a7e721add26fd03462f8a5e2c00',10_000_000),'100m':('1e8','a8bf3248447b07767f81dff200839ec886bbefae940f4616e2cfe96419831f4d','34ce801ad77fe86c5896f84db61d70b7c9b60cf8a167e4f09deed490f9442af2',100_000_000)}
ORDERS=(('legacy','duckdb','pyarrow','metal','metal'),('legacy','pyarrow','duckdb','metal','metal'))
PHASES=(4,8,16,4)
PROBE_HEAD='af2de6eb288fe34a55536de11006f8dbfd65b472'
SOURCE_PATHS=('CMakeLists.txt','CMakePresets.json','cmake','include','src','python','tests','bench','third_party')

def usage():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return {k:getattr(r,k) for k in ('ru_utime','ru_stime','ru_minflt','ru_majflt','ru_nvcsw','ru_nivcsw')}
def delta(a,b):return {k:b[k]-v for k,v in a.items()}
def host():
    return {'utc':utc(),'load_average':list(os.getloadavg()),'swap':subprocess.check_output(['sysctl','vm.swapusage'],text=True).strip(),'vm_stat':subprocess.check_output(['vm_stat'],text=True),'rss_bytes':1024*int(subprocess.check_output(['ps','-o','rss=','-p',str(os.getpid())],text=True))}
class Trace(AbstractContextManager):
    def __init__(self,targets):self.targets=targets;self.stack=[];self.events=[];self.originals=[]
    def __enter__(self):
        for module,name,label in self.targets:
            original=getattr(module,name);self.originals.append((module,name,original))
            @wraps(original)
            def wrapper(*args,_original=original,_label=label,**kwargs):
                before=usage();event={'name':_label,'start_ns':perf_counter_ns(),'depth':len(self.stack),'children_ns':0}
                if _label=='snapshot':event.update(rows=len(args[1]),dtype=str(args[1].type),logical_bytes=len(args[1])*args[1].type.bit_width//8)
                self.stack.append(event)
                try:return _original(*args,**kwargs)
                finally:
                    event['end_ns']=perf_counter_ns();self.stack.pop();event['inclusive_ns']=event['end_ns']-event['start_ns'];event['usage']=delta(before,usage())
                    if self.stack:self.stack[-1]['children_ns']+=event['inclusive_ns']
                    event['exclusive_ns']=event['inclusive_ns']-event['children_ns'];self.events.append(event)
            setattr(module,name,wrapper)
        return self
    def __exit__(self,*exc):
        for module,name,original in reversed(self.originals):setattr(module,name,original)
    def summary(self,wall):
        rows={}
        for e in self.events:
            r=rows.setdefault(e['name'],{'calls':0,'inclusive_ms':0.,'exclusive_ms':0.});r['calls']+=1
            for k in ('inclusive','exclusive'):r[k+'_ms']+=e[k+'_ns']/1e6
        return {'functions':rows,'unattributed_ms':wall-sum(e['inclusive_ns']/1e6 for e in self.events if e['depth']==0)}

def probe_snapshot(root):
    need(git(root,'rev-parse','HEAD')==PROBE_HEAD,'Wrong isolated probe base')
    raw=subprocess.check_output(['git','-C',str(root),'ls-files','-z','--cached','--others','--exclude-standard','--',*SOURCE_PATHS]).split(b'\0')
    names=sorted({x.decode() for x in raw if x and not x.decode().startswith('bench/results/')});files={n:digest(root/n) for n in names};h=hashlib.sha256()
    for n,sha in files.items():h.update(n.encode()+b'\0'+bytes.fromhex(sha))
    return {'head':PROBE_HEAD,'checkout':str(root),'status':git(root,'status','--porcelain','--untracked-files=all'),'source_sha256':h.hexdigest(),'files':files,'patch':subprocess.check_output(['git','-C',str(root),'diff','--binary','HEAD','--',*SOURCE_PATHS,':(exclude)bench/results']).decode()}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=BASE/'h2o-q4-copy-probe');p.add_argument('--library',type=Path);p.add_argument('--library-sha256');p.add_argument('--metallib-sha256');p.add_argument('--source-sha256');p.add_argument('--qualification',type=Path);p.add_argument('--qualification-sha256');p.add_argument('--out',type=Path);p.add_argument('--describe-source',action='store_true');p.add_argument('--describe-plan',action='store_true');a=p.parse_args()
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE','0') not in ('','0'):p.error('Assertions must stay enabled')
    if a.describe_plan:print(json.dumps({'warmups':['legacy','metal','duckdb','pyarrow'],'phases':PHASES,'orders_per_phase':ORDERS,'validations':44}));return
    root=a.root.resolve(strict=True);source=probe_snapshot(root)
    if a.describe_source:print(json.dumps(source,indent=2));return
    if any(getattr(a,k) is None for k in ('library','library_sha256','metallib_sha256','source_sha256','qualification','qualification_sha256','out')):p.error('All explicit native/source/qualification/output pins are required')
    lib=a.library.resolve(strict=True);shader=lib.parent/'kernels/metal_arrow.metallib';out=a.out.resolve();stage=out.with_suffix('.partial.json');need(not out.exists() and not stage.exists(),'Fresh output required')
    need(source['source_sha256']==a.source_sha256,'Frozen probe source differs');need(digest(lib)==a.library_sha256 and digest(shader)==a.metallib_sha256,'Native/shader differs');need(digest(a.qualification)==a.qualification_sha256,'Scoped qualification receipt differs')
    qualified=json.loads(a.qualification.read_text());need(qualified['library_sha256']==a.library_sha256 and qualified['source_file_sha256']==source['files']['src/column/column.cpp'] and qualified['checks_passed']==25 and len(qualified['checks'])==25 and qualified['api_validation']['default_restored'] is True,'Scoped qualification source/image/check binding differs')
    n,ih,rh,rows=INPUTS['100m'];path=Path('/private/tmp/metal-arrow-h2o-data')/f'G1_{n}_1e2_0_0.feather';ref=BASE/'h2o-cf9a585-replay/checks'/f'G1_{n}_1e2_0_0-q4-polars.feather';need(digest(path)==ih and digest(ref)==rh,'Canonical fixture/oracle differs')
    os.environ.update(MA_LIBRARY=str(lib),MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20');sys.path[:0]=[str(root),str(root/'python')]
    import duckdb,metal_arrow as ma,numpy as np,pandas as pd,pyarrow as pa,pyarrow.feather as feather
    import metal_arrow._aggregate as aggregate
    from bench.h2o_group_sum_replay import loaded_library
    from bench.h2o_suite_pandas import public_call,arrow_call,duck_sql,record,historical_adapter
    from bench.h2o_q7_import_paired import load_baseline,python_identity
    from bench.h2o_suite_oracle import SuiteOracle
    need(Path(ma.__file__).resolve().parent==root/'python/metal_arrow','Wrong package');pa.set_cpu_count(20);context=ma.get_context();need(context.metal and loaded_library(context.lib.ma_group_reduce_i32x2_f64)==lib,'Wrong native route/image')
    api={}
    for name,types in (('ma_probe_set_copy_lanes',[c.c_uint32]),('ma_probe_copy_lanes_info',[c.POINTER(c.c_uint32)]*2),('ma_probe_copy_lanes_stats',[c.POINTER(c.c_uint64)]*4)):
        f=getattr(context.lib,name);f.argtypes=types;f.restype=c.c_int32;need(loaded_library(f)==lib,'Wrong control image');api[name]=f
    def info():
        requested,used=c.c_uint32(),c.c_uint32();context.check(api['ma_probe_copy_lanes_info'](c.byref(requested),c.byref(used)));values=[c.c_uint64() for _ in range(4)];context.check(api['ma_probe_copy_lanes_stats'](*(c.byref(v) for v in values)));return dict(requested=requested.value,max_used=used.value,**dict(zip(('copy_calls','copied_bytes','eligible_calls','eligible_bytes'),(v.value for v in values))))
    def set_mode(lanes):
        before=info();start=perf_counter_ns();context.check(api['ma_probe_set_copy_lanes'](lanes));ms=(perf_counter_ns()-start)/1e6;after=info();need(after=={'requested':lanes,'max_used':0,'copy_calls':0,'copied_bytes':0,'eligible_calls':0,'eligible_bytes':0},'Setter did not reset observations');return {'before':before,'after':after,'setter_ms':ms}
    legacy_root=BASE/'h2o-suite-before';legacy_commit='540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89';legacy_library=BASE/'h2o-q7-import/libmetalarrow.dylib';legacy_sha='d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0'
    legacy_source=source_snapshot(legacy_root,legacy_commit);need(digest(legacy_library)==legacy_sha,'Historical control image differs');legacy_pkg=load_baseline(legacy_root);os.environ['MA_LIBRARY']=str(legacy_library);legacy_ctx=legacy_pkg.get_context();os.environ['MA_LIBRARY']=str(lib);need(legacy_ctx.metal and loaded_library(legacy_ctx.lib.ma_chunked_group_sum_i64)==legacy_library and legacy_ctx.handle!=context.handle,'Historical context/image isolation differs')
    table=feather.read_table(path,columns=['id4','v1','v2','v3'],memory_map=True);frame=table.to_pandas();del table;need(len(frame)==rows and {k:str(v) for k,v in frame.dtypes.items()}=={'id4':'int32','v1':'int32','v2':'int32','v3':'float64'},'Canonical frame differs');oracle=SuiteOracle('q4',ref)
    con=duckdb.connect(':memory:',config={'threads':'20'});con.register('h2o',frame);sql=duck_sql('q4');plan='\n'.join(x[1] for x in con.execute('EXPLAIN '+sql).fetchall());need('PANDAS_SCAN' in plan and con.execute("SELECT current_setting('threads')").fetchone()[0]==20,'Wrong DuckDB scan')
    legacy_call,legacy_metadata=historical_adapter(legacy_root,legacy_library,legacy_ctx,frame,'q4')
    calls={'legacy':legacy_call,'metal':public_call(ma,'q4',frame),'duckdb':lambda:con.execute(sql).df(),'pyarrow':arrow_call('q4',frame)}
    targets=[(aggregate,k,k) for k in ('project_pandas','_group_snapshots','fused_reductions','_result_keys','_finish')]+[(aggregate,'_snapshot','snapshot'),(context,'import_chunked','import_chunked'),(context.lib,'ma_group_reduce_i32x2_f64','native_reduce')]
    report={'kind':'instrumented-copy-lane-q4-screen','started_at':utc(),'source':source,'library':str(lib),'library_sha256':a.library_sha256,'metallib_sha256':a.metallib_sha256,'script_sha256':digest(Path(__file__)),'provenance_sha256':digest(Path(__file__).with_name('provenance.py')),'qualification_file':str(a.qualification.resolve()),'qualification_sha256':a.qualification_sha256,'qualification_receipt':json.loads(a.qualification.read_text()),'tier':'100m','query':'q4','input':str(path),'input_sha256':ih,'reference':str(ref),'reference_sha256':rh,'input_rows':rows,'input_dtypes':{k:str(v) for k,v in frame.dtypes.items()},'legacy_control':{'root':str(legacy_root),'commit':legacy_commit,'library':str(legacy_library),'library_sha256':legacy_sha,'source':legacy_source,'python_identity':python_identity(legacy_root),'adapter':legacy_metadata},'versions':{'pandas':pd.__version__,'numpy':np.__version__,'pyarrow':pa.__version__,'duckdb':duckdb.__version__},'policy':'Instrumented complete public pandas calls. Setter/getter/host snapshots outside timer; actual policy/copy work inside imports and whole call. Four copy-cap modes4,8,16,4; only Metal payload>=256MiB uses selected cap. Historical540fd raw-sort control precedes each CPU-peer block to reproduce the observed setting; it is separate from reported Metal performance. Every output fully validated; all warmups/transitions retained. No official benchmark inference.','start_host':host(),'warmup_toggle':set_mode(4),'warmups':{},'phases':[]}
    def save():stage.write_text(json.dumps(report,indent=2)+'\n')
    def measure(arm,lanes):
        control_before=info();need(control_before['requested']==lanes,'Unexpected mode');trace=Trace(targets if arm=='metal' else []);outer={}
        def called():
            before=usage();outer['start_ns']=perf_counter_ns()
            try:return calls[arm]()
            finally:outer['end_ns']=perf_counter_ns();outer['usage']=delta(before,usage())
        with trace:sample=record(called,'q4',oracle,ma if arm=='metal' else legacy_pkg if arm=='legacy' else None,legacy_metadata if arm=='legacy' else None)
        control_after=info();need(control_after['requested']==lanes,'Mode changed');d={k:control_after[k]-control_before[k] for k in ('copy_calls','copied_bytes','eligible_calls','eligible_bytes')}
        sample.update(call_observation=outer,stages=trace.summary(sample['ms']),events=trace.events,control_before=control_before,control_after=control_after,copy_delta=d)
        if arm=='metal':
            need(d=={'copy_calls':4,'copied_bytes':rows*20,'eligible_calls':4,'eligible_bytes':rows*20} and control_after['max_used']==lanes,'Copy observation mismatch')
            need(sample['input_snapshot_bytes']==rows*20 and sample['residency']=={'hits':0,'misses':4,'imported_bytes':rows*20,'unregistered_imports':4,'native_hit_bytes':0,'registered':0,'evictions':0},'Fresh snapshot contract failed');ctr=sample['counters'];need(ctr['gpu_operations']==1 and ctr['gpu_command_buffers']==1 and ctr['gpu_dispatches']==2,'Fused route changed');need([e['logical_bytes'] for e in trace.events if e['name']=='snapshot']==[rows*4]*3+[rows*8],'Snapshot events differ');sample['native_minus_host_wait_ms']=sample['stages']['functions']['native_reduce']['inclusive_ms']-ctr['host_wait_ns']/1e6
        else:need(control_after==control_before,'Other engine/control mutated probe copy state')
        print(json.dumps({'arm':arm,'lanes':lanes,'ms':sample['ms'],'stages':sample['stages'],'copy_delta':d,'counters':sample.get('counters')}),flush=True);return sample
    try:
        save()
        for arm in calls:report['warmups'][arm]=measure(arm,4);save()
        for lanes in PHASES:
            phase={'lanes':lanes,'toggle':set_mode(lanes),'host':host(),'blocks':[]};report['phases'].append(phase);save()
            for order in ORDERS:
                block={'order':order,'calls':[]};phase['blocks'].append(block)
                for arm in order:block['calls'].append({'arm':arm,**measure(arm,lanes)});save()
        report['end_host']=host();report['finished_at']=utc();report['source_finish']=probe_snapshot(root);need(report['source_finish']==source,'Probe source changed');need(digest(lib)==a.library_sha256 and digest(shader)==a.metallib_sha256,'Native/shader changed');need(digest(Path(__file__))==report['script_sha256'] and digest(Path(__file__).with_name('provenance.py'))==report['provenance_sha256'],'Diagnostic tools changed');need(digest(a.qualification)==a.qualification_sha256,'Scoped qualification changed');report['legacy_source_finish']=source_snapshot(legacy_root,legacy_commit);need(report['legacy_source_finish']==legacy_source and digest(legacy_library)==legacy_sha,'Historical control source/image changed');report['full_validations']=4+sum(len(b['calls']) for ph in report['phases'] for b in ph['blocks']);need(report['full_validations']==44,'Inventory mismatch');save();stage.replace(out)
    finally:con.close()
if __name__=='__main__':main()
