"""Diagnostic Q4 public calls: inclusive nested Python/native stages, never official timings."""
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
ORDERS=(('metal','metal'),('duckdb','pyarrow','metal','metal'),('pyarrow','duckdb','metal','metal'))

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

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=BASE/'h2o-q4-variability-before');p.add_argument('--commit',default=BEFORE);p.add_argument('--library',type=Path,default=BASE/'h2o-groupby-current-native-2026-11-08/build-metal/libmetalarrow.dylib');p.add_argument('--library-sha256',default=NATIVE);p.add_argument('--tier',choices=INPUTS,default='100m');p.add_argument('--out',type=Path,required=True);p.add_argument('--describe-plan',action='store_true');a=p.parse_args()
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE','0') not in ('','0'):p.error('Assertions must stay enabled')
    if a.describe_plan:print(json.dumps({'warmups':['metal','duckdb','pyarrow'],'orders':ORDERS,'validations':13}));return
    root=a.root.resolve(strict=True);lib=a.library.resolve(strict=True);out=a.out.resolve();need(not out.exists() and not out.with_suffix('.partial.json').exists(),'Output already exists')
    source=source_snapshot(root,a.commit);need(digest(lib)==a.library_sha256,'Native digest mismatch')
    n,ih,rh,rows=INPUTS[a.tier];path=Path('/private/tmp/metal-arrow-h2o-data')/f'G1_{n}_1e2_0_0.feather';ref=BASE/'h2o-cf9a585-replay/checks'/f'G1_{n}_1e2_0_0-q4-polars.feather'
    need(digest(path)==ih and digest(ref)==rh,'Canonical fixture/oracle changed')
    os.environ.update(MA_LIBRARY=str(lib),MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20');sys.path[:0]=[str(root),str(root/'python')]
    import duckdb,metal_arrow as ma,numpy as np,pandas as pd,pyarrow as pa,pyarrow.feather as feather
    import metal_arrow._aggregate as aggregate
    from bench.h2o_group_sum_replay import loaded_library
    from bench.h2o_suite_pandas import public_call,arrow_call,duck_sql,record
    from bench.h2o_suite_oracle import SuiteOracle
    need(Path(ma.__file__).resolve().parent==root/'python/metal_arrow','Wrong Python package');pa.set_cpu_count(20)
    context=ma.get_context();need(context.metal and loaded_library(context.lib.ma_group_reduce_i32x2_f64)==lib,'Wrong native image/route')
    table=feather.read_table(path,columns=['id4','v1','v2','v3'],memory_map=True);frame=table.to_pandas();del table
    need(len(frame)==rows and {k:str(v) for k,v in frame.dtypes.items()}=={'id4':'int32','v1':'int32','v2':'int32','v3':'float64'},'Canonical frame mismatch');oracle=SuiteOracle('q4',ref)
    con=duckdb.connect(':memory:',config={'threads':'20'});con.register('h2o',frame);sql=duck_sql('q4');plan='\n'.join(r[1] for r in con.execute('EXPLAIN '+sql).fetchall());need('PANDAS_SCAN' in plan and con.execute("SELECT current_setting('threads')").fetchone()[0]==20,'Wrong DuckDB scan')
    calls={'metal':public_call(ma,'q4',frame),'duckdb':lambda:con.execute(sql).df(),'pyarrow':arrow_call('q4',frame)}
    targets=[(aggregate,k,k) for k in ('project_pandas','_group_snapshots','fused_reductions','_result_keys','_finish')]+[(aggregate,'_snapshot','snapshot'),(context,'import_chunked','import_chunked'),(context.lib,'ma_group_reduce_i32x2_f64','native_reduce')]
    report={'kind':'instrumented-q4-diagnostic','started_at':utc(),'root':str(root),'source':source,'library':str(lib),'library_sha256':a.library_sha256,'script_sha256':digest(Path(__file__)),'provenance_sha256':digest(Path(__file__).with_name('provenance.py')),'tier':a.tier,'query':'q4','input':str(path),'input_sha256':ih,'reference':str(ref),'reference_sha256':rh,'input_rows':rows,'input_dtypes':{k:str(v) for k,v in frame.dtypes.items()},'versions':{'pandas':pd.__version__,'numpy':np.__version__,'pyarrow':pa.__version__,'duckdb':duckdb.__version__},'policy':'Whole public pandas calls include instrumentation and fresh four-column snapshots. All stages are inclusive/nested; exclusive subtracts nested instrumented intervals. Native minus host_wait is residual, not CPU-float timing. GC, oracle validation, host snapshots, DuckDB registration outside timer. Never official performance results.','warmups':{},'blocks':[],'start_host':host()}
    stage=out.with_suffix('.partial.json')
    def save():stage.write_text(json.dumps(report,indent=2)+'\n')
    def measure(arm):
        trace=Trace(targets if arm=='metal' else []);outer={}
        def called():
            before=usage();outer['start_ns']=perf_counter_ns()
            try:return calls[arm]()
            finally:outer['end_ns']=perf_counter_ns();outer['usage']=delta(before,usage())
        with trace:sample=record(called,'q4',oracle,ma if arm=='metal' else None)
        sample.update(call_observation=outer,stages=trace.summary(sample['ms']),events=trace.events)
        if arm=='metal':
            need(sample['input_snapshot_bytes']==rows*20 and sample['residency']['unregistered_imports']==4 and sample['residency']['hits']==0,'Fresh snapshot contract failed')
            need(sample['counters']['gpu_operations']==1 and sample['counters']['gpu_command_buffers']==1 and sample['counters']['gpu_dispatches']==2,'Fused path changed')
            snaps=[e for e in trace.events if e['name']=='snapshot'];need([e['logical_bytes'] for e in snaps]==[rows*4]*3+[rows*8],'Snapshot event mismatch')
            f=sample['stages']['functions'];sample['native_minus_host_wait_ms']=f['native_reduce']['inclusive_ms']-sample['counters']['host_wait_ns']/1e6
        print(json.dumps({'arm':arm,'ms':sample['ms'],'stages':sample['stages'],'counters':sample.get('counters'),'native_minus_host_wait_ms':sample.get('native_minus_host_wait_ms')}),flush=True);return sample
    try:
        save()
        for arm in calls:report['warmups'][arm]=measure(arm);save()
        for order in ORDERS:
            block={'order':order,'host':host(),'calls':[]};report['blocks'].append(block)
            for arm in order:block['calls'].append({'arm':arm,**measure(arm)});save()
        report['finished_at']=utc();report['end_host']=host();report['source_finish']=source_snapshot(root,a.commit);need(report['source_finish']==source,'Source changed');need(digest(lib)==a.library_sha256,'Native changed');report['full_validations']=3+sum(len(b['calls']) for b in report['blocks']);need(report['full_validations']==13,'Inventory mismatch');save();stage.replace(out)
    finally:con.close()
if __name__=='__main__':main()
