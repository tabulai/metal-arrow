"""Instrumented cache-cap intervention; diagnostic timings, not benchmark medians."""
import ctypes as c
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import metal_arrow as ma
from bench.h2o_join_profile import StageTrace
from bench.h2o_join_replay import ROOT, prepare_case, open_context, record, native_memory, utc_now
from bench.h2o_q7_import_paired import python_identity

OUT=Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-j5-allocation-profile/cache-probe.json')
LIB=Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-j5-merged-native/libmetalarrow.dylib')
COMMIT='ad62b1549b498a5221629045035189865dd78062'
SHA='c11a35227822666291e0754b12b78083b398c073a53352d1203d85a4922ce16c'
assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==COMMIT
assert not OUT.exists()
left,right,oracle,info,_=prepare_case(Path('/private/tmp/metal-arrow-h2o-join-data/100m-manifest.json'),'j5',Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-join-oracles'),'cache-probe')
context,native=open_context(ma,LIB,symbols=('ma_chunked_inner_gather_i32_writable','ma_writable_buffer_data','ma_writable_buffer_release'),expected_sha256=SHA)
contract=json.loads((ROOT/'bench/results/h2o-merged-j5-joins-pandas-m1-ultra-2026-11-07/metal-contract.json').read_text())['j5-100m']
report={**info,'source':python_identity(ROOT),'native':native,'diagnostic':__doc__,'started_at_utc':utc_now(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'phases':[]}

def save():
    OUT.with_suffix('.partial').write_text(json.dumps(report,indent=2)+'\n')

def usage():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return {k:getattr(r,k) for k in ('ru_utime','ru_stime','ru_minflt','ru_majflt','ru_inblock','ru_oublock','ru_nvcsw','ru_nivcsw')}

for cap in (12,20,12,20):
    old=c.c_uint64();context.check(context.lib.ma_context_cache_limit(context.handle,c.byref(old)))
    before=native_memory(ma,context)
    t=time.perf_counter_ns();context.check(context.lib.ma_context_set_cache_limit(context.handle,cap<<30));set_ms=(time.perf_counter_ns()-t)/1e6
    phase={'cache_limit_gib':cap,'previous_cache_limit_bytes':old.value,'set_limit_ms':set_ms,'memory_before_limit_change':before,'samples':[]}
    report['phases'].append(phase);save()
    for i in range(3):
        gc.collect()
        before=native_memory(ma,context)
        stages={}
        def call():
            before_usage=usage();started=time.perf_counter_ns()
            with StageTrace(context,('import_chunked','release')) as imports, StageTrace(context.lib,('ma_chunked_inner_gather_i32_writable',)) as native_trace, StageTrace(ma._join,('_pandas_keys','_fixed_payloads','_writable_numpy')) as python_trace:
                answer=ma.join_unique(left,right,on='id3',how='inner',execution='gpu',output='pandas')
            wall=(time.perf_counter_ns()-started)/1e6
            stages.update(wall_ms=wall,imports=imports.summary(wall)['functions'],native=native_trace.summary(wall)['functions'],python=python_trace.summary(wall)['functions'],usage_delta={k:v-before_usage[k] for k,v in usage().items()})
            return answer
        row=record(call,oracle,module=ma,contract=contract)
        row.update(memory_before_call=before,memory_after_result_release=native_memory(ma,context),stages=stages)
        phase['samples'].append(row);save()
        print(json.dumps({'cap_gib':cap,'sample':i,'ms':row['ms'],'counters':row['counters'],'stages':stages}),flush=True)
report['completed_at_utc']=utc_now();save();OUT.with_suffix('.partial').replace(OUT)
print('COMPLETE',flush=True)
