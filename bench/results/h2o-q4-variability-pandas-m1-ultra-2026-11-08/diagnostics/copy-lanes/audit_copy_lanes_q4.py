"""Read-only audit of every retained call in the isolated Q4 copy-lane screen."""
import argparse,hashlib,json,math,sys
from pathlib import Path
from statistics import median

def need(v,msg):
    if not v:raise ValueError(msg)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def num(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0
def summarize(samples):
    fields={'whole_ms':lambda v:v['ms'],'import_ms':lambda v:v['stages']['functions']['import_chunked']['inclusive_ms'],'native_ms':lambda v:v['stages']['functions']['native_reduce']['inclusive_ms'],'wait_ms':lambda v:v['counters']['host_wait_ns']/1e6,'gpu_ms':lambda v:v['counters']['gpu_time_ns']/1e6,'minor_faults':lambda v:v['call_observation']['usage']['ru_minflt'],'system_seconds':lambda v:v['call_observation']['usage']['ru_stime']}
    return {k:{'n':len(samples),'median':median(fn(v) for v in samples),'min':min(fn(v) for v in samples),'max':max(fn(v) for v in samples)} for k,fn in fields.items()}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--driver',type=Path,required=True);p.add_argument('--driver-sha256',required=True);p.add_argument('--source-sha256',required=True);p.add_argument('--library-sha256',required=True);p.add_argument('--metallib-sha256',required=True);p.add_argument('--qualification-sha256',required=True);a=p.parse_args()
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    r=json.loads(a.receipt.read_text());need(r['kind']=='instrumented-copy-lane-q4-screen' and r['query']=='q4' and r['tier']=='100m' and r['input_rows']==100000000 and r['full_validations']==44 and 'finished_at' in r,'Incomplete/wrong diagnostic');need(digest(a.driver)==a.driver_sha256==r['script_sha256'],'Frozen driver differs')
    need(r['source']==r['source_finish'] and r['source']['source_sha256']==a.source_sha256 and r['source']['head']=='af2de6eb288fe34a55536de11006f8dbfd65b472','Frozen source differs');h=hashlib.sha256()
    for name,sha in sorted(r['source']['files'].items()):h.update(name.encode()+b'\0'+bytes.fromhex(sha))
    need(h.hexdigest()==a.source_sha256,'Source digest inconsistent');need(r['library_sha256']==a.library_sha256 and r['metallib_sha256']==a.metallib_sha256 and r['qualification_sha256']==a.qualification_sha256,'Image/qualification binding differs')
    need(digest(Path(r['library']))==a.library_sha256 and digest(Path(r['library']).parent/'kernels/metal_arrow.metallib')==a.metallib_sha256,'Image/shader bytes differ');need(digest(Path(r['qualification_file']))==a.qualification_sha256 and json.loads(Path(r['qualification_file']).read_text())==r['qualification_receipt'],'Scoped qualification differs');q=r['qualification_receipt'];need(q['library_sha256']==a.library_sha256 and q['source_file_sha256']==r['source']['files']['src/column/column.cpp'] and q['checks_passed']==25 and len(q['checks'])==25 and q['api_validation']['default_restored'] is True,'Scoped qualification check/source/image binding differs')
    need(r['input_sha256']=='a8bf3248447b07767f81dff200839ec886bbefae940f4616e2cfe96419831f4d' and r['reference_sha256']=='34ce801ad77fe86c5896f84db61d70b7c9b60cf8a167e4f09deed490f9442af2','Canonical fixture/oracle binding differs');need([ph['lanes'] for ph in r['phases']]==[4,8,16,4],'Phase schedule differs');need(set(r['warmups'])=={'legacy','metal','duckdb','pyarrow'},'Warmup inventory differs')
    legacy=r['legacy_control'];need(legacy['commit']=='540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89' and legacy['library_sha256']=='d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0' and digest(Path(legacy['library']))==legacy['library_sha256'] and legacy['source']==r['legacy_source_finish'],'Historical control identity differs')
    expected_orders=[['legacy','duckdb','pyarrow','metal','metal'],['legacy','pyarrow','duckdb','metal','metal']];count=0;last=None;metals=[]
    def toggle(t,lanes):
        nonlocal last
        if last is not None:need(t['before']==last,'Setter continuity differs')
        need(num(t['setter_ms']) and t['after']=={'requested':lanes,'max_used':0,'copy_calls':0,'copied_bytes':0,'eligible_calls':0,'eligible_bytes':0},'Setter/reset evidence differs');last=t['after']
    def sample(v,arm,lanes):
        nonlocal count,last
        need(v['control_before']==last,'Per-call control continuity differs');before,after=v['control_before'],v['control_after'];need(before['requested']==after['requested']==lanes,'Unexpected copy mode');d={k:after[k]-before[k] for k in ('copy_calls','copied_bytes','eligible_calls','eligible_bytes')};need(d==v['copy_delta'],'Copy delta arithmetic differs');need(num(v['ms']) and v['ms']>0,'Invalid whole time')
        expected={'id4':'int32','v1':'float64','v2':'float64','v3':'float64'};valid=v['validation'];need(v['output_dtypes']==expected and valid['matches']=='polars' and valid['rows']==100 and valid['dtypes']==expected and set(valid['max_abs_float_error'])=={'v1','v2','v3'} and all(num(x) for x in valid['max_abs_float_error'].values()),'Full validation evidence differs')
        outer=v['call_observation'];need(outer['start_ns']<outer['end_ns'] and (outer['end_ns']-outer['start_ns'])/1e6<=v['ms'] and all(num(x) for x in outer['usage'].values()),'Whole-call resource/timing evidence differs')
        if arm=='metal':
            need(d=={'copy_calls':4,'copied_bytes':2000000000,'eligible_calls':4,'eligible_bytes':2000000000} and after['max_used']==lanes,'Actual copy lane/bytes proof differs');need(v['residency']=={'hits':0,'misses':4,'imported_bytes':2000000000,'unregistered_imports':4,'native_hit_bytes':0,'registered':0,'evictions':0} and v['input_snapshot_bytes']==2000000000,'Fresh snapshot contract differs');ctr=v['counters'];need(all(num(x) and isinstance(x,int) for x in ctr.values()) and ctr['gpu_operations']==1 and ctr['gpu_command_buffers']==1 and ctr['gpu_dispatches']==2 and ctr['gpu_time_ns']>0,'GPU route/counters differ')
            snaps=[e for e in v['events'] if e['name']=='snapshot'];need([e['logical_bytes'] for e in snaps]==[400000000]*3+[800000000] and [e['dtype'] for e in snaps]==['int32']*3+['double'],'Snapshot event inventory differs')
            functions={};stack=[];children={id(e):0 for e in v['events']};root_ns=0
            for e in sorted(v['events'],key=lambda x:x['start_ns']):
                while stack and e['start_ns']>=stack[-1]['end_ns']:stack.pop()
                need(e['depth']==len(stack),'Recorded stage depth differs from containment')
                if stack:
                    need(e['end_ns']<=stack[-1]['end_ns'],'Crossing stage intervals');children[id(stack[-1])]+=e['end_ns']-e['start_ns']
                else:root_ns+=e['end_ns']-e['start_ns']
                stack.append(e)
            need(abs(v['stages']['unattributed_ms']-(v['ms']-root_ns/1e6))<1e-9,'Unattributed timing arithmetic differs')
            for e in v['events']:
                need(e['children_ns']==children[id(e)],'Direct-child duration sum differs')
                need(outer['start_ns']<=e['start_ns']<=e['end_ns']<=outer['end_ns'] and e['inclusive_ns']==e['end_ns']-e['start_ns'] and e['exclusive_ns']==e['inclusive_ns']-e['children_ns'] and e['exclusive_ns']>=0,'Nested stage timer differs');z=functions.setdefault(e['name'],{'calls':0,'inclusive_ms':0.,'exclusive_ms':0.});z['calls']+=1;z['inclusive_ms']+=e['inclusive_ns']/1e6;z['exclusive_ms']+=e['exclusive_ns']/1e6
            need(functions==v['stages']['functions'],'Stage summary differs');need(functions['import_chunked']['calls']==4 and functions['native_reduce']['calls']==1 and functions['fused_reductions']['calls']==1 and functions['_finish']['calls']==1,'Instrumented path differs');need(abs(v['native_minus_host_wait_ms']-(functions['native_reduce']['inclusive_ms']-ctr['host_wait_ns']/1e6))<1e-9,'Native residual differs')
        else:
            need(after==before and v['events']==[],'Other engine/control touched probe state')
            if arm=='legacy':need(v['input_snapshot_bytes']==2000000000 and v['counters']['gpu_operations']>0 and v['counters']['gpu_dispatches']>0 and all(x==0 for x in v['residency'].values()),'Historical raw adapter contract differs')
        count+=1;last=after
    toggle(r['warmup_toggle'],4)
    for arm in ('legacy','metal','duckdb','pyarrow'):sample(r['warmups'][arm],arm,4)
    phase_summaries=[]
    for ph in r['phases']:
        mode=ph['lanes'];toggle(ph['toggle'],mode);need([b['order'] for b in ph['blocks']]==expected_orders,'Within-phase order differs');values=[]
        for block in ph['blocks']:
            need([v['arm'] for v in block['calls']]==block['order'],'Call sequence differs')
            for v in block['calls']:
                sample(v,v['arm'],mode)
                if v['arm']=='metal':values.append(v);metals.append((mode,v))
        need(len(values)==4,'Wrong phase Metal count');phase_summaries.append({'lanes':mode,'statistics':summarize(values)})
    need(count==44,'Wrong complete-output count');pooled={str(mode):summarize([v for m,v in metals if m==mode]) for mode in (4,8,16)}
    print(json.dumps({'passed':True,'receipt_sha256':digest(a.receipt),'auditor_sha256':digest(Path(__file__)),'full_validations':count,'timed_metal_calls':16,'phase_summaries':phase_summaries,'pooled_mode_summaries':pooled,'scope':'Instrumented fixed-order diagnostic screen; both four-lane phases pooled only for descriptive statistics; all warmups/transitions retained, no official speedup claim.'},indent=2))
if __name__=='__main__':main()
