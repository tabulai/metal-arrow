"""Bounded, uninstrumented J4/J5 current-baseline/candidate regression guard at100M."""
import argparse,json,os,platform,subprocess,sys
from pathlib import Path
from statistics import median
from q4_evidence import *
from qualification_gate import qualification_check
ORDERS=(('before','candidate'),('candidate','before'),('before','candidate'),('candidate','before'))
CONTRACT_SHA='c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--query',choices=('j4','j5'),required=True);p.add_argument('--commit',required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--library-sha256',required=True);p.add_argument('--metallib-sha256',required=True);p.add_argument('--qualification-sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();need(a.commit==CANDIDATE,'Final production commit differs')
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    for k,v in os.environ.items():
        if k in ('PYTHONOPTIMIZE','MTL_DEBUG_LAYER','MTL_SHADER_VALIDATION','MA_POISON_FREED','MA_S1_POISON','MA_TEST_POISON_UNWRITTEN') or k.startswith('MA_PROBE_'):need(v in ('','0'),'Diagnostic environment active: '+k)
    out=a.out.resolve();need(not out.exists() and not out.with_suffix('.partial').exists(),'Fresh output required');out.parent.mkdir(parents=True,exist_ok=True);build=a.build.resolve(strict=True);library=build/'build-metal/libmetalarrow.dylib';shader=library.parent/'kernels/metal_arrow.metallib'
    source=source_snapshot(ROOT,a.commit);baseline=source_snapshot(BEFORE_ROOT,BEFORE);equality=equal_source(BEFORE_ROOT,BEFORE_BUILD_COMMIT,BEFORE);need(digest(library)==a.library_sha256 and digest(shader)==a.metallib_sha256 and digest(BEFORE_LIBRARY)==BEFORE_NATIVE and digest(BEFORE_LIBRARY.parent/'kernels/metal_arrow.metallib')==BEFORE_SHADER,'Native/shader pins differ');need(digest(build/'qualification/checks.json')==a.qualification_sha256 and digest(Path(__file__).with_name('qualification_gate.py'))==GATE,'Qualification/gate differs');qualified=qualification_check(build/'qualification',ROOT,a.commit,a.library_sha256,a.metallib_sha256,utc())
    for lib in (library,BEFORE_LIBRARY):need('ma_probe_' not in subprocess.check_output(['nm','-gU',str(lib)],text=True) and b'MA_PROBE_' not in lib.read_bytes(),'Probe image forbidden')
    os.environ.update(PYTHONPATH=str(ROOT/'python'),MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20');sys.path[:0]=[str(ROOT),str(ROOT/'python')]
    import duckdb,metal_arrow as ma,numpy as np,pandas as pd,pyarrow as pa
    from bench.h2o_join_replay import load_package,open_context,prepare_case,record,save
    from bench.h2o_join_overhead import ALLOCATOR_SYMBOLS,cache_snapshot
    from bench.h2o_q7_import_paired import python_identity
    need({'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'duckdb':duckdb.__version__,'pyarrow':pa.__version__}==VERSIONS,'Pinned versions differ');need(Path(ma.__file__).resolve().parent==ROOT/'python/metal_arrow','Wrong candidate package');pa.set_cpu_count(20)
    helpers={}
    for name in ('h2o_join_replay.py','h2o_join_pandas.py','h2o_join_oracle.py','h2o_join_materialize.py','h2o_join_overhead.py','h2o_run.py','h2o_input.py','h2o_q7_import_paired.py'):
        key='bench/'+name;need(source['files'][key]['sha256']==baseline['files'][key]['sha256'],'Join timing/validation helper changed');helpers[key]=source['files'][key]['sha256']
    manifest=Path('/private/tmp/metal-arrow-h2o-join-data/100m-manifest.json');left,right,oracle,info,primary=prepare_case(manifest,a.query,BASE/'h2o-join-oracles',out.stem);need(info['primary_sha256']==__import__('hashlib').sha256(subprocess.check_output(['git','-C',str(BEFORE_ROOT),'show',BEFORE+':'+str(Path(info['primary']).relative_to(ROOT))])).hexdigest(),'Join canonical receipt differs from immutable baseline')
    contract_file=BEFORE_ROOT/'bench/results/h2o-merged-input-driver-joins-pandas-m1-ultra-2026-11-07/metal-contract.json';need(digest(contract_file)==CONTRACT_SHA,'Join snapshot contract differs');contract=read(contract_file)[a.query+'-100m'];before,identity=load_package(BEFORE_ROOT);packages={'before':before,'candidate':ma};native={}
    for arm,lib,sha in (('before',BEFORE_LIBRARY,BEFORE_NATIVE),('candidate',library,a.library_sha256)):_,native[arm]=open_context(packages[arm],lib,symbols=ALLOCATOR_SYMBOLS,expected_sha256=sha)
    need(before.get_context().handle!=ma.get_context().handle,'Contexts not isolated');kwargs={'on':info['key'],'how':info['how'],'execution':'gpu','output':'pandas'};calls={arm:lambda package=package:package.join_unique(left,right,**kwargs) for arm,package in packages.items()}
    report={**info,'kind':'bounded-join-regression-guard','started_at_utc':utc(),'candidate_commit':a.commit,'baseline_commit':BEFORE,'baseline_qualified_commit':BEFORE_BUILD_COMMIT,'source_start':source,'baseline_source_start':baseline,'baseline_source_equality':equality,'qualification':qualified,'qualification_checks_sha256':a.qualification_sha256,'native':native,'metallib_sha256':a.metallib_sha256,'baseline_metallib_sha256':BEFORE_SHADER,'python_sources':{'before':identity,'candidate':python_identity(ROOT)},'helper_pins':helpers,'contract':contract,'contract_sha256':CONTRACT_SHA,'script_sha256':digest(Path(__file__)),'evidence_sha256':digest(Path(__file__).with_name('q4_evidence.py')),'qualification_gate_sha256':GATE,'orders':ORDERS,'expected_validations':10,'timing':'Uninstrumented public join_unique pandas input through full pandas output; preparation,GC,cache observation and full payload validation outside. Four AB/BA rounds,2each,plus1warmup per arm. This bounded check is not a replacement for the full join suite.','warmups':{},'rounds':[]}
    def sample(arm):
        package=packages[arm];before_cache=cache_snapshot(package);r=record(calls[arm],oracle,module=package,contract=contract);r.update(cache_before_record=before_cache,cache_after_record=cache_snapshot(package));return r
    save(report,out)
    for arm in packages:report['warmups'][arm]=sample(arm);save(report,out);print('WARMUP '+arm+' '+str(report['warmups'][arm]['ms']),flush=True)
    for order in ORDERS:
        row={'order':order,'arms':{}};report['rounds'].append(row)
        for arm in order:row['arms'][arm]=sample(arm);save(report,out)
        print(json.dumps({a:row['arms'][a]['ms'] for a in order}),flush=True)
    report['source_end']=source_snapshot(ROOT,a.commit);report['baseline_source_end']=source_snapshot(BEFORE_ROOT,BEFORE);need(report['source_end']==source and report['baseline_source_end']==baseline,'Source changed');need(digest(library)==a.library_sha256 and digest(shader)==a.metallib_sha256 and digest(BEFORE_LIBRARY)==BEFORE_NATIVE and digest(BEFORE_LIBRARY.parent/'kernels/metal_arrow.metallib')==BEFORE_SHADER,'Native/shader changed');need(digest(Path(__file__))==report['script_sha256'] and digest(Path(__file__).with_name('q4_evidence.py'))==report['evidence_sha256'],'Guard tool changed')
    report.update(completed_at_utc=utc(),full_validations=10,median_ms={a:median(r['arms'][a]['ms'] for r in report['rounds']) for a in packages});save(report,out,final=True);print(json.dumps(report['median_ms']),flush=True)
if __name__=='__main__':main()
