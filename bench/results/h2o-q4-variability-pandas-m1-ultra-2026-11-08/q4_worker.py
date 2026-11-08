"""Uninstrumented Q4 public pandas API: current baseline, candidate, DuckDB, PyArrow."""
import argparse,ctypes as c,json,os,platform,sys
from pathlib import Path
from statistics import median
from q4_evidence import *

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--commit',required=True);p.add_argument('--library',type=Path,required=True);p.add_argument('--library-sha256',required=True);p.add_argument('--tier',choices=INPUTS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();need(a.commit==CANDIDATE,'Final production commit differs')
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE','0') not in ('','0'):p.error('Assertions must remain enabled')
    root=a.root.resolve(strict=True);library=a.library.resolve(strict=True);out=a.out.resolve();stage=out.with_suffix('.partial.json');need(not out.exists() and not stage.exists(),'Fresh output required')
    need(git(root,'rev-parse','HEAD')==a.commit and git(BEFORE_ROOT,'rev-parse','HEAD')==BEFORE,'Source commits differ')
    for name,sha in FROZEN_HELPERS.items():need(digest(root/name)==sha==digest(BEFORE_ROOT/name),'Frozen helper differs: '+name)
    need(digest(library)==a.library_sha256 and digest(BEFORE_LIBRARY)==BEFORE_NATIVE,'Native image differs')
    path,ref=paths(a.tier);_,ih,rh,rows=INPUTS[a.tier];need(digest(path)==ih and digest(ref)==rh,'Canonical fixture/oracle differs')
    os.environ.update(MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20');sys.path[:0]=[str(root),str(root/'python')]
    import duckdb,metal_arrow as ma,numpy as np,pandas as pd,pyarrow as pa,pyarrow.feather as feather
    from bench.h2o_group_sum_replay import loaded_library
    from bench.h2o_q7_import_paired import load_baseline,python_identity,ARMS as ARM_MAPPING
    from bench.h2o_q8_paired import schedule
    from bench.h2o_run import timed
    from bench.h2o_suite_pandas import public_call,arrow_call,duck_sql,record
    from bench.h2o_suite_oracle import SuiteOracle
    need({'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'duckdb':duckdb.__version__,'pyarrow':pa.__version__}==VERSIONS,'Pinned interpreter/package versions differ');need(Path(ma.__file__).resolve().parent==root/'python/metal_arrow','Wrong candidate package');before=load_baseline(BEFORE_ROOT);pkgs={'before':before,'candidate':ma};setup={};identities={a:python_identity(r) for a,r in (('before',BEFORE_ROOT),('candidate',root))}
    for arm,lib in (('before',BEFORE_LIBRARY),('candidate',library)):
        os.environ['MA_LIBRARY']=str(lib);setup[arm+'_context_ms'],ctx=timed(pkgs[arm].get_context);native=ctx.lib.ma_group_reduce_i32x2_f64
        need(ctx.metal and native.argtypes and loaded_library(native)==lib,'Wrong '+arm+' native image/route')
    need(before.get_context().handle!=ma.get_context().handle,'Contexts not isolated');pa.set_cpu_count(20)
    setup['oracle_ms'],oracle=timed(lambda:SuiteOracle('q4',ref));setup['read_feather_ms'],table=timed(lambda:feather.read_table(path,columns=['id4','v1','v2','v3'],memory_map=True));setup['frame_ms'],frame=timed(table.to_pandas);del table
    dtypes={'id4':'int32','v1':'int32','v2':'int32','v3':'float64'};need(len(frame)==rows and {k:str(v) for k,v in frame.dtypes.items()}==dtypes and oracle.rows==100,'Canonical frame/oracle differs')
    setup['duckdb_connect_ms'],con=timed(lambda:duckdb.connect(':memory:',config={'threads':'20'}));sql=duck_sql('q4')
    try:
        setup['duckdb_register_ms'],_=timed(lambda:con.register('h2o',frame));threads=con.execute("SELECT current_setting('threads')").fetchone()[0];plan='\n'.join(r[1] for r in con.execute('EXPLAIN '+sql).fetchall());need(threads==20 and 'PANDAS_SCAN' in plan,'Wrong DuckDB query/threads')
        calls={'before':public_call(before,'q4',frame),'candidate':public_call(ma,'q4',frame),'duckdb':lambda:con.execute(sql).df(),'pyarrow':arrow_call('q4',frame)}
        report={'query':'q4','tier':a.tier,'started_at_utc':utc(),'candidate_commit':a.commit,'baseline_commit':BEFORE,'candidate_library':str(library),'candidate_library_sha256':a.library_sha256,'baseline_library':str(BEFORE_LIBRARY),'baseline_library_sha256':BEFORE_NATIVE,'python_sources':identities,'harness_sha256':digest(Path(__file__)),'evidence_sha256':digest(Path(__file__).with_name('q4_evidence.py')),'frozen_helpers':FROZEN_HELPERS,'input':str(path),'input_sha256':ih,'polars_reference':str(ref),'reference_sha256':rh,'input_rows':rows,'output_rows':100,'input_dtypes':dtypes,'memory_limit_setting':os.environ['MA_MEMORY_LIMIT'],'baseline_route':'Current c865 public group_aggregate pandas API; separate package/context; no historical raw adapter','timing':'Complete public pandas call through fully materialized pandas result; Metal snapshots and PyArrow conversion inside; DuckDB registration, context setup, GC and full validation outside','python':platform.python_version(),'platform':platform.platform(),'pandas':pd.__version__,'numpy':np.__version__,'duckdb':duckdb.__version__,'pyarrow':pa.__version__,'duckdb_threads':threads,'pyarrow_threads':pa.cpu_count(),'duckdb_sql':sql,'duckdb_plan':plan,'cycles':CYCLES,'seed':SEED,'setup':setup,'warmups':{},'rounds':[]}
        def save():stage.write_text(json.dumps(report,indent=2)+'\n')
        def measure(arm):
            row=record(calls[arm],'q4',oracle,pkgs.get(arm))
            if arm in pkgs:
                r=row['residency'];need(r=={'hits':0,'misses':4,'imported_bytes':rows*20,'unregistered_imports':4,'native_hit_bytes':0,'registered':0,'evictions':0},'Fresh snapshot contract differs')
                need(row['input_snapshot_bytes']==rows*20,'Snapshot bytes differ');ctr=row['counters'];need(ctr['gpu_operations']==1 and ctr['gpu_command_buffers']==1 and ctr['gpu_dispatches']==2,'Fused path differs')
            return row
        save()
        for arm in calls:report['warmups'][arm]=measure(arm);save();print('WARMUP '+arm+' '+str(report['warmups'][arm]['ms']),flush=True)
        for pattern in schedule(CYCLES,SEED):
            order=[ARM_MAPPING[x] for x in pattern];row={'order':order,'arms':{}};report['rounds'].append(row)
            for arm in order:row['arms'][arm]=measure(arm);save()
            print('ROUND '+str(len(report['rounds']))+' '+json.dumps({a:row['arms'][a]['ms'] for a in order}),flush=True)
        report['median_ms']={a:median(r['arms'][a]['ms'] for r in report['rounds']) for a in ARMS};report['completed_at_utc']=utc();report['full_validations']=68
        need(identities=={a:python_identity(r) for a,r in (('before',BEFORE_ROOT),('candidate',root))},'Python source changed');need(digest(library)==a.library_sha256 and digest(BEFORE_LIBRARY)==BEFORE_NATIVE,'Native changed');save();stage.replace(out)
    finally:con.close()
if __name__=='__main__':main()
