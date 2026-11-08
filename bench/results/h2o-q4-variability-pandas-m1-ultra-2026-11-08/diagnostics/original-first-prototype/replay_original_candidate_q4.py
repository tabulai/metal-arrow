"""Diagnostic replay of the original Q4 schedule with its historical raw-sort control."""
import json,os,subprocess,time
from pathlib import Path
from q4_evidence import *
from provenance import source_snapshot
CURRENT_ROOT=ROOT
CURRENT_COMMIT='af2de6eb288fe34a55536de11006f8dbfd65b472'
CURRENT_LIBRARY=BASE/'h2o-q4-small-float-native-2026-11-08/libmetalarrow.dylib'
CURRENT_NATIVE='39fb0462a4c15fa19745a856167e69446fdf98c6500be0af08883244763c89c9'
CURRENT_SHADER='a81962de7e14510e62905467d735f153e15b720f9e6339e90ddfa3a4fdf7a0ba'
out=Path(__file__).resolve().parent/'original-schedule-candidate-replay';out.mkdir(exist_ok=False)
prior=CURRENT_ROOT/'bench/results/h2o-merged-groupby-pandas-m1-ultra-2026-11-08/run.json';run=read(prior);old=next(x for x in run['cases'] if (x['query'],x['tier'])==('q4','100m'));argv=list(old['argv'])
argv[argv.index('--out')+1]=str(out/'q4-100m.json');argv[argv.index('--library')+1]=str(CURRENT_LIBRARY)
need(argv[:4]==[str(PYTHON),'-B','-m','bench.h2o_suite_pandas'],'Original worker differs');source=source_snapshot(CURRENT_ROOT,CURRENT_COMMIT);need(digest(CURRENT_LIBRARY)==CURRENT_NATIVE and digest(CURRENT_LIBRARY.parent/'kernels/metal_arrow.metallib')==CURRENT_SHADER,'Current image differs')
base=Path(argv[argv.index('--baseline-checkout')+1]);lib=Path(argv[argv.index('--baseline-library')+1]);need(git(base,'rev-parse','HEAD')=='540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89' and digest(lib)=='d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0','Historical control differs')
env=dict(os.environ,PYTHONPATH=str(CURRENT_ROOT/'python'),MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20');report={'kind':'original-schedule-diagnostic','started_at':utc(),'original_run':str(prior),'original_run_sha256':digest(prior),'original_case':old,'argv':argv,'cwd':str(CURRENT_ROOT),'environment':{k:env[k] for k in ('PYTHONPATH','MA_MEMORY_LIMIT','POLARS_MAX_THREADS')},'source_start':source,'library_sha256':CURRENT_NATIVE,'metallib_sha256':CURRENT_SHADER,'historical_library_sha256':digest(lib),'expected_outputs':36,'script_sha256':digest(Path(__file__)),'evidence_sha256':digest(Path(__file__).with_name('q4_evidence.py')),'provenance_sha256':digest(Path(__file__).with_name('provenance.py'))}
def save():(out/'run.json').write_text(json.dumps(report,indent=2)+'\n')
save();start=time.monotonic()
with (out/'worker.log').open('w') as f:process=subprocess.run(argv,cwd=CURRENT_ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
report.update(exit_code=process.returncode,elapsed_seconds=time.monotonic()-start,finished_at=utc(),log_sha256=digest(out/'worker.log'));save()
if process.returncode:raise SystemExit(process.returncode)
raw=read(out/'q4-100m.json');need(len(raw['warmups'])==4 and len(raw['rounds'])==8,'Wrong replay inventory');report['source_end']=source_snapshot(CURRENT_ROOT,CURRENT_COMMIT);need(report['source_end']==source,'Current source changed');need(digest(CURRENT_LIBRARY)==CURRENT_NATIVE and digest(CURRENT_LIBRARY.parent/'kernels/metal_arrow.metallib')==CURRENT_SHADER,'Current image/shader changed');need(digest(Path(__file__))==report['script_sha256'] and digest(Path(__file__).with_name('q4_evidence.py'))==report['evidence_sha256'],'External tools changed');report.update(result_sha256=digest(out/'q4-100m.json'),median_ms=raw['median_ms'],full_validations=36);save();print(json.dumps(raw['median_ms']),flush=True)
