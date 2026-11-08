"""Serial, qualification-gated Q4 baseline/candidate/peer comparison (136 full outputs)."""
import argparse,json,os,plistlib,shutil,subprocess,sys,time
from pathlib import Path
from q4_evidence import *
from qualification_gate import qualification_check
SCRIPTS=('run_q4.py','q4_worker.py','q4_evidence.py','qualification_gate.py')
FORBIDDEN=('PYTHONOPTIMIZE','MTL_DEBUG_LAYER','MTL_SHADER_VALIDATION','MA_POISON_FREED','MA_S1_POISON','MA_TEST_POISON_UNWRITTEN')
def host():
    stats=plistlib.loads(subprocess.check_output(['ioreg','-r','-c','IOAccelerator','-a']))
    return {'utc':utc(),'load_average':list(os.getloadavg()),'gpu_utilization':[{k:v for k,v in s.get('PerformanceStatistics',{}).items() if 'Utilization' in k} for s in stats],'swap':subprocess.check_output(['sysctl','vm.swapusage'],text=True).strip()}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--commit',required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--library-sha256',required=True);p.add_argument('--metallib-sha256',required=True);p.add_argument('--qualification-sha256',required=True);p.add_argument('--out',type=Path,default=ROOT/'bench/results/h2o-q4-variability-pandas-m1-ultra-2026-11-08');a=p.parse_args();need(a.commit==CANDIDATE,'Final production commit differs')
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    out=a.out.resolve();build=a.build.resolve(strict=True);library=build/'build-metal/libmetalarrow.dylib';shader=library.parent/'kernels/metal_arrow.metallib';need(not out.exists(),'Fresh output directory required')
    for k,v in os.environ.items():
        if k in FORBIDDEN or k.startswith('MA_PROBE_'):need(v in ('','0'),'Diagnostic environment active: '+k)
    need(git(ROOT,'rev-parse','HEAD')==a.commit,'Wrong candidate HEAD');need(not git(ROOT,'status','--porcelain','--untracked-files=all','--','.',':(exclude)bench/results'),'Candidate checkout has uncommitted changes')
    source=source_snapshot(ROOT,a.commit);baseline=source_snapshot(BEFORE_ROOT,BEFORE);equality=equal_source(BEFORE_ROOT,BEFORE_BUILD_COMMIT,BEFORE)
    for name,sha in FROZEN_HELPERS.items():need(source['files'][name]['sha256']==baseline['files'][name]['sha256']==sha,'Frozen query/oracle helper changed')
    need(digest(library)==a.library_sha256 and digest(shader)==a.metallib_sha256,'Candidate native/shader changed');need(digest(BEFORE_LIBRARY)==BEFORE_NATIVE and digest(BEFORE_LIBRARY.parent/'kernels/metal_arrow.metallib')==BEFORE_SHADER,'Baseline native/shader changed')
    for lib in (library,BEFORE_LIBRARY):need('ma_probe_' not in subprocess.check_output(['nm','-gU',str(lib)],text=True) and b'MA_PROBE_' not in lib.read_bytes(),'Diagnostic native image')
    need(digest(Path(__file__).with_name('qualification_gate.py'))==GATE,'Qualification gate changed');need(digest(build/'qualification/checks.json')==a.qualification_sha256,'Candidate qualification changed')
    qualification=qualification_check(build/'qualification',ROOT,a.commit,a.library_sha256,a.metallib_sha256,utc())
    need(digest(BEFORE_BUILD/'qualification/checks.json')==BEFORE_QUAL,'Baseline qualification changed');bq=read(BEFORE_BUILD/'qualification/checks.json');need(bq['passed'] and bq['source_commit']==BEFORE_BUILD_COMMIT and len(bq['checks'])==8 and all(x['exit_code']==0 and x['tests_failed']==x['tests_errors']==0 for x in bq['checks']),'Baseline qualification incomplete')
    fixtures=[]
    for tier,(_,ih,rh,n) in INPUTS.items():
        path,ref=paths(tier);need(digest(path)==ih and digest(ref)==rh,'Canonical fixture/oracle changed');fixtures.append({'tier':tier,'input':str(path),'input_sha256':ih,'reference':str(ref),'reference_sha256':rh})
    out.mkdir();(out/'logs').mkdir()
    for name in SCRIPTS:shutil.copyfile(Path(__file__).with_name(name),out/name)
    shutil.copytree(build/'qualification',out/'qualification');shutil.copytree(BEFORE_BUILD/'qualification',out/'baseline-qualification')
    for name,obj in (('source-start.json',source),('baseline-source-start.json',baseline),('baseline-source-equality.json',equality)):(out/name).write_text(json.dumps(obj,indent=2)+'\n')
    env=dict(os.environ,PYTHONPATH=str(ROOT/'python'),MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20')
    commands=[{'query':'q4','tier':tier,'argv':[str(PYTHON),'-B',str(out/'q4_worker.py'),'--root',str(ROOT),'--commit',a.commit,'--library',str(library),'--library-sha256',a.library_sha256,'--tier',tier,'--out',str(out/f'q4-{tier}.json')]} for tier in INPUTS]
    report={'started_at_utc':utc(),'candidate_commit':a.commit,'baseline_commit':BEFORE,'baseline_qualified_commit':BEFORE_BUILD_COMMIT,'root':str(ROOT),'baseline_root':str(BEFORE_ROOT),'library':str(library),'library_sha256':a.library_sha256,'metallib_sha256':a.metallib_sha256,'baseline_library':str(BEFORE_LIBRARY),'baseline_library_sha256':BEFORE_NATIVE,'baseline_metallib_sha256':BEFORE_SHADER,'qualification_checks_sha256':a.qualification_sha256,'qualification':qualification,'baseline_qualification_checks_sha256':BEFORE_QUAL,'tools':{n:digest(out/n) for n in SCRIPTS},'source_snapshot_sha256':digest(out/'source-start.json'),'baseline_source_snapshot_sha256':digest(out/'baseline-source-start.json'),'baseline_source_equality_sha256':digest(out/'baseline-source-equality.json'),'fixtures':fixtures,'cycles':CYCLES,'seed':SEED,'expected_cases':2,'expected_rounds':32,'expected_validations':136,'case_plan':commands,'timing_policy':'Same unchanged public_call, arrow_call, duck_sql, record, SuiteOracle and Williams schedule helpers. Each Metal arm uses the public pandas API and an independent context. No timing wrappers.','environment':{k:env[k] for k in ('PYTHONPATH','MA_MEMORY_LIMIT','POLARS_MAX_THREADS')},'worker_environment':{k:env[k] for k in ('PATH','HOME','TMPDIR','LANG','LC_ALL','LC_CTYPE','PYTHONPATH','MA_MEMORY_LIMIT','POLARS_MAX_THREADS') if k in env},'inherited_environment_keys':sorted(os.environ),'host':{'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),'cpu_cores':int(subprocess.check_output(['sysctl','-n','hw.ncpu'])),'gpu_cores':64,'memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'])),'macos':subprocess.check_output(['sw_vers','-productVersion'],text=True).strip()},'start_load':host(),'cases':[]}
    def save():
        p=out/'run.partial.json';p.write_text(json.dumps(report,indent=2)+'\n');p.replace(out/'run.json')
    save()
    for case in commands:
        item={**case,'started_at_utc':utc()};report['cases'].append(item);save();label='q4-'+case['tier'];log=out/'logs'/f'{label}.log';start=time.monotonic();print('START '+label,flush=True)
        with log.open('w') as f:child=subprocess.run(case['argv'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        item.update(exit_code=child.returncode,completed_at_utc=utc(),elapsed_seconds=time.monotonic()-start,log=str(log.relative_to(out)),log_sha256=digest(log))
        if child.returncode:report['failure']=item;save();print(log.read_text()[-5000:],flush=True);raise SystemExit(child.returncode)
        raw=read(out/f'{label}.json');item.update(result=label+'.json',result_sha256=digest(out/f'{label}.json'),median_ms=raw['median_ms']);save();print('DONE '+label+' '+json.dumps(raw['median_ms']),flush=True)
    after=source_snapshot(ROOT,a.commit);after_baseline=source_snapshot(BEFORE_ROOT,BEFORE);need(after==source and after_baseline==baseline,'Source changed during comparison')
    for name in SCRIPTS:need(digest(Path(__file__).with_name(name))==report['tools'][name],'External tool changed')
    need(digest(library)==a.library_sha256 and digest(shader)==a.metallib_sha256 and digest(BEFORE_LIBRARY)==BEFORE_NATIVE and digest(BEFORE_LIBRARY.parent/'kernels/metal_arrow.metallib')==BEFORE_SHADER,'Native/shader changed')
    for name,obj in (('source-end.json',after),('baseline-source-end.json',after_baseline)):(out/name).write_text(json.dumps(obj,indent=2)+'\n')
    report.update(source_end_sha256=digest(out/'source-end.json'),baseline_source_end_sha256=digest(out/'baseline-source-end.json'),end_load=host(),completed_at_utc=utc());save()
if __name__=='__main__':main()
