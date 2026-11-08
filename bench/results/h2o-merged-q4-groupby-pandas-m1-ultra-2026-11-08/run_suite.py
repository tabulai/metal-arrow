"""Serial merged702 group-by rerun using unchanged workers and the qualified b63 native image."""
import argparse,json,os,plistlib,shutil,subprocess,sys,time
from pathlib import Path
from evidence import *
from qualification_gate import qualification_check

SCRIPTS=('run_suite.py','evidence.py','qualification_gate.py','preflight.py')
FORBIDDEN=('PYTHONOPTIMIZE','MTL_DEBUG_LAYER','MTL_SHADER_VALIDATION','MA_POISON_FREED','MA_S1_POISON','MA_TEST_POISON_UNWRITTEN')


def host_load():
    raw=subprocess.check_output(['ioreg','-r','-c','IOAccelerator','-a'])
    return {'at_utc':utc(),'load_average':os.getloadavg(),'gpu_utilization':[{k:v for k,v in x.get('PerformanceStatistics',{}).items() if 'Utilization' in k} for x in plistlib.loads(raw)],
            'swap':subprocess.check_output(['sysctl','vm.swapusage'],text=True).strip()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:parser.error('Run without -O/-OO')
    parser.add_argument('--out',type=Path,default=ROOT/'bench/results'/NAME)
    args=parser.parse_args();out=args.out.resolve()
    need(PREFLIGHT_SHA is not None,'Independent fixture preflight must be frozen')
    need(not out.exists(),'Fresh output directory required')
    for k,v in os.environ.items():
        if k in FORBIDDEN or k.startswith('MA_PROBE_'):need(v in ('','0'),'Instrumentation environment active: '+k)
    need(git(ROOT,'rev-parse','HEAD')==git(ROOT,'rev-parse','origin/main')==SOURCE,'Wrong current main source')
    need(not git(ROOT,'status','--porcelain','--untracked-files=all','--','.',':(exclude)bench/results'),'Commit source changes before timing')
    before=source_snapshot(ROOT,SOURCE);equality_start=protected_equality();versions=package_versions()
    need(digest(LIBRARY)==NATIVE and digest(LIBRARY.parent/'kernels/metal_arrow.metallib')==SHADER,'Reused qualified image/shader differ')
    symbols=subprocess.check_output(['nm','-gU',str(LIBRARY)],text=True)
    need('ma_probe_' not in symbols and b'MA_PROBE_' not in LIBRARY.read_bytes(),'Diagnostic native image')
    need(digest(BUILD/'qualification/checks.json')==QUAL and digest(Path(__file__).with_name('qualification_gate.py'))==GATE,'Qualification pins differ')
    qualification=qualification_check(BUILD/'qualification',ROOT,QUALIFIED_SOURCE,NATIVE,SHADER,utc())
    need(digest(PRIOR/'run.json')==PRIOR_RUN,'Historical run changed')
    prior=immutable_receipt(PRIOR/'run.json')
    need(digest(PREFLIGHT)==PREFLIGHT_SHA,'Independent fixture preflight differs')
    preflight=read(PREFLIGHT);need(preflight['preflight_passed'] is True and preflight['candidate_commit']==SOURCE and preflight['qualified_commit']==QUALIFIED_SOURCE and preflight['source_equality']==equality_start and preflight['package_versions']==versions,'Fresh preflight identity differs');need(preflight['script_sha256']==digest(Path(__file__).with_name('preflight.py')),'Preflight script changed')
    for row in preflight['files']:
        stat=Path(row['path']).stat();need((stat.st_size,stat.st_mtime_ns,stat.st_ino)==(row['size_bytes'],row['mtime_ns'],row['inode']),'Preflight artifact changed after hashing: '+row['path'])
    commands=plan(prior,out,LIBRARY)
    baseline=Path(commands[0]['argv'][commands[0]['argv'].index('--baseline-checkout')+1]);baseline_lib=Path(commands[0]['argv'][commands[0]['argv'].index('--baseline-library')+1])
    before_baseline=source_snapshot(baseline,BASE);need(digest(baseline_lib)==BASE_NATIVE,'Historical image differs')
    for c in prior['cases']:
        need(digest(PRIOR/c['result'])==c['result_sha256'],'Prior case receipt differs');immutable_receipt(PRIOR/c['result'])
        worker=c['argv'][c['argv'].index('-m')+1].replace('.','/')+'.py'
        need(before['files'][worker]['sha256']==read(PRIOR/c['result'])['harness_sha256'],'Committed worker changed since prior run')
    out.mkdir();(out/'logs').mkdir();(out/'prior-evidence').mkdir()
    for name in SCRIPTS:shutil.copyfile(Path(__file__).with_name(name),out/name)
    shutil.copytree(BUILD/'qualification',out/'qualification');shutil.copyfile(PREFLIGHT,out/'input-preflight.json')
    shutil.copyfile(PRIOR/'run.json',out/'prior-evidence/run.json')
    for c in prior['cases']:shutil.copyfile(PRIOR/c['result'],out/'prior-evidence'/c['result'])
    for name,value in [('source-start.json',before),('baseline-source-start.json',before_baseline),('source-equality-start.json',equality_start)]:
        (out/name).write_text(json.dumps(value,indent=2)+'\n')
    env=dict(os.environ,PYTHONPATH=str(ROOT/'python'),MA_MEMORY_LIMIT='51539607552',POLARS_MAX_THREADS='20')
    report={'started_at_utc':utc(),'measured_commit':SOURCE,'qualified_commit':QUALIFIED_SOURCE,'build_reused':True,'qualification_reuse_reason':'Exact protected Git modes/blob IDs are identical between qualified b63 and merged702; qualification and images are reused, not newly built at702.','remote_main':SOURCE,'source_status':'',
            'library':str(LIBRARY),'library_sha256':NATIVE,'metallib_sha256':SHADER,
            'build':{'MA_ENABLE_METAL':'ON','CMAKE_BUILD_TYPE':'RelWithDebInfo'},'qualification':qualification,
            'qualification_checks_sha256':QUAL,'input_preflight_sha256':PREFLIGHT_SHA,'preflight_script_sha256':preflight['script_sha256'],'package_versions':versions,'source_equality_start_sha256':digest(out/'source-equality-start.json'),
            'tools':{n:digest(out/n) for n in SCRIPTS},'source_snapshot_sha256':digest(out/'source-start.json'),
            'baseline_source_snapshot_sha256':digest(out/'baseline-source-start.json'),
            'baseline_commit':BASE,'baseline_library':str(baseline_lib),'baseline_library_sha256':BASE_NATIVE,
            'prior_run_sha256':PRIOR_RUN,'case_plan':commands,'expected_cases':20,'expected_reported_outputs':492,
            'expected_historical_outputs':136,'expected_total_outputs':628,'expected_timed_rounds':144,
            'timing_policy':'Unchanged workers; DuckDB registration and shared setup outside timers; per-call Metal/PyArrow conversion and pandas materialization inside',
            'environment':{k:env[k] for k in ('PYTHONPATH','MA_MEMORY_LIMIT','POLARS_MAX_THREADS')},
            'worker_environment':{k:env[k] for k in ('PATH','HOME','TMPDIR','LANG','LC_ALL','LC_CTYPE','PYTHONPATH','MA_MEMORY_LIMIT','POLARS_MAX_THREADS') if k in env},'inherited_environment_keys':sorted(os.environ),'diagnostic_environment_absent':True,'production_image_uninstrumented':True,
            'host':{'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                    'cpu_cores':int(subprocess.check_output(['sysctl','-n','hw.ncpu'])),'gpu_cores':64,
                    'memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'])),
                    'macos':subprocess.check_output(['sw_vers','-productVersion'],text=True).strip()},
            'start_load':host_load(),'cases':[]}
    def save():
        path=out/'run.partial';path.write_text(json.dumps(report,indent=2)+'\n');path.replace(out/'run.json')
    save()
    for c in commands:
        item={**c,'started_at_utc':utc()};report['cases'].append(item);save();label=c['query']+'-'+c['tier']
        print('START '+label,flush=True);log=out/'logs'/f'{label}.log';t=time.monotonic()
        with log.open('w') as f:child=subprocess.run(c['argv'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        item.update(exit_code=child.returncode,completed_at_utc=utc(),elapsed_seconds=time.monotonic()-t,log=str(log.relative_to(out)),log_sha256=digest(log))
        if child.returncode:
            report['failure']=item;save();print(log.read_text()[-6000:],flush=True);raise SystemExit(child.returncode)
        result=out/f'{label}.json';raw=read(result)
        item.update(result=result.name,result_sha256=digest(result),median_ms=raw['median_ms'])
        if c['query'] in ('q6','q9'):
            ref=out/raw['polars_reference'];need(digest(ref)==raw['reference_sha256'],'Generated oracle changed');item['generated_oracle']={'file':ref.name,'sha256':digest(ref)}
        save();print(f"DONE {label} {raw['median_ms']}",flush=True)
    after=source_snapshot(ROOT,SOURCE);after_baseline=source_snapshot(baseline,BASE);equality_end=protected_equality();need(equality_end==equality_start,'Qualified/merged source equality changed')
    need(after==before and after_baseline==before_baseline,'Source changed during suite')
    for name in SCRIPTS:need(digest(Path(__file__).with_name(name))==report['tools'][name],'External tool changed during suite')
    need(digest(LIBRARY)==NATIVE and digest(baseline_lib)==BASE_NATIVE and digest(LIBRARY.parent/'kernels/metal_arrow.metallib')==SHADER,'Native image changed during suite')
    for name,value in [('source-end.json',after),('baseline-source-end.json',after_baseline),('source-equality-end.json',equality_end)]:
        (out/name).write_text(json.dumps(value,indent=2)+'\n')
    report.update(source_equality_end_sha256=digest(out/'source-equality-end.json'),source_end_sha256=digest(out/'source-end.json'),baseline_source_end_sha256=digest(out/'baseline-source-end.json'),end_load=host_load(),completed_at_utc=utc());save()


if __name__=='__main__':main()
