"""Fresh read-only fixture/oracle/native preflight for the merged702 all-query rerun."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from evidence import *

def collect_files():
    prior=immutable_receipt(PRIOR/'run.json');need(digest(PRIOR/'run.json')==PRIOR_RUN,'Pinned preceding all-query run changed');need([(r['query'],r['tier']) for r in prior['cases']]==list(CASES),'Preceding case inventory differs');files={};cases=[]
    def add(path,sha,role):
        path=Path(path).resolve(strict=True);key=str(path)
        if key not in files:files[key]={'path':key,'expected_sha256':sha,'roles':[]}
        need(files[key]['expected_sha256']==sha,'Conflicting expected digest for '+key)
        if role not in files[key]['roles']:files[key]['roles'].append(role)
    for item in prior['cases']:
        raw=immutable_receipt(PRIOR/item['result']);need(digest(PRIOR/item['result'])==item['result_sha256'],'Prior raw receipt changed');query,tier=item['query'],item['tier'];need(raw['query']==query and raw['tier']==tier,'Prior raw case label differs');add(raw['input'],raw['input_sha256'],'canonical_input');argv=item['argv'];case={'query':query,'tier':tier,'prior_result':item['result'],'prior_result_sha256':item['result_sha256'],'input':str(Path(raw['input']).resolve()),'input_sha256':raw['input_sha256'],'input_rows':raw['input_rows'],'output_rows':raw['output_rows'],'original_argv':argv}
        ref=Path(raw['polars_reference']);ref=ref if ref.is_absolute() else PRIOR/ref
        if query=='q10':
            manifest=ref/'manifest.json';need(digest(manifest)==raw['reference_sha256'],'Q10 manifest digest differs');description=read(manifest);need(description['input_sha256']==raw['input_sha256'] and description['input_rows']==raw['input_rows'] and description['rows']==raw['output_rows'],'Q10 oracle dimension binding differs');add(manifest,raw['reference_sha256'],'q10_manifest')
            for row in description['shards']:
                part=(ref/row['file']).resolve(strict=True);need(part.is_relative_to(ref.resolve()),'Q10 shard path escapes directory');add(part,row['sha256'],'q10_shard')
            for name,sha in description['dictionaries'].items():add(ref/(name+'.arrow'),sha,'q10_dictionary')
            case.update(reference=str(ref.resolve()),reference_sha256=raw['reference_sha256'],reference_role='partitioned_q10',q10_manifest=description)
        else:
            role='prior_generated_reference' if query in ('q6','q9') else 'ordinary_reference';add(ref,raw['reference_sha256'],role);case.update(reference=str(ref.resolve()),reference_sha256=raw['reference_sha256'],reference_role=role)
        if '--baseline-library' in argv:add(Path(argv[argv.index('--baseline-library')+1]),BASE_NATIVE,'baseline_library')
        cases.append(case)
    add(LIBRARY,NATIVE,'selected_native_library');add(LIBRARY.parent/'kernels/metal_arrow.metallib',SHADER,'selected_metallib');add(BUILD/'qualification/checks.json',QUAL,'reused_qualification')
    need(len(files)==64,'Unexpected unique preflight inventory: '+str(len(files)));return prior,cases,list(files.values())

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=PREFLIGHT);a=p.parse_args()
    if sys.flags.optimize:p.error('Assertions must remain enabled')
    need(os.environ.get('PYTHONOPTIMIZE') in (None,'','0'),'Python optimization environment active');out=a.out.resolve();need(not out.exists(),'Fresh preflight receipt required');started=utc();t=time.monotonic();versions=package_versions();need(git(ROOT,'rev-parse','HEAD')==git(ROOT,'rev-parse','origin/main')==SOURCE,'Wrong merged-main anchor');equality=protected_equality();prior,cases,files=collect_files()
    first=prior['cases'][0]['argv'];baseline_root=Path(first[first.index('--baseline-checkout')+1]);baseline_library=Path(first[first.index('--baseline-library')+1]);need(git(baseline_root,'rev-parse','HEAD')==BASE,'Historical control checkout differs');need(not git(baseline_root,'status','--porcelain','--untracked-files=all','--',*PATHS,':(exclude)bench/results'),'Historical protected source is dirty')
    for i,row in enumerate(files,1):
        path=Path(row['path']);before=path.stat();actual=digest(path);after=path.stat();need((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino),'Input changed while hashing: '+str(path));need(actual==row['expected_sha256'],'Input/native digest differs: '+str(path));row.update(actual_sha256=actual,size_bytes=after.st_size,mtime_ns=after.st_mtime_ns,inode=after.st_ino);print(f"HASH {i}/{len(files)} {','.join(row['roles'])} {path.name}",flush=True)
    counts={role:sum(role in row['roles'] for row in files) for role in sorted({role for row in files for role in row['roles']})}
    result={'preflight_passed':True,'started_at_utc':started,'completed_at_utc':utc(),'elapsed_seconds':time.monotonic()-t,'candidate_commit':SOURCE,'qualified_commit':QUALIFIED_SOURCE,'build_reused':True,'prior_measured_commit':prior['measured_commit'],'prior_run':str(PRIOR/'run.json'),'prior_run_sha256':PRIOR_RUN,'script_sha256':digest(Path(__file__)),'package_versions':versions,'source_equality':equality,'method':'Sequential full byte SHA-256 for each unique canonical input, oracle component and selected/historical native artifact; expected identities come from immutable merged702 prior receipts. Q6/Q9 prior references are availability/provenance checks; workers regenerate their references in the new report. No query/native execution.','baseline':{'checkout':str(baseline_root.resolve()),'commit':BASE,'library':str(baseline_library.resolve()),'library_sha256':BASE_NATIVE},'library_sha256':NATIVE,'metallib_sha256':SHADER,'qualification_checks_sha256':QUAL,'file_count':len(files),'total_bytes_hashed':sum(row['size_bytes'] for row in files),'role_counts':counts,'files':files,'cases':cases,'expected_full_outputs':628,'expected_reported_engine_outputs':492,'expected_historical_control_outputs':136,'expected_reported_timed_outputs':432,'expected_reported_warmups':60,'expected_rounds':144,'timing_review':'Exact unchanged worker argv except selected library and output paths. DuckDB registration stays outside group-by call timing. All Metal imports and output materialization remain inside; full validation outside.'}
    with out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'passed':True,'receipt':str(out),'sha256':digest(out),'file_count':len(files),'bytes_hashed':result['total_bytes_hashed']}),flush=True)
if __name__=='__main__':main()
