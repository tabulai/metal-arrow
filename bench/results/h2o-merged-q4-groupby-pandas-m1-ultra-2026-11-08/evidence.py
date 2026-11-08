"""Standard-library provenance helpers for the unchanged H2O group-by replay."""
from datetime import datetime, timezone
import hashlib,json,os,subprocess
from pathlib import Path

ROOT=Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
TOOLS=ROOT.parent/'h2o-merged-q4-groupby-tools-2026-11-08'
BUILD=ROOT.parent/'h2o-q4-final-native-2026-11-08'
PYTHON=ROOT.parent/'h2o-import-venv/bin/python'
LIBRARY=BUILD/'build-metal/libmetalarrow.dylib'
SOURCE='7021e1fc45a7b486a63607ccf591273e83dd8e9f'
QUALIFIED_SOURCE='b63bddbe0f9d8051184801a98fb2dd49804af0a8'
NATIVE='f7ae2b7251d4715e13ab2986da4eb778609897ed55104720f17666edb32a3f26'
SHADER='a81962de7e14510e62905467d735f153e15b720f9e6339e90ddfa3a4fdf7a0ba'
QUAL='e07fa750a123252a1a02e08dc585121e1a8d6320a3a403b68a4ceea89ceb83e4'
GATE='9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a'
BASE='540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89'
BASE_NATIVE='d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0'
PRIOR_NAME='h2o-merged-groupby-pandas-m1-ultra-2026-11-08'
PRIOR=ROOT/'bench/results'/PRIOR_NAME
PRIOR_RUN='dfc7edf2c9b2175a6815705ec564990c607069b45371fd0dd742d4760b336fd9'
NAME='h2o-merged-q4-groupby-pandas-m1-ultra-2026-11-08'
PREFLIGHT=ROOT.parent/'h2o-merged-q4-groupby-preflight-2026-11-08.json'
PREFLIGHT_SHA='202d0374ba8f43bea79cdd6c123e8fce5cddc2262bc57cefbc37ed692f344724'
PATHS=('CMakeLists.txt','CMakePresets.json','cmake','include','src','python','tests','bench','third_party')
VERSIONS={'python':'3.14.2','pandas':'3.0.5','numpy':'2.3.5','duckdb':'2.0.0','pyarrow':'23.0.0','polars':'1.40.0'}
CASES=tuple((f'q{i}',t) for t in ('10m','100m') for i in range(1,11))


def need(value,message):
    if not value:raise ValueError(message)


def utc():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args]).decode().strip()
def source_snapshot(root,commit):
    need(git(root,'rev-parse','HEAD')==commit,'Wrong checkout HEAD')
    status=git(root,'status','--porcelain','--untracked-files=all','--',*PATHS,':(exclude)bench/results')
    need(not status,'Protected source tree is dirty: '+status)
    files={};combined=hashlib.sha256()
    for entry in git(root,'ls-tree','-r',commit,'--',*PATHS).splitlines():
        meta,name=entry.split('\t',1);mode,kind,blob=meta.split()
        if name.startswith('bench/results/'):continue
        need(kind=='blob','Non-blob protected source '+name)
        expected=hashlib.sha256(subprocess.check_output(['git','-C',str(root),'show',commit+':'+name])).hexdigest()
        need(digest(root/name)==expected,'Source differs from immutable blob: '+name)
        files[name]={'mode':mode,'blob':blob,'sha256':expected}
    for name,v in sorted(files.items()):combined.update(name.encode()+b'\0'+bytes.fromhex(v['sha256']))
    return {'source_commit':commit,'source_status':status,'source_file_count':len(files),'source_sha256':combined.hexdigest(),'files':files}
def package(snapshot,root):
    files={k:v for k,v in snapshot['files'].items() if k.startswith('python/metal_arrow/') and k.endswith('.py')};h=hashlib.sha256()
    for k,v in sorted(files.items()):h.update(k.encode()+b'\0'+bytes.fromhex(v['sha256']))
    return {'checkout':str(root),'commit':snapshot['source_commit'],'python_files':len(files),'python_sha256':h.hexdigest(),'source_status':''}
def plan(prior,out,library):
    need([(x['query'],x['tier']) for x in prior['cases']]==list(CASES),'Prior case inventory differs')
    result=[]
    for case in prior['cases']:
        argv=list(case['argv']);need(argv[:3]==[str(PYTHON),'-B','-m'],'Wrong original interpreter command')
        for flag,value in (('--library',str(library)),('--out',str(out/f"{case['query']}-{case['tier']}.json"))):
            need(argv.count(flag)==1,'Ambiguous original flag '+flag);argv[argv.index(flag)+1]=value
        result.append({'query':case['query'],'tier':case['tier'],'argv':argv})
    return result


def protected_equality():
    def inventory(commit):
        result={}
        for row in git(ROOT,'ls-tree','-r',commit,'--',*PATHS).splitlines():
            meta,name=row.split('\t',1);mode,kind,blob=meta.split()
            if name.startswith('bench/results/'):continue
            need(kind=='blob','Unexpected protected source entry')
            result[name]={'mode':mode,'kind':kind,'blob':blob}
        return result
    qualified,measured=inventory(QUALIFIED_SOURCE),inventory(SOURCE)
    need(qualified and qualified==measured,'Qualified and merged protected sources differ')
    return {'qualified_commit':QUALIFIED_SOURCE,'measured_commit':SOURCE,'protected_paths':list(PATHS),
            'excluded_prefixes':['bench/results/'],'file_count':len(measured),'files':measured}
def immutable_receipt(path):
    path=Path(path).resolve(strict=True);relative=str(path.relative_to(ROOT))
    blob=subprocess.check_output(['git','-C',str(ROOT),'show',SOURCE+':'+relative])
    need(digest(path)==hashlib.sha256(blob).hexdigest(),'Receipt differs from immutable merged source: '+relative)
    return json.loads(blob)
def package_versions():
    code='import json,platform,pandas,numpy,duckdb,pyarrow,polars; print(json.dumps(dict(python=platform.python_version(),pandas=pandas.__version__,numpy=numpy.__version__,duckdb=duckdb.__version__,pyarrow=pyarrow.__version__,polars=polars.__version__)))'
    result=json.loads(subprocess.check_output([str(PYTHON),'-B','-c',code],text=True,
        env=dict(os.environ,POLARS_MAX_THREADS='20')))
    need(result==VERSIONS,'Pinned interpreter/package versions differ: '+repr(result))
    return result
