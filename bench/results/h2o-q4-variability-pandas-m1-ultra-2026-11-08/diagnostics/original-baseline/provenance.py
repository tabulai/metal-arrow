"""Standard-library provenance helpers for the unchanged H2O group-by replay."""
from datetime import datetime, timezone
import hashlib,json,subprocess
from pathlib import Path

ROOT=Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
TOOLS=ROOT.parent/'h2o-groupby-current-tools-2026-11-08'
BUILD=ROOT.parent/'h2o-groupby-current-native-2026-11-08'
PYTHON=ROOT.parent/'h2o-import-venv/bin/python'
LIBRARY=BUILD/'build-metal/libmetalarrow.dylib'
SOURCE='4bf3f08f3fcaaf9dc34525d9074a8a1b949c86b9'
NATIVE='c1e8826152c5a5b9cc9ff3753939702a00b70fad629761db85b8511bbe3f53cf'
SHADER='cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
QUAL='5ebf948fe5e474f1d607fcf7243605852c09c1ad563e7ffd1e947f414dada519'
GATE='9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a'
BASE='540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89'
BASE_NATIVE='d4db726ca820d0e9a974b95fdfd6bf49b2b5a34585eb708f346db672d8798ff0'
PRIOR_NAME='h2o-merged-m1-ultra-2026-11-07'
PRIOR=ROOT/'bench/results'/PRIOR_NAME
PRIOR_RUN='657d08fe0edb61bd1dbb4333095ef21c924fcecf6e7405592b3e12d9fbcb9c4e'
NAME='h2o-merged-groupby-pandas-m1-ultra-2026-11-08'
PREFLIGHT=ROOT.parent/'h2o-groupby-current-preflight-2026-11-08.json'
PREFLIGHT_SHA='a9cbff6b2938841184cdc03607a7373f565f9fb7e5af5529ec5392c835edb9bd'
PATHS=('CMakeLists.txt','CMakePresets.json','cmake','include','src','python','tests','bench','third_party')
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
