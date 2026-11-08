"""Pins and standard-library evidence for the current-baseline Q4 comparison."""
import hashlib,json,subprocess
from datetime import datetime,timezone
from pathlib import Path
BASE=Path('/Users/tunguz/Programming/metal-arrow/.build')
ROOT=BASE/'h2o-main'
BEFORE_ROOT=BASE/'h2o-q4-variability-before'
BEFORE='c865a2beb6a2ecfc2cfd066379331bac29c68672'
CANDIDATE='b63bddbe0f9d8051184801a98fb2dd49804af0a8'
BEFORE_NATIVE='c1e8826152c5a5b9cc9ff3753939702a00b70fad629761db85b8511bbe3f53cf'
BEFORE_LIBRARY=BASE/'h2o-groupby-current-native-2026-11-08/build-metal/libmetalarrow.dylib'
BEFORE_BUILD=BASE/'h2o-groupby-current-native-2026-11-08'
BEFORE_BUILD_COMMIT='4bf3f08f3fcaaf9dc34525d9074a8a1b949c86b9'
BEFORE_QUAL='5ebf948fe5e474f1d607fcf7243605852c09c1ad563e7ffd1e947f414dada519'
BEFORE_SHADER='cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
PYTHON=BASE/'h2o-import-venv/bin/python'
GATE='9434e3c081df01a785392385464cac7b4b7db578292c378c612d2cf58539852a'
PATHS=('CMakeLists.txt','CMakePresets.json','cmake','include','src','python','tests','bench','third_party')
INPUTS={'10m':('1e7','ad0a5577fc1d5f44597732f7074e261724b7f962239c622f581a520a44f40d6f','087cdc51c2a585ec75db3e5835346c3888b06a7e721add26fd03462f8a5e2c00',10_000_000),'100m':('1e8','a8bf3248447b07767f81dff200839ec886bbefae940f4616e2cfe96419831f4d','34ce801ad77fe86c5896f84db61d70b7c9b60cf8a167e4f09deed490f9442af2',100_000_000)}
FROZEN_HELPERS={'bench/h2o_suite_pandas.py':'145a393affc5664d2697adf5301ac6aaf0352d24584502b89b04143304283047','bench/h2o_suite_oracle.py':'685a3a0cd66778076f89684146b64bdd4a1b5a9fb7029dce31ecd60f50b0aa84'}
FROZEN_HELPERS.update({'bench/h2o_q8_paired.py': '51beeeb4c94d7dbe536413e7df135e1452679fd0399456ec9de0118f5e677696', 'bench/h2o_q7_import_paired.py': '3198c48d395e64f9d89723c95a8f0ab2487608587aaac421ccdc4be15d505806', 'bench/h2o_run.py': '780453c88dd1084c497a15b98e51d1d8cf6364a99dd6c9c500161eb4a6ee4097'})
ARMS=('before','candidate','duckdb','pyarrow')
CYCLES=4
VERSIONS={'python':'3.14.2','pandas':'3.0.5','numpy':'2.3.5','duckdb':'2.0.0','pyarrow':'23.0.0'}
SEED=20261108

def need(v,message):
    if not v:raise ValueError(message)
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args]).decode().strip()
def source_snapshot(root,commit):
    need(git(root,'rev-parse','HEAD')==commit,'Wrong checkout HEAD')
    status=git(root,'status','--porcelain','--untracked-files=all','--',*PATHS,':(exclude)bench/results');need(not status,'Protected source is dirty: '+status)
    files={};combined=hashlib.sha256()
    for entry in git(root,'ls-tree','-r',commit,'--',*PATHS).splitlines():
        meta,name=entry.split('\t',1);mode,kind,blob=meta.split()
        if name.startswith('bench/results/'):continue
        need(kind=='blob','Non-blob protected source '+name)
        expected=hashlib.sha256(subprocess.check_output(['git','-C',str(root),'show',commit+':'+name])).hexdigest();need(digest(root/name)==expected,'Source differs from blob: '+name)
        files[name]={'mode':mode,'blob':blob,'sha256':expected}
    for name,v in sorted(files.items()):combined.update(name.encode()+b'\0'+bytes.fromhex(v['sha256']))
    return {'source_commit':commit,'source_status':status,'source_file_count':len(files),'source_sha256':combined.hexdigest(),'files':files}
def paths(tier):
    name,_,_,_=INPUTS[tier]
    return Path('/private/tmp/metal-arrow-h2o-data')/f'G1_{name}_1e2_0_0.feather',BASE/'h2o-cf9a585-replay/checks'/f'G1_{name}_1e2_0_0-q4-polars.feather'
def equal_source(root,left,right):
    def entries(commit):return {line.split('\t',1)[1]:line.split('\t',1)[0] for line in git(root,'ls-tree','-r',commit,'--',*PATHS).splitlines() if not line.split('\t',1)[1].startswith('bench/results/')}
    a,b=entries(left),entries(right);need(a==b,'Baseline differs from qualified source');return {'qualified_commit':left,'baseline_commit':right,'files':a,'file_count':len(a)}
