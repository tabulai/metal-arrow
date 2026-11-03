from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import subprocess
import sys
import time

STAGE=Path('/tmp/metal-arrow-s1-arrow.LkyiN5')
OLD=Path('/tmp/metal-arrow-s0.V5idzo')
ROOT=STAGE/'metal-arrow'
LOGS=STAGE/'logs'
LOGS.mkdir(exist_ok=True)
ENV=dict(os.environ)
ENV.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',MA_S1_ARROW_STORAGE='cpu',
 MA_S0_NATIVE_DIR=str(ROOT/'.build/s1-arrow-metal/python'),
 MA_S1_LIBRARY=str(ROOT/'.build/s1-arrow-metal/libmetalarrow.dylib'),
 MA_S0_GRAPH_SOURCE=str(OLD/'metal-graph'),
 MA_S0_GRAPH_PROVENANCE=str(OLD/'metal-arrow/.build/s0-graph/provenance.json'),
 MA_S0_GEOSPATIAL_SOURCE=str(OLD/'mlx-spatial'),
 MA_METAL_CPP_DIR=str(OLD/'metal-graph/third_party/metal-cpp'))
EXPECTED=json.loads((STAGE/'source-manifest.json').read_text())
report={'schema_version':1,'status':'fail','created_at':datetime.now(timezone.utc).isoformat(),
 'stage':'S1 Arrow C array/stream increment','remote_stage':str(STAGE),'source_manifest_sha256':EXPECTED['sha256'],
 'source_file_count':EXPECTED['file_count'],'commands':[],'failures':[],
 'environment':{'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),
 'variables':{name:ENV[name] for name in ('MA_S0_NATIVE_DIR','MA_S1_LIBRARY','MA_S1_ARROW_STORAGE','MA_S0_GRAPH_SOURCE','MA_S0_GRAPH_PROVENANCE','MA_S0_GEOSPATIAL_SOURCE','MA_METAL_CPP_DIR')},
 'packages':{name:metadata.version(name) for name in ('numpy','pandas','pyarrow','mlx','geopandas','shapely','nanobind')}},
 'limitations':['Remote ASan/UBSan was not rerun; root validated that configuration locally.',
 'This validates native Arrow C array/stream snapshots and owned shared Metal storage; no foreign Arrow borrowing, GPU kernels, downstream adapter or performance gain is claimed.',
 'macOS 15.0 is the compilation deployment target; execution here qualifies this actual macOS host only.']}

def identity():
 files={}
 for part in EXPECTED['parts']:
  path=ROOT/part
  for file in ([path] if path.is_file() else sorted(path.rglob('*'))):
   if file.is_file() and '__pycache__' not in file.parts and file.suffix!='.pyc':
    files[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
 return {'files':dict(sorted(files.items())), 'sha256':hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()}

def run(name,argv,timeout=300,overrides=None):
 entry={'name':name,'argv':argv,'cwd':str(ROOT),'started_at':datetime.now(timezone.utc).isoformat(),'log':'logs/'+name+'.log'}
 report['commands'].append(entry)
 entry['environment_overrides']=overrides or {}
 start=time.monotonic()
 print('RUN',name,flush=True)
 with (STAGE/entry['log']).open('w') as log:
  result=subprocess.run(argv,cwd=ROOT,env=dict(ENV, **(overrides or {})),stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
 entry.update(exit_status=result.returncode,elapsed_seconds=time.monotonic()-start,finished_at=datetime.now(timezone.utc).isoformat())
 print('DONE',name,'exit',result.returncode,flush=True)
 if result.returncode:
  print((STAGE/entry['log']).read_text()[-8000:],flush=True)
  raise RuntimeError(f'{name} exited {result.returncode}')

try:
 before=identity()
 report['source_before_sha256']=before['sha256']
 assert before['files']==EXPECTED['files'],'copied source differs from frozen local manifest'
 for name,argv in {'uname':['uname','-a'],'os':['sw_vers'],'hardware':['sysctl','hw.memsize','hw.model','machdep.cpu.brand_string'],'xcode':['xcodebuild','-version'],'compiler':['xcrun','clang++','--version'],'sdk':['xcrun','--show-sdk-version'],'cmake':['cmake','--version']}.items():
  result=subprocess.run(argv,text=True,capture_output=True,env=ENV)
  report['environment'][name]={'argv':argv,'exit_status':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
 common=['-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_OSX_ARCHITECTURES=arm64','-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0',f'-DMA_METAL_CPP_DIR={ENV["MA_METAL_CPP_DIR"]}']
 run('metal-configure',['cmake','-S','.','-B','.build/s1-arrow-metal','-DMA_ENABLE_METAL=ON','-DMA_S0_METAL_PROBE=ON',f'-DPython_EXECUTABLE={sys.executable}',*common])
 run('metal-build',['cmake','--build','.build/s1-arrow-metal','--parallel','4'])
 run('metal-ctest',['ctest','--test-dir','.build/s1-arrow-metal','--output-on-failure'])
 run('s1-python',[sys.executable,'-B','-m','unittest','discover','-s','tests/s1','-v'])
 run('s1-arrow-python-metal',[sys.executable,'-B','-m','unittest','discover','-s','tests/s1','-p','test_native_arrow.py','-v'],overrides={'MA_S1_ARROW_STORAGE':'metal'})
 run('graph-proof',[sys.executable,'-B','-c','from bench.s0.build_graph import verify_evidence; import os; e=verify_evidence(os.environ["MA_S0_GRAPH_PROVENANCE"],os.environ["MA_S0_GRAPH_SOURCE"]); print("verified", e["extension_sha256"])'])
 run('s0-regressions',[sys.executable,'-B','-m','unittest','discover','-s','tests/s0','-v'])
 run('cpu-configure',['cmake','-S','.','-B','.build/s1-arrow-cpu','-DMA_ENABLE_METAL=OFF','-DMA_S0_METAL_PROBE=OFF',*common])
 run('cpu-build',['cmake','--build','.build/s1-arrow-cpu','--parallel','4'])
 run('cpu-ctest',['ctest','--test-dir','.build/s1-arrow-cpu','--output-on-failure'])
 run('cpu-linkage',['otool','-L','.build/s1-arrow-cpu/libmetalarrow.dylib'])
 counts={}
 for name,wanted in [('metal-ctest',12),('cpu-ctest',10)]:
  content=(LOGS/(name+'.log')).read_text()
  assert f'100% tests passed, 0 tests failed out of {wanted}' in content, name
  counts[name]=wanted
 for name,wanted in [('s1-python',26),('s1-arrow-python-metal',21),('s0-regressions',89)]:
  content=(LOGS/(name+'.log')).read_text()
  match=re.search(r'Ran (\d+) tests in ([0-9.]+)s',content)
  assert match and int(match.group(1))==wanted and re.search(r'^OK$',content,re.M), name
  assert 'skipped' not in content.lower(), name
  counts[name]=wanted
 assert 'Metal.framework' not in (LOGS/'cpu-linkage.log').read_text(),'CPU core linked Metal'
 report.update(test_counts=counts,tests_passed_without_skips=True,cpu_core_links_metal=False,
   graph_build_proof_verified=True,
   built_binaries={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'.build').rglob('*')) if p.is_file() and p.suffix in ('.dylib','.so')})
 report['status']='pass'
except Exception as exc:
 report['failures'].append(f'{type(exc).__name__}: {exc}')
finally:
 after=identity()
 report['source_after_sha256']=after['sha256']
 report['source_identity_unchanged']=after['files']==EXPECTED['files']
 if not report['source_identity_unchanged']:
  report['status']='fail'
  report['source_differences']={key:{'expected':EXPECTED['files'].get(key),'actual':after['files'].get(key)} for key in sorted(set(EXPECTED['files'])|set(after['files'])) if EXPECTED['files'].get(key)!=after['files'].get(key)}
 report['finished_at']=datetime.now(timezone.utc).isoformat()
 (STAGE/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({'status':report['status'],'test_counts':report.get('test_counts'),'source_sha256':report['source_manifest_sha256'],'source_identity_unchanged':report['source_identity_unchanged'],'failures':report['failures']},indent=2),flush=True)
sys.exit(0 if report['status']=='pass' else 1)
