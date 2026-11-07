"""Fresh merged-source Metal qualification; no benchmark timing."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
BUILD = ROOT.parent / 'h2o-j5-allocation-merged-native'
QUAL = BUILD / 'qualification'
PYTHON = ROOT.parent / 'h2o-import-venv/bin/python'
SOURCE = '013f32478a5f002c0b9b259798a3b7d4227543f3'
PRIOR = '2036ba24fccc1c998a20a1fb73322fccbc2e7c3e'
ARCHIVE = 'bench/results/h2o-j5-allocation-pandas-m1-ultra-2026-11-07/qualification'
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'include', 'src', 'python', 'tests', 'bench')

def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def run(label, argv, env=None):
    print('START', label, datetime.now(timezone.utc).isoformat(), flush=True)
    with (QUAL / (label + '.log')).open('w') as log:
        result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print('DONE', label, result.returncode, flush=True)
    if result.returncode:
        print((QUAL / (label + '.log')).read_text()[-6000:], flush=True)
        raise SystemExit(result.returncode)

def manifest(commit):
    names = git('ls-tree', '-r', '--name-only', commit, '--', *SOURCE_PATHS).decode().splitlines()
    files = {name: hashlib.sha256(git('show', f'{commit}:{name}')).hexdigest()
             for name in names if not name.startswith('bench/results/')}
    combined = hashlib.sha256()
    for name, digest in sorted(files.items()):
        combined.update(name.encode() + b'\0' + bytes.fromhex(digest))
    return files, combined.hexdigest()

assert git('rev-parse', 'HEAD').decode().strip() == SOURCE
assert not git('status', '--porcelain', '--untracked-files=all', '--', '.', ':(exclude)bench/results').strip()
old, old_sha = manifest(PRIOR)
new, new_sha = manifest(SOURCE)
assert old == new and old_sha == new_sha
assert not git('diff', PRIOR, SOURCE, '--', 'third_party').strip()
for name in git('ls-tree', '-r', '--name-only', SOURCE, '--', ARCHIVE).decode().splitlines():
    assert (ROOT / name).read_bytes() == git('show', f'{SOURCE}:{name}')

run('configure', ['cmake', '-S', str(ROOT), '-B', str(BUILD), '-DMA_ENABLE_METAL=ON', '-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
run('build', ['cmake', '--build', str(BUILD), '-j', '8'])
library = BUILD / 'libmetalarrow.dylib'
shader = BUILD / 'kernels/metal_arrow.metallib'
assert sha(shader) == 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
identity = {'source_commit': SOURCE, 'MA_ENABLE_METAL': 'ON', 'CMAKE_BUILD_TYPE': 'RelWithDebInfo',
            'library_sha256': sha(library), 'metallib_sha256': sha(shader),
            'native_source_tree': git('rev-parse', 'HEAD:src').decode().strip(),
            'header_source_tree': git('rev-parse', 'HEAD:include').decode().strip()}
(QUAL / 'build-source.json').write_text(json.dumps(identity, indent=2) + '\n')
print('BUILD_IDENTITY', json.dumps(identity), flush=True)

env = dict(os.environ, PYTHONPATH=str(ROOT / 'python') + ':' + str(ROOT / 'tests/s1'),
           MA_LIBRARY=str(library), MA_S1_LIBRARY=str(library), MA_S1_ARROW_STORAGE='metal',
           MA_S1_POISON='1', MA_MEMORY_LIMIT='51539607552', POLARS_MAX_THREADS='20', MTL_DEBUG_LAYER='1')
env.pop('PYTHONOPTIMIZE', None)
run('ctest', ['ctest', '--test-dir', str(BUILD), '--output-on-failure'], env)
assert '100% tests passed, 0 tests failed out of 43' in (QUAL / 'ctest.log').read_text()

code = '''import os, unittest
from pathlib import Path
import metal_arrow as ma
ctx = ma.get_context()
assert ctx.metal
assert Path(ctx.lib._name).resolve() == Path(os.environ['MA_LIBRARY']).resolve()
assert hasattr(ctx.lib, 'ma_chunked_inner_gather_i32_writable')
assert not hasattr(ctx.lib, 'ma_probe_set_residency')
print('Positive Metal context and writable', ctx.lib._name, flush=True)
suite = unittest.defaultTestLoader.discover('tests/s1')
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
'''
run('python-s1-metal', [str(PYTHON), '-B', '-c', code], env)
s1 = (QUAL / 'python-s1-metal.log').read_text()
assert 'Ran 333 tests' in s1 and 'OK (skipped=2)' in s1
run('contracts', [str(PYTHON), '-B', '-m', 'bench.h2o_join_contract', '--out', str(BUILD / 'metal-contract.json')], env)
assert sha(BUILD / 'metal-contract.json') == 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac'

inheritance = {'qualified_source_commit': PRIOR, 'measured_source_commit': SOURCE,
    'archive_commit': SOURCE, 'archive_path': ARCHIVE, 'source_paths': list(SOURCE_PATHS),
    'source_file_count': len(new), 'source_sha256': new_sha, 'source_bytes_equal': True,
    'fresh_checks': ['Metal CTest', 'Python S1 Metal'],
    'inherited_checks': ['CPU CTest', 'Python S1 CPU', 'pandas Metal', 'Polars Metal', 'previous native library compatibility'],
    'policy': 'Fresh Metal build, CTest and S1; prior CPU and integration checks retained only for byte-identical implementation sources'}
(QUAL / 'inheritance.json').write_text(json.dumps(inheritance, indent=2) + '\n')
assert manifest(SOURCE) == (new, new_sha)
assert git('rev-parse', 'HEAD').decode().strip() == SOURCE
assert sha(library) == identity['library_sha256'] and sha(shader) == identity['metallib_sha256']
print('QUALIFICATION_PASSED', json.dumps(inheritance), flush=True)
