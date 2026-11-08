"""Portable, standard-library provenance and command planning for the M4 run."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

SOURCE = '2b931173d73b14ff437ff680ba8146436f4524f3'
BASE = '540fdc2bcd5f1fb0f7f5c2711a73eb98e721ca89'
PRIOR_NAME = 'h2o-merged-q4-groupby-pandas-m1-ultra-2026-11-08'
PRIOR_RUN = 'bf51cbdb7c82280b9354ca03974bc0b9902f318906409bf84c15a61c37e43fc5'
PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'include', 'src', 'python', 'tests', 'bench', 'third_party')
CASES = tuple((f'q{i}', tier) for tier in ('10m', '100m') for i in range(1, 11))
VERSIONS = {'python': '3.14.2', 'pandas': '3.0.5', 'numpy': '2.3.5', 'duckdb': '2.0.0', 'pyarrow': '23.0.0', 'polars': '1.40.0'}


def need(value, message):
    if not value:
        raise ValueError(message)


def utc(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def git(root, *args): return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
def write(path, obj): Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def immutable(root, relative, commit=SOURCE):
    data = subprocess.check_output(['git', '-C', str(root), 'show', commit + ':' + relative])
    need(hashlib.sha256(data).hexdigest() == digest(root / relative), 'Modified immutable receipt: ' + relative)
    return json.loads(data)


def source_snapshot(root, commit):
    need(git(root, 'rev-parse', 'HEAD') == commit, 'Wrong source HEAD')
    status = git(root, 'status', '--porcelain', '--untracked-files=all', '--', *PATHS, ':(exclude)bench/results')
    need(not status, 'Dirty protected source: ' + status)
    files = {}
    for row in git(root, 'ls-tree', '-r', commit, '--', *PATHS).splitlines():
        meta, name = row.split('\t', 1)
        mode, kind, blob = meta.split()
        if name.startswith('bench/results/'):
            continue
        need(kind == 'blob', 'Unexpected protected entry')
        expected = hashlib.sha256(subprocess.check_output(['git', '-C', str(root), 'show', commit + ':' + name])).hexdigest()
        need(digest(root / name) == expected, 'Source bytes differ: ' + name)
        files[name] = {'mode': mode, 'blob': blob, 'sha256': expected}
    combined = hashlib.sha256()
    for name, row in sorted(files.items()): combined.update(name.encode() + b'\0' + bytes.fromhex(row['sha256']))
    return {'source_commit': commit, 'source_status': status, 'source_file_count': len(files), 'source_sha256': combined.hexdigest(), 'files': files}


def package_versions(python, threads):
    code = 'import json,platform,pandas,numpy,duckdb,pyarrow,polars; print(json.dumps(dict(python=platform.python_version(),pandas=pandas.__version__,numpy=numpy.__version__,duckdb=duckdb.__version__,pyarrow=pyarrow.__version__,polars=polars.__version__)))'
    result = json.loads(subprocess.check_output([python, '-B', '-c', code], text=True, env=dict(os.environ, POLARS_MAX_THREADS=str(threads))))
    need(result == VERSIONS, 'Exact version check failed: ' + repr(result))
    return result


def plan(config, prior, out, shim):
    need([(c['query'], c['tier']) for c in prior['cases']] == list(CASES), 'Prior case inventory differs')
    data = Path(config['data_root'])
    commands = []
    for case in prior['cases']:
        argv = list(case['argv'])
        need(argv[1:3] == ['-B', '-m'], 'Expected unchanged module worker')
        module = argv[3]
        worker = argv[4:]
        def replace(flag, value):
            need(worker.count(flag) <= 1, 'Ambiguous prior flag: ' + flag)
            if flag in worker: worker[worker.index(flag) + 1] = str(value)
            else: worker.extend((flag, str(value)))
        query, tier = case['query'], case['tier']
        stem = 'G1_' + ('1e7' if tier == '10m' else '1e8') + '_1e2_0_0'
        replace('--library', config['library'])
        replace('--out', out / (query + '-' + tier + '.json'))
        replace('--input', data / (stem + '.feather'))
        if module == 'bench.h2o_suite_pandas':
            replace('--scratch', data)
            replace('--reference', data / (stem + '-' + query + '-polars' + ('' if query == 'q10' else '.feather')))
            replace('--baseline-checkout', config['baseline_root'])
            replace('--baseline-library', config['baseline_library'])
            replace('--baseline-sha256', config['baseline_library_sha256'])
        commands.append({'query': query, 'tier': tier, 'worker_module': module, 'worker_argv': worker,
            'argv': [config['python'], '-B', str(shim), '--root', config['source_root'], '--threads', str(config['threads']), '--module', module, '--', *worker]})
    return commands


def expected_inputs(root, data_root, prior):
    result = {}
    def add(path, sha):
        path = str(path)
        need(path not in result or result[path] == sha, 'Conflicting artifact identity')
        result[path] = sha
    for case in prior['cases']:
        raw = immutable(root, 'bench/results/' + PRIOR_NAME + '/' + case['result'])
        need(digest(root / 'bench/results' / PRIOR_NAME / case['result']) == case['result_sha256'], 'Prior case hash differs')
        stem = 'G1_' + ('1e7' if case['tier'] == '10m' else '1e8') + '_1e2_0_0'
        add(data_root / (stem + '.feather'), raw['input_sha256'])
        query = case['query']
        if query in ('q6', 'q9'): continue
        ref = data_root / (stem + '-' + query + '-polars' + ('' if query == 'q10' else '.feather'))
        if query != 'q10': add(ref, raw['reference_sha256']); continue
        manifest_name = 'q10-' + case['tier'] + '-oracle-manifest.json'
        manifest = immutable(root, 'bench/results/' + PRIOR_NAME + '/' + manifest_name)
        need(digest(root / 'bench/results' / PRIOR_NAME / manifest_name) == raw['reference_sha256'], 'Prior Q10 manifest differs')
        add(ref / 'manifest.json', raw['reference_sha256'])
        for shard in manifest['shards']: add(ref / shard['file'], shard['sha256'])
        for name, sha in manifest['dictionaries'].items(): add(ref / (name + '.arrow'), sha)
    need(len(result) == 56, 'Wrong staged artifact inventory')
    return result
