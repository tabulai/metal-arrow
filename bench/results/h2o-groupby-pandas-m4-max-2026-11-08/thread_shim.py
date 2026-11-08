"""Execute immutable H2O workers with only their CPU-thread configuration ported."""
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

MODULES = ('bench.h2o_suite_pandas', 'bench.h2o_q6_pandas', 'bench.h2o_q9_pandas')
SOURCE = '2b931173d73b14ff437ff680ba8146436f4524f3'


def require(value, message):
    if not value:
        raise ValueError(message)


def transformed(root, module, threads):
    require(module in MODULES and threads == 16, 'Only the reviewed16-thread M4 port is supported')
    relative = module.replace('.', '/') + '.py'
    path = root / relative
    original = path.read_bytes()
    immutable = subprocess.check_output(['git', '-C', str(root), 'show', SOURCE + ':' + relative])
    require(original == immutable, 'Worker differs from measured commit: ' + relative)
    text = original.decode()
    edits = {
        'bench.h2o_suite_pandas': [
            ('pa.set_cpu_count(20)', 'pa.set_cpu_count(16)'),
            ('config={"threads": "20"}', 'config={"threads": "16"}'),
            ('if threads != 20 or', 'if threads != 16 or'),
            ('Expected a 20-thread DuckDB pandas scan', 'Expected a 16-thread DuckDB pandas scan'),
        ],
        'bench.h2o_q6_pandas': [
            ('THREADS = 20', 'THREADS = 16'),
            ('Expected a 20-thread DuckDB pandas scan', 'Expected a 16-thread DuckDB pandas scan'),
        ],
        'bench.h2o_q9_pandas': [
            ('Expected 20-thread DuckDB query on the registered pandas frame',
             'Expected 16-thread DuckDB query on the registered pandas frame'),
        ],
    }[module]
    for old, new in edits:
        require(text.count(old) == 1, 'Expected exactly one thread-setting occurrence: ' + old)
        text = text.replace(old, new)
    executed = text.encode()
    compile(text, str(path), 'exec')
    record = {'module': module, 'source_path': str(path), 'relative_path': relative,
              'original_sha256': hashlib.sha256(original).hexdigest(),
              'executed_sha256': hashlib.sha256(executed).hexdigest(),
              'edits': [{'original': old, 'executed': new} for old, new in edits]}
    return original, executed, record


def archive(root, dest, threads=16):
    dest.mkdir(parents=True, exist_ok=False)
    records = []
    for module in MODULES:
        original, executed, record = transformed(root, module, threads)
        name = module.split('.')[-1]
        (dest / (name + '.original.py')).write_bytes(original)
        (dest / (name + '.executed.py')).write_bytes(executed)
        patch = ''.join(difflib.unified_diff(original.decode().splitlines(True),
                    executed.decode().splitlines(True), fromfile=name + '.original.py', tofile=name + '.executed.py'))
        (dest / (name + '.diff')).write_text(patch)
        record['diff_sha256'] = hashlib.sha256(patch.encode()).hexdigest()
        records.append(record)
    receipt = {'source_commit': SOURCE, 'threads': threads, 'files': records,
               'scope': 'Only CPU-thread settings and their diagnostic messages differ. Query functions, timing boundaries, schedules and validators are unchanged. Q6 THREADS also sets CPU quantile task partitioning; Q9 imports that constant.'}
    (dest / 'manifest.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def load(root, module, threads):
    _, executed, _ = transformed(root, module, threads)
    path = root / (module.replace('.', '/') + '.py')
    spec = importlib.util.spec_from_file_location(module, path)
    instance = importlib.util.module_from_spec(spec)
    sys.modules[module] = instance
    exec(compile(executed, str(path), 'exec'), instance.__dict__)
    return instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(16,), required=True)
    parser.add_argument('--module', choices=MODULES, required=True)
    parser.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    require(not sys.flags.optimize and not os.getenv('PYTHONOPTIMIZE'), 'Assertions must be enabled')
    root = args.root.resolve(strict=True)
    require(Path.cwd() == root, 'Run from the pinned checkout')
    require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == SOURCE, 'Wrong checkout')
    require(os.environ.get('POLARS_MAX_THREADS') == str(args.threads), 'Polars thread setting differs')
    sys.path.insert(0, str(root))
    arguments = args.worker_args[1:] if args.worker_args[:1] == ['--'] else args.worker_args
    sys.argv = [str(root / (args.module.replace('.', '/') + '.py')), *arguments]
    if args.module == 'bench.h2o_q9_pandas':
        load(root, 'bench.h2o_q6_pandas', args.threads)
    module = load(root, args.module, args.threads)
    module.main()


if __name__ == '__main__':
    main()
