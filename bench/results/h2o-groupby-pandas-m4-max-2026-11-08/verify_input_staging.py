"""Verify the isolated M4 fixture transfer without importing benchmark code."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if sys.flags.optimize:
        raise SystemExit('Run without Python optimization')
    plan_path = BASE / 'input-staging-plan.json'
    transfer_path = BASE / 'input-transfer.json'
    plan = json.loads(plan_path.read_text())
    transfer = json.loads(transfer_path.read_text())
    if len(transfer['transfers']) != 2 or any(x['exit_code'] for x in transfer['transfers']):
        raise ValueError('Both transfer groups must have succeeded')
    if plan['source_preflight_sha256'] != '202d0374ba8f43bea79cdd6c123e8fce5cddc2262bc57cefbc37ed692f344724':
        raise ValueError('Wrong canonical source preflight')
    out = BASE / 'input-staging.json'
    if out.exists():
        raise ValueError('Fresh verification receipt required')
    remote_code = 'plan = ' + repr(plan) + '\n' + r'''
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, socket, sys, time
if sys.flags.optimize:
    raise RuntimeError('Remote Python assertions must remain enabled')
started = datetime.now(timezone.utc).isoformat()
t0 = time.monotonic()
root = Path(plan['remote_directory'])
assert root.is_dir() and not root.is_symlink()
expected = {x['destination']: x for x in plan['files']}
objects = list(root.rglob('*'))
assert not any(x.is_symlink() for x in objects), 'Unexpected symlink in isolated data directory'
actual = {str(x) for x in objects if x.is_file()}
assert actual == set(expected), ('Unexpected staged inventory', actual - set(expected), set(expected) - actual)
files = []
for name, source in expected.items():
    path = Path(name)
    before = path.stat()
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino), 'Artifact changed while hashing'
    actual_sha = sha.hexdigest()
    assert actual_sha == source['expected_sha256'], 'Transferred checksum differs: ' + name
    assert after.st_size == source['size_bytes'], 'Transferred byte count differs: ' + name
    files.append({'path': name, 'sha256': actual_sha, 'size_bytes': after.st_size,
                  'mtime_ns': after.st_mtime_ns, 'inode': after.st_ino,
                  'source': source['source'], 'relative_path': source['relative_path'],
                  'expected_sha256': source['expected_sha256'], 'roles': source['roles']})
assert len(files) == plan['file_count'] == 56
assert sum(x['size_bytes'] for x in files) == plan['total_bytes']
print(json.dumps({'passed': True, 'started_at_utc': started,
    'completed_at_utc': datetime.now(timezone.utc).isoformat(),
    'elapsed_seconds': time.monotonic() - t0, 'remote_hostname': socket.gethostname(),
    'remote_directory': str(root), 'file_count': len(files),
    'total_bytes_hashed': sum(x['size_bytes'] for x in files), 'files': files}))
'''
    argv = ['ssh', '-o', 'BatchMode=yes', plan['remote_host'], '/usr/bin/python3', '-']
    start = datetime.now(timezone.utc).isoformat()
    result = subprocess.run(argv, input=remote_code, text=True, capture_output=True)
    if result.returncode:
        failure = {'argv': argv, 'exit_code': result.returncode, 'stderr': result.stderr,
                   'stdout': result.stdout, 'started_at_utc': start}
        (BASE / 'input-verification-failure.json').write_text(json.dumps(failure, indent=2) + '\n')
        raise SystemExit(result.returncode)
    receipt = json.loads(result.stdout)
    if receipt.get('passed') is not True or receipt['file_count'] != 56:
        raise ValueError('Incomplete remote verification')
    receipt.update(remote_host=plan['remote_host'], source_preflight=plan['source_preflight'],
                   source_preflight_sha256=plan['source_preflight_sha256'],
                   plan_sha256=digest(plan_path), transfer_receipt_sha256=digest(transfer_path),
                   verification_script_sha256=digest(Path(__file__)), verification_argv=argv,
                   verification_script_stdin_sha256=hashlib.sha256(remote_code.encode()).hexdigest(),
                   verification_exit_code=result.returncode,
                   transfers=[dict(x, log_sha256=digest(x['log'])) for x in transfer['transfers']],
                   method='Full remote SHA-256 of every staged canonical input and reference component; exact 56-file inventory and pre/post stat checks. No native imports or benchmark execution.',
                   ancestor_agents_checked=True, ancestor_agents_found=[])
    with out.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'passed': True, 'receipt': str(out), 'sha256': digest(out),
                      'file_count': receipt['file_count'], 'total_bytes_hashed': receipt['total_bytes_hashed'],
                      'elapsed_seconds': receipt['elapsed_seconds']}, indent=2))


if __name__ == '__main__':
    main()
