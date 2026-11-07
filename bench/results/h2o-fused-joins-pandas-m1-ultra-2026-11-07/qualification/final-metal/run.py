"""Sequential local qualification; build-directory artifact, not repository source."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import xml.etree.ElementTree as ET

ROOT = Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-main')
PYTHON = str(ROOT.parent / 'h2o-import-venv/bin/python')
NATIVE = ROOT.parent / 'h2o-fused-join-native'
CPU = ROOT.parent / 'h2o-fused-join-cpu'
SUMMARY = NATIVE / 'qualification-final-python/summary.json'
report = {'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
          'source_diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff'], cwd=ROOT)).hexdigest(),
          'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          'native_build': 'Unchanged candidate libraries; prior native CTest qualification remains valid.',
          'suites': []}

def save():
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(report, indent=2) + '\n')

for label, build, storage in [('metal', NATIVE, 'metal'), ('cpu', CPU, 'cpu')]:
    folder = build / 'qualification-final-python'
    folder.mkdir(parents=True, exist_ok=True)
    library = build / 'libmetalarrow.dylib'
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    env = os.environ.copy()
    selected_env = {'MA_LIBRARY': str(library), 'MA_S1_LIBRARY': str(library),
                    'MA_S1_ARROW_STORAGE': storage, 'MA_S1_POISON': '1',
                    'PYTHONPATH': str(ROOT / 'python')}
    if label == 'metal':
        selected_env.update(MTL_DEBUG_LAYER='1', MTL_SHADER_VALIDATION='1', MA_ASSERT_INTERNAL='1')
    else:
        for key in ('MTL_DEBUG_LAYER', 'MTL_SHADER_VALIDATION', 'MA_ASSERT_INTERNAL'):
            env.pop(key, None)
    env.update(selected_env)
    preflight_code = ("from metal_arrow._context import get_context; c=get_context(); "
                      "print('library', c.lib._name, 'metal', c.metal, flush=True); "
                      f"assert c.metal is {label == 'metal'!r}, 'unexpected native storage route'")
    preflight_command = [PYTHON, '-B', '-c', preflight_code]
    with (folder / 'preflight.log').open('w') as output:
        preflight = subprocess.run(preflight_command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
    if preflight.returncode:
        raise RuntimeError(f'{label} native route preflight failed; see {folder / "preflight.log"}')
    print(f'PREFLIGHT {label}: native storage route verified', flush=True)
    stages = [(name, [PYTHON, '-B', '-m', 'unittest', 'discover', '-s', 'tests/' + name, '-v'])
              for name in ('s1', 'pandas', 'polars')]
    for name, command in stages:
        started = time.monotonic()
        log_path = folder / (name + '.log')
        print(f'START {label}/{name}: {log_path}', flush=True)
        with log_path.open('w') as output:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        content = log_path.read_text(errors='replace')
        item = {'build': label, 'suite': name, 'command': command, 'cwd': str(ROOT),
                'environment': selected_env, 'library_sha256': digest, 'exit_code': result.returncode,
                'elapsed_seconds': round(time.monotonic() - started, 3), 'log': str(log_path)}
        if name == 'ctest':
            xml = ET.parse(folder / 'ctest.xml').getroot()
            item.update(tests=int(xml.get('tests', 0)), failures=int(xml.get('failures', 0)),
                        errors=int(xml.get('errors', 0)), skipped=int(xml.get('skipped', 0)))
        else:
            total = re.search(r'Ran (\d+) tests?', content)
            item['tests'] = int(total.group(1)) if total else None
            item['skip_reasons'] = re.findall(r'^(.+?) \.\.\. skipped (.+)$', content, re.M)
            item['skipped'] = len(item['skip_reasons'])
            summary = re.search(r'^FAILED \((.+)\)', content, re.M)
            item['failures'] = item['errors'] = 0
            if summary:
                for key, count in re.findall(r'(failures|errors|skipped)=(\d+)', summary.group(1)):
                    item[key] = int(count)
            item['failure_details'] = re.findall(r'^(?:FAIL|ERROR): (.+)$', content, re.M)
        report['suites'].append(item)
        save()
        print('DONE ' + json.dumps({k: item[k] for k in ('build', 'suite', 'exit_code', 'tests', 'failures', 'errors', 'skipped', 'elapsed_seconds')}), flush=True)

report['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
report['success'] = all(item['exit_code'] == 0 for item in report['suites'])
save()
print('SUMMARY ' + str(SUMMARY), flush=True)
raise SystemExit(0 if report['success'] else 1)
