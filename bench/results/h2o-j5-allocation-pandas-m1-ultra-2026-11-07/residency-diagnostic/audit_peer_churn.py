"""Independent read-only audit of the completed residency peer-churn diagnostic.

No benchmark modules are imported and no GPU work is launched. Large canonical
input/reference bytes are not reread: their recorded digests are checked against
immutable canonical manifests and original full-output receipts.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess

BASE = Path('/Users/tunguz/Programming/metal-arrow/.build')
COMMIT = '2036ba24fccc1c998a20a1fb73322fccbc2e7c3e'
SOURCE_SHA = '79041bf19f699a74234f5282048d6440d47cffe8ca3be7f263c9aa0bcd4817f7'
LIBRARY_SHA = 'bc1ad98a305e98dc3521eaf5a17c3b037e7b651e825c2c4eb8e59b8bf2e5a3bd'
SHADER_SHA = 'cfa9de73bcdd7201aff1e8088e7bcf4f9070bbd483b622c92287e4664002b294'
SCRIPT_SHA = '7e860e8e1d9a028b7485ba535ced2f00fee64e783b5a7e399fbd98ecff5ceaf5'
ATTEMPT1_SCRIPT_SHA = '54e18139fc6085dd7e7c0d810549b968b6ffa8cd2c5112c9c137dbde4154227f'
MANIFEST_SHA = '59ec05de98d761839e5fe57dc6b3c822e183c18b929e5e85b3ce0745cf3e0ee6'
CONTRACT_SHA = 'c49d37f8fd8dc9aba2f052410bcba55754ca628fec4e4c74472e3e3b9817a3ac'
SOURCE_PATHS = ('CMakeLists.txt', 'CMakePresets.json', 'cmake', 'src', 'include', 'python', 'tests', 'bench')
CHANGED = {'src/runtime/metal_compute.cpp', 'src/runtime/metal_compute.hpp', 'src/runtime/metal_device.hpp', 'src/runtime/metal_storage.cpp'}
SYMBOLS = {'ma_chunked_inner_gather_i32', 'ma_chunked_left_lookup_i32', 'ma_chunked_left_lookup_i64',
           'ma_chunked_inner_gather_i32_writable', 'ma_writable_buffer_data', 'ma_writable_buffer_retain',
           'ma_writable_buffer_release', 'ma_context_memory_info', 'ma_context_cache_limit',
           'ma_context_execution_info', 'ma_probe_set_residency', 'ma_probe_residency_info'}
ORDERS = [['duckdb', 'pyarrow', 'metal'], ['pyarrow', 'duckdb', 'metal']]
TRACE_KERNELS = [('ma_lookup_build_dense', 1), ('ma_inner_gather_count', 4), ('ma_inner_gather_pack', 2)]
STAGES = {'duckdb': ('input_preparation_ms', 'registration_ms', 'query_and_fetch_ms', 'pandas_assembly_ms'),
          'pyarrow': ('input_preparation_ms', 'arrow_conversion_ms', 'join_ms', 'numeric_to_pandas_ms', 'pandas_assembly_ms')}
QUALIFICATION_HASHES = {'build.log': 'e8b53c124ac79102ca9cccc14170f07bfed8ffb573e1df87caedefae60319efd', 'ctest-residency.log': '05270698c4af645f8023f29fd3690dac807c80cdf68ee97d23210acd1200b927', 'probe-lifetime.log': '665518337ab4e9b389fa7cb1c03d482a0c54806cdd768da78ba4e47eb405c213', 'probe_lifetime_test.cpp': 'cb6eb6e010e3c887878632c66046b449d4bc8590205af1cf8b967d062a2143ad', 'probe_lifetime_test': '762b617031c5833ca4da32fc7a7d236e1e5e24f70b5005fe31ae9292e2a5d530', 'probe.patch': 'fac0a16f8dc3be588c35bd28b5edaaaccfaf5cf6540c20fcbc354931e2e0a218'}
BUDGET = 51539607552


def need(value, message):
    if not value:
        raise ValueError(message)


def equal(value, expected, message):
    need(value == expected, f'{message}: {value!r} != {expected!r}')


def near(value, expected, message, tolerance=0.02):
    need(abs(value - expected) <= tolerance, f'{message}: {value!r} != {expected!r}')


def number(value, message, nonnegative=True):
    need(isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value), message)
    if nonnegative:
        need(value >= 0, message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def schema(primary):
    dtypes, cats = {}, {}
    left, right = primary['input_dtypes']['left'], primary['input_dtypes']['right']
    common = (set(left) & set(right)) - {'id3'}
    for side, values, suffix in (('left', left, '_x'), ('right', right, '_y')):
        for name, dtype in values.items():
            if side == 'right' and name == 'id3':
                continue
            name = name + suffix if name in common else name
            dtypes[name] = dtype
            if dtype == 'category':
                cats[name] = True
    equal(list(dtypes), primary['output_columns'], 'Derived complete column order')
    return {'dtypes': dtypes, 'categorical_dictionaries_equal': cats}


def allocator(cache, label):
    equal(cache['limit_bytes'], BUDGET, label + ' context limit')
    for key, value in cache.items():
        need(isinstance(value, int) and not isinstance(value, bool) and value >= 0, label + ' unsigned ' + key)
    equal(cache['total_bytes'], sum(cache[k] for k in ('owned_bytes', 'borrowed_bytes', 'reserved_bytes', 'cached_bytes', 'external_bytes')), label + ' accounting')
    need(cache['total_bytes'] <= cache['peak_bytes'] <= BUDGET, label + ' budget')
    need(cache['cached_bytes'] <= cache['cache_limit_bytes'] <= BUDGET//2, label + ' cache bounds')
    need(cache['cache_limit_bytes'] >= BUDGET//4, label + ' initial adaptive bound')


def state(info, mode, label, cache=None, set_created=None):
    equal(info['enabled'], int(mode), label + ' enabled mode')
    equal(info['requested'], int(mode), label + ' actual request state')
    for name, value in info.items():
        need(isinstance(value, int) and not isinstance(value, bool) and value >= 0, label + ' unsigned ' + name)
    if cache is not None:
        equal(info['owned_capacity_bytes'], cache['owned_bytes'] + cache['cached_bytes'], label + ' owned/cached physical accounting')
    if set_created:
        equal(info['set_allocated_bytes'], info['owned_capacity_bytes'], label + ' actual Metal set allocation bytes')
    elif set_created is False:
        equal(info['set_allocated_bytes'], 0, label + ' no set before first enable')
    if info['owned_capacity_bytes']:
        need(info['allocation_count'] > 0, label + ' positive real allocation membership')


def summary(values):
    return {'all_samples': values, 'median': median(values), 'min': min(values), 'max': max(values)}


def audit(path):
    report = read(path)
    need('failure' not in report and report.get('completed_at_utc'), 'Only a completed successful diagnostic can pass')
    start, end = (datetime.fromisoformat(report[k]) for k in ('started_at_utc', 'completed_at_utc'))
    need(start < end, 'Diagnostic timestamp order')
    equal(report['script_sha256'], SCRIPT_SHA, 'Fixed V2 driver')
    equal(sha(path.parent / 'peer_churn_probe.py'), SCRIPT_SHA, 'Retained V2 driver bytes')
    source = report['source']; root = Path(source['checkout'])
    equal(source['head'], COMMIT, 'Prototype base commit')
    equal(git(root, 'rev-parse', 'HEAD').decode().strip(), COMMIT, 'Retained prototype checkout')
    equal(source['source_sha256'], SOURCE_SHA, 'Frozen prototype source snapshot')
    names = {n for n in git(root, 'ls-tree', '-r', '--name-only', COMMIT, '--', *SOURCE_PATHS).decode().splitlines() if not n.startswith('bench/results/')}
    equal(set(source['files']), names, 'Complete source file set')
    combined = hashlib.sha256(); changed = set()
    for name, digest in sorted(source['files'].items()):
        equal(sha(root/name), digest, 'Retained prototype bytes: ' + name)
        combined.update(name.encode() + b'\0' + bytes.fromhex(digest))
        if hashlib.sha256(git(root, 'show', f'{COMMIT}:{name}')).hexdigest() != digest:
            changed.add(name)
    equal(combined.hexdigest(), SOURCE_SHA, 'Reconstructed full source snapshot')
    equal(changed, CHANGED, 'Only the four isolated native prototype files changed')
    equal(git(root, 'diff', '--binary', 'HEAD', '--', 'src', 'include', 'cmake', 'CMakeLists.txt').decode(), source['native_patch'], 'Complete retained prototype patch')
    py = report['python_source']; equal(py['commit'], COMMIT, 'Python base commit'); equal(py['source_status'], '', 'Unchanged Python source')
    package = hashlib.sha256(); python_names = sorted(n for n in names if n.startswith('python/metal_arrow/') and n.endswith('.py'))
    for name in python_names:
        package.update(name.encode() + b'\0' + bytes.fromhex(source['files'][name]))
    equal((py['python_files'], py['python_sha256']), (len(python_names), package.hexdigest()), 'Python package independently reconstructed')
    native = report['native']; library = Path(native['library']); build = library.parent
    equal(native['library_sha256'], LIBRARY_SHA, 'Prototype native pin'); equal(sha(library), LIBRARY_SHA, 'Retained native image')
    equal(native['build']['metallib_sha256'], SHADER_SHA, 'Unchanged shader pin'); equal(sha(build/'kernels/metal_arrow.metallib'), SHADER_SHA, 'Actual shader bytes')
    equal(native['context_is_metal'], True, 'Positive Metal context')
    equal((native['build']['MA_ENABLE_METAL'], native['build']['CMAKE_BUILD_TYPE']), ('ON', 'RelWithDebInfo'), 'Probe build configuration')
    equal(set(native['symbols']), SYMBOLS, 'All prototype and public bindings'); equal(set(native['bindings']), SYMBOLS, 'All binding paths present')
    for name, image in native['bindings'].items():
        equal(Path(image).resolve(), library.resolve(), 'Mapped prototype entry point: ' + name)
    qualification = {}
    for name in ('build.log', 'ctest-residency.log', 'probe-lifetime.log', 'probe_lifetime_test.cpp', 'probe_lifetime_test', 'probe.patch'):
        p = build/name; equal(sha(p), QUALIFICATION_HASHES[name], 'Frozen qualification bytes: ' + name); qualification[name] = {'path': str(p), 'sha256': sha(p)}
    equal(sha(build/'probe.patch'), hashlib.sha256(source['native_patch'].encode()).hexdigest(), 'Qualification patch matches source snapshot')
    need('100% tests passed, 0 tests failed out of 43' in (build/'ctest-residency.log').read_text(), 'All43 native CTests passed')
    lifecycle = (build/'probe-lifetime.log').read_text()
    for text in ('Metal API Validation Enabled', 'Metal GPU Validation Enabled', 'probe lifecycle, real set membership, trim, eviction, exports and foreign exclusion passed'):
        need(text in lifecycle, 'Focused lifecycle qualification: ' + text)
    qualification['ctest-residency.log']['tests_passed'] = 43
    qualification['probe-lifetime.log']['validated_residency_lifecycle_passed'] = True
    raw = git(root, 'show', f'{COMMIT}:bench/results/h2o-joins-pandas-m1-ultra-2026-11-07/j5-100m.json')
    primary = json.loads(raw); equal(report['primary_sha256'], hashlib.sha256(raw).hexdigest(), 'Frozen canonical receipt')
    for key in ('input_rows', 'right_rows', 'output_rows', 'output_columns', 'null_right_rows', 'input_dtypes', 'upstream_commit', 'fixture_manifest_sha256', 'reference_sha256', 'key', 'how'):
        equal(report[key], primary[key], 'Canonical ' + key)
    equal((report['query'], report['tier']), ('j5', '100m'), 'Canonical J5/100M')
    equal(report['fixture_manifest_sha256'], MANIFEST_SHA, 'Canonical manifest'); equal(sha(report['fixture_manifest']), MANIFEST_SHA, 'Retained manifest bytes')
    manifest = read(report['fixture_manifest'])
    for side, table in (('left', 'left'), ('right', 'big')):
        equal(report['inputs'][side]['sha256'], primary['inputs'][side]['sha256'], 'Original input digest: ' + side)
        equal(report['inputs'][side]['sha256'], manifest['tables'][table]['feather_sha256'], 'Manifest input digest: ' + side)
        equal(report['inputs'][side]['rows'], 100_000_000, 'Full input rows: ' + side)
    for key in ('python', 'pandas', 'numpy', 'duckdb', 'pyarrow', 'polars'):
        equal(report[key], primary[key], 'Frozen package version: ' + key)
    for key in ('duckdb_threads', 'pyarrow_threads', 'polars_oracle_threads'):
        equal(report[key], 20, 'Thread count: ' + key)
    need(report['duckdb_plan'].count('PANDAS_SCAN') >= 2, 'DuckDB queries pandas inputs')
    equal(report['environment'], {'MA_PROBE_BATCH_TRACE': '1', 'MA_PROBE_RESIDENCY': '0', 'MA_MEMORY_LIMIT': str(BUDGET), 'POLARS_MAX_THREADS': '20'}, 'Deliberate instrumentation environment')
    equal(report['memory_limit_setting'], str(BUDGET), 'Native budget environment')
    equal(report['cycles_per_phase'], 2, 'Two cycles per residency phase'); equal(report['phase_modes'], [False, True, False, True], 'Reversal modes'); equal(report['peer_orders'], ORDERS, 'Alternating immediate CPU predecessors')
    equal(report['expected_full_validations'], 27, '27 expected outputs'); equal(report['completed_full_validations'], 27, '27 completed outputs')
    expected_schema = schema(primary); equal(report['expected_output_representation'], expected_schema, 'Complete output representation')
    sequences, pids, checked, sampled_ms = [], set(), 0, 0
    def sample(arm, item, label, mode, set_created):
        nonlocal checked, sampled_ms
        number(item['ms'], label+' wall'); number(item['validation_ms'], label+' validation')
        sampled_ms += item['ms'] + item['validation_ms']
        validation = item['validation']; equal(validation['exact'], True, label+' exact'); equal(validation['matches'], 'polars-index-reference-and-complete-source-payloads', label+' complete oracle')
        for key, value in (('rows', 90_000_000), ('columns_checked', 13), ('null_right_rows', 0), *expected_schema.items()):
            equal(validation[key], value, label+' '+key)
        checked += 1
        if arm != 'metal':
            material = item['materialization']
            equal(material['route'], 'aligned-categorical-code-pandas' if arm=='duckdb' else 'aligned-categorical-code-arrow', label+' unchanged peer route')
            for stage in STAGES[arm]: number(material[stage], label+' '+stage)
            need(sum(material[s] for s in STAGES[arm]) <= item['ms'] + 0.02, label+' contained peer stages')
            return
        counters = item['counters']
        for key, value in (('gpu_operations', 1), ('gpu_dispatches', 7), ('gpu_command_buffers', 3)): equal(counters[key], value, label+' '+key)
        for key, value in (('unregistered_imports', 14), ('imported_bytes', 5_800_000_000), ('hits', 0), ('native_hit_bytes', 0), ('registered', 0), ('misses', 14)): equal(item['residency'][key], value, label+' fresh '+key)
        for key in ('native_allocations', 'cached_reuses', 'gpu_time_ns', 'host_wait_ns'): number(counters[key], label+' '+key)
        for stage in ('before', 'after'):
            cache, residency = item['cache_'+stage+'_record'], item['residency_'+stage+'_record']
            allocator(cache, label+' '+stage); state(residency, mode, label+' '+stage, cache, set_created)
        equal(item['cache_after_record']['owned_bytes'], 0, label+' result fully released')
        need(item['native_memory_with_result']['owned_bytes'] > 0, label+' writable output owns storage')
        traces = item['batch_traces']; equal([(t['first_kernel'], t['dispatches']) for t in traces], TRACE_KERNELS, label+' all three complete batches')
        parsed = [json.loads(line[len('MA_PROBE_BATCH '):]) for line in item['native_stderr'].splitlines() if line.startswith('MA_PROBE_BATCH ')]
        equal(parsed, traces, label+' parsed trace equals raw native stderr')
        equal([line for line in item['native_stderr'].splitlines() if not line.startswith('MA_PROBE_BATCH ')], item['other_native_stderr'], label+' all other stderr retained')
        for trace in traces:
            sequences.append(trace['sequence']); pids.add(trace['pid']); equal(trace['status'], 4, label+' completed GPU status')
            for key in ('residency_prepare_ms', 'host_commit_ms', 'host_wait_ms', 'host_total_ms', 'driver_ms', 'gpu_ms', 'driver_to_gpu_ms', 'kernel_start_s', 'kernel_end_s', 'gpu_start_s', 'gpu_end_s'): number(trace[key], label+' '+key, nonnegative=(key!='driver_to_gpu_ms'))
            near(trace['host_total_ms'], sum(trace[k] for k in ('residency_prepare_ms','host_commit_ms','host_wait_ms')), label+' host timeline')
            near(trace['driver_ms'], (trace['kernel_end_s']-trace['kernel_start_s'])*1000, label+' driver timeline')
            near(trace['gpu_ms'], (trace['gpu_end_s']-trace['gpu_start_s'])*1000, label+' GPU timeline')
            near(trace['driver_to_gpu_ms'], (trace['gpu_start_s']-trace['kernel_end_s'])*1000, label+' launch gap timeline')
        near(counters['host_wait_ns']/1e6, sum(t['host_commit_ms']+t['host_wait_ms'] for t in traces), label+' native host counter')
        near(counters['gpu_time_ns']/1e6, sum(t['gpu_ms'] for t in traces), label+' native GPU counter')
        stages = item['stages']; number(stages['wall_ms'], label+' traced wall'); need(stages['wall_ms'] <= item['ms'], label+' traced wall inside record timer')
        for group in ('imports', 'native', 'python'):
            for function, value in stages[group].items():
                need(value['calls'] > 0 and 0 <= value['exclusive_ms'] <= value['inclusive_ms'] <= item['ms'], label+' stage '+function)
        equal(stages['imports']['import_chunked']['calls'], 14, label+' all imports traced'); equal(stages['python']['_writable_numpy']['calls'], 13, label+' all outputs traced')
        equal(stages['native']['ma_chunked_inner_gather_i32_writable']['calls'], 1, label+' one fused native call')
        need(stages['native']['ma_chunked_inner_gather_i32_writable']['inclusive_ms'] + 0.02 >= sum(t['host_total_ms'] for t in traces), label+' batch timers within native call')
        for key, value in stages['usage_delta'].items(): number(value, label+' usage '+key)
    def metrics(item):
        traces, stages = item['batch_traces'], item['stages']
        return {'wall_ms': item['ms'], **{key:sum(t[key] for t in traces) for key in ('gpu_ms','driver_ms','driver_to_gpu_ms','host_wait_ms','host_commit_ms','host_total_ms','residency_prepare_ms')},
                'import_ms':stages['imports']['import_chunked']['inclusive_ms'], 'native_call_ms':stages['native']['ma_chunked_inner_gather_i32_writable']['inclusive_ms'], 'output_wrap_ms':stages['python']['_writable_numpy']['inclusive_ms'],
                'cpu_user_ms':stages['usage_delta']['ru_utime']*1000, 'cpu_system_ms':stages['usage_delta']['ru_stime']*1000,
                'minor_faults':stages['usage_delta']['ru_minflt'], 'major_faults':stages['usage_delta']['ru_majflt'],
                'native_allocations':item['counters']['native_allocations'], 'cached_reuses':item['counters']['cached_reuses'],
                'set_allocated_bytes':item['residency_after_record']['set_allocated_bytes'], 'cached_bytes':item['cache_after_record']['cached_bytes'],
                'per_batch':[{k:t[k] for k in ('first_kernel','driver_ms','gpu_ms','host_wait_ms','host_total_ms')} for t in traces]}
    equal(list(report['warmups']), ['metal','duckdb','pyarrow'], 'All warmups in recorded order')
    state(report['initial_toggle']['after'], False, 'Initial off mode', set_created=False)
    for arm,item in report['warmups'].items(): sample(arm,item,'warmup '+arm,False,False)
    phases = report['phases']; equal(len(phases),4,'All four complete reversal phases')
    by_mode = defaultdict(list); phase_results = []; previous_end = start; previous_mode = False
    for index,(phase,mode) in enumerate(zip(phases,[False,True,False,True]),1):
        begin,finish = (datetime.fromisoformat(phase[k]) for k in ('started_at_utc','completed_at_utc'))
        need(previous_end <= begin < finish <= end,'Sequential phase timestamps'); previous_end=finish
        toggle=phase['toggle'];equal(toggle['enabled'],mode,'Selected phase mode');number(toggle['ms'],'Separate toggle time')
        state(toggle['before'],previous_mode,'Toggle previous state',set_created=(index>=3))
        state(toggle['after'],mode,'Toggle actual next state',set_created=(index>=2));previous_mode=mode
        equal([c['order'] for c in phase['cycles']],ORDERS,'Both CPU-peer predecessors per phase')
        cycles=[]
        for cycle_index,cycle in enumerate(phase['cycles'],1):
            equal(list(cycle['arms']),cycle['order'],'Actual sequential arm order')
            for arm,item in cycle['arms'].items(): sample(arm,item,f'phase{index}/cycle{cycle_index}/{arm}',mode,index>=2)
            values=metrics(cycle['arms']['metal']);values.update(phase=index,cycle=cycle_index,immediate_peer=cycle['order'][-2],peer_ms={a:cycle['arms'][a]['ms'] for a in ('duckdb','pyarrow')})
            cycles.append(values);by_mode['on' if mode else 'off'].append(values)
        phase_results.append({'phase':index,'requested':mode,'toggle_ms':toggle['ms'],'toggle_before':toggle['before'],'toggle_after':toggle['after'],'cycles':cycles,
                              'all_call_ms_including_peers':sum(c['arms'][a]['ms'] for c in phase['cycles'] for a in c['order'])})
    state(report['cleanup_toggle']['after'],False,'Cleanup request ended',set_created=True)
    equal(checked,27,'All27 complete outputs checked');equal(sequences,list(range(1,28)),'All27 GPU command buffers captured once in sequence');equal(len(pids),1,'One native diagnostic process')
    need(sampled_ms < (end-start).total_seconds()*1000,'Measured calls and validation fit wall interval')
    aggregated={mode:{key:summary([row[key] for row in values]) for key in values[0] if isinstance(values[0][key],(int,float)) and key not in ('phase','cycle')} for mode,values in by_mode.items()}
    comparisons=[]
    for off,on in ((phase_results[0],phase_results[1]),(phase_results[2],phase_results[3])):
        for old,new in zip(off['cycles'],on['cycles']):
            equal(old['immediate_peer'],new['immediate_peer'],'Matched CPU predecessor for reversal comparison')
            comparisons.append({'off_phase':off['phase'],'on_phase':on['phase'],'immediate_peer':old['immediate_peer'],'off_wall_ms':old['wall_ms'],'on_wall_ms':new['wall_ms'],'off_over_on_wall_ratio':old['wall_ms']/new['wall_ms']})
    attempt1=read(path.parent/'peer-churn.partial')
    equal(sha(path.parent/'peer_churn_probe_attempt1.py'),ATTEMPT1_SCRIPT_SHA,'Preserved failed-attempt driver')
    equal(attempt1['script_sha256'],ATTEMPT1_SCRIPT_SHA,'Failed attempt source identity')
    equal(attempt1['failure']['type'],'ResourceInUseException','Preserved setup-result consumption failure')
    equal(list(attempt1['warmups']),['metal'],'Failed attempt contains only one completed warmup')
    equal(attempt1['warmups']['metal']['validation']['exact'],True,'Failed attempt warmup validated')
    preflight = {}
    for name in ('duckdb_setup_preflight.py', 'duckdb_setup_preflight.log', 'duckdb_setup_preflight.recorded-note.txt'):
        preflight[name] = {'path': str(path.parent/name), 'sha256': sha(path.parent/name)}
    equal(preflight['duckdb_setup_preflight.py']['sha256'], '2ba79f57268c3eb171549f9f4a10e4c167d2ee9cfef0d0fcba8b7e72356079b2', 'Preserved CPU-only preflight script')
    need('DuckDB 2.0.0 setup + EXPLAIN + fully consumed threads query + 3 re-registrations/full joins passed; no Metal calls.' in (path.parent/'duckdb_setup_preflight.log').read_text(), 'Post-run actual CPU-only preflight passed')
    need((path.parent/'duckdb_setup_preflight.recorded-note.txt').read_text().startswith('Manually transcribed note'), 'Earlier preflight note is labeled as transcribed')
    preflight['scope'] = 'Actual captured stdout from post-run CPU-only verification; earlier transcribed note preserved separately'
    return {'audit_passed':True,'audit_scope':'Complete instrumented residency reversal; not official benchmark results','validated_outputs':checked,
            'receipt_sha256':sha(path),'log_sha256':sha(path.parent/'peer-churn-v2.log'),'post_run_preflight':preflight,'driver_sha256':SCRIPT_SHA,'source_sha256':SOURCE_SHA,'library_sha256':LIBRARY_SHA,'qualification':qualification,
            'warmup_metal':metrics(report['warmups']['metal']),'warmup_peers_ms':{a:report['warmups'][a]['ms'] for a in ('duckdb','pyarrow')},
            'phases':phase_results,'all_on_off_statistics':aggregated,'matched_predecessor_comparisons':comparisons,
            'failed_attempt':{'receipt_sha256':sha(path.parent/'peer-churn.partial'),'script_sha256':ATTEMPT1_SCRIPT_SHA,'log_sha256':sha(path.parent/'peer-churn.log'),'failure':attempt1['failure']['type'],'validated_warmups':1,'included_in_final_statistics':False},
            'interpretation':'All four on and four off samples retained. Request state is advisory, and set allocatedSize is allocation accounting, not measured physical residency or RSS. Toggle costs are separate; setup can initialize the Metal device before its toggle timer. Compare full join wall time, not only host-wait movement.',
            'large_files':'Recorded complete input/reference hash chains checked against canonical committed evidence; large bytes not reread'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path,default=BASE/'h2o-j5-residency-profile/peer-churn-v2.json')
    args=parser.parse_args()
    print(json.dumps(audit(args.receipt.resolve(strict=True)),indent=2))


if __name__=='__main__':
    main()
