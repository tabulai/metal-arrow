"""Qualify isolated Q4 large-payload copy modes without benchmark timings.

Checks complete bytes, threshold/tail handling, source detachment, producer
release ordering and CPU fallback. No join timings or claims are produced.
"""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.flags.optimize:
        parser.error('Run qualification without -O or PYTHONOPTIMIZE; assertions are required')
    parser.add_argument('--root', type=Path, default=Path('/Users/tunguz/Programming/metal-arrow/.build/h2o-q4-copy-probe'))
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--library-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, library = args.root.resolve(strict=True), args.library.resolve(strict=True)
    assert not args.out.exists(), 'Choose a fresh qualification output'
    assert digest(library) == args.library_sha256
    os.environ['MA_LIBRARY'] = str(library)
    os.environ['MA_S1_LIBRARY'] = str(library)
    sys.path.insert(0, str(root / 'python'))
    import numpy as np
    import pyarrow as pa
    from metal_arrow import _ffi as f
    from metal_arrow._context import Context

    lib = f.load()
    assert Path(lib._name).resolve() == library
    setter = lib.ma_probe_set_copy_lanes
    setter.argtypes, setter.restype = [c.c_uint32], c.c_int
    getter = lib.ma_probe_copy_lanes_info
    getter.argtypes, getter.restype = [c.POINTER(c.c_uint32)] * 2, c.c_int

    def info():
        requested, used = c.c_uint32(), c.c_uint32()
        assert getter(c.byref(requested), c.byref(used)) == 0
        return {'requested': requested.value, 'max_used': used.value}

    stats_getter = lib.ma_probe_copy_lanes_stats
    stats_getter.argtypes, stats_getter.restype = [c.POINTER(c.c_uint64)] * 4, c.c_int

    def stats():
        fields = [c.c_uint64() for _ in range(4)]
        assert stats_getter(*(c.byref(x) for x in fields)) == 0
        return dict(zip(('copy_calls', 'copied_bytes', 'eligible_calls', 'eligible_bytes'), (x.value for x in fields)))

    def check_stats(length, eligible):
        actual = stats()
        assert actual == dict(copy_calls=1, copied_bytes=length, eligible_calls=int(eligible), eligible_bytes=length if eligible else 0), actual
        return actual

    assert info() == {'requested': 4, 'max_used': 0}
    assert all(value == 0 for value in stats().values())
    for mode in range(1, 17):
        assert setter(mode) == 0 and info() == {'requested': mode, 'max_used': 0}
    for mode in (0, 17, 0xffffffff):
        before = info(), stats()
        assert setter(mode) == f.EINVAL and (info(), stats()) == before
    for missing in range(2):
        fields = [c.c_uint32(77), c.c_uint32(88)]
        args_ = [c.byref(x) for x in fields]
        args_[missing] = None
        assert getter(*args_) == f.EINVAL and [x.value for x in fields] == [77, 88]
    for missing in range(4):
        fields = [c.c_uint64(77 + i) for i in range(4)]
        args_ = [c.byref(x) for x in fields]
        args_[missing] = None
        assert stats_getter(*args_) == f.EINVAL and [x.value for x in fields] == [77, 78, 79, 80]
    report = {'library': str(library), 'library_sha256': digest(library),
              'source_file_sha256': digest(root / 'src/column/column.cpp'),
              'script_sha256': digest(__file__), 'checks': []}
    sizes = ((16 << 20) - 1, (16 << 20) + 13, (256 << 20) - 1, 256 << 20, (256 << 20) + 117)
    context = Context(lib=lib, storage=f.METAL_STORAGE, memory_limit=2 << 30)
    assert context.metal and Path(context.lib._name).resolve() == library
    try:
        for mode in (1, 4, 8, 16):
            for length in sizes:
                assert setter(mode) == 0 and info()['max_used'] == 0 and not any(stats().values())
                # The Arrow source begins three bytes into its NumPy owner.
                # Destinations and lane boundaries retain normal alignment.
                # Position-distinct words also detect accidental whole-lane repetition.
                owner = np.arange((length + 26) // 8, dtype=np.uint64).view(np.uint8)
                values = owner[3:3 + length]
                expected = values.copy()
                array = pa.array(values, type=pa.uint8(), from_pandas=False)
                assert array.buffers()[1].address == values.ctypes.data
                assert values.ctypes.data % (16 << 10) != 0
                handle, copied = context.import_array(array, pa.field('', pa.uint8()))
                try:
                    assert copied == length
                    assert np.array_equal(values, expected), 'The importer modified its source'
                    values.fill(0x5a)
                    snapshot = context.export_column(handle).to_numpy(zero_copy_only=True)
                    assert np.array_equal(snapshot, expected), 'Incomplete copy or aliased mutable source'
                    eligible = length >= 256 << 20
                    cap = mode if eligible else 4
                    expected_lanes = min(cap, length // (8 << 20)) if length >= 16 << 20 else 1
                    state = info()
                    assert state == {'requested': mode, 'max_used': expected_lanes}
                    report['checks'].append({'mode': mode, 'bytes': length, 'case': 'unaligned-tail-snapshot', **state, **check_stats(length, eligible)})
                    del snapshot
                finally:
                    context.release('column', handle)

            # Producer callbacks may immediately reuse their backing bytes.
            # Poison them in the release callback: all copy lanes must already
            # be complete before the importer consumes that producer root.
            assert setter(mode) == 0
            length = (256 << 20) + 117
            owner = np.arange((length + 26) // 8, dtype=np.uint64).view(np.uint8)
            values = owner[3:3 + length]
            expected = values.copy()
            array = pa.array(values, type=pa.uint8(), from_pandas=False)
            exported, schema, handle = f.ArrowArray(), f.ArrowSchema(), c.c_void_p()
            array._export_to_c(c.addressof(exported))
            pa.field('', pa.uint8())._export_to_c(c.addressof(schema))
            release_type = c.CFUNCTYPE(None, c.POINTER(f.ArrowArray))
            original_release = release_type(exported.release)
            callbacks = []

            @release_type
            def release_and_reuse(pointer):
                values.fill(0xa5)
                callbacks.append('released')
                original_release(pointer)

            exported.release = c.cast(release_and_reuse, c.c_void_p).value
            try:
                context.check(lib.ma_column_import(context.handle, c.byref(exported), c.byref(schema), None, c.byref(handle)))
                assert callbacks == ['released'] and not exported.release and not schema.release
                snapshot = context.export_column(handle.value).to_numpy(zero_copy_only=True)
                assert np.array_equal(snapshot, expected), 'Producer released before all copy lanes completed'
                assert np.all(values == 0xa5)
                state = info()
                assert state == {'requested': mode, 'max_used': mode}
                report['checks'].append({'mode': mode, 'bytes': length, 'case': 'producer-release-reuses-source', **state, **check_stats(length, True)})
                del snapshot
            finally:
                context.release('column', handle.value)
                f.release_export(exported)
                f.release_export(schema)
    finally:
        context.close()

    cpu = Context(lib=lib, storage=f.CPU_STORAGE, memory_limit=2 << 30)
    assert not cpu.metal and setter(16) == 0
    try:
        values = np.arange((256 << 20) + 19, dtype=np.uint8)
        array = pa.array(values, type=pa.uint8(), from_pandas=False)
        handle, copied = cpu.import_array(array, pa.field('', pa.uint8()))
        try:
            snapshot = cpu.export_column(handle).to_numpy(zero_copy_only=True)
            assert copied == len(values) and np.array_equal(snapshot, values)
            assert info() == {'requested': 16, 'max_used': 1}
            report['checks'].append({'mode': 16, 'bytes': len(values), 'case': 'cpu-remains-serial', **info(), **check_stats(len(values), False)})
            del snapshot
        finally:
            cpu.release('column', handle)
    finally:
        cpu.close()
        assert setter(4) == 0
    assert len(report['checks']) == 25
    assert info() == {'requested': 4, 'max_used': 0} and not any(stats().values())
    report['api_validation'] = {'accepted_modes': list(range(1, 17)), 'rejected_modes': [0, 17, 0xffffffff], 'null_getter_outputs_rejected_without_writes': 6, 'default_restored': True}
    report['scope'] = 'Synthetic full-byte copy and producer-lifetime checks only; no GPU kernels or benchmark timings.'
    assert digest(library) == report['library_sha256']
    report['checks_passed'] = len(report['checks'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: 25 copy mode, full-byte, source isolation and producer-lifetime checks; default mode restored to 4.', flush=True)


if __name__ == '__main__':
    main()
