"""Physical Metal/Arrow/MLX exchange using an isolated native S0 producer."""
from __future__ import annotations

import ctypes
import gc
import importlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def native():
    directory = Path(os.environ.get("MA_S0_NATIVE_DIR", ROOT / ".build/s0/python")).resolve()
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return importlib.import_module("_ma_s0_native")


class _Device(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _Type(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _Tensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _Device), ("ndim", ctypes.c_int),
                ("dtype", _Type), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


def _export_info(array):
    # Inspect an independently exported legacy capsule; never consume its owner.
    capsule = array.__dlpack__()
    getter = ctypes.pythonapi.PyCapsule_GetPointer
    getter.argtypes = [ctypes.py_object, ctypes.c_char_p]
    getter.restype = ctypes.c_void_p
    ptr = getter(capsule, b"dltensor")
    tensor = ctypes.cast(ptr, ctypes.POINTER(_Tensor)).contents
    return dict(handle=tensor.data, device_type=tensor.device.type,
                device_ordinal=tensor.device.id, byte_offset=tensor.byte_offset,
                bits=tensor.dtype.bits, code=tensor.dtype.code)


class Producer:
    def __init__(self, buffer, code, bits, offset, shape, strides=()):
        self.buffer, self.code, self.bits = buffer, code, bits
        self.offset, self.shape, self.strides = offset, shape, strides

    def __dlpack_device__(self):
        return (8, 0)  # kDLMetal; this is a device ordinal, not a registry ID.

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        if stream is not None or dl_device not in (None, (8, 0)) or copy is True:
            raise BufferError("S0 producer supports ready, same-device, borrowed data only")
        return native().capsule(self.buffer, self.code, self.bits, self.offset,
                                list(self.shape), list(self.strides))


def _arrow_roundtrip():
    import numpy as np
    import pyarrow as pa
    bridge = native()
    before = bridge.counters()["live_buffers"]
    buffer = bridge.Buffer(128, "mmap")
    address = buffer.cpu_address
    values = np.ctypeslib.as_array((ctypes.c_int32 * 32).from_address(address))
    values[:] = np.arange(32, dtype=np.int32)
    foreign = pa.foreign_buffer(address, 128, base=buffer)
    original = pa.Array.from_buffers(pa.int32(), 32, [None, foreign])
    sliced = original.slice(3, 9)
    class ArrowProducer:
        def __arrow_c_array__(self, requested_schema=None):
            return sliced.__arrow_c_array__(requested_schema)
    restored = pa.array(ArrowProducer())  # Force the C capsule protocol.
    assert restored is not sliced
    assert restored.buffers()[1].address == address and restored.offset == 3
    del values, buffer, foreign, original, sliced
    gc.collect()
    assert restored.to_pylist() == list(range(3, 12))
    assert bridge.counters()["live_buffers"] == before + 1
    del restored
    gc.collect()
    assert bridge.counters()["live_buffers"] == before
    return dict(alias=True, slice_byte_offset=12, length=9, wrapped_bytes=128,
                copied_bytes=0, owner_survives_producer=True, released_once=True)


def _dtype_matrix():
    import numpy as np
    import mlx.core as mx
    bridge = native()
    cases = [
        ("int8", 0, 8), ("int16", 0, 16), ("int32", 0, 32), ("int64", 0, 64),
        ("uint8", 1, 8), ("uint16", 1, 16), ("uint32", 1, 32), ("uint64", 1, 64),
        ("float16", 2, 16), ("float32", 2, 32), ("float64", 2, 64),
        ("bool", 6, 8), ("complex64", 5, 64),
    ]
    results = []
    for name, code, bits in cases:
        buffer = bridge.Buffer(16 * bits // 8, "owned")
        raw = (ctypes.c_uint8 * buffer.length).from_address(buffer.cpu_address)
        values = np.frombuffer(raw, dtype=name)
        values[:] = np.arange(16) % 2 if name == "bool" else np.arange(16)
        producer = Producer(buffer, code, bits, 2 * bits // 8, [4])
        try:
            array = mx.from_dlpack(producer, copy=False)
        except (ValueError, TypeError, RuntimeError) as exc:
            if name != "float64":
                raise AssertionError(f"Required {name} import rejected: {exc}") from exc
            results.append(dict(dtype=name, route="rejected", error=str(exc)))
            continue
        observed = np.asarray(array)
        assert name != "float64", "Strict fp64 Metal import unexpectedly accepted; audit before admission"
        assert observed.dtype == np.dtype(name), (name, observed.dtype)
        assert np.array_equal(observed, values[2:6])
        exported = _export_info(array)
        assert exported["handle"] == buffer.metal_handle, (name, exported)
        assert exported["byte_offset"] == 2 * bits // 8, (name, exported)
        results.append(dict(dtype=name, route="shared_metal", shape=list(array.shape),
                            byte_offset=exported["byte_offset"], alias=True, copied_bytes=0))
        del array
    return dict(matrix=results, device="kDLMetal ordinal 0", storage="shared",
                bool_note="unpacked one-byte bool; Arrow bitmaps require conversion",
                bfloat16="not probed; not admitted by this S0 matrix")


def _shapes_and_lifetime():
    import numpy as np
    import mlx.core as mx
    bridge = native()
    mx.clear_cache()
    gc.collect()
    before = bridge.counters()
    buffer = bridge.Buffer(64)
    data = np.ctypeslib.as_array((ctypes.c_int32 * 16).from_address(buffer.cpu_address))
    data[:] = np.arange(16, dtype=np.int32)
    producer = Producer(buffer, 0, 32, 4, [2, 3], [4, 1])
    a = mx.from_dlpack(producer, copy=False)
    b = mx.from_dlpack(producer, copy=False)  # Independent capsule/owner per consumer.
    exported = _export_info(a)
    assert exported["handle"] == buffer.metal_handle and exported["byte_offset"] == 4
    del producer, data, buffer
    gc.collect()
    assert np.asarray(a).tolist() == [[1, 2, 3], [5, 6, 7]]
    del a
    assert np.asarray(b).tolist() == [[1, 2, 3], [5, 6, 7]]
    del b
    mx.clear_cache()
    gc.collect()
    after = bridge.counters()
    assert after["live_exports"] == before["live_exports"], (before, after)
    assert after["live_buffers"] == before["live_buffers"], (before, after)
    assert after["deleted_exports"] - before["deleted_exports"] == 2
    buffer = bridge.Buffer(64)
    negative_rejected = False
    try:
        mx.from_dlpack(Producer(buffer, 0, 32, 12, [4], [-1]), copy=False)
    except (ValueError, RuntimeError) as exc:
        negative_rejected = True
        rejection = str(exc)
    assert negative_rejected, "Negative strides unexpectedly accepted"
    empty = mx.from_dlpack(Producer(buffer, 0, 32, 0, [0]), copy=False)
    assert empty.size == 0
    bounds_rejected = []
    for shape, offset in [([2**31], 0), ([17], 0), ([1], 1)]:
        try:
            bridge.capsule(buffer, 0, 32, offset, shape, [])
        except (ValueError, OverflowError):
            bounds_rejected.append(True)
    assert len(bounds_rejected) == 3
    return dict(strided_alias=True, independent_exports=2, owner_release_exact=True,
                negative_stride_rejected=rejection, empty_supported=True,
                shape_bounds_alignment_rejected=True)


def _immutable_copy_policy():
    """Aliasing/lifetime do not prevent MLX donation of an unretained input."""
    import mlx.core as mx
    bridge = native()
    original = [-2, -1, 0, 1]
    borrowed = bridge.Buffer(16)
    raw = (ctypes.c_int32 * 4).from_address(borrowed.cpu_address)
    raw[:] = original
    result = mx.maximum(mx.from_dlpack(Producer(borrowed, 0, 32, 0, [4]), copy=False), 0)
    mx.eval(result)
    observed_mutation = list(raw) != original
    del result
    # An explicit owned copy is the initial strict policy for immutable storage.
    raw[:] = original
    owned = mx.from_dlpack(Producer(borrowed, 0, 32, 0, [4]), copy=True)
    exported = _export_info(owned)
    assert exported["handle"] != borrowed.metal_handle
    result = mx.maximum(owned, 0)
    del owned  # Exercise the same donation opportunity, with a separate allocation.
    mx.eval(result)
    assert list(raw) == original
    assert result.tolist() == [0, 0, 0, 1]
    return dict(raw_copy_false_mutates_source=observed_mutation,
                raw_behavior="diagnostic only; borrowed-buffer mutation is not an admitted route",
                strict_route="mx.from_dlpack(producer, copy=True)",
                strict_source_unchanged=True, owned_buffer_aliases_source=False,
                copied_payload_bytes=16,
                policy="immutable canonical inputs require owned copies for arbitrary MLX computation; "
                       "copy=False is explicit mutable/exclusive exchange, not read-only enforcement")


def contracts():
    checks = [
        ("metal_independent_queues_offsets_event_value", lambda: native().queue_probe()),
        ("foreign_vm_regions_copy_fallback", lambda: native().foreign_probe()),
        ("arrow_metal_slice_owner", _arrow_roundtrip),
        ("metal_mlx_dtype_matrix", _dtype_matrix),
        ("metal_mlx_shapes_lifetime", _shapes_and_lifetime),
        ("metal_mlx_immutable_copy_policy", _immutable_copy_policy),
    ]
    records = []
    for name, run in checks:
        try:
            detail = run()
            if name.startswith("metal_independent"):
                assert detail["correct"] and detail["distinct_queues"]
            elif name.startswith("foreign_vm"):
                assert not detail["single_region"] and detail["exact"]
            records.append(dict(name=name, status="pass", details=detail))
        except (ImportError, ModuleNotFoundError) as exc:
            records.append(dict(name=name, status="unavailable", details={"error": str(exc)}))
        except Exception as exc:
            records.append(dict(name=name, status="fail",
                                details={"error": f"{type(exc).__name__}: {exc}"}))
    return records


def physical(repeat=5):
    try:
        detail = dict(native().physical(16 << 20, repeat, 100))
        assert detail["exact"]
        detail["interpretation"] = (
            "Physical single-process calibration, not release speedup evidence. "
            "Wrap includes mmap/region check; CPU copy includes destination first touch. "
            "Blit includes encode, submission and bounded completion polling (100 us sleeps). "
            "Idle gap is only 100 ms. "
            "Device initialization may already be warm after contract probes."
        )
        return dict(status="pass", details=detail)
    except ImportError as exc:
        return dict(status="unavailable", details={"error": str(exc)})
    except Exception as exc:
        return dict(status="fail", details={"error": f"{type(exc).__name__}: {exc}"})
