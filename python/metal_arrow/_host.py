"""Fused ingestion: host routes that compute straight from Arrow buffers (ADR 0022).

A host route reads the caller's Arrow buffers in place during one synchronous
native call and returns owned native buffers. It computes what the snapshot
route computes, without first copying every input into native storage. Nothing
of an input is retained after the call.
"""
import ctypes as c
import os

import pyarrow as pa

from . import _ffi as f


def available(context):
    """Whether the loaded library has the host routes."""
    return hasattr(context.lib, "ma_host_count_where")


def view(array, validity=True):
    """The ma_host_view of one fixed-width pa.Array, or None when a host route cannot read it.

    The view borrows the array's buffers: keep the array alive while it is in
    use. With validity=False an array that has nulls is not eligible.
    """
    kind = array.type
    if pa.types.is_integer(kind):
        value_class = f.HOST_SIGNED if pa.types.is_signed_integer(kind) else f.HOST_UNSIGNED
    elif pa.types.is_floating(kind) and kind.bit_width in (32, 64):
        value_class = f.HOST_FLOAT
    else:
        return None
    width, length, offset = kind.bit_width // 8, len(array), array.offset
    bitmap, values = array.buffers()[:2]
    result = f.HostView(c.sizeof(f.HostView), f.ARROW_ABI_VERSION)
    result.length, result.byte_width, result.value_class = length, width, value_class
    if length:
        if values is None or values.size < (offset + length) * width:
            return None
        result.values = values.address + offset * width
    if array.null_count:
        if not validity or bitmap is None or bitmap.size * 8 < offset + length:
            return None
        result.validity, result.validity_bit_offset = bitmap.address, offset
    return result


class _Owner:
    """Holds one native buffer for as long as Arrow memory views it."""

    __slots__ = ("_release", "_handle", "_pid")

    def __init__(self, lib, handle):
        self._release, self._handle, self._pid = lib.ma_buffer_release, handle, os.getpid()

    def __del__(self):
        # A forked child must not release its parent's handle.
        if self._handle and self._pid == os.getpid():
            self._release(self._handle)
        self._handle = None


def to_arrow(context, handle, kind, length):
    """A pa.Array of `length` values of fixed-width type `kind` over a native buffer, without a copy.

    Takes ownership of the handle, also when it raises.
    """
    owner = _Owner(context.lib, handle)
    address, size = c.c_void_p(), c.c_uint64()
    context.check(context.lib.ma_buffer_data(handle, c.byref(address), c.byref(size)))
    nbytes = length * (kind.bit_width // 8)
    if size.value < nbytes:
        raise ValueError("native buffer is shorter than the requested array")
    data = pa.foreign_buffer(address.value, nbytes, base=owner) if nbytes else pa.py_buffer(b"")
    return pa.Array.from_buffers(kind, length, [None, data], null_count=0)
