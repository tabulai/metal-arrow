"""NumPy wrappers over the raw runtime primitives (``ma_cpu_*`` in
``include/ma_runtime.h``), for prototyping compositions in Python before they
become native routes, as ``tests/s1/mg_composition.py`` did for CSR.

Each call copies its NumPy inputs into new buffers of the context
(``ma_buffer_copy_from_host``) described by ``ma_fixed_width_view`` structs,
runs one primitive, copies every output into a new NumPy array
(``ma_buffer_data``) and releases every native handle before it returns or
raises. Views carry storage, not logical types: an array's itemsize is the byte
width and its bytes pass unchanged, so a signed array given where a primitive
reads unsigned storage is read as its two's-complement bits. Validity is an
optional boolean mask (True = valid), packed least-significant bit first.
Array inputs must be one-dimensional. Integer options outside their native
unsigned range raise OverflowError.

``context`` is a ``metal_arrow._context.Context`` (default: the shared
``get_context()``). ``execution`` is "cpu", "gpu" or "auto"; None selects the
GPU on a Metal-storage context and the CPU otherwise, as the explicit API does.
Native failures raise ``NativeError`` with the status and the context's message.
"""
import collections
import ctypes as c
import operator

import numpy as np

from . import _ffi as f, _native
from ._context import get_context

__all__ = ["take", "exclusive_scan_u64", "sort_pairs", "sort_positions", "histogram", "gather",
           "invert_permutation", "segment_boundaries", "segment_reduce", "symmetrize_coo", "coo_to_csr",
           "Coo", "Csr"]

Coo = collections.namedtuple("Coo", "rows columns values ids")
Csr = collections.namedtuple("Csr", "offsets columns values positions")

_EXECUTION = {"cpu": f.CPU, "gpu": f.GPU, "auto": f.AUTO}
_UNSIGNED = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
_VALUE_TYPES = {np.dtype(np.int32): f.VALUE_INT32, np.dtype(np.int64): f.VALUE_INT64,
                np.dtype(np.uint32): f.VALUE_UINT32, np.dtype(np.uint64): f.VALUE_UINT64,
                np.dtype(np.float32): f.VALUE_FLOAT32, np.dtype(np.float64): f.VALUE_FLOAT64}
_SEGMENT_OPS = {"sum": f.SEGMENT_SUM, "min": f.SEGMENT_MIN, "max": f.SEGMENT_MAX}
_NO_LIMIT = (1 << 64) - 1


def _array(values, name):
    """A one-dimensional, contiguous, native-endian array with plain storage."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.dtype.hasobject:
        raise TypeError(f"{name} must hold fixed-width values, not Python objects")
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    return np.ascontiguousarray(array)


def _uint(value, bits, name):
    """ctypes silently wraps unsigned arguments. Check before it converts them."""
    value = operator.index(value)
    if not 0 <= value < (1 << bits):
        raise OverflowError(f"{name} must fit in an unsigned {bits}-bit integer")
    return value


class _Call:
    """One primitive call retaining the context handle; every native buffer it
    creates or receives is released on exit, whatever happened."""

    def __init__(self, context, execution):
        self.context = context if context is not None else get_context()
        if execution is None:
            self.mode = f.GPU if self.context.metal else f.CPU
        elif execution in _EXECUTION:
            self.mode = _EXECUTION[execution]
        else:
            raise ValueError(f"execution must be 'cpu', 'gpu', 'auto' or None, not {execution!r}")
        self.lib = self.context.lib
        self.handles = []
        self._borrow = None
        self._use_native_buf = False

    def __enter__(self):
        self._borrow = self.context.borrow()
        self.handle = self._borrow.__enter__()
        self._use_native_buf = self.context.use_native(
            "ma_buffer_copy_from_host", "ma_buffer_data", "ma_buffer_release"
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self._use_native_buf:
                native = self.context._native
                while self.handles:
                    native.release_handle(_native.HANDLE_BUFFER, self.handles.pop())
            else:
                while self.handles:
                    self.lib.ma_buffer_release(self.handles.pop())
        finally:
            self._borrow.__exit__(exc_type, exc_val, exc_tb)

    def check(self, status):
        self.context.check(status)

    def raise_status(self, status, err):
        self.context._raise_status(status, err)

    def keep(self, *handles):
        """Takes ownership of native buffers (NULL handles are skipped)."""
        self.handles.extend(handle for handle in handles if handle)

    def buffer(self, array):
        """A new native copy of a contiguous array's bytes."""
        if self._use_native_buf:
            st, err, buf_h = self.context._native.buffer_copy_from_host(
                self.handle, int(array.ctypes.data) if array.nbytes else 0, array.nbytes
            )
            self.raise_status(st, err)
            self.keep(buf_h)
            return buf_h
        handle = c.c_void_p()
        self.check(self.lib.ma_buffer_copy_from_host(self.handle, array.ctypes.data if array.nbytes else None,
                                                     array.nbytes, c.byref(handle)))
        self.keep(handle.value)
        return handle.value

    def view(self, array, valid=None):
        """An ma_fixed_width_view over native copies of array and its validity."""
        bitmap = None
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            if valid.shape != array.shape:
                raise ValueError("validity needs one entry per value")
            bitmap = self.buffer(np.packbits(valid, bitorder="little"))
        return f.FixedWidthView(c.sizeof(f.FixedWidthView), f.RUNTIME_ABI_VERSION, self.buffer(array), bitmap, 0, 0,
                                len(array), array.dtype.itemsize, 0)

    def optional_view(self, array):
        return None if array is None else c.byref(self.view(array))

    def optional_view_bytes(self, array):
        return None if array is None else bytes(self.view(array))

    def read(self, handle, dtype):
        """A new array holding a native buffer's logical bytes."""
        itemsize = np.dtype(dtype).itemsize
        if self._use_native_buf:
            st, err, info = self.context._native.buffer_data(handle)
            self.raise_status(st, err)
            data_addr, nbytes = info
            out = np.empty(nbytes // itemsize, dtype)
            if out.nbytes >= 65536:
                st2, err2, _ = self.context._native.buffer_copy_to_host(handle, int(out.ctypes.data), out.nbytes)
                self.raise_status(st2, err2)
            elif out.nbytes:
                c.memmove(out.ctypes.data, data_addr, out.nbytes)
            return out
        data, size = c.c_void_p(), c.c_uint64()
        self.check(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(size)))
        out = np.empty(size.value // itemsize, dtype)
        if out.nbytes:
            c.memmove(out.ctypes.data, data.value, out.nbytes)
        return out

    def read_validity(self, handle, length):
        """The boolean mask of an output bitmap; None for a NULL (all-valid) one."""
        if not handle:
            return None
        return np.unpackbits(self.read(handle, np.uint8), count=length, bitorder="little").astype(bool)


def take(values, indices, valid=None, indices_valid=None, context=None, execution=None):
    """Arrow take (``ma_cpu_take``): values[indices] with exact bits, for values
    1, 2, 4, 8 or 16 bytes wide and signed int64 indices. A null index gives a
    null row; a negative or out-of-range valid index raises. Returns
    (values, valid), valid None when no row is null; null rows hold zero bytes."""
    values, indices = _array(values, "values"), _array(indices, "indices")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_take"):
            v_view = bytes(call.view(values, valid))
            i_view = bytes(call.view(indices, indices_valid))
            st, err, res = call.context._native.cpu_take(call.handle, v_view, i_view, call.mode)
            call.raise_status(st, err)
            out_vals, out_val_bm, out_len, _ = res
            call.keep(out_vals, out_val_bm)
            return call.read(out_vals, values.dtype), call.read_validity(out_val_bm, out_len)
        out = f.FixedWidthResult()
        call.check(call.lib.ma_cpu_take(call.handle, c.byref(call.view(values, valid)),
                                        c.byref(call.view(indices, indices_valid)), call.mode, c.byref(out)))
        call.keep(out.values, out.validity)
        return call.read(out.values, values.dtype), call.read_validity(out.validity, out.length)


def exclusive_scan_u64(values, include_total=False, context=None, execution=None):
    """Checked exclusive prefix sums of uint64 values (``ma_cpu_exclusive_scan_u64``):
    n prefixes, or n + 1 ending with the total when include_total. An
    overflowing prefix or total raises."""
    values = _array(np.asarray(values, dtype=np.uint64), "values")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_exclusive_scan_u64"):
            in_buf = call.buffer(values)
            st, err, out_h = call.context._native.cpu_exclusive_scan_u64(
                call.handle, in_buf, 0, len(values), int(bool(include_total)), call.mode
            )
            call.raise_status(st, err)
            call.keep(out_h)
            return call.read(out_h, np.uint64)
        out = c.c_void_p()
        call.check(call.lib.ma_cpu_exclusive_scan_u64(call.handle, call.buffer(values), 0, len(values),
                                                      int(bool(include_total)), call.mode, c.byref(out)))
        call.keep(out.value)
        return call.read(out.value, np.uint64)


def sort_pairs(keys, values=None, key_bits=None, context=None, execution=None):
    """Stable LSD radix sort (``ma_cpu_sort_pairs``) of unsigned 4- or 8-byte keys
    by their low key_bits bits (default: every bit); a key with a higher bit set
    raises. Values (1-16 bytes wide) move with their keys. Returns (sorted keys,
    moved values), or (sorted keys, uint64 source positions) without values."""
    keys = _array(keys, "keys")
    values = None if values is None else _array(values, "values")
    bits = 8 * keys.dtype.itemsize if key_bits is None else _uint(key_bits, 32, "key_bits")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_sort_pairs"):
            k_view = bytes(call.view(keys))
            v_view = call.optional_view_bytes(values)
            st, err, res = call.context._native.cpu_sort_pairs(call.handle, k_view, v_view, bits, call.mode)
            call.raise_status(st, err)
            out_keys, out_vals, _ = res
            call.keep(out_keys, out_vals)
            return call.read(out_keys, keys.dtype), call.read(out_vals, np.uint64 if values is None else values.dtype)
        out = f.SortPairsResult()
        call.check(call.lib.ma_cpu_sort_pairs(call.handle, c.byref(call.view(keys)), call.optional_view(values), bits,
                                              call.mode, c.byref(out)))
        call.keep(out.keys, out.values)
        return call.read(out.keys, keys.dtype), call.read(out.values, np.uint64 if values is None else values.dtype)


def sort_positions(keys, key_bits=None, ascending=True, position_width=8, context=None, execution=None):
    """Stable source positions of unsigned 4- or 8-byte keys by their low key_bits
    bits (``ma_cpu_sort_positions``); equal keys keep input order in both
    directions. Positions are uint32 for position_width 4, else uint64."""
    keys = _array(keys, "keys")
    bits = 8 * keys.dtype.itemsize if key_bits is None else _uint(key_bits, 32, "key_bits")
    position_width = _uint(position_width, 32, "position_width")
    order = f.ASCENDING if ascending else f.DESCENDING
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_sort_positions"):
            k_view = bytes(call.view(keys))
            st, err, out_h = call.context._native.cpu_sort_positions(
                call.handle, k_view, bits, order, position_width, call.mode
            )
            call.raise_status(st, err)
            call.keep(out_h)
            return call.read(out_h, _UNSIGNED[position_width])
        out = c.c_void_p()
        call.check(call.lib.ma_cpu_sort_positions(call.handle, c.byref(call.view(keys)), bits,
                                                  order, position_width,
                                                  call.mode, c.byref(out)))
        call.keep(out.value)
        return call.read(out.value, _UNSIGNED[position_width])


def histogram(keys, bins, count_width=8, context=None, execution=None):
    """out[b] = number of keys equal to b (``ma_cpu_histogram``) for unsigned 4- or
    8-byte keys, as uint32 (count_width 4) or uint64 counts; a key >= bins raises."""
    keys = _array(keys, "keys")
    bins = _uint(bins, 64, "bins")
    count_width = _uint(count_width, 32, "count_width")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_histogram"):
            k_view = bytes(call.view(keys))
            st, err, out_h = call.context._native.cpu_histogram(call.handle, k_view, bins, count_width, call.mode)
            call.raise_status(st, err)
            call.keep(out_h)
            return call.read(out_h, _UNSIGNED[count_width])
        out = c.c_void_p()
        call.check(call.lib.ma_cpu_histogram(call.handle, c.byref(call.view(keys)), bins, count_width, call.mode,
                                             c.byref(out)))
        call.keep(out.value)
        return call.read(out.value, _UNSIGNED[count_width])


def gather(values, indices, context=None, execution=None):
    """values[indices] with exact bits (``ma_cpu_gather``), for values 1-16 bytes
    wide and unsigned 4- or 8-byte indices; an index >= len(values) raises."""
    values, indices = _array(values, "values"), _array(indices, "indices")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_gather"):
            v_view = bytes(call.view(values))
            i_view = bytes(call.view(indices))
            st, err, out_h = call.context._native.cpu_gather(call.handle, v_view, i_view, call.mode)
            call.raise_status(st, err)
            call.keep(out_h)
            return call.read(out_h, values.dtype)
        out = c.c_void_p()
        call.check(call.lib.ma_cpu_gather(call.handle, c.byref(call.view(values)), c.byref(call.view(indices)),
                                          call.mode, c.byref(out)))
        call.keep(out.value)
        return call.read(out.value, values.dtype)


def invert_permutation(permutation, context=None, execution=None):
    """out[p[i]] = i in p's dtype (``ma_cpu_invert_permutation``) for a complete
    permutation of [0, n) in unsigned 4- or 8-byte storage; an out-of-range or
    repeated entry raises."""
    permutation = _array(permutation, "permutation")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_invert_permutation"):
            p_view = bytes(call.view(permutation))
            st, err, out_h = call.context._native.cpu_invert_permutation(call.handle, p_view, call.mode)
            call.raise_status(st, err)
            call.keep(out_h)
            return call.read(out_h, permutation.dtype)
        out = c.c_void_p()
        call.check(call.lib.ma_cpu_invert_permutation(call.handle, c.byref(call.view(permutation)), call.mode,
                                                      c.byref(out)))
        call.keep(out.value)
        return call.read(out.value, permutation.dtype)


def segment_boundaries(keys, context=None, execution=None):
    """The start of each maximal run of byte-identical adjacent keys (1-16 bytes
    wide), then len(keys), as uint64 (``ma_cpu_segment_boundaries``). NaN
    payloads and signed zeros are distinct keys."""
    keys = _array(keys, "keys")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_segment_boundaries"):
            k_view = bytes(call.view(keys))
            st, err, out_h = call.context._native.cpu_segment_boundaries(call.handle, k_view, call.mode)
            call.raise_status(st, err)
            call.keep(out_h)
            return call.read(out_h, np.uint64)
        out = c.c_void_p()
        call.check(call.lib.ma_cpu_segment_boundaries(call.handle, c.byref(call.view(keys)), call.mode,
                                                      c.byref(out)))
        call.keep(out.value)
        return call.read(out.value, np.uint64)


def segment_reduce(offsets, values, op="sum", valid=None, min_count=0, context=None, execution=None):
    """Reduces the valid values in [offsets[s], offsets[s+1]) for each segment s
    (``ma_cpu_segment_reduce``) with op "sum", "min" or "max". offsets are
    unsigned 4- or 8-byte and nondecreasing; values are int32, int64, uint32,
    uint64, float32 or float64. Integer sums are int64 (signed) or uint64 and
    raise on overflow; float sums follow ADR 0006's deterministic tree and run on
    the CPU only; float min/max are not supported. A min/max of no valid value,
    or fewer than min_count valid values, is null. Returns (results, valid),
    valid None when no segment is null."""
    offsets, values = _array(offsets, "offsets"), _array(values, "values")
    min_count = _uint(min_count, 64, "min_count")
    if values.dtype not in _VALUE_TYPES:
        raise TypeError(f"segment values must be int32, int64, uint32, uint64, float32 or float64, not {values.dtype}")
    if op not in _SEGMENT_OPS:
        raise ValueError(f"op must be 'sum', 'min' or 'max', not {op!r}")
    result = values.dtype
    if op == "sum" and result.kind in "iu":
        result = np.dtype(np.int64 if result.kind == "i" else np.uint64)
    with _Call(context, execution) as call:
        options = f.SegmentReduceOptions(c.sizeof(f.SegmentReduceOptions), f.RUNTIME_ABI_VERSION, _SEGMENT_OPS[op],
                                         _VALUE_TYPES[values.dtype], min_count)
        if call.context.use_native("ma_cpu_segment_reduce"):
            o_view = bytes(call.view(offsets))
            v_view = bytes(call.view(values, valid))
            st, err, res = call.context._native.cpu_segment_reduce(
                call.handle, o_view, v_view, bytes(options), call.mode
            )
            call.raise_status(st, err)
            out_vals, out_val_bm, out_len, _ = res
            call.keep(out_vals, out_val_bm)
            return call.read(out_vals, result), call.read_validity(out_val_bm, out_len)
        out = f.FixedWidthResult()
        call.check(call.lib.ma_cpu_segment_reduce(call.handle, c.byref(call.view(offsets)),
                                                  c.byref(call.view(values, valid)), c.byref(options), call.mode,
                                                  c.byref(out)))
        call.keep(out.values, out.validity)
        return call.read(out.values, result), call.read_validity(out.validity, out.length)


def symmetrize_coo(rows, columns, vertices, values=None, max_entries=None, id_width=8, context=None,
                   execution=None):
    """Both orientations of every edge (``ma_cpu_symmetrize_coo``): per input row i
    in order, (rows[i], columns[i]), then (columns[i], rows[i]) unless they are
    equal. rows and columns share one unsigned 4- or 8-byte dtype; values (1-16
    bytes wide) are copied to both entries. An endpoint >= vertices raises, then
    more than max_entries entries (default: no limit). Returns Coo(rows, columns,
    values, ids): ids is each entry's input row, uint32 for id_width 4, else uint64."""
    rows, columns = _array(rows, "rows"), _array(columns, "columns")
    values = None if values is None else _array(values, "values")
    vertices = _uint(vertices, 64, "vertices")
    max_entries = _NO_LIMIT if max_entries is None else _uint(max_entries, 64, "max_entries")
    id_width = _uint(id_width, 32, "id_width")
    with _Call(context, execution) as call:
        if call.context.use_native("ma_cpu_symmetrize_coo"):
            r_view = bytes(call.view(rows))
            c_view = bytes(call.view(columns))
            v_view = call.optional_view_bytes(values)
            st, err, res = call.context._native.cpu_symmetrize_coo(
                call.handle, r_view, c_view, v_view, vertices, max_entries, id_width, call.mode
            )
            call.raise_status(st, err)
            out_r, out_c, out_v, out_ids, _ = res
            call.keep(out_r, out_c, out_v, out_ids)
            return Coo(call.read(out_r, rows.dtype), call.read(out_c, columns.dtype),
                       None if values is None else call.read(out_v, values.dtype),
                       call.read(out_ids, _UNSIGNED[id_width]))
        out = f.CooResult()
        call.check(call.lib.ma_cpu_symmetrize_coo(call.handle, c.byref(call.view(rows)), c.byref(call.view(columns)),
                                                  call.optional_view(values), vertices, max_entries, id_width,
                                                  call.mode, c.byref(out)))
        call.keep(out.rows, out.columns, out.values, out.ids)
        return Coo(call.read(out.rows, rows.dtype), call.read(out.columns, columns.dtype),
                   None if values is None else call.read(out.values, values.dtype),
                   call.read(out.ids, _UNSIGNED[id_width]))


def coo_to_csr(rows, columns, num_rows, num_columns, values=None, offset_width=8, position_width=8, context=None,
               execution=None):
    """Groups COO entries by row key ascending, keeping input order within a row:
    exactly a sequential counting fill (``ma_cpu_coo_to_csr``). rows and columns
    are unsigned 4- or 8-byte (widths may differ), below num_rows and num_columns;
    values (1-16 bytes wide) move with their entries. Returns Csr(offsets,
    columns, values, positions): num_rows + 1 offsets (uint32 for offset_width 4,
    else uint64) and each slot's input row (position_width 4 or 8; 0 gives None)."""
    rows, columns = _array(rows, "rows"), _array(columns, "columns")
    values = None if values is None else _array(values, "values")
    num_rows = _uint(num_rows, 64, "num_rows")
    num_columns = _uint(num_columns, 64, "num_columns")
    offset_width = _uint(offset_width, 32, "offset_width")
    position_width = _uint(position_width, 32, "position_width")
    with _Call(context, execution) as call:
        options = f.CooToCsrOptions(c.sizeof(f.CooToCsrOptions), f.RUNTIME_ABI_VERSION, num_rows, num_columns,
                                    offset_width, position_width)
        if call.context.use_native("ma_cpu_coo_to_csr"):
            r_view = bytes(call.view(rows))
            c_view = bytes(call.view(columns))
            v_view = call.optional_view_bytes(values)
            st, err, res = call.context._native.cpu_coo_to_csr(
                call.handle, r_view, c_view, v_view, bytes(options), call.mode
            )
            call.raise_status(st, err)
            out_off, out_c, out_v, out_pos, _ = res
            call.keep(out_off, out_c, out_v, out_pos)
            return Csr(call.read(out_off, _UNSIGNED[offset_width]), call.read(out_c, columns.dtype),
                       None if values is None else call.read(out_v, values.dtype),
                       None if not position_width else call.read(out_pos, _UNSIGNED[position_width]))
        out = f.CsrResult()
        call.check(call.lib.ma_cpu_coo_to_csr(call.handle, c.byref(call.view(rows)), c.byref(call.view(columns)),
                                              call.optional_view(values), c.byref(options), call.mode, c.byref(out)))
        call.keep(out.offsets, out.columns, out.values, out.positions)
        return Csr(call.read(out.offsets, _UNSIGNED[offset_width]), call.read(out.columns, columns.dtype),
                   None if values is None else call.read(out.values, values.dtype),
                   None if not position_width else call.read(out.positions, _UNSIGNED[position_width]))
