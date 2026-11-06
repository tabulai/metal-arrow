"""Single-column, unique-right left-merge indexers for the pinned pandas versions."""

import ctypes as c
from contextlib import ExitStack
from functools import wraps

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas.core.arrays.arrow.array import ArrowExtensionArray
from pandas.core.reshape.merge import _MergeOperation, is_range_indexer

from .. import _ffi as f
from .._context import NativeError, get_context
from ..relational import _acquire
from . import _patch, _routing

_OP = "left_join"
_DUPLICATE = "left lookup requires unique build keys"


def _key_arrays(merge):
    if (type(merge) is not _MergeOperation or type(merge.orig_left) is not pd.DataFrame
            or type(merge.orig_right) is not pd.DataFrame or merge.how != "left" or merge.sort
            or merge.anti_join or merge.left_index or merge.right_index or merge.indicator):
        return None
    if (merge.on is None or len(merge.on) != 1 or type(merge.on[0]) is not str
            or merge.orig_left.columns.nlevels != 1 or merge.orig_right.columns.nlevels != 1):
        return None
    # on= may name an index level, even without left_index/right_index.
    name = merge.on[0]
    if name not in merge.orig_left.columns or name not in merge.orig_right.columns:
        return None
    probe, build = merge.left_join_keys[0], merge.right_join_keys[0]
    if (type(probe) is not ArrowExtensionArray or type(build) is not ArrowExtensionArray
            or probe._pa_array.type != pa.int64() or build._pa_array.type != pa.int64()
            or not (0 < len(probe) < 1 << 32 and 0 < len(build) < 1 << 32)):
        return None
    return probe._pa_array, build._pa_array


def _indexers(probe, build):
    context = get_context()
    with context.lock, ExitStack() as resources:
        left = _acquire(context, resources, probe)
        right = _acquire(context, resources, build)
        out = c.c_void_p()
        try:
            context.check(context.lib.ma_chunked_left_lookup_i64(context.handle, left, right,
                                                                 _patch._execution(context), c.byref(out)))
        except NativeError as error:
            if error.status == f.ENOTSUP and str(error).endswith(": " + _DUPLICATE):
                raise _patch._Delegate("duplicate right keys") from error
            raise
        resources.callback(context.release, "column", out.value)
        array = context.export_column(out.value)
        # This particular native operation writes -1 into EVERY unmatched
        # value slot. Arrow's nullable to_numpy conversion would go via float.
        indexer = np.frombuffer(array.buffers()[1], dtype=np.int64, count=len(array),
                                offset=array.offset * np.dtype(np.int64).itemsize)
        if is_range_indexer(indexer, len(build)):
            return None, None
        # pandas may hand this indexer to arbitrary payload extension arrays.
        return None, indexer.astype(np.intp, copy=True)


def _wrap(original):
    @wraps(original)
    def get_join_indexers(self):
        stock = lambda: original(self)
        reason = _routing.fallback_reason(_OP, len(self.left))
        if reason:
            return _patch._fallback(_OP, reason, stock)
        columns = _key_arrays(self)
        if columns is None:
            return _patch._fallback(_OP, "unsupported merge keys or options", stock)
        return _patch._run(_OP, lambda: _indexers(*columns), stock)
    return get_join_indexers


HOOK = (_MergeOperation, "_get_join_indexers", _wrap, ("self",))
