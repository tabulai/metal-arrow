"""Direct pandas inputs and output for the categorical grouped range."""
import sys

import numpy as np
import pyarrow as pa

from . import _ffi as f
from ._context import NativeError


def _label_snapshot(pd, categories, ordered, output):
    dtype = categories.dtype
    if isinstance(dtype, pd.StringDtype) and dtype.storage.startswith("pyarrow"):
        array = pa.array(categories)
        # concat_arrays copies the offsets and data, including for one chunk.
        labels = pa.concat_arrays(array.chunks if isinstance(array, pa.ChunkedArray) else [array])
        if output == "pandas":
            # Match Arrow's to_pandas() category-label dtype for this pandas
            # version and its current string inference settings.
            index = pd.Index(pd.array(labels, dtype=pd.Index([""]).dtype))
            return pd.CategoricalDtype(index, ordered=ordered)
    else:
        # An Index can alias a writable object array. Validate a fresh copy
        # of its string references independently of any cached Index checks.
        objects = categories.to_numpy(dtype=object, copy=True)
        if pd.api.types.infer_dtype(objects, skipna=True) != "string":
            return None
        if output == "pandas":
            return pd.CategoricalDtype(pd.Index(objects), ordered=ordered)
        labels = pa.array(pd.Index(objects, dtype=dtype))
    if labels.null_count or len(labels.unique()) != len(labels):
        raise ValueError("category labels must be distinct and non-null")
    return labels


def categorical_inputs(frame, by, high, low, cardinality, output):
    pd = sys.modules.get("pandas")
    if pd is None or type(frame) is not pd.DataFrame or frame.columns.nlevels != 1 or not frame.columns.is_unique:
        return None
    if not all(isinstance(name, str) and name in frame.columns for name in (by, high, low)):
        return None
    key, a, b = frame[by], frame[high], frame[low]
    if (not isinstance(key, pd.Series) or not isinstance(key.dtype, pd.CategoricalDtype)
            or a.dtype != np.dtype("int32") or b.dtype != np.dtype("int32")):
        return None
    if cardinality is not None:
        raise ValueError("cardinality can only be supplied for integer group codes")
    categories = key.array.categories
    codes = key.array.codes
    if not len(categories):
        if np.any(codes != -1):
            raise NativeError(f.EINVAL, "categorical code outside empty dictionary")
        return None  # preserve the label type of empty categoricals in the general adapter
    if categories.dtype != np.dtype("O") and not isinstance(categories.dtype, pd.StringDtype):
        return None
    if len(categories) > 1 << 20:
        raise ValueError("cardinality must be an integer from 1 through 1,048,576")
    if len(frame) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "group_max_minus_min supports fewer than 2**32 rows")

    dictionary = _label_snapshot(pd, categories, key.dtype.ordered, output)
    if dictionary is None:
        return None

    # Only -1 is missing. The native reduction checks all other codes against
    # the group bound. Avoid a row-sized mask allocation on the no-NA path.
    mask = codes == -1 if len(codes) and codes.min() < 0 else None
    key_array = pa.array(codes, mask=mask, type=pa.int32())
    maxima = pa.chunked_array([pa.array(a.to_numpy(copy=False))])
    minima = maxima if high == low else pa.chunked_array([pa.array(b.to_numpy(copy=False))])
    return pa.chunked_array([key_array]), maxima, minima, dictionary, codes.dtype, key.dtype.ordered


def pandas_result(by, name, codes, differences, dtype):
    pd = sys.modules["pandas"]
    groups = pd.Categorical.from_codes(codes.to_numpy(), dtype=dtype)
    # The native result buffers are read-only. Give ordinary pandas assignment
    # writable group-sized columns, as Table.to_pandas() does.
    return pd.DataFrame({by: groups, name: differences.to_pandas()}, copy=True)
