"""Direct pandas inputs and output for the categorical grouped range."""
import sys

import numpy as np
import pyarrow as pa

from . import _ffi as f
from ._context import NativeError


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

    # A pandas Index can alias a writable NumPy object array. Snapshot the
    # label references (strings themselves are immutable) and validate that
    # snapshot, even if the source Index already cached its uniqueness.
    labels = categories.to_numpy(dtype=object, copy=True)
    if pd.api.types.infer_dtype(labels, skipna=True) != "string":
        return None
    if output == "pandas":
        dictionary = pd.CategoricalDtype(pd.Index(labels), ordered=key.dtype.ordered)
    else:
        dictionary = pa.array(pd.Index(labels, dtype=categories.dtype))
        if dictionary.null_count or len(dictionary.unique()) != len(dictionary):
            raise ValueError("category labels must be distinct and non-null")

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
    return pd.DataFrame({by: groups, name: differences.to_pandas()}, copy=False)
