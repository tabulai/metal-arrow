"""Projected inputs and category-preserving outputs for pandas grouped sums."""
import sys

import numpy as np
import pyarrow as pa

from . import _ffi as f
from ._context import NativeError
from ._pandas_group import _label_snapshot


def categorical_sum_inputs(frame, by, value, output):
    pd = sys.modules.get("pandas")
    if (pd is None or type(frame) is not pd.DataFrame or frame.columns.nlevels != 1 or
            not frame.columns.is_unique or not all(name in frame.columns for name in (*by, value))):
        return None
    if frame[value].dtype != np.dtype("int32"):
        return None
    keys = [frame[name].array for name in by]
    if not all(isinstance(key, pd.Categorical) for key in keys):
        return None
    if any(key.categories.dtype != np.dtype("O") and not isinstance(key.categories.dtype, pd.StringDtype)
           for key in keys):
        return None
    if len(frame) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "categorical group sum supports fewer than 2**32 rows")

    cards = [max(1, len(key.categories)) for key in keys]
    sparse_pair = len(cards) == 2 and cards[0] * cards[1] > 65536
    codes, labels = [], []
    for key in keys:
        raw = key.codes
        # Sparse sums pack the pair before native bounds checking. Check
        # private copies independently so one invalid code cannot alias a
        # valid pair or disappear beside a null in the other key.
        if sparse_pair:
            raw = raw.copy()
        low = int(raw.min()) if raw.size else 0
        if not len(key.categories):
            if np.any(raw != -1):
                raise NativeError(f.EINVAL, "categorical code outside empty dictionary")
            # Arrow's empty dictionary preserves its label type; pandas' empty
            # category Index has object dtype when converted back from Arrow.
            dictionary = (pd.CategoricalDtype(pd.Index([], dtype=object), ordered=key.ordered)
                          if output == "pandas" else pa.array(key.categories))
        else:
            if sparse_pair and (low < -1 or (raw.size and int(raw.max()) >= len(key.categories))):
                raise NativeError(f.EINVAL, "categorical code outside declared domain")
            dictionary = _label_snapshot(pd, key.categories, key.ordered, output)
            if dictionary is None:
                return None
        mask = raw == -1 if low < 0 else None
        codes.append(pa.chunked_array([pa.array(raw, mask=mask)]))
        labels.append(dictionary)
    values = pa.chunked_array([pa.array(frame[value].to_numpy(copy=False))])
    return codes, cards, labels, [key.ordered for key in keys], values


def pandas_sum_result(by, value, indices, labels, sums):
    pd = sys.modules["pandas"]
    columns = {name: pd.Categorical.from_codes(codes.to_numpy(), dtype=dtype)
               for name, codes, dtype in zip(by, indices, labels)}
    columns[value] = sums.to_pandas()
    # Native result buffers are read-only. Give ordinary pandas assignment
    # writable group-sized columns just as Table.to_pandas() does.
    return pd.DataFrame(columns, copy=True)
