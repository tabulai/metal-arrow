"""Project NumPy-backed pandas columns for grouped top two."""
import sys

import numpy as np
import pyarrow as pa


def top_two_inputs(frame, by, value, cardinality):
    pd = sys.modules.get("pandas")
    if pd is None or type(frame) is not pd.DataFrame or frame.attrs:
        return None
    if (frame.columns.nlevels != 1 or not frame.columns.is_unique
            or not all(isinstance(name, str) and name in frame.columns for name in (by, value))):
        return None
    if by == value:
        raise ValueError("group key and value must have different names")
    key, measure = frame[by], frame[value]
    if key.dtype != np.dtype("int32") or measure.dtype != np.dtype("float64"):
        return None
    codes = key.to_numpy(copy=False)
    values = measure.to_numpy(copy=False)
    # The native selection skips IEEE NaNs. Supplying them as float64 values
    # avoids pandas-to-Arrow's full-column NaN scan and validity bitmap.
    table = pa.table({by: pa.array(codes), value: pa.array(values, from_pandas=False)})
    if cardinality is None:
        cardinality = max(1, int(codes.max()) + 1) if len(codes) else 1
    return table, cardinality
