"""Project just the pandas buffers used by a grouped aggregation."""
import sys

import numpy as np
import pyarrow as pa

def _categorical_array(categorical):
    labels = pa.array(categorical.categories)
    if isinstance(labels, pa.ChunkedArray):
        labels = labels.combine_chunks()
    codes = categorical.codes
    mask = codes == -1 if len(codes) and codes.min() < 0 else None
    # The grouped engine snapshots labels and checks the bounds on every
    # non-null physical code before it filters or decodes the input.
    return pa.DictionaryArray.from_arrays(pa.array(codes, mask=mask), labels, ordered=categorical.ordered, safe=False)


def project_pandas(frame, key_names, value_names):
    pd = sys.modules.get("pandas")
    if pd is None or type(frame) is not pd.DataFrame or frame.columns.nlevels != 1 or not frame.columns.is_unique:
        return None
    names = dict.fromkeys((*key_names, *value_names))
    if not all(isinstance(name, str) and name in frame.columns for name in names):
        return None
    arrays = {}
    for name in names:
        series = frame[name]
        if name in key_names and isinstance(series.dtype, pd.CategoricalDtype):
            arrays[name] = _categorical_array(series.array)
        elif series.dtype == np.dtype("int32") or series.dtype == np.dtype("float64"):
            # Float reduction handles IEEE NaNs on the captured native snapshot.
            arrays[name] = pa.array(series.to_numpy(copy=False), from_pandas=False)
        else:
            arrays[name] = pa.array(series, from_pandas=True)
    return pa.table(arrays)
