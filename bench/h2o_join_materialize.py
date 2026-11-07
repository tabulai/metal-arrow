"""Public categorical conversion paths for the H2O join comparison.

An eager pandas categorical stores row codes and a category Index. Reusing a
known dictionary avoids the object-string roundtrip in generic Arrow/pandas
conversion. Arrow output dictionaries are compared exactly before reuse.
Both peers receive numeric codes, so their joins do not construct or process
dictionary labels; categorical keys are aligned by their actual string labels.
All preparation and result assembly are charged to each timed call.
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc


def _labels(column):
    return pa.array(column.cat.categories).cast(pa.large_string())


def _dictionary_identity(array):
    # Within one conversion, identical immutable Arrow buffers need only one
    # exact comparison. No dictionary/code identity is cached across calls.
    return (str(array.type), array.offset, len(array),
            tuple(None if b is None else (b.address, b.size) for b in array.buffers()))


def _category_codes(array, dtype):
    code_type = pa.from_numpy_dtype(dtype)
    indices = pa.chunked_array([chunk.indices.cast(code_type).fill_null(-1) for chunk in array.chunks], type=code_type)
    return indices.combine_chunks().to_numpy(zero_copy_only=False).copy()


def _writable_values(column, *, dtype=None, na_value=None):
    options = {} if dtype is None else {"dtype": dtype, "na_value": na_value}
    values = column.array.to_numpy(copy=False, **options)
    return values if values.flags.writeable else values.copy()


def arrow_to_pandas(table, sources, diagnostics=None):
    """Materialize writable arrays and verified source-dictionary categoricals."""
    info = {"route": "verified-arrow-dictionaries", "reused_categories": [], "converted_categories": []}
    numeric_names = [name for name in table.column_names if not pa.types.is_dictionary(table[name].type)]
    numeric = table.select(numeric_names).to_pandas()
    data = {name: _writable_values(numeric[name]) for name in numeric_names}
    for name in table.column_names:
        array = table[name]
        if not pa.types.is_dictionary(array.type):
            continue
        source = sources[name]
        expected = _labels(source)
        seen = set()
        same = array.type.ordered == source.cat.ordered
        for chunk in array.chunks:
            identity = _dictionary_identity(chunk.dictionary)
            if identity not in seen:
                seen.add(identity)
                if not chunk.dictionary.cast(pa.large_string()).equals(expected):
                    same = False
                    break
        if same:
            codes = _category_codes(array, source.cat.codes.dtype)
            data[name] = pd.Categorical.from_codes(codes, dtype=source.dtype)
            info["reused_categories"].append(name)
        else:
            data[name] = array.to_pandas().array.copy()
            info["converted_categories"].append(name)
    result = pd.DataFrame(data, columns=table.column_names, copy=False)
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(info)
    return result


def code_frames(left, right, key):
    """Project categorical codes and align a categorical key by exact labels.

    Numeric payloads/codes are read-only views of the prepared pandas inputs.
    Only the right join-key codes need remapping when dictionaries differ.
    The benchmark uses no-NA inputs; reject missing or invalid key codes.
    """
    projected = []
    for frame in (left, right):
        columns = {name: (frame[name].cat.codes.to_numpy(copy=False)
                          if isinstance(frame[name].dtype, pd.CategoricalDtype)
                          else frame[name].to_numpy(copy=False)) for name in frame}
        projected.append(pd.DataFrame(columns, index=frame.index, copy=False))
    categorical = [isinstance(frame[key].dtype, pd.CategoricalDtype) for frame in (left, right)]
    if any(categorical):
        if not all(categorical):
            raise TypeError("The categorical benchmark key must be categorical on both sides")
        labels = [_labels(frame[key]) for frame in (left, right)]
        for side, label in enumerate(labels):
            if label.null_count or pc.count_distinct(label).as_py() != len(label):
                raise ValueError("Categorical join labels must be unique and non-null")
            codes = projected[side][key].to_numpy(copy=False)
            if codes.min(initial=0) < 0 or codes.max(initial=-1) >= len(label):
                raise ValueError("The no-NA join fixture has missing or invalid categorical key codes")
        if not labels[0].equals(labels[1]):
            mapping = pc.index_in(labels[1], value_set=labels[0]).fill_null(-1).to_numpy().copy()
            missing = mapping == -1
            count = int(np.count_nonzero(missing))
            if len(labels[0]) + count >= 1 << 31:
                raise ValueError("Aligned category codes exceed int32")
            # Distinct nonmatching right labels receive distinct codes beyond
            # the left domain. None can collide with a matching left label.
            mapping[missing] = np.arange(len(labels[0]), len(labels[0]) + count, dtype=np.int32)
            projected[1][key] = mapping[projected[1][key].to_numpy(copy=False)]
        # Arrow joins require equal key types. The aligned domain may be wider
        # than either original categorical's narrow codes; use int32 on both.
        for frame in projected:
            frame[key] = frame[key].to_numpy(copy=False).astype(np.int32, copy=False)
    return tuple(projected)


def codes_to_pandas(frame, sources, diagnostics=None):
    """Reconstruct ordinary pandas columns after either numeric peer query."""
    data = {}
    categorical = []
    for name in frame:
        source, column = sources[name], frame[name]
        if isinstance(source.dtype, pd.CategoricalDtype):
            codes = _writable_values(column, dtype=source.cat.codes.dtype, na_value=-1)
            data[name] = pd.Categorical.from_codes(codes, dtype=source.dtype)
            categorical.append(name)
        else:
            # Missing int32 payloads arrive as DuckDB nullable Int32 or Arrow
            # float64. Preserve missing values as ordinary float64/NaN.
            nullable_integer = (pd.api.types.is_integer_dtype(source.dtype)
                                and (str(column.dtype) == "Int32"
                                     or pd.api.types.is_float_dtype(column.dtype)))
            dtype = np.float64 if nullable_integer else source.dtype
            data[name] = _writable_values(column, dtype=dtype, na_value=np.nan if dtype == np.float64 else 0)
    result = pd.DataFrame(data, columns=frame.columns, copy=False)
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(route="aligned-categorical-code-pandas", reconstructed_categories=categorical)
    return result
