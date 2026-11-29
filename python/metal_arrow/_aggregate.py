"""Grouped aggregations lowered onto ma_table_group_aggregate (ABI v1)."""

from collections.abc import Mapping
from contextlib import ExitStack
import ctypes as c
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f, _residency
from ._context import NativeError, execution_route, get_context
from .relational import (
    _OUTPUT_MODES,
    _acquire,
    _borrow_context,
    _export_native_table,
    _index,
    _label_snapshot,
    _named_table,
    _native,
    _resident_table_cls,
    _table,
    _use_native_fn,
)

_UNARY_AGGS = {
    "sum": f.AGG_SUM,
    "size": f.AGG_COUNT_ALL,
    "count_all": f.AGG_COUNT_ALL,
    "count": f.AGG_COUNT_VALID,
    "count_valid": f.AGG_COUNT_VALID,
    "min": f.AGG_MIN,
    "max": f.AGG_MAX,
    "mean": f.AGG_MEAN,
    "var": f.AGG_VAR_SAMP,
    "var_samp": f.AGG_VAR_SAMP,
    "std": f.AGG_STD_SAMP,
    "std_samp": f.AGG_STD_SAMP,
    "median": f.AGG_MEDIAN,
    "first": f.AGG_FIRST,
    "last": f.AGG_LAST,
}

_BINARY_AGGS = {
    "cov": f.AGG_COV_SAMP,
    "cov_samp": f.AGG_COV_SAMP,
    "corr": f.AGG_CORR,
    "r2": f.AGG_REGR_R2,
    "regr_r2": f.AGG_REGR_R2,
}


def _group_keys(by):
    if by is None or by == () or by == []:
        return []
    keys = [by] if isinstance(by, str) else list(by) if isinstance(by, (list, tuple)) else None
    if not keys or not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("by must contain one or more distinct column names")
    return keys


def _parse_aggregates(keys, aggregates):
    if not isinstance(aggregates, Mapping) or not aggregates:
        raise ValueError("aggregates must map output names to (column, operation) or (x, y, operation) specs")
    specs = []
    measures = []
    checked_only = []
    seen_out = set(keys)
    for out_name, spec in aggregates.items():
        if not isinstance(out_name, str) or out_name in seen_out or not isinstance(spec, (tuple, list)):
            raise ValueError("each aggregate needs a distinct string output name not colliding with group keys")
        seen_out.add(out_name)
        if len(spec) == 2:
            col, op = spec
            if not isinstance(col, str) or op not in _UNARY_AGGS:
                raise ValueError(f"unsupported unary aggregate specification {spec!r}")
            code = _UNARY_AGGS[op]
            if code == f.AGG_COUNT_ALL:
                if col != "*":
                    checked_only.append(col)
                specs.append((out_name, code, None, None))
            else:
                specs.append((out_name, code, col, None))
                measures.append(col)
        elif len(spec) == 3:
            col_x, col_y, op = spec
            if not isinstance(col_x, str) or not isinstance(col_y, str) or op not in _BINARY_AGGS:
                raise ValueError(f"unsupported binary aggregate specification {spec!r}")
            specs.append((out_name, _BINARY_AGGS[op], col_x, col_y))
            measures.extend((col_x, col_y))
        else:
            raise ValueError(f"aggregate specification must have length 2 or 3, got {spec!r}")
    return specs, list(dict.fromkeys(measures)), list(dict.fromkeys(checked_only))


def _project_pandas_columns(frame, key_names, measure_names):
    pd = sys.modules.get("pandas")
    if pd is None or type(frame) is not pd.DataFrame or frame.columns.nlevels != 1 or not frame.columns.is_unique:
        return None
    names = list(dict.fromkeys((*key_names, *measure_names)))
    if not all(isinstance(name, str) and name in frame.columns for name in names):
        return None
    arrays = {}
    for name in names:
        series = frame[name]
        if isinstance(series.dtype, pd.CategoricalDtype):
            cat = series.array
            codes = cat.codes
            if not len(cat.categories):
                if np.any(codes != -1):
                    raise NativeError(f.EINVAL, "categorical code outside empty dictionary")
                labels = pa.array(cat.categories)
            else:
                labels = _label_snapshot(pd, cat.categories, cat.ordered, "arrow")
                if labels is None:
                    labels = pa.array(cat.categories)
                    if isinstance(labels, pa.ChunkedArray):
                        labels = labels.combine_chunks()
                    if labels.null_count or len(labels.unique()) != len(labels):
                        raise ValueError("category labels must be distinct and non-null")
            mask = codes == -1 if len(codes) and codes.min() < 0 else None
            arrays[name] = pa.DictionaryArray.from_arrays(
                pa.array(codes, mask=mask), labels, ordered=cat.ordered, safe=False)
        elif (isinstance(series.dtype, np.dtype) and series.dtype.isnative
              and series.dtype.kind in "iufb" and series.dtype.itemsize in (1, 2, 4, 8)):
            arrays[name] = pa.array(series.to_numpy(copy=False), from_pandas=False)
        else:
            arrays[name] = pa.array(series, from_pandas=True)
    if not names:
        return pa.Table.from_pydict({}, schema=pa.schema([]))
    return pa.table(arrays)


def _detach_dictionary_labels(column):
    """Detach and validate dictionary labels prior to snapshotting row codes."""
    if not pa.types.is_dictionary(column.type):
        return column
    detached = []
    for chunk in column.chunks:
        chunk.dictionary.validate(full=True)
        labels = pa.concat_arrays([chunk.dictionary])
        labels.validate(full=True)
        if labels.null_count or len(labels.unique()) != len(labels):
            raise ValueError("category labels must be distinct and non-null")
        detached.append(pa.DictionaryArray.from_arrays(
            chunk.indices, labels, ordered=column.type.ordered, safe=False))
    return pa.chunked_array(detached, type=column.type)


def _snapshot(context, column, resources=None):
    if resources is None:
        return context.import_chunked(column)
    return _acquire(context, resources, column)


def _arrow_dictionary_to_categorical(col, pd):
    """Convert a PyArrow DictionaryArray or dictionary ChunkedArray to pd.Categorical."""
    if isinstance(col, pa.ChunkedArray):
        if col.num_chunks == 1:
            array = col.chunk(0)
        elif col.num_chunks > 1:
            try:
                array = col.combine_chunks()
            except pa.ArrowInvalid:
                array = col.unify_dictionaries().combine_chunks()
        else:
            array = col.combine_chunks()
    else:
        array = col

    labels = array.dictionary
    is_str = (
        pa.types.is_string(labels.type)
        or pa.types.is_large_string(labels.type)
        or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(labels.type))
    )
    if len(labels) and is_str:
        index = pd.Index(pd.array(labels, dtype=pd.Index([""]).dtype))
    elif len(labels):
        index = pd.Index(labels.to_pandas())
    else:
        index = pd.Index([], dtype=object)

    indices = array.indices
    if pa.types.is_unsigned_integer(indices.type):
        target_idx_t = (
            pa.int16()
            if indices.type == pa.uint8()
            else pa.int32()
            if indices.type == pa.uint16()
            else pa.int64()
        )
        indices = indices.cast(target_idx_t)

    if array.null_count == 0 and indices.null_count == 0:
        codes_np = indices.to_numpy()
    else:
        codes_np = pc.fill_null(indices, pa.scalar(-1, type=indices.type)).to_numpy()
        if array.null_count > 0 and indices.null_count == 0:
            codes_np = np.where(array.is_null().to_numpy(zero_copy_only=False), -1, codes_np)
    if not np.issubdtype(codes_np.dtype, np.signedinteger):
        codes_np = codes_np.astype(np.int64)

    return pd.Categorical.from_codes(
        codes_np, categories=index, ordered=array.type.ordered, validate=False
    )


def _finish(result, output):
    if output == "pandas":
        import pandas as pd

        if result.num_columns == 0:
            return pd.DataFrame(index=pd.RangeIndex(result.num_rows))

        if len(set(result.schema.names)) != result.num_columns:
            idx = pd.RangeIndex(result.num_rows)
            series_list = []
            for field, col in zip(result.schema, result.columns):
                if pa.types.is_dictionary(col.type):
                    cat = _arrow_dictionary_to_categorical(col, pd)
                    series_list.append(pd.Series(cat, index=idx, name=field.name, copy=True))
                else:
                    s = col.to_pandas().copy()
                    s.index = idx
                    s.name = field.name
                    series_list.append(s)
            return pd.concat(series_list, axis=1)

        columns = {}
        for field, col in zip(result.schema, result.columns):
            if pa.types.is_dictionary(col.type):
                columns[field.name] = _arrow_dictionary_to_categorical(col, pd)
            else:
                columns[field.name] = col.to_pandas()
        return pd.DataFrame(columns, copy=True)
    return result


def group_aggregate(table, by, aggregates, *, order="first", drop_null_keys=True,
                    overflow="checked", float_equivalence="numeric", max_cardinality=0,
                    execution=None, output="arrow"):
    """Aggregate observed key tuples via ma_table_group_aggregate.

    ``by`` names one key column or a list of them (None aggregates the whole
    table), and ``aggregates`` maps each output name to ``(column, op)`` or
    ``(x, y, op)``. Unary ops are sum, mean, min, max, first, last, count (valid
    values), size or count_all (every row; column ``"*"`` is allowed), var and
    std (sample, ddof=1) and median (exact, averaging the middle pair); binary
    ops are cov, corr and r2. Groups come in first-appearance order, or key
    order with ``order="sorted"``. Rows with a null key are dropped unless
    ``drop_null_keys=False``. Reductions skip nulls and NaNs: an all-missing sum
    is zero, an all-missing mean or median is null, and std needs two values.
    Integer sums widen to int64 and ``overflow="checked"`` raises on overflow.
    Returns a PyArrow Table, a pandas DataFrame (``output="pandas"``) or a
    resident Table (``output="metal"`` or ``"table"``).
    """
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    if order not in ("first", "sorted"):
        raise ValueError("order must be 'first' or 'sorted'")
    if overflow not in ("checked", "wrap"):
        raise ValueError("overflow must be 'checked' or 'wrap'")
    if float_equivalence not in ("bitwise", "numeric"):
        raise ValueError("float_equivalence must be 'bitwise' or 'numeric'")
    keys = _group_keys(by)
    if by is not None and not keys:
        raise ValueError("by must contain one or more distinct column names, or None for global aggregation")
    specs, measures, checked_only = _parse_aggregates(keys, aggregates)

    ResidentTable = _resident_table_cls()
    if isinstance(table, ResidentTable):
        res_tbl = table._group_aggregate_specs(
            keys, specs, measures, checked_only,
            order=order, drop_null_keys=drop_null_keys, overflow=overflow,
            float_equivalence=float_equivalence, max_cardinality=max_cardinality,
            execution=execution,
        )
        if output in ("metal", "table"):
            return res_tbl
        if output == "pandas" and table.num_rows == 0 and not keys and not measures:
            import pandas as pd
            return pd.DataFrame({name: pd.Series([], dtype="int64") for name, _, _, _ in specs})
        return _finish(res_tbl.to_arrow(), output)

    projected = _project_pandas_columns(table, keys, measures)
    if projected is not None:
        for name in checked_only:
            if name not in table.columns:
                raise KeyError(name)
        source = projected
    else:
        source = _table(table)
        for name in checked_only:
            _index(source, name)
    col_names = list(dict.fromkeys((*keys, *measures)))
    selected = {}
    for name in col_names:
        col = source.column(_index(source, name))
        if name in keys:
            col = _detach_dictionary_labels(col)
        selected[name] = col

    slot_of = {name: i for i, name in enumerate(col_names)}
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_group_aggregate")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        if col_names:
            handles = [_snapshot(context, selected[name], resources) for name in col_names]
            in_table = _named_table(context, resources, handles, col_names, source.num_rows)
        else:
            in_table = context.table_create([], source.num_rows)
            resources.callback(context.release, "table", in_table)

        c_aggs = (f.AggSpec * len(specs))(*(
            f.AggSpec(
                struct_size=c.sizeof(f.AggSpec),
                abi_version=f.ARROW_ABI_VERSION,
                op=op_code,
                flags=0,
                column=-1 if col_x is None else slot_of[col_x],
                aux_column=-1 if col_y is None else slot_of[col_y],
            )
            for _, op_code, col_x, col_y in specs
        ))
        opts = f.GroupAggregateOptions(
            struct_size=c.sizeof(f.GroupAggregateOptions),
            abi_version=f.ARROW_ABI_VERSION,
            order=f.FACTORIZE_FIRST if order == "first" else f.FACTORIZE_SORTED,
            overflow_mode=f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP,
            float_equivalence=f.EQUIVALENCE_NUMERIC if float_equivalence == "numeric" else f.EQUIVALENCE_BITWISE,
            flags=f.GROUP_DROP_NULL_KEYS if drop_null_keys else 0,
            max_cardinality=int(max_cardinality),
        )
        if _use_native_fn(context, "ma_table_group_aggregate"):
            key_slots = [slot_of[k] for k in keys]
            agg_names = [out_name for out_name, _, _, _ in specs]
            st, err, out_h_val = context._native.table_group_aggregate(
                ctx_handle, in_table, key_slots, bytes(c_aggs) if specs else b"",
                agg_names, bytes(opts), route,
            )
            context._raise_status(st, err)
        else:
            c_keys = (c.c_int64 * len(keys))(*(slot_of[k] for k in keys)) if keys else None
            enc_names = [out_name.encode() for out_name, _, _, _ in specs]
            c_names = (c.c_char_p * len(enc_names))(*enc_names)
            out_handle = c.c_void_p()
            context.check(native(ctx_handle, in_table, c_keys, len(keys),
                                 c_aggs, c_names, len(specs), c.byref(opts), route, c.byref(out_handle)))
            out_h_val = out_handle.value
        if output in ("metal", "table"):
            res_tbl = ResidentTable._from_handle(context, out_h_val)
            meta = dict(source.schema.metadata or {})
            meta.pop(b"pandas", None)
            return res_tbl._with_root_metadata(meta or None) if meta else res_tbl
        resources.callback(context.release, "table", out_h_val)
        meta = dict(source.schema.metadata or {})
        meta.pop(b"pandas", None)
        result = _export_native_table(context, out_h_val, meta or None)
    if output == "pandas" and source.num_rows == 0 and not col_names:
        import pandas as pd
        return pd.DataFrame({name: pd.Series([], dtype="int64") for name, _, _, _ in specs})
    return _finish(result, output)


def group_corr_squared(table, by, x, y, *, result_name="r2", execution=None, output="arrow"):
    """Return squared Pearson correlation by key, in first-appearance order.

    Keys are one or more int32 or string columns, string categoricals included;
    ``x`` and ``y`` are int32 or float64. Rows with a missing key are dropped,
    and a row counts only when both measures are present and neither is NaN. A
    group with fewer than two counted rows, or with a constant finite measure,
    gets null; an infinity in a counted row gives NaN. Returns a PyArrow Table,
    a pandas DataFrame (``output="pandas"``) or a resident Table
    (``output="metal"`` or ``"table"``). Lowers onto
    ``ma_table_group_aggregate`` with the REGR_R2 aggregate.
    """
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    keys = _group_keys(by)
    if not keys or not all(isinstance(name, str) for name in (x, y, result_name)) or result_name in keys:
        raise ValueError("expected string measure and result names, with a result name distinct from the keys")
    return group_aggregate(table, keys, {result_name: (x, y, "r2")}, execution=execution, output=output)
