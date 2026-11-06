"""Explicit relational operations over Arrow tables and table streams."""

import ctypes as c
from contextlib import ExitStack
from numbers import Integral

import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f, _residency
from ._context import NativeError, execution_route, get_context
from ._pandas_group import categorical_inputs, pandas_result

__all__ = ["filter_where", "left_join_unique", "group_sum", "group_top_two", "group_max_minus_min"]

_COMPARISONS = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}


def _table(source):
    if isinstance(source, pa.Table):
        return source
    if not hasattr(source, "__arrow_c_stream__"):
        raise TypeError("expected a pyarrow.Table or an Arrow table stream producer")
    with pa.RecordBatchReader.from_stream(source) as reader:
        return reader.read_all()


def _index(table, name):
    if not isinstance(name, str):
        raise TypeError("column names must be strings")
    matches = table.schema.get_all_field_indices(name)
    if not matches:
        raise KeyError(name)
    if len(matches) > 1:
        raise ValueError(f"ambiguous column name {name!r}")
    return matches[0]


def _int64_column(table, name):
    column = table.column(_index(table, name))
    if column.type != pa.int64():
        raise TypeError(f"column {name!r} must have int64 type, got {column.type}")
    return column


def _native(context, name):
    operation = getattr(context.lib, name, None)
    if operation is None:
        raise NativeError(f.ENOTSUP, f"the loaded native library does not provide {name}")
    return operation


def _acquire(context, resources, column):
    handle, _ = _residency.acquire(context, column)
    resources.callback(context.release, "chunked", handle)
    return handle


def _export_table(context, handle, schema):
    arrays = []
    for i, field in enumerate(schema):
        selected = c.c_void_p()
        context.check(context.lib.ma_table_get_column(handle, i, c.byref(selected)))
        try:
            arrays.append(_residency.export(context, selected.value, field.type))
        finally:
            context.release("chunked", selected.value)
    return pa.Table.from_arrays(arrays, schema=schema)


def _predicate(dtype, op, value):
    if not pa.types.is_integer(dtype):
        raise TypeError(f"predicate column must have integer type, got {dtype}")
    if not isinstance(op, str) or op not in _COMPARISONS:
        raise ValueError("op must be one of ==, !=, <, <=, >, >=")
    if isinstance(value, pa.Scalar) and pa.types.is_integer(value.type):
        value = value.as_py()
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("value must be a non-null integer scalar")
    scalar = int(value)
    if pa.types.is_signed_integer(dtype):
        minimum = -(1 << (dtype.bit_width - 1))
        maximum = (1 << (dtype.bit_width - 1)) - 1
    else:
        minimum, maximum = 0, (1 << dtype.bit_width) - 1
    if not minimum <= scalar <= maximum:
        raise OverflowError(f"value {scalar} is outside the range of {dtype}")
    return f.PredicateOptions(c.sizeof(f.PredicateOptions), f.ARROW_ABI_VERSION, _COMPARISONS[op], 0,
                              c.c_uint64(scalar).value)


def filter_where(table, column, op, value, *, execution=None):
    """Return rows passing an integer scalar comparison in input order.

    Null predicate values drop their rows. Supported operators are ==, !=, <,
    <=, > and >=. All payload columns must support the selected native route.
    The result retains the input schema and metadata.
    """
    table = _table(table)
    index = _index(table, column)
    predicate = _predicate(table.schema.field(index).type, op, value)
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_filter_where")
    with context.lock, ExitStack() as resources:
        columns = [_acquire(context, resources, data) for data in table.columns]
        source = context.table_create(columns, table.num_rows)
        resources.callback(context.release, "table", source)
        output = c.c_void_p()
        context.check(native(context.handle, source, index, c.byref(predicate), route, c.byref(output)))
        resources.callback(context.release, "table", output.value)

        return _export_table(context, output, table.schema)


def _group_top_two(context, key_handle, value_handle, cardinality, route, rows, schema):
    native = _native(context, "ma_chunked_group_top2_positions_f64")
    with context.lock, ExitStack() as resources:
        positions = c.c_void_p()
        context.check(native(context.handle, key_handle, value_handle, cardinality, route, c.byref(positions)))
        indices = context.wrap_column(positions.value)  # consumes the owned column
        resources.callback(context.release, "chunked", indices)
        # Gather from the same snapshots that determined the winners. Each
        # measured public call produces both output columns, including ties.
        source = context.table_create([key_handle, value_handle], rows)
        resources.callback(context.release, "table", source)
        out = c.c_void_p()
        context.check(context.lib.ma_table_take(context.handle, source, indices, route, c.byref(out)))
        resources.callback(context.release, "table", out.value)
        return _export_table(context, out, schema)


def _int32_group_bound(keys, cardinality):
    if cardinality is None:
        largest = pc.max(keys).as_py()
        cardinality = max(1, largest + 1) if largest is not None else 1
    if isinstance(cardinality, bool) or not isinstance(cardinality, Integral) or not 1 <= cardinality <= 1 << 20:
        raise ValueError("cardinality must be an integer from 1 through 1,048,576")
    return int(cardinality)


def group_top_two(table, by, value, *, cardinality=None, execution=None, output="arrow"):
    """Return up to two (key, value) rows per group, by ascending key and descending value.

    The key is a nonnegative int32 group code and the measure is float64.
    Null keys, null values and NaNs are skipped. Equal values (including
    signed zeros) retain input order. Singletons contribute one row.
    Cardinality is an exclusive upper bound on codes, up to 2**20. Omit it
    to infer the bound from the largest key. Both routes support <2**32 rows.
    Request output="pandas" for a DataFrame with a new RangeIndex.
    """
    from ._pandas_top_two import top_two_inputs
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    projected = top_two_inputs(table, by, value, cardinality)
    if projected is None:
        table = _table(table)
    else:
        table, cardinality = projected
    key_index, value_index = _index(table, by), _index(table, value)
    if key_index == value_index:
        raise ValueError("group key and value must have different names")
    keys, values = table.column(key_index), table.column(value_index)
    if keys.type != pa.int32() or values.type != pa.float64():
        raise TypeError("group_top_two requires an int32 key and a float64 value")
    if table.num_rows >= 1 << 32:
        raise NativeError(f.ENOTSUP, "group_top_two supports fewer than 2**32 rows")
    cardinality = _int32_group_bound(keys, cardinality)
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"pandas", None)  # the selected rows have a new index
    schema = pa.schema([table.schema.field(i).with_nullable(False) for i in (key_index, value_index)],
                       metadata=metadata or None)
    context = get_context()
    route = execution_route(context, execution)
    with context.lock, ExitStack() as resources:
        key_handle = _acquire(context, resources, keys)
        value_handle = _acquire(context, resources, values)
        result = _group_top_two(context, key_handle, value_handle, cardinality, route, table.num_rows, schema)
    return result.to_pandas() if output == "pandas" else result


def _try_left_gather(context, native, probe_handle, build_handle, payload):
    # The established path checks uniqueness before importing the payload.
    # Retry in that order if acquiring the payload early fails, or if it
    # leaves too little room for the fused operation's working set.
    with ExitStack() as resources:
        try:
            values = _acquire(context, resources, payload)
        except NativeError:
            return None
        out = c.c_void_p()
        try:
            context.check(native(context.handle, probe_handle, build_handle, values, f.GPU, c.byref(out)))
            resources.callback(context.release, "column", out.value)
            return context.export_column(out.value)
        except NativeError as error:
            if error.status != f.EOOM:
                raise
            return None


def left_join_unique(left, right, on, *, execution=None):
    """Left-join two equally named int64 keys while preserving left row order.

    Right keys must be unique, including null (which matches a left null).
    Duplicate right keys raise NativeError with ENOTSUP. Left columns retain
    their buffers. Right payloads are gathered with nulls for unmatched keys.
    Overlapping payload names are rejected.
    """
    left, right = _table(left), _table(right)
    probe, build = _int64_column(left, on), _int64_column(right, on)
    right_fields = [field for field in right.schema if field.name != on]
    names = left.column_names + [field.name for field in right_fields]
    if len(set(names)) != len(names):
        raise ValueError("left and right payload columns must have unique, non-overlapping names")

    context = get_context()
    route = execution_route(context, execution)
    lookup = _native(context, "ma_chunked_left_lookup_i64")
    with context.lock, ExitStack() as resources:
        probe_handle = _acquire(context, resources, probe)
        build_handle = _acquire(context, resources, build)
        if route == f.GPU and len(right_fields) == 1 and right_fields[0].type == pa.int64():
            native = getattr(context.lib, "ma_chunked_left_gather_i64", None)
            if native is not None:
                field = right_fields[0]
                data = _try_left_gather(context, native, probe_handle, build_handle, right.column(field.name))
                if data is not None:
                    return left.append_column(field.with_nullable(True), data)
        positions = c.c_void_p()
        context.check(lookup(context.handle, probe_handle, build_handle, route, c.byref(positions)))
        indices = context.wrap_column(positions.value)  # consumes the lookup's column
        resources.callback(context.release, "chunked", indices)

        result = left
        for field in right_fields:
            with ExitStack() as payload:
                values = _acquire(context, payload, right.column(field.name))
                gathered = context.chunked_take(values, indices, route)
                payload.callback(context.release, "chunked", gathered)
                data = _residency.export(context, gathered, field.type)
            result = result.append_column(field.with_nullable(True), data)
        return result


def _category_codes(column):
    dtype = column.type
    widths = (pa.int8(), pa.int16(), pa.int32())
    if not pa.types.is_dictionary(dtype) or dtype.index_type not in widths:
        raise TypeError("categorical grouping requires dictionary keys with signed int8, int16 or int32 indices")
    chunks = column.chunks
    dictionaries = [chunk.dictionary for chunk in chunks]
    first = dictionaries[0] if chunks else pa.array([], type=dtype.value_type)
    shared = all(d.equals(first) for d in dictionaries[1:])
    if not shared and dtype.ordered:
        raise ValueError("ordered categorical chunks must share the same dictionary")
    for labels in ([first] if shared else dictionaries):
        if labels.null_count or len(labels.unique()) != len(labels):
            raise ValueError("category labels must be distinct and non-null")
    if shared:
        if len(first) > 1 << 31:
            raise ValueError("categorical dictionary exceeds the signed int32 index domain")
        return pa.chunked_array([chunk.indices for chunk in chunks], type=dtype.index_type), first

    # Unify dictionaries, including unused labels, before choosing an index
    # width. Several int8 chunks can legitimately have >128 labels in union.
    labels = pc.unique(pa.chunked_array(dictionaries))
    width = next((w for w in widths if w.bit_width >= dtype.index_type.bit_width
                  and len(labels) <= 1 << (w.bit_width - 1)), None)
    if width is None:
        raise ValueError("unified categorical dictionary exceeds the signed int32 index domain")
    codes = []
    for chunk in chunks:
        mapping = pc.index_in(chunk.dictionary, value_set=labels).cast(width)
        codes.append(pc.take(mapping, chunk.indices))
    return pa.chunked_array(codes, type=width), labels


def _group_range_arrays(context, key_handle, max_handle, min_handle, cardinality, route):
    native = _native(context, "ma_chunked_group_max_minus_min_i32")
    with context.lock, ExitStack() as resources:
        codes, differences = c.c_void_p(), c.c_void_p()
        context.check(native(context.handle, key_handle, max_handle, min_handle, cardinality, route,
                             c.byref(codes), c.byref(differences)))
        resources.callback(context.release, "column", codes.value)
        resources.callback(context.release, "column", differences.value)
        return context.export_column(codes.value), context.export_column(differences.value)


def _group_max_minus_min(context, key_handle, max_handle, min_handle, cardinality, route,
                         key_field, result_name, dictionary=None, metadata=None):
    keys, differences = _group_range_arrays(context, key_handle, max_handle, min_handle, cardinality, route)
    if pa.types.is_dictionary(key_field.type):
        keys = pa.DictionaryArray.from_arrays(keys.cast(key_field.type.index_type), dictionary,
                                              ordered=key_field.type.ordered)
    elif dictionary is not None:
        keys = pc.take(dictionary, keys)
    schema = pa.schema([key_field.with_nullable(False), pa.field(result_name, pa.int64())], metadata=metadata)
    return pa.Table.from_arrays([keys, differences], schema=schema)


def group_max_minus_min(table, by, max_value, min_value, *, result_name="max_minus_min",
                        cardinality=None, execution=None, output="arrow"):
    """Compute max(max_value) - min(min_value) for each observed non-null key.

    The two measures are signed int32. Nulls are skipped independently, and
    the int64 result is null when either group extremum is missing. Keys may
    be categorical, strings or nonnegative int32 codes. Output is in code
    order (dictionary order for categoricals, first occurrence for strings).
    Up to 2**20 group codes and fewer than 2**32 rows are supported. For
    integer keys, pass their exclusive upper bound to skip the maximum scan.
    Request output="pandas" for a pandas DataFrame. On a pandas frame with
    string categories and NumPy int32 measures, this uses the group codes
    directly and builds the output categorical from a fresh label snapshot.
    """
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    if not isinstance(result_name, str) or result_name == by:
        raise ValueError("result_name must be a string distinct from the group key")
    direct = categorical_inputs(table, by, max_value, min_value, cardinality, output)
    if direct is not None:
        keys, maxima, minima, dictionary, index_dtype, ordered = direct
        context = get_context()
        route = execution_route(context, execution)
        with context.lock, ExitStack() as resources:
            key_handle = _acquire(context, resources, keys)
            max_handle = _acquire(context, resources, maxima)
            min_handle = max_handle if minima is maxima else _acquire(context, resources, minima)
            if output == "pandas":
                codes, diffs = _group_range_arrays(context, key_handle, max_handle, min_handle,
                                                   len(dictionary.categories), route)
                return pandas_result(by, result_name, codes, diffs, dictionary)
            dtype = pa.dictionary(pa.from_numpy_dtype(index_dtype), dictionary.type, ordered=ordered)
            return _group_max_minus_min(context, key_handle, max_handle, min_handle, len(dictionary), route,
                                        pa.field(by, dtype), result_name, dictionary)

    table = _table(table)
    key_index = _index(table, by)
    max_index, min_index = _index(table, max_value), _index(table, min_value)
    maxima, minima = table.column(max_index), table.column(min_index)
    if maxima.type != pa.int32() or minima.type != pa.int32():
        raise TypeError("group_max_minus_min requires two int32 measure columns")
    if table.num_rows >= 1 << 32:
        raise NativeError(f.ENOTSUP, "group_max_minus_min supports fewer than 2**32 rows")
    key_field = table.schema.field(key_index)
    keys = table.column(key_index)
    dictionary = None
    if keys.type != pa.int32():
        if cardinality is not None:
            raise ValueError("cardinality can only be supplied for integer group codes")
        if pa.types.is_string(keys.type) or pa.types.is_large_string(keys.type):
            keys = pc.dictionary_encode(keys)
        elif not pa.types.is_dictionary(keys.type):
            raise TypeError("group_max_minus_min requires a string, categorical or int32 key")
        keys, dictionary = _category_codes(keys)
        cardinality = max(1, len(dictionary))
        if pa.types.is_dictionary(key_field.type):
            key_field = key_field.with_type(pa.dictionary(keys.type, dictionary.type, ordered=key_field.type.ordered))
    bound = _int32_group_bound(keys, cardinality)
    context = get_context()
    route = execution_route(context, execution)
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"pandas", None)  # the result has new columns and a new index
    with context.lock, ExitStack() as resources:
        key_handle = _acquire(context, resources, keys if keys.type == pa.int32() else keys.cast(pa.int32()))
        max_handle = _acquire(context, resources, maxima)
        min_handle = max_handle if max_index == min_index else _acquire(context, resources, minima)
        result = _group_max_minus_min(context, key_handle, max_handle, min_handle, bound, route,
                                      key_field, result_name, dictionary, metadata or None)
        return result.to_pandas() if output == "pandas" else result


def _dense_category_sum(codes, cards, values, execution):
    context = get_context()
    route = execution_route(context, execution)
    with context.lock, ExitStack() as resources:
        keys = [_acquire(context, resources, column) for column in codes]
        measure = _acquire(context, resources, values)
        single = getattr(context.lib, "ma_chunked_group_sum_codes_i32", None) if len(keys) == 1 else None
        if single is not None:
            outputs = [c.c_void_p(), c.c_void_p()]
            context.check(single(context.handle, keys[0], measure, cards[0], route,
                                 c.byref(outputs[0]), c.byref(outputs[1])))
        else:
            native = _native(context, "ma_chunked_group_sum_codes2_i32")
            # Older libraries use the diagonal of the two-code table for one key.
            outputs = [c.c_void_p() for _ in range(3)]
            context.check(native(context.handle, keys[0], keys[-1], measure, cards[0], cards[-1], route,
                                 *(c.byref(out) for out in outputs)))
        for out in outputs:
            resources.callback(context.release, "column", out.value)
        selected = [*outputs[:len(keys)], outputs[-1]]
        return [context.export_column(out.value) for out in selected]


def _sparse_category_sum(codes, radix, values, overflow, execution):
    # Source indices are signed int32 or narrower. The injective mixed-radix
    # key fits signed int64, and Arrow propagates a null from either operand.
    a, b = codes
    packed = pc.add(pc.multiply(a.cast(pa.int64()), radix), b.cast(pa.int64()))
    packed_groups, sums = _group_sum_i64_arrays(packed, values.cast(pa.int64()), overflow, execution)
    first = pc.divide(packed_groups, radix)
    second = pc.subtract(packed_groups, pc.multiply(first, radix))
    return [first.cast(a.type), second.cast(b.type), sums]


def _sum_category_codes(codes, cards, values, overflow, execution):
    if len(codes) == 1:
        if 1 <= cards[0] <= 256:
            return _dense_category_sum(codes, cards, values, execution)
        groups, sums = _group_sum_i64_arrays(codes[0].cast(pa.int64()), values.cast(pa.int64()), overflow, execution)
        # A foreign producer can mutate its codes after dictionary creation.
        # Every non-null code appears in this output, even if its values were all null.
        if len(groups):
            bounds = pc.min_max(groups).as_py()
            if bounds["min"] < 0 or bounds["max"] >= cards[0]:
                raise NativeError(f.EINVAL, "categorical code outside declared domain")
        return [groups.cast(codes[0].type), sums]
    if cards[0] * cards[1] <= 65536:
        return _dense_category_sum(codes, cards, values, execution)
    return _sparse_category_sum(codes, cards[1], values, overflow, execution)


def _group_sum_categories(table, by, value, overflow, execution, output, direct):
    from ._pandas_sum import pandas_sum_result

    if direct is not None:
        codes, cards, labels, ordered, values = direct
        *indices, sums = _sum_category_codes(codes, cards, values, overflow, execution)
        if output == "pandas":
            return pandas_sum_result(by, value, indices, labels, sums)
        arrays = [pa.DictionaryArray.from_arrays(index, dictionary, ordered=order)
                  for index, dictionary, order in zip(indices, labels, ordered)]
        arrays.append(sums)
        fields = [pa.field(name, array.type, nullable=False) for name, array in zip((*by, value), arrays)]
        return pa.Table.from_arrays(arrays, schema=pa.schema(fields))

    key_columns = [table.column(_index(table, name)) for name in by]
    values = table.column(_index(table, value))
    if values.type != pa.int32():
        raise TypeError("categorical group_sum requires an int32 value column")
    if table.num_rows >= 1 << 32:
        raise NativeError(f.ENOTSUP, "categorical group sum supports fewer than 2^32 rows")
    pairs = [_category_codes(key) for key in key_columns]
    codes, dictionaries = zip(*pairs)
    # An empty dictionary has only missing indices. Reserve one code so that
    # both routes keep their regular validity checks and a positive radix.
    cards = [len(dictionary) if len(by) == 1 else max(1, len(dictionary)) for dictionary in dictionaries]
    if len(by) == 2 and cards[0] * cards[1] > 65536:
        # A foreign owner can mutate an index buffer after array construction.
        # Check both domains before packing so an invalid code cannot alias a
        # valid pair, even in a row dropped because the other index is null.
        for key in key_columns:
            key.validate(full=True)
    *group_codes, sums = _sum_category_codes(codes, cards, values, overflow, execution)
    if len(by) == 1:
        # A pandas categorical's labels can alias writable producer memory.
        dictionaries = [pa.concat_arrays([dictionaries[0]])]
    arrays = [pa.DictionaryArray.from_arrays(indices, labels, ordered=column.type.ordered)
              for indices, labels, column in zip(group_codes, dictionaries, key_columns)]
    arrays.append(sums)
    fields = [table.schema.field(name).with_type(array.type).with_nullable(False)
              for name, array in zip((*by, value), arrays)]
    # The original pandas metadata describes the pre-aggregation dtype and index.
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"pandas", None)
    result = pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=metadata or None))
    return result.to_pandas() if output == "pandas" else result


def group_sum(table, by, value, *, overflow="checked", execution=None, output="arrow"):
    """Sum by an int64 key or one or two categorical keys, in first-observed order.

    An int64 key takes an int64 value. A single categorical key takes an
    int32 value. Up to 256 categories use a dense grouped sum over the
    original code width. Larger domains widen codes and values to int64.
    For two categorical keys, pass a list or tuple of
    two dictionary column names and an int32 value, with fewer than 2**32
    input rows. Up to 65,536 possible pairs use the dense two-code kernel.
    Larger domains pack two codes into one int64 key for the existing grouped
    sum. Only observed pairs are returned, with original labels and exact
    int64 sums. Unordered chunks with different dictionaries unify their
    labels and widen their index type when needed. Ordered chunks must share
    a dictionary. Field metadata and custom schema metadata are retained.

    Null keys are dropped. Null values are skipped and an all-null group sums
    to zero. Checked overflow raises NativeError. 'wrap' returns the signed
    int64 two's-complement result. The key and sum keep their input names.
    Return an Arrow Table by default or a DataFrame with output="pandas".
    Pandas frames with two string categoricals and a NumPy int32 measure
    snapshot the selected columns on every call. Both output formats retain
    the category dictionaries and the first-observed order of group pairs.
    """
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    if overflow not in ("checked", "wrap"):
        raise ValueError("overflow must be 'checked' or 'wrap'")
    from ._pandas_sum import categorical_sum_inputs
    pair = isinstance(by, (list, tuple))
    names = by if pair else (by,)
    if pair and (len(names) != 2 or not all(isinstance(name, str) for name in names)):
        raise ValueError("by must specify two categorical column names")
    if not isinstance(value, str) or not all(isinstance(name, str) for name in names):
        raise TypeError("column names must be strings")
    if len(set([*names, value])) != len(names) + 1:
        raise ValueError("group keys and value must have different names")
    direct = categorical_sum_inputs(table, names, value, output)
    if direct is not None:
        return _group_sum_categories(table, names, value, overflow, execution, output, direct)
    table = _table(table)
    if pair or pa.types.is_dictionary(table.column(_index(table, by)).type):
        return _group_sum_categories(table, names, value, overflow, execution, output, None)
    keys, values = _int64_column(table, by), _int64_column(table, value)
    arrays = _group_sum_i64_arrays(keys, values, overflow, execution)
    fields = [table.schema.field(name).with_nullable(False) for name in (by, value)]
    result = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    return result.to_pandas() if output == "pandas" else result


def _group_sum_i64_arrays(keys, values, overflow, execution):
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_chunked_group_sum_i64")
    mode = f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP
    options = f.GroupSumOptions(c.sizeof(f.GroupSumOptions), f.ARROW_ABI_VERSION, mode, 0)
    with context.lock, ExitStack() as resources:
        key_handle = _acquire(context, resources, keys)
        value_handle = _acquire(context, resources, values)
        distinct, sums = c.c_void_p(), c.c_void_p()
        context.check(native(context.handle, key_handle, value_handle, c.byref(options), route,
                             c.byref(distinct), c.byref(sums)))
        resources.callback(context.release, "column", distinct.value)
        resources.callback(context.release, "column", sums.value)
        return [context.export_column(distinct.value), context.export_column(sums.value)]
