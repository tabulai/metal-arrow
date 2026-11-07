"""Unique-right joins with native key matching and eager payload gathering."""
import ctypes as c
from contextlib import ExitStack
import os
import sys
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f
from ._context import NativeError, execution_route, get_context
from .relational import _acquire, _category_codes, _table
from ._pandas_group import _label_snapshot

_RANGE = "int32 build key outside declared dense domain"


def _align_categories(probe, left_labels, build, right_labels):
    # Keeping the left codes makes alignment proportional to the smaller
    # build side. Distinct right-only labels retain distinct nonmatching codes.
    # The conservative dictionary bound also preserves the dense native route.
    domain = len(left_labels) + len(right_labels)
    if domain < 1 << 31 and domain <= 2 * len(build) + 1:
        mapping = pc.index_in(right_labels, value_set=left_labels)
        absent = pa.array(np.arange(len(right_labels), dtype=np.int32) + len(left_labels))
        mapping = pc.if_else(pc.is_null(mapping), absent, mapping)
        return probe, pc.take(mapping, build)
    mapping = pc.fill_null(pc.index_in(left_labels, value_set=right_labels), len(right_labels))
    return pc.take(mapping, probe), build


def _pandas_keys(left, right, on):
    """Read categorical codes without a row-sized pandas-to-Arrow dictionary conversion."""
    pd = sys.modules.get("pandas")
    if pd is None or isinstance(left, pa.Table) or isinstance(right, pa.Table):
        return None
    if not all(isinstance(frame[on].dtype, pd.CategoricalDtype) for frame in (left, right)):
        return None
    keys, labels = [], []
    for frame in (left, right):
        column = frame[on]
        if len(column.cat.categories) >= 1 << 31:
            raise NativeError(f.ENOTSUP, "join dictionary exceeds the int32 code domain")
        if not len(column.cat.categories):
            return None  # retain the general route's empty-label type checks
        dictionary = _label_snapshot(pd, column.cat.categories, column.cat.ordered, "arrow")
        if dictionary is None:
            return None
        # Series.cat.codes constructs a copied Series in pandas 3. The
        # Categorical view avoids that copy; _acquire still snapshots it.
        codes = column.array.codes
        minimum, maximum = codes.min(initial=0), codes.max(initial=-1)
        if minimum < -1 or maximum >= len(dictionary):
            raise ValueError("categorical code outside its dictionary")
        mask = codes == -1 if minimum < 0 else None
        keys.append(pa.chunked_array([pa.array(codes, mask=mask, type=pa.int32())]))
        labels.append(dictionary.cast(pa.large_string()))
    return _align_categories(keys[0], labels[0], keys[1], labels[1])


def _source(value):
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(value, pd.DataFrame):
        if value.columns.nlevels != 1:
            raise ValueError("join columns must have one level")
        return value, list(value.columns)
    table = _table(value)
    return table, table.column_names


def _column(source, name):
    if isinstance(source, pa.Table):
        return source[name]
    array = pa.array(source[name])
    return array if isinstance(array, pa.ChunkedArray) else pa.chunked_array([array])


def _string_type(dtype):
    value = dtype.value_type if pa.types.is_dictionary(dtype) else dtype
    return pa.types.is_string(value) or pa.types.is_large_string(value)


def _encoded(column):
    encoded = column if pa.types.is_dictionary(column.type) else pc.dictionary_encode(column)
    encoded.validate(full=True)
    if encoded.type.index_type not in (pa.int8(), pa.int16(), pa.int32()):
        encoded = encoded.cast(pa.dictionary(pa.int32(), encoded.type.value_type, encoded.type.ordered))
    codes, labels = _category_codes(encoded)
    # Category indexes can alias their producer. Match against detached labels.
    labels = pa.concat_arrays([labels]).cast(pa.large_string())
    return codes.cast(pa.int32()), labels


def _keys(left, right):
    integers = (pa.int32(), pa.int64())
    if left.type in integers and right.type in integers:
        dtype = pa.int32() if left.type == right.type == pa.int32() else pa.int64()
        return left.cast(dtype), right.cast(dtype)
    if not (_string_type(left.type) and _string_type(right.type)):
        raise TypeError("join keys must both be int32/int64, or strings/string categoricals")
    build, labels = _encoded(right)
    if len(labels) >= 1 << 31:
        raise NativeError(f.ENOTSUP, "join dictionary exceeds the int32 code domain")
    absent = len(labels)
    if pa.types.is_dictionary(left.type):
        codes, left_labels = _encoded(left)
        return _align_categories(codes, left_labels, build, labels)
    else:
        probe = pc.index_in(left.cast(pa.large_string()), value_set=labels)
        probe = pc.fill_null(probe, absent)
        if left.null_count:
            probe = pc.if_else(pc.is_null(left), pa.scalar(None, pa.int32()), probe)
    return probe, build


def _fixed_payloads(left, right, payloads):
    """Physical NumPy columns, with categorical -1 retained as a signed code."""
    pd = sys.modules["pandas"]
    sources = [(0, left[name]) for name in left.columns]
    sources += [(1, right[name]) for name in payloads]
    if len(sources) > 32:
        return None
    result = []
    for side, source in sources:
        categorical = isinstance(source.dtype, pd.CategoricalDtype)
        dtype = source.array.codes.dtype if categorical else source.dtype
        if (not isinstance(dtype, np.dtype) or not dtype.isnative
                or dtype.kind not in "iuf" or dtype.itemsize not in (1, 2, 4, 8)
                or (dtype.kind == "f" and dtype.itemsize not in (4, 8))):
            return None
        values = source.array.codes if categorical else source.to_numpy(copy=False)
        # NaN payloads and categorical -1s are data here, not Arrow null bits.
        array = pa.array(values, from_pandas=False)
        result.append((side, source.dtype if categorical else None,
                       pa.chunked_array([array])))
    return result


def _same_values(a, b):
    if a.type != b.type or a.null_count or b.null_count or len(a) != len(b):
        return False
    if a.num_chunks != 1 or b.num_chunks != 1:
        return False
    x, y = a.chunk(0), b.chunk(0)
    xb, yb = x.buffers()[1], y.buffers()[1]
    return (xb is not None and yb is not None and x.offset == y.offset
            and xb.address == yb.address and xb.size == yb.size)


def _release_writable(release, handle, pid, getpid=os.getpid):
    # Like the context and immutable Arrow owners, an inherited lease must
    # never call native code in a fork child. The native lease keeps its
    # creating context alive independently of the Python Context wrapper.
    if getpid() == pid:
        release(handle)


def _writable_numpy(context, handle, dtype, rows):
    """A NumPy view whose base owns one private, completed native output.

    These leases have never been published through Arrow. Each column has
    its own lease so retaining a Series or NumPy view does not pin unrelated
    columns. The ctypes base and its finalizer survive pandas view creation.
    """
    dtype = np.dtype(dtype)
    address, size = c.c_void_p(), c.c_uint64()
    context.check(context.lib.ma_writable_buffer_data(handle, c.byref(address), c.byref(size)))
    if size.value != rows * dtype.itemsize or (size.value and address.value is None):
        raise RuntimeError("native writable output has an invalid size or address")
    if not rows:
        return np.empty(0, dtype=dtype)
    storage = (c.c_ubyte * size.value).from_address(address.value)
    context.lib.ma_writable_buffer_retain(handle)
    finalizer = None
    try:
        finalizer = weakref.finalize(storage, _release_writable,
                                    context.lib.ma_writable_buffer_release, handle, context.pid)
        # A view can still be read by an earlier-registered atexit callback.
        # Only backing-object destruction releases it; process teardown can
        # reclaim any genuinely live output after all user callbacks finish.
        finalizer.atexit = False
    except BaseException:
        if finalizer is None:
            context.lib.ma_writable_buffer_release(handle)
        else:
            finalizer()
        raise
    return np.frombuffer(storage, dtype=dtype, count=rows)


def _fused_pandas_join(context, probe, build, columns, names):
    writable = getattr(context.lib, "ma_chunked_inner_gather_i32_writable", None)
    native = writable or context.lib.ma_chunked_inner_gather_i32
    with ExitStack() as resources:
        left = _acquire(context, resources, probe)
        right = _acquire(context, resources, build)
        handles = [left if side == 0 and _same_values(array, probe)
                   else _acquire(context, resources, array) for side, _, array in columns]
        arguments = (context.handle, left, right, min(2 * len(build) + 1, 1 << 31),
                     (c.c_void_p * len(handles))(*handles),
                     (c.c_uint32 * len(handles))(*(side for side, _, _ in columns)),
                     len(handles), f.GPU)
        if writable:
            rows, buffers = c.c_uint64(), (c.c_void_p * len(handles))()
            status = native(*arguments, c.byref(rows), buffers)
        else:
            out = c.c_void_p()
            status = native(*arguments, c.byref(out))
        if status:
            try:
                context.check(status)
            except NativeError as error:
                if status == f.ENOTSUP and str(error).endswith(": " + _RANGE):
                    return None
                raise
        if writable:
            # Every slot is owned immediately, including when constructing a
            # Python owner fails. Each NumPy view retains an additional ref.
            try:
                data = {}
                for name, (_, categorical, array), handle in zip(names, columns, buffers):
                    values = _writable_numpy(context, handle, array.type.to_pandas_dtype(), rows.value)
                    data[name] = (sys.modules["pandas"].Categorical.from_codes(values, dtype=categorical)
                                  if categorical is not None else values)
                return sys.modules["pandas"].DataFrame(data, columns=names, copy=False)
            finally:
                for handle in buffers:
                    context.lib.ma_writable_buffer_release(handle)
        resources.callback(context.release, "table", out.value)
        data = {}
        for i, (name, (_, categorical, _)) in enumerate(zip(names, columns)):
            chunked, column = c.c_void_p(), c.c_void_p()
            context.check(context.lib.ma_table_get_column(out, i, c.byref(chunked)))
            try:
                context.check(context.lib.ma_chunked_get_chunk(chunked, 0, c.byref(column)))
                try:
                    array = context.export_column(column.value)
                finally:
                    context.release("column", column.value)
            finally:
                context.release("chunked", chunked.value)
            # Native storage remains immutable. One sequential copy gives
            # pandas writable outputs without a CPU indexed payload gather.
            values = array.to_numpy(zero_copy_only=True).copy()
            data[name] = (sys.modules["pandas"].Categorical.from_codes(values, dtype=categorical)
                          if categorical is not None else values)
        return sys.modules["pandas"].DataFrame(data, columns=names, copy=False)


def _lookup(context, probe, build, route):
    narrow = getattr(context.lib, "ma_chunked_left_lookup_i32", None)
    use_narrow = narrow is not None and probe.type == build.type == pa.int32()
    if not use_narrow:
        probe, build = probe.cast(pa.int64()), build.cast(pa.int64())
    with ExitStack() as resources:
        left = _acquire(context, resources, probe)
        right = _acquire(context, resources, build)
        out = c.c_void_p()
        if use_narrow:
            cardinality = min(2 * len(build) + 1, 1 << 31)
            status = narrow(context.handle, left, right, cardinality, route, c.byref(out))
            if status == f.ENOTSUP:
                try:
                    context.check(status)
                except NativeError as error:
                    if not str(error).endswith(": " + _RANGE):
                        raise
                # Retry from the imported snapshots, including their nulls.
                probe = context.export_chunked(left, pa.int32()).cast(pa.int64())
                build = context.export_chunked(right, pa.int32()).cast(pa.int64())
                left = _acquire(context, resources, probe)
                right = _acquire(context, resources, build)
                use_narrow = False
            else:
                context.check(status)
        if not use_narrow:
            context.check(context.lib.ma_chunked_left_lookup_i64(context.handle, left, right,
                                                                 route, c.byref(out)))
        resources.callback(context.release, "column", out.value)
        return context.export_column(out.value)


def _names(left, right, on, suffixes):
    if any(not isinstance(name, str) for name in (*left, *right)):
        raise TypeError("join columns must have string names")
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError("join columns must have unique names")
    if not isinstance(on, str):
        raise TypeError("on must be a single column name")
    if on not in left or on not in right:
        raise KeyError(on)
    if (not isinstance(suffixes, (list, tuple)) or len(suffixes) != 2
            or any(s is not None and not isinstance(s, str) for s in suffixes)):
        raise ValueError("suffixes must be two strings or None")
    payloads = [name for name in right if name != on]
    overlap = set(left) & set(payloads)
    lhs = [name + (suffixes[0] or "") if name in overlap else name for name in left]
    rhs = [name + (suffixes[1] or "") if name in overlap else name for name in payloads]
    if len(set(lhs + rhs)) != len(lhs + rhs):
        raise ValueError("suffixes produce duplicate output column names")
    return payloads, lhs, rhs


def _pandas_join(left, right, payloads, names, left_rows, right_rows, missing):
    import pandas as pd

    selected = left.copy(deep=False) if left_rows is None else left.take(left_rows)
    selected = selected.reset_index(drop=True)
    selected.columns = names[:len(left.columns)]
    gathered = {out: right[name].array.take(right_rows, allow_fill=missing)
                for name, out in zip(payloads, names[len(left.columns):])}
    values = pd.DataFrame(gathered, index=pd.RangeIndex(len(right_rows)), copy=False)
    return pd.concat([selected, values], axis=1)


def _arrow_join(left, right, payloads, names, left_rows, positions):
    if not isinstance(left, pa.Table):
        left = pa.Table.from_pandas(left, preserve_index=False)
    if not isinstance(right, pa.Table):
        right = pa.Table.from_pandas(right, preserve_index=False)
    selected = left if left_rows is None else left.take(pa.array(left_rows))
    gathered = right.select(payloads).take(positions)
    fields = [field.with_name(name) for field, name in zip(left.schema, names[:len(left.columns)])]
    fields += [right.schema.field(source).with_name(name).with_nullable(True)
               for source, name in zip(payloads, names[len(left.columns):])]
    metadata = dict(left.schema.metadata or {})
    metadata.pop(b"pandas", None)
    return pa.Table.from_arrays([*selected.columns, *gathered.columns],
                                schema=pa.schema(fields, metadata=metadata or None))


def join_unique(left, right, on, *, how="inner", suffixes=("_x", "_y"),
                execution=None, output="arrow"):
    """Join on one integer or string key with unique right keys.

    Accept pandas frames, Arrow tables or Arrow table streams. Choose inner
    or left joining. Null keys match null keys. Repeated right keys, including
    repeated nulls, raise NativeError with ENOTSUP. The result follows left
    row order, with overlapping payload names suffixed and the key kept once.
    Key and payload categories retain their source dictionaries, including
    when the two sides use different categories. Integer keys may mix int32
    and int64. Floating and composite keys are outside this API's domain.

    Each call imports fresh key snapshots. Eligible pandas inner joins also
    snapshot fixed-width payloads, compact matching rows on the GPU and gather
    all columns in one GPU dispatch. New native libraries transfer private,
    completed output buffers directly to writable pandas storage; older
    libraries copy immutable Arrow outputs. Other joins gather payloads with
    pandas or Arrow.
    output="pandas" returns a DataFrame with a fresh RangeIndex. A left join
    can share its left payload storage, as ordinary pandas/Arrow operations do.
    """
    if how not in ("inner", "left"):
        raise ValueError("how must be 'inner' or 'left'")
    if output not in ("arrow", "pandas"):
        raise ValueError("output must be 'arrow' or 'pandas'")
    left, left_names = _source(left)
    right, right_names = _source(right)
    payloads, lhs, rhs = _names(left_names, right_names, on, suffixes)
    if len(left) >= 1 << 32 or len(right) >= 1 << 32:
        raise NativeError(f.ENOTSUP, "joins support fewer than 2**32 rows per side")
    context = get_context()
    route = execution_route(context, execution)
    names = lhs + rhs
    with context.lock:
        direct = _pandas_keys(left, right, on)
        probe, build = direct if direct is not None else _keys(_column(left, on), _column(right, on))
        if (how == "inner" and output == "pandas" and context.metal and route != f.CPU
                and probe.type == build.type == pa.int32()
                and not isinstance(left, pa.Table) and not isinstance(right, pa.Table)
                and hasattr(context.lib, "ma_chunked_inner_gather_i32")):
            columns = _fixed_payloads(left, right, payloads)
            if columns is not None:
                result = _fused_pandas_join(context, probe, build, columns, names)
                if result is not None:
                    return result
        positions = _lookup(context, probe, build, route)
    rows = np.empty(0, dtype=np.int64)
    if len(positions):
        rows = np.frombuffer(positions.buffers()[1], dtype=np.int64, count=len(positions),
                             offset=positions.offset * 8)
    left_rows = np.flatnonzero(rows >= 0) if how == "inner" and positions.null_count else None
    if left_rows is not None:
        positions = positions.take(pa.array(left_rows))
        rows = rows[left_rows]
    if output == "pandas" and not isinstance(left, pa.Table) and not isinstance(right, pa.Table):
        return _pandas_join(left, right, payloads, names, left_rows, rows, positions.null_count != 0)
    result = _arrow_join(left, right, payloads, names, left_rows, positions)
    return result.to_pandas() if output == "pandas" else result
