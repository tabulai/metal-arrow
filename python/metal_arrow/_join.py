"""Relational joins lowered onto ma_table_join, ma_table_join_indexers and ma_table_join_writable (ABI v1)."""

from contextlib import ExitStack
import ctypes as c
import os
import sys
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _ffi as f
from ._context import NativeError, execution_route, get_context
from .relational import (
    _OUTPUT_MODES,
    _acquire,
    _borrow_context,
    _category_codes,
    _export_native_table,
    _index,
    _label_snapshot,
    _named_table,
    _native,
    _resident_table_cls,
    _table,
    _table_column_array,
    _use_native_fn,
)

_JOIN_KINDS = {
    "inner": f.JOIN_INNER,
    "left": f.JOIN_LEFT,
    "semi": f.JOIN_SEMI,
    "anti": f.JOIN_ANTI,
}

_NULL_MODES = {
    "match": f.NULL_KEYS_MATCH,
    "never": f.NULL_KEYS_NEVER,
}

_UNIQUENESS_MODES = {
    "any": f.JOIN_BUILD_ANY,
    "build_unique": f.JOIN_BUILD_UNIQUE,
}


def join(left, right, on, *, right_on=None, how="inner", null_keys="never",
         uniqueness="any", suffixes=("_x", "_y"),
         max_output_rows=0, execution=None, output="arrow"):
    """Join two tables or DataFrames via ABI v1 ma_table_join."""
    if how not in _JOIN_KINDS:
        raise ValueError("how must be 'inner', 'left', 'semi' or 'anti'")
    if null_keys not in _NULL_MODES:
        raise ValueError("null_keys must be 'match' or 'never'")
    if uniqueness not in _UNIQUENESS_MODES:
        raise ValueError("uniqueness must be 'any' or 'build_unique'")
    if output not in _OUTPUT_MODES:
        raise ValueError("output must be 'arrow', 'pandas', 'metal' or 'table'")
    if (not isinstance(suffixes, (list, tuple)) or len(suffixes) != 2
            or any(s is not None and not isinstance(s, str) for s in suffixes)):
        raise ValueError("suffixes must be two strings or None")

    lhs_keys = [on] if isinstance(on, str) else list(on)
    rhs_keys = lhs_keys if right_on is None else ([right_on] if isinstance(right_on, str) else list(right_on))
    if not lhs_keys or len(lhs_keys) != len(rhs_keys):
        raise ValueError("on and right_on must specify the same positive number of key columns")

    ResidentTable = _resident_table_cls()
    if isinstance(left, ResidentTable) or isinstance(right, ResidentTable) or output in ("metal", "table"):
        context = (
            left._context if isinstance(left, ResidentTable)
            else (right._context if isinstance(right, ResidentTable) else get_context())
        )
        if isinstance(left, ResidentTable) and left._context is context:
            l_res = left
        else:
            lt = _table(left)
            meta = dict(lt.schema.metadata or {})
            meta.pop(b"pandas", None)
            l_res = ResidentTable._from_arrow_table(context, lt.replace_schema_metadata(meta or None))
        if isinstance(right, ResidentTable) and right._context is context:
            r_res = right
        else:
            r_res = ResidentTable._from_arrow_table(context, _table(right))
        res_tbl = l_res.join(
            r_res, on, right_on=right_on, how=how, null_keys=null_keys,
            uniqueness=uniqueness, suffixes=suffixes, max_output_rows=max_output_rows,
            execution=execution,
        )
        if output in ("metal", "table"):
            return res_tbl
        return res_tbl.to_pandas() if output == "pandas" else res_tbl.to_arrow()

    left_tbl, right_tbl = _table(left), _table(right)
    left_names = [field.name for field in left_tbl.schema]
    right_names = [field.name for field in right_tbl.schema]
    if len(set(left_names)) != len(left_names) or len(set(right_names)) != len(right_names):
        raise ValueError("join tables must have unique column names")
    lk_indices = [_index(left_tbl, nm) for nm in lhs_keys]
    rk_indices = [_index(right_tbl, nm) for nm in rhs_keys]
    if len(set(lk_indices)) != len(lk_indices) or len(set(rk_indices)) != len(rk_indices):
        raise ValueError("join key columns must be distinct on each side")

    opts = f.JoinOptions(
        struct_size=c.sizeof(f.JoinOptions),
        abi_version=f.ARROW_ABI_VERSION,
        kind=_JOIN_KINDS[how],
        null_keys=_NULL_MODES[null_keys],
        uniqueness=_UNIQUENESS_MODES[uniqueness],
        flags=0,
        max_output_rows=int(max_output_rows),
    )
    context = get_context()
    route = execution_route(context, execution)
    native = _native(context, "ma_table_join")
    with _borrow_context(context) as ctx_h, ExitStack() as resources:
        ctx_handle = ctx_h or context.handle
        l_handles = [_acquire(context, resources, col) for col in left_tbl.columns]
        r_handles = [_acquire(context, resources, col) for col in right_tbl.columns]
        l_native = _named_table(context, resources, l_handles, left_names, left_tbl.num_rows)
        r_native = _named_table(context, resources, r_handles, right_names, right_tbl.num_rows)
        lsuf = (suffixes[0] or "").encode()
        rsuf = (suffixes[1] or "").encode()
        if _use_native_fn(context, "ma_table_join"):
            st, err, out_h_val = context._native.table_join(
                ctx_handle, l_native, r_native, lk_indices, rk_indices, lsuf, rsuf, bytes(opts), route
            )
            context._raise_status(st, err)
        else:
            c_lk = (c.c_int64 * len(lk_indices))(*lk_indices)
            c_rk = (c.c_int64 * len(rk_indices))(*rk_indices)
            out_handle = c.c_void_p()
            context.check(native(ctx_handle, l_native, r_native, c_lk, c_rk, len(lk_indices),
                                 lsuf, rsuf, c.byref(opts), route, c.byref(out_handle)))
            out_h_val = out_handle.value
        resources.callback(context.release, "table", out_h_val)
        meta = dict(left_tbl.schema.metadata or {})
        meta.pop(b"pandas", None)
        result = _export_native_table(context, out_h_val, meta or None)
    return result.to_pandas() if output == "pandas" else result


# -- join_unique (retains independent category alignment & writable pandas leases) --

def _align_categories(probe, left_labels, build, right_labels):
    domain = len(left_labels) + len(right_labels)
    if domain < 1 << 31 and domain <= 2 * len(build) + 1:
        mapping = pc.index_in(right_labels, value_set=left_labels)
        absent = pa.array(np.arange(len(right_labels), dtype=np.int32) + len(left_labels))
        mapping = pc.if_else(pc.is_null(mapping), absent, mapping)
        return probe, pc.take(mapping, build)
    mapping = pc.fill_null(pc.index_in(left_labels, value_set=right_labels), len(right_labels))
    return pc.take(mapping, probe), build


def _pandas_keys(left, right, on):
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
            return None
        dictionary = _label_snapshot(pd, column.cat.categories, column.cat.ordered, "arrow")
        if dictionary is None:
            return None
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
    probe = pc.index_in(left.cast(pa.large_string()), value_set=labels)
    probe = pc.fill_null(probe, absent)
    if left.null_count:
        probe = pc.if_else(pc.is_null(left), pa.scalar(None, pa.int32()), probe)
    return probe, build


def _fixed_payloads(left, right, payloads):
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
        array = pa.array(values, from_pandas=False)
        result.append((side, source.dtype if categorical else None, pa.chunked_array([array])))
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
    if getpid() == pid:
        release(handle)


def _writable_numpy(context, handle, dtype, rows):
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
        finalizer.atexit = False
    except BaseException:
        if finalizer is None:
            context.lib.ma_writable_buffer_release(handle)
        else:
            finalizer()
        raise
    return np.frombuffer(storage, dtype=dtype, count=rows)


def _fused_pandas_join(context, probe, build, left_cols, right_payload_cols, on, names):
    k_pos = [name for name, _, _ in left_cols].index(on)
    shares_key = _same_values(left_cols[k_pos][2], probe)
    if not shares_key and probe.null_count > 0 and build.null_count > 0:
        return None
    if not shares_key and (1 + len(left_cols) + len(right_payload_cols)) > 32:
        return None

    writable = getattr(context.lib, "ma_table_join_writable", None)
    table_join = getattr(context.lib, "ma_table_join", None)
    if writable is None and table_join is None:
        return None

    with ExitStack() as resources:
        probe_h = _acquire(context, resources, probe)
        build_h = _acquire(context, resources, build)
        l_handles = [
            probe_h if (i == k_pos and shares_key) else _acquire(context, resources, arr)
            for i, (_, _, arr) in enumerate(left_cols)
        ]
        r_handles = [_acquire(context, resources, arr) for _, _, arr in right_payload_cols]

        if shares_key:
            left_table_handles = l_handles
            left_key_idx = k_pos
            drop_first = False
        else:
            left_table_handles = [probe_h, *l_handles]
            left_key_idx = 0
            drop_first = True

        right_table_handles = [build_h, *r_handles]
        l_names = [f"__l{i}" for i in range(len(left_table_handles))]
        r_names = ["__rk", *(f"__r{i}" for i in range(len(r_handles)))]
        l_native = _named_table(context, resources, left_table_handles, l_names, len(probe))
        r_native = _named_table(context, resources, right_table_handles, r_names, len(build))

        c_lk, c_rk = c.c_int64(left_key_idx), c.c_int64(0)
        opts = f.JoinOptions(
            struct_size=c.sizeof(f.JoinOptions),
            abi_version=f.ARROW_ABI_VERSION,
            kind=f.JOIN_INNER,
            null_keys=f.NULL_KEYS_MATCH,
            uniqueness=f.JOIN_BUILD_UNIQUE,
            flags=0,
            max_output_rows=0,
        )
        all_specs = [*(spec for _, spec, _ in left_cols), *(spec for _, spec, _ in right_payload_cols)]
        all_arrays = [*(arr for _, _, arr in left_cols), *(arr for _, _, arr in right_payload_cols)]

        if writable is not None:
            num_leases = len(left_table_handles) + len(r_handles)
            out_rows = c.c_int64()
            leases = (c.c_void_p * num_leases)()
            status = writable(context.handle, l_native, r_native, c.byref(c_lk), c.byref(c_rk), 1,
                              b"_x", b"_y", c.byref(opts), f.GPU, None, leases, num_leases, c.byref(out_rows))
            context.check(status)
            try:
                selected_leases = leases[1:] if drop_first else leases[:]
                data = {}
                for name, categorical, array, lease in zip(names, all_specs, all_arrays, selected_leases):
                    values = _writable_numpy(context, lease, array.type.to_pandas_dtype(), out_rows.value)
                    data[name] = (sys.modules["pandas"].Categorical.from_codes(values, dtype=categorical)
                                  if categorical is not None else values)
                return sys.modules["pandas"].DataFrame(data, columns=names, copy=False)
            finally:
                for lease in leases:
                    context.lib.ma_writable_buffer_release(lease)

        out = c.c_void_p()
        context.check(table_join(context.handle, l_native, r_native, c.byref(c_lk), c.byref(c_rk), 1,
                                 b"_x", b"_y", c.byref(opts), f.GPU, c.byref(out)))
        resources.callback(context.release, "table", out.value)
        start = 1 if drop_first else 0
        data = {}
        for i, (name, categorical) in enumerate(zip(names, all_specs)):
            array = _table_column_array(context, out.value, start + i)
            values = array.to_numpy(zero_copy_only=True).copy()
            data[name] = (sys.modules["pandas"].Categorical.from_codes(values, dtype=categorical)
                          if categorical is not None else values)
        return sys.modules["pandas"].DataFrame(data, columns=names, copy=False)


def _right_left_payloads(right, payloads):
    if not payloads or len(payloads) > 32:
        return None
    pd = sys.modules["pandas"]
    result = []
    for name in payloads:
        source = right[name]
        categorical = isinstance(source.dtype, pd.CategoricalDtype)
        dtype = source.array.codes.dtype if categorical else source.dtype
        if not isinstance(dtype, np.dtype) or not dtype.isnative:
            return None
        if categorical:
            if dtype.kind != "i" or dtype.itemsize not in (1, 2, 4, 8):
                return None
            token = "m1"
            values = source.array.codes
        elif dtype.kind == "f" and dtype.itemsize in (4, 8):
            token = "nan"
            values = source.to_numpy(copy=False)
        elif dtype.kind in "iu" and dtype.itemsize in (1, 2, 4):
            token = "f64"
            values = source.to_numpy(copy=False)
        else:
            return None
        array = pa.array(values, from_pandas=False)
        result.append((name, source.dtype if categorical else None, token, pa.chunked_array([array])))
    return result


def _table_with_metadata(context, resources, handles, names, rows, metadata):
    named = _named_table(context, resources, handles, names, rows)
    cols, fields = [], []
    for i in range(len(handles)):
        ch = c.c_void_p()
        context.check(context.lib.ma_table_get_column(named, i, c.byref(ch)))
        resources.callback(context.release, "chunked", ch.value)
        sc = f.ArrowSchema()
        context.check(context.lib.ma_chunked_export_schema(ch.value, c.byref(sc)))
        try:
            fields.append(pa.Field._import_from_c(c.addressof(sc)))
        finally:
            f.release_export(sc)
        cols.append(ch.value)
    root_sc = f.ArrowSchema()
    pa.schema(fields, metadata=metadata)._export_to_c(c.addressof(root_sc))
    out = c.c_void_p()
    try:
        context.check(context.lib.ma_table_create(
            context.handle, c.byref(root_sc),
            (c.c_void_p * len(cols))(*cols), len(cols), rows, c.byref(out)))
    finally:
        f.release_export(root_sc)
    resources.callback(context.release, "table", out.value)
    return out.value


def _fused_pandas_left_join(context, left, probe, build, right_specs, names, route):
    """H6: Right-only writable-lease LEFT join gather keeping left columns pandas CoW."""
    writable = getattr(context.lib, "ma_table_join_writable", None)
    if writable is None:
        return None
    pd = sys.modules["pandas"]
    n_left = len(left.columns)
    fill_meta = ",".join(tok for _, _, tok, _ in right_specs).encode()
    with ExitStack() as resources:
        probe_h = _acquire(context, resources, probe)
        build_h = _acquire(context, resources, build)
        r_handles = [_acquire(context, resources, arr) for _, _, _, arr in right_specs]
        l_native = _table_with_metadata(
            context, resources, [probe_h], ["__lk"], len(probe), {b"ma:skip_left_leases": b"1"})
        r_names = ["__rk", *(f"__r{i}" for i in range(len(r_handles)))]
        r_native = _table_with_metadata(
            context, resources, [build_h, *r_handles], r_names, len(build), {b"ma:left_fill": fill_meta})
        c_lk, c_rk = c.c_int64(0), c.c_int64(0)
        opts = f.JoinOptions(
            struct_size=c.sizeof(f.JoinOptions),
            abi_version=f.ARROW_ABI_VERSION,
            kind=f.JOIN_LEFT,
            null_keys=f.NULL_KEYS_MATCH,
            uniqueness=f.JOIN_BUILD_UNIQUE,
            flags=0,
            max_output_rows=0,
        )
        num_leases = 1 + len(r_handles)
        leases = (c.c_void_p * num_leases)()
        out_rows = c.c_int64()
        out_schema_c = f.ArrowSchema()
        try:
            status = writable(
                context.handle, l_native, r_native, c.byref(c_lk), c.byref(c_rk), 1,
                b"_x", b"_y", c.byref(opts), route, c.byref(out_schema_c),
                leases, num_leases, c.byref(out_rows))
            context.check(status)
        except NativeError as err:
            if err.status == f.ENOTSUP and "unique build keys" not in str(err):
                return None
            raise
        try:
            try:
                out_schema = pa.Schema._import_from_c(c.addressof(out_schema_c))
            finally:
                f.release_export(out_schema_c)
            gathered = {}
            nrows = out_rows.value
            for j, ((_, categorical, _, _), out_name) in enumerate(zip(right_specs, names[n_left:])):
                field = out_schema.field(1 + j)
                values = _writable_numpy(context, leases[1 + j], field.type.to_pandas_dtype(), nrows)
                gathered[out_name] = (
                    pd.Categorical.from_codes(values, dtype=categorical, validate=False)
                    if categorical is not None else values
                )
        finally:
            for lease in leases:
                if lease:
                    context.lib.ma_writable_buffer_release(lease)
    selected = left.copy(deep=False).reset_index(drop=True)
    selected.columns = names[:n_left]
    rhs_df = pd.DataFrame(gathered, index=pd.RangeIndex(nrows), copy=False)
    return pd.concat([selected, rhs_df], axis=1)


def _lookup(context, probe, build, route):
    lookup = _native(context, "ma_table_join_indexers")
    with ExitStack() as resources:
        left = _acquire(context, resources, probe)
        right = _acquire(context, resources, build)
        left_table = context.table_create([left], len(probe))
        resources.callback(context.release, "table", left_table)
        right_table = context.table_create([right], len(build))
        resources.callback(context.release, "table", right_table)
        key_idx = c.c_int64(0)
        opts = f.JoinOptions(
            struct_size=c.sizeof(f.JoinOptions),
            abi_version=f.ARROW_ABI_VERSION,
            kind=f.JOIN_LEFT,
            null_keys=f.NULL_KEYS_MATCH,
            uniqueness=f.JOIN_BUILD_UNIQUE,
            flags=0,
            max_output_rows=0,
        )
        out = f.JoinIndexersResult()
        context.check(lookup(context.handle, left_table, right_table, c.byref(key_idx), c.byref(key_idx), 1,
                             c.byref(opts), route, c.byref(out)))
        if out.left_indices:
            resources.callback(context.release, "column", out.left_indices)
        resources.callback(context.release, "column", out.right_indices)
        return context.export_column(out.right_indices)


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
    """Join on one integer or string key with unique right keys."""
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
    with _borrow_context(context):
        direct = _pandas_keys(left, right, on)
        probe, build = direct if direct is not None else _keys(_column(left, on), _column(right, on))
        if (how == "inner" and output == "pandas" and context.metal and route != f.CPU
                and probe.type == build.type and probe.type in (pa.int32(), pa.int64())
                and not isinstance(left, pa.Table) and not isinstance(right, pa.Table)):
            columns = _fixed_payloads(left, right, payloads)
            if columns is not None:
                n_left = len(left_names)
                left_cols = [(nm, cat, arr) for nm, (_, cat, arr) in zip(left_names, columns[:n_left])]
                right_cols = [(nm, cat, arr) for nm, (_, cat, arr) in zip(payloads, columns[n_left:])]
                result = _fused_pandas_join(context, probe, build, left_cols, right_cols, on, names)
                if result is not None:
                    return result
        if (how == "left" and output == "pandas" and payloads
                and not isinstance(left, pa.Table) and not isinstance(right, pa.Table)):
            right_specs = _right_left_payloads(right, payloads)
            if right_specs is not None:
                result = _fused_pandas_left_join(context, left, probe, build, right_specs, names, route)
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
