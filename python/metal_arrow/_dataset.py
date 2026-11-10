"""Lazy Dataset scanner with column projection pushdown, Parquet row-group predicate
pushdown, and resident Metal pipeline execution."""

from collections.abc import Mapping, Sequence
import math
from numbers import Integral, Real
import os
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.dataset as pa_ds

from ._aggregate import _group_keys, _parse_aggregates
from ._context import get_context
from ._table import (
    Column,
    Table,
    _is_expr_like,
    _normalize_agg_mapping,
    _parse_select_items,
    _parse_with_columns_items,
    from_pandas,
    from_polars,
    table as make_table,
)
from .relational import Expr, _BINARY_OPS, _COMPARISONS, _UNARY_OPS

__all__ = ["Dataset", "DatasetGroupBy", "dataset"]


def _normalize_format(fmt, path_hint=None):
    if fmt is not None:
        key = str(fmt).lower().strip()
        if key in ("parquet", "pq"):
            return "parquet"
        if key in ("ipc", "arrow", "feather"):
            return "ipc"
        if key in ("csv", "tsv"):
            return "csv"
        return fmt

    if path_hint is None:
        return "parquet"

    candidates = [path_hint] if isinstance(path_hint, (str, os.PathLike)) else list(path_hint)
    for item in candidates:
        p = Path(item)
        suf = p.suffix.lower()
        if suf in (".parquet", ".pq"):
            return "parquet"
        if suf in (".feather", ".arrow", ".ipc"):
            return "ipc"
        if suf in (".csv", ".tsv"):
            return "csv"
        if p.is_dir():
            for child in p.rglob("*"):
                if child.is_file() and not child.name.startswith("."):
                    csuf = child.suffix.lower()
                    if csuf in (".parquet", ".pq"):
                        return "parquet"
                    if csuf in (".feather", ".arrow", ".ipc"):
                        return "ipc"
                    if csuf in (".csv", ".tsv"):
                        return "csv"
    return "parquet"


def _expr_referenced_columns(expr) -> set[str]:
    """Extract all input column names referenced by an Expr, tuple AST, or column name."""
    out = set()

    def visit(node):
        if isinstance(node, Expr):
            node = node._ast
        if isinstance(node, str):
            out.add(node)
            return
        if isinstance(node, (bool, Integral, Real)) or node is None:
            return
        if isinstance(node, (tuple, list)) and node:
            tag = node[0]
            if tag == "col" and len(node) == 2 and isinstance(node[1], str):
                out.add(node[1])
                return
            if tag == "lit" and len(node) == 2:
                return
            if tag == "if_else" and len(node) == 4:
                visit(node[1])
                visit(node[2])
                visit(node[3])
                return
            if tag == "coalesce" and len(node) == 3:
                visit(node[1])
                visit(node[2])
                return
            if isinstance(tag, str) and tag in _UNARY_OPS and len(node) == 2:
                visit(node[1])
                return
            if isinstance(tag, str) and tag in _BINARY_OPS and len(node) == 3:
                visit(node[1])
                visit(node[2])
                return
            if len(node) == 3 and isinstance(node[1], str) and node[1] in _BINARY_OPS:
                visit(node[0])
                visit(node[2])
                return

    visit(expr)
    return out


def _extract_col_or_lit(node):
    """Return ('col', name) or ('lit', scalar) or None."""
    if isinstance(node, Expr):
        node = node._ast
    if isinstance(node, str):
        return ("col", node)
    if isinstance(node, (bool, Integral, Real)) and not isinstance(node, str):
        return ("lit", node)
    if isinstance(node, (tuple, list)) and len(node) == 2:
        if node[0] == "col" and isinstance(node[1], str):
            return ("col", node[1])
        if node[0] == "lit" and isinstance(node[1], (bool, Integral, Real)) and not isinstance(node[1], str):
            return ("lit", node[1])
    return None


_FLIP_CMP = {
    "==": "==", "eq": "==",
    "!=": "!=", "ne": "!=",
    "<": ">", "lt": ">",
    "<=": ">=", "le": ">=",
    ">": "<", "gt": "<",
    ">=": "<=", "ge": "<=",
}

_NORM_CMP = {
    "==": "==", "eq": "==",
    "!=": "!=", "ne": "!=",
    "<": "<", "lt": "<",
    "<=": "<=", "le": "<=",
    ">": ">", "gt": ">",
    ">=": ">=", "ge": ">=",
}


def _apply_ds_cmp(field_expr, op_str: str, val):
    if op_str == "==":
        return field_expr == val
    if op_str == "!=":
        return field_expr != val
    if op_str == "<":
        return field_expr < val
    if op_str == "<=":
        return field_expr <= val
    if op_str == ">":
        return field_expr > val
    if op_str == ">=":
        return field_expr >= val
    return None


def _scalar_compatible_with_field(pa_type: pa.DataType, val) -> bool:
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return False
    if pa.types.is_boolean(pa_type):
        return isinstance(val, bool)
    if isinstance(val, bool):
        return False
    if pa.types.is_signed_integer(pa_type):
        if isinstance(val, Integral):
            iv = int(val)
            # Keep within int64 so Arrow C++ expression binding never overflows
            return -(1 << 63) <= iv <= (1 << 63) - 1
        return isinstance(val, Real)
    if pa.types.is_unsigned_integer(pa_type):
        if pa_type == pa.uint64():
            # Metal requires explicit cast for mixed signed int64 literal + uint64
            return False
        if isinstance(val, Integral):
            iv = int(val)
            return -(1 << 63) <= iv <= (1 << 63) - 1
        return isinstance(val, Real)
    if pa.types.is_floating(pa_type):
        return isinstance(val, (Integral, Real))
    return False


def _translate_expr_to_pa_ds(expr, base_schema: pa.Schema | None):
    """Translate a sound subset of Expr / tuple ASTs into pyarrow.dataset.Expression."""
    if base_schema is None:
        return None
    if isinstance(expr, Expr):
        expr = expr._ast
    if isinstance(expr, str):
        matches = base_schema.get_all_field_indices(expr)
        if len(matches) != 1 or not pa.types.is_boolean(base_schema.field(matches[0]).type):
            return None
        return pa_ds.field(expr) == True  # noqa: E712

    if not isinstance(expr, (tuple, list)) or not expr:
        return None

    tag = expr[0]
    if tag == "col" and len(expr) == 2 and isinstance(expr[1], str):
        return _translate_expr_to_pa_ds(expr[1], base_schema)

    if isinstance(tag, str) and len(expr) == 2:
        if tag == "is_null":
            sub = _extract_col_or_lit(expr[1])
            if sub and sub[0] == "col" and len(base_schema.get_all_field_indices(sub[1])) == 1:
                return pa_ds.field(sub[1]).is_null()
            return None
        if tag == "is_valid":
            sub = _extract_col_or_lit(expr[1])
            if sub and sub[0] == "col" and len(base_schema.get_all_field_indices(sub[1])) == 1:
                return pa_ds.field(sub[1]).is_valid()
            return None
        if tag in ("~", "not"):
            inner_ast = expr[1]._ast if isinstance(expr[1], Expr) else expr[1]
            if isinstance(inner_ast, (tuple, list)) and len(inner_ast) == 2:
                if inner_ast[0] == "is_null":
                    return _translate_expr_to_pa_ds(("is_valid", inner_ast[1]), base_schema)
                if inner_ast[0] == "is_valid":
                    return _translate_expr_to_pa_ds(("is_null", inner_ast[1]), base_schema)
            return None

    # Normalize binary (op, lhs, rhs) or (lhs, op, rhs)
    if isinstance(tag, str) and tag in _BINARY_OPS and len(expr) == 3:
        op_tok, lhs_raw, rhs_raw = tag, expr[1], expr[2]
    elif len(expr) == 3 and isinstance(expr[1], str) and expr[1] in _BINARY_OPS:
        op_tok, lhs_raw, rhs_raw = expr[1], expr[0], expr[2]
    else:
        return None

    if op_tok in ("&", "and"):
        left_ds = _translate_expr_to_pa_ds(lhs_raw, base_schema)
        right_ds = _translate_expr_to_pa_ds(rhs_raw, base_schema)
        if left_ds is not None and right_ds is not None:
            return left_ds & right_ds
        # Coarse row-group filter: if one arm of AND is pushable, it remains a sound superset!
        return left_ds if left_ds is not None else right_ds

    if op_tok in ("|", "or"):
        left_ds = _translate_expr_to_pa_ds(lhs_raw, base_schema)
        right_ds = _translate_expr_to_pa_ds(rhs_raw, base_schema)
        if left_ds is not None and right_ds is not None:
            return left_ds | right_ds
        return None

    if op_tok in _NORM_CMP:
        l_leaf = _extract_col_or_lit(lhs_raw)
        r_leaf = _extract_col_or_lit(rhs_raw)
        if l_leaf is None or r_leaf is None:
            return None
        if l_leaf[0] == "col" and r_leaf[0] == "lit":
            col_name, scalar_val, cmp_op = l_leaf[1], r_leaf[1], _NORM_CMP[op_tok]
        elif l_leaf[0] == "lit" and r_leaf[0] == "col":
            col_name, scalar_val, cmp_op = r_leaf[1], l_leaf[1], _FLIP_CMP[op_tok]
        else:
            return None

        matches = base_schema.get_all_field_indices(col_name)
        if len(matches) != 1:
            return None
        f_type = base_schema.field(matches[0]).type
        if not _scalar_compatible_with_field(f_type, scalar_val):
            return None
        py_val = bool(scalar_val) if isinstance(scalar_val, bool) else (
            int(scalar_val) if isinstance(scalar_val, Integral) else float(scalar_val)
        )
        return _apply_ds_cmp(pa_ds.field(col_name), cmp_op, py_val)

    return None


def _translate_filter_where_to_pa_ds(col_name: str, op: str, value, base_schema: pa.Schema | None):
    if base_schema is None or not isinstance(col_name, str) or op not in _COMPARISONS:
        return None
    matches = base_schema.get_all_field_indices(col_name)
    if len(matches) != 1:
        return None
    dtype = base_schema.field(matches[0]).type
    if not pa.types.is_integer(dtype):
        return None
    if isinstance(value, pa.Scalar) and pa.types.is_integer(value.type):
        value = value.as_py()
    if isinstance(value, bool) or not isinstance(value, Integral):
        return None
    scalar = int(value)
    if pa.types.is_signed_integer(dtype):
        lo, hi = -(1 << (dtype.bit_width - 1)), (1 << (dtype.bit_width - 1)) - 1
    else:
        lo, hi = 0, (1 << dtype.bit_width) - 1
    if not lo <= scalar <= hi:
        return None
    return _apply_ds_cmp(pa_ds.field(col_name), op, scalar)


def _extract_order_col_names(order_by) -> set[str]:
    items = (
        [order_by]
        if isinstance(order_by, str)
        or (
            isinstance(order_by, tuple)
            and len(order_by) == 2
            and isinstance(order_by[0], str)
            and (isinstance(order_by[1], bool) or order_by[1] in ("asc", "desc", "ascending", "descending"))
        )
        else list(order_by)
    )
    cols = set()
    for item in items:
        if isinstance(item, str):
            cols.add(item)
        elif isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
            cols.add(item[0])
    return cols


class DatasetGroupBy:
    """Lazy GroupBy builder appending a grouped aggregation stage to a Dataset plan."""

    def __init__(
        self,
        ds_obj: "Dataset",
        by,
        *,
        order="first",
        drop_null_keys=True,
        overflow="checked",
        float_equivalence="numeric",
        max_cardinality=0,
        execution=None,
    ):
        if order not in ("first", "sorted"):
            raise ValueError("order must be 'first' or 'sorted'")
        if overflow not in ("checked", "wrap"):
            raise ValueError("overflow must be 'checked' or 'wrap'")
        if float_equivalence not in ("bitwise", "numeric"):
            raise ValueError("float_equivalence must be 'bitwise' or 'numeric'")
        self._ds = ds_obj
        self._keys = _group_keys(by)
        self._opts = {
            "order": order,
            "drop_null_keys": bool(drop_null_keys),
            "overflow": overflow,
            "float_equivalence": float_equivalence,
            "max_cardinality": int(max_cardinality),
            "execution": execution,
        }

    def agg(self, aggregates=None, *, execution=None, **named_aggregates) -> "Dataset":
        merged = _normalize_agg_mapping(aggregates, named_aggregates, None, self._keys)
        specs, measures, checked_only = _parse_aggregates(self._keys, merged)
        opts = dict(self._opts)
        if execution is not None:
            opts["execution"] = execution
        return self._ds._append_op(("groupby_agg", self._keys, merged, specs, measures, checked_only, opts))

    def _cols_or_default(self, cols, *, numeric_only=True):
        if len(cols) == 1 and isinstance(cols[0], (list, tuple)):
            cols = tuple(cols[0])
        if cols:
            return list(cols)
        cur_schema = self._ds.schema
        key_set = set(self._keys)
        chosen = []
        for fd in cur_schema:
            if fd.name in key_set:
                continue
            if numeric_only:
                if pa.types.is_integer(fd.type) or pa.types.is_floating(fd.type) or pa.types.is_boolean(fd.type):
                    chosen.append(fd.name)
            else:
                chosen.append(fd.name)
        if not chosen:
            raise ValueError("no eligible measure columns available for aggregation")
        return chosen

    def sum(self, *cols) -> "Dataset":
        targets = self._cols_or_default(cols, numeric_only=True)
        return self.agg({c: (c, "sum") for c in targets})

    def mean(self, *cols) -> "Dataset":
        targets = self._cols_or_default(cols, numeric_only=True)
        return self.agg({c: (c, "mean") for c in targets})

    def min(self, *cols) -> "Dataset":
        targets = self._cols_or_default(cols, numeric_only=False)
        return self.agg({c: (c, "min") for c in targets})

    def max(self, *cols) -> "Dataset":
        targets = self._cols_or_default(cols, numeric_only=False)
        return self.agg({c: (c, "max") for c in targets})

    def count(self, *cols) -> "Dataset":
        if len(cols) == 1 and isinstance(cols[0], (list, tuple)):
            cols = tuple(cols[0])
        if cols:
            return self.agg({c: (c, "count") for c in cols})
        out_name = "count"
        key_set = set(self._keys)
        suffix = 1
        while out_name in key_set:
            out_name = f"count_{suffix}"
            suffix += 1
        return self.agg({out_name: ("*", "count_all")})


class Dataset:
    """Lazy relational pipeline with scan column/predicate pushdown and resident Metal execution."""

    def __init__(
        self,
        source_kind: str,
        source_obj,
        base_schema: pa.Schema | None,
        *,
        base_col_names: list[str] | None = None,
        context=None,
        execution=None,
        ops=(),
    ):
        self._kind = source_kind
        self._source = source_obj
        self._base_schema = base_schema
        self._base_col_names = (
            list(base_col_names)
            if base_col_names is not None
            else ([fd.name for fd in base_schema] if base_schema is not None else None)
        )
        self._context = context
        self._execution = execution
        self._ops = tuple(ops)

    def _resolve_context(self):
        return self._context if self._context is not None else get_context()

    def _resolve_exec(self, op_exec, default_exec=None):
        if op_exec is not None:
            return op_exec
        return default_exec if default_exec is not None else self._execution

    def _append_op(self, op) -> "Dataset":
        return Dataset(
            self._kind,
            self._source,
            self._base_schema,
            base_col_names=self._base_col_names,
            context=self._context,
            execution=self._execution,
            ops=(*self._ops, op),
        )

    @property
    def base_schema(self) -> pa.Schema | None:
        return self._base_schema

    @property
    def schema(self) -> pa.Schema:
        if not self._ops and self._base_schema is not None:
            return self._base_schema
        if self._base_schema is not None:
            ctx = self._resolve_context()
            empty_pa = pa.Table.from_batches([], schema=self._base_schema)
            empty_tbl = Table._from_arrow_table(ctx, empty_pa)
            return self._execute_ops(empty_tbl, schema_only=True).schema
        return self.collect().schema

    # -- Lazy Relational Operations -------------------------------------------

    def filter(self, predicate, *, null_selection="drop", overflow="checked", execution=None) -> "Dataset":
        if null_selection not in ("drop", "emit_null"):
            raise ValueError("null_selection must be 'drop' or 'emit_null'")
        if overflow not in ("checked", "wrap"):
            raise ValueError("overflow must be 'checked' or 'wrap'")
        if _is_expr_like(predicate):
            return self._append_op(("filter_expr", predicate, null_selection, overflow, execution))
        return self._append_op(("filter_mask", predicate, null_selection, execution))

    def filter_where(self, column, op, value, *, execution=None) -> "Dataset":
        return self._append_op(("filter_where", column, op, value, execution))

    def project(self, expressions=None, *, overflow="checked", execution=None, **named_exprs) -> "Dataset":
        if overflow not in ("checked", "wrap"):
            raise ValueError("overflow must be 'checked' or 'wrap'")
        merged = {}
        if expressions is not None:
            if not isinstance(expressions, Mapping):
                raise ValueError("expressions must be a mapping from output names to expressions")
            merged.update(expressions)
        merged.update(named_exprs)
        if not merged:
            raise ValueError("expressions must be a non-empty mapping from output names to expressions")
        return self._append_op(("project", merged, overflow, execution))

    def select(self, *cols_or_exprs, **named_exprs) -> "Dataset":
        mapping = _parse_select_items(cols_or_exprs, named_exprs)
        return self._append_op(("project", mapping, "checked", None))

    def with_columns(self, *expressions, overflow="checked", execution=None, **named_exprs) -> "Dataset":
        if overflow not in ("checked", "wrap"):
            raise ValueError("overflow must be 'checked' or 'wrap'")
        merged = _parse_with_columns_items(expressions, named_exprs)
        if not merged:
            return self
        return self._append_op(("with_columns", merged, overflow, execution))

    def join(
        self,
        other,
        on,
        *,
        right_on=None,
        how="inner",
        null_keys="never",
        uniqueness="any",
        suffixes=("_x", "_y"),
        max_output_rows=0,
        execution=None,
    ) -> "Dataset":
        return self._append_op(
            (
                "join",
                other,
                on,
                {
                    "right_on": right_on,
                    "how": how,
                    "null_keys": null_keys,
                    "uniqueness": uniqueness,
                    "suffixes": suffixes,
                    "max_output_rows": max_output_rows,
                    "execution": execution,
                },
            )
        )

    def groupby(
        self,
        *by,
        order="first",
        drop_null_keys=True,
        overflow="checked",
        float_equivalence="numeric",
        max_cardinality=0,
        execution=None,
    ) -> DatasetGroupBy:
        if not by or by == (None,):
            by_arg = None
        elif len(by) == 1 and isinstance(by[0], (list, tuple, str)):
            by_arg = by[0]
        else:
            by_arg = list(by)
        return DatasetGroupBy(
            self,
            by_arg,
            order=order,
            drop_null_keys=drop_null_keys,
            overflow=overflow,
            float_equivalence=float_equivalence,
            max_cardinality=max_cardinality,
            execution=execution,
        )

    def sort_by(self, by, *, ascending=True, nulls="last", execution=None) -> "Dataset":
        return self._append_op(("sort_by", by, ascending, nulls, execution))

    def top_k(
        self,
        k,
        order_by,
        *,
        by=None,
        group_order="first",
        nulls="last",
        float_equivalence="numeric",
        drop_null_keys=True,
        drop_null_order=True,
        max_cardinality=0,
        execution=None,
    ) -> "Dataset":
        return self._append_op(
            (
                "top_k",
                k,
                order_by,
                by,
                {
                    "group_order": group_order,
                    "nulls": nulls,
                    "float_equivalence": float_equivalence,
                    "drop_null_keys": drop_null_keys,
                    "drop_null_order": drop_null_order,
                    "max_cardinality": max_cardinality,
                    "execution": execution,
                },
            )
        )

    def head(self, n: int = 5) -> "Dataset":
        if n < 0:
            raise ValueError("n must be non-negative")
        return self._append_op(("head", int(n)))

    def slice(self, offset: int, length: int = None) -> "Dataset":
        if offset < 0:
            raise ValueError("slice offset must be non-negative")
        if length is not None and length < 0:
            raise ValueError("slice length must be non-negative")
        return self._append_op(("slice", int(offset), None if length is None else int(length)))

    # -- Smart Scan Pushdown Planner ------------------------------------------

    def _plan_pushdown(self, *, terminal_needed: set[str] | None = None):
        """Return (projected_columns: list[str] | None, pushdown_filter: pa_ds.Expression | None)."""
        needed = None if terminal_needed is None else set(terminal_needed)
        base_schema = self._base_schema

        for op in reversed(self._ops):
            kind = op[0]
            if kind == "project":
                _, mapping, _, _ = op
                refs = set()
                for expr_val in mapping.values():
                    refs |= _expr_referenced_columns(expr_val)
                needed = refs
            elif kind == "with_columns":
                _, mapping, _, _ = op
                if needed is not None:
                    refs = set()
                    for expr_val in mapping.values():
                        if _is_expr_like(expr_val) or isinstance(expr_val, str):
                            refs |= _expr_referenced_columns(expr_val)
                    needed = (needed - set(mapping.keys())) | refs
            elif kind == "groupby_agg":
                _, keys, _, _, measures, checked_only, _ = op
                needed = set(keys) | set(measures) | set(checked_only)
            elif kind == "filter_expr":
                _, pred, null_sel, _, _ = op
                if null_sel == "emit_null" and base_schema is not None and not all(fd.nullable for fd in base_schema):
                    needed = None
                elif needed is not None:
                    needed = needed | _expr_referenced_columns(pred)
            elif kind == "filter_where":
                _, col_name, _, _, _ = op
                if needed is not None and isinstance(col_name, str):
                    needed = needed | {col_name}
            elif kind == "filter_mask":
                _, _, null_sel, _ = op
                if null_sel == "emit_null" and base_schema is not None and not all(fd.nullable for fd in base_schema):
                    needed = None
            elif kind == "sort_by":
                _, by, _, _, _ = op
                if needed is not None:
                    needed = needed | _extract_order_col_names(by)
            elif kind == "top_k":
                _, _, order_by, by, _ = op
                if needed is not None:
                    by_cols = set() if by is None else ({by} if isinstance(by, str) else set(by))
                    needed = needed | _extract_order_col_names(order_by) | by_cols
            elif kind == "join":
                # Conservatively read full left schema before join so suffix collision rules match 100%
                needed = None
            elif kind in ("head", "slice"):
                pass

        projected_columns = None
        all_base = self._base_col_names
        if needed is not None and all_base is not None:
            if len(set(all_base)) == len(all_base):
                unknown = needed - set(all_base)
                if not unknown:
                    projected = [nm for nm in all_base if nm in needed]
                    if projected != all_base:
                        projected_columns = projected

        # Leading predicate pushdown onto Parquet/Dataset row-group statistics
        pushdown_filter = None
        if base_schema is not None:
            for op in self._ops:
                kind = op[0]
                if kind == "filter_expr":
                    _, pred, null_sel, _, _ = op
                    if null_sel != "drop":
                        break
                    ds_e = _translate_expr_to_pa_ds(pred, base_schema)
                    if ds_e is not None:
                        pushdown_filter = ds_e if pushdown_filter is None else (pushdown_filter & ds_e)
                elif kind == "filter_where":
                    _, col_name, cmp_op, val, _ = op
                    ds_e = _translate_filter_where_to_pa_ds(col_name, cmp_op, val, base_schema)
                    if ds_e is not None:
                        pushdown_filter = ds_e if pushdown_filter is None else (pushdown_filter & ds_e)
                else:
                    break

        return projected_columns, pushdown_filter

    @property
    def projected_columns(self) -> list[str] | None:
        cols, _ = self._plan_pushdown()
        return cols

    @property
    def pushdown_filter(self):
        _, flt = self._plan_pushdown()
        return flt

    # -- Scan & Execution Engine ----------------------------------------------

    def _scan_base_table(self, projected_columns: list[str] | None, pushdown_filter) -> Table:
        ctx = self._resolve_context()
        if self._kind == "pa_dataset":
            scanner_kwargs = {}
            if projected_columns is not None:
                scanner_kwargs["columns"] = projected_columns
            if pushdown_filter is not None:
                scanner_kwargs["filter"] = pushdown_filter
            scanner = self._source.scanner(**scanner_kwargs)
            reader = scanner.to_reader()
            return Table._from_stream_capsule(ctx, reader.__arrow_c_stream__())

        if self._kind == "ma_table":
            tbl = self._source
            if tbl._context is not ctx:
                tbl = make_table(tbl, context=ctx)
            if projected_columns is not None:
                return tbl.select(*projected_columns) if projected_columns else Table._empty_columns_table(ctx, tbl.num_rows)
            return tbl

        if self._kind == "pa_table":
            pa_tbl = self._source
            if projected_columns is not None:
                if not projected_columns:
                    return Table._empty_columns_table(ctx, pa_tbl.num_rows)
                pa_tbl = pa_tbl.select(projected_columns)
            return make_table(pa_tbl, context=ctx)

        if self._kind == "pl_lazy":
            lf = self._source
            if projected_columns is not None and projected_columns:
                lf = lf.select(projected_columns)
                return from_polars(lf.collect(), context=ctx)
            df = lf.collect()
            if projected_columns is not None and not projected_columns:
                return Table._empty_columns_table(ctx, df.height)
            return from_polars(df, context=ctx)

        if self._kind == "pl_df":
            df = self._source
            if projected_columns is not None:
                if not projected_columns:
                    return Table._empty_columns_table(ctx, df.height)
                df = df.select(projected_columns)
            return from_polars(df, context=ctx)

        if self._kind == "pd_df":
            pdf = self._source
            if projected_columns is not None:
                pdf = pdf[projected_columns]
            return from_pandas(pdf, context=ctx)

        raise TypeError(f"unsupported dataset source kind {self._kind!r}")

    def _execute_ops(self, tbl: Table, *, ops_slice=None, schema_only: bool = False, execution=None) -> Table:
        ops = self._ops if ops_slice is None else ops_slice
        for op in ops:
            kind = op[0]
            if kind == "filter_expr":
                _, pred, null_sel, overflow, ex = op
                tbl = tbl._filter_expr(
                    pred, null_selection=null_sel, overflow=overflow, execution=self._resolve_exec(ex, execution)
                )
            elif kind == "filter_mask":
                _, mask, null_sel, ex = op
                if schema_only:
                    continue
                tbl = tbl.filter(mask, null_selection=null_sel, execution=self._resolve_exec(ex, execution))
            elif kind == "filter_where":
                _, col_name, cmp_op, val, ex = op
                tbl = tbl.filter_where(col_name, cmp_op, val, execution=self._resolve_exec(ex, execution))
            elif kind == "project":
                _, mapping, overflow, ex = op
                tbl = tbl.project(mapping, overflow=overflow, execution=self._resolve_exec(ex, execution))
            elif kind == "with_columns":
                _, mapping, overflow, ex = op
                if schema_only:
                    # Replace non-empty explicit Column/array values with 0-row equivalents
                    adj = {}
                    for k, v in mapping.items():
                        if isinstance(v, Column):
                            adj[k] = v.slice(0, 0)
                        elif isinstance(v, (pa.Array, pa.ChunkedArray)):
                            adj[k] = v.slice(0, 0)
                        else:
                            adj[k] = v
                    mapping = adj
                tbl = tbl.with_columns(mapping, overflow=overflow, execution=self._resolve_exec(ex, execution))
            elif kind == "join":
                _, other, on, kw = op
                rhs = other.collect(execution=execution) if isinstance(other, Dataset) else other
                if schema_only and isinstance(rhs, Table):
                    rhs = rhs.slice(0, 0)
                join_kw = dict(kw)
                join_kw["execution"] = self._resolve_exec(join_kw.get("execution"), execution)
                tbl = tbl.join(rhs, on, **join_kw)
            elif kind == "groupby_agg":
                _, keys, _, specs, measures, checked_only, opts_kw = op
                call_kw = dict(opts_kw)
                call_kw["execution"] = self._resolve_exec(call_kw.get("execution"), execution)
                tbl = tbl._group_aggregate_specs(keys, specs, measures, checked_only, **call_kw)
            elif kind == "sort_by":
                _, by, ascending, nulls, ex = op
                tbl = tbl.sort_by(by, ascending=ascending, nulls=nulls, execution=self._resolve_exec(ex, execution))
            elif kind == "top_k":
                _, k, order_by, by, kw = op
                tk_kw = dict(kw)
                tk_kw["execution"] = self._resolve_exec(tk_kw.get("execution"), execution)
                tbl = tbl.top_k(k, order_by, by=by, **tk_kw)
            elif kind == "head":
                _, n = op
                tbl = tbl.head(n)
            elif kind == "slice":
                _, offset, length = op
                tbl = tbl.slice(offset, length)
            else:
                raise RuntimeError(f"unknown Dataset plan operation {kind!r}")
        return tbl

    # -- Terminal Methods & Arrow Stream Protocol -----------------------------

    def collect(self, *, execution=None) -> Table:
        projected_columns, pushdown_filter = self._plan_pushdown()
        base_tbl = self._scan_base_table(projected_columns, pushdown_filter)
        return self._execute_ops(base_tbl, execution=execution)

    def to_table(self, *, execution=None) -> Table:
        return self.collect(execution=execution)

    def to_arrow(self, *, execution=None) -> pa.Table:
        return self.collect(execution=execution).to_arrow()

    def to_polars(self, *, rechunk: bool = False, execution=None):
        return self.collect(execution=execution).to_polars(rechunk=rechunk)

    def to_pandas(self, *, types_mapper=None, arrow_dtypes: bool = False, execution=None):
        return self.collect(execution=execution).to_pandas(
            types_mapper=types_mapper, arrow_dtypes=arrow_dtypes
        )

    def count(self, predicate=None, *, overflow="checked", execution=None) -> int:
        if not self._ops and predicate is None:
            if self._kind == "pa_dataset":
                return int(self._source.count_rows())
            if self._kind == "ma_table":
                return self._source.num_rows
            if self._kind == "pa_table":
                return self._source.num_rows
            if self._kind == "pl_df":
                return self._source.height
            if self._kind == "pd_df":
                return len(self._source)

        # If predicate is supplied, treat as terminal count over only referenced columns!
        if predicate is not None and _is_expr_like(predicate):
            pred_cols = _expr_referenced_columns(predicate)
            projected_columns, pushdown_filter = self._plan_pushdown(terminal_needed=pred_cols)
            if not self._ops and self._base_schema is not None:
                ds_e = _translate_expr_to_pa_ds(predicate, self._base_schema)
                if ds_e is not None:
                    pushdown_filter = ds_e if pushdown_filter is None else (pushdown_filter & ds_e)
            base_tbl = self._scan_base_table(projected_columns, pushdown_filter)
            mid_tbl = self._execute_ops(base_tbl)
            return mid_tbl.count(predicate, overflow=overflow, execution=self._resolve_exec(execution))

        if predicate is None and self._ops:
            # Optimize terminal .count() when last op is filter_expr: execute as count_expr without materializing!
            last_op = self._ops[-1]
            if last_op[0] == "filter_expr" and last_op[2] == "drop":
                _, pred, _, flt_overflow, flt_exec = last_op
                prefix_ds = Dataset(
                    self._kind,
                    self._source,
                    self._base_schema,
                    base_col_names=self._base_col_names,
                    context=self._context,
                    execution=self._execution,
                    ops=self._ops[:-1],
                )
                return prefix_ds.count(
                    pred,
                    overflow=flt_overflow,
                    execution=execution if execution is not None else flt_exec,
                )

            projected_columns, pushdown_filter = self._plan_pushdown(terminal_needed=set())
            base_tbl = self._scan_base_table(projected_columns, pushdown_filter)
            return self._execute_ops(base_tbl).num_rows

        return self.collect().count(predicate, overflow=overflow, execution=self._resolve_exec(execution))

    def __arrow_c_schema__(self):
        return self.schema.__arrow_c_schema__()

    def __arrow_c_stream__(self, requested_schema=None):
        return self.collect().__arrow_c_stream__(requested_schema=requested_schema)

    def __repr__(self) -> str:
        cols, flt = self._plan_pushdown()
        return (
            f"Dataset(source={self._kind!r}, stages={len(self._ops)}, "
            f"projected_columns={cols!r}, pushdown_filter={flt!r})"
        )


def dataset(source, *, format=None, schema=None, context=None, execution=None) -> Dataset:
    """Create a lazy Dataset over Parquet/IPC/CSV files, pyarrow.dataset.Dataset, Arrow/Polars/pandas frames, or ma.Table."""
    if isinstance(source, Dataset):
        return Dataset(
            source._kind,
            source._source,
            schema if schema is not None else source._base_schema,
            base_col_names=source._base_col_names,
            context=context if context is not None else source._context,
            execution=execution if execution is not None else source._execution,
            ops=source._ops,
        )

    if isinstance(source, Table):
        return Dataset("ma_table", source, source.schema, context=context or source._context, execution=execution)

    if isinstance(source, pa.Table):
        return Dataset("pa_table", source, source.schema, context=context, execution=execution)

    if isinstance(source, pa.RecordBatch):
        pa_tbl = pa.Table.from_batches([source])
        return Dataset("pa_table", pa_tbl, pa_tbl.schema, context=context, execution=execution)

    if isinstance(source, pa_ds.Dataset):
        return Dataset("pa_dataset", source, schema if schema is not None else source.schema, context=context, execution=execution)

    pl = sys.modules.get("polars")
    if pl is not None:
        if isinstance(source, pl.DataFrame):
            return Dataset(
                "pl_df", source, schema, base_col_names=list(source.columns), context=context, execution=execution
            )
        if isinstance(source, pl.LazyFrame):
            try:
                lf_names = list(source.collect_schema().names())
            except Exception:
                lf_names = None
            return Dataset(
                "pl_lazy", source, schema, base_col_names=lf_names, context=context, execution=execution
            )

    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(source, pd.DataFrame):
        pd_names = [c for c in source.columns] if all(isinstance(c, str) for c in source.columns) else None
        return Dataset("pd_df", source, schema, base_col_names=pd_names, context=context, execution=execution)

    if isinstance(source, (str, os.PathLike)) or (
        isinstance(source, Sequence) and source and all(isinstance(p, (str, os.PathLike)) for p in source)
    ):
        fmt = _normalize_format(format, source)
        ds_kwargs = {"format": fmt}
        if schema is not None:
            ds_kwargs["schema"] = schema
        # Support Hive partitioning automatically on directories when not explicitly disabled
        if isinstance(source, (str, os.PathLike)) and Path(source).is_dir():
            # Check if any subdirectory looks like key=value Hive partitioning
            if any("=" in p.name for p in Path(source).rglob("*") if p.is_dir()):
                ds_kwargs["partitioning"] = "hive"
        pa_d = pa_ds.dataset(source, **ds_kwargs)
        return Dataset("pa_dataset", pa_d, pa_d.schema, context=context, execution=execution)

    if hasattr(source, "__arrow_c_stream__"):
        ctx = context if context is not None else get_context()
        tbl = make_table(source, context=ctx)
        return Dataset("ma_table", tbl, tbl.schema, context=ctx, execution=execution)

    raise TypeError(
        f"unsupported dataset source of type {type(source).__name__}; expected path, pyarrow.dataset.Dataset, "
        "Table, DataFrame or LazyFrame"
    )
