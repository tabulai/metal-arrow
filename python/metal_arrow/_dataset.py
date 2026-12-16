"""Lazy Dataset scanner with column projection pushdown, Parquet row-group predicate
pushdown, and resident Metal pipeline execution."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import ctypes as c
import math
from numbers import Integral, Real
import os
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.dataset as pa_ds

from . import _ffi as f
from ._aggregate import _group_keys, _parse_aggregates
from ._context import NativeError, execution_route, get_context
from ._table import (
    Column,
    Table,
    _is_expr_like,
    _is_pure_passthrough,
    _normalize_agg_mapping,
    _parse_select_items,
    _parse_with_columns_items,
    from_pandas,
    from_polars,
    table as make_table,
)
from .relational import (
    Expr,
    _BINARY_OPS,
    _COMPARISONS,
    _UNARY_OPS,
    _compile_expr,
    _expr_node,
    _named_table,
    _project_options,
)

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


_SAFE_UNARY_OPS = frozenset(("not", "~", "is_null", "is_valid", "cast_bool", "cast_float32", "cast_float64"))
_SAFE_BINARY_OPS = frozenset(("==", "eq", "!=", "ne", "<", "lt", "<=", "le", ">", "gt", ">=", "ge", "&", "and", "|", "or"))
_WRAP_SAFE_BINARY_OPS = _SAFE_BINARY_OPS | frozenset(("+", "add", "-", "sub", "*", "mul", "/", "div"))
_WRAP_SAFE_UNARY_OPS = _SAFE_UNARY_OPS | frozenset(("neg", "-", "cast_int32", "cast_int64"))
_KNOWN_BOOL_UNARY_OPS = frozenset(("not", "~", "is_null", "is_valid", "cast_bool"))
_KNOWN_BOOL_BINARY_OPS = _SAFE_BINARY_OPS
_MAX_MERGED_AST_NODES = 256


def _to_ast(expr):
    if isinstance(expr, Expr):
        return expr._ast
    if isinstance(expr, str):
        return ("col", expr)
    if isinstance(expr, (bool, Integral, Real)):
        return ("lit", expr)
    if isinstance(expr, (tuple, list)) and expr:
        return tuple(expr)
    return None


def _is_pure_ast_mapping(mapping) -> bool:
    for val in mapping.values():
        if isinstance(val, (Column, pa.Array, pa.ChunkedArray)):
            return False
        if _to_ast(val) is None:
            return False
    return True


def _expr_can_error(expr, overflow: str) -> bool:
    """Conservatively return True if evaluating `expr` could raise runtime overflow/div0."""
    allow_u = _WRAP_SAFE_UNARY_OPS if overflow == "wrap" else _SAFE_UNARY_OPS
    allow_b = _WRAP_SAFE_BINARY_OPS if overflow == "wrap" else _SAFE_BINARY_OPS
    node = _to_ast(expr)
    if node is None:
        return True
    tag = node[0]
    if tag in ("col", "lit") and len(node) == 2:
        return False
    if tag == "if_else" and len(node) == 4:
        return _expr_can_error(node[1], overflow) or _expr_can_error(node[2], overflow) or _expr_can_error(node[3], overflow)
    if tag == "coalesce" and len(node) == 3:
        return _expr_can_error(node[1], overflow) or _expr_can_error(node[2], overflow)
    if isinstance(tag, str) and tag in _UNARY_OPS and len(node) == 2:
        return tag not in allow_u or _expr_can_error(node[1], overflow)
    if isinstance(tag, str) and tag in _BINARY_OPS and len(node) == 3:
        return tag not in allow_b or _expr_can_error(node[1], overflow) or _expr_can_error(node[2], overflow)
    if len(node) == 3 and isinstance(node[1], str) and node[1] in _BINARY_OPS:
        return node[1] not in allow_b or _expr_can_error(node[0], overflow) or _expr_can_error(node[2], overflow)
    return True


def _subst_ast(expr, env: dict, budget: list[int]):
    """Substitute column references using `env`, returning None if unsupported or over budget."""
    budget[0] -= 1
    if budget[0] < 0:
        return None
    node = _to_ast(expr)
    if node is None:
        return None
    tag = node[0]
    if tag == "col" and len(node) == 2 and isinstance(node[1], str):
        repl = env.get(node[1])
        if repl is None:
            return node
        # Account for replaced subtree size against budget.
        stack = [repl]
        while stack:
            cur = stack.pop()
            if isinstance(cur, tuple) and cur:
                if cur[0] not in ("col", "lit"):
                    for child in cur[1:]:
                        if isinstance(child, tuple):
                            budget[0] -= 1
                            if budget[0] < 0:
                                return None
                            stack.append(child)
        return repl
    if tag == "lit" and len(node) == 2:
        return node
    if tag == "if_else" and len(node) == 4:
        c0 = _subst_ast(node[1], env, budget)
        t0 = _subst_ast(node[2], env, budget)
        e0 = _subst_ast(node[3], env, budget)
        return None if (c0 is None or t0 is None or e0 is None) else ("if_else", c0, t0, e0)
    if tag == "coalesce" and len(node) == 3:
        a = _subst_ast(node[1], env, budget)
        b = _subst_ast(node[2], env, budget)
        return None if (a is None or b is None) else ("coalesce", a, b)
    if isinstance(tag, str) and tag in _UNARY_OPS and len(node) == 2:
        a = _subst_ast(node[1], env, budget)
        return None if a is None else (tag, a)
    if isinstance(tag, str) and tag in _BINARY_OPS and len(node) == 3:
        a = _subst_ast(node[1], env, budget)
        b = _subst_ast(node[2], env, budget)
        return None if (a is None or b is None) else (tag, a, b)
    if len(node) == 3 and isinstance(node[1], str) and node[1] in _BINARY_OPS:
        a = _subst_ast(node[0], env, budget)
        b = _subst_ast(node[2], env, budget)
        return None if (a is None or b is None) else (node[1], a, b)
    return None


def _try_merge_proj_pair(op1, op2, resolve_exec):
    """Merge consecutive project / with_columns ops when sound (no shadowing or error change)."""
    k1, m1, ov1, ex1 = op1
    k2, m2, ov2, ex2 = op2
    if ov1 != ov2 or resolve_exec(ex1) != resolve_exec(ex2):
        return None
    if not (_is_pure_ast_mapping(m1) and _is_pure_ast_mapping(m2)):
        return None
    env1 = {name: _to_ast(val) for name, val in m1.items()}
    refs2 = set()
    for val in m2.values():
        refs2 |= _expr_referenced_columns(val)
    if k1 == "project" and not refs2.issubset(env1.keys()):
        return None  # preserve exact KeyError on missing column
    if k2 == "project":
        dropped = set(env1.keys()) - refs2
        if any(_expr_can_error(env1[name], ov1) for name in dropped):
            return None
        budget = [_MAX_MERGED_AST_NODES]
        merged = {}
        for name, val in m2.items():
            sub = _subst_ast(val, env1, budget)
            if sub is None:
                return None
            merged[name] = Expr(sub)
        return ("project", merged, ov1, ex1 if ex1 is not None else ex2)
    # k2 == "with_columns"
    shadowed = (set(env1.keys()) & set(m2.keys())) - refs2
    if any(_expr_can_error(env1[name], ov1) for name in shadowed):
        return None
    budget = [_MAX_MERGED_AST_NODES]
    sub_m2 = {}
    for name, val in m2.items():
        sub = _subst_ast(val, env1, budget)
        if sub is None:
            return None
        sub_m2[name] = Expr(sub)
    merged = {}
    for name, ast1 in env1.items():
        merged[name] = sub_m2[name] if name in sub_m2 else Expr(ast1)
    for name, expr2 in sub_m2.items():
        if name not in merged:
            merged[name] = expr2
    return (k1, merged, ov1, ex1 if ex1 is not None else ex2)


def _optimize_ops(ops, resolve_exec):
    """S3 lazy AST rewrites: fuse consecutive filters and merge consecutive project/with_columns."""
    if len(ops) <= 1:
        return list(ops)
    out = []
    for op in ops:
        if out:
            prev = out[-1]
            # 1. Fuse consecutive filter_expr(p1).filter_expr(p2) -> filter_expr(p1 & p2)
            if (prev[0] == "filter_expr" and op[0] == "filter_expr"
                    and prev[2] == "drop" and op[2] == "drop"
                    and prev[3] == op[3]
                    and resolve_exec(prev[4]) == resolve_exec(op[4])
                    and not _expr_can_error(op[1], op[3])):
                a1, a2 = _to_ast(prev[1]), _to_ast(op[1])
                if a1 is not None and a2 is not None:
                    out[-1] = ("filter_expr", Expr(("&", a1, a2)), "drop", prev[3],
                               prev[4] if prev[4] is not None else op[4])
                    continue
            # 2. Merge consecutive project / with_columns DAGs
            if prev[0] in ("project", "with_columns") and op[0] in ("project", "with_columns"):
                merged = _try_merge_proj_pair(prev, op, resolve_exec)
                if merged is not None:
                    out[-1] = merged
                    continue
        out.append(op)
    return out


def _ast_is_known_bool(expr, schema: pa.Schema) -> bool:
    """Return True when `expr` is guaranteed to plan as a Boolean predicate."""
    node = _to_ast(expr)
    if node is None:
        return False
    tag = node[0]
    if tag == "col" and len(node) == 2 and isinstance(node[1], str):
        idx = schema.get_field_index(node[1])
        return idx >= 0 and pa.types.is_boolean(schema.field(idx).type)
    if tag == "lit" and len(node) == 2:
        return isinstance(node[1], bool)
    if isinstance(tag, str) and tag in _KNOWN_BOOL_UNARY_OPS and len(node) == 2:
        return True
    if isinstance(tag, str) and tag in _KNOWN_BOOL_BINARY_OPS and len(node) == 3:
        return True
    if len(node) == 3 and isinstance(node[1], str) and node[1] in _KNOWN_BOOL_BINARY_OPS:
        return True
    if tag == "if_else" and len(node) == 4:
        return _ast_is_known_bool(node[2], schema) and _ast_is_known_bool(node[3], schema)
    if tag == "coalesce" and len(node) == 3:
        return _ast_is_known_bool(node[1], schema) and _ast_is_known_bool(node[2], schema)
    return False


def _cheap_right_column_names(other) -> list[str] | None:
    """Return column names of a join RHS without triggering I/O or collection, if available."""
    if isinstance(other, (Table, pa.Table)):
        return list(other.column_names)
    if isinstance(other, Dataset):
        if not other._ops and other._base_col_names is not None:
            return list(other._base_col_names)
        return None
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(other, pd.DataFrame):
        if other.columns.nlevels == 1 and all(isinstance(nm, str) for nm in other.columns):
            return list(other.columns)
        return None
    pl = sys.modules.get("polars")
    if pl is not None and isinstance(other, pl.DataFrame):
        return list(other.columns)
    return None


def _join_left_liveness(op, req: set[str], opt: set[str]) -> tuple[set[str], set[str]] | None:
    """Propagate (required, preserve_if_present) left-column sets backward across a join."""
    _, other, on, kw = op
    how = kw.get("how", "inner")
    if isinstance(on, str):
        lhs_keys = [on]
    elif isinstance(on, (list, tuple)) and on and all(isinstance(k, str) for k in on):
        lhs_keys = list(on)
    else:
        return None
    lhs_key_set = set(lhs_keys)
    if how in ("semi", "anti"):
        return req | lhs_key_set, set(opt)
    if how not in ("inner", "left"):
        return None
    suffixes = kw.get("suffixes", ("_x", "_y"))
    if (not isinstance(suffixes, (list, tuple)) or len(suffixes) != 2
            or any(s is not None and not isinstance(s, str) for s in suffixes)):
        return None
    sx = suffixes[0] or ""
    sy = suffixes[1] or ""
    # The native join sees C strings. Embedded NULs can change the names
    # involved in a collision, so leave validation to the full join.
    if not sx or not sy or sx == sy or "\0" in sx or "\0" in sy:
        return None
    rhs_cols = _cheap_right_column_names(other)
    if rhs_cols is None or len(set(rhs_cols)) != len(rhs_cols) or any("\0" in nm for nm in rhs_cols):
        return None
    rhs_set = set(rhs_cols)
    # Keep any left column that could collide with RHS names or suffixed RHS names
    # so suffixing and duplicate-output-name errors stay bit-for-bit identical.
    preserve = set(rhs_set)
    for r in rhs_set:
        preserve.add(r + sx)
        preserve.add(r + sy)
    new_req = set(lhs_key_set)
    for nm in req:
        if nm in lhs_key_set:
            continue
        if nm in rhs_set:
            # Satisfied by RHS (and `nm` is already in `preserve` if LHS also has it).
            continue
        if nm.endswith(sy) and nm[:-len(sy)] in rhs_set:
            # Suffixed RHS column; collision witness `nm[:-len(sy)]` is in `preserve`.
            continue
        if nm.endswith(sx) and nm[:-len(sx)] in rhs_set:
            # Suffixed LHS column; base name is required on LHS.
            new_req.add(nm[:-len(sx)])
            continue
        new_req.add(nm)
    for nm in opt:
        preserve.add(nm)
        if nm.endswith(sx) and nm[:-len(sx)] in rhs_set:
            preserve.add(nm[:-len(sx)])
    return new_req, preserve


def _compute_liveness(
    ops, *, terminal_needed: set[str] | None = None, prune_emit_null: bool = False,
) -> tuple[list[tuple[set[str], set[str]] | None], list[tuple[set[str], set[str]] | None]]:
    """Backward column liveness returning (live_before, live_after) per op index.

    Each entry is None (all columns may be required) or `(required, preserve_if_present)`.
    Predicate-only columns of a filter appear in `live_before[i]` so upstream reads keep
    them, while `live_after[i]` omits them so the filter can avoid scattering dead columns.
    Scans can start with just the columns needed by a terminal count and can prune
    nullable source columns across emit_null filters.
    """
    n = len(ops)
    live_before: list[tuple[set[str], set[str]] | None] = [None] * n
    live_after: list[tuple[set[str], set[str]] | None] = [None] * n
    needed = None if terminal_needed is None else set(terminal_needed)
    preserve: set[str] = set()
    for i in range(n - 1, -1, -1):
        live_after[i] = None if needed is None else (set(needed), set(preserve))
        op = ops[i]
        kind = op[0]
        if kind == "project":
            refs = set()
            for expr_val in op[1].values():
                refs |= _expr_referenced_columns(expr_val)
            needed = refs
            preserve = set()
        elif kind == "with_columns":
            if needed is not None:
                refs = set()
                for expr_val in op[1].values():
                    if _is_expr_like(expr_val) or isinstance(expr_val, str):
                        refs |= _expr_referenced_columns(expr_val)
                defined = set(op[1].keys())
                needed = (needed - defined) | refs
                preserve = preserve - defined
        elif kind == "groupby_agg":
            _, keys, _, _, measures, checked_only, _ = op
            needed = set(keys) | set(measures) | set(checked_only)
            preserve = set()
        elif kind == "filter_expr":
            _, pred, null_sel, _, _ = op
            if null_sel == "emit_null" and not prune_emit_null:
                needed = None
                preserve = set()
            elif needed is not None:
                needed = needed | _expr_referenced_columns(pred)
        elif kind == "filter_where":
            if needed is not None and isinstance(op[1], str):
                needed = needed | {op[1]}
        elif kind == "filter_mask":
            if op[2] == "emit_null" and not prune_emit_null:
                needed = None
                preserve = set()
        elif kind == "sort_by":
            if needed is not None:
                needed = needed | _extract_order_col_names(op[1])
        elif kind == "top_k":
            if needed is not None:
                by = op[3]
                by_cols = set() if by is None else ({by} if isinstance(by, str) else set(by))
                needed = needed | _extract_order_col_names(op[2]) | by_cols
        elif kind == "join":
            if needed is not None:
                propagated = _join_left_liveness(op, needed, preserve)
                if propagated is None:
                    needed = None
                    preserve = set()
                else:
                    needed, preserve = propagated
        live_before[i] = None if needed is None else (set(needed), set(preserve))
    return live_before, live_after


def _compute_live_before(ops) -> list[set[str] | None]:
    """Backward column liveness per op index (None means all columns may be required)."""
    live_before, _ = _compute_liveness(ops)
    return [None if entry is None else (entry[0] | entry[1]) for entry in live_before]


def _match_gt_int64_filter(op):
    """Extract (col_name, threshold_int64, exec_override) for a strict `col > int64` drop filter."""
    kind = op[0]
    if kind == "filter_where":
        _, col_name, cmp_op, val, ex = op
        if (isinstance(col_name, str) and cmp_op in (">", "gt")
                and isinstance(val, Integral) and not isinstance(val, bool)):
            iv = int(val)
            if -(1 << 63) <= iv <= (1 << 63) - 1:
                return col_name, iv, ex
        return None
    if kind == "filter_expr":
        _, pred, null_sel, _, ex = op
        if null_sel != "drop":
            return None
        ast = _to_ast(pred)
        if ast is None or len(ast) != 3:
            return None
        if ast[0] in (">", "gt"):
            lhs, rhs = _extract_col_or_lit(ast[1]), _extract_col_or_lit(ast[2])
        elif ast[0] in ("<", "lt"):
            lhs, rhs = _extract_col_or_lit(ast[2]), _extract_col_or_lit(ast[1])
        elif ast[1] in (">", "gt"):
            lhs, rhs = _extract_col_or_lit(ast[0]), _extract_col_or_lit(ast[2])
        elif ast[1] in ("<", "lt"):
            lhs, rhs = _extract_col_or_lit(ast[2]), _extract_col_or_lit(ast[0])
        else:
            return None
        if (lhs is not None and rhs is not None and lhs[0] == "col" and rhs[0] == "lit"
                and isinstance(rhs[1], Integral) and not isinstance(rhs[1], bool)):
            iv = int(rhs[1])
            if -(1 << 63) <= iv <= (1 << 63) - 1:
                return lhs[1], iv, ex
    return None


def _try_execute_fused_star(tbl: Table, flt_op, join_op, grp_op, resolve_exec, execution) -> Table | None:
    """S3: Route matching filter(amount > c).left_join(dim, on).groupby(region).agg(...) to fused_star_i64."""
    ctx = tbl._context
    if not ctx.metal:
        return None
    star_fn = getattr(ctx.lib, "ma_chunked_fused_star_i64", None)
    if star_fn is None:
        return None
    flt = _match_gt_int64_filter(flt_op)
    if flt is None:
        return None
    amount, threshold, flt_ex = flt
    _, other, on, join_kw = join_op
    if not isinstance(on, str):
        return None
    right_on = join_kw.get("right_on")
    if right_on is not None and right_on != on:
        return None
    if (join_kw.get("how", "inner") != "left"
            or join_kw.get("null_keys", "never") != "never"
            or join_kw.get("max_output_rows", 0) != 0):
        return None
    uniqueness = join_kw.get("uniqueness", "any")
    _, keys, _, specs, _, checked_only, opts_kw = grp_op
    if (checked_only or len(keys) != 1
            or opts_kw.get("drop_null_keys", True)
            or opts_kw.get("order", "first") != "first"
            or opts_kw.get("overflow", "checked") != "wrap"):
        return None
    region = keys[0]
    if len({on, amount, region}) != 3 or not specs:
        return None
    # Check effective execution allows GPU.
    for ex_ov in (flt_ex, join_kw.get("execution"), opts_kw.get("execution")):
        eff = resolve_exec(ex_ov, execution)
        if eff == "cpu" or eff == f.CPU:
            return None
    # Verify every agg spec maps cleanly to rows / valid / revenue.
    spec_sources = []
    for out_name, op_code, col_x, col_y in specs:
        if col_y is not None:
            return None
        if op_code == f.AGG_COUNT_ALL:
            spec_sources.append((out_name, 1, True))   # uint32 -> int64
        elif op_code == f.AGG_COUNT_VALID and col_x == amount:
            spec_sources.append((out_name, 2, True))   # uint32 -> int64
        elif op_code == f.AGG_SUM and col_x == amount:
            spec_sources.append((out_name, 3, False))  # int64
        else:
            return None
    l_names = tbl.column_names
    if on not in l_names or amount not in l_names or region in l_names:
        return None
    l_schema = tbl.schema
    if l_schema.field(on).type != pa.int64() or l_schema.field(amount).type != pa.int64():
        return None
    rhs = other.collect(execution=execution) if isinstance(other, Dataset) else other
    if not isinstance(rhs, Table) or rhs._context is not ctx:
        return None
    r_names = rhs.column_names
    if on not in r_names or region not in r_names:
        return None
    # Guard against suffix collisions renaming amount or region on join output.
    r_payload_names = set(r_names) - {on}
    if amount in r_payload_names:
        return None
    r_schema = rhs.schema
    if r_schema.field(on).type != pa.int64() or r_schema.field(region).type != pa.int64():
        return None

    def get_col_handle(t: Table, col_name: str, resources: ExitStack):
        idx = t.column_names.index(col_name)
        ch = c.c_void_p()
        ctx.check(ctx.lib.ma_table_get_column(t._handle, idx, c.byref(ch)))
        resources.callback(ctx.release, "chunked", ch.value)
        return ch.value

    def col_to_chunked(col_h: int, resources: ExitStack):
        sc = f.ArrowSchema()
        ctx.check(ctx.lib.ma_column_export_schema(col_h, c.byref(sc)))
        out_ch = c.c_void_p()
        try:
            arr = (c.c_void_p * 1)(col_h)
            ctx.check(ctx.lib.ma_chunked_create(ctx.handle, c.byref(sc), arr, 1, c.byref(out_ch)))
        finally:
            f.release_export(sc)
        resources.callback(ctx.release, "chunked", out_ch.value)
        return out_ch.value

    with ctx.borrow() as ctx_h, ExitStack() as resources:
        fk = get_col_handle(tbl, on, resources)
        fa = get_col_handle(tbl, amount, resources)
        dk = get_col_handle(rhs, on, resources)
        dr = get_col_handle(rhs, region, resources)
        outs = [c.c_void_p() for _ in range(4)]
        try:
            ctx.check(star_fn(ctx_h, fk, fa, dk, dr, threshold, *(c.byref(o) for o in outs)))
        except NativeError as err:
            if uniqueness == "build_unique" and ("unique" in str(err) or "duplicate" in str(err)):
                raise
            if err.status in (f.ENOTSUP, f.EOOM, f.EOVERFLOW, f.EBACKEND, f.ETIMEOUT):
                return None
            raise
        for o in outs:
            resources.callback(ctx.release, "column", o.value)
        col_info = f.ColumnInfo(struct_size=c.sizeof(f.ColumnInfo), abi_version=f.ARROW_ABI_VERSION)
        ctx.check(ctx.lib.ma_column_get_info(outs[0].value, c.byref(col_info)))
        ch_handles = [col_to_chunked(o.value, resources) for o in outs]
        raw_tbl = _named_table(ctx, resources, ch_handles, ["__r", "__rows", "__valid", "__rev"], col_info.length)
        # Project requested outputs, casting uint32 counts to int64 to match ma_table_group_aggregate.
        nodes = [_expr_node(f.EXPR_COLUMN, lhs=0)]
        roots = [0]
        out_names = [region]
        for out_name, src_idx, cast_i64 in spec_sources:
            col_node = len(nodes)
            nodes.append(_expr_node(f.EXPR_COLUMN, lhs=src_idx))
            if cast_i64:
                cast_node = len(nodes)
                nodes.append(_expr_node(f.EXPR_CAST_INT64, lhs=col_node))
                roots.append(cast_node)
            else:
                roots.append(col_node)
            out_names.append(out_name)
        c_nodes = (f.ExprNode * len(nodes))(*nodes)
        c_roots = (c.c_int64 * len(roots))(*roots)
        enc_names = [nm.encode() for nm in out_names]
        c_names = (c.c_char_p * len(enc_names))(*enc_names)
        p_opts = f.ProjectOptions(
            struct_size=c.sizeof(f.ProjectOptions),
            abi_version=f.ARROW_ABI_VERSION,
            overflow_mode=f.OVERFLOW_WRAP,
            flags=0,
        )
        proj_h = c.c_void_p()
        ctx.check(ctx.lib.ma_table_project(
            ctx_h, raw_tbl, c_nodes, len(nodes), c_roots, c_names, len(roots),
            c.byref(p_opts), f.CPU, c.byref(proj_h)))
        return Table._from_handle(ctx, proj_h.value)


def _filter_op_pred_expr(op, schema: pa.Schema):
    """Extract (pred_expr, null_selection, overflow, exec_override) from a filter op, or None."""
    kind = op[0]
    if kind == "filter_expr":
        _, pred, null_sel, overflow, ex = op
        return pred, null_sel, overflow, ex
    if kind == "filter_where":
        _, col_name, cmp_op, val, ex = op
        if not isinstance(col_name, str) or cmp_op not in _COMPARISONS or col_name not in schema.names:
            return None
        ft = schema.field(col_name).type
        if pa.types.is_signed_integer(ft) and isinstance(val, Integral) and not isinstance(val, bool):
            iv = int(val)
            half = 1 << (ft.bit_width - 1)
            if -half <= iv <= half - 1:
                return (cmp_op, ("col", col_name), ("lit", iv)), "drop", "checked", ex
    return None


def _build_group_agg_options(opts_kw):
    """Build v1 GroupAggregateOptions when eligible (fp_mode == 'exact'), or None."""
    if opts_kw.get("fp_mode", "exact") != "exact":
        return None
    order = opts_kw.get("order", "first")
    overflow = opts_kw.get("overflow", "checked")
    float_eq = opts_kw.get("float_equivalence", "numeric")
    drop_null = opts_kw.get("drop_null_keys", True)
    max_card = int(opts_kw.get("max_cardinality", 0))
    if order not in ("first", "sorted") or overflow not in ("checked", "wrap"):
        return None
    if float_eq not in ("numeric", "bitwise") or max_card < 0:
        return None
    return f.GroupAggregateOptions(
        struct_size=c.sizeof(f.GroupAggregateOptions),
        abi_version=f.ARROW_ABI_VERSION,
        order=f.FACTORIZE_FIRST if order == "first" else f.FACTORIZE_SORTED,
        overflow_mode=f.OVERFLOW_CHECKED if overflow == "checked" else f.OVERFLOW_WRAP,
        float_equivalence=f.EQUIVALENCE_NUMERIC if float_eq == "numeric" else f.EQUIVALENCE_BITWISE,
        flags=f.GROUP_DROP_NULL_KEYS if drop_null else 0,
        max_cardinality=max_card,
    )


def _try_execute_filter_project(tbl: Table, flt_op, proj_op, resolve_exec, execution) -> Table | None:
    """S3: Route filter_expr + project to ma_table_filter_project (zero intermediate table)."""
    ctx = tbl._context
    if not ctx.metal:
        return None
    fn = getattr(ctx.lib, "ma_table_filter_project", None)
    if fn is None or proj_op[0] != "project":
        return None
    parsed = _filter_op_pred_expr(flt_op, tbl.schema)
    if parsed is None:
        return None
    pred, null_sel, flt_ovf, flt_ex = parsed
    _, mapping, proj_ovf, proj_ex = proj_op
    if null_sel not in ("drop", "emit_null") or not mapping:
        return None
    if flt_op[0] == "filter_expr" and flt_ovf != proj_ovf:
        return None
    r_flt = execution_route(ctx, resolve_exec(flt_ex, execution))
    r_proj = execution_route(ctx, resolve_exec(proj_ex, execution))
    if r_flt != r_proj or r_flt == f.CPU:
        return None
    # Preserve count_expr (0 referenced output cols) and dead-pred Table.filter
    # (pure column passthrough) when null_sel == "drop".
    if null_sel == "drop":
        if all(_is_pure_passthrough(e) for e in mapping.values()):
            return None
        if all(not _expr_referenced_columns(e) for e in mapping.values()):
            return None
    cur_names = tbl.column_names
    if len(set(cur_names)) != len(cur_names):
        return None
    out_names = list(mapping.keys())
    if any(not isinstance(nm, str) for nm in out_names) or len(set(out_names)) != len(out_names):
        return None
    name_to_idx = {nm: idx for idx, nm in enumerate(cur_names)}
    nodes, roots, memo = [], [], {}
    try:
        pred_root = _compile_expr(pred, lambda nm: name_to_idx[nm], nodes, memo)
        for nm in out_names:
            roots.append(_compile_expr(mapping[nm], lambda col_nm: name_to_idx[col_nm], nodes, memo))
        p_opts = _project_options(proj_ovf)
    except (KeyError, TypeError, ValueError):
        return None

    c_nodes = (f.ExprNode * len(nodes))(*nodes)
    c_roots = (c.c_int64 * len(roots))(*roots)
    enc_names = [nm.encode("utf-8") for nm in out_names]
    c_names = (c.c_char_p * len(enc_names))(*enc_names)
    mode = f.DROP if null_sel == "drop" else f.EMIT_NULL
    out_h = c.c_void_p()
    with ctx.borrow() as ctx_h:
        ctx.check(fn(
            ctx_h, tbl._handle, c_nodes, len(nodes), pred_root, mode,
            c_roots, c_names, len(roots), c.byref(p_opts), r_flt, c.byref(out_h),
        ))
    return Table._from_handle(ctx, out_h.value)


def _try_execute_filter_aggregate(tbl: Table, flt_op, proj_op, grp_op, resolve_exec, execution) -> Table | None:
    """S3: Route [filter].[project].groupby().agg() / .agg() to ma_table_filter_aggregate."""
    if flt_op is None and proj_op is None:
        return None
    ctx = tbl._context
    if not ctx.metal:
        return None
    fn = getattr(ctx.lib, "ma_table_filter_aggregate", None)
    if fn is None:
        return None
    _, keys, _, specs, _, checked_only, opts_kw = grp_op
    if not keys and not specs:
        return None
    a_opts = _build_group_agg_options(opts_kw)
    if a_opts is None:
        return None

    routes = [execution_route(ctx, resolve_exec(opts_kw.get("execution"), execution))]
    pred = None
    expr_ovf = "checked"
    if flt_op is not None:
        parsed = _filter_op_pred_expr(flt_op, tbl.schema)
        if parsed is None:
            return None
        pred, null_sel, flt_ovf, flt_ex = parsed
        if null_sel != "drop":
            return None
        expr_ovf = flt_ovf
        routes.append(execution_route(ctx, resolve_exec(flt_ex, execution)))
    mapping = None
    if proj_op is not None:
        if proj_op[0] != "project":
            return None
        _, mapping, proj_ovf, proj_ex = proj_op
        if not mapping:
            return None
        if flt_op is not None and flt_op[0] == "filter_expr" and flt_ovf != proj_ovf:
            return None
        expr_ovf = proj_ovf
        routes.append(execution_route(ctx, resolve_exec(proj_ex, execution)))

    route = routes[0]
    if route == f.CPU or any(r != route for r in routes):
        return None
    cur_names = tbl.column_names
    if len(set(cur_names)) != len(cur_names):
        return None
    name_to_idx = {nm: idx for idx, nm in enumerate(cur_names)}

    used = set()
    if mapping is not None:
        if any(not isinstance(nm, str) for nm in mapping) or any(nm not in mapping for nm in checked_only):
            return None
        used = set(keys)
        for _, _, col_x, col_y in specs:
            if col_x is not None:
                used.add(col_x)
            if col_y is not None:
                used.add(col_y)
        # Never drop an unreferenced projected expression that can error in checked mode.
        for nm, expr in mapping.items():
            if nm not in used and _expr_can_error(expr, expr_ovf):
                return None
    else:
        if any(nm not in name_to_idx for nm in checked_only):
            return None

    key_names = list(keys)
    agg_names = [out_name for out_name, _, _, _ in specs]
    if len(set(key_names) | set(agg_names)) != len(key_names) + len(agg_names):
        return None

    nodes, memo = [], {}
    try:
        pred_root = _compile_expr(pred, lambda nm: name_to_idx[nm], nodes, memo) if pred is not None else -1

        def compile_ref(col_name: str) -> int:
            expr = mapping[col_name] if mapping is not None else ("col", col_name)
            return _compile_expr(expr, lambda nm: name_to_idx[nm], nodes, memo)

        key_roots = [compile_ref(k) for k in key_names]
        agg_specs = []
        for _, op_code, col_x, col_y in specs:
            cx = -1 if col_x is None else compile_ref(col_x)
            cy = -1 if col_y is None else compile_ref(col_y)
            agg_specs.append(f.AggSpec(
                struct_size=c.sizeof(f.AggSpec),
                abi_version=f.ARROW_ABI_VERSION,
                op=op_code, flags=0, column=cx, aux_column=cy,
            ))
        # Compile unreferenced projected columns so validate_dag checks column existence and types
        # (propagate_needed leaves them unexecuted).
        if mapping is not None:
            for nm, expr in mapping.items():
                if nm not in used:
                    _compile_expr(expr, lambda col_nm: name_to_idx[col_nm], nodes, memo)
        e_opts = _project_options(expr_ovf)
    except (KeyError, TypeError, ValueError):
        return None

    c_nodes = (f.ExprNode * len(nodes))(*nodes) if nodes else None
    c_keys = (c.c_int64 * len(key_roots))(*key_roots) if key_roots else None
    enc_knames = [nm.encode("utf-8") for nm in key_names]
    c_knames = (c.c_char_p * len(enc_knames))(*enc_knames) if enc_knames else None
    c_aggs = (f.AggSpec * len(agg_specs))(*agg_specs) if agg_specs else None
    enc_anames = [nm.encode("utf-8") for nm in agg_names]
    c_anames = (c.c_char_p * len(enc_anames))(*enc_anames) if enc_anames else None
    out_h = c.c_void_p()
    with ctx.borrow() as ctx_h:
        ctx.check(fn(
            ctx_h, tbl._handle, c_nodes, len(nodes), pred_root,
            c_keys, c_knames, len(key_roots),
            c_aggs, c_anames, len(agg_specs),
            c.byref(e_opts), c.byref(a_opts), route, c.byref(out_h),
        ))
    return Table._from_handle(ctx, out_h.value)


def _try_execute_star_expr(tbl: Table, flt_op, join_op, proj_op, grp_op,
                           resolve_exec, execution, collected_rhs: dict) -> Table | None:
    """S3: Generalized [filter].join(dim).[project].groupby(region).agg(...) via ma_table_star_expr_aggregate."""
    ctx = tbl._context
    if not ctx.metal:
        return None
    fn = getattr(ctx.lib, "ma_table_star_expr_aggregate", None)
    if fn is None:
        return None
    _, other, on, join_kw = join_op
    if not isinstance(on, str):
        return None
    right_on = join_kw.get("right_on")
    r_on = on if right_on is None else right_on
    if not isinstance(r_on, str):
        return None
    how = join_kw.get("how", "inner")
    null_keys = join_kw.get("null_keys", "never")
    uniqueness = join_kw.get("uniqueness", "any")
    if (how not in ("inner", "left")
            or null_keys not in ("never", "match")
            or uniqueness not in ("any", "build_unique")
            or join_kw.get("max_output_rows", 0) != 0):
        return None
    suffixes = join_kw.get("suffixes", ("_x", "_y"))
    if not isinstance(suffixes, (tuple, list)) or len(suffixes) != 2:
        return None
    lsuf, rsuf = suffixes
    if not isinstance(lsuf, str) or not isinstance(rsuf, str):
        return None

    _, keys, _, specs, _, checked_only, opts_kw = grp_op
    if len(keys) != 1 or not specs:
        return None
    a_opts = _build_group_agg_options(opts_kw)
    if a_opts is None:
        return None

    routes = [
        execution_route(ctx, resolve_exec(join_kw.get("execution"), execution)),
        execution_route(ctx, resolve_exec(opts_kw.get("execution"), execution)),
    ]
    pred = None
    expr_ovf = "checked"
    if flt_op is not None:
        parsed = _filter_op_pred_expr(flt_op, tbl.schema)
        if parsed is None:
            return None
        pred, null_sel, flt_ovf, flt_ex = parsed
        if null_sel != "drop":
            return None
        expr_ovf = flt_ovf
        routes.append(execution_route(ctx, resolve_exec(flt_ex, execution)))
    mapping = None
    if proj_op is not None:
        if proj_op[0] != "project":
            return None
        _, mapping, proj_ovf, proj_ex = proj_op
        if not mapping:
            return None
        if flt_op is not None and flt_op[0] == "filter_expr" and flt_ovf != proj_ovf:
            return None
        expr_ovf = proj_ovf
        routes.append(execution_route(ctx, resolve_exec(proj_ex, execution)))

    route = routes[0]
    if route == f.CPU or any(r != route for r in routes):
        return None

    l_names = tbl.column_names
    if len(set(l_names)) != len(l_names) or on not in l_names:
        return None
    fk_idx = l_names.index(on)
    n_fact = len(l_names)
    fact_slot = {nm: idx for idx, nm in enumerate(l_names)}

    if isinstance(other, Dataset):
        cache_key = id(join_op)
        rhs = collected_rhs.get(cache_key)
        if rhs is None:
            rhs = other.collect(execution=execution)
            collected_rhs[cache_key] = rhs
    else:
        rhs = other
    if not isinstance(rhs, Table) or rhs._context is not ctx:
        return None
    r_names = rhs.column_names
    if len(set(r_names)) != len(r_names) or r_on not in r_names:
        return None
    dk_idx = r_names.index(r_on)

    # Build post-join output name -> combined column slot ([0, F) fact, [F, F+D) dim).
    r_payload_set = set(r_names) - {r_on}
    l_set = set(l_names)
    if on != r_on and (on in r_payload_set or r_on in l_set):
        return None
    joined_slot = {}
    for idx, nm in enumerate(l_names):
        out_nm = (nm + lsuf) if (nm != on and nm in r_payload_set) else nm
        if out_nm in joined_slot:
            return None
        joined_slot[out_nm] = idx
    for idx, nm in enumerate(r_names):
        if nm == r_on:
            continue
        out_nm = (nm + rsuf) if nm in l_set else nm
        if out_nm in joined_slot:
            return None
        joined_slot[out_nm] = n_fact + idx

    region_out_name = keys[0]
    used = set()
    if mapping is not None:
        if any(not isinstance(nm, str) for nm in mapping) or region_out_name not in mapping:
            return None
        reg_ast = _to_ast(mapping[region_out_name])
        if reg_ast is None or len(reg_ast) != 2 or reg_ast[0] != "col":
            return None
        reg_joined_name = reg_ast[1]
        if any(nm not in mapping for nm in checked_only):
            return None
        used = {region_out_name}
        for _, _, col_x, col_y in specs:
            if col_x is not None:
                used.add(col_x)
            if col_y is not None:
                used.add(col_y)
        for nm, expr in mapping.items():
            if nm not in used and _expr_can_error(expr, expr_ovf):
                return None
    else:
        reg_joined_name = region_out_name
        if any(nm not in joined_slot for nm in checked_only):
            return None

    reg_slot = joined_slot.get(reg_joined_name)
    if reg_slot is None or reg_slot < n_fact:
        return None
    dr_idx = reg_slot - n_fact

    agg_names = [out_name for out_name, _, _, _ in specs]
    if region_out_name in agg_names or len(set(agg_names)) != len(agg_names):
        return None

    nodes, memo = [], {}
    try:
        pred_root = _compile_expr(pred, lambda nm: fact_slot[nm], nodes, memo) if pred is not None else -1

        def compile_agg_ref(col_name: str) -> int:
            expr = mapping[col_name] if mapping is not None else ("col", col_name)
            return _compile_expr(expr, lambda nm: joined_slot[nm], nodes, memo)

        agg_specs = []
        for _, op_code, col_x, col_y in specs:
            cx = -1 if col_x is None else compile_agg_ref(col_x)
            cy = -1 if col_y is None else compile_agg_ref(col_y)
            agg_specs.append(f.AggSpec(
                struct_size=c.sizeof(f.AggSpec),
                abi_version=f.ARROW_ABI_VERSION,
                op=op_code, flags=0, column=cx, aux_column=cy,
            ))
        # Compile unreferenced projected columns so validate_dag checks column existence and types
        # (propagate_needed leaves them unexecuted).
        if mapping is not None:
            for nm, expr in mapping.items():
                if nm not in used:
                    _compile_expr(expr, lambda col_nm: joined_slot[col_nm], nodes, memo)
        e_opts = _project_options(expr_ovf)
    except (KeyError, TypeError, ValueError):
        return None

    j_opts = f.JoinOptions(
        struct_size=c.sizeof(f.JoinOptions),
        abi_version=f.ARROW_ABI_VERSION,
        kind=f.JOIN_LEFT if how == "left" else f.JOIN_INNER,
        null_keys=f.NULL_KEYS_MATCH if null_keys == "match" else f.NULL_KEYS_NEVER,
        uniqueness=f.JOIN_BUILD_UNIQUE,
        flags=0,
        max_output_rows=0,
    )
    c_nodes = (f.ExprNode * len(nodes))(*nodes) if nodes else None
    c_aggs = (f.AggSpec * len(agg_specs))(*agg_specs)
    enc_anames = [nm.encode("utf-8") for nm in agg_names]
    c_anames = (c.c_char_p * len(enc_anames))(*enc_anames)
    out_h = c.c_void_p()
    with ctx.borrow() as ctx_h:
        try:
            ctx.check(fn(
                ctx_h, tbl._handle, rhs._handle,
                fk_idx, dk_idx, dr_idx, region_out_name.encode("utf-8"),
                c_nodes, len(nodes), pred_root,
                c_aggs, c_anames, len(agg_specs),
                c.byref(j_opts), c.byref(e_opts), c.byref(a_opts),
                route, c.byref(out_h),
            ))
        except NativeError as err:
            if err.status == f.ENOTSUP:
                if uniqueness == "build_unique" and ("unique" in str(err) or "duplicate" in str(err)):
                    raise
                return None
            raise
    return Table._from_handle(ctx, out_h.value)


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


def _sort_prefix_length(ops, sort_index: int) -> int | None:
    """How many leading rows of this stable sort can the next stages observe?"""
    i = sort_index + 1
    if i < len(ops) and ops[i][0] == "project":
        # A projection may hide the sort keys. Only move the bound past
        # column references: a computed value could fail on a discarded row.
        if not all(_is_pure_passthrough(expr) for expr in ops[i][1].values()):
            return None
        i += 1
    if i < len(ops):
        op = ops[i]
        if op[0] == "head":
            return op[1]
        if op[0] == "slice" and op[2] is not None:
            return op[1] + op[2]
    return None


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
        parquet_path=None,
        context=None,
        execution=None,
        ops=(),
    ):
        self._kind = source_kind
        self._source = source_obj
        self._parquet_path = parquet_path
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
            parquet_path=self._parquet_path,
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
        base_schema = self._base_schema
        if self._ops:
            emits_null = any(op[0] in ("filter_expr", "filter_mask") and op[2] == "emit_null"
                             for op in self._ops)
            live_before, _ = _compute_liveness(
                self._ops, terminal_needed=terminal_needed,
                prune_emit_null=emits_null and (base_schema is None or all(fd.nullable for fd in base_schema)),
            )
            needed, preserve = live_before[0] or (None, set())
        else:
            needed, preserve = terminal_needed, set()

        projected_columns = None
        all_base = self._base_col_names
        if needed is not None and all_base is not None:
            available = set(all_base)
            ambiguous_join = any(op[0] == "join" for op in self._ops) and any("\0" in nm for nm in all_base)
            if len(available) == len(all_base) and needed <= available and not ambiguous_join:
                # Optional join collision witnesses matter only when present in the
                # left schema. Right-only names must not disable scan projection.
                projected = [nm for nm in all_base if nm in needed or nm in preserve]
                if projected != all_base:
                    projected_columns = projected

        # Leading predicate pushdown onto Parquet/Dataset row-group statistics
        pushdown_filter = None
        if base_schema is not None:
            for op in self._ops:
                kind = op[0]
                if kind == "filter_expr":
                    _, pred, null_sel, overflow, _ = op
                    # Arrow removes individual rows, too. Neither a partial
                    # AND nor a later predicate may hide a checked error.
                    if null_sel != "drop" or _expr_can_error(pred, overflow):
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
            # Keep Arrow's predicate pushdown, partition discovery, user
            # schemas and custom filesystems intact. Only plain local scans
            # can bypass the Arrow stream and fill resident buffers directly.
            if self._parquet_path is not None and pushdown_filter is None:
                names = self._base_schema.names if projected_columns is None else projected_columns
                if (names and len(set(names)) == len(names)
                        and all("\0" not in n and self._base_schema.get_field_index(n) >= 0 and
                                self._base_schema.field(n).type in (pa.int32(), pa.int64(), pa.date32())
                                for n in names)):
                    from .parquet import read_parquet
                    try:
                        return read_parquet(self._parquet_path, names, engine="native", context=ctx)
                    except NotImplementedError:
                        pass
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
        raw_ops = self._ops if ops_slice is None else ops_slice
        if schema_only:
            ops = raw_ops
            live_before = None
            live_after = None
        else:
            ops = _optimize_ops(raw_ops, lambda ex: self._resolve_exec(ex, execution))
            live_before, live_after = _compute_liveness(ops)
        i = 0
        n_ops = len(ops)
        collected_rhs: dict[int, Table] = {}
        while i < n_ops:
            # S3: Try routing star join + agg chains to fused_star_i64 (fast path) or
            # generalized ma_table_star_expr_aggregate (supports inner/left, drop_null_keys,
            # checked/wrap overflow, sorted/first order, optional filter, optional project).
            if not schema_only:
                if (i + 3 < n_ops
                        and ops[i][0] in ("filter_where", "filter_expr")
                        and ops[i + 1][0] == "join"
                        and ops[i + 2][0] == "project"
                        and ops[i + 3][0] == "groupby_agg"):
                    star_tbl = _try_execute_star_expr(
                        tbl, ops[i], ops[i + 1], ops[i + 2], ops[i + 3],
                        self._resolve_exec, execution, collected_rhs,
                    )
                    if star_tbl is not None:
                        tbl = star_tbl
                        i += 4
                        continue
                if (i + 2 < n_ops
                        and ops[i][0] in ("filter_where", "filter_expr")
                        and ops[i + 1][0] == "join"
                        and ops[i + 2][0] == "groupby_agg"):
                    star_tbl = _try_execute_fused_star(tbl, ops[i], ops[i + 1], ops[i + 2], self._resolve_exec, execution)
                    if star_tbl is None:
                        star_tbl = _try_execute_star_expr(
                            tbl, ops[i], ops[i + 1], None, ops[i + 2],
                            self._resolve_exec, execution, collected_rhs,
                        )
                    if star_tbl is not None:
                        tbl = star_tbl
                        i += 3
                        continue
                if (i + 2 < n_ops
                        and ops[i][0] == "join"
                        and ops[i + 1][0] == "project"
                        and ops[i + 2][0] == "groupby_agg"):
                    star_tbl = _try_execute_star_expr(
                        tbl, None, ops[i], ops[i + 1], ops[i + 2],
                        self._resolve_exec, execution, collected_rhs,
                    )
                    if star_tbl is not None:
                        tbl = star_tbl
                        i += 3
                        continue
                if (i + 1 < n_ops
                        and ops[i][0] == "join"
                        and ops[i + 1][0] == "groupby_agg"):
                    star_tbl = _try_execute_star_expr(
                        tbl, None, ops[i], None, ops[i + 1],
                        self._resolve_exec, execution, collected_rhs,
                    )
                    if star_tbl is not None:
                        tbl = star_tbl
                        i += 2
                        continue
                # S3: Fused [filter].[project].groupby().agg() / .agg().
                if (i + 2 < n_ops
                        and ops[i][0] in ("filter_where", "filter_expr")
                        and ops[i + 1][0] == "project"
                        and ops[i + 2][0] == "groupby_agg"):
                    agg_tbl = _try_execute_filter_aggregate(
                        tbl, ops[i], ops[i + 1], ops[i + 2], self._resolve_exec, execution,
                    )
                    if agg_tbl is not None:
                        tbl = agg_tbl
                        i += 3
                        continue
                if (i + 1 < n_ops
                        and ops[i][0] in ("filter_where", "filter_expr")
                        and ops[i + 1][0] == "groupby_agg"):
                    agg_tbl = _try_execute_filter_aggregate(
                        tbl, ops[i], None, ops[i + 1], self._resolve_exec, execution,
                    )
                    if agg_tbl is not None:
                        tbl = agg_tbl
                        i += 2
                        continue
                if (i + 1 < n_ops
                        and ops[i][0] == "project"
                        and ops[i + 1][0] == "groupby_agg"):
                    agg_tbl = _try_execute_filter_aggregate(
                        tbl, None, ops[i], ops[i + 1], self._resolve_exec, execution,
                    )
                    if agg_tbl is not None:
                        tbl = agg_tbl
                        i += 2
                        continue
                # S3: Fused filter.project() (computed outputs or emit_null).
                if (i + 1 < n_ops
                        and ops[i][0] in ("filter_where", "filter_expr")
                        and ops[i + 1][0] == "project"):
                    fp_tbl = _try_execute_filter_project(
                        tbl, ops[i], ops[i + 1], self._resolve_exec, execution,
                    )
                    if fp_tbl is not None:
                        tbl = fp_tbl
                        i += 2
                        continue
            op = ops[i]
            kind = op[0]
            # S3: Zero-copy dead-column pruning before row-moving operators.
            if (live_before is not None and live_before[i] is not None
                    and kind in ("filter_expr", "filter_where", "filter_mask", "sort_by", "top_k", "join")):
                if not (kind in ("filter_expr", "filter_mask") and op[2] == "emit_null"):
                    cur_names = tbl.column_names
                    req_before, opt_before = live_before[i]
                    if (len(set(cur_names)) == len(cur_names)
                            and req_before.issubset(cur_names)):
                        keep = [nm for nm in cur_names if nm in req_before or nm in opt_before]
                        if keep and len(keep) < len(cur_names):
                            tbl = tbl.select(*keep)
            if kind == "filter_expr":
                _, pred, null_sel, overflow, ex = op
                res_ex = self._resolve_exec(ex, execution)
                used_dead_pred_path = False
                if null_sel == "drop" and live_after is not None and live_after[i] is not None:
                    cur_names = tbl.column_names
                    req_after, opt_after = live_after[i]
                    pred_cols = _expr_referenced_columns(pred)
                    if (len(set(cur_names)) == len(cur_names)
                            and req_after.issubset(cur_names)
                            and pred_cols.issubset(cur_names)):
                        keep_after = [nm for nm in cur_names if nm in req_after or nm in opt_after]
                        if not keep_after and _ast_is_known_bool(pred, tbl.schema):
                            cnt = tbl._count_expr(pred, overflow=overflow, execution=res_ex)
                            tbl = Table._empty_columns_table(tbl._context, cnt)
                            used_dead_pred_path = True
                        elif (keep_after and pred_cols and len(keep_after) < len(cur_names)
                              and _ast_is_known_bool(pred, tbl.schema)):
                            pred_order = [nm for nm in cur_names if nm in pred_cols]
                            mask_tbl = tbl.select(*pred_order).project(
                                {"__ma_pred__": pred}, overflow=overflow, execution=res_ex
                            )
                            mask_col = mask_tbl.column(0)
                            if pa.types.is_boolean(mask_col.type):
                                tbl = tbl.select(*keep_after).filter(
                                    mask_col, null_selection="drop", execution=res_ex
                                )
                                used_dead_pred_path = True
                if not used_dead_pred_path:
                    tbl = tbl._filter_expr(
                        pred, null_selection=null_sel, overflow=overflow, execution=res_ex
                    )
            elif kind == "filter_mask":
                _, mask, null_sel, ex = op
                if schema_only:
                    i += 1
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
                if isinstance(other, Dataset):
                    rhs = collected_rhs.pop(id(op), None)
                    if rhs is None:
                        rhs = other.collect(execution=execution)
                else:
                    rhs = other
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
                # Leave head/slice in place. A complete prefix is a no-op
                # for Table.head, and slice still needs to apply its offset.
                prefix = None if schema_only else _sort_prefix_length(ops, i)
                tbl = tbl._sort_by(
                    by, ascending=ascending, nulls=nulls,
                    execution=self._resolve_exec(ex, execution), prefix=prefix,
                )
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
            i += 1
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
            if not self._ops and self._base_schema is not None and not _expr_can_error(predicate, overflow):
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
                    parquet_path=self._parquet_path,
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
            parquet_path=source._parquet_path if schema is None else None,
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
        path = None
        if fmt == "parquet" and schema is None and isinstance(source, (str, os.PathLike)) and Path(source).is_file():
            path = source
        return Dataset("pa_dataset", pa_d, pa_d.schema, parquet_path=path, context=context, execution=execution)

    if hasattr(source, "__arrow_c_stream__"):
        ctx = context if context is not None else get_context()
        tbl = make_table(source, context=ctx)
        return Dataset("ma_table", tbl, tbl.schema, context=ctx, execution=execution)

    raise TypeError(
        f"unsupported dataset source of type {type(source).__name__}; expected path, pyarrow.dataset.Dataset, "
        "Table, DataFrame or LazyFrame"
    )
