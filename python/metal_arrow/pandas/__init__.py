"""Transparent Metal acceleration and public ``.ma`` accessors for pandas (2.2+ and 3.x).

Accelerator mode runs unchanged pandas code and sends supported operations to
metal-arrow. Switch it on in any of three ways:

    %load_ext metal_arrow.pandas                      # in a notebook
    python -m metal_arrow.pandas [--report] script.py # for a script
    import metal_arrow.pandas; metal_arrow.pandas.install()

Everything it does not accelerate runs on pandas exactly as before, and
``report()`` shows which calls ran where.

    import metal_arrow as ma
    import metal_arrow.pandas as mp

    # 1. Explicit resident relational pipeline via public accessors or ma.from_pandas:
    out = (
        df.ma.filter(ma.col("qty") > 2)
        .with_columns(rev=ma.col("qty") * ma.col("price"))
        .groupby("region")
        .agg(total_rev=("rev", "sum"))
        .to_pandas()
    )

    # 2. Accelerator mode for unchanged pandas code:
    mp.install()

Importing ``metal_arrow.pandas`` registers the official public ``df.ma`` and
``s.ma`` accessors via ``pandas.api.extensions`` without modifying any pandas
methods, dtypes or reader defaults.

After ``install()`` these run through metal-arrow for pandas' default
NumPy-backed columns, each once its input meets a row threshold:

- Sorting (``numpy_argsort`` for Series and single-key sorting,
  ``numpy_lexsort`` for multi-key ``sort_values``) of integer, float, Boolean
  and datetime-like columns, on the GPU. Rows with equal keys keep their
  original order for every ``kind``, which pandas promises only for stable
  kinds.
- Gathering rows (``numpy_take``): ``iloc``, ``take``, Boolean filters,
  reindexing and the reordering after a sort or merge, on several threads.
- Merge key matching (``numpy_join``): ``merge`` with ``how="inner"`` or
  ``"left"`` on one integer or datetime column key whose values on the right
  are unique. pandas matches a left join on the right frame's index, which
  ``DataFrame.join`` does by default, and a join of two indexes without this
  step, so those stay on pandas.
- Group keys (``numpy_factorize``): a ``groupby`` that sorts its groups (the
  default), ``pivot_table``, ``crosstab`` and ``astype("category")`` on an
  integer key whose values span at most twice the row count.

The last three hook private pandas internals and are installed only on the
pandas versions they were tested with, today the 3.0 series (ADR 0012).
``enable()`` is the narrower mode that does not install them, but it does not
remove hooks that ``install()`` put in place earlier: ``uninstall()`` does.
For ``pd.ArrowDtype`` columns, ``argsort``, ``lexsort``, ``take``
(iloc/loc/reindex with positions and DataFrame boolean filtering) and
``filter`` (Series boolean mask indexing) run through metal-arrow in both
modes. Unsupported dtypes, options or small inputs use
pandas' and PyArrow's original code with identical results. For full
relational speed (expression projection, joins, grouped aggregations, top-k),
use ``ma.from_pandas(df)`` or ``df.ma``.

Environment variables: ``MA_PANDAS_MIN_ROWS`` (one threshold for every
operation, a whole number such as 0, 100000 or 1e6), ``MA_PANDAS_EXECUTION``
(gpu, cpu or auto), ``MA_PANDAS_STRICT=1`` (raise native errors instead of
falling back), ``MA_PANDAS_REPORT=1`` (print the report when
``python -m metal_arrow.pandas`` ends), ``MA_MEMORY_LIMIT`` and
``MA_RESIDENCY_BYTES`` (bytes).
"""
import contextlib
from collections.abc import Mapping

from .. import _residency
from .._table import from_pandas
from . import _patch, _routing
from ._accessor import DataFrameAccessor, SeriesAccessor, register_accessors

__all__ = [
    "install",
    "uninstall",
    "report",
    "enable",
    "disable",
    "disabled",
    "status",
    "configure",
    "reset_stats",
    "register_accessors",
    "from_pandas",
    "DataFrameAccessor",
    "SeriesAccessor",
]

try:
    register_accessors()
except ImportError:
    pass


def enable(operations=None, min_rows=None, execution=None, strict=None):
    """Install the patches (once) and route supported operations natively.

    enable() installs the five entry points of ADR 0010 and ADR 0011, not the
    private hooks of accelerator mode. Hooks that install() put in place stay
    in place and keep routing until uninstall()."""
    configure(operations=operations, min_rows=min_rows, execution=execution, strict=strict)
    _patch.install()
    _routing.config.enabled = True


def disable(restore=False):
    """Stop routing. restore=True also reinstates pandas' original methods."""
    _routing.config.enabled = False
    if restore:
        _patch.uninstall()


def install(operations=None, min_rows=None, execution=None, strict=None):
    """Switch accelerator mode on for this process.

    It does what enable() does and, on a tested pandas version, also hooks
    pandas' private internals (ADR 0012): the gather behind take, iloc, Boolean
    filtering and the reordering after a sort or merge, the key matching of
    merges, and the group keys of group-bys."""
    enable(operations=operations, min_rows=min_rows, execution=execution, strict=strict)
    _patch.install_accelerator()


def uninstall():
    """Switch accelerator mode off and reinstate pandas' original methods.

    Call it only while no other thread is using pandas."""
    disable(restore=True)


@contextlib.contextmanager
def disabled():
    """Run everything inside the block on the original pandas/PyArrow path.

    The block covers the thread, or asyncio task, that opens it. Other threads
    keep routing, and blocks in several threads may overlap and end in any
    order."""
    previous = _routing._suspended.get()
    _routing._suspended.set(True)
    try:
        yield
    finally:
        _routing._suspended.set(previous)


def configure(operations=None, min_rows=None, execution=None, strict=None):
    """operations: subset of take, filter, argsort, lexsort, numpy_argsort,
    numpy_lexsort and, for accelerator mode, numpy_take, numpy_join and
    numpy_factorize. min_rows: a whole number of rows (0 or more) for every
    operation, or {operation: rows}. execution: "gpu", "cpu" or "auto".
    Invalid arguments raise before anything changes."""
    config = _routing.config
    known = (*_routing.OPERATIONS, *_routing.ACCELERATOR_OPERATIONS)
    # Check every argument before changing anything.
    if operations is not None:
        if isinstance(operations, str):
            raise TypeError(f"operations must be a collection of operation names, not the string {operations!r}")
        unknown = set(operations) - set(known)
        if unknown:
            raise ValueError(f"unknown operations: {sorted(map(str, unknown))}")
    if min_rows is not None:
        if isinstance(min_rows, Mapping):
            unknown = set(min_rows) - set(known)
            if unknown:
                raise ValueError(f"unknown operations in min_rows: {sorted(map(str, unknown))}")
            thresholds = {op: _routing.row_count(rows, f"min_rows[{op!r}]") for op, rows in min_rows.items()}
        else:
            thresholds = dict.fromkeys(known, _routing.row_count(min_rows))
    if execution is not None and execution not in _routing.EXECUTIONS:
        raise ValueError(f"execution must be 'gpu', 'cpu' or 'auto', not {execution!r}")
    if operations is not None:
        config.operations = set(operations)
    if min_rows is not None:
        config.min_rows.update(thresholds)
    if execution is not None:
        config.execution = _routing.EXECUTIONS[execution]
    if strict is not None:
        config.strict = bool(strict)


def status():
    """Counts of native and fallback calls, fallback reasons and residency.

    ``enabled`` says whether calls made here route: it is False inside a
    disabled() block of this thread."""
    from .._context import _context
    counts, reasons = _routing.snapshot()
    config = _routing.config
    native = None
    if _context is not None and _context.handle is not None:
        native = {"metal_storage": _context.metal, **_context.counters()}
    return {
        "enabled": _routing.routing(),
        "installed": bool(_patch._installed),
        "operations": sorted(op for op in config.operations
                             if op in _routing.OPERATIONS or op in _patch.accelerator_operations()),
        "accelerator_hooks": _patch.accelerator_operations(),
        "min_rows": dict(config.min_rows),
        "calls": counts,
        "seconds": _routing.seconds(),
        "fallback_reasons": reasons,
        "residency": {**_residency.stats, "resident_bytes": _residency.resident_bytes()},
        "native": native,
    }


def reset_stats():
    _routing.reset()
    for name in _residency.stats:
        _residency.stats[name] = 0


_REPORT_NAMES = {"numpy_argsort": "sort, one key", "numpy_lexsort": "sort, several keys",
                 "numpy_take": "gather rows", "numpy_join": "merge key matching",
                 "numpy_factorize": "group keys",
                 "argsort": "sort, one key (Arrow)", "lexsort": "sort, several keys (Arrow)",
                 "take": "take by position (Arrow)", "filter": "Boolean filter (Arrow)"}


def report(since=None):
    """A text table of the calls accelerator mode saw: how many ran on
    metal-arrow, how many pandas ran and why, and the time spent in each.

    It covers only the calls accelerator mode can route: sorts, gathers, merge
    key matching and group keys. The rest of the program, such as the
    aggregation of a group-by, runs on pandas and is not counted. Pass an
    earlier ``status()`` as ``since`` to report only what happened after it.
    """
    now = status()
    earlier = since or {}

    def delta(section, op, key):
        return now[section].get(op, {}).get(key, 0) - earlier.get(section, {}).get(op, {}).get(key, 0)

    rows, native_calls, pandas_calls = [], 0, 0
    for op in _REPORT_NAMES:
        native, fallback = delta("calls", op, "native"), delta("calls", op, "fallback")
        if not native and not fallback:
            continue
        native_calls += native
        pandas_calls += fallback
        reasons = []
        for label, count in now["fallback_reasons"].items():
            count -= earlier.get("fallback_reasons", {}).get(label, 0)
            if count and label.startswith(op + ": "):
                reasons.append((count, label[len(op) + 2:]))
        why = ", ".join(f"{count} x {reason}" for count, reason in sorted(reasons, reverse=True))
        rows.append((_REPORT_NAMES[op], native, delta("seconds", op, "native"), fallback,
                     delta("seconds", op, "fallback"), why))
    state = "on" if now["enabled"] else "off"
    if not rows:
        return f"metal_arrow.pandas accelerator mode is {state}: it has seen no call it can route"
    lines = [f"metal_arrow.pandas accelerator mode is {state}: {native_calls} of {native_calls + pandas_calls} "
             "calls it can route ran on metal-arrow",
             f"{'operation':26} {'metal-arrow':>11} {'seconds':>8} {'pandas':>7} {'seconds':>8}  why pandas ran it"]
    for name, native, native_s, fallback, fallback_s, why in rows:
        lines.append(f"{name:26} {native:>11} {native_s:>8.3f} {fallback:>7} {fallback_s:>8.3f}  {why}".rstrip())
    return "\n".join(lines)


def load_ipython_extension(ipython):
    """``%load_ext metal_arrow.pandas`` switches accelerator mode on.

    It adds ``%metal_arrow.pandas.report`` (the report so far) and
    ``%%metal_arrow.pandas.report`` (run the cell, then report on that cell).
    """
    install()

    def report_magic(line, cell=None):
        if cell is None:
            print(report())
            return
        before = status()
        ipython.run_cell(cell)
        print(report(since=before))

    ipython.register_magic_function(report_magic, magic_kind="line_cell", magic_name="metal_arrow.pandas.report")


def unload_ipython_extension(ipython):
    """``%unload_ext metal_arrow.pandas`` switches accelerator mode off."""
    uninstall()
