"""Transparent Metal acceleration and public ``.ma`` accessors for pandas (2.2+ and 3.x).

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

    # 2. Optional drop-in ArrowExtensionArray / lexsort_indexer acceleration:
    mp.enable()

Importing ``metal_arrow.pandas`` registers the official public ``df.ma`` and
``s.ma`` accessors via ``pandas.api.extensions`` without modifying any pandas
methods, dtypes or reader defaults.

After ``enable()``, the four clean ``pd.ArrowDtype`` entry points — ``take``
(iloc/loc/reindex with positions and DataFrame boolean filtering), ``filter``
(Series boolean mask indexing), ``argsort`` (Series and single-key sorting),
and ``lexsort`` (multi-key ``sort_values`` via ``lexsort_indexer``) — run
through metal-arrow across pandas 2.2+ and 3.x once inputs meet threshold.
Unsupported dtypes, options or small inputs use pandas' and PyArrow's original
code with identical results. For full relational speed (expression projection,
joins, grouped aggregations, top-k), use ``ma.from_pandas(df)`` or ``df.ma``.

Environment variables: ``MA_PANDAS_MIN_ROWS`` (one threshold for every
operation), ``MA_PANDAS_EXECUTION`` (gpu, cpu or auto), ``MA_PANDAS_STRICT=1``
(raise native errors instead of falling back), ``MA_MEMORY_LIMIT`` and
``MA_RESIDENCY_BYTES`` (bytes).
"""
import contextlib

from .. import _residency
from .._table import from_pandas
from . import _patch, _routing
from ._accessor import DataFrameAccessor, SeriesAccessor, register_accessors

__all__ = [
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
    """Install the patches (once) and route supported operations natively."""
    configure(operations=operations, min_rows=min_rows, execution=execution, strict=strict)
    _patch.install()
    _routing.config.enabled = True


def disable(restore=False):
    """Stop routing. restore=True also reinstates pandas' original methods."""
    _routing.config.enabled = False
    if restore:
        _patch.uninstall()


@contextlib.contextmanager
def disabled():
    """Temporarily run everything on the original pandas/PyArrow path."""
    previous = _routing.config.enabled
    _routing.config.enabled = False
    try:
        yield
    finally:
        _routing.config.enabled = previous


def configure(operations=None, min_rows=None, execution=None, strict=None):
    """operations: subset of take, filter, argsort, lexsort. min_rows: int or
    {operation: int}. execution: "gpu", "cpu" or "auto"."""
    from .. import _ffi as f
    config = _routing.config
    if operations is not None:
        unknown = set(operations) - set(_routing.OPERATIONS)
        if unknown:
            raise ValueError(f"unknown operations: {sorted(unknown)}")
        config.operations = set(operations)
    if min_rows is not None:
        if isinstance(min_rows, int):
            config.min_rows = {op: min_rows for op in _routing.OPERATIONS}
        else:
            config.min_rows.update(min_rows)
    if execution is not None:
        config.execution = {"gpu": f.GPU, "cpu": f.CPU, "auto": f.AUTO}[execution]
    if strict is not None:
        config.strict = bool(strict)


def status():
    """Counts of native and fallback calls, fallback reasons and residency."""
    from .._context import _context
    counts, reasons = _routing.snapshot()
    config = _routing.config
    native = None
    if _context is not None and _context.handle is not None:
        native = {"metal_storage": _context.metal, **_context.counters()}
    return {
        "enabled": config.enabled,
        "installed": bool(_patch._originals),
        "operations": sorted(config.operations),
        "min_rows": dict(config.min_rows),
        "calls": counts,
        "fallback_reasons": reasons,
        "residency": {**_residency.stats, "resident_bytes": _residency.resident_bytes()},
        "native": native,
    }


def reset_stats():
    _routing.reset()
    for name in _residency.stats:
        _residency.stats[name] = 0
