"""Transparent Metal acceleration for pandas' Arrow-backed (PyArrow) dtypes.

    import metal_arrow.pandas
    metal_arrow.pandas.enable()

After ``enable()``, row selection (take, iloc/loc with positions, boolean
filtering, reindex) and sorting (``sort_values``, ``argsort``) on
``pd.ArrowDtype`` columns of supported types run through metal-arrow once
inputs are large enough. Everything else, and every unsupported dtype, option
or size, uses pandas' and PyArrow's original code. Results are identical to
the original path. ``status()`` reports what ran natively and why other calls
fell back.

Set ``MA_PANDAS_R4_PILOT=1`` before calling ``enable()`` to exercise the
staged relational hooks on an M4 Max with Python 3.13.3, pandas 3.0.5 or
3.1.1, PyArrow 20.0.0 and NumPy 2.5.2. These hooks cover aligned Arrow
boolean frame selection, single-key left merges, and grouped sums of Arrow
int64 values. See ``status()["relational_hooks"]`` for installation decisions.

Importing this module changes nothing; dtypes and reader defaults are never
changed. Environment variables: ``MA_PANDAS_MIN_ROWS`` (one threshold for
every operation), ``MA_PANDAS_EXECUTION`` (gpu, cpu or auto),
``MA_PANDAS_STRICT=1`` (raise native errors instead of falling back),
``MA_MEMORY_LIMIT`` and ``MA_RESIDENCY_BYTES`` (bytes).
"""
import contextlib

from .. import _residency
from . import _patch, _routing

__all__ = ["enable", "disable", "disabled", "status", "configure", "reset_stats"]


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
    """operations: subset of take, filter, argsort, lexsort, frame_filter, left_join, group_sum. min_rows: int or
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
        "relational_hooks": dict(_patch.relational_hooks),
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
