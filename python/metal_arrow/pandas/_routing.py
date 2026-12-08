"""Routing configuration and telemetry for the pandas integration."""
import contextvars
import numbers
import os
import threading
import warnings
from collections import Counter, defaultdict

from .. import _ffi as f

# take, filter, argsort and lexsort act on pd.ArrowDtype columns. numpy_argsort
# and numpy_lexsort are the same sorts on pandas' default NumPy-backed columns,
# kept apart because pandas' own path there is slower and crosses over earlier.
OPERATIONS = ("take", "filter", "argsort", "lexsort", "numpy_argsort", "numpy_lexsort")
# Operations only accelerator mode installs, through pandas' private internals
# (ADR 0012). numpy_take counts gathered elements, not rows, and numpy_join
# the rows of both sides.
ACCELERATOR_OPERATIONS = ("numpy_take", "numpy_join", "numpy_factorize",
                          "numpy_groupby_agg", "numpy_group_compress")

NEVER = 1 << 62  # a threshold no input reaches

# Row thresholds for chips that bench/pandas_dropin/sweep.py has not measured
# (thresholds.json holds the measured ones). Below a threshold the original
# pandas or PyArrow path is faster once conversion is included. Each is the
# highest crossover any measured chip showed, so that a chip nobody measured
# does not route an operation at sizes where the native route was slower
# elsewhere. The Arrow-backed filter never routes: PyArrow was faster at
# every size on the M4 Max.
DEFAULT_MIN_ROWS = {
    "take": 1 << 21,
    "filter": NEVER,
    "argsort": 1 << 22,
    "lexsort": 1 << 18,
    "numpy_argsort": 1 << 17,
    "numpy_lexsort": 1 << 16,
    "numpy_take": 1 << 19,
    "numpy_join": 1 << 20,
    "numpy_factorize": 1 << 19,
    "numpy_groupby_agg": 1 << 19,
    "numpy_group_compress": 1 << 19,
}


def _chip():
    from .._native import cpu_brand_string
    return cpu_brand_string()


def _measured_min_rows(machine):
    """Thresholds recorded by bench/pandas_dropin/sweep.py for this chip, if any."""
    import json
    from pathlib import Path
    path = Path(__file__).with_name("thresholds.json")
    if not path.exists():
        return {}
    try:
        return {op: int(rows) for op, rows in json.loads(path.read_text()).get(machine, {}).items()
                if op in DEFAULT_MIN_ROWS}
    except (OSError, ValueError):
        return {}


def row_count(value, what="min_rows"):
    """`value` as a row threshold: a whole number of rows, 0 or more."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{what} must be a whole number of rows, not {value!r}")
    if value < 0:
        raise ValueError(f"{what} must be 0 or more, not {value!r}")
    return int(value)


def _rows_from_text(text):
    """A row count written as digits or as a whole number in float notation such as 1e6."""
    try:
        number = int(text)
    except ValueError:
        number = float(text)  # raises ValueError for anything that is not a number
        if not number.is_integer():
            raise ValueError(text) from None
        number = int(number)
    return row_count(number)


def _env_min_rows():
    text = os.environ.get("MA_PANDAS_MIN_ROWS", "").strip()
    if not text:
        return None
    try:
        return _rows_from_text(text)
    except ValueError:
        warnings.warn(f"metal_arrow.pandas ignores MA_PANDAS_MIN_ROWS={text!r}: it must be a whole number "
                      "of rows, 0 or more", RuntimeWarning, stacklevel=2)
        return None


EXECUTIONS = {"gpu": f.GPU, "cpu": f.CPU, "auto": f.AUTO}


def _env_execution():
    value = os.environ.get("MA_PANDAS_EXECUTION", "").strip().lower()
    if value and value not in EXECUTIONS:
        warnings.warn(f"metal_arrow.pandas ignores MA_PANDAS_EXECUTION={value!r}: it must be gpu, cpu or auto",
                      RuntimeWarning, stacklevel=2)
    return EXECUTIONS.get(value)


class Config:
    def __init__(self):
        self.enabled = False
        self.strict = os.environ.get("MA_PANDAS_STRICT", "") not in ("", "0")
        self.execution = _env_execution()  # None: GPU with Metal storage, else CPU
        override = _env_min_rows()
        self.chip = _chip()
        measured = {} if override is not None else _measured_min_rows(self.chip)
        self.min_rows = {op: override if override is not None else measured.get(op, rows)
                         for op, rows in DEFAULT_MIN_ROWS.items()}
        self.operations = set(OPERATIONS) | set(ACCELERATOR_OPERATIONS)


config = Config()
_counts = defaultdict(Counter)       # op -> {"native": n, "fallback": n}
_reasons = Counter()                 # (op, reason) -> n
_seconds = defaultdict(Counter)      # op -> {"native": s, "fallback": s}
_stats_lock = threading.Lock()


def _after_fork_in_child():
    global _stats_lock
    # Another thread may have held the lock when the process forked.
    _stats_lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork_in_child)


def record(op, outcome, reason=None, *, gpu_dispatches=0, seconds=0.0):
    with _stats_lock:
        _counts[op][outcome] += 1
        if gpu_dispatches:
            _counts[op]["gpu_dispatches"] += gpu_dispatches
        if reason:
            _reasons[(op, reason)] += 1
        if seconds:
            _seconds[op][outcome] += seconds


def snapshot():
    with _stats_lock:
        return ({op: dict(counter) for op, counter in _counts.items()},
                {f"{op}: {reason}": n for (op, reason), n in _reasons.items()})


def seconds():
    """Wall time spent inside routed calls: op -> {"native": s, "fallback": s}."""
    with _stats_lock:
        return {op: dict(counter) for op, counter in _seconds.items()}


def reset():
    with _stats_lock:
        _counts.clear()
        _reasons.clear()
        _seconds.clear()


_local = threading.local()
# True inside metal_arrow.pandas.disabled(). A context variable, so that the
# block covers only the thread (or asyncio task) that opened it.
_suspended = contextvars.ContextVar("metal_arrow_pandas_disabled", default=False)


def routing():
    """True when calls made here may run natively: the mode is on and no disabled() block is open here."""
    return config.enabled and not _suspended.get()


def active():
    """True while this thread is inside a native route (fallbacks bypass routing)."""
    return getattr(_local, "depth", 0) > 0


def fallback_reason(op, rows):
    if not routing() or op not in config.operations:
        return "disabled"
    if active():
        return "reentrant"
    if rows < config.min_rows[op]:
        return "below threshold"
    return None


class bypass:
    def __enter__(self):
        _local.depth = getattr(_local, "depth", 0) + 1

    def __exit__(self, *_):
        _local.depth -= 1
