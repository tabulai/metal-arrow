"""Routing configuration and telemetry for the pandas integration."""
import os
import threading
from collections import Counter, defaultdict

from .. import _ffi as f

# take, filter, argsort and lexsort act on pd.ArrowDtype columns. numpy_argsort
# and numpy_lexsort are the same sorts on pandas' default NumPy-backed columns,
# kept apart because pandas' own path there is slower and crosses over earlier.
OPERATIONS = ("take", "filter", "argsort", "lexsort", "numpy_argsort", "numpy_lexsort")
# Operations only accelerator mode installs, through pandas' private internals
# (ADR 0012). numpy_take counts gathered elements, not rows, and numpy_join
# the rows of both sides.
ACCELERATOR_OPERATIONS = ("numpy_take", "numpy_join", "numpy_factorize")

# Conservative row-count thresholds below which the original pandas or PyArrow
# path is faster once conversion is included. bench/pandas_dropin/sweep.py
# measures replacements; MA_PANDAS_MIN_ROWS overrides every operation.
DEFAULT_MIN_ROWS = {
    "take": 1 << 18,
    "filter": 1 << 18,
    "argsort": 1 << 15,
    "lexsort": 1 << 15,
    "numpy_argsort": 1 << 17,
    "numpy_lexsort": 1 << 16,
    "numpy_take": 1 << 19,
    "numpy_join": 1 << 20,
    "numpy_factorize": 1 << 19,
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


def _env_execution():
    value = os.environ.get("MA_PANDAS_EXECUTION", "").lower()
    return {"gpu": f.GPU, "cpu": f.CPU, "auto": f.AUTO}.get(value)


class Config:
    def __init__(self):
        self.enabled = False
        self.strict = os.environ.get("MA_PANDAS_STRICT", "") not in ("", "0")
        self.execution = _env_execution()  # None: GPU with Metal storage, else CPU
        override = os.environ.get("MA_PANDAS_MIN_ROWS")
        self.chip = _chip()
        measured = {} if override else _measured_min_rows(self.chip)
        self.min_rows = {op: int(override) if override else measured.get(op, rows)
                         for op, rows in DEFAULT_MIN_ROWS.items()}
        self.operations = set(OPERATIONS) | set(ACCELERATOR_OPERATIONS)


config = Config()
_counts = defaultdict(Counter)       # op -> {"native": n, "fallback": n}
_reasons = Counter()                 # (op, reason) -> n
_seconds = defaultdict(Counter)      # op -> {"native": s, "fallback": s}
_stats_lock = threading.Lock()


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


def active():
    """True while this thread is inside a native route (fallbacks bypass routing)."""
    return getattr(_local, "depth", 0) > 0


def fallback_reason(op, rows):
    if not config.enabled or op not in config.operations:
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
