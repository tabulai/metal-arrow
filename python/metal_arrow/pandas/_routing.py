"""Routing configuration and telemetry for the pandas integration."""
import os
import threading
from collections import Counter, defaultdict

from .. import _ffi as f

OPERATIONS = ("take", "filter", "argsort", "lexsort")

# Conservative row-count thresholds below which the original PyArrow path is
# faster once conversion is included. bench/pandas_dropin/sweep.py measures
# replacements; MA_PANDAS_MIN_ROWS overrides every operation.
DEFAULT_MIN_ROWS = {"take": 1 << 18, "filter": 1 << 18, "argsort": 1 << 15, "lexsort": 1 << 15}


def _measured_min_rows():
    """Thresholds recorded by bench/pandas_dropin/sweep.py for this chip, if any."""
    import json
    import subprocess
    from pathlib import Path
    path = Path(__file__).with_name("thresholds.json")
    if not path.exists():
        return {}
    try:
        machine = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True, timeout=5).stdout.strip()
        return {op: int(rows) for op, rows in json.loads(path.read_text()).get(machine, {}).items()
                if op in DEFAULT_MIN_ROWS}
    except (OSError, ValueError, subprocess.SubprocessError):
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
        measured = {} if override else _measured_min_rows()
        self.min_rows = {op: int(override) if override else measured.get(op, rows)
                         for op, rows in DEFAULT_MIN_ROWS.items()}
        self.operations = set(OPERATIONS)


config = Config()
_counts = defaultdict(Counter)       # op -> {"native": n, "fallback": n}
_reasons = Counter()                 # (op, reason) -> n
_stats_lock = threading.Lock()


def record(op, outcome, reason=None):
    with _stats_lock:
        _counts[op][outcome] += 1
        if reason:
            _reasons[(op, reason)] += 1


def snapshot():
    with _stats_lock:
        return ({op: dict(counter) for op, counter in _counts.items()},
                {f"{op}: {reason}": n for (op, reason), n in _reasons.items()})


def reset():
    with _stats_lock:
        _counts.clear()
        _reasons.clear()


_local = threading.local()


def active():
    """True while this thread is inside a native route (fallbacks bypass routing)."""
    return getattr(_local, "depth", 0) > 0


class bypass:
    def __enter__(self):
        _local.depth = getattr(_local, "depth", 0) + 1

    def __exit__(self, *_):
        _local.depth -= 1
