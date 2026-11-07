"""Explicit benchmark-only overlap of ordinary device probing and adapter import.

The same normal core image is reused; its raw and ordinary loader calls are both
timed. No companion, background GPU worker, production patch, or work before the
caller's cold timer is involved. Both strategies use the same owned import
thread and raw probe. Only their ordering differs.
"""

import ctypes as c
import importlib
import os
import signal
import threading
from time import perf_counter_ns


class InitializationError(RuntimeError):
    pass


class _Options(c.Structure):
    # Stable ma_context_options ABI, checked against the ordinary declarations
    # by tests. Keeping this tiny declaration local avoids importing the adapter
    # before the importer worker starts.
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("storage_kind", c.c_uint32), ("flags", c.c_uint32),
                ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


_entry_lock = threading.Lock()
_active_state = None
_module_pid = os.getpid()


def _after_fork():
    global _entry_lock
    _entry_lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork)


def _memory_limit():
    if os.environ.get("MA_MEMORY_LIMIT"):
        return int(os.environ["MA_MEMORY_LIMIT"])
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 4
    except (ValueError, OSError):
        return 8 << 30


def _record(receipt, name, begin):
    end = perf_counter_ns()
    receipt["calls"].append({"name": name, "start_ns": begin, "end_ns": end,
                             "ms": (end - begin) / 1e6})


def _bind(library):
    signatures = {
        "ma_context_create": ([c.POINTER(_Options), c.POINTER(c.c_void_p)], c.c_int),
        "ma_buffer_zeros": ([c.c_void_p, c.c_uint64, c.POINTER(c.c_void_p)], c.c_int),
        "ma_buffer_release": ([c.c_void_p], None),
        "ma_context_release": ([c.c_void_p], None),
    }
    # Complete all binding before creating any native owner.
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, result


def _load_core(path):
    return c.CDLL(path)


def _normal_context(before_normal_context, receipt):
    context_module = importlib.import_module("metal_arrow._context")
    ffi_module = importlib.import_module("metal_arrow._ffi")
    if before_normal_context is not None:
        before_normal_context(context_module, ffi_module)
    begin = perf_counter_ns()
    context = context_module.get_context()
    _record(receipt, "ordinary_context", begin)
    if os.path.realpath(context.lib._name) != os.path.realpath(receipt["core_library"]):
        raise InitializationError("raw probe and ordinary context selected different native libraries")
    return context


def initialize_polars(library_path, strategy="parallel", *, before_normal_context=None, receipt=None):
    """Return (adapter, ordinary shared context, receipt), after all work joins.

    Call inside the complete startup timer. The import worker retains its
    default scheduling policy in both strategies. Device initialization remains
    on the original caller. A failed raw probe is only a diagnostic: the normal
    context still chooses Metal/CPU or reports the authoritative error.
    """
    global _active_state
    pid = os.getpid()
    # Check before touching a lock or joining threads inherited from a parent.
    if pid != _module_pid or (_active_state is not None and _active_state[0] != pid):
        raise InitializationError("context preparation is unavailable during inherited startup")
    if strategy not in ("parallel", "sequential"):
        raise ValueError("strategy must be parallel or sequential")
    state = (pid, object())
    try:
        with _entry_lock:
            if _active_state is not None:
                raise InitializationError("a context preparation experiment is already active")
            _active_state = state
        return _initialize(library_path, strategy, before_normal_context, receipt, pid)
    finally:
        if os.getpid() == pid and _active_state is state:
            _active_state = None


def _initialize(library_path, strategy, before_normal_context, receipt, pid):
    if receipt is None:
        receipt = {}
    receipt.update(strategy=strategy, core_library=os.fspath(library_path), creator_pid=pid,
                   worker_pid=None, joined=False, raw_success=False, probe_context_status=None,
                   probe_buffer_status=None, probe_context_released=False,
                   probe_buffer_released=False, caller_native_id=threading.get_native_id(),
                   worker_native_id=None, caller_mask_restored=False,
                   worker_mask_restored=False, worker_start_completed=False,
                   worker_start_ambiguous=False, calls=[])
    if not hasattr(signal, "pthread_sigmask"):
        raise InitializationError("context preparation requires pthread_sigmask")
    go, finished, cancelled = threading.Event(), threading.Event(), threading.Event()
    imported = {}
    inherited_mask = None

    def import_adapter():
        try:
            go.wait()
            receipt["worker_pid"] = os.getpid()
            receipt["worker_native_id"] = threading.get_native_id()
            # Start blocks SIGINT only until ownership is established. Restore
            # the worker's inherited mask after the gate, as well as the caller's.
            signal.pthread_sigmask(signal.SIG_SETMASK, inherited_mask)
            receipt["worker_mask_restored"] = signal.pthread_sigmask(signal.SIG_BLOCK, set()) == inherited_mask
            if cancelled.is_set():
                return
            begin = perf_counter_ns()
            try:
                imported["adapter"] = importlib.import_module("metal_arrow.polars")
            finally:
                _record(receipt, "adapter_import", begin)
        except BaseException as error:
            imported["error"] = error
        finally:
            finished.set()

    worker = threading.Thread(target=import_adapter, name="metal-arrow-adapter-import")
    library = None
    raw_context, raw_buffer = c.c_void_p(), c.c_void_p()
    pending_error = None

    def release_importer():
        if not go.is_set():
            begin = perf_counter_ns()
            go.set()
            _record(receipt, "import_go", begin)

    def join_importer():
        nonlocal pending_error
        if os.getpid() != pid:
            raise InitializationError("cannot join an importer inherited from another process")
        if worker.ident is None:
            return
        begin = perf_counter_ns()
        # Event.wait does not mark a still-running thread as stopped when
        # interrupted. Preserve the exception, finish the owned import, then
        # propagate it after all native owners have been released.
        while not finished.is_set():
            try:
                finished.wait()
            except BaseException as error:
                cancelled.set()
                if pending_error is None:
                    pending_error = error
        while True:
            try:
                worker.join()
                break
            except BaseException as error:
                cancelled.set()
                if pending_error is None:
                    pending_error = error
        receipt["joined"] = True
        _record(receipt, "join", begin)

    try:
        try:
            begin = perf_counter_ns()
            # Defer caller-directed SIGINT during start/ownership publication.
            # This is not immunity to arbitrary asynchronous exceptions or
            # process-directed signals handled by another existing thread.
            # No signal handler or process-wide policy is changed.
            inherited_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
            receipt["caller_signal_mask"] = sorted(int(value) for value in inherited_mask)
            try:
                worker.start()
                receipt["worker_start_completed"] = True
            except BaseException:
                receipt["worker_start_ambiguous"] = worker.ident is None
                raise
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, inherited_mask)
                receipt["caller_mask_restored"] = signal.pthread_sigmask(signal.SIG_BLOCK, set()) == inherited_mask
            _record(receipt, "worker_start", begin)
            try:
                if c.sizeof(_Options) != 48 or c.sizeof(c.c_void_p) != 8:
                    raise InitializationError("raw context probe requires the stable 64-bit ABI")
                options = _Options(48, 1, 2, 0, _memory_limit(), 0)
                begin = perf_counter_ns()
                library = _load_core(receipt["core_library"])
                _record(receipt, "core_load", begin)
                begin = perf_counter_ns()
                _bind(library)
                _record(receipt, "core_bind", begin)
                begin = perf_counter_ns()
                status = library.ma_context_create(c.byref(options), c.byref(raw_context))
                receipt["probe_context_status"] = status
                _record(receipt, "probe_create", begin)
                release_importer()
                if strategy == "sequential":
                    join_importer()
                if not status and raw_context.value and pending_error is None:
                    begin = perf_counter_ns()
                    status = library.ma_buffer_zeros(raw_context, 8, c.byref(raw_buffer))
                    receipt["probe_buffer_status"] = status
                    receipt["raw_success"] = not status and bool(raw_buffer.value)
                    _record(receipt, "probe_allocate", begin)
            except Exception as error:
                receipt["raw_error"] = f"{type(error).__name__}: {error}"
                # Preserve ordinary CPU/no-device/old-library fallback. The
                # benchmark separately requires a successful raw Metal probe.
        except BaseException as error:
            cancelled.set()
            pending_error = error
    finally:
        try:
            try:
                release_importer()
            finally:
                # Even receipt/logging failure after opening the gate must not
                # skip the join and leave an importer running beyond cleanup.
                if not receipt["joined"]:
                    join_importer()
        finally:
            if os.getpid() == pid and library is not None:
                try:
                    if raw_buffer.value:
                        begin = perf_counter_ns()
                        library.ma_buffer_release(raw_buffer)
                        receipt["probe_buffer_released"] = True
                        _record(receipt, "probe_buffer_release", begin)
                finally:
                    if raw_context.value:
                        begin = perf_counter_ns()
                        library.ma_context_release(raw_context)
                        receipt["probe_context_released"] = True
                        _record(receipt, "probe_context_release", begin)
    if pending_error is not None:
        raise pending_error
    if "error" in imported:
        raise imported["error"]
    if os.getpid() != pid:
        raise InitializationError("cannot initialize a context in an inherited startup")
    context = _normal_context(before_normal_context, receipt)
    receipt["startup_ready_ns"] = perf_counter_ns()
    return imported["adapter"], context, receipt
