"""Explicit benchmark-only overlap of device bootstrap and native-library load.

Import and enter this scope after the benchmark's cold timer starts, and exit it
before recording context initialization as complete. Normal adapter imports,
installed wheels, and constructors outside this scope never use this helper.
The caller explicitly selects a Metal experiment and supplies its helper path;
this module neither discovers companions nor changes the production fallback.
"""

import ctypes as c
from functools import wraps
import os
import threading
from time import perf_counter_ns


class BootstrapError(RuntimeError):
    """The explicitly selected bootstrap experiment could not complete."""


_activation_lock = threading.Lock()
_active_scope = None


def _after_fork():
    global _activation_lock
    _activation_lock = threading.Lock()
    scope = _active_scope
    if scope is not None:
        scope.forked = True
        # A different parent thread may own the shared-context lock. The child
        # must reach our guard instead of waiting on that inherited lock.
        if scope.context_module is not None:
            scope.context_module._lock = threading.Lock()


os.register_at_fork(after_in_child=_after_fork)


def _record(record, name, begin):
    end = perf_counter_ns()
    record["calls"].append({"name": name, "start_ns": begin, "end_ns": end,
                            "ms": (end - begin) / 1e6})


def _load_helper(path):
    library = c.CDLL(path)
    signatures = {
        "ma_bootstrap_begin_v1": ([c.POINTER(c.c_void_p)], c.c_int),
        "ma_bootstrap_wait_v1": ([c.c_void_p], c.c_int),
        "ma_bootstrap_release_v1": ([c.c_void_p], None),
        "ma_bootstrap_policy_v1": ([c.c_void_p, c.POINTER(c.c_uint), c.POINTER(c.c_int),
                                     c.POINTER(c.c_uint), c.POINTER(c.c_int)], c.c_int),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, result
    return library


class _BootstrapScope:
    def __init__(self, helper_path):
        self.path = os.fspath(helper_path)
        self.pid = os.getpid()
        self.forked = False
        self.context_module = None
        self.original = None
        self.wrapper = None
        self.receipt = {"helper_library": self.path, "initializations": []}

    def __enter__(self):
        try:
            global _active_scope
            with _activation_lock:
                if _active_scope is not None:
                    raise BootstrapError("a bootstrap benchmark scope is already active")
                from metal_arrow import _context, _ffi

                self.context_module, self.ffi = _context, _ffi
                self.original = _context.Context.__init__

                @wraps(self.original)
                def initialize(context, lib=None, storage=None, memory_limit=None):
                    if self.forked or os.getpid() != self.pid:
                        # Before macore is loaded, its own PID guard cannot know
                        # about helper work inherited from the parent. Within this
                        # active experiment only an explicitly CPU constructor is
                        # safe; a supplied fresh core must not bypass this guard.
                        if storage == self.ffi.CPU_STORAGE:
                            return self.original(context, lib, storage, memory_limit)
                        raise BootstrapError("bootstrap benchmark is unavailable after fork")
                    # Explicit constructors in the parent retain the ordinary path.
                    if lib is not None or storage is not None:
                        return self.original(context, lib, storage, memory_limit)
                    return self._initialize(context, memory_limit)

                self.wrapper = initialize
                try:
                    _active_scope = self
                    _context.Context.__init__ = initialize
                except BaseException:
                    try:
                        _context.Context.__init__ = self.original
                    finally:
                        if _active_scope is self:
                            _active_scope = None
                    raise
            return self.receipt
        except BaseException:
            # Cover exceptions leaving the activation lock or returning the
            # receipt as well as the constructor assignment itself.
            if _active_scope is self:
                try:
                    self.context_module.Context.__init__ = self.original
                finally:
                    _active_scope = None
            raise

    def _initialize(self, context, memory_limit):
        try:
            return self._initialize_owned(context, memory_limit)
        except BaseException:
            # This guard also covers exceptions delivered during native release
            # or receipt creation. A failed constructor cannot publish its core
            # handle, even if the ordinary constructor had already succeeded.
            if getattr(context, "handle", None) is not None:
                context.close()
            raise

    def _initialize_owned(self, context, memory_limit):
        record = {"pid": os.getpid(), "started": False, "begin_status": None,
                  "wait_status": None, "released": False, "calls": []}
        self.receipt["initializations"].append(record)
        # The native begin call writes ownership into this preallocated slot.
        # An exception delivered at ctypes return cannot lose the owned token.
        token = c.c_void_p()
        helper = None
        try:
            begin = perf_counter_ns()
            helper = _load_helper(self.path)
            _record(record, "helper_load", begin)
            begin = perf_counter_ns()
            status = helper.ma_bootstrap_begin_v1(c.byref(token))
            record["begin_status"] = status
            record["started"] = bool(token.value)
            _record(record, "helper_begin", begin)
            if status or not token.value:
                raise BootstrapError(f"bootstrap begin failed with status {status}")

            begin = perf_counter_ns()
            library = self.ffi.load()
            _record(record, "main_load", begin)
            begin = perf_counter_ns()
            status = helper.ma_bootstrap_wait_v1(token)
            record["wait_status"] = status
            _record(record, "helper_wait", begin)
            if status:
                raise BootstrapError(f"bootstrap wait failed with status {status}")

            requested, relative, actual, actual_relative = c.c_uint(), c.c_int(), c.c_uint(), c.c_int()
            begin = perf_counter_ns()
            status = helper.ma_bootstrap_policy_v1(token, c.byref(requested), c.byref(relative),
                                                    c.byref(actual), c.byref(actual_relative))
            record["policy"] = {"status": status, "requested_qos": requested.value,
                                "requested_relative": relative.value, "actual_qos": actual.value,
                                "actual_relative": actual_relative.value}
            _record(record, "helper_policy", begin)
            if status or (requested.value, relative.value) != (actual.value, actual_relative.value):
                raise BootstrapError("bootstrap worker did not preserve caller scheduling policy")

            begin = perf_counter_ns()
            self.original(context, library, None, memory_limit)
            _record(record, "context_probe", begin)
            if not context.metal:
                # This is an explicit Metal-only experiment, not a production
                # fallback route. A CPU result cannot count as an overlap run.
                context.close()
                raise BootstrapError("bootstrap benchmark requires a Metal context")
        finally:
            if token.value and helper is not None:
                record["started"] = True
                begin = perf_counter_ns()
                helper.ma_bootstrap_release_v1(token)
                record["released"] = True
                _record(record, "helper_release", begin)

    def __exit__(self, exception_type, exception, traceback):
        global _active_scope
        # Constructors are synchronous and own their cleanup independently.
        # The harness exits immediately after get_context returns. Concurrent
        # test callers join their threads before exiting their shared scope.
        # There is no scope-level waiter to inherit or strand on interruption.
        try:
            if self.context_module is not None:
                self.context_module.Context.__init__ = self.original
        finally:
            if _active_scope is self:
                _active_scope = None
        return False


def bootstrap_context(helper_path):
    """Scope one explicit Metal bootstrap benchmark and retain its receipt.

    Enter only after starting the cold timer. Exit immediately after the shared
    context is ready, before its end timestamp; this includes patch restoration
    and every helper join/release in startup. The helper is a separately built,
    versioned benchmark artifact, never part of an installed adapter package.
    """
    return _BootstrapScope(helper_path)
