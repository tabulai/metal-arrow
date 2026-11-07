"""Opt-in Polars startup with a native-owned, synchronously joined probe."""
import ctypes as c
import importlib
import os
import sys
import threading

from pathlib import Path


# Keep the small declarations needed before begin in this one module. The
# private _runtime module remains an alias for existing importers.
class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("storage_kind", c.c_uint32),
                ("flags", c.c_uint32), ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


# Keep the established public ctypes declaration's introspection/pickle name.
Options.__module__ = "metal_arrow._ffi"

def library_path():
    """MA_LIBRARY (or the older MA_S1_LIBRARY), then the installed copy, then a checkout build."""
    for variable in ("MA_LIBRARY", "MA_S1_LIBRARY"):
        if os.environ.get(variable):
            return Path(os.environ[variable])
    # Explicit overrides need neither fallback path resolution nor filesystem
    # probes. Resolve once only when searching the package and checkout.
    source = Path(__file__).resolve()
    for candidate in (source.parent / "lib" / "libmetalarrow.dylib",
                      source.parents[2] / ".build" / "s1" / "libmetalarrow.dylib"):
        if candidate.exists():
            return candidate
    raise OSError("libmetalarrow.dylib not found; install metal-arrow, build .build/s1 or set MA_LIBRARY")



def default_memory_limit():
    if os.environ.get("MA_MEMORY_LIMIT"):
        return int(os.environ["MA_MEMORY_LIMIT"])
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 4
    except (ValueError, OSError):
        return 8 << 30


_lock = threading.RLock()
_active = False
_forked_active = False
# Retain ownership if an exceptional native join error prevents disposal. A
# subsequent call retries cleanup; no pointer is forgotten or used after free.
_pending_releases = []


def _after_fork():
    global _lock, _forked_active
    _forked_active = _forked_active or _active
    _lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _check_process():
    if _forked_active:
        raise RuntimeError("prepare_polars cannot resume native startup inherited through fork")


def _load_library():
    library = c.CDLL(str(library_path()))
    signatures = {
        "ma_startup_probe_begin": [c.POINTER(Options), c.POINTER(c.c_void_p)],
        "ma_startup_probe_wait": [c.c_void_p],
        "ma_startup_probe_release": [c.POINTER(c.c_void_p)],
    }
    try:
        functions = [getattr(library, name) for name in signatures]
    except AttributeError:
        return library, False
    for function, arguments in zip(functions, signatures.values(), strict=True):
        function.argtypes, function.restype = arguments, c.c_int
    return library, True


def _begin_probe(library, options, slot):
    return library.ma_startup_probe_begin(c.byref(options), c.byref(slot))


def _wait_probe(library, slot):
    return library.ma_startup_probe_wait(slot.value)


def _release_probe(library, slot):
    """Finish cleanup despite Ctrl-C delivered at a native return boundary."""
    interrupted = None
    while slot.value:
        try:
            status = library.ma_startup_probe_release(c.byref(slot))
        except KeyboardInterrupt as error:
            interrupted = interrupted or error
            continue
        if status:
            raise RuntimeError(f"native startup cleanup failed (status {status})")
    if interrupted is not None:
        raise interrupted


def _import_adapter():
    return importlib.import_module("metal_arrow.polars")


def _prepare_library(library):
    # Building typed metadata is independent of the probe. Do it while its
    # native owner is still registered; no Context is created or published.
    module = importlib.import_module("metal_arrow._ffi")
    prepared = module.load(_library=library)
    # Bind the final Context constructor's entry points while the probe is
    # owned. Resolving a function does not allocate or publish a Context.
    prepared.ma_context_create
    getattr(prepared, "ma_context_release_slot", None)
    getattr(prepared, "ma_buffer_release_slot", None)
    return prepared


def _shared_context(library, metal_ready):
    module = importlib.import_module("metal_arrow._context")
    return module._get_context(library=library, metal_ready=metal_ready)


def _has_context():
    module = sys.modules.get("metal_arrow._context")
    context = None if module is None else getattr(module, "_context", None)
    return context is not None and context.pid == os.getpid() and context.handle is not None


def prepare_polars():
    """Return ``(metal_arrow.polars, shared_context)`` after startup completes.

    Opt in before importing the adapter to overlap its imports with an owned
    native Metal probe. Calls are serialized and reuse the shared context.
    CPU builds and older native libraries use the ordinary synchronous path.
    Owned native work is joined before returning or propagating Ctrl-C.
    An exceptional native join failure retains its token for a later retry.
    No signal handlers or signal masks are changed.
    """
    global _active
    _check_process()
    pid = os.getpid()
    with _lock:
        _check_process()
        if _active:
            raise RuntimeError("prepare_polars cannot be called recursively during startup")
        try:
            _active = True
            for item in tuple(_pending_releases):
                old_library, old_slot, old_pid = item
                if old_pid == pid:
                    try:
                        _release_probe(old_library, old_slot)
                    finally:
                        if not old_slot.value:
                            _pending_releases.remove(item)
            if _has_context():
                return _import_adapter(), _shared_context(None, False)
            limit = default_memory_limit()
            if not 0 < limit < 1 << 64:
                raise ValueError("MA_MEMORY_LIMIT must be an integer between 1 and 2**64 - 1")
            library, available = _load_library()
            slot = c.c_void_p()
            ready = False
            owner = (library, slot, pid)
            # Publish the slot owner before native begin can publish a token.
            # A second signal during cleanup cannot lose the last reference.
            _pending_releases.append(owner)
            try:
                if available:
                    options = Options(c.sizeof(Options), 1, 2, 0, limit, 0)
                    status = _begin_probe(library, options, slot)
                    if status == 7:
                        raise RuntimeError("native startup is unavailable after fork")
                    if status == 0 and not slot.value:
                        raise RuntimeError("native startup returned no ownership token")
                adapter = _import_adapter()
                _check_process()
                prepared_library = _prepare_library(library)
                if slot.value:
                    status = _wait_probe(library, slot)
                    if status == 7:
                        raise RuntimeError("native startup is unavailable after fork")
                    ready = status == 0
            finally:
                if slot.value:
                    try:
                        _release_probe(library, slot)
                    finally:
                        if not slot.value and os.getpid() == pid:
                            _pending_releases.remove(owner)
                elif os.getpid() == pid:
                    _pending_releases.remove(owner)
            _check_process()
            return adapter, _shared_context(prepared_library, ready)
        finally:
            if os.getpid() == pid:
                _active = False
