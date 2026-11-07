"""Small shared declarations used before optional adapter imports."""
import ctypes as c
import os
from pathlib import Path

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
