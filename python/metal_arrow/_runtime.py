"""Compatibility aliases for the canonical lightweight startup declarations.

The definitions live in _startup so resolving prepare_polars needs one module.
Importing either module performs no native load or device initialization.
"""
from ._startup import Options, Path, c, default_memory_limit, library_path, os
