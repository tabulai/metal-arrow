"""Shared setup/validation for new join profiles and paired replays.

The published three-arm harness and its receipts remain unchanged. This module
reuses its peer callables, schemas and full-output oracle.
"""
import ctypes as c
from datetime import datetime, timezone
import gc
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys

import duckdb
import metal_arrow as ma
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library
from bench.h2o_input import sha256
from bench.h2o_join_oracle import JoinOracle, polars_index_reference, write_reference
from bench.h2o_join_pandas import QUERIES, SYMBOLS, prepare_frame
from bench.h2o_q6_pandas import build_info
from bench.h2o_q7_import_paired import ROOT, python_identity
from bench.h2o_run import timed

BASELINE = "985f8f0b86c868d4cf043ffc2db2d6aba647bac9"
PUBLISHED = ROOT / "bench/results/h2o-joins-pandas-m1-ultra-2026-11-07"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save(report, out, *, final=False):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    if final:
        temporary.replace(out)


def versions():
    return {"python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "pyarrow": pa.__version__,
            "duckdb": duckdb.__version__, "polars": pl.__version__}


def published_representation(primary):
    samples = [*primary["warmups"].values(),
               *(sample for row in primary["rounds"] for sample in row["arms"].values())]
    expected = {"dtypes": samples[0]["validation"]["dtypes"],
                "categorical_dictionaries_equal": samples[0]["validation"]["categorical_dictionaries_equal"]}
    if not all(expected["categorical_dictionaries_equal"].values()):
        raise ValueError("The primary receipt does not preserve every source category dictionary")
    if any(any(sample["validation"][key] != value for key, value in expected.items()) for sample in samples):
        raise ValueError("The primary arms do not share one output representation")
    return expected


def load_package(root, *, expected=None):
    """Load a separate package/context without changing candidate imports."""
    root = Path(root).resolve(strict=True)
    identity = python_identity(root)
    if expected is not None:
        if (identity["commit"] != BASELINE or identity["source_status"]
                or identity["python_sha256"] != expected["python_source"]["python_sha256"]):
            raise ValueError("Baseline checkout must be the unchanged published 985f8f0 Python package")
    package = root / "python/metal_arrow"
    name = "metal_arrow_join_before"
    if name in sys.modules:
        raise RuntimeError("A separate join package is already loaded")
    spec = importlib.util.spec_from_file_location(name, package / "__init__.py",
                                                 submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for attr in ("_context", "_ffi", "_residency", "_join"):
        component = getattr(module, attr)
        if component is getattr(ma, attr) or Path(component.__file__).resolve().parent != package:
            raise RuntimeError(f"The separate package's {attr} is not isolated")
    return module, identity


def open_context(module, library, *, symbols=SYMBOLS, expected_sha256=None):
    library = Path(library).resolve(strict=True)
    digest = sha256(library)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Baseline library differs from the published native build")
    os.environ["MA_LIBRARY"] = str(library)
    elapsed, context = timed(module.get_context)
    if not context.metal:
        raise RuntimeError("The join replay requires a Metal context")
    bindings = {}
    for symbol in symbols:
        function = getattr(context.lib, symbol)
        image = loaded_library(function)
        if not function.argtypes or image != library:
            raise RuntimeError(f"{symbol} did not bind to the selected library")
        bindings[symbol] = str(image)
    return context, {"library": str(library), "library_sha256": digest,
                     "symbols": list(symbols), "context_setup_ms": elapsed,
                     "bindings": bindings, "context_is_metal": bool(context.metal),
                     "build": build_info(library)}


def native_memory(module, context):
    ffi = module._ffi
    info = ffi.MemoryInfo(c.sizeof(ffi.MemoryInfo), ffi.RUNTIME_ABI_VERSION)
    context.check(context.lib.ma_context_memory_info(context.handle, c.byref(info)))
    return {key: getattr(info, key) for key in ("owned_bytes", "cached_bytes", "total_bytes", "peak_bytes")}


def prepare_case(manifest_path, query, scratch, stem, *, primary_path=None):
    """Check pinned inputs and reuse or regenerate the independent index."""
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    primary_path = (Path(primary_path) if primary_path is not None
                    else PUBLISHED / f"{query}-{manifest['tier']}.json").resolve(strict=True)
    primary = json.loads(primary_path.read_text())
    representation = published_representation(primary)
    for name, actual in versions().items():
        if primary[name] != actual:
            raise ValueError(f"{name} differs from the published run: {actual}")
    manifest_digest = sha256(manifest_path)
    if primary["fixture_manifest_sha256"] != manifest_digest or primary["query"] != query:
        raise ValueError("Select the primary receipt for this exact manifest and query")
    right_name, key, how = QUERIES[query]
    spec = manifest["queries"][query]
    if (spec["right"], spec["key"], spec["how"]) != (right_name, key, how):
        raise ValueError("Fixture query differs from the pinned upstream definition")
    tables, frames, inputs, setup = {}, {}, {}, {}
    for side, name in (("left", "left"), ("right", right_name)):
        description = manifest["tables"][name]
        path = Path(description["feather"])
        path = (path if path.is_absolute() else manifest_path.parent / path).resolve(strict=True)
        setup[f"hash_{side}_ms"], digest = timed(lambda path=path: sha256(path))
        if digest != description["feather_sha256"] or digest != primary["inputs"][side]["sha256"]:
            raise ValueError(f"{side} input digest differs from the pinned fixture")
        setup[f"read_{side}_ms"], table = timed(lambda path=path: feather.read_table(path, memory_map=True))
        if len(table) != description["rows"] or any(column.null_count for column in table.columns):
            raise ValueError(f"{side} input row count or nulls differ")
        tables[side] = table
        setup[f"pandas_{side}_ms"], frames[side] = timed(lambda table=table: prepare_frame(table))
        inputs[side] = {"path": str(path), "sha256": digest, "rows": len(table)}
    reference_path = Path(primary["polars_reference"])
    if reference_path.is_file():
        setup["reference_hash_ms"], reference_digest = timed(lambda: sha256(reference_path))
        if reference_digest != primary["reference_sha256"]:
            raise ValueError("Published Polars index has changed")
        setup["reference_read_ms"], reference = timed(lambda: feather.read_table(reference_path, memory_map=True))
        reference_origin = "published-index"
    else:
        reference_path = Path(scratch).resolve() / (stem + "-polars-index.feather")
        if reference_path.exists():
            raise FileExistsError(f"Choose a fresh oracle destination: {reference_path}")
        setup["polars_reference_ms"], reference = timed(lambda: polars_index_reference(
            tables["left"], tables["right"], key, how))
        setup["reference_write_ms"], _ = timed(lambda: write_reference(
            reference, reference_path, manifest_digest, query))
        # write_reference attaches metadata to its saved table, not to the
        # original in-memory Polars table. Validate the actual saved index.
        setup["reference_read_ms"], reference = timed(lambda: feather.read_table(reference_path, memory_map=True))
        reference_digest = sha256(reference_path)
        reference_origin = "regenerated-independent-polars-index"
    metadata = reference.schema.metadata or {}
    if (metadata.get(b"h2o_fixture_manifest_sha256") != manifest_digest.encode()
            or metadata.get(b"h2o_query") != query.encode()):
        raise ValueError("Polars index metadata does not identify this fixture/query")
    left, right = frames["left"], frames["right"]
    setup["validation_index_ms"], oracle = timed(lambda: JoinOracle(
        left, right, key, how, reference, expected_rows=spec["output_rows"]))
    if (oracle.null_right_rows != spec["null_right_rows"]
            or [name for name, _, _ in oracle.fields] != spec["output_columns"]):
        raise ValueError("Polars index output does not match the source manifest")
    oracle.published_representation = representation
    info = {"query": query, "tier": manifest["tier"], "key": key, "how": how,
            "primary": str(primary_path), "primary_sha256": sha256(primary_path),
            "fixture_manifest": str(manifest_path), "fixture_manifest_sha256": manifest_digest,
            "upstream_commit": manifest["upstream_commit"], "inputs": inputs,
            "input_rows": len(left), "right_rows": len(right), "output_rows": oracle.rows,
            "output_columns": spec["output_columns"], "null_right_rows": oracle.null_right_rows,
            "input_dtypes": {side: {name: str(dtype) for name, dtype in frame.dtypes.items()}
                             for side, frame in frames.items()},
            "polars_reference": str(reference_path), "reference_sha256": reference_digest,
            "reference_origin": reference_origin, "setup": setup, **versions(),
            "expected_output_representation": representation,
            "platform": platform.platform(), "polars_oracle_threads": pl.thread_pool_size(),
            "pyarrow_threads": pa.cpu_count(), "memory_limit_setting": os.environ.get("MA_MEMORY_LIMIT")}
    return left, right, oracle, info, primary


def record(call, oracle, *, module=None, contract=None, diagnostics=None):
    """Time an eager pandas result; verify every payload outside the timer."""
    gc.collect()
    if module is not None:
        context = module.get_context()
        before, imports = context.counters(), dict(module._residency.stats)
    elapsed, answer = timed(call)
    result = {"ms": elapsed}
    if diagnostics is not None:
        result["materialization"] = dict(diagnostics)
    if module is not None:
        counters = {key: value - before[key] for key, value in context.counters().items()}
        residency = {key: value - imports[key] for key, value in module._residency.stats.items()}
        if any(counters[key] <= 0 for key in ("gpu_operations", "gpu_dispatches", "gpu_command_buffers")):
            raise AssertionError(f"Expected positive native GPU work: {counters}")
        if residency["hits"] or residency["native_hit_bytes"]:
            raise AssertionError(f"Expected fresh input snapshots: {residency}")
        if contract is not None:
            for key, expected in contract.get("residency", {}).items():
                if residency[key] != expected:
                    raise AssertionError(f"Snapshot contract mismatch for {key}: {residency[key]} vs {expected}")
            for key, expected in contract.get("counters", {}).items():
                if counters[key] != expected:
                    raise AssertionError(f"Execution contract mismatch for {key}: {counters[key]} vs {expected}")
        result.update(counters=counters, residency=residency,
                      native_memory_with_result=native_memory(module, context))
    def validate():
        validation = oracle.verify(answer)
        for key, expected in oracle.published_representation.items():
            if validation[key] != expected:
                raise AssertionError(f"Output representation differs from the published boundary: {key}")
        return validation
    result["validation_ms"], result["validation"] = timed(validate)
    return result


def baseline_contract(left, right):
    return {"residency": {"unregistered_imports": 2, "imported_bytes": 4 * (len(left) + len(right))},
            "counters": {"gpu_operations": 1}}
