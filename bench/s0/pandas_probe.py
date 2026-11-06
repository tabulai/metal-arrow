"""S0 pandas/Arrow contracts and a fully consumed CPU P1 reference workload.

No metal_arrow import, monkeypatch, allocator change, or device initialization.
Optional dependencies are imported only when a probe is requested.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
from pathlib import Path
import random
import time
from typing import Any, Callable


MANIFEST = Path(__file__).resolve().parents[1] / "workloads" / "pandas-p1.json"


def _manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _dependencies():
    return (
        importlib.import_module("pandas"),
        importlib.import_module("pyarrow"),
        importlib.import_module("pyarrow.compute"),
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _error(exc: Exception) -> dict[str, str]:
    return {"exception": type(exc).__name__, "message": str(exc)}


def _input_data(rows: int, manifest: dict[str, Any]) -> dict[str, list]:
    rng = random.Random(manifest["seed"])
    spec = manifest["input"]
    urls, groups, quantities, measurements = [], [], [], []
    for i in range(rows):
        urls.append(rng.choice(spec["url_templates"]))
        group = f"{rng.choice(spec['group_prefixes'])}-{rng.randrange(spec['group_cardinality']):04d}"
        groups.append(None if i % spec["group_null_every"] == 0 else group)
        quantities.append(None if i % spec["quantity_null_every"] == 0 else i % 201 - 100)
        measurements.append(None if i % spec["measurement_null_every"] == 0 else (i % 257 - 128) / 8)
    return dict(url=urls, group=groups, quantity=quantities, measurement=measurements)


def _chunks(values, dtype, pa):
    split = max(1, len(values) // 3)
    return pa.chunked_array(
        [
            pa.array(values[:split], type=dtype, from_pandas=True),
            pa.array([], type=dtype),
            pa.array(values[split:], type=dtype, from_pandas=True),
        ],
        type=dtype,
    )


def _frame(data, variant, pd, pa):
    if variant == "arrow":
        types = [pa.large_string(), pa.large_string(), pa.int64(), pa.float64()]
        frame = pd.DataFrame(
            {name: pd.Series(_chunks(values, dtype, pa), dtype=pd.ArrowDtype(dtype))
             for (name, values), dtype in zip(data.items(), types)}
        )
    elif variant in ("default", "mixed"):
        frame = pd.DataFrame(data)
        if variant == "mixed":
            for name in ("url", "group"):
                frame[name] = pd.Series(_chunks(data[name], pa.large_string(), pa),
                                        dtype="string[pyarrow]")
            frame["quantity"] = pd.array(data["quantity"], dtype="Int64")
    else:
        raise ValueError(f"Unknown dtype variant: {variant}")
    frame.index = pd.Index([1000 + i // 2 for i in range(len(frame))], name="event_id")
    return frame


def _first_seen(values):
    dictionary, lookup, codes, counts = [], {}, [], []
    for value in values:
        if value is None:
            codes.append(-1)
            continue
        if value not in lookup:
            lookup[value] = len(dictionary)
            dictionary.append(value)
            counts.append(0)
        code = lookup[value]
        codes.append(code)
        counts[code] += 1
    return codes, dictionary, counts


def _normalized(value, pd):
    if value is None or pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _digest(rows, dictionary, counts):
    digest = hashlib.sha256()
    header = {"columns": ["url", "group", "quantity", "measurement", "factor_code"],
              "index_name": "event_id", "dictionary": dictionary, "counts": counts}
    digest.update(json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\n")
    for row in rows:
        # Quantity is logically integral even when default pandas stores it as float.
        row = list(row)
        if row[3] is not None:
            row[3] = int(row[3])
        digest.update(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _oracle(data):
    selected = [i for i, url in enumerate(data["url"]) if url is not None and "東京" in url]
    codes, dictionary, counts = _first_seen([data["group"][i] for i in selected])
    positions = sorted(range(len(selected)),
                       key=lambda j: (data["group"][selected[j]] is None,
                                      data["group"][selected[j]] or ""))
    rows = (
        [1000 + i // 2, *(data[name][i] for name in data), codes[j]]
        for j in positions for i in [selected[j]]
    )
    return {"sha256": _digest(rows, dictionary, counts), "rows": len(selected),
            "dictionary": dictionary, "counts": counts}


def measure_pipeline(table, pd):
    """Run the frozen timed phases and return their eager outputs."""
    phases = {}

    def phase(name: str, fn: Callable):
        start = time.perf_counter_ns()
        result = fn()
        phases[name] = (time.perf_counter_ns() - start) / 1e6
        return result

    start = time.perf_counter_ns()
    frame = phase("ingest", table.to_pandas)
    mask = phase("predicate", lambda: frame["url"].str.contains("東京", regex=False, na=False))
    selected = phase("selection", lambda: frame.loc[mask])

    def factorization():
        codes, unique = pd.factorize(selected["group"], sort=False, use_na_sentinel=True)
        # Counting is deliberately part of the incumbent pipeline, not an oracle.
        # value_counts uses pandas' native implementation without Python row iteration.
        counts = (pd.Series(codes[codes >= 0], dtype="int64").value_counts(sort=False)
                  .reindex(range(len(unique)), fill_value=0).tolist())
        return codes, unique.tolist(), counts

    codes, dictionary, counts = phase("factorization", factorization)
    result = phase("sort", lambda: selected.assign(factor_code=codes).sort_values(
        "group", kind="stable", na_position="last"))
    # These pandas operations are eager, and dictionary/counts are already lists.
    # The requested result is complete here; Python oracle traversal is not work
    # that a future engine should be credited for accelerating.
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return elapsed_ms, phases, frame, result, dictionary, counts, codes


def _pipeline(table, source, pd):
    elapsed_ms, phases, frame, result, dictionary, counts, codes = measure_pipeline(table, pd)
    verification_start = time.perf_counter_ns()
    checksum = _digest(
        ([_normalized(value, pd) for value in row]
         for row in result.itertuples(index=True, name=None)), dictionary, counts)
    checks = {
        "input_dtypes_preserved": result[source.columns].dtypes.equals(source.dtypes),
        "ingest_dtypes_preserved": frame.dtypes.equals(source.dtypes),
        "index_name_preserved": result.index.name == source.index.name,
        "column_order_preserved": list(result.columns) == [*source.columns, "factor_code"],
        "count_conservation": sum(counts) + int((codes == -1).sum()) == len(result),
    }
    dtypes = {name: repr(dtype) for name, dtype in result.dtypes.items()}
    verification_ms = (time.perf_counter_ns() - verification_start) / 1e6
    return {"elapsed_ms": elapsed_ms, "phases": phases, "sha256": checksum,
            "rows": len(result), "checks": checks, "dtypes": dtypes,
            "verification_ms": verification_ms}


def _variant_contract(pd, pa, pc):
    manifest = _manifest()
    data = _input_data(37, manifest)
    oracle = _oracle(data)
    variants = {}
    for variant in manifest["variants"]:
        frame = _frame(data, variant, pd, pa)
        table = pa.Table.from_pandas(frame, preserve_index=True)
        table.validate(full=True)
        pd.testing.assert_frame_equal(frame, table.to_pandas(), check_dtype=True)
        run = _pipeline(table, frame, pd)
        _require(all(run["checks"].values()), f"{variant}: {run['checks']}")
        _require(run["sha256"] == oracle["sha256"], f"{variant}: logical output differs")
        variants[variant] = {"dtypes": run["dtypes"], "selected_rows": run["rows"],
                             "input_chunks": {name: table[name].num_chunks for name in frame}}
    return {"variants": variants, "logical_output_sha256": oracle["sha256"]}


def _metadata_contract(pd, pa, pc):
    frame = pd.DataFrame({
        "category": pd.Categorical(["b", None, "a", "b"],
                                   categories=["b", "unused", "a"], ordered=True),
        "nullable_integer": pd.array([1, None, -9, 3], dtype="Int64"),
        "nullable_boolean": pd.array([True, None, False, True], dtype="boolean"),
        "text": pd.array(["東京", None, "café", ""], dtype="string[pyarrow]"),
        "timestamp": pd.date_range("2026-10-01", periods=4, tz="America/New_York"),
    })
    frame.index = pd.MultiIndex.from_arrays([[9, 9, 2, 5], ["x", "x", "z", "y"]],
                                           names=["record", "part"])
    frame.columns.name = "field"
    table = pa.Table.from_pandas(frame, preserve_index=True)
    _require(b"pandas" in table.schema.metadata, "Missing pandas schema metadata")
    pd.testing.assert_frame_equal(frame, table.to_pandas(), check_categorical=True)
    taken = table.take(pa.array([3, 0, 1], type=pa.int64())).to_pandas()
    pd.testing.assert_frame_equal(frame.iloc[[3, 0, 1]], taken, check_categorical=True)
    return {"duplicate_multiindex": True, "ordered_categories_and_unused_level": True,
            "timezone": "America/New_York", "selected_positions": [3, 0, 1]}


def _factorization_contract(pd, pa, pc):
    values = ["b", None, "a", "b", "東京", "a", None, "café"]
    expected, dictionary, counts = _first_seen(values)
    chunked = pa.chunked_array([pa.array(values[:1], type=pa.large_string()),
                               pa.array([], type=pa.large_string()),
                               pa.array(values[1:], type=pa.large_string())])
    series = pd.Series(chunked, dtype=pd.ArrowDtype(pa.large_string()))
    codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
    _require(codes.tolist() == expected, "First-occurrence codes or null sentinel changed")
    _require(uniques.tolist() == dictionary, "First-occurrence dictionary changed")
    encoded = pc.dictionary_encode(chunked)
    _require(encoded.to_pylist() == values, "Arrow dictionary round trip changed values")
    # Arrow omits empty chunks when boxing vector-kernel results; preserving
    # nonempty boundaries is the observed reference contract, not chunk count.
    _require([len(c) for c in encoded.chunks] == [len(c) for c in chunked.chunks if len(c)],
             "Arrow dictionary nonempty chunk boundaries changed")
    reverse_chunk_sizes = pa.chunked_array([pa.array(values[:-1], type=pa.large_string()),
                                          pa.array(values[-1:], type=pa.large_string())])
    reversed_codes, _ = pd.factorize(
        pd.Series(reverse_chunk_sizes, dtype=series.dtype), sort=False)
    _require(reversed_codes.tolist() == expected, "Chunk sizes changed factorization")
    return {"chunk_lengths": [len(c) for c in chunked.chunks],
            "encoded_chunk_lengths": [len(c) for c in encoded.chunks], "codes": expected,
            "dictionary": dictionary, "counts": counts, "null_code": -1}


def _capsule_contract(pd, pa, pc):
    expected = [None, True, False, True, None, False, True, False, None]
    producer = pa.array([False, True, False, *expected, True], type=pa.bool_()).slice(3, 9)
    addresses = [buffer.address if buffer else None for buffer in producer.buffers()]

    class Producer:
        def __init__(self, array):
            self.array = array

        def __arrow_c_array__(self, requested_schema=None):
            return self.array.__arrow_c_array__(requested_schema)

    wrapper = Producer(producer)
    first, second = pa.array(wrapper), pa.array(wrapper)
    for imported in (first, second):
        _require(imported.offset == 3, "Array slice offset was lost")
        _require([b.address if b else None for b in imported.buffers()] == addresses,
                 "CPU Arrow capsule import unexpectedly copied buffers")
    del producer, wrapper
    gc.collect()
    for imported in (first, second):
        imported.validate(full=True)
        _require(imported.to_pylist() == expected, "Imported owner did not survive producer")
        validity, values = (bytes(buffer) for buffer in imported.buffers())
        for i, expected_value in enumerate(expected):
            bit = imported.offset + i
            valid = (validity[bit // 8] >> (bit % 8)) & 1
            _require(bool(valid) == (expected_value is not None), "Validity bit offset mismatch")
            if valid:
                _require(bool((values[bit // 8] >> (bit % 8)) & 1) == expected_value,
                         "Boolean value bit offset mismatch")
    del first
    gc.collect()
    _require(second.to_pylist() == expected, "Independent export lifetime failed")
    return {"offset": 3, "logical_length": 9, "exports": 2, "buffer_aliasing": True,
            "producer_deleted": True, "scope": "CPU Arrow capsules; no Metal ownership claim"}


def _numpy_contract(pd, pa, pc):
    producer = pa.array([10, 11, 12, 13, 14], type=pa.int64())
    address = producer.buffers()[1].address
    view = producer.slice(1, 3).to_numpy(zero_copy_only=True)
    _require(view.ctypes.data == address + 8, "Numeric slice byte offset mismatch")
    _require(not view.flags.writeable, "Immutable Arrow export became writable")
    del producer
    gc.collect()
    _require(view.tolist() == [11, 12, 13], "NumPy view owner did not survive producer")
    return {"byte_offset": 8, "read_only": True, "producer_deleted": True}


def contracts() -> list[dict[str, Any]]:
    """Run reference contracts, reporting missing dependencies separately from failures."""
    try:
        pd, pa, pc = _dependencies()
    except ModuleNotFoundError as exc:
        return [{"name": "pandas.dependencies", "status": "unavailable", "details": _error(exc)}]
    except Exception as exc:
        return [{"name": "pandas.dependencies", "status": "fail", "details": _error(exc)}]
    results = []
    for name, check in (
        ("pandas.dtype_variants", _variant_contract),
        ("pandas.metadata_roundtrip", _metadata_contract),
        ("pandas.chunked_factorization", _factorization_contract),
        ("pandas.arrow_capsule_lifetime", _capsule_contract),
        ("pandas.numpy_slice_lifetime", _numpy_contract),
    ):
        try:
            details = check(pd, pa, pc)
            results.append({"name": name, "status": "pass", "details": details})
        except Exception as exc:
            results.append({"name": name, "status": "fail", "details": _error(exc)})
    return results


def workload(size: str, repeat: int = 3) -> dict[str, Any]:
    """Measure only the frozen CPU reference; never report an accelerator speedup."""
    manifest = _manifest()
    if size not in manifest["sizes"]:
        raise ValueError(f"size must be one of {list(manifest['sizes'])}")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    result = {"id": "P1", "status": "unavailable", "rows": manifest["sizes"][size],
              "seed": manifest["seed"], "iterations_ms": [], "phases_ms": {},
              "output_sha256": None, "checks": {}, "details": {
                  "size": size, "repeat": repeat, "execution": "CPU incumbent",
                  "speedup_claim": False, "hooks_activated": False,
                  "workload_revision": manifest["revision"],
                  "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  "timing_scope": manifest["timing"],
                  "verification_ms": [],
              }}
    try:
        pd, pa, pc = _dependencies()
    except ModuleNotFoundError as exc:
        result["details"].update(_error(exc))
        return result
    except Exception as exc:
        result["status"] = "fail"
        result["details"].update(_error(exc))
        return result
    try:
        preparation_start = time.perf_counter_ns()
        data = _input_data(result["rows"], manifest)
        fixtures = {}
        for variant in manifest["variants"]:
            frame = _frame(data, variant, pd, pa)
            fixtures[variant] = (frame, pa.Table.from_pandas(frame, preserve_index=True))
        oracle = _oracle(data)
        if size == "smoke":
            _require(oracle["sha256"] == manifest["output_oracle"]["smoke_sha256"],
                     "Smoke fixture/oracle no longer matches the frozen manifest checksum")
        result["details"]["fixture_and_oracle_preparation_ms"] = (
            time.perf_counter_ns() - preparation_start) / 1e6
        result["details"]["versions"] = {"pandas": pd.__version__, "pyarrow": pa.__version__}
        variants = {name: {"iterations_ms": [], "verification_ms": []} for name in fixtures}
        for _ in range(repeat):
            iteration_ms = 0.0
            verification_ms = 0.0
            for name, (frame, table) in fixtures.items():
                run = _pipeline(table, frame, pd)
                verification_start = time.perf_counter_ns()
                checks = {**run["checks"], "oracle_match": run["sha256"] == oracle["sha256"],
                          "selected_rows_match": run["rows"] == oracle["rows"]}
                _require(all(checks.values()), f"{name}: {checks}")
                checked_ms = run["verification_ms"] + (
                    time.perf_counter_ns() - verification_start) / 1e6
                iteration_ms += run["elapsed_ms"]
                verification_ms += checked_ms
                variants[name]["iterations_ms"].append(run["elapsed_ms"])
                variants[name]["verification_ms"].append(checked_ms)
                variants[name].update(output_sha256=run["sha256"], dtypes=run["dtypes"],
                                      selected_rows=run["rows"], checks=checks)
                for phase, duration in run["phases"].items():
                    result["phases_ms"].setdefault(f"{name}.{phase}", []).append(duration)
            result["iterations_ms"].append(iteration_ms)
            result["details"]["verification_ms"].append(verification_ms)
        result["details"]["variants"] = variants
        result["output_sha256"] = oracle["sha256"]
        result["checks"] = {"all_variants_match_oracle": True, "fully_consumed": True,
                            "dtypes_and_index_preserved": True}
        result["status"] = "pass"
    except Exception as exc:
        result["status"] = "fail"
        result["details"].update(_error(exc))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("smoke", "medium", "large"), default="smoke")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    report = {"contracts": contracts(), "workload": workload(args.size, args.repeat)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(1 if any(item["status"] == "fail" for item in report["contracts"])
                     or report["workload"]["status"] == "fail" else 0)
