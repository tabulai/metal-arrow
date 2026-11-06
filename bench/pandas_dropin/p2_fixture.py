"""Frozen P2 input producer, unchanged pandas pipeline and independent untimed oracle."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "workloads" / "pandas-p2.json"
SIZES = {"smoke": 257, "1M": 1 << 20, "16M": 1 << 24, "64M": 1 << 26}
VARIANTS = ("arrow", "default")
_DIM_ROWS = {"smoke": 32, "1M": 1 << 17, "16M": 1 << 21, "64M": 1 << 21}
_SEED = 20261106
_GROUPS = 128
_BLOCK = 1 << 19
_MISSING = np.iinfo(np.int64).min  # outside all generated column domains


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text())


def _boundaries(n, column):
    # Each ordinary Arrow column has four nonempty chunks with independent cuts.
    return (0, n // 8 + column + 1, n // 2 - column - 1, 7 * n // 8 + column, n)


def _frame(columns, variant):
    arrays = {}
    for number, (name, values, invalid) in enumerate(columns):
        if variant == "arrow":
            bounds = _boundaries(len(values), number)
            chunks = []
            for start, stop in zip(bounds, bounds[1:]):
                mask = None if invalid is None else invalid[start:stop]
                part = values[start:stop]
                chunk = pa.array(part, mask=mask)
                if chunk.buffers()[1].address != part.ctypes.data:
                    raise AssertionError("Arrow did not preserve the writable NumPy value owner")
                chunks.append(chunk)
            arrays[name] = pd.arrays.ArrowExtensionArray(pa.chunked_array(chunks))
        elif invalid is None:
            arrays[name] = values
        else:
            floats = values.astype(np.float64)
            floats[invalid] = np.nan
            arrays[name] = floats
    frame = pd.DataFrame(arrays, copy=False)
    for name, source in arrays.items():
        if variant == "default":
            if not np.shares_memory(source, frame[name].to_numpy(copy=False)):
                raise AssertionError("default frame did not retain its NumPy allocation")
        else:
            actual = frame[name].array.__arrow_array__()
            for left, right in zip(actual.chunks, source.__arrow_array__().chunks, strict=True):
                actual_buffers = [b.address if b is not None else None for b in left.buffers()]
                source_buffers = [b.address if b is not None else None for b in right.buffers()]
                if actual_buffers != source_buffers:
                    raise AssertionError("Arrow frame did not retain the source chunk")
    return frame


def make_frames(size, variant):
    """Prepare ordinary pandas inputs. No native exports or prepared IPC owners."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown P2 variant: {variant}")
    n, d = SIZES[size], _DIM_ROWS[size]
    rng = np.random.Generator(np.random.PCG64(_SEED))
    dim_keys = np.arange(d, dtype=np.int64)
    rng.shuffle(dim_keys)
    regions = rng.integers(0, min(d, _GROUPS), d, dtype=np.int64)
    customers = rng.integers(0, d + d // 8, n, dtype=np.int64)
    amounts = rng.integers(-4096, 4097, n, dtype=np.int64)
    invalid = np.zeros(n, dtype=np.bool_)
    invalid[::31] = True
    fact = _frame([("customer_id", customers, None), ("amount", amounts, invalid)], variant)
    dim = _frame([("customer_id", dim_keys, None), ("region_id", regions, None)], variant)
    return fact, dim


def run_pipeline(fact, dim):
    """This is the entire timed pandas expression for all comparison arms."""
    selected = fact[fact["amount"] > 0]
    enriched = selected.merge(dim, on="customer_id", how="left", sort=False)
    return enriched.groupby("region_id", sort=False, dropna=True)["amount"].sum(min_count=0)


def _integers(values):
    """Exact logical integers with one reserved NA word, independent of storage dtype."""
    if pd.api.types.is_float_dtype(values.dtype):
        data = values.to_numpy(dtype=np.float64, copy=False)
        if np.any(np.isinf(data)):
            raise AssertionError("unexpected infinite fixture value")
        clean = np.where(np.isnan(data), float(_MISSING), data)
        out = clean.astype("<i8")
        if not np.array_equal(out, clean):
            raise AssertionError("non-integral fixture value")
        return out
    return values.to_numpy(dtype="<i8", na_value=_MISSING, copy=False)


def _check_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"P2 {label}: expected {expected!r}, found {actual!r}")


def _check_input_frame(frame, names, n, variant):
    _check_equal(list(frame.columns), names, "input column order")
    if not isinstance(frame.index, pd.RangeIndex) or not frame.index.identical(pd.RangeIndex(n)):
        raise AssertionError("P2 input index differs from the frozen unnamed RangeIndex")
    for number, name in enumerate(names):
        series = frame[name]
        if variant == "arrow":
            _check_equal(str(series.dtype), "int64[pyarrow]", name + " dtype")
            chunks = series.array.__arrow_array__().chunks
            bounds = _boundaries(n, number)
            _check_equal([len(x) for x in chunks], np.diff(bounds).tolist(), name + " chunks")
            for chunk in chunks:
                valid, data = chunk.buffers()
                if chunk.offset or not data.is_mutable or valid is not None and not valid.is_mutable:
                    raise AssertionError("P2 requires unsliced chunks and writable backing buffers")
        else:
            dtype = "float64" if name == "amount" else "int64"
            _check_equal(str(series.dtype), dtype, name + " dtype")


def _digests(frame):
    hashes = {}
    for name in frame.columns:
        digest = hashlib.sha256()
        for start in range(0, len(frame), _BLOCK):
            digest.update(_integers(frame[name].iloc[start:start + _BLOCK]))
        hashes[name] = digest.hexdigest()
    return hashes


def _dim_lookup(dim):
    keys = _integers(dim["customer_id"])
    regions = _integers(dim["region_id"])
    if (keys < 0).any() or (keys >= len(dim)).any():
        raise AssertionError("dimension key outside the dense fixture domain")
    lookup = np.full(len(dim), _MISSING, dtype=np.int64)
    lookup[keys] = regions
    if (lookup < 0).any() or (lookup >= _GROUPS).any():
        raise AssertionError("missing or duplicated dimension key or invalid region")
    return lookup


def _selected_blocks(fact, lookup):
    for start in range(0, len(fact), _BLOCK):
        block = fact.iloc[start:start + _BLOCK]
        keys = _integers(block["customer_id"])
        amounts = _integers(block["amount"])
        selected = np.flatnonzero(amounts > 0)
        keys = keys[selected]
        matched = (keys >= 0) & (keys < len(lookup))
        regions = np.full(len(keys), _MISSING, dtype=np.int64)
        regions[matched] = lookup[keys[matched]]
        yield start + selected, keys, amounts[selected], regions


def _output_hash(regions, amounts):
    # Interleaving pairs makes both pandas row order and group identity observable.
    data = np.column_stack((regions, amounts)).astype("<i8", copy=False)
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def _inspect_inputs(size, variant, fact, dim):
    _check_input_frame(fact, ["customer_id", "amount"], SIZES[size], variant)
    _check_input_frame(dim, ["customer_id", "region_id"], _DIM_ROWS[size], variant)
    lookup = _dim_lookup(dim)
    selected = matched = 0
    first = np.full(_GROUPS, len(fact), dtype=np.int64)
    totals = np.zeros(_GROUPS, dtype=np.int64)
    key_counts = np.zeros(len(dim) + len(dim) // 8, dtype=np.int64)
    for positions, keys, amounts, regions in _selected_blocks(fact, lookup):
        selected += len(keys)
        good = regions != _MISSING
        matched += int(good.sum())
        np.add.at(key_counts, keys, 1)
        np.minimum.at(first, regions[good], positions[good])
        np.add.at(totals, regions[good], amounts[good])
    groups = np.flatnonzero(first < len(fact))
    groups = groups[np.argsort(first[groups])]
    sums = totals[groups]
    return {
        "input_sha256": {"fact": _digests(fact), "dimension": _digests(dim)},
        "selected_rows": selected, "matched_rows": matched, "unmatched_rows": selected - matched,
        "merged_rows": selected, "groups": len(groups), "selected_max_key_multiplicity": int(key_counts.max()),
        "selected_distinct_keys": int(np.count_nonzero(key_counts)),
        "output_sha256": _output_hash(groups, sums),
        "ordered_region_ids": groups.tolist(), "ordered_amount_sums": sums.tolist(),
    }


def verify_inputs(size, variant, fact, dim):
    observed = _inspect_inputs(size, variant, fact, dim)
    golden = load_manifest()["cases"][size]["expected"]
    _check_equal(observed, golden, "input hashes or independent result")
    return {key: value for key, value in observed.items() if not key.startswith("ordered_")}


def verify_result(size, variant, result):
    manifest = load_manifest()
    expected = manifest["cases"][size]["expected"]
    dtypes = manifest["variants"][variant]["result_dtypes"]
    if not isinstance(result, pd.Series):
        raise AssertionError("P2 must materialize a pandas Series")
    _check_equal((result.name, result.index.name), ("amount", "region_id"), "series and index names")
    _check_equal([str(result.dtype), str(result.index.dtype)], dtypes, "series and index dtype")
    regions, amounts = _integers(result.index), _integers(result)
    np.testing.assert_array_equal(regions, expected["ordered_region_ids"])
    np.testing.assert_array_equal(amounts, expected["ordered_amount_sums"])
    digest = _output_hash(regions, amounts)
    _check_equal(digest, expected["output_sha256"], "output digest")
    return {"output_sha256": digest, "groups": len(result), "dtype": str(result.dtype),
            "index_dtype": str(result.index.dtype), "name": result.name, "index_name": result.index.name}


def verify_stages(size, variant, fact, dim, filtered, merged):
    """Compare every selected/gathered row with the independent dimension lookup, in bounded blocks."""
    expected = load_manifest()["cases"][size]["expected"]
    _check_equal([len(filtered), len(merged)], [expected["selected_rows"]] * 2, "intermediate lengths")
    _check_equal(list(filtered.columns), ["customer_id", "amount"], "filtered columns")
    _check_equal(list(merged.columns), ["customer_id", "amount", "region_id"], "merged columns")
    _check_equal(filtered.dtypes.astype(str).tolist(), fact.dtypes.astype(str).tolist(), "filtered dtypes")
    region_dtype = "int64[pyarrow]" if variant == "arrow" else "float64"
    _check_equal(merged.dtypes.astype(str).tolist(), [*fact.dtypes.astype(str), region_dtype], "merged dtypes")
    if filtered.index.name is not None or str(filtered.index.dtype) != "int64":
        raise AssertionError("P2 filtered index name or dtype differs")
    if not isinstance(merged.index, pd.RangeIndex) or not merged.index.identical(pd.RangeIndex(len(merged))):
        raise AssertionError("P2 merged index differs from unnamed RangeIndex")
    start = matched = 0
    for positions, keys, amounts, regions in _selected_blocks(fact, _dim_lookup(dim)):
        stop = start + len(keys)
        rows = slice(start, stop)
        np.testing.assert_array_equal(_integers(filtered.index[rows]), positions)
        for frame in (filtered, merged):
            np.testing.assert_array_equal(_integers(frame["customer_id"].iloc[rows]), keys)
            np.testing.assert_array_equal(_integers(frame["amount"].iloc[rows]), amounts)
        np.testing.assert_array_equal(_integers(merged["region_id"].iloc[rows]), regions)
        matched += int(np.count_nonzero(regions != _MISSING))
        start = stop
    _check_equal(start, expected["selected_rows"], "selection size")
    _check_equal(matched, expected["matched_rows"], "matched keys")
    return {"selected_rows": start, "matched_rows": matched, "unmatched_rows": start - matched}
