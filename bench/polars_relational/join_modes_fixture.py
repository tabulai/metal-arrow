"""Deterministic unique-dimension joins and independent NumPy output oracles."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import polars as pl
import pyarrow as pa


SIZES = {"smoke": 257, "1M": 1 << 20, "16M": 1 << 24}
HOWS = ("inner", "semi", "anti")
BLOCK = 1 << 18
MISSING = np.iinfo(np.int64).min


def _bounds(n, offset):
    return sorted({0, min(n, n // 5 + offset), min(n, n // 2 + offset),
                   min(n, 4 * n // 5 + offset), n})


def _series(name, values, nulls, offset):
    bounds = _bounds(len(values), offset)
    chunks = [pa.array(values[a:b], mask=None if nulls is None else nulls[a:b])
              for a, b in zip(bounds, bounds[1:])]
    return pl.from_arrow(pa.chunked_array(chunks), rechunk=False).rename(name)


@dataclass
class Fixture:
    left: pl.DataFrame
    right: pl.DataFrame
    left_values: dict
    left_nulls: dict
    right_values: dict
    right_nulls: dict
    spec: dict


def make_fixture(size, match_percent, seed):
    """Ordinary mutable arrays, shuffled unique right keys, nullable numeric payloads."""
    n = SIZES[size]
    d = max(17, n // 8)
    rng = np.random.Generator(np.random.PCG64(seed))
    right_key = np.arange(d, dtype=np.int64)
    rng.shuffle(right_key)
    keys = rng.integers(0, d, n, dtype=np.int64)
    keys[rng.integers(0, 100, n, dtype=np.uint8) >= match_percent] += d
    key_nulls = np.zeros(n, dtype=np.bool_)
    key_nulls[::257] = True
    amount_nulls = np.zeros(n, dtype=np.bool_)
    amount_nulls[::31] = True
    left_values = {"id": keys, "amount": rng.integers(-10000, 10001, n, dtype=np.int64),
                   "row_id": np.arange(n, dtype=np.int64)}
    left_nulls = {"id": key_nulls, "amount": amount_nulls, "row_id": None}
    right_values = {"id": right_key, "region": right_key % 128}
    right_nulls = {"id": None, "region": right_key % 29 == 0}
    left = pl.DataFrame([_series(k, v, left_nulls[k], i * 7)
                         for i, (k, v) in enumerate(left_values.items())])
    right = pl.DataFrame([_series(k, v, right_nulls[k], i * 11 + 3)
                          for i, (k, v) in enumerate(right_values.items())])
    return Fixture(left, right, left_values, left_nulls, right_values, right_nulls,
                   {"size": size, "left_rows": n, "right_rows": d,
                    "match_percent_requested": match_percent, "seed": seed})


def _array_digest(parts):
    digest = hashlib.sha256()
    null_count = 0
    rows = 0
    for values, nulls in parts:
        values = np.asarray(values, dtype="<i8")
        if nulls is not None and np.any(nulls):
            values = values.copy()
            null_count += int(np.count_nonzero(nulls))
            values[nulls] = MISSING
        digest.update(values.tobytes())
        rows += len(values)
    return {"sha256": digest.hexdigest(), "null_count": null_count, "rows": rows}


def frame_digest(frame):
    """Ordered logical-column hashes independent of chunk boundaries; fixture domain excludes sentinel."""
    columns = {}
    for series in frame.get_columns():
        if series.dtype != pl.Int64:
            raise AssertionError("timed fixture/output must have Int64 columns")
        def parts():
            for chunk in series.get_chunks():
                arrow = chunk.to_arrow()
                for start in range(0, len(arrow), BLOCK):
                    piece = arrow.slice(start, BLOCK)
                    nulls = piece.is_null().to_numpy(zero_copy_only=False) if piece.null_count else None
                    values = piece.fill_null(0).to_numpy(zero_copy_only=False)
                    yield values, nulls
        columns[series.name] = _array_digest(parts())
    return {"rows": frame.height, "schema": [[k, str(v)] for k, v in frame.schema.items()],
            "columns": columns}


def oracle(fixture):
    """Build a dense NumPy lookup from the actual dimension, never from a Polars join."""
    n = fixture.spec["left_rows"]
    d = fixture.spec["right_rows"]
    index = np.full(d, -1, dtype=np.int64)
    right_key = fixture.right_values["id"]
    if len(np.unique(right_key)) != d:
        raise AssertionError("binding dimension must be unique")
    index[right_key] = np.arange(d, dtype=np.int64)
    outputs = {}
    for how in HOWS:
        names = list(fixture.left_values) + (["region"] if how == "inner" else [])
        digests = {name: hashlib.sha256() for name in names}
        null_counts = dict.fromkeys(names, 0)
        rows = 0
        for start in range(0, n, BLOCK):
            stop = min(n, start + BLOCK)
            keys = fixture.left_values["id"][start:stop]
            matched = ~fixture.left_nulls["id"][start:stop] & (keys >= 0) & (keys < d)
            selected = np.flatnonzero(~matched if how == "anti" else matched) + start
            rows += len(selected)
            for name in names:
                if name == "region":
                    right_rows = index[fixture.left_values["id"][selected]]
                    values = fixture.right_values[name][right_rows]
                    nulls = fixture.right_nulls[name][right_rows]
                else:
                    values = fixture.left_values[name][selected]
                    mask = fixture.left_nulls[name]
                    nulls = mask[selected] if mask is not None else None
                values = np.asarray(values, dtype="<i8")
                if nulls is not None and np.any(nulls):
                    values = values.copy()
                    values[nulls] = MISSING
                    null_counts[name] += int(np.count_nonzero(nulls))
                digests[name].update(values.tobytes())
        outputs[how] = {"rows": rows, "schema": [[name, "Int64"] for name in names],
                        "columns": {name: {"sha256": digests[name].hexdigest(),
                                            "null_count": null_counts[name], "rows": rows}
                                    for name in names}}
    inputs = {"left": frame_digest(fixture.left), "right": frame_digest(fixture.right)}
    return {"spec": fixture.spec, "inputs": inputs, "outputs": outputs,
            "actual_match_rows": outputs["inner"]["rows"],
            "logical_hash_encoding": "Per-column ordered little-endian signed Int64; null is INT64_MIN, outside fixture values."}


def verify(frame, expected):
    actual = frame_digest(frame)
    if actual != expected:
        raise AssertionError(f"materialized join differs from independent oracle: {json.dumps(actual)}")
    return actual
