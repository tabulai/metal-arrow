"""Ordinary nullable inputs and an independent actual-key membership oracle."""

from dataclasses import dataclass
import hashlib

import numpy as np
import polars as pl

from .join_modes_fixture import BLOCK, MISSING, SIZES, _series, frame_digest, verify


@dataclass
class Fixture:
    left: pl.DataFrame
    right: pl.DataFrame
    left_values: dict
    left_nulls: dict
    right_values: dict
    right_nulls: dict
    spec: dict


def make_fixture(case):
    n = SIZES[case["size"]]
    d = max(64, n // 8)
    factor = case["duplicate_factor"]
    reserved_nulls = 1 if factor == 1 else 16
    unique = (d - reserved_nulls) // factor
    rng = np.random.Generator(np.random.PCG64(case["seed"]))

    def domain(values):
        # Sparse values require general Int64 membership, not a dense address map.
        return values if case["domain"] == "dense" else values * 104729 + (1 << 50)

    valid = unique * factor
    build = np.zeros(d, dtype=np.int64)
    build[:valid] = domain(np.repeat(np.arange(unique, dtype=np.int64), factor))
    build_nulls = np.arange(d) >= valid
    permutation = rng.permutation(d)
    build, build_nulls = build[permutation], build_nulls[permutation]
    keys = rng.integers(0, unique, n, dtype=np.int64)
    keys[rng.integers(0, 100, n, dtype=np.uint8) >= 50] += unique
    keys = domain(keys)
    key_nulls = np.zeros(n, dtype=np.bool_)
    key_nulls[::257] = True
    amount_nulls = np.zeros(n, dtype=np.bool_)
    amount_nulls[::31] = True
    left_values = {"id": keys, "amount": rng.integers(-10000, 10001, n, dtype=np.int64),
                   "row_id": np.arange(n, dtype=np.int64)}
    left_nulls = {"id": key_nulls, "amount": amount_nulls, "row_id": None}
    right_values = {"id": build, "unused_payload": build % 128}
    right_nulls = {"id": build_nulls, "unused_payload": build % 29 == 0}
    left = pl.DataFrame([_series(k, v, left_nulls[k], i * 7)
                         for i, (k, v) in enumerate(left_values.items())])
    right = pl.DataFrame([_series(k, v, right_nulls[k], i * 11 + 3)
                          for i, (k, v) in enumerate(right_values.items())])
    return Fixture(left, right, left_values, left_nulls, right_values, right_nulls,
                   {**case, "left_rows": n, "right_rows": d,
                    "nominal_match_percent": 50, "nominal_duplicate_factor": factor})


def oracle(fixture):
    """Use the surviving valid keys, independent of duplicate factor or domain shape."""
    right_key = fixture.right_values["id"]
    right_null = fixture.right_nulls["id"]
    distinct, counts = np.unique(right_key[~right_null], return_counts=True)
    has_null = bool(np.any(right_null))
    n = fixture.spec["left_rows"]
    outputs = {}
    for how in ("semi", "anti"):
        names = list(fixture.left_values)
        digests = {name: hashlib.sha256() for name in names}
        null_counts = dict.fromkeys(names, 0)
        rows = 0
        for start in range(0, n, BLOCK):
            stop = min(n, start + BLOCK)
            keys = fixture.left_values["id"][start:stop]
            nulls = fixture.left_nulls["id"][start:stop]
            matched = np.zeros(len(keys), dtype=np.bool_)
            if len(distinct):
                positions = np.searchsorted(distinct, keys)
                in_bounds = positions < len(distinct)
                matched[in_bounds] = distinct[positions[in_bounds]] == keys[in_bounds]
            matched &= ~nulls
            if fixture.spec["nulls_equal"] and has_null:
                matched |= nulls
            selected = np.flatnonzero(~matched if how == "anti" else matched) + start
            rows += len(selected)
            for name in names:
                values = np.asarray(fixture.left_values[name][selected], dtype="<i8")
                mask = fixture.left_nulls[name]
                selected_nulls = mask[selected] if mask is not None else None
                if selected_nulls is not None and np.any(selected_nulls):
                    values = values.copy()
                    values[selected_nulls] = MISSING
                    null_counts[name] += int(np.count_nonzero(selected_nulls))
                digests[name].update(values.tobytes())
        outputs[how] = {"rows": rows, "schema": [[name, "Int64"] for name in names],
                        "columns": {name: {"sha256": digests[name].hexdigest(),
                                            "null_count": null_counts[name], "rows": rows}
                                    for name in names}}
    return {"spec": fixture.spec,
            "actual_build": {"rows": len(right_key), "nonnull_rows": int(np.count_nonzero(~right_null)),
                             "null_rows": int(np.count_nonzero(right_null)), "distinct_nonnull_keys": len(distinct),
                             "minimum_multiplicity": int(counts.min()) if len(counts) else 0,
                             "maximum_multiplicity": int(counts.max()) if len(counts) else 0,
                             "minimum_valid_key": int(distinct[0]) if len(distinct) else None,
                             "maximum_valid_key": int(distinct[-1]) if len(distinct) else None},
            "inputs": {"left": frame_digest(fixture.left), "right": frame_digest(fixture.right)},
            "outputs": outputs, "actual_match_rows": outputs["semi"]["rows"],
            "logical_hash_encoding": "Per-column ordered little-endian signed Int64; null is INT64_MIN, outside fixture values."}
