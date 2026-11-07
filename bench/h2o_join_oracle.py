"""Memory-bounded, complete validation for the H2O unique-right join fixtures.

Polars independently determines the matching right row for every output left
id3. The actual timed query contains no synthetic row identifiers. Validation
checks every output payload against the original inputs, including missing
values, and requires complete coverage of the expected unique left IDs.
"""
from pathlib import Path
import os
import tempfile

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.feather as feather


BATCH = 262_144
ROW = "__h2o_right_row"


def output_fields(left, right, key, suffixes=("_x", "_y")):
    overlaps = (set(left.columns) & set(right.columns)) - {key}
    fields = [(name + suffixes[0] if name in overlaps else name, "left", name)
              for name in left.columns]
    fields += [(name + suffixes[1] if name in overlaps else name, "right", name)
               for name in right.columns if name != key]
    names = [name for name, _, _ in fields]
    if len(names) != len(set(names)) or "id3" not in names:
        raise ValueError("Expected unique output names and the original left id3")
    return fields


def polars_index_reference(left, right, key, how):
    """Return only original left id3 and independently joined RHS positions."""
    names = list(dict.fromkeys(["id3", key]))
    probe = pl.from_arrow(left.select(names))
    build = pl.from_arrow(right.select([key])).with_row_index(ROW)
    if build[key].n_unique() != len(build):
        raise ValueError("The H2O join fixture must have unique right join keys")
    return (probe.join(build, on=key, how=how, validate="m:1")
            .select("id3", pl.col(ROW).cast(pl.Int32)).to_arrow())


class JoinOracle:
    def __init__(self, left, right, key, how, reference, *, expected_rows=None):
        self.left, self.right = left, right
        self.fields = output_fields(left, right, key)
        self.key, self.how = key, how
        self.rows = len(reference)
        if expected_rows is not None and self.rows != expected_rows:
            raise ValueError(f"Reference has {self.rows} rows, expected {expected_rows}")
        if len(left) >= 1 << 31 or len(right) >= 1 << 31:
            raise ValueError("The benchmark's validation row positions require fewer than 2**31 rows")
        ids = left["id3"].to_numpy(copy=False)
        if ids.dtype != np.int32 or not len(ids) or ids.min() < 0:
            raise ValueError("Expected nonempty nonnegative int32 left id3")
        domain = int(ids.max()) + 1
        if domain > 2 * len(left) + 1:
            raise ValueError("Unexpected sparse left id3 domain in the canonical H2O fixture")
        self.left_by_id = np.full(domain, -1, dtype=np.int32)
        for lo in range(0, len(left), BATCH):
            hi = min(lo + BATCH, len(left))
            self.left_by_id[ids[lo:hi]] = np.arange(lo, hi, dtype=np.int32)
        # Assignment alone would silently discard duplicate IDs.
        for lo in range(0, len(left), BATCH):
            hi = min(lo + BATCH, len(left))
            if not np.array_equal(self.left_by_id[ids[lo:hi]], np.arange(lo, hi, dtype=np.int32)):
                raise ValueError("Left id3 must uniquely identify the input rows")
        self.right_by_id = np.full(domain, -2, dtype=np.int32)
        expected_ids = reference["id3"].to_numpy()
        if len(expected_ids) and (expected_ids.min() < 0 or expected_ids.max() >= domain):
            raise ValueError("Reference includes an unknown left ID")
        if (self.left_by_id[expected_ids] < 0).any():
            raise ValueError("Reference includes an ID absent from the left input")
        right_positions = reference[ROW].combine_chunks()
        positions = right_positions.fill_null(-1).to_numpy()
        if len(positions) and (positions.min() < -1 or positions.max() >= len(right)):
            raise ValueError("Reference includes an invalid right row")
        self.right_by_id[expected_ids] = positions
        if np.count_nonzero(self.right_by_id != -2) != self.rows:
            raise ValueError("Reference contains repeated left IDs")
        if how == "inner" and right_positions.null_count:
            raise ValueError("Inner reference unexpectedly contains unmatched rows")
        self.null_right_rows = right_positions.null_count
        self.sources = {"left": {}, "right": {}}
        for side, frame in (("left", left), ("right", right)):
            for name in frame:
                column = frame[name]
                self.sources[side][name] = (column.cat.codes.to_numpy(copy=False)
                                            if isinstance(column.dtype, pd.CategoricalDtype)
                                            else column.to_numpy(copy=False))

    def verify(self, answer):
        names = [name for name, _, _ in self.fields]
        if (not isinstance(answer, pd.DataFrame) or list(answer.columns) != names
                or len(answer) != self.rows or not isinstance(answer.index, pd.RangeIndex)):
            raise AssertionError("Wrong join output shape, columns, index or type")
        if answer["id3"].dtype != np.dtype("int32"):
            raise AssertionError("The output must retain its original int32 left id3")
        seen = np.zeros(len(self.left_by_id), dtype=bool)
        categorical = {}
        for out, side, name in self.fields:
            source = getattr(self, side)[name]
            actual = answer[out]
            if isinstance(source.dtype, pd.CategoricalDtype):
                if not isinstance(actual.dtype, (pd.CategoricalDtype, pd.StringDtype)) and actual.dtype != object:
                    raise AssertionError(f"{out}: expected categorical/string labels, got {actual.dtype}")
                same = (isinstance(actual.dtype, pd.CategoricalDtype)
                        and actual.cat.categories.equals(source.cat.categories))
                categorical[out] = same
            elif source.dtype == np.dtype("int32"):
                allowed = ("int32", "Int32", "float64") if side == "right" and self.null_right_rows else ("int32",)
                if str(actual.dtype) not in allowed:
                    raise AssertionError(f"{out}: unexpected integer payload dtype {actual.dtype}")
            elif actual.dtype != np.dtype("float64"):
                raise AssertionError(f"{out}: expected float64 payload, got {actual.dtype}")
        actual_ids = answer["id3"].to_numpy(copy=False)
        for lo in range(0, len(answer), BATCH):
            hi = min(lo + BATCH, len(answer))
            ids = actual_ids[lo:hi]
            if ids.min(initial=0) < 0 or ids.max(initial=0) >= len(seen):
                raise AssertionError("Output contains an unknown left ID")
            left_rows, right_rows = self.left_by_id[ids], self.right_by_id[ids]
            if (left_rows < 0).any() or (right_rows == -2).any():
                raise AssertionError("Output contains a left row absent from the reference join")
            seen[ids] = True
            for out, side, name in self.fields:
                positions = left_rows if side == "left" else right_rows
                missing = positions < 0
                column = answer[out].iloc[lo:hi]
                if not np.array_equal(column.isna().to_numpy(), missing):
                    raise AssertionError(f"{out}: missing-value mask differs")
                valid = ~missing
                source = getattr(self, side)[name]
                expected = self.sources[side][name][positions[valid]]
                if out not in categorical:
                    # Keep floating outputs floating: casting a malformed
                    # fractional value to int32 could otherwise hide it.
                    dtype = np.float64 if str(column.dtype) == "float64" else source.dtype
                    values = column.to_numpy(dtype=dtype, na_value=0)[valid]
                elif categorical[out]:
                    values = column.cat.codes.to_numpy(copy=False)[valid]
                else:
                    # Decode only this bounded batch, never all N labels.
                    expected = source.cat.categories.take(expected).to_numpy()
                    if isinstance(column.dtype, pd.CategoricalDtype):
                        values = column.cat.categories.take(column.cat.codes.to_numpy(copy=False)[valid]).to_numpy()
                    else:
                        values = column.to_numpy()[valid]
                if not np.array_equal(values, expected):
                    raise AssertionError(f"{out}: payload differs from the independent Polars join")
        if np.count_nonzero(seen) != self.rows:
            raise AssertionError("Output has missing or repeated left rows")
        return {"matches": "polars-index-reference-and-complete-source-payloads", "rows": self.rows,
                "columns_checked": len(self.fields), "null_right_rows": self.null_right_rows,
                "dtypes": {name: str(dtype) for name, dtype in answer.dtypes.items()},
                "categorical_dictionaries_equal": categorical, "exact": True}


def write_reference(reference, path, manifest_sha256, query):
    path = Path(path)
    metadata = {b"h2o_fixture_manifest_sha256": manifest_sha256.encode(), b"h2o_query": query.encode()}
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        feather.write_feather(reference.replace_schema_metadata(metadata), temporary, compression="uncompressed")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
