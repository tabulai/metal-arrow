"""Ordinary Polars frames with frozen P2 inputs and independent NumPy result oracles."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa


_WORKLOADS = Path(__file__).resolve().parents[1] / "workloads"
_MANIFEST = json.loads((_WORKLOADS / "polars-relational-star.json").read_text())
_P2 = json.loads((_WORKLOADS / _MANIFEST["input_manifest"]).read_text())
SIZES = tuple(_MANIFEST["input_cases"])
_BLOCK = 1 << 18
_MISSING = int(np.iinfo(np.int64).min)
_SCHEMAS = {
    "star": [("region_id", pl.Int64), ("rows", pl.UInt32), ("valid", pl.UInt32), ("revenue", pl.Int64)],
    "enriched": [("customer_id", pl.Int64), ("amount", pl.Int64), ("region_id", pl.Int64)],
    "drop_null": [("region_id", pl.Int64), ("revenue", pl.Int64)],
    "revenue": [("region_id", pl.Int64), ("revenue", pl.Int64)],
    "orders_revenue": [("region_id", pl.Int64), ("orders", pl.UInt32), ("revenue", pl.Int64)],
}


def _series(name, values, bounds, missing=None):
    chunks = []
    for start, stop in zip(bounds, bounds[1:]):
        mask = None if missing is None else missing[start:stop]
        chunks.append(pa.array(values[start:stop], mask=mask))
    # Construct columns separately. An Arrow table aligns record batches across columns.
    return pl.from_arrow(pa.chunked_array(chunks), rechunk=False).rename(name)


def _make_fact(case, rng):
    n, d = case["fact_rows"], case["dimension_rows"]
    customers = rng.integers(0, d + d // 8, n, dtype=np.int64)
    amounts = rng.integers(-4096, 4097, n, dtype=np.int64)
    missing = np.zeros(n, dtype=np.bool_)
    missing[::31] = True
    bounds = case["arrow_chunk_boundaries"]["fact"]
    return pl.DataFrame([
        _series("customer_id", customers, bounds["customer_id"]),
        _series("amount", amounts, bounds["amount"], missing),
    ])


def _make_frames(case, seed):
    d = case["dimension_rows"]
    rng = np.random.Generator(np.random.PCG64(seed))
    dim_keys = np.arange(d, dtype=np.int64)
    rng.shuffle(dim_keys)
    regions = rng.integers(0, min(d, 128), d, dtype=np.int64)
    fact = _make_fact(case, rng)
    bounds = case["arrow_chunk_boundaries"]["dimension"]
    dim = pl.DataFrame([
        _series("customer_id", dim_keys, bounds["customer_id"]),
        _series("region_id", regions, bounds["region_id"]),
    ])
    return fact, dim


def make_frames(size):
    """Construct ordinary, independently chunked Int64 columns, without scanning an oracle."""
    return _make_frames(_P2["cases"][size], _P2["generator"]["seed"])


def _sweep_case(rows):
    if type(rows) is not int or rows < 1:
        raise ValueError("fact rows must be a positive integer")
    dim_rows = max(1, rows // 8)

    def bounds(length, column):
        # The P2 cuts have distinct boundaries per column. Very short inputs
        # can collapse cuts, so keep only the distinct interior positions.
        cuts = (length // 8 + column + 1, length // 2 - column - 1, 7 * length // 8 + column)
        return [0, *sorted({cut for cut in cuts if 0 < cut < length}), length]

    return {
        "fact_rows": rows, "dimension_rows": dim_rows, "null_amounts": (rows + 30) // 31,
        "arrow_chunk_boundaries": {
            "fact": {"customer_id": bounds(rows, 0), "amount": bounds(rows, 1)},
            "dimension": {"customer_id": bounds(dim_rows, 0), "region_id": bounds(dim_rows, 1)},
        },
    }


def make_sweep_frames(rows, seed):
    """Generate both tables from one PCG64 stream, allocating new inputs on every call."""
    return _make_frames(_sweep_case(rows), seed)


def make_fact_sequence(size, batches, seed):
    """One frozen P2 fact/dimension pair followed by independent facts from PCG64(seed)."""
    if batches < 1:
        raise ValueError("a fact sequence requires at least one batch")
    first, dim = make_frames(size)
    rng = np.random.Generator(np.random.PCG64(seed))
    facts = [first]
    for _ in range(1, batches):
        facts.append(_make_fact(_P2["cases"][size], rng))
    return facts, dim


def _assert_disjoint_frames(frames):
    """Check the logical value and validity byte ranges across the full set of live frames."""
    arrays = []  # Keep all Arrow exports alive until the address comparison is complete.
    ranges = []
    for owner, frame in enumerate(frames):
        for name in frame.columns:
            for series in frame[name].get_chunks():
                chunk = series.to_arrow()
                if not len(chunk):
                    continue
                _check(chunk.type, pa.int64(), f"frame {owner} {name} type")
                arrays.append(chunk)
                validity, values = chunk.buffers()
                begin, end = chunk.offset, chunk.offset + len(chunk)
                ranges.append((values.address + 8 * begin, values.address + 8 * end, owner))
                if validity is not None:
                    ranges.append((validity.address + begin // 8, validity.address + (end + 7) // 8, owner))
    furthest_end, owner = 0, None
    for start, end, batch in sorted(ranges):
        if start < furthest_end and batch != owner:
            raise AssertionError(f"frames {owner} and {batch} share input bytes")
        if end > furthest_end:
            furthest_end, owner = end, batch


def assert_disjoint_facts(facts):
    """Check that logical value and validity byte ranges never overlap across fact batches."""
    _assert_disjoint_frames(fact.select("customer_id", "amount") for fact in facts)


def assert_disjoint_inputs(*pairs):
    """Check all fact and dimension buffers, including both sides of each input pair."""
    _assert_disjoint_frames(frame for pair in pairs for frame in pair)


def _check(actual, expected, description):
    if actual != expected:
        raise AssertionError(f"{description}: expected {expected!r}, got {actual!r}")


def _words(series):
    """Canonical little-endian words. INT64_MIN is outside every fixture domain."""
    arrow = series.to_arrow()
    if arrow.null_count:
        arrow = arrow.fill_null(_MISSING)
    return np.asarray(arrow.to_numpy(), dtype="<i8")


def _input_hashes(case, label, frame, *, frozen=True):
    bounds = case["arrow_chunk_boundaries"][label]
    names = ["customer_id", "amount" if label == "fact" else "region_id"]
    _check(list(frame.schema.items()), [(name, pl.Int64) for name in names], f"{label} schema")
    hashes = {}
    for name in names:
        column = frame[name]
        chunks = column.get_chunks()
        _check([len(chunk) for chunk in chunks], np.diff(bounds[name]).tolist(), f"{label}.{name} chunks")
        expected_nulls = case["null_amounts"] if name == "amount" else 0
        _check(column.null_count(), expected_nulls, f"{label}.{name} nulls")
        digest = hashlib.sha256()
        for chunk in chunks:
            for start in range(0, len(chunk), _BLOCK):
                digest.update(_words(chunk.slice(start, _BLOCK)))
        hashes[name] = digest.hexdigest()
    if frozen:
        _check(hashes, case["expected"]["input_sha256"][label], f"{label} input hashes")
    return hashes


def _json_digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _update_enriched(digest, columns):
    # Interleaved triples make the digest independent of physical chunking and block size.
    digest.update(np.column_stack(columns).astype("<i8", copy=False))


@dataclass
class Oracle:
    metadata: dict
    star_rows: list
    drop_null_rows: list
    enriched_sha256: str

    def ordered_rows(self, query):
        if query == "revenue":
            return [(region, total) for region, _, _, total in self.star_rows]
        if query == "orders_revenue":
            return [(region, orders, total) for region, orders, _, total in self.star_rows]
        if query == "star":
            return self.star_rows
        if query == "drop_null":
            return self.drop_null_rows
        raise ValueError(f"unknown grouped query: {query}")

    def summary(self):
        return {
            **self.metadata,
            "groups": len(self.star_rows),
            "null_region_row": next((row for row in self.star_rows if row[0] is None), None),
            "output_sha256": {name: self.enriched_sha256 if name == "enriched" else _json_digest(self.ordered_rows(name))
                              for name in _SCHEMAS},
        }

    def verify(self, query, frame):
        """Check the complete ordered output and exact schema, using bounded memory."""
        if not isinstance(frame, pl.DataFrame):
            raise AssertionError("expected a materialized Polars DataFrame")
        schema = _SCHEMAS[query]
        _check(list(frame.schema.items()), schema, f"{query} schema")
        if query == "enriched":
            _check(frame.height, self.metadata["selected_rows"], "enriched rows")
            _check([frame[name].null_count() for name, _ in schema],
                   [0, 0, self.metadata["unmatched_rows"]], "enriched null counts")
            digest = hashlib.sha256()
            for block in frame.iter_slices(_BLOCK):
                _update_enriched(digest, [_words(block[name]) for name, _ in schema])
            output_sha256 = digest.hexdigest()
            _check(output_sha256, self.enriched_sha256, "enriched source-ordered rows")
        else:
            expected = self.ordered_rows(query)
            _check(frame.height, len(expected), f"{query} rows")
            rows = frame.rows()
            _check(rows, expected, f"{query} ordered rows")
            output_sha256 = _json_digest(rows)
        return {"rows": frame.height, "schema": [{"name": name, "dtype": str(t)} for name, t in schema],
                "output_sha256": output_sha256}


def build_oracle(size, fact, dim, *, frozen=True):
    """Verify input structure and compute all outputs. Frozen facts also match the P2 goldens."""
    case = _P2["cases"][size]
    hashes = {"fact": _input_hashes(case, "fact", fact, frozen=frozen),
              "dimension": _input_hashes(case, "dimension", dim)}
    return _compute_oracle(size, fact, dim, hashes, golden=case["expected"] if frozen else None)


def build_sweep_oracle(rows, fact, dim):
    """Check input structure, fingerprint both tables and compute all expected ordered groups."""
    case = _sweep_case(rows)
    hashes = {"fact": _input_hashes(case, "fact", fact, frozen=False),
              "dimension": _input_hashes(case, "dimension", dim, frozen=False)}
    return _compute_oracle(rows, fact, dim, hashes, golden=None)


def _compute_oracle(size, fact, dim, hashes, *, golden):
    d = dim.height
    keys = _words(dim["customer_id"])
    if (keys < 0).any() or (keys >= d).any():
        raise AssertionError("dimension key is out of range")
    lookup = np.full(d, _MISSING, dtype=np.int64)
    lookup[keys] = _words(dim["region_id"])
    null_group = min(128, d)
    if (lookup < 0).any() or (lookup >= null_group).any():
        raise AssertionError("dimension keys must form a permutation with valid region values")

    counts = np.zeros(null_group + 1, dtype=np.int64)
    totals = np.zeros_like(counts)
    first = np.full_like(counts, fact.height)
    digest = hashlib.sha256()
    for start in range(0, fact.height, _BLOCK):
        block = fact.slice(start, _BLOCK)
        amounts = _words(block["amount"])
        positive = np.flatnonzero(amounts > 0)  # null amounts map to a negative sentinel
        customers = _words(block["customer_id"])[positive]
        amounts = amounts[positive]
        matched = (customers >= 0) & (customers < d)
        group_ids = np.full(len(positive), null_group, dtype=np.int64)
        group_ids[matched] = lookup[customers[matched]]
        _update_enriched(digest, [customers, amounts, np.where(matched, group_ids, _MISSING)])
        counts += np.bincount(group_ids, minlength=len(counts))
        np.add.at(totals, group_ids, amounts)
        np.minimum.at(first, group_ids, start + positive)

    observed = np.flatnonzero(counts)
    star = [(None if g == null_group else int(g), int(counts[g]), int(counts[g]), int(totals[g]))
            for g in observed]
    matched_groups = observed[observed != null_group]
    drop_null = [(int(g), int(totals[g])) for g in matched_groups[np.argsort(first[matched_groups])]]
    selected, unmatched = int(counts.sum()), int(counts[null_group])
    if golden is not None:
        _check(drop_null, list(zip(golden["ordered_region_ids"], golden["ordered_amount_sums"], strict=True)),
               "P2 first-seen grouped sums")
        _check((selected, unmatched), (golden["selected_rows"], golden["unmatched_rows"]), "selected/unmatched rows")
    metadata = {"size": size, "fact_rows": fact.height, "dimension_rows": d, "input_sha256": hashes,
                "selected_rows": selected, "matched_rows": selected - unmatched, "unmatched_rows": unmatched}
    oracle = Oracle(metadata, star, drop_null, digest.hexdigest())
    if golden is not None and size == "16M":
        summary = oracle.summary()
        observed = {name: metadata[name] for name in ("size", "fact_rows", "dimension_rows", "selected_rows",
                                                      "matched_rows", "unmatched_rows")}
        observed.update(star_groups=summary["groups"], star_null_region_row=list(summary["null_region_row"]))
        for query in ("star", "revenue", "orders_revenue"):
            observed[f"{query}_schema"] = [[name, str(dtype)] for name, dtype in _SCHEMAS[query]]
            observed[f"{query}_rows_sha256"] = summary["output_sha256"][query]
        for name, value in observed.items():
            _check(value, _MANIFEST["binding"][name], f"binding {name}")
    return oracle
