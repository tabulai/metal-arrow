"""Full pandas result checks and a partitioned Polars reference for H2O Q10.

The wide reference stores exact string dictionaries and every group, sum and
count. A hash index accelerates lookup only; all six keys and both measures are
compared after lookup, and each reference row must be visited exactly once.
"""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.ipc as ipc

from bench.h2o_input import sha256
from bench.h2o_run import FLOAT_MEASURES, KEYS, canonical

CATS = ("id1", "id2", "id3")
WIDE = KEYS["q10"]
SHARDS = 16
BATCH = 1_000_000


def write_q10(source, dest):
    import polars as pl

    dest.mkdir(parents=True, exist_ok=False)
    source_table = feather.read_table(source, columns=[*WIDE, "v3"], memory_map=True)
    dictionaries = {}
    for name in CATS:
        parts = [pc.unique(c) for c in source_table[name].chunks]
        values = pc.unique(pa.concat_arrays(parts))
        dictionaries[name] = pc.take(values, pc.sort_indices(values))
        feather.write_feather(pa.table({name: dictionaries[name]}), dest / f"{name}.arrow",
                              compression="uncompressed")

    # Partition on a full grouping column, so equal keys always stay together.
    with tempfile.TemporaryDirectory(dir=dest) as work, ExitStack() as files:
        writers = {}
        for batch in source_table.to_batches(max_chunksize=BATCH):
            arrays = {name: pc.index_in(batch[name], value_set=dictionaries[name])
                      if name in CATS else batch[name] for name in source_table.column_names}
            if any(array.null_count for array in arrays.values()):
                raise ValueError("Expected the no-NA H2O fixture")
            frame = pl.from_arrow(pa.table(arrays)).with_columns((pl.col("id1") % SHARDS).alias("_part"))
            for (part,), sub in frame.partition_by("_part", as_dict=True, include_key=False).items():
                table = sub.to_arrow()
                if part not in writers:
                    sink = files.enter_context(pa.OSFile(str(Path(work) / str(part)), "wb"))
                    writers[part] = files.enter_context(ipc.new_file(sink, table.schema))
                writers[part].write_table(table)
        files.close()
        rows = 0
        shards = []
        for part in sorted(writers):
            raw = pl.read_ipc(Path(work) / str(part), memory_map=True)
            grouped = raw.group_by(WIDE).agg(pl.col("v3").sum(), pl.len().cast(pl.Int64).alias("count"))
            path = dest / f"part-{part:02d}.arrow"
            feather.write_feather(grouped.to_arrow(), path, compression="uncompressed")
            rows += grouped.height
            shards.append({"file": path.name, "rows": grouped.height, "sha256": sha256(path)})
            del grouped, raw
    manifest = {"rows": rows, "input_rows": len(source_table), "input_sha256": sha256(source),
                "polars": pl.__version__, "shards": shards,
                "dictionaries": {k: sha256(dest / f"{k}.arrow") for k in CATS}}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{source.name}: {rows:,} Polars groups", flush=True)


def require_close(actual, expected):
    close = np.isclose(actual, expected, rtol=1e-11, atol=1e-11, equal_nan=False)
    if not close.all():
        raise AssertionError("A floating-point aggregate differs from Polars")
    return float(np.max(np.abs(actual - expected), initial=0))


def key_hash(columns):
    # This recurrence merely indexes the six actual integer columns. The
    # fixture must have unique hashes, verified before any query can run.
    h = np.full(len(columns[0]), 14695981039346656037, dtype=np.uint64)
    for col in columns:
        np.bitwise_xor(h, col.astype(np.uint64, copy=False), out=h)
        h *= np.uint64(1099511628211)
    return h


class SuiteOracle:
    def __init__(self, query, reference):
        self.query = query
        if query != "q10":
            self.expected = feather.read_table(reference, memory_map=True)
            self.rows = len(self.expected)
            return
        reference = Path(reference)
        manifest = json.loads((reference / "manifest.json").read_text())
        self.rows = manifest["rows"]
        self.labels = {}
        for name, digest in manifest["dictionaries"].items():
            path = reference / f"{name}.arrow"
            if sha256(path) != digest:
                raise ValueError(f"Corrupt label dictionary {name}")
            self.labels[name] = feather.read_table(path, memory_map=True)[name].combine_chunks()
        self.parts = []
        for entry in manifest["shards"]:
            path = reference / entry["file"]
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Corrupt reference shard {path.name}")
            table = feather.read_table(path, memory_map=True)
            cols = [table[k].to_numpy() for k in (*WIDE, "v3", "count")]
            hashes = pd.Index(key_hash(cols[:6]))
            if not hashes.is_unique or len(table) != entry["rows"]:
                raise ValueError("Reference index requires a unique hash for each group")
            self.parts.append((cols, hashes))

    def verify(self, answer):
        q = self.query
        if not isinstance(answer, pd.DataFrame) or len(answer) != self.rows or not isinstance(answer.index, pd.RangeIndex):
            raise AssertionError(f"Wrong output shape, index or type for {q}")
        dtypes = {k: str(v) for k, v in answer.dtypes.items()}
        if q != "q10":
            actual = canonical(pa.Table.from_pandas(answer, preserve_index=False), q)
            if actual.schema != self.expected.schema:
                raise AssertionError(f"Output columns differ for {q}")
            errors = {}
            for name in actual.column_names:
                if name in FLOAT_MEASURES.get(q, ()) and q != "q8":
                    errors[name] = require_close(actual[name].to_numpy(), self.expected[name].to_numpy())
                elif not actual[name].equals(self.expected[name]):
                    raise AssertionError(f"{q}.{name} differs from Polars")
        else:
            errors = {"v3": self._verify_q10(answer)}
        return {"matches": "polars", "rows": self.rows, "dtypes": dtypes, "max_abs_float_error": errors}

    def _verify_q10(self, answer):
        if list(answer.columns) != [*WIDE, "v3", "count"]:
            raise AssertionError("Wrong Q10 output columns")
        cols = []
        mappings = []
        for name in WIDE:
            col = answer[name]
            if name in CATS and isinstance(col.dtype, pd.CategoricalDtype):
                codes = pc.index_in(pa.array(col.cat.categories, type=pa.string()), value_set=self.labels[name])
                if codes.null_count:
                    raise AssertionError("Unexpected output category")
                mappings.append(codes.to_numpy())
                cols.append(col.cat.codes.to_numpy())
            else:
                mappings.append(None)
                cols.append(col)
        seen = [np.zeros(len(h), dtype=bool) for _, h in self.parts]
        error = 0.
        with ThreadPoolExecutor(max_workers=min(8, len(self.parts))) as workers:
            for lo in range(0, self.rows, BATCH):
                chunk_error = self._verify_batch(answer, cols, mappings, seen, workers, lo)
                error = max(error, chunk_error)
        if not all(rows.all() for rows in seen):
            raise AssertionError("Missing or duplicated Q10 groups")
        return error

    def _verify_batch(self, answer, cols, mappings, seen, workers, lo):
        sl = slice(lo, lo + BATCH)
        keys = []
        for name, col, mapping in zip(WIDE, cols, mappings):
            if mapping is not None:
                indices = col[sl]
                if indices.min(initial=0) < 0:
                    raise AssertionError("Null grouped key")
                key = mapping[indices]
            elif name in CATS:
                ids = pc.index_in(pa.array(col.iloc[sl], type=pa.string()), value_set=self.labels[name])
                if ids.null_count:
                    raise AssertionError("Unexpected output label")
                key = ids.to_numpy()
            else:
                key = col.iloc[sl].to_numpy()
            keys.append(key)
        hashes = key_hash(keys)
        partition = keys[0] % SHARDS
        sums, counts = (answer[name].iloc[sl].to_numpy() for name in ("v3", "count"))
        def check_shard(i):
            expected, index = self.parts[i]
            positions = np.flatnonzero(partition == i)
            loc = index.get_indexer(hashes[positions])
            if (loc < 0).any():
                raise AssertionError("Unknown Q10 group")
            for actual, reference in zip(keys, expected[:6]):
                if not np.array_equal(actual[positions], reference[loc]):
                    raise AssertionError("Q10 grouping tuple differs")
            if not np.array_equal(counts[positions], expected[7][loc]):
                raise AssertionError("Q10 count differs")
            seen[i][loc] = True
            return require_close(sums[positions], expected[6][loc])

        # Each worker addresses a distinct reference index and visitation array.
        return max(workers.map(check_shard, range(len(self.parts))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    write_q10(args.source, args.dest)
