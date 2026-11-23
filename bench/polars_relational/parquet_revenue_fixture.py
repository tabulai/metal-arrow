"""Write reproducible multi-row-group Parquet files and compute independent revenue oracles."""
import argparse
import hashlib
import json
from pathlib import Path

from bench.polars_relational.baseline import digest

FACT = ("customer_id", "amount", "transaction_no", "store_id")
DIMENSION = ("customer_id", "region_id", "segment", "active")
DEFAULT_INPUT_SEED = 20261106


def row_digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _file_receipt(path, expected_columns):
    import pyarrow.parquet as pq

    meta = pq.read_metadata(path)
    if tuple(meta.schema.names) != expected_columns:
        raise AssertionError(f"unexpected file schema: {meta.schema.names}")
    receipt = {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path),
               "rows": meta.num_rows, "row_groups": meta.num_row_groups, "columns": meta.schema.names,
               "projected_columns": list(expected_columns[:2])}
    if expected_columns == FACT:
        excluded = mixed = eligible = 0
        for i in range(meta.num_row_groups):
            stats = meta.row_group(i).column(1).statistics
            if stats is None:
                raise AssertionError("fact.amount needs Parquet min/max and null-count statistics")
            if stats.num_values == 0 or stats.max <= 0:
                excluded += 1
            elif stats.min <= 0 or stats.null_count > 0:
                mixed += 1
            else:
                eligible += 1
        if not excluded or not mixed:
            raise AssertionError("fixture requires both prunable and mixed amount row groups")
        receipt.update(prunable_row_groups=excluded, mixed_row_groups=mixed,
                       entirely_positive_row_groups=eligible)
    return receipt


def _write_files(directory, seed, rows, row_group_rows):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.Generator(np.random.PCG64(seed))
    dim_rows = rows // 8
    dim_key = rng.permutation(dim_rows).astype(np.int64, copy=False)
    dim_region = rng.integers(0, min(128, dim_rows), dim_rows, dtype=np.int64)
    dimension = pa.table(dict(zip(DIMENSION, [dim_key, dim_region, dim_key % 1009, dim_key % 2 == 0], strict=True)))
    dim_path = directory / f"dimension-{seed}.parquet"
    fact_path = directory / f"fact-{seed}.parquet"
    pq.write_table(dimension, dim_path, row_group_size=row_group_rows, compression="zstd",
                   write_statistics=True, use_dictionary=False)
    schema = pa.schema([(name, pa.int64()) for name in FACT])
    with pq.ParquetWriter(fact_path, schema, compression="zstd", write_statistics=True, use_dictionary=False) as writer:
        for group, offset in enumerate(range(0, rows, row_group_rows)):
            length = min(row_group_rows, rows - offset)
            keys = rng.integers(0, dim_rows + max(1, dim_rows // 8), length, dtype=np.int64)
            amounts = rng.integers(-4096, 4097, length, dtype=np.int64)
            if group % 4 == 0:
                amounts = -np.abs(amounts)
            ordinal = np.arange(offset, offset + length, dtype=np.int64)
            amount_array = pa.array(amounts, mask=(ordinal % 31 == 0))
            table = pa.Table.from_arrays([pa.array(keys), amount_array, pa.array(ordinal),
                                          pa.array((keys + seed) % 4093)], schema=schema)
            writer.write_table(table, row_group_size=row_group_rows)
    return fact_path, dim_path


def _oracle(fact_path, dim_path):
    """Use the actual files, projecting the required columns without applying a reader predicate."""
    import numpy as np
    import pyarrow.parquet as pq

    dim = pq.read_table(dim_path, columns=list(DIMENSION[:2]))
    keys, region_ids = (dim[name].to_numpy() for name in DIMENSION[:2])
    lookup = np.full(len(dim), -1, dtype=np.int64)
    lookup[keys] = region_ids
    if (lookup < 0).any() or (lookup >= 128).any():
        raise AssertionError("dimension keys must map each key exactly once to a fixture region")
    counts = np.zeros(129, dtype=np.int64)
    totals = np.zeros_like(counts)
    for batch in pq.ParquetFile(fact_path).iter_batches(columns=list(FACT[:2])):
        keys = batch.column(0).to_numpy()
        amounts = batch.column(1).fill_null(0).to_numpy()
        positive = amounts > 0
        keys, amounts = keys[positive], amounts[positive]
        matched = (keys >= 0) & (keys < len(lookup))
        group_ids = np.full(len(keys), 128, dtype=np.int64)
        group_ids[matched] = lookup[keys[matched]]
        counts += np.bincount(group_ids, minlength=129)
        np.add.at(totals, group_ids, amounts)

    ordered = [[None if i == 128 else int(i), int(counts[i]), int(totals[i])] for i in np.flatnonzero(counts)]
    return {"ordered_groups": ordered, "selected_rows": int(counts.sum()), "unmatched_rows": int(counts[128]),
            "output_sha256": {"revenue": row_digest([[region, total] for region, _, total in ordered]),
                              "orders_revenue": row_digest(ordered)}}


def generate(directory, rows, row_group_rows, blocks, input_seed=DEFAULT_INPUT_SEED):
    import pyarrow as pa

    directory.mkdir(parents=True, exist_ok=True)
    config = {"revision": 1, "fact_rows": rows, "dimension_rows": rows // 8, "row_group_rows": row_group_rows,
              "blocks": blocks, "input_seed": input_seed, "compression": "zstd", "pyarrow": pa.__version__}
    path = directory / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if any(manifest.get(k) != value for k, value in config.items()):
            raise ValueError("existing manifest has a different fixture configuration; use a separate directory")
        for dataset in manifest["datasets"].values():
            for role in ("fact", "dimension"):
                receipt = dataset[role]
                if digest(directory / receipt["file"]) != receipt["sha256"]:
                    raise ValueError(f"changed fixture: {receipt['file']}")
        return manifest

    datasets = {}
    for seed in range(input_seed, input_seed + 2 * blocks):
        fact_path, dim_path = _write_files(directory, seed, rows, row_group_rows)
        datasets[str(seed)] = {"fact": _file_receipt(fact_path, FACT), "dimension": _file_receipt(dim_path, DIMENSION),
                               "oracle": _oracle(fact_path, dim_path)}
        print(f"Prepared fact and dimension for seed {seed}", flush=True)
    manifest = {**config, "datasets": datasets}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=1 << 24)
    parser.add_argument("--row-group-rows", type=int, default=1 << 18)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--input-seed", type=int, default=DEFAULT_INPUT_SEED)
    args = parser.parse_args()
    if min(args.blocks, args.row_group_rows) < 1 or args.rows < max(64, 2 * args.row_group_rows) or args.input_seed < 0:
        parser.error("use at least 64 fact rows and two full row groups, positive blocks and a nonnegative seed")
    generate(args.directory, args.rows, args.row_group_rows, args.blocks, args.input_seed)


if __name__ == "__main__":
    main()
