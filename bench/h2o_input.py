"""Convert a generated H2O group-by CSV to uncompressed Feather V2.

Generate the source CSV in your data directory with R and data.table:

    curl -fsSLO https://raw.githubusercontent.com/duckdblabs/db-benchmark/2f05a6fca95116ab65e9cf8af53f9dc144a8023f/_data/groupby-datagen.R
    shasum -a 256 groupby-datagen.R
    Rscript --vanilla groupby-datagen.R 1e7 1e2 0 0
    Rscript --vanilla groupby-datagen.R 1e8 1e2 0 0

The generator SHA-256 is bfcc1b01bee40a9051315d468b46b6dc0e98a7c7e6f3a1ca0175c4952c8cded6.
From the repo, run:

    python -m bench.h2o_input /path/to/G1_1e7_1e2_0_0.csv --rows 10000000
    python -m bench.h2o_input /path/to/G1_1e8_1e2_0_0.csv --rows 100000000

Both inputs keep the R generator's string, integer and double types. Each
output record batch covers at most one 512 MiB CSV block. The 10M-row input
fits in one batch. The output is written atomically beside the source CSV.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.ipc as ipc


SCHEMA = pa.schema([
    ("id1", pa.string()), ("id2", pa.string()), ("id3", pa.string()),
    ("id4", pa.int32()), ("id5", pa.int32()), ("id6", pa.int32()),
    ("v1", pa.int32()), ("v2", pa.int32()), ("v3", pa.float64()),
])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert(source, expected_rows):
    target = source.with_suffix(".feather")
    if target == source:
        raise ValueError("Input must be a source CSV")
    records = 0
    batches = 0
    with csv.open_csv(
        source,
        read_options=csv.ReadOptions(block_size=512 * 1024 * 1024),
        convert_options=csv.ConvertOptions(column_types=SCHEMA, strings_can_be_null=True),
    ) as reader:
        if reader.schema != SCHEMA:
            raise ValueError(f"Unexpected source schema: {reader.schema}")
        fd, name = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".partial")
        os.close(fd)
        staging = Path(name)
        try:
            with ipc.new_file(staging, SCHEMA) as writer:
                for batch in reader:
                    if any(column.null_count for column in batch.columns):
                        raise ValueError("The benchmark input must be the no-NA variant")
                    writer.write_batch(batch)
                    records += batch.num_rows
                    batches += 1
            if records != expected_rows:
                raise ValueError(f"Expected {expected_rows:,} rows, read {records:,}")
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
    return {
        "csv": str(source), "csv_sha256": sha256(source),
        "feather": str(target), "feather_sha256": sha256(target),
        "rows": records, "record_batches": batches, "pyarrow": pa.__version__,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a no-NA H2O group-by input.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--rows", type=int, required=True, help="Expected number of data rows")
    args = parser.parse_args()
    print(json.dumps(convert(args.csv, args.rows), indent=2))
