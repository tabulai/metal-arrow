"""Compare complete fused and baseline Metal outputs in their original row order."""
import argparse
import json
import os
from pathlib import Path

import metal_arrow as ma
import numpy as np
import pandas as pd
import pyarrow.feather as feather

from bench.h2o_group_sum_replay import loaded_library, require_symbols
from bench.h2o_q7_from_pandas import matched_file
from bench.h2o_q7_import_paired import load_baseline, python_identity, ROOT
from bench.h2o_suite_pandas import CAT, columns, public_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the six completed timing records")
    parser.add_argument("--baseline-checkout", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, help="Alternate directory for the same verified fixtures")
    parser.add_argument("--baseline-library", type=Path)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    baseline = args.baseline_checkout.resolve(strict=True)
    before = load_baseline(baseline)
    first = json.loads((args.results / "q1-10m.json").read_text())
    libraries = {}
    sources = {}
    for arm, prefix, module, checkout, override in (
        ("before", "baseline", before, baseline, args.baseline_library),
        ("candidate", "candidate", ma, ROOT, args.library),
    ):
        digest = first[prefix + "_library_sha256"]
        library = matched_file(override or Path(first[prefix + "_library"]), digest)
        sources[arm] = python_identity(checkout)["python_sha256"]
        os.environ["MA_LIBRARY"] = str(library)
        require_symbols(module.get_context().lib, ["ma_chunked_group_sum_i64"])
        if loaded_library(module.get_context().lib.ma_chunked_group_sum_i64) != library:
            raise ValueError(f"Unexpected {arm} library")
        libraries[arm] = digest

    checks = []
    for tier in ("10m", "100m"):
        source = None
        for q in ("q1", "q4", "q5"):
            r = json.loads((args.results / f"{q}-{tier}.json").read_text())
            if (sources != {k: v["python_sha256"] for k, v in r["python_sources"].items()}
                    or r["baseline_library_sha256"] != libraries["before"]
                    or r["candidate_library_sha256"] != libraries["candidate"]):
                raise ValueError("Benchmark sources or libraries differ")
            path = Path(r["input"])
            if source is None:
                source = matched_file(args.input_dir / path.name if args.input_dir else path, r["input_sha256"])
                input_digest = r["input_sha256"]
            if input_digest != r["input_sha256"] or path.name != source.name:
                raise ValueError("Benchmark fixtures differ within a tier")
            names = columns(q)
            frame = feather.read_table(source, columns=names, memory_map=True).to_pandas(
                categories=[k for k in names if k in CAT])
            old, new = (public_call(pkg, q, frame)() for pkg in (before, ma))
            pd.testing.assert_frame_equal(old, new, check_exact=True)
            floats = [k for k in new if new[k].dtype == np.float64]
            for k in floats:
                np.testing.assert_array_equal(old[k].to_numpy().view(np.uint64), new[k].to_numpy().view(np.uint64))
            checks.append({"query": q, "tier": tier, "input_sha256": input_digest, "output_rows": len(old),
                           "columns": list(old), "bitwise_float_columns": floats,
                           "same_values_dtypes_order_and_index": True})
            del old, new, frame
    receipt = {"python_sha256": sources, "library_sha256": libraries, "checks": checks}
    (args.results / "previous-output-equivalence.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
