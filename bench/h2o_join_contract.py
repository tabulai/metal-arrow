"""Derive fused-join snapshot expectations from published input schemas.

No native execution or observed counters enter the derivation. The two join
keys are imported as int32. Inner joins additionally import every output
column's physical input storage, reusing the left key when its original
physical codes are int32. J3 retains the original two-key lookup route.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "bench/results/h2o-joins-pandas-m1-ultra-2026-11-07"
WIDTHS = {"int8": 1, "int16": 2, "int32": 4, "float64": 8}
EXPECTED = {
    "j1-10m": (10, 270000130), "j2-10m": (12, 270190000),
    "j3-10m": (2, 40040000), "j4-10m": (13, 310210000), "j5-10m": (14, 540000000),
    "j1-100m": (10, 2900001300), "j2-100m": (12, 2902100000),
    "j3-100m": (2, 400400000), "j4-100m": (12, 2902100000), "j5-100m": (14, 5800000000),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physical_type(receipt, side, name):
    dtype = receipt["input_dtypes"][side][name]
    if dtype == "category":
        dtype = receipt["category_code_dtypes"][side][name]
    if dtype not in WIDTHS:
        raise ValueError(f"Unsupported canonical physical input: {side}.{name} {dtype}")
    return dtype


def derive_contract(receipt):
    key, how = receipt["key"], receipt["how"]
    left_rows, right_rows = receipt["input_rows"], receipt["right_rows"]
    key_bytes = 4 * (left_rows + right_rows)
    payloads = []
    if how == "inner":
        for side, rows in (("left", left_rows), ("right", right_rows)):
            for name in receipt["input_dtypes"][side]:
                if side == "right" and name == key:
                    continue
                dtype = physical_type(receipt, side, name)
                payloads.append({"side": side, "column": name, "physical_dtype": dtype,
                                 "rows": rows, "bytes_per_row": WIDTHS[dtype],
                                 "bytes": rows * WIDTHS[dtype]})
        if len(payloads) != len(receipt["output_columns"]):
            raise ValueError("Physical output projection differs from the archived output width")
        reused = physical_type(receipt, "left", key) == "int32"
        imports = 2 + len(payloads) - int(reused)
        payload_bytes = sum(column["bytes"] for column in payloads)
        reused_bytes = 4 * left_rows if reused else 0
        right_payloads = [column for column in payloads if column["side"] == "right"]
        packing_eligible = (right_rows >= 1 << 20
                            and receipt["output_rows"] >= (right_rows + 1) // 2
                            and len(right_payloads) >= 3)
        dispatches = 7 if packing_eligible else 6
    elif how == "left" and receipt["query"] == "j3":
        imports, payload_bytes, reused_bytes, reused, dispatches = 2, 0, 0, False, 3
        packing_eligible = False
    else:
        raise ValueError("Contract is limited to the five canonical unique-right H2O joins")
    return {
        "residency": {"unregistered_imports": imports,
                      "imported_bytes": key_bytes + payload_bytes - reused_bytes},
        "counters": {"gpu_operations": 1, "gpu_dispatches": dispatches, "gpu_command_buffers": 3},
        "derivation": {
            "method": "Input row counts, original numeric dtypes and categorical code widths; no observed counters",
            "route": "fused-inner-gather" if how == "inner" else "original-left-lookup",
            "join_key": key, "normalized_key_bytes": key_bytes,
            "payload_columns": payloads, "payload_physical_bytes": payload_bytes,
            "reuse_left_int32_key": reused, "deduplicated_left_key_bytes": reused_bytes,
            "rhs_packing_eligible": packing_eligible,
            "packing_policy": "Inner join, RHS rows >= 2**20, output rows >= ceil(RHS rows/2), and at least 3 RHS payload columns; canonical run requires optional packing allocation to succeed",
            "bytes_formula": "4*(left_rows+right_rows) + physical_payload_bytes - reused_left_key_bytes",
        },
    }


def generate(published):
    published = Path(published)
    run = json.loads((published / "run.json").read_text())
    result = {}
    for case, expected in EXPECTED.items():
        path = published / (case + ".json")
        receipt = json.loads(path.read_text())
        entry = next(r for r in run["cases"] if r["query"] == receipt["query"] and r["tier"] == receipt["tier"])
        digest = sha(path)
        if digest != entry["result_sha256"]:
            raise ValueError(f"Archived receipt differs from its run manifest: {case}")
        contract = derive_contract(receipt)
        actual = tuple(contract["residency"][name] for name in ("unregistered_imports", "imported_bytes"))
        if actual != expected:
            raise AssertionError(f"Canonical schema derivation changed for {case}: {actual}, expected {expected}")
        contract["derivation"].update(receipt_file=path.name, receipt_sha256=digest,
                                      input_dtypes=receipt["input_dtypes"],
                                      category_code_dtypes=receipt["category_code_dtypes"])
        result[case] = contract
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, default=PUBLISHED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contracts = generate(args.published)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial")
    temporary.write_text(json.dumps(contracts, indent=2) + "\n")
    temporary.replace(args.out)
    print(json.dumps({"out": str(args.out.resolve()), "sha256": sha(args.out),
                      "contracts": {case: data["residency"] for case, data in contracts.items()}}, indent=2))


if __name__ == "__main__":
    main()
