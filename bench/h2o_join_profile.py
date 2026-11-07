"""Profile public pandas joins with canonical full-output validation.

Stage wrappers add small measurement overhead. These diagnostic timings are
separate from the uninstrumented paired benchmark. All stages are inclusive;
exclusive times subtract nested instrumented stages only.
"""
import argparse
from contextlib import AbstractContextManager
import cProfile
from functools import wraps
import json
from pathlib import Path
import pstats
from statistics import median
from time import perf_counter_ns

import metal_arrow as ma
import pyarrow as pa

from bench.h2o_input import sha256
from bench.h2o_join_replay import (ROOT, baseline_contract, load_package, open_context,
                                  prepare_case, record, save, utc_now)
from bench.h2o_q7_import_paired import python_identity

STAGES = ("_source", "_names", "_column", "_encoded", "_keys", "_lookup",
          "_acquire", "_pandas_join", "_arrow_join")


class StageTrace(AbstractContextManager):
    def __init__(self, module, names=STAGES):
        self.module, self.names = module, names
        self.originals, self.events, self.stack = {}, [], []

    def __enter__(self):
        for name in self.names:
            original = getattr(self.module, name, None)
            if not callable(original):
                continue
            self.originals[name] = original

            def wrapper(*args, _name=name, _original=original, **kwargs):
                event = {"name": _name, "start_ns": perf_counter_ns(), "children_ns": 0,
                         "depth": len(self.stack)}
                self.stack.append(event)
                try:
                    return _original(*args, **kwargs)
                finally:
                    event["end_ns"] = perf_counter_ns()
                    self.stack.pop()
                    event["inclusive_ns"] = event["end_ns"] - event["start_ns"]
                    if self.stack:
                        self.stack[-1]["children_ns"] += event["inclusive_ns"]
                    self.events.append(event)

            setattr(self.module, name, wraps(original)(wrapper))
        return self

    def __exit__(self, *exc):
        for name, original in self.originals.items():
            setattr(self.module, name, original)

    def summary(self, wall_ms):
        result = {}
        for event in self.events:
            row = result.setdefault(event["name"], {"calls": 0, "inclusive_ms": 0., "exclusive_ms": 0.})
            row["calls"] += 1
            row["inclusive_ms"] += event["inclusive_ns"] / 1e6
            row["exclusive_ms"] += (event["inclusive_ns"] - event["children_ns"]) / 1e6
        lookup_end = [e["end_ns"] for e in self.events if e["name"] == "_lookup"]
        materialize_start = [e["start_ns"] for e in self.events if e["name"] in ("_pandas_join", "_arrow_join")]
        outer_ms = sum(e["inclusive_ns"] for e in self.events if e["depth"] == 0) / 1e6
        return {"functions": result, "unattributed_ms": wall_ms - outer_ms,
                "lookup_to_materialization_ms": ((min(materialize_start) - max(lookup_end)) / 1e6
                                                  if lookup_end and materialize_start else None),
                "gap_definition": "After _lookup returns and before _pandas_join/_arrow_join enters; includes inner-match compaction and row-index selection"}


def profile_summary(profiler):
    stats = pstats.Stats(profiler)
    entries = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
    return {"total_seconds": stats.total_tt, "top_cumulative": [
        {"file": file, "line": line, "function": name, "calls": calls,
         "self_ms": own * 1000, "cumulative_ms": cumulative * 1000}
        for (file, line, name), (_, calls, own, cumulative, _) in entries[:50]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--query", choices=("j1", "j2", "j3", "j4", "j5"), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, help="Published 985f8f0 baseline checkout; omit for current candidate")
    parser.add_argument("--primary", type=Path, help="Override the published query receipt (for tiny smoke fixtures)")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cprofile", action="store_true", help="One additional independently validated cProfile call")
    parser.add_argument("--extra-stages", default="", help="Additional comma-separated _join function names")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    out = args.out.resolve()
    if out.exists() or out.with_suffix(".partial").exists():
        parser.error("Choose a fresh profile output path")
    started = utc_now()
    pa.set_cpu_count(20)
    left, right, oracle, info, primary = prepare_case(
        args.manifest, args.query, args.scratch, out.stem, primary_path=args.primary)
    if args.package_root:
        package, identity = load_package(args.package_root, expected=primary)
    else:
        package, identity = ma, python_identity(ROOT)
    context, native = open_context(package, args.library,
                                   expected_sha256=primary["library_sha256"] if args.package_root else None)
    report = {**info, "started_at_utc": started, "python_source": identity, "native": native,
              "harness_sha256": sha256(Path(__file__)),
              "replay_source_sha256": sha256(Path(__file__).with_name("h2o_join_replay.py")),
              "repeats": args.repeats, "instrumentation": __doc__, "samples": []}
    contract = baseline_contract(left, right) if args.package_root else None
    call = lambda: package.join_unique(left, right, on=info["key"], how=info["how"],
                                       execution="gpu", output="pandas")
    report["warmup"] = record(call, oracle, module=package, contract=contract)
    save(report, out)
    stages = tuple(dict.fromkeys((*STAGES, *(s for s in args.extra_stages.split(",") if s))))
    for _ in range(args.repeats):
        with StageTrace(package._join, stages) as trace:
            row = record(call, oracle, module=package, contract=contract)
        row["stages"] = trace.summary(row["ms"])
        report["samples"].append(row)
        save(report, out)
        print(json.dumps({"query": args.query, "ms": row["ms"], "stages": row["stages"]}), flush=True)
    report["median_ms"] = median(row["ms"] for row in report["samples"])
    if args.cprofile:
        profiler = cProfile.Profile()
        row = record(lambda: profiler.runcall(call), oracle, module=package, contract=contract)
        row["profile"] = profile_summary(profiler)
        profile_path = out.with_suffix(".prof")
        profiler.dump_stats(profile_path)
        row["profile_path"], row["profile_sha256"] = str(profile_path), sha256(profile_path)
        report["cprofile"] = row
    report["completed_at_utc"] = utc_now()
    save(report, out, final=True)
    print(json.dumps({"query": args.query, "median_ms": report["median_ms"], "out": str(out)}), flush=True)


if __name__ == "__main__":
    main()
