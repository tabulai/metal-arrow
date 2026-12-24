"""Rotate engine order after every TPC-H trial, keeping one process per engine."""

import argparse
import multiprocessing
from pathlib import Path

from .run import run


ENGINES = ("quixote", "metal_optimized", "quixote_sql", "metal_scan", "duckdb", "polars")


def compare(root, out, repeats, threads, queries, engines=ENGINES, pause=0):
    ctx = multiprocessing.get_context("spawn")
    workers = []
    try:
        for name in engines:
            parent, child = ctx.Pipe()
            args = argparse.Namespace(root=root, out=out / f"{name}.json", threads=threads,
                                      engine=name, queries=queries, repeats=repeats, pause=pause)
            process = ctx.Process(target=run, args=(args, child), name=name)
            process.start()
            child.close()
            workers.append((process, parent))
            if parent.recv() != "ready":
                raise RuntimeError(f"{name} failed to initialize")
        # Only the selected process is allowed to execute a query. Both the
        # barrier and the answer comparisons are outside the wall timer.
        for n in queries:
            for trial in range(repeats + 1):
                first = (n + trial) % len(workers)
                for process, gate in workers[first:] + workers[:first]:
                    gate.send(None)
                    if gate.recv() != (n, trial):
                        raise RuntimeError(f"{process.name} out of sequence")
        for _, gate in workers:
            gate.send(None)
        for process, _ in workers:
            process.join()
            if process.exitcode:
                raise RuntimeError(f"{process.name} failed")
    finally:
        for process, gate in workers:
            gate.close()
            if process.is_alive():
                process.terminate()
            process.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", default=5, type=int)
    parser.add_argument("--threads", default=16, type=int)
    parser.add_argument("--queries", nargs="+", type=int, default=list(range(1, 23)))
    parser.add_argument("--engines", choices=ENGINES, nargs="+", default=ENGINES)
    parser.add_argument("--pause", type=float, default=0, help="idle seconds before each execution")
    args = parser.parse_args()
    compare(args.root, args.out, args.repeats, args.threads, args.queries, args.engines, args.pause)
