"""PyArrow adapters behind the published H2O Q6 and Q9 PyArrow timings.

PyArrow 23 has no grouped exact median, so Q6 groups values into lists and runs
the exact linear quantile per group. Q9 streams integer products through Acero
and centers the exact integer moments. bench.h2o_q6_pandas, bench.h2o_q9_pandas
and bench.h2o_suite_pandas share these functions. This module imports neither
DuckDB nor Polars.
"""
import numpy as np
import pyarrow as pa
import pyarrow.acero as ac
import pyarrow.compute as pc


THREADS = 20
QUANTILE = pc.get_function("quantile")
LINEAR_MEDIAN = pc.QuantileOptions(q=.5, interpolation="linear")
Q6_KEYS = ["id4", "id5"]
Q6_OUTPUT = [*Q6_KEYS, "v3_median", "v3_std"]
Q9_KEYS = ["id2", "id4"]
Q9_OUTPUT = [*Q9_KEYS, "r2"]
MOMENTS = ["x", "y", "xx", "xy", "yy"]


def quantile_workers(mean_group_size):
    # Short lists spend most of their time crossing the Python/Arrow API.
    # Longer lists amortize that cost and benefit from parallel nth-element.
    if mean_group_size < 512:
        return 1
    return 2 if mean_group_size < 4096 else 8


def arrow_medians(lists, workers):
    # No grouped exact median in PyArrow 23. Its native quantile kernel uses
    # the contiguous per-group Arrow values directly. Batching the calls
    # avoids launching one Python task for every group.
    medians = np.empty(len(lists), dtype=np.float64)

    def reduce_range(task):
        base, values, offsets, start, end = task
        for group in range(start, end):
            lo, hi = int(offsets[group]), int(offsets[group + 1])
            q = QUANTILE.call([values.slice(lo, hi - lo)], options=LINEAR_MEDIAN)
            medians[base + group] = q[0].as_py()

    tasks = []
    base = 0
    for chunk in lists.chunks:
        offsets = chunk.offsets.to_numpy()
        batch = max(1, (len(chunk) + THREADS * 2 - 1) // (THREADS * 2))
        for start in range(0, len(chunk), batch):
            tasks.append((base, chunk.values, offsets, start, min(start + batch, len(chunk))))
        base += len(chunk)
    if workers is None:
        for task in tasks:
            reduce_range(task)
    else:
        list(workers.map(reduce_range, tasks))
    return pa.array(medians, from_pandas=True)


def q6_arrow_query(frame, workers):
    source = pa.Table.from_pandas(frame, preserve_index=False)
    grouped = source.group_by(Q6_KEYS).aggregate([("v3", "list"), ("v3", "stddev", pc.VarianceOptions(ddof=1))])
    return pa.table([grouped["id4"], grouped["id5"], arrow_medians(grouped["v3_list"], workers),
                     grouped["v3_stddev"]], names=Q6_OUTPUT).to_pandas()


def finish_q9(g):
    # The full fixture bound checked at startup guarantees that both products
    # and each centered difference fit int64. Cast only after subtraction to
    # preserve even an extremely small integer covariance numerator.
    n, sx, sy, sxx, sxy, syy = (pc.field(k) for k in ("n", *MOMENTS))
    cov = (n*sxy - sx*sy).cast(pa.float64())
    vx = (n*sxx - sx*sx).cast(pa.float64())
    vy = (n*syy - sy*sy).cast(pa.float64())
    # Acero arithmetic expressions normally use checked floating division.
    # A singleton or constant group has undefined correlation.
    denom = vx * vy
    safe = pc.if_else(denom > 0, denom, pc.scalar(pa.scalar(None, pa.float64())))
    proj = ac.ProjectNodeOptions([pc.field(k) for k in Q9_KEYS] + [(cov*cov) / safe], Q9_OUTPUT)
    return ac.Declaration("project", proj, inputs=[g]).to_table(use_threads=True).to_pandas()


def q9_arrow_query(frame):
    t = pa.Table.from_pandas(frame, preserve_index=False)
    t = pa.Table.from_batches(t.to_batches(max_chunksize=32768), schema=t.schema)
    x, y = pc.field("v1"), pc.field("v2")
    # Values are 1..5 and 1..15 in the generator; the validated int32
    # products feed widening int64 hash sums. All products stream in batches.
    products = [pc.multiply(x, x), pc.multiply(x, y), pc.multiply(y, y)]
    projection = ac.ProjectNodeOptions([pc.field(k) for k in Q9_KEYS] + [x, y, *products], Q9_KEYS + MOMENTS)
    aggregates = [([], "hash_count_all", None, "n"), *[(k, "hash_sum", None, k) for k in MOMENTS]]
    grouped = ac.Declaration.from_sequence([ac.Declaration("table_source", ac.TableSourceNodeOptions(t)),
              ac.Declaration("project", projection), ac.Declaration("aggregate", ac.AggregateNodeOptions(aggregates, keys=Q9_KEYS))])
    return finish_q9(grouped)
