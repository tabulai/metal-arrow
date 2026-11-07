# Join adapter diagnostics

These files document adapter selection before the final ten-case suite. The five completed 10M receipts used commit 13158a694779f48048bbac8b761e7b818bdef59b. PyArrow joined the original dictionary-bearing Arrow tables and used verified dictionary-to-pandas conversion; DuckDB already used aligned categorical-code pandas frames. Each case has one warm-up and six timed calls per engine, and all 105 full-output checks passed. The final comparison is reported separately at commit 95b3e7e295495b6b8c1e7d3549ca9a31d1ea4682. [Final suite](../README.md)

| Earlier case | PyArrow dictionary-route median, ms | Complete receipt |
|---|---:|---|
| J1 at 10M | 518.15 | [samples](j1-10m.json) |
| J2 at 10M | 506.04 | [samples](j2-10m.json) |
| J3 at 10M | 431.10 | [samples](j3-10m.json) |
| J4 at 10M | 417.72 | [samples](j4-10m.json) |
| J5 at 10M | 7,435.19 | [samples](j5-10m.json) |

A separate synthetic J5-shaped probe used one million rows on each side and returned 900,000 rows with all 13 payload columns. Each route received one warm-up and three interleaved timed calls. The dictionary-route median was 333.21 ms and the numeric category-code route median was 35.63 ms. Every output passed the independent Polars membership and full-payload checks. This probe records adapter source hashes matching the files committed in 95b3e7e, PyArrow 23.0.0 and 20 compute threads. [Small adapter probe](arrow-j5-1m-probe.json)

The final peer adapters both create category-code pandas views and perform exact label alignment inside the timer. PyArrow then performs Table.from_pandas, Table.join, numeric .to_pandas(), and source-category reconstruction. DuckDB registers both numeric frames on each call, executes the complete SQL projection, exports .df(), and reconstructs the categories. These records explain the representation chosen for the final complete run. [Frozen adapters](../../../h2o_join_materialize.py) · [Harness routes](../../../h2o_join_pandas.py)

The five archived receipts preserve their original file, source and library hashes. They form an earlier-adapter diagnostic series. The synthetic probe has its own one-million-row input scope and source hashes. Published primary medians come from the replacement suite's ten completed receipts.
