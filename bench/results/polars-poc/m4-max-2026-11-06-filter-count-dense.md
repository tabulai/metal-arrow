# Filter and count on Apple M4 Max

Median end-to-end wall time in milliseconds for 15 calls per route after 2 warmups. The prebuilt Boolean mask has about 2% nulls and selects about 99% of non-null rows. Each of the four numeric payload columns has about 5% independently placed nulls.

All warmups and timed calls reuse the same Polars mask Series, including any cached metadata.

| Input rows | Rows kept | Polars filter + height | Polars mask.sum() | Metal filter + height | Adapter CPU count | Fused Metal count |
|---:|---:|---:|---:|---:|---:|---:|
| 4,194,304 | 4,069,251 | 3.458 | 0.083 | 3.596 | 0.057 | 0.339 |

Every route returns a scalar count from the same single-chunk mask. The two filter-and-height routes build a four-column DataFrame, read its height and release the temporary inside the timed call. Polars Boolean sum and the adapter count routes read only the mask. Adapter timings include fresh snapshots of each requested input. GPU timings extend through completion and scalar readback.

Input generation and validation are outside the timer. Routes run in shuffled order within each repetition in one warmed process. Every scalar is checked against the generated mask, and GPU dispatch is checked on every call. A separate preflight checks that the fused adapter imports just the Boolean mask and exports zero chunked results.

Polars 1.44.2 with 16 threads, PyArrow 20.0.0, Python 3.13.3, macOS 26.6.2. Raw timings, GPU counters, the random seed, source hashes and the loaded library hash accompany this report in JSON.
