# S1 CSR construction against metal-graph: Apple M4 Max

Measured 2026-10-22 with `bench/s1/csr_build.py`; source digest `011e7a7fa77418b2`, library `79d406cb630872ec`, oracle `6780ba1b803f2989` (metal-graph 08daf25ff2f99e2416effdaab2ffee63c7d54ce2; linked sources: committed). Medians of 20 warm runs after 3 warm-ups, metal-graph at metal-graph's default thread count (16 logical CPUs). Before timing, both routes' arrays equalled Graph::build's byte for byte.

| Graph | Edges | Directed | Stored | metal-graph build + IN ms | Composition CPU ms | GPU ms, cache on (busy) | GPU ms, cache off | metal-graph / GPU (cache on, off) | Peak GiB: metal-graph, CPU, GPU |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1M | yes | 1,048,576 | 10.0 + 3.1 | 12.9 (1.01x) | 4.0 (1.2) | 5.7 | 3.2x, 2.3x | 0.05, 0.03, 0.04 |
| uniform | 1M | no | 2,097,143 | 16.3 | 19.3 (0.84x) | 4.6 (1.7) | 7.4 | 3.6x, 2.2x | 0.06, 0.06, 0.06 |
| skewed | 1M | yes | 1,048,576 | 6.7 + 3.1 | 11.8 (0.83x) | 4.2 (1.4) | 6.1 | 2.3x, 1.6x | 0.05, 0.03, 0.04 |
| skewed | 1M | no | 2,097,147 | 14.4 | 17.9 (0.80x) | 5.3 (2.0) | 7.9 | 2.7x, 1.8x | 0.06, 0.06, 0.06 |
| uniform | 16M | yes | 16,777,216 | 363.6 + 159.4 | 365.8 (1.43x) | 35.3 (25.7) | 59.7 | 14.8x, 8.8x | 0.63, 0.48, 0.59 |
| uniform | 16M | no | 33,554,425 | 655.2 | 650.6 (1.01x) | 51.7 (41.0) | 93.1 | 12.7x, 7.0x | 0.93, 1.02, 1.03 |
| skewed | 16M | yes | 16,777,216 | 1028.3 + 161.4 | 251.9 (4.72x) | 37.9 (28.2) | 63.0 | 31.4x, 18.9x | 0.64, 0.48, 0.59 |
| skewed | 16M | no | 33,554,420 | 607.3 | 474.6 (1.28x) | 54.0 (43.1) | 95.0 | 11.2x, 6.4x | 0.93, 1.02, 1.03 |
| uniform | 64M | yes | 67,108,864 | 1603.5 + 766.8 | 2561.8 (0.93x) | 168.8 (140.5) | 270.1 | 14.0x, 8.8x | 2.53, 1.94, 2.38 |
| uniform | 64M | no | 134,217,720 | 2908.3 | 3664.9 (0.79x) | 260.3 (227.6) | 428.7 | 11.2x, 6.8x | 3.72, 4.09, 4.13 |
| skewed | 64M | yes | 67,108,864 | 4126.7 + 770.8 | 1688.8 (2.90x) | 163.9 (135.2) | 262.4 | 29.9x, 18.7x | 2.56, 1.94, 2.38 |
| skewed | 64M | no | 134,217,723 | 2762.3 | 2912.6 (0.95x) | 227.5 (195.3) | 397.2 | 12.1x, 7.0x | 3.72, 4.09, 4.13 |

## Steps at 64M edges (median ms)

| Graph | Directed | Route | checks | symmetrize | histogram | order | invert | gather | out csr | weight sums | edge ids | in csr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | yes | cpu | 17.0 | 0.0 | 85.7 | 60.4 | 23.8 | 194.9 | 1182.5 | 6.1 | 0.0 | 988.6 |
| uniform | yes | gpu | 17.1 | 0.0 | 9.7 | 1.2 | 1.3 | 12.5 | 59.9 | 6.1 | 0.0 | 61.1 |
| uniform | yes | gpu, cache off | 17.0 | 0.0 | 14.8 | 3.1 | 2.1 | 25.8 | 93.3 | 19.5 | 0.0 | 95.0 |
| uniform | no | cpu | 16.9 | 111.2 | 172.6 | 60.7 | 23.7 | 399.4 | 2405.4 | 9.3 | 464.9 | 0.0 |
| uniform | no | gpu | 17.0 | 17.6 | 17.6 | 1.2 | 1.3 | 25.1 | 135.4 | 9.6 | 34.0 | 0.0 |
| uniform | no | gpu, cache off | 17.0 | 62.6 | 19.2 | 2.9 | 2.0 | 47.7 | 199.9 | 34.4 | 42.8 | 0.0 |
| skewed | yes | cpu | 17.0 | 0.0 | 68.4 | 124.3 | 28.2 | 162.4 | 288.9 | 6.2 | 0.0 | 990.7 |
| skewed | yes | gpu | 17.0 | 0.0 | 11.6 | 2.4 | 1.1 | 11.5 | 52.1 | 6.2 | 0.0 | 61.7 |
| skewed | yes | gpu, cache off | 17.1 | 0.0 | 17.0 | 5.5 | 2.1 | 20.9 | 84.9 | 19.6 | 0.0 | 94.9 |
| skewed | no | cpu | 16.9 | 111.5 | 149.0 | 124.6 | 24.0 | 316.9 | 1746.5 | 9.5 | 412.0 | 0.0 |
| skewed | no | gpu | 17.1 | 17.7 | 16.8 | 2.2 | 1.3 | 19.2 | 113.7 | 9.7 | 29.5 | 0.0 |
| skewed | no | gpu, cache off | 17.0 | 62.3 | 18.6 | 4.7 | 2.2 | 40.6 | 178.6 | 34.5 | 38.2 | 0.0 |

## Notes

- Graphs: `uniform`: uniform endpoints over E/8 vertices; `skewed`: Zipf(1.2) sources over E/8 vertices (hubs), uniform targets.
- metal-graph runs Graph::build (and, for directed graphs, its lazy IN orientation) at metal-graph's default thread count (16 logical CPUs); the native CPU primitives are single-threaded. The CPU column's ratio is metal-graph over the composition, as in the GPU ratios: above 1x the composition is faster.
- Graph::build also derives the dangling list, degree-bin worklists and huge-row tiles from the CSR; the composition stops at the compared arrays and the out-weight-sum check.
- GPU, cache on: the library default; after the warm-ups every build reuses the previous build's released Metal storage. GPU, cache off: every buffer is allocated anew, as metal-graph's and the CPU-storage route's buffers are. Busy is the median per-build summed command-buffer time.
- Peaks: metal-graph's is the process phys_footprint peak above the footprint before its first build; the composition's is the accounted peak above its uploaded inputs, buffer cache off.
- The composition's host steps (V and E limits, the weight scan, the out-weight-sum check) are inside its timings; the steps table shows their share.
