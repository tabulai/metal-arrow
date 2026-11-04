# S1 CSR construction against metal-graph: Apple M1 Ultra

Measured 2026-11-03 with `bench/s1/csr_build.py`; source digest `1c9065a1f022907e`, library `a0bbbc29567aad73`, oracle `6875074b0bbb3618` (metal-graph 64a5ecf6688526a1e588a8b335bf4d6200e23a81; linked sources: committed). Medians of 20 warm runs after 3 warm-ups, metal-graph at metal-graph's default thread count (20 logical CPUs). Before timing, both routes' arrays equalled Graph::build's byte for byte.

| Graph | Edges | Directed | Stored | metal-graph build + IN ms | Composition CPU ms | GPU ms, cache on (busy) | GPU ms, cache off | metal-graph / GPU (cache on, off) | Peak GiB: metal-graph, CPU, GPU |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1M | yes | 1,048,576 | 16.6 + 4.5 | 18.5 (1.14x) | 7.3 (1.5) | 11.8 | 2.9x, 1.8x | 0.06, 0.03, 0.04 |
| uniform | 1M | no | 2,097,143 | 27.1 | 30.8 (0.88x) | 7.9 (1.8) | 15.1 | 3.4x, 1.8x | 0.07, 0.06, 0.06 |
| skewed | 1M | yes | 1,048,576 | 12.0 + 4.5 | 17.5 (0.94x) | 7.6 (1.9) | 12.3 | 2.2x, 1.3x | 0.06, 0.03, 0.04 |
| skewed | 1M | no | 2,097,147 | 23.8 | 27.9 (0.85x) | 9.1 (2.3) | 15.5 | 2.6x, 1.5x | 0.07, 0.06, 0.06 |
| uniform | 16M | yes | 16,777,216 | 633.5 + 265.3 | 646.6 (1.39x) | 135.4 (116.3) | 190.1 | 6.6x, 4.7x | 0.63, 0.48, 0.59 |
| uniform | 16M | no | 33,554,425 | 1047.3 | 1056.5 (0.99x) | 200.9 (180.0) | 287.9 | 5.2x, 3.6x | 0.96, 1.02, 1.03 |
| skewed | 16M | yes | 16,777,216 | 1864.1 + 262.5 | 482.1 (4.41x) | 106.2 (87.8) | 158.1 | 20.0x, 13.4x | 0.64, 0.48, 0.59 |
| skewed | 16M | no | 33,554,420 | 1060.9 | 901.6 (1.18x) | 151.1 (130.3) | 237.9 | 7.0x, 4.5x | 0.96, 1.02, 1.03 |
| uniform | 64M | yes | 67,108,864 | 2814.5 + 1227.2 | 3785.8 (1.07x) | 862.8 (811.8) | 1059.3 | 4.7x, 3.8x | 2.53, 1.94, 2.38 |
| uniform | 64M | no | 134,217,720 | 4859.7 | 5691.6 (0.85x) | 1000.2 (943.0) | 1376.9 | 4.9x, 3.5x | 3.85, 4.09, 4.13 |
| skewed | 64M | yes | 67,108,864 | 7554.1 + 1221.0 | 2727.7 (3.22x) | 628.1 (578.4) | 827.4 | 14.0x, 10.6x | 2.56, 1.94, 2.38 |
| skewed | 64M | no | 134,217,723 | 4911.3 | 4821.4 (1.02x) | 666.7 (611.1) | 1025.4 | 7.4x, 4.8x | 3.85, 4.09, 4.13 |

## Steps at 64M edges (median ms)

| Graph | Directed | Route | checks | symmetrize | histogram | order | invert | gather | out csr | weight sums | edge ids | in csr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | yes | cpu | 29.2 | 0.0 | 166.4 | 111.2 | 41.9 | 419.0 | 1678.8 | 9.7 | 0.0 | 1328.6 |
| uniform | yes | gpu | 28.9 | 0.0 | 8.1 | 1.1 | 1.1 | 13.4 | 373.4 | 9.8 | 0.0 | 425.4 |
| uniform | yes | gpu, cache off | 29.1 | 0.0 | 19.0 | 4.4 | 3.2 | 34.4 | 445.8 | 28.4 | 0.0 | 494.7 |
| uniform | no | cpu | 29.0 | 163.7 | 330.9 | 111.5 | 41.9 | 833.4 | 3455.0 | 14.7 | 711.7 | 0.0 |
| uniform | no | gpu | 29.0 | 7.8 | 14.6 | 1.2 | 1.2 | 26.3 | 755.8 | 14.7 | 149.1 | 0.0 |
| uniform | no | gpu, cache off | 29.1 | 118.3 | 19.1 | 4.2 | 3.0 | 66.6 | 911.7 | 49.8 | 169.6 | 0.0 |
| skewed | yes | cpu | 29.3 | 0.0 | 131.3 | 235.0 | 49.6 | 363.3 | 588.8 | 9.7 | 0.0 | 1319.9 |
| skewed | yes | gpu | 29.1 | 0.0 | 21.8 | 2.0 | 1.4 | 9.5 | 129.8 | 9.6 | 0.0 | 424.4 |
| skewed | yes | gpu, cache off | 28.9 | 0.0 | 30.6 | 7.9 | 3.6 | 29.3 | 203.1 | 28.4 | 0.0 | 494.3 |
| skewed | no | cpu | 28.9 | 164.3 | 316.7 | 234.4 | 42.2 | 777.0 | 2606.7 | 14.7 | 634.9 | 0.0 |
| skewed | no | gpu | 28.9 | 7.8 | 25.0 | 1.9 | 1.2 | 17.8 | 472.8 | 14.5 | 96.4 | 0.0 |
| skewed | no | gpu, cache off | 28.8 | 105.7 | 27.8 | 7.5 | 3.3 | 58.5 | 625.7 | 50.0 | 116.3 | 0.0 |

## Notes

- Graphs: `uniform`: uniform endpoints over E/8 vertices; `skewed`: Zipf(1.2) sources over E/8 vertices (hubs), uniform targets.
- metal-graph runs Graph::build (and, for directed graphs, its lazy IN orientation) at metal-graph's default thread count (20 logical CPUs); the native CPU primitives are single-threaded. The CPU column's ratio is metal-graph over the composition, as in the GPU ratios: above 1x the composition is faster.
- Graph::build also derives the dangling list, degree-bin worklists and huge-row tiles from the CSR; the composition stops at the compared arrays and the out-weight-sum check.
- GPU, cache on: the library default; after the warm-ups every build reuses the previous build's released Metal storage. GPU, cache off: every buffer is allocated anew, as metal-graph's and the CPU-storage route's buffers are. Busy is the median per-build summed command-buffer time.
- Peaks: metal-graph's is the process phys_footprint peak above the footprint before its first build; the composition's is the accounted peak above its uploaded inputs, buffer cache off.
- The composition's host steps (V and E limits, the weight scan, the out-weight-sum check) are inside its timings; the steps table shows their share.
