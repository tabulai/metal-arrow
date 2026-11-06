# Small predicate counts on M4 Max and M1 Ultra

At 16,777,216 rows, all three measured batch sizes in the optimized range
finished faster than merged main on both Macs. The table shows median
end-to-end time in milliseconds. Each call starts with an eager IPC-backed
Int64 frame, prepares a zero-copy key, evaluates the predicates, returns the
counts and releases the key. The last column is a single query on the same
Polars frame in the candidate runs.

| Mac | Predicates | Main (ms) | Experiment (ms) | Time reduction | Polars (ms) |
|---|---:|---:|---:|---:|---:|
| M4 Max | 2 | 3.133 | 2.728 | 12.9% | 2.261 |
| M4 Max | 4 | 3.191 | 3.036 | 4.9% | 2.205 |
| M4 Max | 8 | 3.109 | 2.807 | 9.7% | 2.365 |
| M1 Ultra | 2 | 6.677 | 5.637 | 15.6% | 4.089 |
| M1 Ultra | 4 | 6.639 | 5.644 | 15.0% | 5.140 |
| M1 Ultra | 8 | 6.777 | 5.585 | 17.6% | 5.714 |

## Controls and variability

On the M1, device time at one and nine predicates stayed within 0.2% across
revisions at 16,777,216 rows. At eight predicates it fell from 1.315 to
0.319 ms. Background CPU work on that Mac limits the interpretation of small
differences in end-to-end time.

On the M4, the same mixed workload showed higher end-to-end times for the
one- and nine-predicate controls, from 2.567 to 3.221 ms and 2.980 to 4.259 ms.
Repeating just those two counts gave 2.694 to 2.731 ms and 2.886 to 2.921 ms.
Neither count uses the new small-batch kernel. The two builds have identical
optimized Metal IR instructions for both Int64 control kernels and their helpers.
The M4 eight-predicate result at 1,048,576 rows was 0.365 ms on main and
0.375 ms on the branch. The baseline from the earlier 2–8 sweep and the
paired baseline also contain byte-identical embedded Metal libraries. Timing
varied across workload mixes even with the same compiled kernels. These runs
did not measure the cause of that variability.

## Reproduction

Each Mac ran clean Metal builds of main (`93eaff1`) and the experiment
(`4f6694c`). The eight process blocks used main, experiment, experiment,
main, experiment, main, main, experiment. Each process used the same seed
and shuffled route and batch order. The medians pool 28 samples per revision
and case. The driver verified every result against PyArrow, the expected
import byte counts, and exactly one GPU dispatch per Metal batch.

```sh
PYTHONPATH=python MA_LIBRARY="$PWD/.build/s1/libmetalarrow.dylib" python3 -m bench.polars_poc.zero_copy_count_where \
  --rows 1M,4M,16M --predicates 1,2,4,8,9 --seed 20261106 --repeat 7 --warmup 2
```

For the M4 control-only run, use `--rows 16M --predicates 1,9` and
`--repeat 15 --warmup 4` with the same seed and block order. Both Macs ran Polars 1.44.2.
The M4 used macOS 26.6.2, Python 3.13.3, PyArrow 20.0.0 and 16 Polars threads.
The M1 used macOS 26.5.1, Python 3.14.2, PyArrow 23.0.0 and 20 Polars threads.
The CSV includes each recorded repetition, with end-to-end and preparation
times in milliseconds and device time in nanoseconds. [Timing samples](2026-11-06-small-count-paired.csv)
