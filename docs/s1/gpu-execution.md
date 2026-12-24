# S1 GPU execution: Metal runtime and first forced-GPU routes

The seventh S1 increment runs the first kernels on the GPU. A Metal compute
runtime joins the native core, and the four raw primitives in
[`ma_runtime.h`](../../include/ma_runtime.h) gain forced-GPU routes: fixed-width
take, checked uint64 exclusive scan, stable key/value radix sort and permutation
inversion. Each route is checked against the native CPU route, which remains
the oracle. AUTO still selects the CPU. Column, chunk and table operations
remained CPU-only in this increment; the [GPU column routes](gpu-columns.md)
came later. The decision record is [ADR 0003](../adr/0003-synchronous-gpu-routes.md).

## Runtime

Kernels live in `src/kernels/*.metal`. They are compiled at build time with
`-std=metal3.1 -fno-fast-math -ffp-contract=off` (the Metal compiler defaults
to fast math), linked into one metallib and embedded in `libmetalarrow`
(`cmake/EmbedMetallib.cmake`). `src/kernels/ma_kernels.h` is the single
host/kernel contract: parameter structs with fixed-width fields, binding tables,
threadgroup geometry and error flags. The host checks struct sizes with static
assertions. Buffers bind at their resource start, and element and bit offsets
travel in the parameters, so binding offsets never need Metal alignment.

`src/runtime/metal_compute.cpp` loads the library on the first GPU route; CPU
execution never touches it. Pipelines are cached by name and refused with
`MA_ENOTSUP` unless the device runs 32-lane SIMD groups with 256-thread
threadgroups, which ballot ranking and every threadgroup layout assume. A
`Batch` is one command buffer with one serial compute encoder. Dispatches run in
order and see earlier writes, all buffers are hazard-tracked, and the host
reads results only after `commit_and_wait`. A failed command buffer becomes
`MA_EBACKEND`. The fork guard runs before any lazy runtime state is touched,
so a child process gets `MA_ESTATE` rather than inherited Metal objects.

The decoders of Parquet pages leave these rules to run several batches at once.
Their encoders are concurrent, with a `barrier()` between dispatches that depend
on each other. Their batches write separate pages of one buffer through a
`Residency`, which Metal does not track, and a `Fence` orders later batches that
read these pages. The host waits for each `OverlappedBatch` before it reads
the results.

`ma_context_execution_info` reports monotonic per-context counters: completed
GPU operations, command buffers, dispatches and summed GPU time from command
buffer timestamps. Tests and benchmarks use them to assert which route ran.
Command buffers, dispatches and time include work whose checks later failed.

## Route contract

`MA_EXECUTION_GPU` forces the Metal route and never falls back to the CPU. The
route needs a Metal-storage context, element-aligned value offsets (slice offset
plus view offset, in elements of the view's width) and fewer than 2^32 rows.
Otherwise it returns `MA_ENOTSUP`, after the structural validation it shares
with the CPU route and before any allocation. CPU-only builds return
`MA_ENOTSUP` for every forced-GPU call.

Results, statuses and diagnostic messages equal the CPU route's. Data checks
run on the GPU first. The host reads their flags, then reserves and fills the
outputs in a second command buffer, so invalid input is rejected before outputs
exist, as on the CPU. Empty inputs return empty results without submitting
work.

| Route | First command buffer | Second command buffer |
|---|---|---|
| take | index range check and per-threadgroup null counts | gather by width (1-16 bytes); validity words when any row is null |
| exclusive scan | tile sums and tile-sum scan with carry counts | rescan of each tile from its offset |
| sort pairs | key-bit check and every digit's histogram | per needed digit: tile histogram, offset scan, ranked scatter |
| invert permutation | range check and repeat bitmap (plus a prefix recheck when both errors occur) | scatter `out[p[i]] = i` |

**Scan.** Hierarchical, with no cross-threadgroup waiting: reduce tiles, scan the
tile sums in one threadgroup, then rescan each tile. Each 64-bit partial carries
a count of wraparounds, so overflow is exact: a total of 2^64 that wraps to zero
is still rejected, and if the total fits every prefix fits. MSL has no 64-bit
SIMD scans or shuffles, so values move as two 32-bit halves.

**Take.** Null index payloads are never dereferenced. Gather writes exact payload
bits and zeroes null slots. Validity uses destination-word ownership: each thread
builds one 32-bit output word, and bits past the last row stay zero inside the
allocation's padding.

**Sort.** A stable LSD radix sort over 8-bit digits. One pass over the keys checks
`key_bits` and counts every digit. A digit shared by every key is skipped, as on
the CPU. Each remaining digit counts its tiles (4096 keys each), scans the
digit-major tile counts into offsets with the scan kernels, then scatters. The
scatter ranks keys among equal digits in input order: SIMD ballots rank lanes
within a 32-lane group, and threadgroup counters carry the rank across groups
and rounds. Equal keys keep their order. Passes alternate between the output
and one scratch copy, so the last pass writes the output. Without values, the
first pass writes source positions directly.

**Inversion.** Atomic OR into a seen bitmap finds repeats. Atomic minimum records
the first out-of-range row. When both errors occur, a recheck of only the rows
before that first out-of-range entry decides whether a repeat comes first. This
matches the message of the CPU's sequential scan.

## Accounting

GPU scratch is Metal storage charged to the context while the call runs. Each
allocation is page-rounded:

| Route | Scratch |
|---|---|
| take | flag word; one null count per 256 rows during the check |
| exclusive scan | flag word; one sum per 1024 inputs |
| sort pairs | flag word and digit histogram; 256 offsets per 4096 keys; one copy of keys and values when two or more digit passes run |
| invert permutation | two flag words; one seen bit per entry |

A budget that admits the CPU route can therefore reject the GPU route with
`MA_EOOM`, before any GPU work; the tests check this. Outputs keep the storage
contract: page-rounded capacity, zero-filled padding, released independently of
the context. Since the [buffer cache](buffer-cache.md), released scratch and
outputs return to the context's cache and later calls of the same shape reuse
them. Outputs and fully overwritten scratch skip the zero fill.

## Tests

`tests/native/gpu_test.cpp` runs each case on the CPU route and then forced on
the GPU. It requires identical status, message and output bytes, one completed
GPU operation, unchanged CPU counters and no leaked storage or reservations.
Cases cover:

- **Scan:** sizes across SIMD, tile and tile-sum-round boundaries, up to 1M+3, and
  overflow inside a thread, across lanes, across tiles and across rounds,
  including totals that wrap to zero.
- **Take:** every width with nulls on either side, bit offsets, slices and garbage
  null-index payloads.
- **Sort:** every key/value width combination over patterns that skip digits or
  take one, two or three passes, and a 4.2M-key sort spanning several tile-sum
  rounds. Key-bit violations are checked inside and beyond the histogram stride.
- **Inversion:** every error-order case.
- **Rejections:** unaligned offsets, CPU storage, AUTO, scratch admission and
  concurrent first use from eight threads.
- **Lifetime and fork:** outputs outliving their context, and fork children.

ctest runs the same binary a second time under `MTL_DEBUG_LAYER=1` and
`MTL_SHADER_VALIDATION=1`. Shader validation only logs an invalid access, and
the command buffer still completes. The test therefore sends reports to stderr
and fails on any report. A seeded out-of-bounds store passed every other check
until this gate was added.

`tests/s1/test_native_gpu.py` compares forced-GPU output with NumPy and PyArrow:
`cumsum`, `pc.take` (float NaN payloads compared bitwise), stable `argsort`
with ties and moved payloads, and scattered inverses. Every call is also
compared with the CPU route. Against a CPU-only core it asserts the
`MA_ENOTSUP` refusals and skips only the differential tests.

Local results on 2026-10-21, Apple M4 Max (40-core GPU), macOS 26.6.2, Apple
clang 21, Metal compiler 32023.883:

| Configuration | Result |
|---|---|
| Metal-enabled native | 22/22 ctest; the GPU binary passed 1162 differential comparisons, plainly and under validation |
| Metal-enabled ASan/UBSan native | 22/22 ctest |
| CPU-only native | 14/14 ctest |
| CPU ASan/UBSan native | 14/14 ctest |
| S1 Python, CPU storage | 78 tests against the Metal-enabled library, including 6 GPU tests; 78 against the CPU-only library, 5 GPU tests skipped |
| S1 Arrow + encode + selection + sort + table Python, Metal storage | 67 tests |
| S0 regressions | 89 tests |

There were 32 seeded mutations of the kernels, routes and runtime, each rebuilt
from scratch, including the metallib. The plain native run caught 30, the
validated run 31 and the Python suite 26. The mutations covered overflow carries,
SIMD scan lanes, tile and round carries, range checks, null handling, bit
offsets, validity tails, ballot ranking, digit skipping, ping-pong parity,
histogram striding, error order, missing waits, storage admission, AUTO
routing, counters and slice offsets.

Only the validated run caught the out-of-bounds store. One mutant survived:
removing the runtime's own fork guard. It is equivalent today, because every
route allocates Metal storage, whose guard raises the same `MA_ESTATE` before
any Metal object is touched. The runtime guard remains as defence against a
fork during runtime initialization, which no test exercises.

## Measurements

`bench/s1/gpu_primitives.py` records the [local M4 Max measurements](../../bench/results/s1-gpu/m4/gpu-primitives.md);
the JSON companion has every sample, output digests and source and library
hashes. Each case first checks that the GPU route and both native CPU routes
return identical bytes. The report then gives medians of 20 warm calls after
three warm-ups. Medians at 64M rows, in milliseconds:

| Primitive | GPU wall | GPU busy | Native CPU | NumPy | PyArrow |
|---|---|---|---|---|---|
| checked exclusive scan, uint64 | 35.0 | 6.4 | 169.6 | 98.6 (unchecked) | 155.7 |
| take int64 | 47.4 | 19.0 | 656.8 | 560.9 | 254.9 |
| take int64, 10% nulls on each side | 52.3 | 22.7 | 923.9 | n/a | 570.4 |
| sort positions, 32-bit keys | 117.2 | 39.3 | 1070.0 | 26141.7 | 6956.7 |
| sort positions, 64-bit keys | 198.4 | 100.8 | 1938.3 | 32860.0 | 7262.6 |
| invert permutation, uint64 | 50.2 | 21.3 | 344.5 | 280.6 | 355.9 (int64) |

"Native CPU" is the CPU route on the same Metal-storage inputs. On CPU storage
it is 1-12% faster.

**Against the native CPU.** Forced GPU is 4.8-20x faster than the single-threaded
native CPU routes at 16M and 64M rows, and 2.4-10x faster at 1M.

**Against NumPy and PyArrow.** Against the faster of the two, forced GPU is
2.7-12x faster at 16M and 64M rows, except for sorting. NumPy and PyArrow sort
these keys by comparison, so the 31-59x sort ratios measure the algorithm, not
the device. At 1M rows, PyArrow's take (0.82 ms) beats the GPU route (1.32 ms).

**Host time.** Wall time is 2-6.5x the GPU busy time. Allocating and
zero-filling new Metal storage runs at 29 GB/s (37 ms per GiB), against 270
GB/s for reused CPU heap memory. Host time per call, wall minus busy, grows by
48-58 ms per GiB of new output and scratch, so fresh allocation accounts for
most of it. The remainder is consistent with making new pages GPU-resident;
that was not measured separately.

**Cold and idle calls.** The first GPU call in a process costs 4-5 ms more than
the second (library load and pipeline creation). After 3.5 s of idle, a
16M-row call takes 7-31 ms longer than its warm median.

**CPU take.** PyArrow's take is 2.5-2.9x faster than the native CPU take at 16M
and 64M rows. That native CPU route is the first CPU-side candidate for
optimization before any routing threshold is set.

These are single-host, single-run measurements against single-threaded native
CPU routes, NumPy 2.5.2 and PyArrow 20.0.0. Polars, the plan's binding CPU
baseline, was not installed and is not measured, and there is no M1 Ultra run.
They are routing inputs: AUTO stays on the CPU, and no release or application
speedup is claimed.

## Limits and next steps

- AUTO needs versioned routing constants. They require a measured Polars
  baseline, the M1 Ultra reference host and decisions on parallel CPU routes.
  Until then forced GPU is opt-in.
- Allocation reuse, which the host time above called for, is now the
  [buffer cache](buffer-cache.md).
- Column, chunk and table selection, sorting and inversion now have
  [GPU column routes](gpu-columns.md). Variable-width and list layouts,
  factorization, encoding and the remaining primitive inventory still need
  their own GPU routes and differential tests.
- Batches are synchronous and per call. Asynchronous submission, command
  retention across operations and cross-library queue coordination are
  later S1 work.
- The raw entry points keep their first-slice `ma_cpu_` names although they now
  route to the GPU; renaming waits for the runtime ABI review.
