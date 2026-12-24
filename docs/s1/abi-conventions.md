# S1 C ABI conventions for new entry points

Every C entry point added from stage X0 on follows these rules: predicates and
filter options, group reductions, joins, slices, arithmetic and the rest of the
relational-operations plan. Existing entry points keep their behaviour. Where it
differs from these rules they are listed under [legacy structs](#legacy-structs).
Kernel-side rules are in [kernel conventions](kernel-conventions.md), and the
lane that may change each header is in [ownership](ownership.md).

Line references are to commit abbea92, the base of stage X0.

## Function shape

```c
ma_status ma_{column|chunked|table}_<op>(ma_context*, inputs...,
                                         const ma_<op>_options*, ma_execution,
                                         outputs...);
```

- The context comes first, then the inputs in a fixed order, then the options
  struct, then the execution mode, then the output pointers.
  `ma_column_factorize` (`include/ma_arrow.h:289-290`), `ma_cpu_coo_to_csr`
  (`include/ma_runtime.h:283-286`) and `ma_cpu_segment_reduce`
  (`include/ma_runtime.h:330-333`) already have this shape. Raw buffer
  primitives keep the `ma_cpu_` prefix until the runtime ABI review renames
  them ([GPU execution](gpu-execution.md)).
- Enumerated choices go in the options struct, not in scalar parameters. The
  scalar `order`, `null_placement` and `null_selection` parameters of existing
  entry points stay as they are.
- NULL options count as a short struct (`MA_EINVAL`), as they do for
  `ma_coo_to_csr_options` and `ma_segment_reduce_options`
  (`src/cpu/construction.cpp:264-265`, `:426-427`), unless the header documents
  defaults for NULL, as for `ma_factorize_options` (`include/ma_arrow.h:282`) and
  `ma_arrow_import_options` (`include/ma_arrow.h:27`).
- Every input handle belongs to the context. Another context's input is
  `MA_EINVAL` (`src/column/column.cpp:403`; `include/ma_runtime.h:162-164`).

## Options structs

```c
typedef struct ma_<op>_options {
    uint32_t struct_size;  /* sizeof(ma_<op>_options), set by the caller */
    uint32_t abi_version;  /* version of this struct */
    uint32_t <choice>;     /* one uint32_t per enumerated choice */
    uint32_t flags;        /* defined bits only */
    uint32_t reserved0;    /* zero */
    uint64_t <field>;      /* counts, limits and other 8-byte fields */
    uint64_t reserved[2];  /* zero */
} ma_<op>_options;
```

- Fixed-width fields only. The 4-byte fields before the first 8-byte field are
  an even number, with one more reserved `uint32_t` when needed, so the struct
  has no implicit padding. A zero check cannot see padding bytes.
- Enumerations are C enums declared next to the struct and stored as
  `uint32_t`. Enumerations several families share will live in
  `include/ma_policy.h`: `ma_sum_mode` {TREE64, PANDAS_GROUPBY,
  ARROW_PAIRWISE16, which the GPU refuses with `MA_ENOTSUP`},
  `ma_overflow_mode` {CHECKED, WRAP}, `ma_nan_result` {KEEP, TO_NULL},
  `ma_minmax_mode` {POSITIONAL, ARROW}, `ma_null_keys` {MATCH, NEVER} and
  `ma_output_chunking` {VALUES, SINGLE, ALIGNED_NONEMPTY}.
- The predicate prototype uses `include/ma/detail/options.hpp` for the common
  size, version, flags and reserved-word checks. Its six integer comparisons
  are defined in `include/ma_policy.h`.
- `abi_version` is the struct's version. A library accepts every version it
  implements. A caller that uses an enum value, flag or field added in version N
  sets `abi_version` to N, so an older library refuses the request at the
  version check with `MA_ENOTSUP` instead of misreading it. New fields use the
  reserved words first. The first planned bump is S-A1's extension of
  `ma_segment_reduce_options` with new operations and 8- and 16-bit value types,
  which relies on the existing version check (`src/cpu/construction.cpp:428`).
  `ma_group_aggregate_options` keeps its 48-byte layout and supports
  `abi_version = 1` (exact FP; `flags` subset of `MA_GROUP_DROP_NULL_KEYS`) and
  `abi_version = 2` ([ADR 0023](../adr/0023-opt-in-relaxed-fp.md), adding
  `MA_GROUP_RELAXED_FP = 1u << 2` and `MA_GROUP_UNORDERED_FP = 1u << 3`);
  passing `v2` flags under `abi_version = 1` returns `MA_ENOTSUP`.
- Three X0 tests hold the public ABI in place. `abi_layout`
  (`tests/native/abi_layout.c`, C11) pins every public struct's size, alignment
  and field offsets and types, every enumerator and the ABI version macros at
  compile time. `abi_conformance` (`tests/native/abi_conformance_test.cpp`)
  pins the status each options and info struct returns today for a short size,
  an unknown version, unknown flags, nonzero reserved fields and out-of-range
  enum values, through every entry point that reads it, in CPU, AUTO and GPU
  modes; its header holds the status table and `--table` prints every probe.
  `tests/s1/test_abi_coverage.py` checks that `python/metal_arrow/_ffi.py` binds
  every export with its prototype's types and mirrors every struct's layout.
  Changing a pinned status or layout is an ABI change.

## Status rules

| Defect | Status | Existing precedent |
|---|---|---|
| NULL without documented defaults, or `struct_size` below the struct's size | `MA_EINVAL` | `src/cpu/construction.cpp:426-427` |
| unknown `abi_version` | `MA_ENOTSUP` | `src/cpu/construction.cpp:428-430` |
| undefined bit in `flags` | `MA_ENOTSUP` | same lines |
| nonzero reserved field | `MA_ENOTSUP` | same lines |
| unknown enum value | `MA_ENOTSUP` | new; the legacy structs below return `MA_EINVAL` |
| known values in an invalid combination | `MA_EINVAL` | SENTINEL nulls for dictionary encoding (`src/column/encode.cpp:37-38`) |

`MA_ENOTSUP` for everything a newer header could define lets a caller probe:
`MA_ENOTSUP` says this library does not know the request, `MA_EINVAL` says the
request is wrong under any version. Three structs already follow the version,
flag and reserved-field rules: `ma_coo_to_csr_options`
(`src/cpu/construction.cpp:263-273`), `ma_fixed_width_view`
(`src/cpu/primitives.cpp:11-19`, pinned by `tests/native/cpu_test.cpp:241-246`)
and the S0 descriptor `ma_buffer_view` (`tests/native/contract_test.cpp:32-37`).

## Legacy structs

These structs return `MA_EINVAL` where the rules above say `MA_ENOTSUP`. They
keep that behaviour. `abi_conformance` pins each case below, including those no
older test pinned.

**`ma_context_options`** (`include/ma_runtime.h:29-37`). `ma_context_create`
returns `MA_EINVAL` for a NULL argument, a short struct, an `abi_version` other
than 1, undefined `flags` bits, a nonzero `reserved` word, an unknown
`storage_kind`, a zero `memory_limit_bytes` and an `external_reservation_bytes`
above the limit (`src/runtime/storage.cpp:494-501`). No context exists yet, so
there is no message. The undefined-flag case is pinned by
`tests/native/buffer_cache_test.cpp:125-126`. No test pins the version,
reserved-word or storage-kind cases.

**`ma_arrow_import_options`** (`include/ma_arrow.h:16-27`). NULL means AUTO, at
most 1,048,576 chunks and at most `INT64_MAX` rows. A short struct, another
version, nonzero `flags` or `reserved` and a negative `max_rows` return
`MA_EINVAL` "invalid Arrow import options"; an unknown `copy_policy` returns
`MA_EINVAL` "invalid Arrow copy policy" (`src/column/column.cpp:376-386`).
`MA_COPY_NEVER` returns `MA_ENOTSUP` when any byte would be copied
(`src/column/column.cpp:393-396`), and an input above `max_rows` or
`max_chunks` returns `MA_EOOM` (`src/column/column.cpp:390`,
`src/column/chunked.cpp:137-143`). Tests pin the `MA_COPY_NEVER` and `max_rows`
statuses (`tests/native/arrow_column_test.cpp:369-374`); no test pins the
version, flag or reserved-word cases. The adoption flag RW2 adds,
`MA_ARROW_IMPORT_ADOPT_HOST`, therefore fails closed on older libraries with
`MA_EINVAL`, not `MA_ENOTSUP`.

**`ma_factorize_options`** (`include/ma_arrow.h:273-282`), shared by
factorization and dictionary encoding. NULL means FIRST order, MASK nulls and
BITWISE float equivalence. A short struct, another version and nonzero `flags`
or `reserved` return `MA_EINVAL` "invalid factorize options". An out-of-range
`order`, `null_policy` or `float_equivalence` returns `MA_EINVAL` with its own
message, and SENTINEL nulls for dictionary encoding return `MA_EINVAL`
(`src/column/encode.cpp:20-40`). `tests/native/encode_test.cpp:367-378` pins the
enum, flag, reserved-word and short-struct cases, and lines 384-385 the
SENTINEL case.

**`ma_segment_reduce_options`: `op` and `value_type`**
(`include/ma_runtime.h:301-310`). The version, flag and reserved checks already
return `MA_ENOTSUP` (`src/cpu/construction.cpp:428-430`, pinned by
`tests/s1/test_native_construction.py:871-874`). An `op` above `MA_SEGMENT_MAX`
returns `MA_EINVAL` "invalid segment operation", and an unknown `value_type`
returns `MA_EINVAL` "invalid segment value type"
(`src/cpu/construction.cpp:431-432`). The `op = 3` and `value_type = 7` probes
at `tests/s1/test_native_construction.py:864-865` pin both. When S-A1 adds
operations and value types, it bumps the struct's version, keeps `MA_EINVAL` for
out-of-range values and moves those probes to the next free codes.

Other existing checks also return `MA_EINVAL` and stay as they are. They are
not options structs:

- a nonzero `ma_sort_key.reserved` (`src/column/sort.cpp:148`);
- caller-initialized info structs with a short size or another version:
  `ma_memory_info` and `ma_execution_info` (`src/runtime/storage.cpp:518-519`,
  `540-541`; the execution info case is pinned by
  `tests/native/gpu_test.cpp:688-693`), `ma_column_info`
  (`src/column/column.cpp:463`), `ma_chunked_info`
  (`src/column/chunked.cpp:182`) and `ma_table_info`
  (`src/column/table.cpp:145`). X2's info v2 makes the memory and execution
  info size-negotiated;
- unknown scalar enum arguments: the execution mode
  (`include/ma/detail/cpu.hpp:30-41`), sort order and null placement
  (`src/column/sort.cpp:17-21`) and null selection
  (`src/column/selection.cpp:947-949`);
- take indices of an unsupported byte width (`ma_cpu_take`): `MA_EINVAL`
  "take indices require signed int64 storage" (`src/cpu/primitives.cpp:17`),
  because that check precedes the width check, where every other
  `ma_fixed_width_view` argument returns `MA_ENOTSUP`.

## Check order

Every entry point checks in one order on every route, so the CPU route and the
forced-GPU route fail the same way. The order extends the one ADR 0006 set for
the construction primitives ([ADR 0006](../adr/0006-segments-and-csr-construction.md),
[construction](construction.md#check-order)):

| Step | Check | Status | ADR 0006 step |
|---|---|---|---|
| 1 | output pointer | `MA_EINVAL` | 1 |
| 2 | execution mode | `MA_EINVAL` | 2 |
| 3 | inputs in argument order: structure, context, validity, width, then that input's scalar arguments | the input's own statuses | 3 |
| 4 | options struct | as in [status rules](#status-rules) | 4 |
| 5 | admissibility: a type, layout or option value the operation supports on no route | `MA_ENOTSUP` | part of 4 |
| 6 | data-independent sizes and widths | `MA_EOVERFLOW` | 5 |
| 7 | GPU capability, forced GPU only: Metal storage, fewer than 2^32 rows, element-aligned offsets, a layout with a GPU route | `MA_ENOTSUP` | 6 |
| 8 | data checks in sequential-scan order, one first-failure word per kind on the GPU | `MA_EINVAL`, or `MA_EOVERFLOW` for a per-row overflow kind | 7 |
| 9 | data-dependent limits | `MA_EOVERFLOW` | 8 |
| 9b | data-dependent GPU capability, forced GPU only, for example 2^32 or more output rows | `MA_ENOTSUP` | new |
| 10 | reservation | `MA_EOOM` | 9 |

- Step 5 names a check ADR 0006 made inside the options step: float MIN and MAX
  in `ma_cpu_segment_reduce` return `MA_ENOTSUP` there
  (`src/cpu/construction.cpp:435-436`).
- Step 7 precedes the data checks. On CPU storage an invalid index therefore
  meets `MA_ENOTSUP` first ([GPU column routes](gpu-columns.md)), and CPU-only
  builds refuse forced GPU only after the validation both routes share.
- Step 9b is new. After the data limits pass, the GPU route may still refuse a
  result it cannot represent, where the CPU route succeeds or returns
  `MA_EOOM`. A caller limit that fails at step 9 wins on both routes. Two join
  fixtures in the plan's S-J2 gate pin this: with T = 2^32 + 32 output rows and
  `max_output_rows = 2^32`, both routes return `MA_EOVERFLOW`; with
  `max_output_rows = INT64_MAX`, the GPU returns `MA_ENOTSUP`.
- Before reading its check results, a GPU route reserves no output and no
  scratch beyond flag and count words (ADR 0006), unless its header documents
  input-bounded scratch and the `MA_EOOM` this can cause where the CPU route
  returns a data error, as `include/ma_runtime.h:327-329` does for
  `segment_reduce`. [ADR 0009](../adr/0009-route-composition-and-command-buffer-fusion.md)
  proposes this as the general rule. Per the Wave 3C `S4b` amendment to ADRs
  0003, 0005, 0006 and 0009, routes whose exact final output byte sizes follow
  strictly from input metadata may reserve and write outputs inside the check
  command buffer while preserving `MA_EINVAL`/`MA_EOVERFLOW` precedence over
  `MA_EOOM` via a check-only fallback; the sole observable delta is transient
  `peak_bytes` during a failing data-check call.
- **No-copy immutable witness (`S1a`):** `ma_column_import_integer_nocopy[_for_execution]`
  and `ma_column_import_fixed_nocopy[_for_execution]` require an explicit caller
  owner witness `(base, capacity)` covering the complete page-rounded span in one
  readable Mach VM region. Neither `writeable=False` NumPy views nor POSIX
  `MAP_PRIVATE` `mmap` mappings alone prove immutability.

## Status and message

- Every entry point returns `ma_status` and sets the context's message,
  success included, through `api()` (`include/ma/detail/storage.hpp:52-71`).
  `ma_context_error_copy` reads it (`include/ma_runtime.h:67-69`). It holds the
  latest diagnostic, not a per-thread history.
- Messages are part of the contract. Both routes return the same status and the
  same message, and the differential tests compare both.
- `ma_context_create` has no context to hold a message, so it returns a status
  only.
- The plan adds `ma_context_error_info` (status, reason code, first failing row)
  so the pandas adapter's strict mode can replay a failure.

## No partial outputs

- On failure the public outputs are unchanged (`include/ma_runtime.h:10`) and
  nothing is published, `MA_EOOM` included. An Arrow import consumes its input
  roots only on success (`include/ma_arrow.h:49-51`).
- The outputs of one call are reserved together and allocated from that one
  reservation (`outputs<N>`, `src/runtime/gpu_construction.cpp:29-41`;
  `allocate_outputs`, `src/cpu/construction.cpp:63-77`), so admission takes all
  of them or none.
- Results are complete before the call returns; no GPU work outlives it
  (ADR 0003).

## GPU stubs

`src/runtime/gpu_*.cpp` compile only with `MA_ENABLE_METAL`. CPU-only builds
compile `src/runtime/metal_disabled.cpp` instead (`CMakeLists.txt:70-79`). Every
function declared in `include/ma/detail/gpu.hpp` therefore has a stub there that
throws `MA_ENOTSUP` "GPU execution is disabled in this build"
(`src/runtime/metal_disabled.cpp:10-45`). The stub lands in the same change as
the declaration; without it the CPU-only build does not link.

## Python bindings

`python/metal_arrow/_ffi.py` is the package's mirror of the C ABI: the struct
layouts and signatures the explicit API, `metal_arrow.primitives` and the
drop-in use, checked against the headers by `tests/s1/test_abi_coverage.py`.
Every new export gets its signature there in the same change. It is not the
only mirror: `tests/s1/test_native_*.py`, `tests/s1/mg_composition.py`,
`bench/s1/gpu_columns.py` and `bench/s1/gpu_primitives.py` (and through it
`examples/_native_pandas.py`) keep private ctypes copies that nothing checks,
so an ABI change updates them too. Their `ExecutionInfo` still ends in
`reserved[2]`, which reads the same bytes. At abbea92 the file binds 36 of the 78
functions declared in `include/ma.h`, `include/ma_runtime.h` and
`include/ma_arrow.h`. X0 binds the other 42 (factorization, dictionary encode and
decode, stream import and export, memory info, cache limits, the buffer API,
the `ma_cpu_*` primitives and a few accessors) and adds an ABI coverage test
that fails when a declared export has no binding.

## Execution counters

In X0 the two reserved words of `ma_execution_info`
(`include/ma_runtime.h`) become `host_wait_ns`, the time in which the host waits
for command buffers, and `host_fill_bytes`, the bytes storage zero-fills on the
host when it hands out a new or reused buffer. A wait right after the commit
counts from the commit. Asynchronous and overlapped batches count from the start
of their wait, so for them it can be less than the GPU time. Fills a route makes
itself later, such as clearing scratch before a re-check, are not counted. The
struct keeps its size and layout, so existing callers keep working, and
`abi_layout` pins every field. The Python mirror (`python/metal_arrow/_ffi.py`)
renames the fields in the same change.

The plan also asks for submission-to-start and end-to-wake times, which would
split `host_wait_ns - gpu_time_ns` of synchronous work into time before the GPU
starts and time after it ends. They need two more counters and GPU timestamps
mapped to the host clock, and `ma_execution_info` has no free words left, so they
move to X2's info v2, which negotiates the struct size and adds further counters.
