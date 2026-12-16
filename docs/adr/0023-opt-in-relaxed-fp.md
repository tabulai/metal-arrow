# ADR 0023: opt-in relaxed and unordered floating-point group statistics (`abi_version = 2`)

Status: accepted for Wave 3C (`FP-A1`, `FP-A2`, `FP-A3`), 2026-12-08.

## Context

`ma_table_group_aggregate` defaults to strict bit-exact sequential compensated
summation (`abi_version = 1`, `flags` limited to `MA_GROUP_DROP_NULL_KEYS`).
For two-key dense grouped statistics (`median`, `std_samp`, `var_samp` — e.g.
H2O 100M Q6), two exactness costs dominate runtime:

1. Single-chain scalar Kahan summation in `segment_median_stddev` (`FP-A1`) is
   latency-bound on Apple Silicon FP add/sub pipes.
2. Preserving exact row order inside each group forces a full stable radix sort
   (`gpu::ordered_layout`: 2 CBs, 11 dispatches) rather than the 1-pass atomic
   scatter (`gpu::ordered_layout_unordered`: 2 CBs, 2 dispatches) already used
   for order-invariant `median`-only queries (`FP-A2`).
3. Two-pass shifted Kahan over `int32` segments converts every element to
   `double` and scans it twice (`FP-A3`), even though exact integer moments
   $(\sum x, \sum x^2)$ fit in `int64_t` and `unsigned __int128` for all
   $n \le 2^{32} - 1$.

Additionally, `sample_var_sd` in `src/column/relational_group.cpp` lacked
`#pragma clang fp contract(off)`, allowing host Clang to contract `(d * d) - sq_err`
into `fmsub` with a 1-ULP divergence from uncontracted Kahan summation.

## Decision

1. **Preserve strict bit-exact default (`abi_version = 1`).** Existing callers
   using `ma_group_aggregate_options.abi_version = 1` receive unchanged
   sequential compensated summation and stable group ordering. Passing either
   new flag with `abi_version = 1` continues to fail closed with `MA_ENOTSUP`.
   `sizeof(ma_group_aggregate_options)` stays 48 bytes with zero layout change.

2. **Add `abi_version = 2` flags to `include/ma_arrow.h`:**
   - `MA_GROUP_RELAXED_FP = 1u << 2` (**deterministic**):
     - **`FP-A1` (`float64` `std_samp`/`var_samp`)**: 4×2 (8-lane) NEON
       `float64x2_t` Kahan summation with `#pragma clang fp contract(off)`,
       merged deterministically via Neumaier compensated summation. Pass 2
       error $\le 2u$; Pass 1 error $(2u + O(nu^2)) \cdot \kappa$ ($\le 1$ ULP
       on well-conditioned data). Extreme magnitudes (`spread > 2^400` or
       `< 2^-400`) retain exact division scaling via `vdivq_f64`.
     - **`FP-A3` (`int32` `std_samp`/`var_samp`, $n \le 2^{32} - 1$)**: single-pass
       exact moments with `sx` in `int64_t` ($|sx| < 2^{63}$), `|sx|` computed via
       `uint128(-(sx + 1)) + 1` when `sx < 0` (avoiding signed `__int128`
       overflow at $n = 2^{32} - 1, d = 2^{32} - 1$), and `xx` in
       `unsigned __int128` ($xx < 2^{94}$, $n \cdot xx < 2^{126}$).
       `num = n * xx - |sx|^2` is exact and non-negative by Cauchy-Schwarz;
       `var = double(num) / double(n * (n - 1))` achieves $\le 1.0$ ULP for
       $n \le 94,906,266$ (where $n(n-1) \le 2^{53}$) and $\le 1.5$ ULP for
       $n < 2^{32}$. Because integer moments are commutative and associative,
       `int32` groups safely use `gpu::ordered_layout_unordered` (2 dispatches)
       while remaining 100% deterministic.
   - `MA_GROUP_UNORDERED_FP = 1u << 3` (**non-deterministic for `float64`**):
     - **`FP-A2`**: enables `gpu::ordered_layout_unordered` (2 CBs, 2 dispatches
       instead of 2 CBs, 11 dispatches) for `float64` `std_samp`/`var_samp`.
       Because GPU atomic scatter order varies across runs, `float64` results
       may vary by rounding order within the compensated-sum error bound.
       Separating this bit from `MA_GROUP_RELAXED_FP` guarantees callers can
       opt into faster deterministic summation without accepting run-to-run
       non-determinism.

3. **Python surface.** Expose `fp_mode="exact" | "relaxed" | "unordered"`
   (default `"exact"`) in `group_aggregate`, `Table.groupby`, and `GroupBy.agg`,
   mapped by `_ffi.group_aggregate_fp_options`:
   - `"exact"` → `(abi_version=1, flags=0)`
   - `"relaxed"` → `(abi_version=2, flags=MA_GROUP_RELAXED_FP)`
   - `"unordered"` → `(abi_version=2, flags=MA_GROUP_RELAXED_FP | MA_GROUP_UNORDERED_FP)`

4. **Disable FMA contraction in host compensated variance.** Guard `sample_var_sd`
   (`src/column/relational_group.cpp`) and `segment_stats.cpp` summation loops
   with `#pragma clang fp contract(off)`.

## Consequences

- Default callers and older binaries (`abi_version = 1`) see zero behavioral or
  ABI change, and callers built against `abi_version = 2` fail closed with
  `MA_ENOTSUP` on older libraries.
- `abi_conformance` pins `v1` rejection of `MA_GROUP_RELAXED_FP` and
  `MA_GROUP_UNORDERED_FP`, `v2` acceptance of valid flag subsets, and rejection
  of `abi_version = 3` and unknown bits (`1u << 1`, `1u << 4`).
- `test_native_group_layout.py` retains the pinned `11`-dispatch assertion for
  exact `v1` and adds `2`-dispatch assertions for `v2` (`i32` relaxed and `f64`
  unordered).
