# Zstandard decompressor (vendored)

The optional Parquet reader decompresses Zstd pages with this copy of
Zstandard 1.5.7 instead of the copy inside the local Arrow C++ library.
On 64-bit Arm, the pages first go to a decoder of the reader itself,
`src/parquet/zstd_fast.hpp`. In large unfiltered projections and in the TPC-H
plans the GPU decodes some of the pages of plain numbers with
`src/kernels/zstd_decode.metal`, and `src/kernels/zstd_text.metal` is for the
comments in Q13. These decoders pass on to this copy what they do not support.
On an M4 Max this copy decoded the TPC-H SF10 `l_partkey` and `l_extendedprice`
pages about 21% faster than Arrow 20's bundled zstd 1.5.6 (27.4 vs 34.6 ms
and 27.8 vs 36.1 ms on 16 threads). Optimization flags made little
difference, and zstd 1.6.0 was slower than 1.5.7 on the same pages.

Only the decompression sources are included: `lib/zstd.h`,
`lib/zstd_errors.h`, the needed files of `lib/common` and `lib/decompress`,
and the license files. `src/parquet/CMakeLists.txt` compiles them with
hidden visibility and `ZSTD_DISABLE_ASM`, so the reader's symbols never
collide with the ones Arrow C++ exports.

Source: https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz
SHA-256: `eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3`
License: BSD (see `LICENSE`); Zstandard is also available under GPLv2 (`COPYING`).
