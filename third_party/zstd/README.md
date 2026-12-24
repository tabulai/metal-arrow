# Zstandard decompressor (vendored)

The optional Parquet reader decompresses Zstd pages with this copy of
Zstandard 1.5.7 instead of the copy inside the local Arrow C++ library.
In large unfiltered projections on Metal, pages of plain numbers first go to
the reader's own decoders, `src/parquet/zstd_fast.hpp` for the CPU and
`src/kernels/zstd_decode.metal` for the GPU. In the TPC-H plans all pages do,
also dictionaries and text, and the GPU has `src/kernels/zstd_text.metal` for
the comments in Q13. These decoders pass on to this copy what they do not
support. All other pages go to this copy directly.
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
