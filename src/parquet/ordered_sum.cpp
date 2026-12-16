// Sparse HAVING after a projected scan. Validate key order during reduction
// so even files with missing or misleading sort metadata are safe to use.
#include "ma/detail/cpu.hpp"
#include "ma/detail/keys.hpp"

namespace ma::parquet_scan {
using namespace ma::detail;

namespace {
const int64_t* int64_values(ma_context* ctx, const ChunkedView& col) {
    if (col.schema->format != "l" || col.schema->dictionary || extension(*col.schema) ||
        col.chunks->size() != 1 || col.chunks->front()->null_count)
        throw Error(MA_ENOTSUP, "ordered sum requires contiguous, non-null int64 columns");
    auto bytes = read(col.chunks->front()->buffers.at(1).get(), ctx);
    if (reinterpret_cast<uintptr_t>(bytes.data) % alignof(int64_t))
        throw Error(MA_ENOTSUP, "unaligned int64 input");
    return reinterpret_cast<const int64_t*>(bytes.data);
}
} // namespace

extern "C" ma_status metal_arrow_ordered_sum_gt(ma_context* ctx, const ma_table* table,
                                               int64_t threshold, ma_table** out) {
    return api(ctx, [&] {
        auto src = table_data(table, ctx);
        if (!out || src.columns.size() != 2 || !src.rows)
            throw Error(MA_ENOTSUP, "expected a nonempty key and value pair");
        const auto* keys = int64_values(ctx, src.columns[0]);
        const auto* values = int64_values(ctx, src.columns[1]);
        const auto rows = static_cast<uint64_t>(src.rows);
        using Row = std::array<int64_t, 2>;
        std::array<std::vector<Row>, parallel::max_lanes> hits;
        parallel::parallel_for(rows, 65536, [&](unsigned lane, uint64_t begin, uint64_t end) {
            // The lane containing the first row of a run owns all of it.
            // A run spanning several complete lanes is still processed once.
            while (begin && begin < end && keys[begin] == keys[begin - 1]) ++begin;
            if (begin >= end) return;
            while (end < rows && keys[end] == keys[end - 1]) ++end;
            int64_t sum = 0;
            int64_t previous = keys[begin ? begin - 1 : 0];
            for (uint64_t i = begin; i < end; ++i) {
                const auto key = keys[i];
                if (key < previous || __builtin_add_overflow(key == previous ? sum : 0, values[i], &sum))
                    throw Error(MA_ENOTSUP, "ordered sum needs general grouping");
                previous = key;
                if (sum > threshold && (i + 1 == end || key != keys[i + 1])) {
                    // Bound host scratch. Dense output uses normal groupby.
                    if (hits[lane].size() == 4096)
                        throw Error(MA_ENOTSUP, "ordered sum output is not sparse");
                    hits[lane].push_back({key, sum});
                }
            }
        });
        uint64_t count = 0;
        for (auto& lane : hits) count += lane.size();
        const auto bytes = count * sizeof(int64_t);
        auto budget = reserve(ctx, 2 * padded_capacity(bytes, ctx));
        std::vector<ChunkedPtr> output;
        for (unsigned c = 0; c < 2; ++c) {
            auto field = src.columns[c].schema;
            BufferPtr buffer;
            if (count) {
                buffer = allocate_reserved(ctx, budget, bytes, Fill::unfilled);
                auto* dst = reinterpret_cast<int64_t*>(mutable_data(buffer.get()));
                for (auto& lane : hits)
                    for (auto& row : lane) *dst++ = row[c];
            }
            auto arr = result_array(ctx, field, count, 0, nullptr, std::move(buffer));
            output.push_back(make_chunked(ctx, field, {arr}));
        }
        *out = make_table(ctx, src.schema, std::move(output), count, {}).release();
    });
}
} // namespace ma::parquet_scan
