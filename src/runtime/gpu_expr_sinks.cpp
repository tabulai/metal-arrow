#pragma STDC FP_CONTRACT OFF
#include "gpu_expr_sinks.hpp"
#include "gpu_internal.hpp"
#include "gpu_scan_u32.hpp"
#include "ma/detail/parallel.hpp"
#include "../kernels/expr_sinks.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace ma::detail::gpu {
namespace {

uint64_t ptype_align(uint32_t pt) noexcept {
    switch (pt) {
    case MA_PTYPE_BOOL:
    case MA_PTYPE_I8:
    case MA_PTYPE_U8:
    case MA_PTYPE_VALIDITY_ONLY: return 1;
    case MA_PTYPE_I16:
    case MA_PTYPE_U16:           return 2;
    case MA_PTYPE_I32:
    case MA_PTYPE_U32:
    case MA_PTYPE_F32:           return 4;
    default:                     return 8;
    }
}

uint32_t ptype_width(uint32_t pt) noexcept {
    return static_cast<uint32_t>(ptype_align(pt));
}

bool ptype_is_signed(uint32_t pt) noexcept { return pt >= MA_PTYPE_I8 && pt <= MA_PTYPE_I64; }
bool ptype_is_unsigned(uint32_t pt) noexcept { return pt >= MA_PTYPE_U8 && pt <= MA_PTYPE_U64; }
bool ptype_is_float(uint32_t pt) noexcept { return pt == MA_PTYPE_F32 || pt == MA_PTYPE_F64; }
bool ptype_is_w8(uint32_t pt) noexcept {
    return pt == MA_PTYPE_I64 || pt == MA_PTYPE_U64 || pt == MA_PTYPE_F64;
}

uint64_t ptype_value_bytes(uint32_t pt, uint64_t rows) {
    if (pt == MA_PTYPE_BOOL) return cpu::bitmap_bytes(rows);
    return cpu::multiply(rows, ptype_align(pt), "sink output size overflow");
}

uint32_t canon_f32_bits(uint32_t u) noexcept {
    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
}

uint64_t canon_f64_bits(uint64_t u) noexcept {
    return (u & 0x7fffffffffffffffull) > 0x7ff0000000000000ull ? 0x7ff8000000000000ull : u;
}

uint32_t compute_sink_num_regs(const std::vector<ProjectInstSpec>& insts, uint32_t extra_max = 0) noexcept {
    uint32_t max_reg = extra_max;
    for (const auto& inst : insts) {
        const uint32_t op = inst.op_regs & 0xffu;
        const uint32_t dst = (inst.op_regs >> 8) & 0x3fu;
        const uint32_t r0 = (inst.op_regs >> 14) & 0x3fu;
        const uint32_t r1 = (inst.op_regs >> 20) & 0x3fu;
        const uint32_t r2 = (inst.op_regs >> 26) & 0x3fu;
        max_reg = std::max(max_reg, dst);
        if (op != MA_POP_COLUMN && op != MA_POP_SCALAR_I64 && op != MA_POP_SCALAR_F64 && op != MA_POP_SCALAR_BOOL) {
            max_reg = std::max(max_reg, r0);
            if (op == MA_POP_IF_ELSE) max_reg = std::max({max_reg, r1, r2});
            else if (op == MA_POP_COALESCE || op == MA_POP_AND || op == MA_POP_OR ||
                     (op >= MA_POP_ADD && op <= MA_POP_GE)) {
                max_reg = std::max(max_reg, r1);
            }
        }
    }
    return std::min<uint32_t>(max_reg + 1u, MA_PROJECT_MAX_REGS);
}

MAProjectInputDesc append_sink_input(ma_context* context, const SinkInputSpec& inp,
                                     std::vector<MAChunk>& chunk_vec,
                                     std::vector<MTL::Buffer*>& read_resources) {
    const uint32_t rsv = inp.is_dim ? MA_PROJECT_INPUT_DIM : 0u;
    const ChunkedView& col = *inp.column;
    if (col.schema->layout.kind == LayoutKind::Null) {
        return {0u, 0u, MA_PTYPE_VALIDITY_ONLY, rsv};
    }
    const auto off = static_cast<uint32_t>(chunk_vec.size());
    const uint64_t align = inp.ptype == MA_PTYPE_VALIDITY_ONLY ? 1 : ptype_align(inp.ptype);
    uint32_t cnt = 0;
    for (size_t idx = 0; idx < col.chunks->size(); ++idx) {
        const ArrayData& arr = *(*col.chunks)[idx];
        if (!arr.length) continue;
        MAChunk entry{};
        entry.first = static_cast<uint64_t>((*col.offsets)[idx]);
        entry.rows = static_cast<uint64_t>(arr.length);
        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY && arr.buffers.size() > 1 && arr.buffers[1]) {
            const ma_buffer* vals = arr.buffers[1].get();
            if (device_view(vals, context).offset % align)
                throw Error(MA_ENOTSUP, "GPU routes require element-aligned value offsets");
            entry.values = address(vals, context);
            read_resources.push_back(resource(vals, context));
        }
        if (!arr.buffers.empty() && arr.buffers[0]) {
            const ma_buffer* vb = arr.buffers[0].get();
            entry.validity = address(vb, context);
            read_resources.push_back(resource(vb, context));
        }
        chunk_vec.push_back(entry);
        ++cnt;
    }
    return {off, cnt, inp.ptype, rsv};
}

BufferPtr upload_sink_chunks(ma_context* context, std::vector<MAChunk>& chunk_vec) {
    if (chunk_vec.empty()) chunk_vec.push_back(MAChunk{});
    const uint64_t bytes = cpu::multiply(chunk_vec.size(), sizeof(MAChunk), "sink chunk table size overflow");
    auto buf = allocate_scratch(context, bytes, Fill::unfilled);
    std::memcpy(mutable_data(buf.get()), chunk_vec.data(), static_cast<size_t>(bytes));
    return buf;
}

// Strict error precedence: status[0..2] (predicate, all rows) strictly before
// status[3..4] (body, surviving/matched rows), strictly before sum overflow.
void check_sink_status(const uint32_t w[5], bool check_pred, bool check_null_emit, bool check_body) {
    if (check_pred || check_null_emit) {
        const uint32_t pd = check_pred ? w[0] : 0u;
        const uint32_t po = check_pred ? w[1] : 0u;
        const uint32_t pn = check_null_emit ? w[2] : 0u;
        const uint32_t best = std::max({pd, po, pn});
        if (best != 0u) {
            if (best == pd) throw Error(MA_EINVAL, "integer division by zero");
            if (best == po) throw Error(MA_EOVERFLOW, "integer overflow in projection");
            throw Error(MA_EINVAL, "emitted null selection would add a null to a non-nullable root field");
        }
    }
    if (check_body) {
        const uint32_t best = std::max(w[3], w[4]);
        if (best != 0u) {
            if (best == w[3]) throw Error(MA_EINVAL, "integer division by zero");
            throw Error(MA_EOVERFLOW, "integer overflow in projection");
        }
    }
}

const char* pick_variant_5(uint32_t num_regs, bool track_err, const char* r4, const char* r4e,
                           const char* r8, const char* r8e, const char* r16) noexcept {
    if (num_regs <= 4u) return track_err ? r4e : r4;
    if (num_regs <= 8u) return track_err ? r8e : r8;
    return r16;
}

double estimate_hll_cardinality(const uint32_t* regs) noexcept {
    constexpr double m = static_cast<double>(MA_EXPR_HLL_REGS);
    std::array<uint32_t, 65> ranks{};
    for (uint32_t i = 0; i < MA_EXPR_HLL_REGS; ++i) ++ranks[std::min<uint32_t>(regs[i], 64u)];
    double inv_sum = 0.0;
    for (int r = 0; r <= 64; ++r) {
        if (ranks[r]) inv_sum += std::ldexp(static_cast<double>(ranks[r]), -r);
    }
    constexpr double alpha_m = 0.7213 / (1.0 + 1.079 / m);
    double est = (alpha_m * m * m) / inv_sum;
    if (est <= 2.5 * m && ranks[0] > 0) est = m * std::log(m / static_cast<double>(ranks[0]));
    return std::min(est, 4294967296.0);
}

uint64_t star_slots_for_est(double est, uint32_t dense_slots, bool include_dense) noexcept {
    const auto rej = static_cast<uint64_t>(std::ceil(est));
    const uint64_t g = rej + rej / 8u + (include_dense ? dense_slots : 0u) + 16u;
    return std::max<uint64_t>(512u, std::bit_ceil(2u * g));
}

uint32_t count_chunked_nulls(const ChunkedView& col) noexcept {
    uint64_t total = 0;
    for (const auto& arr : *col.chunks) {
        if (arr && arr->null_count > 0) total += static_cast<uint64_t>(arr->null_count);
    }
    return static_cast<uint32_t>(total);
}

uint64_t load_host_typed(const uint8_t* values, uint64_t idx, uint32_t pt) noexcept {
    switch (pt) {
    case MA_PTYPE_BOOL: return cpu::bit(values, idx) ? 1ull : 0ull;
    case MA_PTYPE_I8:   { int8_t v; std::memcpy(&v, values + idx, 1); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
    case MA_PTYPE_I16:  { int16_t v; std::memcpy(&v, values + idx * 2, 2); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
    case MA_PTYPE_I32:  { int32_t v; std::memcpy(&v, values + idx * 4, 4); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
    case MA_PTYPE_I64:
    case MA_PTYPE_U64:
    case MA_PTYPE_F64:  { uint64_t v; std::memcpy(&v, values + idx * 8, 8); return v; }
    case MA_PTYPE_U8:   return values[idx];
    case MA_PTYPE_U16:  { uint16_t v; std::memcpy(&v, values + idx * 2, 2); return v; }
    case MA_PTYPE_U32:
    case MA_PTYPE_F32:  { uint32_t v; std::memcpy(&v, values + idx * 4, 4); return v; }
    default:            return 0ull;
    }
}

struct HostChunkList {
    struct Entry {
        uint64_t begin = 0;
        uint64_t end = 0;
        const uint8_t* values = nullptr;
        const uint8_t* validity = nullptr;
    };
    uint32_t ptype = 0;
    bool is_dim = false;
    bool is_null_layout = false;
    std::vector<Entry> chunks;

    bool read_row(uint64_t row, uint64_t& out) const noexcept {
        if (is_null_layout || chunks.empty()) return false;
        size_t ci = 0;
        if (chunks.size() > 1) {
            const auto it = std::upper_bound(chunks.begin(), chunks.end(), row,
                                             [](uint64_t r, const Entry& e) { return r < e.end; });
            ci = static_cast<size_t>(it - chunks.begin());
        }
        const auto& c = chunks[ci];
        const uint64_t loc = row - c.begin;
        if (c.validity && !cpu::bit(c.validity, loc)) return false;
        out = (ptype == MA_PTYPE_VALIDITY_ONLY) ? 0ull : load_host_typed(c.values, loc, ptype);
        return true;
    }
};

HostChunkList resolve_host_chunks(ma_context* context, const ChunkedView& col, uint32_t pt, bool is_dim = false) {
    HostChunkList out;
    out.ptype = pt;
    out.is_dim = is_dim;
    if (col.schema->layout.kind == LayoutKind::Null) {
        out.is_null_layout = true;
        return out;
    }
    for (size_t i = 0; i < col.chunks->size(); ++i) {
        const auto& arr = *(*col.chunks)[i];
        if (!arr.length) continue;
        HostChunkList::Entry e{};
        e.begin = static_cast<uint64_t>((*col.offsets)[i]);
        e.end = static_cast<uint64_t>((*col.offsets)[i + 1]);
        if (!arr.buffers.empty() && arr.buffers[0]) e.validity = read(arr.buffers[0].get(), context).data;
        if (pt != MA_PTYPE_VALIDITY_ONLY && arr.buffers.size() > 1 && arr.buffers[1]) {
            e.values = read(arr.buffers[1].get(), context).data;
        }
        out.chunks.push_back(e);
    }
    return out;
}

uint64_t norm_int_host(uint64_t bits, uint32_t t) noexcept {
    switch (t) {
    case MA_PTYPE_BOOL: return bits & 1ull;
    case MA_PTYPE_I8:   return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(bits)));
    case MA_PTYPE_I16:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(bits)));
    case MA_PTYPE_I32:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(bits)));
    case MA_PTYPE_U8:   return static_cast<uint8_t>(bits);
    case MA_PTYPE_U16:  return static_cast<uint16_t>(bits);
    case MA_PTYPE_U32:  return static_cast<uint32_t>(bits);
    default:            return bits;
    }
}

double reg_to_f64_host(uint64_t bits, uint32_t t) noexcept {
    if (t == MA_PTYPE_F64) return std::bit_cast<double>(bits);
    if (t == MA_PTYPE_F32) return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(bits)));
    if (t == MA_PTYPE_BOOL || ptype_is_unsigned(t)) return static_cast<double>(bits);
    return static_cast<double>(std::bit_cast<int64_t>(bits));
}

float reg_to_f32_host(uint64_t bits, uint32_t t) noexcept {
    if (t == MA_PTYPE_F32) return std::bit_cast<float>(static_cast<uint32_t>(bits));
    if (t == MA_PTYPE_F64) return static_cast<float>(std::bit_cast<double>(bits));
    if (t == MA_PTYPE_BOOL || ptype_is_unsigned(t)) return static_cast<float>(bits);
    return static_cast<float>(std::bit_cast<int64_t>(bits));
}

uint64_t convert_promoted_host(uint64_t bits, uint32_t src_t, uint32_t out_t) noexcept {
    if (src_t == out_t) return bits;
    if (out_t == MA_PTYPE_F64) return canon_f64_bits(std::bit_cast<uint64_t>(reg_to_f64_host(bits, src_t)));
    if (out_t == MA_PTYPE_F32) return canon_f32_bits(std::bit_cast<uint32_t>(reg_to_f32_host(bits, src_t)));
    return bits;
}

// Single-row exact host evaluator for <= G winning rows of 8-byte MIN/MAX
// (guaranteed surviving, valid, error-free rows).
struct HostRowEvaluator {
    std::vector<HostChunkList> inputs;
    const std::vector<ProjectInstSpec>* insts = nullptr;
    uint32_t pc_begin = 0;

    // Optional star dim probe state when uses_dim_payload == true.
    bool probe_dim = false;
    uint32_t dim_index_mode = MA_LOOKUP_INDEX_DENSE;
    bool dim_unsigned = false;
    uint64_t dim_dense_slots = 0;
    uint64_t dim_nonnull_count = 0;
    uint32_t dim_null_row_plus_one = 0;
    HostChunkList fact_keys;
    HostChunkList dim_keys;
    const uint32_t* dense_index = nullptr;
    const void* hash_index = nullptr;
    const uint64_t* sorted_order = nullptr;

    static uint32_t mix32(uint32_t x) noexcept {
        x ^= x >> 16;
        x *= 0x85ebca6bu;
        x ^= x >> 13;
        x *= 0xc2b2ae35u;
        x ^= x >> 16;
        return x;
    }

    static uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return x;
    }

    void resolve_dim(uint32_t row, uint64_t& dim_row, bool& dim_matched) const noexcept {
        dim_row = 0;
        dim_matched = false;
        if (!probe_dim) return;
        uint64_t fk = 0;
        if (!fact_keys.read_row(row, fk)) {
            if (dim_null_row_plus_one != 0u) {
                dim_row = dim_null_row_plus_one - 1u;
                dim_matched = true;
            }
            return;
        }
        if (dim_index_mode == MA_LOOKUP_INDEX_DENSE) {
            if (!dim_unsigned && std::bit_cast<int64_t>(fk) < 0) return;
            if (fk >= dim_dense_slots) return;
            const uint32_t entry = dense_index[fk];
            if (entry != 0u) {
                dim_row = entry - 1u;
                dim_matched = true;
            }
            return;
        }
        if (dim_index_mode == MA_LOOKUP_INDEX_HASH32) {
            const auto* table = static_cast<const MAUniqueHashSlot32*>(hash_index);
            const uint32_t kbits = static_cast<uint32_t>(fk);
            const uint64_t mask = dim_dense_slots - 1ull;
            uint64_t s = static_cast<uint64_t>(mix32(kbits)) & mask;
            for (uint64_t step = 0; step < dim_dense_slots; ++step) {
                const auto& sl = table[s];
                if (sl.owner_plus_1 == 0u) return;
                if (sl.key_bits == kbits) {
                    dim_row = sl.owner_plus_1 - 1u;
                    dim_matched = true;
                    return;
                }
                s = (s + 1ull) & mask;
            }
            return;
        }
        if (dim_index_mode == MA_LOOKUP_INDEX_HASH64) {
            const auto* table = static_cast<const MAUniqueHashSlot64*>(hash_index);
            const uint32_t t0 = (static_cast<uint32_t>(fk) & 0x3fffffu) | 0x80000000u;
            const uint32_t t1 = (static_cast<uint32_t>(fk >> 22) & 0x3fffffu) | 0x80000000u;
            const uint32_t t2 = (static_cast<uint32_t>(fk >> 44) & 0xfffffu) | 0x80000000u;
            const uint64_t mask = dim_dense_slots - 1ull;
            uint64_t s = mix64(fk) & mask;
            for (uint64_t step = 0; step < dim_dense_slots; ++step) {
                const auto& sl = table[s];
                if (sl.val_or_row == 0u) return;
                if (sl.tag0 == t0 && sl.tag1 == t1 && sl.tag2 == t2) {
                    dim_row = sl.val_or_row - 1u;
                    dim_matched = true;
                    return;
                }
                s = (s + 1ull) & mask;
            }
            return;
        }
        uint64_t lo = 0, hi = dim_nonnull_count;
        while (lo < hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1);
            uint64_t dk = 0;
            (void)dim_keys.read_row(sorted_order[mid], dk);
            const bool lt = dim_unsigned ? (dk < fk) : (std::bit_cast<int64_t>(dk) < std::bit_cast<int64_t>(fk));
            if (lt) lo = mid + 1;
            else hi = mid;
        }
        if (lo < dim_nonnull_count) {
            uint64_t dk = 0;
            (void)dim_keys.read_row(sorted_order[lo], dk);
            if (dk == fk) {
                dim_row = sorted_order[lo];
                dim_matched = true;
            }
        }
    }

    uint64_t eval_reg(uint32_t row, uint32_t target_reg) const noexcept {
        uint64_t drow = 0;
        bool dmatched = false;
        if (probe_dim) resolve_dim(row, drow, dmatched);

        uint64_t bits[MA_PROJECT_MAX_REGS]{};
        uint32_t vmask = 0u;
        const auto& ins_vec = *insts;
        for (size_t pc = pc_begin; pc < ins_vec.size(); ++pc) {
            const auto& ins = ins_vec[pc];
            const uint32_t op = ins.op_regs & 0xffu;
            const uint32_t dst = (ins.op_regs >> 8) & 0x3fu;
            const uint32_t r0 = (ins.op_regs >> 14) & 0x3fu;
            const uint32_t r1 = (ins.op_regs >> 20) & 0x3fu;
            const uint32_t r2 = (ins.op_regs >> 26) & 0x3fu;
            const uint32_t out_t = ins.types & 0xffu;
            const uint32_t t0 = (ins.types >> 8) & 0xffu;
            const uint32_t t1 = (ins.types >> 16) & 0xffu;
            const uint32_t t2 = (ins.types >> 24) & 0xffu;

            bool valid = false;
            uint64_t out = 0;
            if (op == MA_POP_COLUMN) {
                const auto& ic = inputs[static_cast<size_t>(ins.imm)];
                if (!ic.is_dim || dmatched) {
                    valid = ic.read_row(ic.is_dim ? drow : uint64_t(row), out);
                }
            } else if (op == MA_POP_SCALAR_I64 || op == MA_POP_SCALAR_F64 || op == MA_POP_SCALAR_BOOL) {
                valid = true;
                out = (op == MA_POP_SCALAR_BOOL) ? (ins.imm & 1ull) : ins.imm;
            } else if (op == MA_POP_IS_NULL || op == MA_POP_IS_VALID) {
                const bool lv = ((vmask >> r0) & 1u) != 0u;
                valid = true;
                out = (op == MA_POP_IS_NULL) ? (lv ? 0ull : 1ull) : (lv ? 1ull : 0ull);
            } else if (op == MA_POP_IF_ELSE) {
                if (((vmask >> r0) & 1u) != 0u) {
                    const bool cond = bits[r0] != 0ull;
                    const uint32_t br = cond ? r1 : r2;
                    const uint32_t bt = cond ? t1 : t2;
                    if (((vmask >> br) & 1u) != 0u) {
                        valid = true;
                        out = convert_promoted_host(bits[br], bt, out_t);
                    }
                }
            } else if (op == MA_POP_COALESCE) {
                if (((vmask >> r0) & 1u) != 0u) {
                    valid = true;
                    out = convert_promoted_host(bits[r0], t0, out_t);
                } else if (((vmask >> r1) & 1u) != 0u) {
                    valid = true;
                    out = convert_promoted_host(bits[r1], t1, out_t);
                }
            } else if (op == MA_POP_AND || op == MA_POP_OR) {
                const bool lv = ((vmask >> r0) & 1u) != 0u;
                const bool rv = ((vmask >> r1) & 1u) != 0u;
                const bool lb = lv && bits[r0] != 0ull;
                const bool rb = rv && bits[r1] != 0ull;
                if (op == MA_POP_AND) {
                    if ((lv && !lb) || (rv && !rb)) { valid = true; out = 0ull; }
                    else if (lv && rv) { valid = true; out = 1ull; }
                } else {
                    if ((lv && lb) || (rv && rb)) { valid = true; out = 1ull; }
                    else if (lv && rv) { valid = true; out = 0ull; }
                }
            } else if (op == MA_POP_NEG || op == MA_POP_NOT || op == MA_POP_CAST_I64 ||
                       op == MA_POP_CAST_F64 || op == MA_POP_CAST_BOOL ||
                       op == MA_POP_CAST_INT32 || op == MA_POP_CAST_FLOAT32) {
                if (((vmask >> r0) & 1u) != 0u) {
                    valid = true;
                    const uint64_t v0 = bits[r0];
                    if (op == MA_POP_NOT) out = v0 == 0ull ? 1ull : 0ull;
                    else if (op == MA_POP_NEG) {
                        if (out_t == MA_PTYPE_F64) out = v0 ^ 0x8000000000000000ull;
                        else if (out_t == MA_PTYPE_F32) out = static_cast<uint32_t>(v0) ^ 0x80000000u;
                        else out = norm_int_host(0ull - v0, out_t);
                    } else if (op == MA_POP_CAST_BOOL) {
                        if (t0 == MA_PTYPE_F64) out = (v0 & 0x7fffffffffffffffull) != 0ull ? 1ull : 0ull;
                        else if (t0 == MA_PTYPE_F32) out = (static_cast<uint32_t>(v0) & 0x7fffffffu) != 0u ? 1ull : 0ull;
                        else out = v0 != 0ull ? 1ull : 0ull;
                    } else if (op == MA_POP_CAST_I64) {
                        if (ptype_is_float(t0)) {
                            const double d = reg_to_f64_host(v0, t0);
                            if (!std::isfinite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) out = 0ull;
                            else out = static_cast<uint64_t>(static_cast<int64_t>(d));
                        } else out = v0;
                    } else if (op == MA_POP_CAST_INT32) {
                        if (ptype_is_float(t0)) {
                            const double d = reg_to_f64_host(v0, t0);
                            if (!std::isfinite(d) || d <= -2147483649.0 || d >= 2147483648.0) out = 0ull;
                            else out = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(d)));
                        } else out = norm_int_host(v0, MA_PTYPE_I32);
                    } else if (op == MA_POP_CAST_FLOAT32) {
                        out = canon_f32_bits(std::bit_cast<uint32_t>(reg_to_f32_host(v0, t0)));
                    } else {
                        out = canon_f64_bits(std::bit_cast<uint64_t>(reg_to_f64_host(v0, t0)));
                    }
                }
            } else if (((vmask >> r0) & 1u) != 0u && ((vmask >> r1) & 1u) != 0u) {
                valid = true;
                const uint64_t v0 = bits[r0], v1 = bits[r1];
                if (op >= MA_POP_EQ && op <= MA_POP_GE) {
                    bool cmp = false;
                    if (t2 == MA_PTYPE_F64 || t2 == MA_PTYPE_F32) {
                        const double a = t2 == MA_PTYPE_F32 ? static_cast<double>(reg_to_f32_host(v0, t0))
                                                            : reg_to_f64_host(v0, t0);
                        const double b = t2 == MA_PTYPE_F32 ? static_cast<double>(reg_to_f32_host(v1, t1))
                                                            : reg_to_f64_host(v1, t1);
                        cmp = op == MA_POP_EQ ? a == b : op == MA_POP_NE ? a != b : op == MA_POP_LT ? a < b
                            : op == MA_POP_LE ? a <= b : op == MA_POP_GT ? a > b : a >= b;
                    } else if (t2 == MA_PTYPE_U64 || t2 == MA_PTYPE_BOOL) {
                        cmp = op == MA_POP_EQ ? v0 == v1 : op == MA_POP_NE ? v0 != v1 : op == MA_POP_LT ? v0 < v1
                            : op == MA_POP_LE ? v0 <= v1 : op == MA_POP_GT ? v0 > v1 : v0 >= v1;
                    } else {
                        const int64_t a = std::bit_cast<int64_t>(v0), b = std::bit_cast<int64_t>(v1);
                        cmp = op == MA_POP_EQ ? a == b : op == MA_POP_NE ? a != b : op == MA_POP_LT ? a < b
                            : op == MA_POP_LE ? a <= b : op == MA_POP_GT ? a > b : a >= b;
                    }
                    out = cmp ? 1ull : 0ull;
                } else if (out_t == MA_PTYPE_F64) {
                    const double a = reg_to_f64_host(v0, t0), b = reg_to_f64_host(v1, t1);
                    const double r = op == MA_POP_ADD ? a + b : op == MA_POP_SUB ? a - b
                                   : op == MA_POP_MUL ? a * b : a / b;
                    out = canon_f64_bits(std::bit_cast<uint64_t>(r));
                } else if (out_t == MA_PTYPE_F32) {
                    const float a = reg_to_f32_host(v0, t0), b = reg_to_f32_host(v1, t1);
                    const float r = op == MA_POP_ADD ? a + b : op == MA_POP_SUB ? a - b
                                  : op == MA_POP_MUL ? a * b : a / b;
                    out = canon_f32_bits(std::bit_cast<uint32_t>(r));
                } else if (ptype_is_unsigned(out_t)) {
                    if (op == MA_POP_DIV && v1 == 0ull) { valid = false; out = 0ull; }
                    else {
                        const uint64_t r = op == MA_POP_ADD ? v0 + v1 : op == MA_POP_SUB ? v0 - v1
                                         : op == MA_POP_MUL ? v0 * v1 : v0 / v1;
                        out = norm_int_host(r, out_t);
                    }
                } else {
                    const int64_t a = std::bit_cast<int64_t>(v0), b = std::bit_cast<int64_t>(v1);
                    if (op == MA_POP_DIV && b == 0) { valid = false; out = 0ull; }
                    else if (op == MA_POP_DIV && a == INT64_MIN && b == -1) { out = norm_int_host(v0, out_t); }
                    else {
                        const uint64_t r = op == MA_POP_ADD ? (v0 + v1) : op == MA_POP_SUB ? (v0 - v1)
                                         : op == MA_POP_MUL ? (v0 * v1)
                                                            : static_cast<uint64_t>(a / b);
                        out = norm_int_host(r, out_t);
                    }
                }
            }
            if (valid) {
                vmask |= (1u << dst);
                bits[dst] = out;
            } else {
                vmask &= ~(1u << dst);
                bits[dst] = 0ull;
            }
        }
        return bits[target_reg];
    }
};

struct SlotLayout {
    uint32_t slot_words = MA_EXPR_HASH_HDR_WORDS;
    uint32_t local_slot_words = 1;
    uint32_t local_count_word = 0;
    uint32_t local_vmask_word = 0;
    uint32_t dense_cap = 0;
    bool need_count = false;
    bool need_vmask = false;
    bool has_w8_minmax = false;
    std::array<MAExprAggDesc, MA_SINK_MAX_AGGS> descs{};
};

SlotLayout plan_slot_layout(const std::vector<ExprAggPlanSpec>& aggs) {
    SlotLayout l;
    for (const auto& a : aggs) {
        if (a.sink_op == MA_SINK_AGG_COUNT_ALL) l.need_count = true;
        if (a.sink_op == MA_SINK_AGG_MIN || a.sink_op == MA_SINK_AGG_MAX) {
            if (!ptype_is_w8(a.ptype) || (a.ptype == MA_PTYPE_F64 && !a.skip_nan)) l.need_vmask = true;
            if (ptype_is_w8(a.ptype)) l.has_w8_minmax = true;
        }
    }
    uint32_t gw = MA_EXPR_HASH_HDR_WORDS;
    uint32_t lw = 1u; // word 0 = first_inv
    if (l.need_count) l.local_count_word = lw++;
    if (l.need_vmask) l.local_vmask_word = lw++;
    for (size_t i = 0; i < aggs.size(); ++i) {
        const auto& a = aggs[i];
        uint32_t w = 0;
        switch (a.sink_op) {
        case MA_SINK_AGG_COUNT_ALL: w = 0; break;
        case MA_SINK_AGG_COUNT_VALID: w = 1; break;
        case MA_SINK_AGG_SUM_SIGNED:
        case MA_SINK_AGG_SUM_UNSIGNED: w = a.wrap_64 ? 2u : 3u; break;
        case MA_SINK_AGG_MIN:
        case MA_SINK_AGG_MAX: w = ptype_is_w8(a.ptype) ? 2u : 1u; break;
        default: w = 0; break;
        }
        const uint32_t aflags = (a.skip_nan ? MA_SINK_AGG_FLAG_SKIP_NAN : 0u) |
                                (a.wrap_64 ? MA_SINK_AGG_FLAG_WRAP_64 : 0u);
        l.descs[i] = {a.sink_op, a.src_reg, a.ptype, (gw & 0xffu) | ((lw & 0xffu) << 8) | ((aflags & 0xffu) << 16)};
        gw += w;
        lw += w;
    }
    l.slot_words = (gw + 3u) & ~3u;
    l.local_slot_words = lw;
    if (lw > 0u && lw <= 16u) {
        const uint32_t raw_cap = (MA_EXPR_DENSE_TG_WORDS / lw);
        l.dense_cap = raw_cap > 1u ? std::min<uint32_t>(raw_cap - 1u, 512u) : 0u;
    }
    return l;
}

uint32_t pack_local_words(const SlotLayout& l) noexcept {
    return (l.local_slot_words & 0xffu) | ((l.local_count_word & 0xffu) << 8) | ((l.local_vmask_word & 0xffu) << 16);
}

struct SlotOrderEntry {
    uint64_t sort_key;
    uint32_t slot;
    uint32_t is_null;
};

void parallel_radix_sort_slots(ma_context* context, SlotOrderEntry* data, uint64_t count, uint32_t key_bits) {
    if (count <= 1) return;
    UninitializedScratch<SlotOrderEntry> tmp(context, count);
    SlotOrderEntry* src = data;
    SlotOrderEntry* dst = tmp.data();
    const unsigned rlanes = parallel::choose_lanes(count, 32768);
    for (uint32_t shift = 0; shift < key_bits; shift += 8) {
        std::vector<std::array<uint32_t, 256>> lhist(rlanes);
        parallel::run_lanes(rlanes, [&](unsigned lane) {
            auto& h = lhist[lane];
            h.fill(0);
            const uint64_t b = (uint64_t(lane) * count) / rlanes;
            const uint64_t e = (uint64_t(lane + 1) * count) / rlanes;
            for (uint64_t i = b; i < e; ++i) ++h[(src[i].sort_key >> shift) & 0xffu];
        });
        bool constant = false;
        for (uint32_t bk = 0; bk < 256; ++bk) {
            uint32_t sum = 0;
            for (unsigned l = 0; l < rlanes; ++l) sum += lhist[l][bk];
            if (sum == count) {
                constant = true;
                break;
            }
        }
        if (constant) continue;
        uint32_t running = 0;
        for (uint32_t bk = 0; bk < 256; ++bk) {
            for (unsigned l = 0; l < rlanes; ++l) {
                const uint32_t c = lhist[l][bk];
                lhist[l][bk] = running;
                running += c;
            }
        }
        parallel::run_lanes(rlanes, [&](unsigned lane) {
            auto& h = lhist[lane];
            const uint64_t b = (uint64_t(lane) * count) / rlanes;
            const uint64_t e = (uint64_t(lane + 1) * count) / rlanes;
            for (uint64_t i = b; i < e; ++i) dst[h[(src[i].sort_key >> shift) & 0xffu]++] = src[i];
        });
        std::swap(src, dst);
    }
    if (src != data) {
        std::memcpy(data, src, static_cast<size_t>(count * sizeof(SlotOrderEntry)));
    }
}

AggSinkResult empty_grouped_result(ma_context* context, const std::shared_ptr<const Schema>& key_schema,
                                   const std::vector<ExprAggPlanSpec>& aggs) {
    AggSinkResult res;
    res.key_col = make_column(context, result_array(context, key_schema, 0, 0, nullptr, nullptr));
    res.agg_cols.reserve(aggs.size());
    for (const auto& a : aggs) {
        res.agg_cols.push_back(make_column(context, result_array(context, a.out_schema, 0, 0, nullptr, nullptr)));
    }
    res.num_rows = 0;
    record_gpu(context, 1, 0, 0, 0);
    return res;
}

AggSinkResult finish_expr_hash_slots(ma_context* context, const BufferPtr& table, uint32_t slots,
                                     const SlotLayout& layout, uint32_t key_ptype,
                                     const std::shared_ptr<const Schema>& key_schema,
                                     const std::vector<ExprAggPlanSpec>& aggs,
                                     bool sorted_order, bool drop_null_keys,
                                     bool checked_sum, uint64_t max_cardinality,
                                     const HostRowEvaluator* w8_eval) {
    const uint32_t sw = layout.slot_words;
    const auto* raw_slots = reinterpret_cast<const uint32_t*>(read(table.get(), context).data);
    const bool has_null = !drop_null_keys && raw_slots[uint64_t(slots) * sw + 3u] != 0u;
    const unsigned lanes = parallel::choose_lanes(slots, 32768);
    std::array<uint32_t, parallel::max_lanes> lane_counts{};
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * slots) / lanes);
        const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * slots) / lanes);
        uint32_t c = 0;
        for (uint32_t s = b; s < e; ++s) c += raw_slots[uint64_t(s) * sw + 3u] != 0u;
        lane_counts[lane] = c;
    });
    std::array<uint32_t, parallel::max_lanes> lane_off{};
    uint32_t nonnull_count = 0;
    for (unsigned l = 0; l < lanes; ++l) {
        lane_off[l] = nonnull_count;
        nonnull_count += lane_counts[l];
    }
    const uint64_t total_count = uint64_t(nonnull_count) + (has_null ? 1u : 0u);
    if (total_count == 0) {
        return empty_grouped_result(context, key_schema, aggs);
    }

    const bool key_signed = ptype_is_signed(key_ptype);
    const uint64_t sign_flip = key_signed ? 0x8000000000000000ull : 0ull;

    UninitializedScratch<SlotOrderEntry> order_buf(context, total_count);
    SlotOrderEntry* ord = order_buf.data();
    std::atomic<bool> card_bad{false};
    parallel::run_lanes(lanes, [&](unsigned lane) {
        const uint32_t b = static_cast<uint32_t>((uint64_t(lane) * slots) / lanes);
        const uint32_t e = static_cast<uint32_t>((uint64_t(lane + 1) * slots) / lanes);
        uint32_t dst = lane_off[lane];
        for (uint32_t s = b; s < e; ++s) {
            const uint32_t* sl = raw_slots + uint64_t(s) * sw;
            if (!sl[3]) continue;
            const uint64_t kbits = uint64_t(sl[0] & 0x3fffffu) |
                                   (uint64_t(sl[1] & 0x3fffffu) << 22) |
                                   (uint64_t(sl[2] & 0xfffffu) << 44);
            if (max_cardinality > 0) {
                if ((key_signed && std::bit_cast<int64_t>(kbits) < 0) || kbits >= max_cardinality) {
                    card_bad.store(true, std::memory_order_relaxed);
                }
            }
            const uint64_t sk = sorted_order ? (kbits ^ sign_flip) : uint64_t(~sl[3]);
            ord[dst++] = {sk, s, 0u};
        }
    });
    if (card_bad.load(std::memory_order_relaxed)) {
        throw Error(MA_EINVAL, "group key value is outside [0, max_cardinality)");
    }
    if (has_null) {
        const uint32_t* nsl = raw_slots + uint64_t(slots) * sw;
        ord[nonnull_count] = {sorted_order ? 0ull : uint64_t(~nsl[3]), slots, 1u};
    }

    // Check 96-bit checked SUM overflow before reserving any output bytes.
    if (checked_sum) {
        for (size_t a = 0; a < aggs.size(); ++a) {
            const auto& sp = aggs[a];
            if (sp.wrap_64 || (sp.sink_op != MA_SINK_AGG_SUM_SIGNED && sp.sink_op != MA_SINK_AGG_SUM_UNSIGNED))
                continue;
            const bool is_u = (sp.sink_op == MA_SINK_AGG_SUM_UNSIGNED);
            const uint32_t wo = layout.descs[a].word_flags & 0xffu;
            std::atomic<bool> ovf{false};
            parallel::parallel_for(total_count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) {
                    if (ovf.load(std::memory_order_relaxed)) return;
                    const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * sw;
                    const uint32_t mid = sl[wo + 1u], hi = sl[wo + 2u];
                    const bool bad = is_u ? (hi != 0u)
                                          : !((hi == 0u && (mid >> 31) == 0u) ||
                                              (hi == 0xffffffffu && (mid >> 31) == 1u));
                    if (bad) {
                        ovf.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            if (ovf.load(std::memory_order_relaxed)) {
                throw Error(MA_EOVERFLOW, is_u ? "uint64 grouped sum overflow" : "int64 grouped sum overflow");
            }
        }
    }

    // Order slots: MA_FACTORIZE_FIRST (by first surviving row) or MA_FACTORIZE_SORTED (nulls last).
    if (!sorted_order && total_count > 1) {
        if (total_count >= 4096) {
            parallel_radix_sort_slots(context, ord, total_count, 32);
        } else {
            std::sort(ord, ord + total_count,
                      [](const SlotOrderEntry& a, const SlotOrderEntry& b) { return a.sort_key < b.sort_key; });
        }
    } else if (sorted_order && nonnull_count > 1) {
        if (nonnull_count >= 4096) {
            parallel_radix_sort_slots(context, ord, nonnull_count, 64);
        } else {
            std::sort(ord, ord + nonnull_count,
                      [](const SlotOrderEntry& a, const SlotOrderEntry& b) { return a.sort_key < b.sort_key; });
        }
    }

    // Materialize key column.
    const bool key_is_bool = (key_ptype == MA_PTYPE_BOOL);
    const uint32_t kw = ptype_width(key_ptype);
    const uint64_t k_bytes = key_is_bool ? cpu::bitmap_bytes(total_count)
                                         : cpu::multiply(total_count, kw, "key output size overflow");
    const uint64_t k_bmp = has_null ? cpu::bitmap_bytes(total_count) : 0;
    auto k_res = reserve(context, padded_capacity(k_bytes, context) + (k_bmp ? padded_capacity(k_bmp, context) : 0));
    auto k_vals = allocate_reserved(context, k_res, k_bytes, key_is_bool ? Fill::zero : Fill::unfilled);
    auto k_bits = k_bmp ? allocate_reserved(context, k_res, k_bmp, Fill::zero) : nullptr;
    uint8_t* kdst = mutable_data(k_vals.get());
    uint8_t* kb = k_bits ? mutable_data(k_bits.get()) : nullptr;
    parallel::parallel_ranges(total_count, 32768, 64, [&](unsigned, uint64_t b, uint64_t e) {
        for (uint64_t i = b; i < e; ++i) {
            if (ord[i].is_null) {
                if (!key_is_bool) std::memset(kdst + i * kw, 0, kw);
            } else {
                const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * sw;
                const uint64_t kbits = uint64_t(sl[0] & 0x3fffffu) |
                                       (uint64_t(sl[1] & 0x3fffffu) << 22) |
                                       (uint64_t(sl[2] & 0xfffffu) << 44);
                if (key_is_bool) {
                    if (kbits & 1ull) cpu::set_bit(kdst, i);
                } else {
                    std::memcpy(kdst + i * kw, &kbits, kw);
                }
                if (kb) cpu::set_bit(kb, i);
            }
        }
    });
    auto k_sc = std::make_shared<Schema>(*key_schema);
    if (has_null) k_sc->flags |= ARROW_FLAG_NULLABLE;

    AggSinkResult res;
    res.num_rows = total_count;
    res.key_col = make_column(context, result_array(context, std::move(k_sc), static_cast<int64_t>(total_count),
                                                    has_null ? 1 : 0, std::move(k_bits), std::move(k_vals)));
    res.agg_cols.resize(aggs.size());

    constexpr uint64_t kQNaN64 = 0x7ff8000000000000ull;
    constexpr uint32_t kQNaN32 = 0x7fc00000u;

    for (size_t a = 0; a < aggs.size(); ++a) {
        const auto& sp = aggs[a];
        const uint32_t wo = layout.descs[a].word_flags & 0xffu;
        if (sp.sink_op == MA_SINK_AGG_COUNT_ALL || sp.sink_op == MA_SINK_AGG_COUNT_VALID) {
            const uint64_t ab = cpu::multiply(total_count, sizeof(int64_t), "agg output size overflow");
            auto ares = reserve(context, padded_capacity(ab, context));
            auto avals = allocate_reserved(context, ares, ab, Fill::unfilled);
            auto* dst = reinterpret_cast<int64_t*>(mutable_data(avals.get()));
            const uint32_t widx = (sp.sink_op == MA_SINK_AGG_COUNT_ALL) ? 4u : wo;
            parallel::parallel_for(total_count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) {
                    dst[i] = static_cast<int64_t>(raw_slots[uint64_t(ord[i].slot) * sw + widx]);
                }
            });
            res.agg_cols[a] = make_column(
                context, result_array(context, sp.out_schema, static_cast<int64_t>(total_count), 0, nullptr,
                                      std::move(avals)));
        } else if (sp.sink_op == MA_SINK_AGG_SUM_SIGNED || sp.sink_op == MA_SINK_AGG_SUM_UNSIGNED) {
            const uint64_t ab = cpu::multiply(total_count, sizeof(uint64_t), "agg output size overflow");
            auto ares = reserve(context, padded_capacity(ab, context));
            auto avals = allocate_reserved(context, ares, ab, Fill::unfilled);
            auto* dst = reinterpret_cast<uint64_t*>(mutable_data(avals.get()));
            parallel::parallel_for(total_count, 32768, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t i = b; i < e; ++i) {
                    const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * sw;
                    dst[i] = uint64_t(sl[wo]) | (uint64_t(sl[wo + 1u]) << 32);
                }
            });
            res.agg_cols[a] = make_column(
                context, result_array(context, sp.out_schema, static_cast<int64_t>(total_count), 0, nullptr,
                                      std::move(avals)));
        } else {
            // MIN / MAX
            const bool want_max = (sp.sink_op == MA_SINK_AGG_MAX);
            const bool is_bool = (sp.ptype == MA_PTYPE_BOOL);
            const bool is_w8 = ptype_is_w8(sp.ptype);
            const uint32_t out_w = ptype_width(sp.ptype);
            const uint32_t zero_bit = 1u << static_cast<uint32_t>(a);
            const uint32_t nan_bit = 1u << (8u + static_cast<uint32_t>(a));
            const uint64_t ab = is_bool ? cpu::bitmap_bytes(total_count)
                                        : cpu::multiply(total_count, out_w, "agg output size overflow");
            const uint64_t bmp = cpu::bitmap_bytes(total_count);
            auto ares = reserve(context, padded_capacity(ab, context) + padded_capacity(bmp, context));
            auto avals = allocate_reserved(context, ares, ab, Fill::zero);
            auto abits = allocate_reserved(context, ares, bmp, Fill::zero);
            uint8_t* dst = mutable_data(avals.get());
            uint8_t* bits = mutable_data(abits.get());
            std::array<uint64_t, parallel::max_lanes> lnulls{};
            parallel::parallel_ranges(total_count, 16384, 64, [&](unsigned lane, uint64_t b, uint64_t e) {
                uint64_t ln = 0;
                for (uint64_t i = b; i < e; ++i) {
                    const uint32_t* sl = raw_slots + uint64_t(ord[i].slot) * sw;
                    const uint32_t vmask = sl[5];
                    if (is_w8) {
                        if (sp.ptype == MA_PTYPE_F64 && (vmask & nan_bit) != 0u) {
                            std::memcpy(dst + i * 8, &kQNaN64, 8);
                            cpu::set_bit(bits, i);
                            continue;
                        }
                        const uint32_t wrow = sl[wo + 1u];
                        if (wrow == 0u) { ++ln; continue; }
                        const uint64_t val = w8_eval->eval_reg(wrow - 1u, sp.src_reg);
                        std::memcpy(dst + i * 8, &val, 8);
                        cpu::set_bit(bits, i);
                    } else if (sp.ptype == MA_PTYPE_F32) {
                        const uint32_t fast32 = sl[wo];
                        if ((vmask & nan_bit) != 0u) {
                            std::memcpy(dst + i * 4, &kQNaN32, 4);
                            cpu::set_bit(bits, i);
                        } else if (fast32 != 0u || (vmask & zero_bit) != 0u) {
                            const uint32_t ord32 = want_max ? fast32 : ~fast32;
                            const uint32_t fb = (ord32 & 0x80000000u) ? (ord32 ^ 0x80000000u) : ~ord32;
                            std::memcpy(dst + i * 4, &fb, 4);
                            cpu::set_bit(bits, i);
                        } else {
                            ++ln;
                        }
                    } else {
                        const uint32_t fast32 = sl[wo];
                        if (fast32 == 0u && (vmask & zero_bit) == 0u) { ++ln; continue; }
                        const uint32_t ord32 = want_max ? fast32 : ~fast32;
                        if (is_bool) {
                            if (ord32 & 1u) cpu::set_bit(dst, i);
                        } else if (ptype_is_signed(sp.ptype)) {
                            const int64_t sv = static_cast<int32_t>(ord32 ^ 0x80000000u);
                            std::memcpy(dst + i * out_w, &sv, out_w);
                        } else {
                            const uint64_t uv = ord32;
                            std::memcpy(dst + i * out_w, &uv, out_w);
                        }
                        cpu::set_bit(bits, i);
                    }
                }
                lnulls[lane] = ln;
            });
            uint64_t nulls = 0;
            for (uint64_t n : lnulls) nulls += n;
            if (!nulls) abits.reset();
            res.agg_cols[a] = make_column(
                context, result_array(context, sp.out_schema, static_cast<int64_t>(total_count),
                                      static_cast<int64_t>(nulls), std::move(abits), std::move(avals)));
        }
    }

    record_gpu(context, 1, 0, 0, 0);
    return res;
}

} // namespace

// =============================================================================
// (a) expr_filter_project
// =============================================================================

FilterProjectSinkResult expr_filter_project(ma_context* context, uint64_t rows, const FilterProjectSinkPlan& plan) {
    require_gpu(context, rows);
    if (!rows) {
        FilterProjectSinkResult empty;
        empty.arrays.reserve(plan.body_outputs.size());
        for (const auto& o : plan.body_outputs) {
            empty.arrays.push_back(result_array(context, o.schema, 0, 0, nullptr, nullptr));
        }
        record_gpu(context, 1, 0, 0, 0);
        return empty;
    }

    const bool emit_nulls = (plan.null_selection == MA_NULL_SELECTION_EMIT_NULL);
    const uint64_t num_words = (rows + 31u) / 32u;
    auto selected_words = scratch(context, num_words * sizeof(uint32_t), Fill::device_unfilled);
    auto counts_u32 = scratch(context, num_words * sizeof(uint32_t), Fill::device_unfilled);
    auto positions_u32 = scratch(context, (num_words + 1u) * sizeof(uint32_t), Fill::device_unfilled);
    auto scan_flags = scratch(context, sizeof(uint32_t), Fill::device_zero);
    BufferPtr mask_validity;
    if (emit_nulls && plan.pred.can_be_null) {
        mask_validity = scratch(context, cpu::bitmap_bytes(rows), Fill::device_unfilled);
    }

    auto scan = prepare_scan_u32(context, num_words, true);
    PreparedExprFilter prep;
    {
        Batch cb1(context);
        prep = encode_expr_filter_words_u32(context, rows, plan.null_selection, plan.nullable_root,
                                            plan.pred, selected_words, counts_u32, mask_validity, cb1);
        encode_scan_u32(cb1, context, scan, bind_new(counts_u32, context),
                        bind_new(positions_u32, context), bind_new(scan_flags, context));
        cb1.commit_and_wait();
    }
    check_expr_filter_status(context, prep);
    counts_u32.reset();
    scan.sums.reset();
    scan_flags.reset();

    uint32_t selected_u32 = 0;
    std::memcpy(&selected_u32, read(positions_u32.get(), context).data + num_words * sizeof(uint32_t), sizeof(uint32_t));
    const uint64_t selected = selected_u32;

    if (selected == 0 || plan.body_outputs.empty()) {
        FilterProjectSinkResult empty;
        empty.rows = selected;
        empty.arrays.reserve(plan.body_outputs.size());
        for (const auto& o : plan.body_outputs) {
            empty.arrays.push_back(result_array(context, o.schema, 0, 0, nullptr, nullptr));
        }
        record_gpu(context, 1, 0, 0, 0);
        return empty;
    }

    // Prepare CB2 parameters and chunks before reserving output storage so we
    // can run a check-only error pass if reserve() hits MA_EOOM.
    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    MAExprFilterProjectParams p{};
    p.rows = rows;
    p.num_words = static_cast<uint32_t>(num_words);
    p.num_inputs = static_cast<uint32_t>(plan.body_inputs.size());
    p.num_insts = static_cast<uint32_t>(plan.body_insts.size());
    p.num_outputs = static_cast<uint32_t>(plan.body_outputs.size());
    p.overflow_mode = plan.overflow_mode;
    const bool track_body_err = plan.body_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    p.has_status = track_body_err ? MA_PROJECT_STATUS_ERRORS : 0u;
    uint32_t max_out_reg = 0;
    for (const auto& o : plan.body_outputs) max_out_reg = std::max(max_out_reg, o.src_reg);
    p.num_regs = compute_sink_num_regs(plan.body_insts, max_out_reg);
    p.flags = (emit_nulls ? MA_FP_FLAG_EMIT_NULLS : 0u) |
              (mask_validity ? MA_FP_FLAG_HAS_MASK_VALIDITY : 0u) |
              (plan.eval_nonstrict_on_null ? MA_FP_FLAG_EVAL_NONSTRICT_ON_NULL : 0u) |
              ((plan.strict_mask & 0xffffu) << 16);
    for (size_t i = 0; i < plan.body_inputs.size(); ++i) {
        p.inputs[i] = append_sink_input(context, plan.body_inputs[i], chunk_vec, read_resources);
    }
    for (size_t i = 0; i < plan.body_insts.size(); ++i) {
        p.insts[i] = {plan.body_insts[i].imm, plan.body_insts[i].op_regs, plan.body_insts[i].types};
    }
    auto all_chunks = upload_sink_chunks(context, chunk_vec);

    const char* kname = pick_variant_5(p.num_regs, track_body_err,
                                       "ma_expr_filter_project_scatter_r4",
                                       "ma_expr_filter_project_scatter_r4_err",
                                       "ma_expr_filter_project_scatter_r8",
                                       "ma_expr_filter_project_scatter_r8_err",
                                       "ma_expr_filter_project_scatter");
    const uint64_t cb2_grid = groups(num_words * 32u, MA_GPU_THREADS);
    const Binding mask_bind = mask_validity ? bind_new(mask_validity, context) : bind_new(selected_words, context);

    // Avoid allocating/updating output validity bitmaps when no runtime null can arise
    // (no emitted-null mask validity, no input chunk validity bitmap, no integer DIV).
    bool body_runtime_nonnull = !mask_validity;
    if (body_runtime_nonnull) {
        for (const auto& inp : plan.body_inputs) {
            if (!inp.column || inp.column->schema->layout.kind == LayoutKind::Null ||
                inp.ptype == MA_PTYPE_VALIDITY_ONLY) {
                body_runtime_nonnull = false;
                break;
            }
            for (const auto& arr : *inp.column->chunks) {
                if (arr && arr->length > 0 && !arr->buffers.empty() && arr->buffers[0] && arr->null_count != 0) {
                    body_runtime_nonnull = false;
                    break;
                }
            }
            if (!body_runtime_nonnull) break;
        }
    }
    if (body_runtime_nonnull) {
        for (const auto& inst : plan.body_insts) {
            const uint32_t op = inst.op_regs & 0xffu;
            const uint32_t out_t = inst.types & 0xffu;
            if (op == MA_POP_DIV && !ptype_is_float(out_t)) {
                body_runtime_nonnull = false;
                break;
            }
        }
    }

    const uint64_t bmp_bytes = cpu::bitmap_bytes(selected);
    uint64_t reserved_cap = 0;
    uint32_t num_nullable = 0;
    std::vector<uint32_t> status_slot_for(plan.body_outputs.size(), 0);
    for (size_t k = 0; k < plan.body_outputs.size(); ++k) {
        const auto& o = plan.body_outputs[k];
        const bool out_nullable =
            !body_runtime_nonnull &&
            (o.can_be_null || (emit_nulls && plan.pred.can_be_null && ((plan.strict_mask >> k) & 1u) != 0u));
        reserved_cap = cpu::add(reserved_cap, padded_capacity(ptype_value_bytes(o.out_type, selected), context),
                                "filter_project output capacity overflow");
        if (out_nullable) {
            reserved_cap = cpu::add(reserved_cap, padded_capacity(bmp_bytes, context),
                                    "filter_project validity capacity overflow");
            status_slot_for[k] = 5u + num_nullable++;
        }
    }

    std::optional<Reservation> reservation;
    try {
        reservation.emplace(reserve(context, reserved_cap));
    } catch (const Error& err) {
        if (err.status == MA_EOOM && track_body_err) {
            // Check body errors before reporting MA_EOOM (ADR 0003/0005).
            MAExprFilterProjectParams cp = p;
            cp.flags |= MA_FP_FLAG_CHECK_ONLY;
            cp.has_status = MA_PROJECT_STATUS_ERRORS;
            for (size_t k = 0; k < plan.body_outputs.size(); ++k) {
                cp.outputs[k] = {0, 0, plan.body_outputs[k].src_reg, plan.body_outputs[k].out_type, 0u, 0u};
            }
            auto cstatus = scratch(context, 5u * sizeof(uint32_t), Fill::device_zero);
            Batch chk(context);
            if (!read_resources.empty()) chk.use(read_resources, MTL::ResourceUsageRead);
            chk.dispatch(kname, cp,
                         {bind_new(all_chunks, context), bind_new(selected_words, context),
                          bind_new(positions_u32, context), mask_bind, bind_new(cstatus, context)},
                         cb2_grid);
            chk.commit_and_wait();
            uint32_t cw[5]{};
            std::memcpy(cw, read(cstatus.get(), context).data, sizeof(cw));
            check_sink_status(cw, false, false, true);
        }
        throw;
    }

    std::vector<BufferPtr> out_vals(plan.body_outputs.size());
    std::vector<BufferPtr> out_valid(plan.body_outputs.size());
    std::vector<MTL::Buffer*> write_resources;
    for (size_t k = 0; k < plan.body_outputs.size(); ++k) {
        const auto& o = plan.body_outputs[k];
        const Fill vfill = (o.out_type == MA_PTYPE_BOOL) ? Fill::device_zero : Fill::device_unfilled;
        out_vals[k] = allocate_reserved(context, *reservation, ptype_value_bytes(o.out_type, selected), vfill);
        write_resources.push_back(resource(out_vals[k].get(), context));
        if (status_slot_for[k] >= 5u) {
            out_valid[k] = allocate_reserved(context, *reservation, bmp_bytes, Fill::device_zero);
            write_resources.push_back(resource(out_valid[k].get(), context));
            p.has_status |= MA_PROJECT_STATUS_NULL_CNT;
        }
        p.outputs[k] = {address(out_vals[k].get(), context),
                        out_valid[k] ? address(out_valid[k].get(), context) : ma_mutable_address{0},
                        o.src_reg, o.out_type, status_slot_for[k], 0u};
    }

    const uint32_t status_words_n = 5u + num_nullable;
    BufferPtr status_buf;
    if (track_body_err || num_nullable > 0) {
        status_buf = scratch(context, status_words_n * sizeof(uint32_t), Fill::device_zero);
    }
    const Binding chunks_bind = bind_new(all_chunks, context);
    const Binding status_bind = status_buf ? bind_new(status_buf, context) : chunks_bind;
    {
        Batch cb2(context);
        if (!read_resources.empty()) cb2.use(read_resources, MTL::ResourceUsageRead);
        if (!write_resources.empty()) {
            cb2.use(write_resources, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
        }
        cb2.dispatch(kname, p,
                     {chunks_bind, bind_new(selected_words, context), bind_new(positions_u32, context),
                      mask_bind, status_bind},
                     cb2_grid);
        cb2.commit_and_wait();
    }

    std::vector<uint32_t> sw(status_words_n, 0);
    if (status_buf) {
        std::memcpy(sw.data(), read(status_buf.get(), context).data, status_words_n * sizeof(uint32_t));
    }
    check_sink_status(sw.data(), false, false, track_body_err);

    FilterProjectSinkResult res;
    res.rows = selected;
    res.arrays.reserve(plan.body_outputs.size());
    for (size_t k = 0; k < plan.body_outputs.size(); ++k) {
        const uint64_t nulls = status_slot_for[k] >= 5u ? sw[status_slot_for[k]] : 0u;
        if (!nulls) out_valid[k].reset();
        res.arrays.push_back(result_array(context, plan.body_outputs[k].schema, static_cast<int64_t>(selected),
                                          static_cast<int64_t>(nulls), std::move(out_valid[k]),
                                          std::move(out_vals[k])));
    }
    record_gpu(context, 1, 0, 0, 0);
    return res;
}

// =============================================================================
// (b) expr_global_agg
// =============================================================================

std::optional<AggSinkResult> expr_global_agg(ma_context* context, uint64_t rows, const GlobalAggSinkPlan& plan) {
    if (plan.aggs.size() > MA_SINK_MAX_AGGS) return std::nullopt;
    require_gpu(context, rows);

    const size_t K = plan.aggs.size();
    const bool checked_sum = (plan.agg_overflow_mode == MA_OVERFLOW_CHECKED);

    auto make_scalar_result = [&](const std::vector<uint64_t>& vals, const std::vector<bool>& valids) {
        AggSinkResult res;
        res.num_rows = 1;
        res.agg_cols.reserve(K);
        for (size_t k = 0; k < K; ++k) {
            const auto& sp = plan.aggs[k];
            const bool is_bool = (sp.out_schema->layout.kind == LayoutKind::Boolean);
            const uint64_t wb = is_bool ? 1u : static_cast<uint64_t>(sp.out_schema->layout.byte_width);
            const bool is_null = !valids[k];
            const uint64_t bmp = is_null ? 1u : 0u;
            auto r = reserve(context, padded_capacity(wb, context) + (bmp ? padded_capacity(bmp, context) : 0));
            auto vb = allocate_reserved(context, r, wb, Fill::zero);
            auto nb = bmp ? allocate_reserved(context, r, bmp, Fill::zero) : nullptr;
            if (!is_null) {
                if (is_bool) {
                    if (vals[k] & 1ull) mutable_data(vb.get())[0] = 1u;
                } else {
                    std::memcpy(mutable_data(vb.get()), &vals[k], static_cast<size_t>(wb));
                }
            }
            res.agg_cols.push_back(make_column(
                context, result_array(context, sp.out_schema, 1, is_null ? 1 : 0, std::move(nb), std::move(vb))));
        }
        record_gpu(context, 1, 0, 0, 0);
        return res;
    };

    if (K == 0) {
        if (rows == 0) {
            record_gpu(context, 1, 0, 0, 0);
            return AggSinkResult{nullptr, {}, 1};
        }
        // Still run predicate error check if needed.
        if (!plan.has_pred || !plan.pred_can_error || plan.overflow_mode != MA_OVERFLOW_CHECKED) {
            record_gpu(context, 1, 0, 0, 0);
            return AggSinkResult{nullptr, {}, 1};
        }
    }

    if (rows == 0) {
        std::vector<uint64_t> vals(K, 0);
        std::vector<bool> valids(K, false);
        for (size_t k = 0; k < K; ++k) {
            const uint32_t sop = plan.aggs[k].sink_op;
            if (sop == MA_SINK_AGG_COUNT_ALL || sop == MA_SINK_AGG_COUNT_VALID ||
                sop == MA_SINK_AGG_SUM_SIGNED || sop == MA_SINK_AGG_SUM_UNSIGNED) {
                valids[k] = true;
            }
        }
        return make_scalar_result(vals, valids);
    }

    const uint64_t grid_groups = std::min<uint64_t>(groups(rows, MA_GPU_THREADS), 1024u);
    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;

    MAExprGlobalAggParams p{};
    p.rows = rows;
    p.num_inputs = static_cast<uint32_t>(plan.inputs.size());
    p.pred_num_insts = plan.has_pred ? plan.pred_num_insts : 0u;
    p.total_num_insts = static_cast<uint32_t>(plan.insts.size());
    p.pred_reg = plan.pred_reg;
    p.has_pred = plan.has_pred ? 1u : 0u;
    p.num_aggs = static_cast<uint32_t>(K);
    p.overflow_mode = plan.overflow_mode;
    const bool track_pred = plan.has_pred && plan.pred_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    const bool track_body = plan.body_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    p.has_status = (track_pred ? MA_SINK_STATUS_PRED_ERR : 0u) | (track_body ? MA_SINK_STATUS_BODY_ERR : 0u);
    uint32_t extra_reg = plan.has_pred ? plan.pred_reg : 0u;
    for (const auto& a : plan.aggs) {
        if (a.sink_op != MA_SINK_AGG_COUNT_ALL) extra_reg = std::max(extra_reg, a.src_reg);
    }
    p.num_regs = compute_sink_num_regs(plan.insts, extra_reg);
    p.grid_groups = static_cast<uint32_t>(grid_groups);
    for (size_t i = 0; i < plan.inputs.size(); ++i) {
        p.inputs[i] = append_sink_input(context, plan.inputs[i], chunk_vec, read_resources);
    }
    for (size_t i = 0; i < plan.insts.size(); ++i) {
        p.insts[i] = {plan.insts[i].imm, plan.insts[i].op_regs, plan.insts[i].types};
    }
    for (size_t k = 0; k < K; ++k) {
        const uint32_t aflags = plan.aggs[k].skip_nan ? MA_SINK_AGG_FLAG_SKIP_NAN : 0u;
        p.aggs[k] = {plan.aggs[k].sink_op, plan.aggs[k].src_reg, plan.aggs[k].ptype, aflags << 16};
    }

    auto all_chunks = upload_sink_chunks(context, chunk_vec);
    const uint64_t part_count = std::max<uint64_t>(1u, grid_groups * K);
    auto partials_buf = scratch(context, part_count * sizeof(MAGlobalAggPartial), Fill::device_unfilled);
    auto status_buf = scratch(context, 5u * sizeof(uint32_t), Fill::device_zero);

    const bool track_err = track_pred || track_body;
    const char* kname = pick_variant_5(p.num_regs, track_err,
                                       "ma_expr_global_agg_r4", "ma_expr_global_agg_r4_err",
                                       "ma_expr_global_agg_r8", "ma_expr_global_agg_r8_err",
                                       "ma_expr_global_agg");
    {
        Batch batch(context);
        if (!read_resources.empty()) batch.use(read_resources, MTL::ResourceUsageRead);
        batch.dispatch(kname, p,
                       {bind_new(all_chunks, context), bind_new(partials_buf, context), bind_new(status_buf, context)},
                       grid_groups);
        batch.commit_and_wait();
    }

    uint32_t sw[5]{};
    std::memcpy(sw, read(status_buf.get(), context).data, sizeof(sw));
    check_sink_status(sw, track_pred, false, track_body);

    if (K == 0) {
        record_gpu(context, 1, 0, 0, 0);
        return AggSinkResult{nullptr, {}, 1};
    }

    const auto* parts = reinterpret_cast<const MAGlobalAggPartial*>(read(partials_buf.get(), context).data);
    std::vector<uint64_t> out_vals(K, 0);
    std::vector<bool> out_valid(K, false);

    auto ord64 = [](uint64_t v, uint32_t pt) noexcept -> uint64_t {
        if (pt == MA_PTYPE_F64) return (v & 0x8000000000000000ull) ? ~v : (v ^ 0x8000000000000000ull);
        if (pt == MA_PTYPE_I64) return v ^ 0x8000000000000000ull;
        return v;
    };
    auto ord32 = [](uint64_t v, uint32_t pt) noexcept -> uint32_t {
        if (pt == MA_PTYPE_F32) {
            const auto b = static_cast<uint32_t>(v);
            return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
        }
        if (pt >= MA_PTYPE_I8 && pt <= MA_PTYPE_I32) {
            return static_cast<uint32_t>(static_cast<int32_t>(std::bit_cast<int64_t>(v))) ^ 0x80000000u;
        }
        return static_cast<uint32_t>(v);
    };

    for (size_t k = 0; k < K; ++k) {
        const auto& sp = plan.aggs[k];
        if (sp.sink_op == MA_SINK_AGG_COUNT_ALL) {
            uint64_t sum = 0;
            for (uint64_t g = 0; g < grid_groups; ++g) sum += parts[g * K + k].val_lo;
            out_vals[k] = sum;
            out_valid[k] = true;
        } else if (sp.sink_op == MA_SINK_AGG_COUNT_VALID) {
            uint64_t sum = 0;
            for (uint64_t g = 0; g < grid_groups; ++g) sum += parts[g * K + k].count;
            out_vals[k] = sum;
            out_valid[k] = true;
        } else if (sp.sink_op == MA_SINK_AGG_SUM_SIGNED || sp.sink_op == MA_SINK_AGG_MEAN_SIGNED) {
            unsigned __int128 acc_u = 0;
            uint64_t cnt = 0;
            for (uint64_t g = 0; g < grid_groups; ++g) {
                const auto& pt = parts[g * K + k];
                const unsigned __int128 lo_hi =
                    static_cast<unsigned __int128>(pt.val_lo) |
                    (static_cast<unsigned __int128>(pt.val_hi) << 64);
                acc_u += lo_hi;
                cnt += pt.count;
            }
            // Sign-extend 96-bit 2's complement sum to __int128.
            const unsigned __int128 mask96 = (static_cast<unsigned __int128>(1) << 96) - 1;
            acc_u &= mask96;
            if ((acc_u >> 95) & 1u) acc_u |= ~mask96;
            const __int128 acc = static_cast<__int128>(acc_u);
            if (sp.sink_op == MA_SINK_AGG_SUM_SIGNED) {
                if (checked_sum && (acc < INT64_MIN || acc > INT64_MAX)) {
                    throw Error(MA_EOVERFLOW, "int64 grouped sum overflow");
                }
                out_vals[k] = static_cast<uint64_t>(acc);
                out_valid[k] = true;
            } else if (cnt > 0) {
                const double mean = static_cast<double>(acc) / static_cast<double>(cnt);
                out_vals[k] = std::bit_cast<uint64_t>(mean);
                out_valid[k] = true;
            }
        } else if (sp.sink_op == MA_SINK_AGG_SUM_UNSIGNED || sp.sink_op == MA_SINK_AGG_MEAN_UNSIGNED) {
            unsigned __int128 acc = 0;
            uint64_t cnt = 0;
            for (uint64_t g = 0; g < grid_groups; ++g) {
                const auto& pt = parts[g * K + k];
                acc += static_cast<unsigned __int128>(pt.val_lo) |
                       (static_cast<unsigned __int128>(pt.val_hi) << 64);
                cnt += pt.count;
            }
            if (sp.sink_op == MA_SINK_AGG_SUM_UNSIGNED) {
                if (checked_sum && acc > UINT64_MAX) {
                    throw Error(MA_EOVERFLOW, "uint64 grouped sum overflow");
                }
                out_vals[k] = static_cast<uint64_t>(acc);
                out_valid[k] = true;
            } else if (cnt > 0) {
                const double mean = static_cast<double>(acc) / static_cast<double>(cnt);
                out_vals[k] = std::bit_cast<uint64_t>(mean);
                out_valid[k] = true;
            }
        } else if (sp.sink_op == MA_SINK_AGG_MIN || sp.sink_op == MA_SINK_AGG_MAX) {
            const bool want_max = (sp.sink_op == MA_SINK_AGG_MAX);
            bool has_nan = false, has_val = false;
            uint64_t best = 0;
            for (uint64_t g = 0; g < grid_groups; ++g) {
                const auto& pt = parts[g * K + k];
                if (pt.flags & 1u) has_nan = true;
                if (pt.flags & 2u) {
                    bool take = !has_val;
                    if (!take) {
                        if (ptype_is_w8(sp.ptype)) {
                            const uint64_t oc = ord64(pt.val_lo, sp.ptype);
                            const uint64_t ob = ord64(best, sp.ptype);
                            take = want_max ? (oc > ob) : (oc < ob);
                        } else {
                            const uint32_t oc = ord32(pt.val_lo, sp.ptype);
                            const uint32_t ob = ord32(best, sp.ptype);
                            take = want_max ? (oc > ob) : (oc < ob);
                        }
                    }
                    if (take) { best = pt.val_lo; has_val = true; }
                }
            }
            if (has_nan) {
                out_vals[k] = (sp.ptype == MA_PTYPE_F32) ? 0x7fc00000ull : 0x7ff8000000000000ull;
                out_valid[k] = true;
            } else if (has_val) {
                out_vals[k] = best;
                out_valid[k] = true;
            }
        } else { // FIRST / LAST
            const bool want_last = (sp.sink_op == MA_SINK_AGG_LAST);
            bool has_val = false;
            uint32_t best_row = 0;
            uint64_t best_val = 0;
            for (uint64_t g = 0; g < grid_groups; ++g) {
                const auto& pt = parts[g * K + k];
                if ((pt.flags & 2u) == 0u) continue;
                if (!has_val || (want_last ? (pt.val_hi > best_row) : (pt.val_hi < best_row))) {
                    best_row = pt.val_hi;
                    best_val = pt.val_lo;
                    has_val = true;
                }
            }
            if (has_val) {
                out_vals[k] = best_val;
                out_valid[k] = true;
            }
        }
    }

    return make_scalar_result(out_vals, out_valid);
}

// =============================================================================
// (c) expr_group_agg
// =============================================================================

std::optional<AggSinkResult> expr_group_agg(ma_context* context, uint64_t rows, const GroupAggSinkPlan& plan) {
    // Strictly require rows < UINT32_MAX so winner_row + 1u never wraps to 0u.
    if (rows >= UINT32_MAX || plan.aggs.size() > MA_SINK_MAX_AGGS) return std::nullopt;
    require_gpu(context, rows);
    if (rows == 0) {
        return empty_grouped_result(context, plan.key_schema, plan.aggs);
    }

    const SlotLayout layout = plan_slot_layout(plan.aggs);
    const uint64_t slot_bytes = uint64_t(layout.slot_words) * sizeof(uint32_t);

    const bool track_pred = plan.has_pred && plan.pred_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    const bool track_body = plan.body_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    const bool track_err = track_pred || track_body;
    const bool checked_sum = (plan.agg_overflow_mode == MA_OVERFLOW_CHECKED);

    uint32_t extra_reg = plan.key_reg;
    if (plan.has_pred) extra_reg = std::max(extra_reg, plan.pred_reg);
    for (const auto& a : plan.aggs) {
        if (a.sink_op != MA_SINK_AGG_COUNT_ALL) extra_reg = std::max(extra_reg, a.src_reg);
    }
    const uint32_t num_regs = compute_sink_num_regs(plan.insts, extra_reg);

    std::vector<MAChunk> chunk_vec;
    std::vector<MTL::Buffer*> read_resources;
    MAExprGroupAggParams p{};
    p.rows = static_cast<uint32_t>(rows);
    p.num_inputs = static_cast<uint32_t>(plan.inputs.size());
    p.pred_num_insts = plan.has_pred ? plan.pred_num_insts : 0u;
    p.total_num_insts = static_cast<uint32_t>(plan.insts.size());
    p.key_num_insts = plan.key_num_insts;
    p.pred_reg = plan.pred_reg;
    p.key_reg = plan.key_reg;
    p.key_ptype = plan.key_ptype;
    p.has_pred = plan.has_pred ? 1u : 0u;
    p.num_aggs = static_cast<uint32_t>(plan.aggs.size());
    p.overflow_mode = plan.overflow_mode;
    p.has_status = (track_pred ? MA_SINK_STATUS_PRED_ERR : 0u) | (track_body ? MA_SINK_STATUS_BODY_ERR : 0u);
    p.num_regs = num_regs;
    p.slot_words = layout.slot_words;
    p.local_slot_words = pack_local_words(layout);
    const uint32_t base_flags = (plan.drop_null_keys ? 0u : MA_GRP_FLAG_KEEP_NULL_KEYS) |
                                (layout.need_count ? MA_GRP_FLAG_NEED_COUNT : 0u) |
                                (layout.need_vmask ? MA_GRP_FLAG_NEED_VMASK : 0u);
    for (size_t i = 0; i < plan.inputs.size(); ++i) {
        p.inputs[i] = append_sink_input(context, plan.inputs[i], chunk_vec, read_resources);
    }
    for (size_t i = 0; i < plan.insts.size(); ++i) {
        p.insts[i] = {plan.insts[i].imm, plan.insts[i].op_regs, plan.insts[i].types};
    }
    for (size_t a = 0; a < plan.aggs.size(); ++a) p.aggs[a] = layout.descs[a];

    BufferPtr table;
    uint32_t final_slots = 0;
    bool ran_skip_pred = false;
    uint32_t status_out[5]{};

    // For pure filter + groupby(col).agg(col) (no post-filter compute ops, and key/agg
    // registers actually resolve to MA_POP_COLUMN rather than CSE'd predicate expressions),
    // the fused dense path wins strongly (~1.8x) on small dense keys (<= 256), whereas on
    // high cardinality (> dense_cap) unfused filter + specialized group_aggregate beats
    // generic bytecode hash_multi. Speculate dense with fast-abort (no HLL scan) and
    // return std::nullopt on retry so the caller runs the unfused GPU pipeline.
    std::array<uint32_t, MA_PROJECT_MAX_REGS> reg_col_inp{};
    reg_col_inp.fill(UINT32_MAX);
    uint32_t key_inp_idx = UINT32_MAX;
    bool body_is_pure_cols = true;
    const size_t pred_end = plan.has_pred ? plan.pred_num_insts : 0u;
    for (size_t i = 0; i < plan.insts.size(); ++i) {
        const uint32_t op = plan.insts[i].op_regs & 0xffu;
        const uint32_t dst = (plan.insts[i].op_regs >> 8) & 0x3fu;
        if (i >= pred_end && op != MA_POP_COLUMN) body_is_pure_cols = false;
        if (dst < MA_PROJECT_MAX_REGS) {
            reg_col_inp[dst] = (op == MA_POP_COLUMN && plan.insts[i].imm < plan.inputs.size())
                                   ? static_cast<uint32_t>(plan.insts[i].imm)
                                   : UINT32_MAX;
        }
        if (i + 1u == plan.key_num_insts && plan.key_reg < MA_PROJECT_MAX_REGS) {
            key_inp_idx = reg_col_inp[plan.key_reg];
        }
    }
    if (plan.key_reg >= MA_PROJECT_MAX_REGS || key_inp_idx >= plan.inputs.size() ||
        reg_col_inp[plan.key_reg] != key_inp_idx) {
        body_is_pure_cols = false;
    }
    for (const auto& a : plan.aggs) {
        if (a.sink_op != MA_SINK_AGG_COUNT_ALL &&
            (a.src_reg >= MA_PROJECT_MAX_REGS || reg_col_inp[a.src_reg] >= plan.inputs.size())) {
            body_is_pure_cols = false;
            break;
        }
    }
    const bool pure_filter_gb = plan.has_pred && body_is_pure_cols;
    const bool try_dense =
        layout.dense_cap > 0u &&
        ((plan.max_cardinality >= 1u && plan.max_cardinality <= layout.dense_cap) ||
         (plan.max_cardinality == 0u && layout.local_slot_words <= 8u));
    if (pure_filter_gb && !try_dense) return std::nullopt;
    const uint32_t dslots_cand =
        (try_dense && plan.max_cardinality >= 1u && plan.max_cardinality <= layout.dense_cap)
            ? static_cast<uint32_t>(plan.max_cardinality)
            : std::min<uint32_t>(layout.dense_cap, 256u);
    if (pure_filter_gb && try_dense && plan.max_cardinality == 0u && rows >= 4096u &&
        plan.inputs[key_inp_idx].column && plan.inputs[key_inp_idx].ptype == plan.key_ptype) {
        // Strictly non-blocking, zero-fill 64-row strided peek on the key column (only when
        // host_ready is already true, avoiding waits on producer/prior events and lazy host fills)
        // skips the doomed speculative dense CB on high-cardinality keys (e.g. g1k/g10k/g100k).
        const ChunkedView& kc = *plan.inputs[key_inp_idx].column;
        for (const auto& arr : *kc.chunks) {
            if (!arr || arr->length == 0) continue;
            if (arr->length >= 64 && arr->buffers.size() > 1 && arr->buffers[1] &&
                buffer_residency(arr->buffers[1].get()).host_ready) {
                const ma_buffer* vb = (!arr->buffers.empty() && arr->buffers[0]) ? arr->buffers[0].get() : nullptr;
                if (!vb || buffer_residency(vb).host_ready) {
                    const auto vview = read(arr->buffers[1].get(), context);
                    const auto mview = vb ? read(vb, context) : ReadView{};
                    const uint64_t len = static_cast<uint64_t>(arr->length);
                    const uint64_t elem_bytes = ptype_align(plan.key_ptype);
                    if (vview.data && vview.size >= len * elem_bytes &&
                        (!vb || (mview.data && mview.size >= (len + 7u) / 8u))) {
                        const uint8_t* vbytes = vview.data;
                        const uint8_t* mbytes = vb ? mview.data : nullptr;
                        const uint64_t step = len / 64u;
                        uint32_t valid_n = 0u;
                        uint32_t outside_n = 0u;
                        for (uint64_t s = 0; s < 64u; ++s) {
                            const uint64_t r = s * step;
                            if (mbytes && (((mbytes[r >> 3] >> (r & 7u)) & 1u) == 0u)) continue;
                            uint64_t kv = 0;
                            switch (plan.key_ptype) {
                            case MA_PTYPE_I8: { int8_t x; std::memcpy(&x, vbytes + r, 1); kv = static_cast<uint64_t>(int64_t{x}); break; }
                            case MA_PTYPE_I16: { int16_t x; std::memcpy(&x, vbytes + r * 2, 2); kv = static_cast<uint64_t>(int64_t{x}); break; }
                            case MA_PTYPE_I32: { int32_t x; std::memcpy(&x, vbytes + r * 4, 4); kv = static_cast<uint64_t>(int64_t{x}); break; }
                            case MA_PTYPE_I64: { int64_t x; std::memcpy(&x, vbytes + r * 8, 8); kv = static_cast<uint64_t>(x); break; }
                            case MA_PTYPE_U8: { uint8_t x; std::memcpy(&x, vbytes + r, 1); kv = x; break; }
                            case MA_PTYPE_U16: { uint16_t x; std::memcpy(&x, vbytes + r * 2, 2); kv = x; break; }
                            case MA_PTYPE_U32: { uint32_t x; std::memcpy(&x, vbytes + r * 4, 4); kv = x; break; }
                            case MA_PTYPE_U64: { uint64_t x; std::memcpy(&x, vbytes + r * 8, 8); kv = x; break; }
                            default: valid_n = 0u; s = 64u; continue;
                            }
                            ++valid_n;
                            if (kv >= dslots_cand) ++outside_n;
                        }
                        if (valid_n >= 16u && outside_n * 2u >= valid_n) return std::nullopt;
                    }
                }
            }
            break;
        }
    }

    try {
        auto all_chunks = upload_sink_chunks(context, chunk_vec);
        BufferPtr hll;
        if (!pure_filter_gb) {
            hll = scratch(context, MA_EXPR_HLL_REGS * sizeof(uint32_t), Fill::device_zero);
        }
        auto retry = scratch(context, sizeof(uint32_t), Fill::device_zero);
        auto status_buf = scratch(context, 5u * sizeof(uint32_t), Fill::device_zero);
        const Binding chunks_bind = bind_new(all_chunks, context);

        bool dense_succeeded = false;
        bool have_hll = false;
        BufferPtr selected_words;

        if (try_dense) {
            const uint32_t dslots = (plan.max_cardinality >= 1u && plan.max_cardinality <= layout.dense_cap)
                                        ? static_cast<uint32_t>(plan.max_cardinality)
                                        : std::min<uint32_t>(layout.dense_cap, 256u);
            auto dtable = scratch(context, (uint64_t(dslots) + 1u) * slot_bytes, Fill::device_zero);
            p.slots = dslots;
            p.flags = base_flags | (pure_filter_gb ? 0u : MA_GRP_FLAG_RECORD_HLL_ON_RETRY);
            const char* dk = pick_variant_5(num_regs, track_err,
                                            "ma_expr_group_dense_r4", "ma_expr_group_dense_r4_err",
                                            "ma_expr_group_dense_r8", "ma_expr_group_dense_r8_err",
                                            "ma_expr_group_dense");
            {
                Batch b(context);
                if (!read_resources.empty()) b.use(read_resources, MTL::ResourceUsageRead);
                const Binding retry_bind = bind_new(retry, context);
                const Binding hll_bind = hll ? bind_new(hll, context) : retry_bind;
                b.dispatch(dk, p,
                           {chunks_bind, bind_new(dtable, context), retry_bind,
                            hll_bind, bind_new(status_buf, context)},
                           groups(rows, MA_EXPR_GROUP_TILE));
                b.commit_and_wait();
            }
            if (!word(retry, context)) {
                table = std::move(dtable);
                final_slots = dslots;
                std::memcpy(status_out, read(status_buf.get(), context).data, sizeof(status_out));
                dense_succeeded = true;
            } else {
                if (pure_filter_gb) return std::nullopt;
                have_hll = true;
            }
        }

        if (!dense_succeeded) {
            if (!have_hll) {
                const bool want_words = plan.has_pred;
                if (want_words) {
                    const uint64_t nw = (rows + 31u) / 32u;
                    selected_words = scratch(context, nw * sizeof(uint32_t), Fill::device_unfilled);
                }
                p.flags = base_flags | (want_words ? MA_GRP_FLAG_WRITE_WORDS : 0u);
                const char* hk = num_regs <= 4u ? "ma_expr_group_hll_sketch_r4"
                               : num_regs <= 8u ? "ma_expr_group_hll_sketch_r8"
                                                : "ma_expr_group_hll_sketch";
                const uint64_t nw = (rows + 31u) / 32u;
                const uint64_t sgrid = std::min<uint64_t>(groups(nw * 32u, MA_GPU_THREADS), 1024u);
                const Binding wbind = selected_words ? bind_new(selected_words, context) : chunks_bind;
                {
                    Batch b(context);
                    if (!read_resources.empty()) b.use(read_resources, MTL::ResourceUsageRead);
                    b.dispatch(hk, p, {chunks_bind, bind_new(hll, context), wbind, bind_new(status_buf, context)},
                               sgrid);
                    b.commit_and_wait();
                }
                if (track_pred) {
                    uint32_t pw[5]{};
                    std::memcpy(pw, read(status_buf.get(), context).data, sizeof(pw));
                    check_sink_status(pw, true, false, false);
                }
            }

            const double est = estimate_hll_cardinality(
                reinterpret_cast<const uint32_t*>(read(hll.get(), context).data));
            hll.reset();

            constexpr double kMaxHashGroups = 2000000.0;
            if (est > kMaxHashGroups) return std::nullopt;

            const uint64_t max_bytes = std::min<uint64_t>(available_headroom_bytes(context) / 2u, 256ull << 20);
            constexpr uint64_t kMaxSlots = 4ull << 20;
            uint64_t target = std::bit_ceil(std::max<uint64_t>(256u, static_cast<uint64_t>(std::ceil(est * 2.5 + 32.0))));
            if (target > kMaxSlots || (target + 1u) * slot_bytes > max_bytes) return std::nullopt;

            const bool use_words = (selected_words != nullptr);
            const bool skip_pred = use_words && plan.body_self_contained;
            ran_skip_pred = skip_pred;
            p.flags = base_flags | (use_words ? MA_GRP_FLAG_USE_WORDS : 0u) |
                      (skip_pred ? MA_GRP_FLAG_SKIP_PRED_ON_WORDS : 0u);
            const char* mk = pick_variant_5(num_regs, track_err,
                                            "ma_expr_group_hash_multi_r4", "ma_expr_group_hash_multi_r4_err",
                                            "ma_expr_group_hash_multi_r8", "ma_expr_group_hash_multi_r8_err",
                                            "ma_expr_group_hash_multi");
            const Binding wbind = selected_words ? bind_new(selected_words, context) : chunks_bind;

            bool succeeded = false;
            for (int attempt = 0; attempt < 2; ++attempt) {
                if (target > kMaxSlots || (target + 1u) * slot_bytes > max_bytes) break;
                final_slots = static_cast<uint32_t>(target);
                table = scratch(context, (uint64_t(final_slots) + 1u) * slot_bytes, Fill::device_zero);
                p.slots = final_slots;
                p.probe_limit = std::min<uint32_t>(final_slots, 4096u);
                {
                    Batch b(context);
                    b.fill(retry.get(), 0, sizeof(uint32_t), 0);
                    b.fill(status_buf.get(), 0, 5u * sizeof(uint32_t), 0);
                    if (!read_resources.empty()) b.use(read_resources, MTL::ResourceUsageRead);
                    b.dispatch(mk, p,
                               {chunks_bind, wbind, bind_new(table, context),
                                bind_new(retry, context), bind_new(status_buf, context)},
                               groups(rows, MA_GPU_THREADS));
                    b.commit_and_wait();
                }
                if (!word(retry, context)) {
                    std::memcpy(status_out, read(status_buf.get(), context).data, sizeof(status_out));
                    succeeded = true;
                    break;
                }
                table.reset();
                target *= 2u;
            }
            if (!succeeded) return std::nullopt;
        }
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return std::nullopt;
        throw;
    }

    check_sink_status(status_out, track_pred && !ran_skip_pred, false, track_body);

    HostRowEvaluator eval;
    if (layout.has_w8_minmax) {
        eval.insts = &plan.insts;
        eval.pc_begin = ran_skip_pred ? plan.pred_num_insts : 0u;
        eval.inputs.reserve(plan.inputs.size());
        for (const auto& inp : plan.inputs) {
            eval.inputs.push_back(resolve_host_chunks(context, *inp.column, inp.ptype, false));
        }
    }
    return finish_expr_hash_slots(context, table, final_slots, layout, plan.key_ptype, plan.key_schema,
                                  plan.aggs, plan.sorted_order, plan.drop_null_keys, checked_sum,
                                  plan.max_cardinality, layout.has_w8_minmax ? &eval : nullptr);
}

// =============================================================================
// (d) star_expr_agg
// =============================================================================

std::optional<AggSinkResult> star_expr_agg(ma_context* context, uint64_t fact_rows, uint64_t dim_rows,
                                           const StarExprAggSinkPlan& plan) {
    // Strictly require < UINT32_MAX so winner_row + 1u and ~uint(row) are nonzero.
    if (fact_rows >= UINT32_MAX || dim_rows >= UINT32_MAX || plan.aggs.size() > MA_SINK_MAX_AGGS)
        return std::nullopt;
    require_gpu(context, std::max(fact_rows, dim_rows));

    const SlotLayout layout = plan_slot_layout(plan.aggs);
    const uint64_t slot_bytes = uint64_t(layout.slot_words) * sizeof(uint32_t);
    const uint32_t dense_slots = layout.dense_cap;

    const bool track_pred = plan.has_pred && plan.pred_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    const bool track_body = plan.body_can_error && (plan.overflow_mode == MA_OVERFLOW_CHECKED);
    const bool track_err = track_pred || track_body;
    const bool checked_sum = (plan.agg_overflow_mode == MA_OVERFLOW_CHECKED);

    uint32_t extra_reg = plan.has_pred ? plan.pred_reg : 0u;
    for (const auto& a : plan.aggs) {
        if (a.sink_op != MA_SINK_AGG_COUNT_ALL) extra_reg = std::max(extra_reg, a.src_reg);
    }
    const uint32_t num_regs = compute_sink_num_regs(plan.insts, extra_reg);

    std::vector<MTL::Buffer*> resources;
    const auto dim_table = make_table(context, arrays_of(*plan.dim_key->chunks), plan.dim_key->offsets->data(),
                                      ptype_align(plan.dim_key_ptype), resources);
    const auto reg_table = make_table(context, arrays_of(*plan.dim_region->chunks), plan.dim_region->offsets->data(),
                                      ptype_align(plan.region_ptype), resources);

    const uint32_t dim_nulls = count_chunked_nulls(*plan.dim_key);
    MALeftLookupParams lookup{};
    lookup.probe_rows = fact_rows;
    lookup.build_rows = dim_rows;
    lookup.dense_slots = dim_rows;
    lookup.build_chunks = dim_table.count;
    lookup.key_width = ptype_width(plan.dim_key_ptype);
    lookup.match_nulls = plan.match_nulls ? 1u : 0u;
    lookup.build_nulls = dim_nulls;

    MAStarExprAggParams p{};
    p.lookup = lookup;
    p.region_chunks = reg_table.count;
    p.fact_key_ptype = plan.fact_key_ptype;
    p.dim_key_ptype = plan.dim_key_ptype;
    p.region_ptype = plan.region_ptype;
    p.join_kind = plan.join_kind;
    p.dense_region_limit = dense_slots;
    const uint32_t base_flags = (plan.drop_null_keys ? 0u : MA_STAR_EXPR_FLAG_KEEP_NULL_KEYS) |
                                (layout.need_count ? MA_STAR_EXPR_FLAG_NEED_COUNT : 0u) |
                                (layout.need_vmask ? MA_STAR_EXPR_FLAG_NEED_VMASK : 0u) |
                                (plan.uses_dim_payload ? MA_STAR_EXPR_FLAG_USES_DIM_PAYLOAD : 0u);
    p.flags = base_flags;

    BufferPtr index;
    bool tagged_inline = false;
    bool dim_has_outside = false;
    bool dim_has_dense = true;
    double dim_hll_est = 0.0;

    // Build and validate unique dimension index even when fact_rows == 0.
    if (dim_rows > 0) {
        if (plan.match_nulls && dim_nulls > 1u) {
            throw Error(MA_ENOTSUP, "duplicate right join key for unique build");
        }
        bool need_sorted = (dim_rows >= (uint64_t{1} << 31));
        if (!need_sorted) {
            index = scratch(context, dim_rows * sizeof(uint32_t), Fill::device_zero);
            auto state = scratch(context, (2u + MA_EXPR_HLL_REGS) * sizeof(uint32_t), Fill::device_zero);
            {
                Batch b(context);
                b.use(resources);
                b.dispatch("ma_star_expr_build_dense", p,
                           {bind_new(dim_table.entries, context), bind_new(reg_table.entries, context),
                            bind_new(index, context), bind_new(state, context)},
                           groups(dim_rows, MA_GPU_THREADS));
                b.commit_and_wait();
            }
            const auto* st_words = reinterpret_cast<const uint32_t*>(read(state.get(), context).data);
            const uint32_t sflags = st_words[0];
            if (sflags & MA_GPU_ERROR_REPEAT) {
                throw Error(MA_ENOTSUP, "duplicate right join key for unique build");
            }
            if (!(sflags & MA_GPU_ERROR_RANGE)) {
                p.lookup.null_row_plus_one = plan.match_nulls ? st_words[1] : 0u;
                tagged_inline = !plan.uses_dim_payload;
                if (sflags & MA_STAR_DIM_HAS_OUTSIDE) {
                    dim_has_outside = true;
                    dim_has_dense = (sflags & MA_STAR_DIM_HAS_DENSE) != 0u;
                    dim_hll_est = estimate_hll_cardinality(st_words + 2u);
                }
            } else {
                index.reset();
                need_sorted = true;
            }
        }
        if (need_sorted && dim_rows <= (uint64_t{1} << 30) &&
            (p.lookup.key_width == 4u || p.lookup.key_width == 8u)) {
            const uint64_t hslots = std::max<uint64_t>(16u, std::bit_ceil(dim_rows * 2u));
            const size_t slot_sz = (p.lookup.key_width == 4u) ? sizeof(MAUniqueHashSlot32)
                                                              : sizeof(MAUniqueHashSlot64);
            try {
                index = scratch(context, cpu::multiply(hslots, slot_sz, "star expr hash index overflow"),
                                Fill::device_zero);
                auto hstate = scratch(context, 2u * sizeof(uint32_t), Fill::device_zero);
                p.lookup.dense_slots = hslots;
                p.lookup.index_mode = (p.lookup.key_width == 4u) ? MA_LOOKUP_INDEX_HASH32
                                                                 : MA_LOOKUP_INDEX_HASH64;
                {
                    Batch b(context);
                    b.use(resources);
                    b.dispatch(p.lookup.key_width == 4u ? "ma_lookup_build_hash32" : "ma_lookup_build_hash64",
                               p.lookup,
                               {bind_new(dim_table.entries, context), bind_new(index, context),
                                bind_new(hstate, context)},
                               groups(dim_rows, MA_GPU_THREADS));
                    b.commit_and_wait();
                }
                const auto* hwords = reinterpret_cast<const uint32_t*>(read(hstate.get(), context).data);
                if (hwords[0] & MA_GPU_ERROR_REPEAT) {
                    throw Error(MA_ENOTSUP, "duplicate right join key for unique build");
                }
                p.lookup.null_row_plus_one = plan.match_nulls ? hwords[1] : 0u;
                tagged_inline = false;
                need_sorted = false;
            } catch (const Error& err) {
                if (err.status != MA_EOOM) throw;
                index.reset();
                p.lookup.dense_slots = dim_rows;
                p.lookup.index_mode = MA_LOOKUP_INDEX_DENSE;
            }
        }
        if (need_sorted) {
            p.lookup.dense_slots = dim_rows;
            p.lookup.index_mode = MA_LOOKUP_INDEX_SORTED;
            std::vector<Key> keys{{rows_of(*plan.dim_key), spec_of(*plan.dim_key->schema), plan.dim_key->schema.get()}};
            index = sort_indices(context, keys, dim_rows, MA_NULLS_AT_END);
            auto cstate = scratch(context, sizeof(uint32_t), Fill::device_zero);
            {
                Batch b(context);
                b.use(resources);
                b.dispatch("ma_lookup_check_sorted", p.lookup,
                           {bind_new(dim_table.entries, context), bind_new(index, context),
                            bind_new(cstate, context)},
                           groups(dim_rows, MA_GPU_THREADS));
                b.commit_and_wait();
            }
            if (word(cstate, context) & MA_GPU_ERROR_REPEAT) {
                throw Error(MA_ENOTSUP, "duplicate right join key for unique build");
            }
            if (plan.match_nulls && dim_nulls == 1u) {
                uint64_t null_pos = 0;
                std::memcpy(&null_pos, read(index.get(), context).data + (dim_rows - 1u) * sizeof(uint64_t),
                            sizeof(uint64_t));
                p.lookup.null_row_plus_one = static_cast<uint32_t>(null_pos + 1u);
            }
        }
    } else {
        index = scratch(context, sizeof(uint32_t), Fill::device_zero);
    }

    if (fact_rows == 0) {
        return empty_grouped_result(context, plan.region_out_schema, plan.aggs);
    }

    const auto fact_table = make_table(context, arrays_of(*plan.fact_key->chunks), plan.fact_key->offsets->data(),
                                       ptype_align(plan.fact_key_ptype), resources);
    p.lookup.probe_chunks = fact_table.count;
    p.num_inputs = static_cast<uint32_t>(plan.inputs.size());
    p.pred_num_insts = plan.has_pred ? plan.pred_num_insts : 0u;
    p.total_num_insts = static_cast<uint32_t>(plan.insts.size());
    p.pred_reg = plan.pred_reg;
    p.has_pred = plan.has_pred ? 1u : 0u;
    p.num_aggs = static_cast<uint32_t>(plan.aggs.size());
    p.overflow_mode = plan.overflow_mode;
    p.has_status = (track_pred ? MA_SINK_STATUS_PRED_ERR : 0u) | (track_body ? MA_SINK_STATUS_BODY_ERR : 0u);
    p.num_regs = num_regs;
    p.slot_words = layout.slot_words;
    p.local_slot_words = pack_local_words(layout);
    const uint32_t run_flags = base_flags | (tagged_inline ? MA_STAR_EXPR_FLAG_TAGGED_INLINE : 0u);

    std::vector<MAChunk> chunk_vec;
    for (size_t i = 0; i < plan.inputs.size(); ++i) {
        p.inputs[i] = append_sink_input(context, plan.inputs[i], chunk_vec, resources);
    }
    for (size_t i = 0; i < plan.insts.size(); ++i) {
        p.insts[i] = {plan.insts[i].imm, plan.insts[i].op_regs, plan.insts[i].types};
    }
    for (size_t a = 0; a < plan.aggs.size(); ++a) p.aggs[a] = layout.descs[a];

    auto all_chunks = upload_sink_chunks(context, chunk_vec);
    auto status_buf = scratch(context, 5u * sizeof(uint32_t), Fill::device_zero);

    constexpr double kStarDimHllGate = 65536.0;
    const uint64_t max_bytes = std::min<uint64_t>(available_headroom_bytes(context) / 2u, 256ull << 20);
    const uint64_t max_groups = std::min(fact_rows, std::max<uint64_t>(dim_rows, 1u));
    const uint64_t maximum = std::min<uint64_t>(
        std::max<uint64_t>(512u, std::bit_ceil(std::min<uint64_t>(2u * max_groups, uint64_t{1} << 23))),
        uint64_t{1} << 22);

    bool use_dense = (dense_slots > 0u);
    uint32_t cur_slots = dense_slots;
    uint32_t probe_cap = 64u;
    if (!use_dense || (dim_has_outside && dim_hll_est <= kStarDimHllGate)) {
        use_dense = false;
        const double est = dim_has_outside ? dim_hll_est : 256.0;
        cur_slots = static_cast<uint32_t>(std::min(maximum, star_slots_for_est(est, dense_slots, dim_has_dense)));
        probe_cap = 4096u;
    }

    const char* dk = pick_variant_5(num_regs, track_err,
                                    "ma_star_expr_dense_r4", "ma_star_expr_dense_r4_err",
                                    "ma_star_expr_dense_r8", "ma_star_expr_dense_r8_err",
                                    "ma_star_expr_dense");
    const char* sk = pick_variant_5(num_regs, track_err,
                                    "ma_star_expr_sparse_r4", "ma_star_expr_sparse_r4_err",
                                    "ma_star_expr_sparse_r8", "ma_star_expr_sparse_r8_err",
                                    "ma_star_expr_sparse");

    BufferPtr table;
    uint32_t status_out[5]{};
    try {
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (!use_dense && (uint64_t(cur_slots) + 1u) * slot_bytes > max_bytes) return std::nullopt;
            table = scratch(context, (uint64_t(cur_slots) + 1u) * slot_bytes, Fill::device_zero);
            const uint64_t retry_words = use_dense ? (1u + MA_EXPR_HLL_REGS) : 1u;
            auto retry = scratch(context, retry_words * sizeof(uint32_t), Fill::device_zero);
            if (attempt > 0) {
                Batch zb(context);
                zb.fill(status_buf.get(), 0, 5u * sizeof(uint32_t), 0);
                zb.commit_and_wait();
            }
            p.slots = cur_slots;
            p.probe_limit = (cur_slots >= maximum) ? cur_slots : std::min(cur_slots, probe_cap);
            p.flags = run_flags | (use_dense ? MA_STAR_EXPR_FLAG_RECORD_HLL_ON_RETRY : 0u);
            {
                Batch b(context);
                b.use(resources);
                b.dispatch(use_dense ? dk : sk, p,
                           {bind_new(all_chunks, context), bind_new(fact_table.entries, context),
                            bind_new(dim_table.entries, context), bind_new(reg_table.entries, context),
                            bind_new(index, context), bind_new(table, context),
                            bind_new(retry, context), bind_new(status_buf, context)},
                           groups(fact_rows, use_dense ? MA_EXPR_GROUP_TILE : MA_GPU_THREADS));
                b.commit_and_wait();
            }
            if (!word(retry, context)) {
                std::memcpy(status_out, read(status_buf.get(), context).data, sizeof(status_out));
                break;
            }
            table.reset();
            if (!use_dense && cur_slots >= maximum) return std::nullopt;
            if (use_dense) {
                const auto* hll_regs = reinterpret_cast<const uint32_t*>(read(retry.get(), context).data) + 1u;
                const double est = estimate_hll_cardinality(hll_regs);
                cur_slots = static_cast<uint32_t>(std::min(maximum, star_slots_for_est(est, dense_slots, true)));
                probe_cap = 4096u;
                use_dense = false;
            } else {
                cur_slots = static_cast<uint32_t>(std::min(maximum, uint64_t(cur_slots) * 4u));
            }
        }
        if (!table) return std::nullopt;
    } catch (const Error& err) {
        if (err.status == MA_EOOM) return std::nullopt;
        throw;
    }

    check_sink_status(status_out, track_pred, false, track_body);

    HostRowEvaluator eval;
    if (layout.has_w8_minmax) {
        eval.insts = &plan.insts;
        eval.pc_begin = 0u;
        eval.inputs.reserve(plan.inputs.size());
        for (const auto& inp : plan.inputs) {
            eval.inputs.push_back(resolve_host_chunks(context, *inp.column, inp.ptype, inp.is_dim));
        }
        if (plan.uses_dim_payload && dim_rows > 0) {
            eval.probe_dim = true;
            eval.dim_index_mode = p.lookup.index_mode;
            eval.dim_unsigned = ptype_is_unsigned(plan.dim_key_ptype);
            eval.dim_dense_slots = p.lookup.dense_slots;
            eval.dim_nonnull_count = dim_rows - dim_nulls;
            eval.dim_null_row_plus_one = p.lookup.null_row_plus_one;
            eval.fact_keys = resolve_host_chunks(context, *plan.fact_key, plan.fact_key_ptype, false);
            if (eval.dim_index_mode == MA_LOOKUP_INDEX_SORTED) {
                eval.dim_keys = resolve_host_chunks(context, *plan.dim_key, plan.dim_key_ptype, true);
                eval.sorted_order = reinterpret_cast<const uint64_t*>(read(index.get(), context).data);
            } else if (eval.dim_index_mode == MA_LOOKUP_INDEX_HASH32 ||
                       eval.dim_index_mode == MA_LOOKUP_INDEX_HASH64) {
                eval.hash_index = read(index.get(), context).data;
            } else {
                eval.dense_index = reinterpret_cast<const uint32_t*>(read(index.get(), context).data);
            }
        }
    }

    return finish_expr_hash_slots(context, table, cur_slots, layout, plan.region_ptype, plan.region_out_schema,
                                  plan.aggs, plan.sorted_order, plan.drop_null_keys, checked_sum,
                                  plan.max_cardinality, layout.has_w8_minmax ? &eval : nullptr);
}

} // namespace ma::detail::gpu
