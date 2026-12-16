#ifndef MA_PROJECT_EVAL_H
#define MA_PROJECT_EVAL_H
#ifdef __METAL_VERSION__

#include "ma_msl.h"
#include "project.h"
#include "expr_sinks.h"

static inline bool ma_proj_is_unsigned(uint t) { return t >= MA_PTYPE_U8 && t <= MA_PTYPE_U64; }
static inline bool ma_proj_is_float(uint t) { return t == MA_PTYPE_F32 || t == MA_PTYPE_F64; }

static inline uint ma_canon_f32(uint u) {
    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
}

static inline ulong ma_canon_f64(ulong u) {
    return (u & 0x7ffffffffffffffful) > 0x7ff0000000000000ul ? 0x7ff8000000000000ul : u;
}

static inline ulong ma_norm_int_reg(ulong bits, uint t) {
    switch (t) {
    case MA_PTYPE_BOOL: return bits & 1ul;
    case MA_PTYPE_I8:   return as_type<ulong>(long(char(uchar(bits))));
    case MA_PTYPE_I16:  return as_type<ulong>(long(short(ushort(bits))));
    case MA_PTYPE_I32:  return as_type<ulong>(long(int(uint(bits))));
    case MA_PTYPE_I64:  return bits;
    case MA_PTYPE_U8:   return ulong(uchar(bits));
    case MA_PTYPE_U16:  return ulong(ushort(bits));
    case MA_PTYPE_U32:  return ulong(uint(bits));
    default:            return bits;
    }
}

static inline void ma_proj_store_bitmap_word(device uchar* dst, ulong byte_first, ulong byte_count, uint vote) {
    if (byte_first + 4ul <= byte_count &&
        ((reinterpret_cast<uintptr_t>(dst + byte_first) & uintptr_t(3u)) == 0u)) {
        *(device uint*)(dst + byte_first) = vote;
        return;
    }
    for (uint b = 0u; b < 4u && byte_first + b < byte_count; ++b)
        dst[byte_first + b] = uchar((vote >> (b * 8u)) & 0xffu);
}

static inline bool ma_proj_valid(device const MAChunk* chunks, uint count, ulong row, thread uint& ci, thread ulong& local) {
    if (!count) return false;
    ci = count == 1u ? 0u : ma_find(chunks, count, row);
    device const MAChunk& chunk = chunks[ci];
    local = row - chunk.first;
    return !chunk.validity || ma_bit(chunk.validity, local);
}

static inline ulong ma_proj_load_reg(device const MAChunk& chunk, ulong local, uint t) {
    switch (t) {
    case MA_PTYPE_BOOL: return ma_bit(chunk.values, local) ? 1ul : 0ul;
    case MA_PTYPE_I8:   return as_type<ulong>(long(((device const char*)chunk.values)[local]));
    case MA_PTYPE_I16:  return as_type<ulong>(long(((device const short*)chunk.values)[local]));
    case MA_PTYPE_I32:  return as_type<ulong>(long(((device const int*)chunk.values)[local]));
    case MA_PTYPE_I64:  return ((device const ulong*)chunk.values)[local];
    case MA_PTYPE_U8:   return ulong(((device const uchar*)chunk.values)[local]);
    case MA_PTYPE_U16:  return ulong(((device const ushort*)chunk.values)[local]);
    case MA_PTYPE_U32:  return ulong(((device const uint*)chunk.values)[local]);
    case MA_PTYPE_U64:  return ((device const ulong*)chunk.values)[local];
    case MA_PTYPE_F32:  return ulong(((device const uint*)chunk.values)[local]);
    case MA_PTYPE_F64:  return ((device const ulong*)chunk.values)[local];
    default:            return 0ul;
    }
}

static inline ulong ma_reg_to_f64_bits(ulong bits, uint t) {
    if (t == MA_PTYPE_F64) return bits;
    if (t == MA_PTYPE_F32) return ma_f32_to_f64_bits(uint(bits));
    if (t == MA_PTYPE_BOOL || ma_proj_is_unsigned(t)) return ma_u64_to_f64_bits(bits);
    return ma_i64_to_f64_bits(as_type<long>(bits));
}

static inline uint ma_reg_to_f32_bits(ulong bits, uint t) {
    if (t == MA_PTYPE_F32) return uint(bits);
    if (t == MA_PTYPE_F64) return ma_f64_to_f32_bits(bits);
    if (t == MA_PTYPE_BOOL || ma_proj_is_unsigned(t)) return ma_u64_to_f32_bits(bits);
    return ma_i64_to_f32_bits(as_type<long>(bits));
}

static inline ulong ma_convert_promoted(ulong bits, uint src_t, uint out_t) {
    if (src_t == out_t) return bits;
    if (out_t == MA_PTYPE_F64) return ma_canon_f64(ma_reg_to_f64_bits(bits, src_t));
    if (out_t == MA_PTYPE_F32) return ulong(ma_canon_f32(ma_reg_to_f32_bits(bits, src_t)));
    return bits;
}

static inline ulong ma_f64_trunc_i64(ulong bits, bool checked, ushort err_tok, thread ushort& dst_err) {
    if (bits == 0xc3e0000000000000ul) return 0x8000000000000000ul;
    const bool neg = (bits >> 63) != 0ul;
    const uint exp = uint((bits >> 52) & 0x7fful);
    const ulong frac = bits & 0x000ffffffffffffful;
    if (exp >= 1086u) {
        if (checked) dst_err = min(dst_err, err_tok);
        return 0ul;
    }
    if (exp < 1023u) return 0ul;
    const uint p = exp - 1023u;
    const ulong sig = (1ul << 52) | frac;
    const ulong mag = p >= 52u ? (sig << (p - 52u)) : (sig >> (52u - p));
    return neg ? (0ul - mag) : mag;
}

static inline bool ma_f32_cmp(uint a_bits, uint b_bits, uint op) {
    const uint a_abs = a_bits & 0x7fffffffu;
    const uint b_abs = b_bits & 0x7fffffffu;
    if (a_abs > 0x7f800000u || b_abs > 0x7f800000u) return op == MA_POP_NE;
    const uint an = a_abs == 0u ? 0u : a_bits;
    const uint bn = b_abs == 0u ? 0u : b_bits;
    const int ak = (an >> 31) ? ~as_type<int>(a_abs) : as_type<int>(a_abs);
    const int bk = (bn >> 31) ? ~as_type<int>(b_abs) : as_type<int>(b_abs);
    switch (op) {
    case MA_POP_EQ: return ak == bk;
    case MA_POP_NE: return ak != bk;
    case MA_POP_LT: return ak < bk;
    case MA_POP_LE: return ak <= bk;
    case MA_POP_GT: return ak > bk;
    default:        return ak >= bk;
    }
}

static inline bool ma_f64_cmp(ulong a_bits, ulong b_bits, uint op) {
    const ulong a_abs = a_bits & 0x7ffffffffffffffful;
    const ulong b_abs = b_bits & 0x7ffffffffffffffful;
    if (a_abs > 0x7ff0000000000000ul || b_abs > 0x7ff0000000000000ul) return op == MA_POP_NE;
    const ulong an = a_abs == 0ul ? 0ul : a_bits;
    const ulong bn = b_abs == 0ul ? 0ul : b_bits;
    const long ak = (an >> 63) ? ~as_type<long>(a_abs) : as_type<long>(a_abs);
    const long bk = (bn >> 63) ? ~as_type<long>(b_abs) : as_type<long>(b_abs);
    switch (op) {
    case MA_POP_EQ: return ak == bk;
    case MA_POP_NE: return ak != bk;
    case MA_POP_LT: return ak < bk;
    case MA_POP_LE: return ak <= bk;
    case MA_POP_GT: return ak > bk;
    default:        return ak >= bk;
    }
}

static inline bool ma_proj_signed_fits(long v, uint out_type) {
    switch (out_type) {
    case MA_PTYPE_I8:  return v >= -128l && v <= 127l;
    case MA_PTYPE_I16: return v >= -32768l && v <= 32767l;
    case MA_PTYPE_I32: return v >= -2147483648l && v <= 2147483647l;
    default:           return true;
    }
}

static inline bool ma_proj_unsigned_fits(ulong v, uint out_type) {
    switch (out_type) {
    case MA_PTYPE_U8:  return v <= 255ul;
    case MA_PTYPE_U16: return v <= 65535ul;
    case MA_PTYPE_U32: return v <= 4294967295ul;
    default:           return true;
    }
}

static inline long ma_proj_signed_min(uint out_type) {
    switch (out_type) {
    case MA_PTYPE_I8:  return -128l;
    case MA_PTYPE_I16: return -32768l;
    case MA_PTYPE_I32: return -2147483648l;
    default:           return (-9223372036854775807l - 1l);
    }
}

static inline void ma_proj_write_scalar(device uchar* out_values, ulong row, uint out_type, ulong bits) {
    switch (out_type) {
    case MA_PTYPE_I8:
    case MA_PTYPE_U8:  out_values[row] = uchar(bits); break;
    case MA_PTYPE_I16:
    case MA_PTYPE_U16: ((device ushort*)out_values)[row] = ushort(bits); break;
    case MA_PTYPE_I32:
    case MA_PTYPE_U32:
    case MA_PTYPE_F32: ((device uint*)out_values)[row] = uint(bits); break;
    case MA_PTYPE_I64:
    case MA_PTYPE_U64:
    case MA_PTYPE_F64: ((device ulong*)out_values)[row] = bits; break;
    default: break;
    }
}

// Switch-indexed scalar GPR register files eliminate 160 B/thread alloca spills
// for common 1..4 and 5..8 register expression graphs.
template <bool TrackErr>
struct MARegFile4 {
    ulong b0, b1, b2, b3;
    ulong errs;
    uint valid;

    inline void init(uint) {
        b0 = 0ul; b1 = 0ul; b2 = 0ul; b3 = 0ul;
        errs = 0xfffffffffffffffful;
        valid = 0u;
    }
    inline ulong get_b(uint r) const {
        switch (r) {
        case 0u: return b0;
        case 1u: return b1;
        case 2u: return b2;
        default: return b3;
        }
    }
    inline void set_b(uint r, ulong v) {
        switch (r) {
        case 0u: b0 = v; break;
        case 1u: b1 = v; break;
        case 2u: b2 = v; break;
        default: b3 = v; break;
        }
    }
    inline ushort get_e(uint r) const {
        if (!TrackErr) return 0xffffu;
        return ushort((errs >> ((r & 3u) * 16u)) & 0xfffful);
    }
    inline void set_e(uint r, ushort e) {
        if (!TrackErr) return;
        const uint sh = (r & 3u) * 16u;
        errs = (errs & ~(0xfffful << sh)) | (ulong(e) << sh);
    }
};

template <bool TrackErr>
struct MARegFile8 {
    ulong b0, b1, b2, b3, b4, b5, b6, b7;
    ulong e_lo, e_hi;
    uint valid;

    inline void init(uint) {
        b0 = 0ul; b1 = 0ul; b2 = 0ul; b3 = 0ul;
        b4 = 0ul; b5 = 0ul; b6 = 0ul; b7 = 0ul;
        e_lo = 0xfffffffffffffffful;
        e_hi = 0xfffffffffffffffful;
        valid = 0u;
    }
    inline ulong get_b(uint r) const {
        switch (r) {
        case 0u: return b0;
        case 1u: return b1;
        case 2u: return b2;
        case 3u: return b3;
        case 4u: return b4;
        case 5u: return b5;
        case 6u: return b6;
        default: return b7;
        }
    }
    inline void set_b(uint r, ulong v) {
        switch (r) {
        case 0u: b0 = v; break;
        case 1u: b1 = v; break;
        case 2u: b2 = v; break;
        case 3u: b3 = v; break;
        case 4u: b4 = v; break;
        case 5u: b5 = v; break;
        case 6u: b6 = v; break;
        default: b7 = v; break;
        }
    }
    inline ushort get_e(uint r) const {
        if (!TrackErr) return 0xffffu;
        const ulong w = (r < 4u) ? e_lo : e_hi;
        return ushort((w >> ((r & 3u) * 16u)) & 0xfffful);
    }
    inline void set_e(uint r, ushort e) {
        if (!TrackErr) return;
        const uint sh = (r & 3u) * 16u;
        if (r < 4u) e_lo = (e_lo & ~(0xfffful << sh)) | (ulong(e) << sh);
        else        e_hi = (e_hi & ~(0xfffful << sh)) | (ulong(e) << sh);
    }
};

struct MARegFile16 {
    ulong bits[MA_PROJECT_MAX_REGS];
    ushort err[MA_PROJECT_MAX_REGS];
    uint valid;

    inline void init(uint num_regs) {
        valid = 0u;
        const uint n = (num_regs > 0u && num_regs < MA_PROJECT_MAX_REGS) ? num_regs : MA_PROJECT_MAX_REGS;
        for (uint r = 0u; r < n; ++r) {
            bits[r] = 0ul;
            err[r] = 0xffffu;
        }
    }
    inline ulong get_b(uint r) const { return bits[r]; }
    inline void set_b(uint r, ulong v) { bits[r] = v; }
    inline ushort get_e(uint r) const { return err[r]; }
    inline void set_e(uint r, ushort e) { err[r] = e; }
};

template <typename RegFile, bool TrackErr, bool AllowDimRow = false, bool AllowForceNull = false>
static inline void ma_eval_ssa_range(ulong row, ulong dim_row, bool dim_matched, bool force_cols_null,
                                     uint pc_begin, uint pc_end, bool checked_arg,
                                     device const MAChunk* all_chunks,
                                     constant MAProjectInputDesc* inputs,
                                     constant MAProjectInst* insts,
                                     thread RegFile& rf) {
    const bool checked = TrackErr && checked_arg;

    for (uint pc = pc_begin; pc < pc_end; ++pc) {
        const MAProjectInst inst = insts[pc];
        const uint op    = inst.op_regs & 0xffu;
        const uint dst   = (inst.op_regs >> 8) & 0x3fu;
        const uint r0    = (inst.op_regs >> 14) & 0x3fu;
        const uint r1    = (inst.op_regs >> 20) & 0x3fu;
        const uint r2    = (inst.op_regs >> 26) & 0x3fu;
        const uint out_t = inst.types & 0xffu;
        const uint t0    = (inst.types >> 8) & 0xffu;
        const uint t1    = (inst.types >> 16) & 0xffu;
        const uint t2    = (inst.types >> 24) & 0xffu;

        bool valid = false;
        ulong out_bits = 0ul;
        ushort dst_err = 0xffffu;
        const ushort div0_tok = ushort(pc << 1);
        const ushort ovf_tok  = ushort((pc << 1) | 1u);

        if (op == MA_POP_COLUMN) {
            if (!AllowForceNull || !force_cols_null) {
                const MAProjectInputDesc inp = inputs[uint(inst.imm)];
                const bool is_dim = AllowDimRow && ((inp.reserved & MA_PROJECT_INPUT_DIM) != 0u);
                if (!is_dim || dim_matched) {
                    const ulong eff_row = is_dim ? dim_row : row;
                    device const MAChunk* ch = all_chunks + inp.chunk_offset;
                    uint ci = 0u;
                    ulong loc = 0ul;
                    if (ma_proj_valid(ch, inp.chunk_count, eff_row, ci, loc)) {
                        valid = true;
                        if (inp.ptype != MA_PTYPE_VALIDITY_ONLY) {
                            out_bits = ma_proj_load_reg(ch[ci], loc, inp.ptype);
                        }
                    }
                }
            }
        } else if (op == MA_POP_SCALAR_I64 || op == MA_POP_SCALAR_F64 || op == MA_POP_SCALAR_BOOL) {
            valid = true;
            out_bits = op == MA_POP_SCALAR_BOOL ? (inst.imm & 1ul) : inst.imm;
        } else if (op == MA_POP_IS_NULL || op == MA_POP_IS_VALID) {
            dst_err = rf.get_e(r0);
            if (!TrackErr || dst_err == 0xffffu) {
                const bool lv = ((rf.valid >> r0) & 1u) != 0u;
                valid = true;
                out_bits = (op == MA_POP_IS_NULL) ? (lv ? 0ul : 1ul) : (lv ? 1ul : 0ul);
            }
        } else if (op == MA_POP_IF_ELSE) {
            dst_err = rf.get_e(r0);
            if ((!TrackErr || dst_err == 0xffffu) && ((rf.valid >> r0) & 1u) != 0u) {
                const bool cond = rf.get_b(r0) != 0ul;
                const uint br = cond ? r1 : r2;
                const uint bt = cond ? t1 : t2;
                dst_err = rf.get_e(br);
                if ((!TrackErr || dst_err == 0xffffu) && ((rf.valid >> br) & 1u) != 0u) {
                    valid = true;
                    out_bits = ma_convert_promoted(rf.get_b(br), bt, out_t);
                }
            }
        } else if (op == MA_POP_COALESCE) {
            dst_err = rf.get_e(r0);
            if (!TrackErr || dst_err == 0xffffu) {
                if (((rf.valid >> r0) & 1u) != 0u) {
                    valid = true;
                    out_bits = ma_convert_promoted(rf.get_b(r0), t0, out_t);
                } else {
                    dst_err = rf.get_e(r1);
                    if ((!TrackErr || dst_err == 0xffffu) && ((rf.valid >> r1) & 1u) != 0u) {
                        valid = true;
                        out_bits = ma_convert_promoted(rf.get_b(r1), t1, out_t);
                    }
                }
            }
        } else if (op == MA_POP_AND || op == MA_POP_OR) {
            dst_err = TrackErr ? min(rf.get_e(r0), rf.get_e(r1)) : ushort(0xffffu);
            if (!TrackErr || dst_err == 0xffffu) {
                const bool lv = ((rf.valid >> r0) & 1u) != 0u;
                const bool rv = ((rf.valid >> r1) & 1u) != 0u;
                const bool lb = lv && (rf.get_b(r0) != 0ul);
                const bool rb = rv && (rf.get_b(r1) != 0ul);
                if (op == MA_POP_AND) {
                    if ((lv && !lb) || (rv && !rb)) { valid = true; out_bits = 0ul; }
                    else if (lv && rv) { valid = true; out_bits = 1ul; }
                } else {
                    if ((lv && lb) || (rv && rb)) { valid = true; out_bits = 1ul; }
                    else if (lv && rv) { valid = true; out_bits = 0ul; }
                }
            }
        } else if (op == MA_POP_NEG || op == MA_POP_NOT || op == MA_POP_CAST_I64 ||
                   op == MA_POP_CAST_F64 || op == MA_POP_CAST_BOOL ||
                   op == MA_POP_CAST_INT32 || op == MA_POP_CAST_FLOAT32) {
            dst_err = rf.get_e(r0);
            if ((!TrackErr || dst_err == 0xffffu) && ((rf.valid >> r0) & 1u) != 0u) {
                valid = true;
                const ulong v0 = rf.get_b(r0);
                if (op == MA_POP_NOT) {
                    out_bits = (v0 == 0ul) ? 1ul : 0ul;
                } else if (op == MA_POP_NEG) {
                    if (out_t == MA_PTYPE_F64) {
                        out_bits = v0 ^ 0x8000000000000000ul;
                    } else if (out_t == MA_PTYPE_F32) {
                        out_bits = ulong(uint(v0) ^ 0x80000000u);
                    } else {
                        const long a = as_type<long>(v0);
                        if (checked && a == ma_proj_signed_min(out_t)) dst_err = min(dst_err, ovf_tok);
                        out_bits = ma_norm_int_reg(0ul - as_type<ulong>(a), out_t);
                    }
                } else if (op == MA_POP_CAST_BOOL) {
                    if (t0 == MA_PTYPE_F64) out_bits = ((v0 & 0x7ffffffffffffffful) != 0ul) ? 1ul : 0ul;
                    else if (t0 == MA_PTYPE_F32) out_bits = ((uint(v0) & 0x7fffffffu) != 0u) ? 1ul : 0ul;
                    else out_bits = (v0 != 0ul) ? 1ul : 0ul;
                } else if (op == MA_POP_CAST_I64) {
                    if (ma_proj_is_float(t0)) {
                        out_bits = ma_f64_trunc_i64(ma_reg_to_f64_bits(v0, t0), checked, ovf_tok, dst_err);
                    } else if (t0 == MA_PTYPE_U64) {
                        if (checked && v0 > 9223372036854775807ul) dst_err = min(dst_err, ovf_tok);
                        out_bits = v0;
                    } else {
                        out_bits = v0;
                    }
                } else if (op == MA_POP_CAST_INT32) {
                    if (ma_proj_is_float(t0)) {
                        ushort trunc_err = 0xffffu;
                        const long tv = as_type<long>(ma_f64_trunc_i64(ma_reg_to_f64_bits(v0, t0), true, ovf_tok, trunc_err));
                        if (trunc_err != 0xffffu || tv < -2147483648l || tv > 2147483647l) {
                            if (checked) dst_err = min(dst_err, ovf_tok);
                            out_bits = 0ul;
                        } else {
                            out_bits = as_type<ulong>(tv);
                        }
                    } else if (ma_proj_is_unsigned(t0)) {
                        if (v0 > 2147483647ul && checked) dst_err = min(dst_err, ovf_tok);
                        out_bits = ma_norm_int_reg(v0, MA_PTYPE_I32);
                    } else {
                        const long s = as_type<long>(v0);
                        if ((s < -2147483648l || s > 2147483647l) && checked) dst_err = min(dst_err, ovf_tok);
                        out_bits = ma_norm_int_reg(v0, MA_PTYPE_I32);
                    }
                } else if (op == MA_POP_CAST_FLOAT32) {
                    out_bits = ulong(ma_canon_f32(ma_reg_to_f32_bits(v0, t0)));
                } else { // MA_POP_CAST_F64
                    out_bits = ma_canon_f64(ma_reg_to_f64_bits(v0, t0));
                }
            }
        } else {
            // Binary arithmetic and comparisons.
            dst_err = TrackErr ? min(rf.get_e(r0), rf.get_e(r1)) : ushort(0xffffu);
            if ((!TrackErr || dst_err == 0xffffu) && ((rf.valid >> r0) & 1u) != 0u && ((rf.valid >> r1) & 1u) != 0u) {
                valid = true;
                const ulong v0 = rf.get_b(r0);
                const ulong v1 = rf.get_b(r1);
                if (op >= MA_POP_EQ && op <= MA_POP_GE) {
                    bool cmp = false;
                    if (t2 == MA_PTYPE_F64) {
                        cmp = ma_f64_cmp(ma_reg_to_f64_bits(v0, t0), ma_reg_to_f64_bits(v1, t1), op);
                    } else if (t2 == MA_PTYPE_F32) {
                        cmp = ma_f32_cmp(ma_reg_to_f32_bits(v0, t0), ma_reg_to_f32_bits(v1, t1), op);
                    } else if (t2 == MA_PTYPE_U64 || t2 == MA_PTYPE_BOOL) {
                        switch (op) {
                        case MA_POP_EQ: cmp = v0 == v1; break;
                        case MA_POP_NE: cmp = v0 != v1; break;
                        case MA_POP_LT: cmp = v0 < v1; break;
                        case MA_POP_LE: cmp = v0 <= v1; break;
                        case MA_POP_GT: cmp = v0 > v1; break;
                        default:        cmp = v0 >= v1; break;
                        }
                    } else {
                        const long a = as_type<long>(v0);
                        const long b = as_type<long>(v1);
                        switch (op) {
                        case MA_POP_EQ: cmp = a == b; break;
                        case MA_POP_NE: cmp = a != b; break;
                        case MA_POP_LT: cmp = a < b; break;
                        case MA_POP_LE: cmp = a <= b; break;
                        case MA_POP_GT: cmp = a > b; break;
                        default:        cmp = a >= b; break;
                        }
                    }
                    out_bits = cmp ? 1ul : 0ul;
                } else if (out_t == MA_PTYPE_F64) {
                    const ulong a = ma_reg_to_f64_bits(v0, t0);
                    const ulong b = ma_reg_to_f64_bits(v1, t1);
                    ulong r = 0ul;
                    switch (op) {
                    case MA_POP_ADD: r = ma_f64_add(a, b); break;
                    case MA_POP_SUB: r = ma_f64_sub(a, b); break;
                    case MA_POP_MUL: r = ma_f64_mul(a, b); break;
                    default:         r = ma_f64_div(a, b); break;
                    }
                    out_bits = ma_canon_f64(r);
                } else if (out_t == MA_PTYPE_F32) {
                    const uint a = ma_reg_to_f32_bits(v0, t0);
                    const uint b = ma_reg_to_f32_bits(v1, t1);
                    uint r = 0u;
                    switch (op) {
                    case MA_POP_ADD: r = ma_f32_add_ieee(a, b); break;
                    case MA_POP_SUB: r = ma_f32_sub_ieee(a, b); break;
                    case MA_POP_MUL: r = ma_f32_mul_ieee(a, b); break;
                    default:         r = ma_f32_div_ieee(a, b); break;
                    }
                    out_bits = ulong(ma_canon_f32(r));
                } else if (ma_proj_is_unsigned(out_t)) {
                    const ulong a = v0;
                    const ulong b = v1;
                    ulong r = 0ul;
                    bool ovf = false;
                    if (op == MA_POP_ADD) {
                        r = a + b;
                        ovf = (r < a) || !ma_proj_unsigned_fits(r, out_t);
                    } else if (op == MA_POP_SUB) {
                        r = a - b;
                        ovf = (a < b) || !ma_proj_unsigned_fits(r, out_t);
                    } else if (op == MA_POP_MUL) {
                        r = a * b;
                        ovf = (mulhi(a, b) != 0ul) || !ma_proj_unsigned_fits(r, out_t);
                    } else {
                        if (b == 0ul) {
                            if (checked) dst_err = min(dst_err, div0_tok);
                            valid = false;
                        } else {
                            r = a / b;
                        }
                    }
                    if (checked && ovf) dst_err = min(dst_err, ovf_tok);
                    out_bits = valid ? ma_norm_int_reg(r, out_t) : 0ul;
                } else {
                    const long a = as_type<long>(v0);
                    const long b = as_type<long>(v1);
                    long r = 0l;
                    bool ovf = false;
                    if (op == MA_POP_ADD) {
                        r = as_type<long>(as_type<ulong>(a) + as_type<ulong>(b));
                        ovf = (((a ^ r) & (b ^ r)) < 0l) || !ma_proj_signed_fits(r, out_t);
                    } else if (op == MA_POP_SUB) {
                        r = as_type<long>(as_type<ulong>(a) - as_type<ulong>(b));
                        ovf = (((a ^ b) & (a ^ r)) < 0l) || !ma_proj_signed_fits(r, out_t);
                    } else if (op == MA_POP_MUL) {
                        r = as_type<long>(as_type<ulong>(a) * as_type<ulong>(b));
                        ovf = (mulhi(a, b) != (r >> 63)) || !ma_proj_signed_fits(r, out_t);
                    } else {
                        if (b == 0l) {
                            if (checked) dst_err = min(dst_err, div0_tok);
                            valid = false;
                        } else if (a == ma_proj_signed_min(out_t) && b == -1l) {
                            if (checked) ovf = true;
                            r = a;
                        } else {
                            r = a / b;
                        }
                    }
                    if (checked && ovf) dst_err = min(dst_err, ovf_tok);
                    out_bits = valid ? ma_norm_int_reg(as_type<ulong>(r), out_t) : 0ul;
                }
            }
        }

        if (TrackErr && dst_err != 0xffffu) valid = false;
        rf.set_e(dst, dst_err);
        if (valid) {
            rf.valid |= (1u << dst);
            rf.set_b(dst, out_bits);
        } else {
            rf.valid &= ~(1u << dst);
            rf.set_b(dst, 0ul);
        }
    }
}

template <typename RegFile, bool TrackErr>
static inline void ma_eval_ssa(ulong row, uint num_insts, uint num_regs, bool checked_arg,
                               device const MAChunk* all_chunks,
                               constant MAProjectInputDesc* inputs,
                               constant MAProjectInst* insts,
                               thread RegFile& rf) {
    rf.init(num_regs);
    ma_eval_ssa_range<RegFile, TrackErr, false, false>(row, 0ul, false, false, 0u, num_insts, checked_arg,
                                                       all_chunks, inputs, insts, rf);
}

#endif // __METAL_VERSION__
#endif // MA_PROJECT_EVAL_H
