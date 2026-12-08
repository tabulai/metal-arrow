// Vectorized multi-output SSA expression evaluation, fused filter word
// generation, predicate counting, and specialized register-only binary kernels
// over MAChunk tables.
#include "ma_msl.h"
#include "project.h"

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

template <typename RegFile, bool TrackErr>
static inline void ma_eval_ssa(ulong row, uint num_insts, uint num_regs, bool checked_arg,
                               device const MAChunk* all_chunks,
                               constant MAProjectInputDesc* inputs,
                               constant MAProjectInst* insts,
                               thread RegFile& rf) {
    const bool checked = TrackErr && checked_arg;
    rf.init(num_regs);

    for (uint pc = 0; pc < num_insts; ++pc) {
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
            const MAProjectInputDesc inp = inputs[uint(inst.imm)];
            device const MAChunk* ch = all_chunks + inp.chunk_offset;
            uint ci = 0u;
            ulong loc = 0ul;
            if (ma_proj_valid(ch, inp.chunk_count, row, ci, loc)) {
                valid = true;
                if (inp.ptype != MA_PTYPE_VALIDITY_ONLY) {
                    out_bits = ma_proj_load_reg(ch[ci], loc, inp.ptype);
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
static inline void ma_project_fused_impl(constant MAProjectFusedParams& p,
                                         device const MAChunk* all_chunks,
                                         device atomic_uint* status_words,
                                         threadgroup uint* partials,
                                         uint gid,
                                         uint tid,
                                         ushort lane,
                                         ushort group) {
    const ulong row = ulong(gid);
    const bool in_range = row < p.rows;
    const bool checked = p.overflow_mode == 0u;

    RegFile rf;
    rf.valid = 0u;
    ushort row_err = 0xffffu;

    if (in_range) {
        ma_eval_ssa<RegFile, TrackErr>(row, p.num_insts, p.num_regs, checked, all_chunks, p.inputs, p.insts, rf);
        if (TrackErr) {
            for (uint k = 0; k < p.num_outputs; ++k)
                row_err = min(row_err, rf.get_e(p.outputs[k].src_reg));
        }
    }

    const ulong word_row = (ulong(gid) / 32ul) * 32ul;
    const ulong byte_count = (p.rows + 7ul) / 8ul;
    const ulong byte_first = (ulong(gid) / 32ul) * 4ul;
    const uint active_mask = (word_row < p.rows)
        ? ((p.rows - word_row >= 32ul) ? 0xffffffffu : ((1u << uint(p.rows - word_row)) - 1u))
        : 0u;
    const bool count_nulls = (p.has_status & MA_PROJECT_STATUS_NULL_CNT) != 0u;

    for (uint k = 0; k < p.num_outputs; ++k) {
        const MAProjectOutputDesc out = p.outputs[k];
        const bool valid = in_range && (((rf.valid >> out.src_reg) & 1u) != 0u);
        const ulong bits = valid ? rf.get_b(out.src_reg) : 0ul;

        if (out.out_type == MA_PTYPE_BOOL) {
            const uint bool_vote = uint(ulong(simd_ballot(valid && (bits != 0ul))));
            if (lane == 0 && word_row < p.rows) {
                ma_proj_store_bitmap_word(out.values, byte_first, byte_count, bool_vote);
            }
        } else if (in_range) {
            ma_proj_write_scalar(out.values, row, out.out_type, bits);
        }

        if (out.validity != nullptr) {
            const uint valid_vote = uint(ulong(simd_ballot(valid)));
            uint simd_nulls = 0u;
            if (lane == 0 && word_row < p.rows) {
                ma_proj_store_bitmap_word(out.validity, byte_first, byte_count, valid_vote);
                simd_nulls = popcount((~valid_vote) & active_mask);
            }
            if (count_nulls && out.status_slot >= 3u) {
                if (lane == 0) partials[group] = simd_nulls;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint total = 0u;
                    for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) total += partials[g];
                    if (total) atomic_fetch_add_explicit(&status_words[out.status_slot], total, memory_order_relaxed);
                }
                if (k + 1u < p.num_outputs) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS)) {
        const uint inv_row = in_range ? ~uint(row) : 0u;
        const uint max_div0 = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);
        const uint max_ovf  = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);
        if (lane == 0 && word_row < p.rows) {
            if (max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r4(constant MAProjectFusedParams& p [[buffer(0)]],
                                device const MAChunk* all_chunks [[buffer(1)]],
                                device atomic_uint* status_words [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile4<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r4_err(constant MAProjectFusedParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device atomic_uint* status_words [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile4<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r8(constant MAProjectFusedParams& p [[buffer(0)]],
                                device const MAChunk* all_chunks [[buffer(1)]],
                                device atomic_uint* status_words [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile8<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused_r8_err(constant MAProjectFusedParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device atomic_uint* status_words [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile8<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_fused(constant MAProjectFusedParams& p [[buffer(0)]],
                             device const MAChunk* all_chunks [[buffer(1)]],
                             device atomic_uint* status_words [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_project_fused_impl<MARegFile16, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

template <typename RegFile, bool TrackErr>
static inline void ma_expr_filter_words_impl(constant MAExprFilterParams& p,
                                             device const MAChunk* all_chunks,
                                             device uint* words,
                                             device ulong* counts,
                                             device uchar* mask_validity,
                                             device atomic_uint* status_words,
                                             device const MAChunk* null_cols,
                                             device atomic_uint* null_counts,
                                             threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS],
                                             uint gid,
                                             uint tid,
                                             ushort lane,
                                             ushort group) {
    const ulong row = ulong(gid);
    const bool in_range = row < p.rows;

    RegFile rf;
    rf.valid = 0u;
    ushort row_err = 0xffffu;
    bool pred_valid = false;
    bool pred_true = false;

    if (in_range) {
        ma_eval_ssa<RegFile, TrackErr>(row, p.num_insts, p.num_regs, p.overflow_mode == 0u,
                                       all_chunks, p.inputs, p.insts, rf);
        row_err = TrackErr ? rf.get_e(p.pred_reg) : ushort(0xffffu);
        pred_valid = (!TrackErr || row_err == 0xffffu) && (((rf.valid >> p.pred_reg) & 1u) != 0u);
        pred_true = pred_valid && (rf.get_b(p.pred_reg) != 0ul);
    }

    const bool keep = in_range && (pred_valid ? pred_true : (p.emit_nulls != 0u));
    const uint bits = uint(ulong(simd_ballot(keep)));
    const bool need_valid_vote = (p.write_mask_validity != 0u) ||
                                 (p.inline_null_cols != 0u && p.emit_nulls != 0u);
    const uint valid_vote = need_valid_vote ? uint(ulong(simd_ballot(in_range && pred_valid))) : bits;

    uint max_div0 = 0u, max_ovf = 0u, max_null = 0u;
    if (p.has_status != 0u) {
        const uint inv_row = in_range ? ~uint(row) : 0u;
        if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS)) {
            max_div0 = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);
            max_ovf  = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);
        }
        if (p.has_status & MA_PROJECT_STATUS_NULL_EMIT) {
            max_null = simd_max((in_range && (!TrackErr || row_err == 0xffffu) && !pred_valid) ? inv_row : 0u);
        }
    }

    const ulong w = ulong(gid) / 32ul;
    const ulong first_row = w * 32ul;
    const ulong byte_count = (p.rows + 7ul) / 8ul;
    const ulong byte_first = w * 4ul;
    if (lane == 0) {
        if (first_row < p.rows) {
            words[w] = bits;
            counts[w] = ulong(popcount(bits));
            if (p.write_mask_validity != 0u) {
                ma_proj_store_bitmap_word(mask_validity, byte_first, byte_count, valid_vote);
            }
            if (TrackErr && max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (TrackErr && max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
            if (max_null) atomic_fetch_max_explicit(&status_words[2], max_null, memory_order_relaxed);
            for (uint m = 0u; m < p.inline_null_cols; ++m) {
                const uint col_v = ma_filter_valid_word(null_cols[m].validity, byte_first, byte_count);
                tg_nulls[m][group] = popcount(bits & ~(valid_vote & col_v));
            }
        } else {
            for (uint m = 0u; m < p.inline_null_cols; ++m) tg_nulls[m][group] = 0u;
        }
    }
    if (p.inline_null_cols != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.inline_null_cols) {
            uint total = 0u;
            for (uint g = 0u; g < MA_GPU_SIMD_GROUPS; ++g) total += tg_nulls[tid][g];
            if (total) atomic_fetch_add_explicit(&null_counts[tid], total, memory_order_relaxed);
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r4(constant MAExprFilterParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device uint* words [[buffer(2)]],
                                    device ulong* counts [[buffer(3)]],
                                    device uchar* mask_validity [[buffer(4)]],
                                    device atomic_uint* status_words [[buffer(5)]],
                                    device const MAChunk* null_cols [[buffer(6)]],
                                    device atomic_uint* null_counts [[buffer(7)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile4<false>, false>(p, all_chunks, words, counts, mask_validity, status_words,
                                                        null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r4_err(constant MAExprFilterParams& p [[buffer(0)]],
                                        device const MAChunk* all_chunks [[buffer(1)]],
                                        device uint* words [[buffer(2)]],
                                        device ulong* counts [[buffer(3)]],
                                        device uchar* mask_validity [[buffer(4)]],
                                        device atomic_uint* status_words [[buffer(5)]],
                                        device const MAChunk* null_cols [[buffer(6)]],
                                        device atomic_uint* null_counts [[buffer(7)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile4<true>, true>(p, all_chunks, words, counts, mask_validity, status_words,
                                                      null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r8(constant MAExprFilterParams& p [[buffer(0)]],
                                    device const MAChunk* all_chunks [[buffer(1)]],
                                    device uint* words [[buffer(2)]],
                                    device ulong* counts [[buffer(3)]],
                                    device uchar* mask_validity [[buffer(4)]],
                                    device atomic_uint* status_words [[buffer(5)]],
                                    device const MAChunk* null_cols [[buffer(6)]],
                                    device atomic_uint* null_counts [[buffer(7)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile8<false>, false>(p, all_chunks, words, counts, mask_validity, status_words,
                                                        null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words_r8_err(constant MAExprFilterParams& p [[buffer(0)]],
                                        device const MAChunk* all_chunks [[buffer(1)]],
                                        device uint* words [[buffer(2)]],
                                        device ulong* counts [[buffer(3)]],
                                        device uchar* mask_validity [[buffer(4)]],
                                        device atomic_uint* status_words [[buffer(5)]],
                                        device const MAChunk* null_cols [[buffer(6)]],
                                        device atomic_uint* null_counts [[buffer(7)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile8<true>, true>(p, all_chunks, words, counts, mask_validity, status_words,
                                                      null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_filter_words(constant MAExprFilterParams& p [[buffer(0)]],
                                 device const MAChunk* all_chunks [[buffer(1)]],
                                 device uint* words [[buffer(2)]],
                                 device ulong* counts [[buffer(3)]],
                                 device uchar* mask_validity [[buffer(4)]],
                                 device atomic_uint* status_words [[buffer(5)]],
                                 device const MAChunk* null_cols [[buffer(6)]],
                                 device atomic_uint* null_counts [[buffer(7)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_nulls[4][MA_GPU_SIMD_GROUPS];
    ma_expr_filter_words_impl<MARegFile16, true>(p, all_chunks, words, counts, mask_validity, status_words,
                                                 null_cols, null_counts, tg_nulls, gid, tid, lane, group);
}

template <typename RegFile, bool TrackErr>
static inline void ma_expr_count_impl(constant MAExprFilterParams& p,
                                      device const MAChunk* all_chunks,
                                      device atomic_uint* status_words,
                                      threadgroup uint* partials,
                                      uint gid,
                                      uint tid,
                                      ushort lane,
                                      ushort group) {
    const bool checked = p.overflow_mode == 0u;
    const ulong stride = ulong(p.grid_groups) * MA_GPU_THREADS;
    uint selected = 0u;
    uint local_div0 = 0u;
    uint local_ovf = 0u;

    RegFile rf;
    for (ulong row = ulong(gid); row < p.rows; row += stride) {
        ma_eval_ssa<RegFile, TrackErr>(row, p.num_insts, p.num_regs, checked, all_chunks, p.inputs, p.insts, rf);
        const ushort row_err = TrackErr ? rf.get_e(p.pred_reg) : ushort(0xffffu);
        if (TrackErr && row_err != 0xffffu) {
            const uint inv_row = ~uint(row);
            if ((row_err & 1u) == 0u) local_div0 = max(local_div0, inv_row);
            else local_ovf = max(local_ovf, inv_row);
        } else if (((rf.valid >> p.pred_reg) & 1u) != 0u && rf.get_b(p.pred_reg) != 0ul) {
            ++selected;
        }
    }

    ma_add_count(selected, partials, &status_words[2], tid, lane, group);

    if (TrackErr && (p.has_status & MA_PROJECT_STATUS_ERRORS)) {
        const uint max_div0 = simd_max(local_div0);
        const uint max_ovf  = simd_max(local_ovf);
        if (lane == 0) {
            if (max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
        }
    }
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r4(constant MAExprFilterParams& p [[buffer(0)]],
                             device const MAChunk* all_chunks [[buffer(1)]],
                             device atomic_uint* status_words [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile4<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r4_err(constant MAExprFilterParams& p [[buffer(0)]],
                                 device const MAChunk* all_chunks [[buffer(1)]],
                                 device atomic_uint* status_words [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile4<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r8(constant MAExprFilterParams& p [[buffer(0)]],
                             device const MAChunk* all_chunks [[buffer(1)]],
                             device atomic_uint* status_words [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile8<false>, false>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count_r8_err(constant MAExprFilterParams& p [[buffer(0)]],
                                 device const MAChunk* all_chunks [[buffer(1)]],
                                 device atomic_uint* status_words [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile8<true>, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_expr_count(constant MAExprFilterParams& p [[buffer(0)]],
                          device const MAChunk* all_chunks [[buffer(1)]],
                          device atomic_uint* status_words [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint partials[MA_GPU_SIMD_GROUPS];
    ma_expr_count_impl<MARegFile16, true>(p, all_chunks, status_words, partials, gid, tid, lane, group);
}

// ---- Specialized register-only vectorized binary fast kernels ----------------
// Host checks single-chunk, non-null inputs, matching operand/output types, and
// 16-byte buffer offset alignment before dispatching these kernels.

static inline uint ma_bin_f32_scalar(uint op, uint a, uint b) {
    uint r = 0u;
    switch (op) {
    case MA_POP_ADD: r = ma_f32_add_ieee(a, b); break;
    case MA_POP_SUB: r = ma_f32_sub_ieee(a, b); break;
    case MA_POP_MUL: r = ma_f32_mul_ieee(a, b); break;
    default:         r = ma_f32_div_ieee(a, b); break;
    }
    return ma_canon_f32(r);
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_bin_f32_v4(constant MAProjectBinParams& p [[buffer(0)]],
                                  device const uint* lhs [[buffer(1)]],
                                  device const uint* rhs [[buffer(2)]],
                                  device uint* out [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    const ulong base = ulong(gid) * 4ul;
    if (base >= p.rows) return;
    const bool lhs_s = (p.flags & MA_PROJECT_BIN_LHS_SCALAR) != 0u;
    const bool rhs_s = (p.flags & MA_PROJECT_BIN_RHS_SCALAR) != 0u;
    const uint sbits = uint(p.scalar_bits);

    if (base + 4ul <= p.rows) {
        const uint4 ua = lhs_s ? uint4(sbits) : ((device const uint4*)lhs)[gid];
        const uint4 ub = rhs_s ? uint4(sbits) : ((device const uint4*)rhs)[gid];
        if (p.op != MA_POP_DIV) {
            const uint4 ma = ua & 0x7fffffffu;
            const uint4 mb = ub & 0x7fffffffu;
            if (all(ma >= 0x00800000u) && all(ma < 0x7f800000u) &&
                all(mb >= 0x00800000u) && all(mb < 0x7f800000u)) {
                const float4 fa = as_type<float4>(ua);
                const float4 fb = as_type<float4>(ub);
                const float4 fr = p.op == MA_POP_ADD ? (fa + fb)
                                : p.op == MA_POP_SUB ? (fa - fb)
                                                     : (fa * fb);
                const uint4 ur = as_type<uint4>(fr);
                const uint4 mr = ur & 0x7fffffffu;
                if (all(mr >= 0x00800000u) && all(mr < 0x7f800000u)) {
                    ((device uint4*)out)[gid] = ur;
                    return;
                }
            }
        }
        uint4 ur;
        ur.x = ma_bin_f32_scalar(p.op, ua.x, ub.x);
        ur.y = ma_bin_f32_scalar(p.op, ua.y, ub.y);
        ur.z = ma_bin_f32_scalar(p.op, ua.z, ub.z);
        ur.w = ma_bin_f32_scalar(p.op, ua.w, ub.w);
        ((device uint4*)out)[gid] = ur;
        return;
    }

    const uint rem = uint(p.rows - base);
    for (uint i = 0u; i < rem; ++i) {
        const uint a = lhs_s ? sbits : lhs[base + i];
        const uint b = rhs_s ? sbits : rhs[base + i];
        out[base + i] = ma_bin_f32_scalar(p.op, a, b);
    }
}

static inline ulong ma_bin_i64_scalar(uint op, bool is_unsigned, bool checked, ulong a, ulong b, thread bool& ovf) {
    if (is_unsigned) {
        if (op == MA_POP_ADD) {
            const ulong r = a + b;
            if (checked && r < a) ovf = true;
            return r;
        }
        if (op == MA_POP_SUB) {
            if (checked && a < b) ovf = true;
            return a - b;
        }
        const ulong r = a * b;
        if (checked && mulhi(a, b) != 0ul) ovf = true;
        return r;
    }
    const long sa = as_type<long>(a);
    const long sb = as_type<long>(b);
    if (op == MA_POP_ADD) {
        const ulong ur = a + b;
        const long sr = as_type<long>(ur);
        if (checked && (((sa ^ sr) & (sb ^ sr)) < 0l)) ovf = true;
        return ur;
    }
    if (op == MA_POP_SUB) {
        const ulong ur = a - b;
        const long sr = as_type<long>(ur);
        if (checked && (((sa ^ sb) & (sa ^ sr)) < 0l)) ovf = true;
        return ur;
    }
    const ulong ur = a * b;
    const long sr = as_type<long>(ur);
    if (checked && mulhi(sa, sb) != (sr >> 63)) ovf = true;
    return ur;
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_bin_i64_v2(constant MAProjectBinParams& p [[buffer(0)]],
                                  device const ulong* lhs [[buffer(1)]],
                                  device const ulong* rhs [[buffer(2)]],
                                  device ulong* out [[buffer(3)]],
                                  device atomic_uint* status_words [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(gid) * 2ul;
    const bool lhs_s = (p.flags & MA_PROJECT_BIN_LHS_SCALAR) != 0u;
    const bool rhs_s = (p.flags & MA_PROJECT_BIN_RHS_SCALAR) != 0u;
    const bool is_unsigned = (p.flags & MA_PROJECT_BIN_UNSIGNED) != 0u;
    const bool checked = (p.flags & MA_PROJECT_BIN_CHECKED) != 0u;
    uint local_ovf = 0u;

    if (base + 2ul <= p.rows) {
        const ulong2 va = lhs_s ? ulong2(p.scalar_bits) : ((device const ulong2*)lhs)[gid];
        const ulong2 vb = rhs_s ? ulong2(p.scalar_bits) : ((device const ulong2*)rhs)[gid];
        bool o0 = false, o1 = false;
        ulong2 vr;
        vr.x = ma_bin_i64_scalar(p.op, is_unsigned, checked, va.x, vb.x, o0);
        vr.y = ma_bin_i64_scalar(p.op, is_unsigned, checked, va.y, vb.y, o1);
        if (checked) {
            if (o0) local_ovf = max(local_ovf, ~uint(base));
            if (o1) local_ovf = max(local_ovf, ~uint(base + 1ul));
        }
        ((device ulong2*)out)[gid] = vr;
    } else if (base < p.rows) {
        const ulong a = lhs_s ? p.scalar_bits : lhs[base];
        const ulong b = rhs_s ? p.scalar_bits : rhs[base];
        bool o0 = false;
        out[base] = ma_bin_i64_scalar(p.op, is_unsigned, checked, a, b, o0);
        if (checked && o0) local_ovf = ~uint(base);
    }

    if (checked) {
        const uint max_ovf = simd_max(local_ovf);
        if (lane == 0 && max_ovf) {
            atomic_fetch_max_explicit(&status_words[1], max_ovf, memory_order_relaxed);
        }
    }
}

static inline uint ma_bin_i32_scalar(uint op, bool is_unsigned, bool checked, uint a, uint b, thread bool& ovf) {
    if (is_unsigned) {
        if (op == MA_POP_ADD) {
            const ulong r = ulong(a) + ulong(b);
            if (checked && r > 0xfffffffful) ovf = true;
            return uint(r);
        }
        if (op == MA_POP_SUB) {
            if (checked && a < b) ovf = true;
            return a - b;
        }
        const ulong r = ulong(a) * ulong(b);
        if (checked && r > 0xfffffffful) ovf = true;
        return uint(r);
    }
    const long sa = long(as_type<int>(a));
    const long sb = long(as_type<int>(b));
    const long r = op == MA_POP_ADD ? (sa + sb)
                 : op == MA_POP_SUB ? (sa - sb)
                                    : (sa * sb);
    if (checked && (r < -2147483648l || r > 2147483647l)) ovf = true;
    return uint(as_type<ulong>(r));
}

[[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]
kernel void ma_project_bin_i32_v4(constant MAProjectBinParams& p [[buffer(0)]],
                                  device const uint* lhs [[buffer(1)]],
                                  device const uint* rhs [[buffer(2)]],
                                  device uint* out [[buffer(3)]],
                                  device atomic_uint* status_words [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(gid) * 4ul;
    const bool lhs_s = (p.flags & MA_PROJECT_BIN_LHS_SCALAR) != 0u;
    const bool rhs_s = (p.flags & MA_PROJECT_BIN_RHS_SCALAR) != 0u;
    const bool is_unsigned = (p.flags & MA_PROJECT_BIN_UNSIGNED) != 0u;
    const bool checked = (p.flags & MA_PROJECT_BIN_CHECKED) != 0u;
    const uint sbits = uint(p.scalar_bits);
    uint local_ovf = 0u;

    if (base + 4ul <= p.rows) {
        const uint4 va = lhs_s ? uint4(sbits) : ((device const uint4*)lhs)[gid];
        const uint4 vb = rhs_s ? uint4(sbits) : ((device const uint4*)rhs)[gid];
        bool o0 = false, o1 = false, o2 = false, o3 = false;
        uint4 vr;
        vr.x = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.x, vb.x, o0);
        vr.y = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.y, vb.y, o1);
        vr.z = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.z, vb.z, o2);
        vr.w = ma_bin_i32_scalar(p.op, is_unsigned, checked, va.w, vb.w, o3);
        if (checked) {
            if (o0) local_ovf = max(local_ovf, ~uint(base));
            if (o1) local_ovf = max(local_ovf, ~uint(base + 1ul));
            if (o2) local_ovf = max(local_ovf, ~uint(base + 2ul));
            if (o3) local_ovf = max(local_ovf, ~uint(base + 3ul));
        }
        ((device uint4*)out)[gid] = vr;
    } else if (base < p.rows) {
        const uint rem = uint(p.rows - base);
        for (uint i = 0u; i < rem; ++i) {
            const uint a = lhs_s ? sbits : lhs[base + i];
            const uint b = rhs_s ? sbits : rhs[base + i];
            bool oi = false;
            out[base + i] = ma_bin_i32_scalar(p.op, is_unsigned, checked, a, b, oi);
            if (checked && oi) local_ovf = max(local_ovf, ~uint(base + i));
        }
    }

    if (checked) {
        const uint max_ovf = simd_max(local_ovf);
        if (lane == 0 && max_ovf) {
            atomic_fetch_max_explicit(&status_words[1], max_ovf, memory_order_relaxed);
        }
    }
}
