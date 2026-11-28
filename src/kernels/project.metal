// Vectorized multi-output SSA expression evaluation, fused filter word
// generation, and predicate counting over MAChunk tables.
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

// Deferred: some input is a spilled temp with deferred errors (project.h). The
// kernels come in plain and _deferred variants so that stages without such
// temps, nearly all of them, compile without that code.
template <bool Deferred>
static inline void ma_eval_ssa(ulong row, uint num_insts, bool checked,
                               device const MAChunk* all_chunks,
                               constant MAProjectInputDesc* inputs,
                               constant MAProjectInst* insts,
                               thread ulong* reg_bits,
                               thread uint& reg_valid,
                               thread ushort* reg_err) {
    reg_valid = 0u;
    for (uint r = 0; r < MA_PROJECT_MAX_REGS; ++r) {
        reg_bits[r] = 0ul;
        reg_err[r] = 0xffffu;
    }

    for (uint pc = 0; pc < num_insts; ++pc) {
        const MAProjectInst inst = insts[pc];
        const uint op   = inst.op_regs & 0xffu;
        const uint dst  = (inst.op_regs >> 8) & 0x3fu;
        const uint r0   = (inst.op_regs >> 14) & 0x3fu;
        const uint r1   = (inst.op_regs >> 20) & 0x3fu;
        const uint r2   = (inst.op_regs >> 26) & 0x3fu;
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
            } else if (Deferred && (inp.flags & MA_PROJECT_INPUT_ERRORS) != 0u) {
                // A spilled temp (one chunk from row 0): an invalid row may
                // hold an error its stage deferred.
                device const uchar* errs = reinterpret_cast<device const uchar*>(ch[0].reserved);
                if (ma_bit(errs, row))
                    dst_err = ma_bit(errs + (ch[0].rows + 7ul) / 8ul, row) ? ovf_tok : div0_tok;
            }
        } else if (op == MA_POP_SCALAR_I64 || op == MA_POP_SCALAR_F64 || op == MA_POP_SCALAR_BOOL) {
            valid = true;
            out_bits = op == MA_POP_SCALAR_BOOL ? (inst.imm & 1ul) : inst.imm;
        } else if (op == MA_POP_IS_NULL || op == MA_POP_IS_VALID) {
            dst_err = reg_err[r0];
            if (dst_err == 0xffffu) {
                const bool lv = ((reg_valid >> r0) & 1u) != 0u;
                valid = true;
                out_bits = (op == MA_POP_IS_NULL) ? (lv ? 0ul : 1ul) : (lv ? 1ul : 0ul);
            }
        } else if (op == MA_POP_IF_ELSE) {
            dst_err = reg_err[r0];
            if (dst_err == 0xffffu && ((reg_valid >> r0) & 1u) != 0u) {
                const bool cond = reg_bits[r0] != 0ul;
                const uint br = cond ? r1 : r2;
                const uint bt = cond ? t1 : t2;
                dst_err = reg_err[br];
                if (dst_err == 0xffffu && ((reg_valid >> br) & 1u) != 0u) {
                    valid = true;
                    out_bits = ma_convert_promoted(reg_bits[br], bt, out_t);
                }
            }
        } else if (op == MA_POP_COALESCE) {
            dst_err = reg_err[r0];
            if (dst_err == 0xffffu) {
                if (((reg_valid >> r0) & 1u) != 0u) {
                    valid = true;
                    out_bits = ma_convert_promoted(reg_bits[r0], t0, out_t);
                } else {
                    dst_err = reg_err[r1];
                    if (dst_err == 0xffffu && ((reg_valid >> r1) & 1u) != 0u) {
                        valid = true;
                        out_bits = ma_convert_promoted(reg_bits[r1], t1, out_t);
                    }
                }
            }
        } else if (op == MA_POP_AND || op == MA_POP_OR) {
            dst_err = min(reg_err[r0], reg_err[r1]);
            if (dst_err == 0xffffu) {
                const bool lv = ((reg_valid >> r0) & 1u) != 0u;
                const bool rv = ((reg_valid >> r1) & 1u) != 0u;
                const bool lb = lv && (reg_bits[r0] != 0ul);
                const bool rb = rv && (reg_bits[r1] != 0ul);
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
            dst_err = reg_err[r0];
            if (dst_err == 0xffffu && ((reg_valid >> r0) & 1u) != 0u) {
                valid = true;
                const ulong v0 = reg_bits[r0];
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
            dst_err = min(reg_err[r0], reg_err[r1]);
            if (dst_err == 0xffffu && ((reg_valid >> r0) & 1u) != 0u && ((reg_valid >> r1) & 1u) != 0u) {
                valid = true;
                const ulong v0 = reg_bits[r0];
                const ulong v1 = reg_bits[r1];
                if (op >= MA_POP_EQ && op <= MA_POP_GE) {
                    bool cmp = false;
                    if (t2 == MA_PTYPE_F64) {
                        cmp = ma_f64_cmp(ma_reg_to_f64_bits(v0, t0), ma_reg_to_f64_bits(v1, t1), op);
                    } else if (t2 == MA_PTYPE_F32) {
                        cmp = ma_f64_cmp(ma_f32_to_f64_bits(ma_reg_to_f32_bits(v0, t0)),
                                         ma_f32_to_f64_bits(ma_reg_to_f32_bits(v1, t1)), op);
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

        if (dst_err != 0xffffu) valid = false;
        reg_err[dst] = dst_err;
        if (valid) {
            reg_valid |= (1u << dst);
            reg_bits[dst] = out_bits;
        } else {
            reg_valid &= ~(1u << dst);
            reg_bits[dst] = 0ul;
        }
    }
}

// Deferred: the stage reads or writes deferred-error temps.
template <bool Deferred>
static inline void ma_project_fused_body(constant MAProjectFusedParams& p, device const MAChunk* all_chunks,
                                         device atomic_uint* status_words, uint gid, ushort lane) {
    const ulong row = ulong(gid);
    const bool in_range = row < p.rows;
    const bool checked = p.overflow_mode == 0u;

    ulong reg_bits[MA_PROJECT_MAX_REGS];
    ushort reg_err[MA_PROJECT_MAX_REGS];
    uint reg_valid = 0u;
    ushort row_err = 0xffffu;

    if (in_range) {
        ma_eval_ssa<Deferred>(row, p.num_insts, checked, all_chunks, p.inputs, p.insts, reg_bits, reg_valid, reg_err);
        // Temps with error bitmaps defer their errors to the stages reading them.
        for (uint k = 0; k < p.num_outputs; ++k)
            if (!Deferred || p.outputs[k].errors == nullptr) row_err = min(row_err, reg_err[p.outputs[k].src_reg]);
    }

    const ulong word_row = (ulong(gid) / 32ul) * 32ul;
    const ulong byte_count = (p.rows + 7ul) / 8ul;
    const ulong byte_first = (ulong(gid) / 32ul) * 4ul;
    const uint active_mask = (word_row < p.rows)
        ? ((p.rows - word_row >= 32ul) ? 0xffffffffu : ((1u << uint(p.rows - word_row)) - 1u))
        : 0u;

    for (uint k = 0; k < p.num_outputs; ++k) {
        const MAProjectOutputDesc out = p.outputs[k];
        const bool valid = in_range && (((reg_valid >> out.src_reg) & 1u) != 0u);
        const ulong bits = valid ? reg_bits[out.src_reg] : 0ul;

        if (out.out_type == MA_PTYPE_BOOL) {
            const uint bool_vote = uint(ulong(simd_ballot(valid && (bits != 0ul))));
            if (lane == 0 && word_row < p.rows) {
                for (uint b = 0; b < 4u && byte_first + b < byte_count; ++b)
                    out.values[byte_first + b] = uchar((bool_vote >> (b * 8u)) & 0xffu);
            }
        } else if (in_range) {
            ma_proj_write_scalar(out.values, row, out.out_type, bits);
        }

        if (out.validity != nullptr) {
            const uint valid_vote = uint(ulong(simd_ballot(valid)));
            if (lane == 0 && word_row < p.rows) {
                for (uint b = 0; b < 4u && byte_first + b < byte_count; ++b)
                    out.validity[byte_first + b] = uchar((valid_vote >> (b * 8u)) & 0xffu);
                if ((p.has_status & MA_PROJECT_STATUS_NULL_CNT) != 0u && out.status_slot != MA_PROJECT_NO_STATUS_SLOT) {
                    const uint nulls = popcount((~valid_vote) & active_mask);
                    if (nulls) atomic_fetch_add_explicit(&status_words[out.status_slot], nulls, memory_order_relaxed);
                }
            }
        }

        if (Deferred && out.errors != nullptr) {
            const ushort err = in_range ? reg_err[out.src_reg] : ushort(0xffffu);
            const uint err_vote = uint(ulong(simd_ballot(err != 0xffffu)));
            const uint ovf_vote = uint(ulong(simd_ballot(err != 0xffffu && (err & 1u) != 0u)));
            if (lane == 0 && word_row < p.rows) {
                device uchar* kinds = out.errors + byte_count;
                for (uint b = 0; b < 4u && byte_first + b < byte_count; ++b) {
                    out.errors[byte_first + b] = uchar((err_vote >> (b * 8u)) & 0xffu);
                    kinds[byte_first + b] = uchar((ovf_vote >> (b * 8u)) & 0xffu);
                }
            }
        }
    }

    if (p.has_status & MA_PROJECT_STATUS_ERRORS) {
        const uint inv_row = in_range ? ~uint(row) : 0u;
        const uint max_div0 = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);
        const uint max_ovf  = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);
        if (lane == 0 && word_row < p.rows) {
            if (max_div0) atomic_fetch_max_explicit(&status_words[p.error_slot], max_div0, memory_order_relaxed);
            if (max_ovf)  atomic_fetch_max_explicit(&status_words[p.error_slot + 1u], max_ovf, memory_order_relaxed);
        }
    }
}

#define MA_PROJECT_FUSED(NAME, DEFERRED)                                                                    \
    [[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                   \
    kernel void NAME(constant MAProjectFusedParams& p [[buffer(0)]],                                        \
                     device const MAChunk* all_chunks [[buffer(1)]],                                        \
                     device atomic_uint* status_words [[buffer(2)]],                                        \
                     uint gid [[thread_position_in_grid]],                                                  \
                     ushort lane [[thread_index_in_simdgroup]]) {                                           \
        ma_project_fused_body<DEFERRED>(p, all_chunks, status_words, gid, lane);                            \
    }
MA_PROJECT_FUSED(ma_project_fused, false)
MA_PROJECT_FUSED(ma_project_fused_deferred, true)

template <bool Deferred>
static inline void ma_expr_filter_words_body(constant MAExprFilterParams& p, device const MAChunk* all_chunks,
                                             device uint* words, device ulong* counts, device uchar* mask_validity,
                                             device atomic_uint* status_words, uint gid, ushort lane) {
    const ulong row = ulong(gid);
    const bool in_range = row < p.rows;

    ulong reg_bits[MA_PROJECT_MAX_REGS];
    ushort reg_err[MA_PROJECT_MAX_REGS];
    uint reg_valid = 0u;
    ushort row_err = 0xffffu;
    bool pred_valid = false;
    bool pred_true = false;

    if (in_range) {
        ma_eval_ssa<Deferred>(row, p.num_insts, p.overflow_mode == 0u, all_chunks, p.inputs, p.insts, reg_bits,
                              reg_valid, reg_err);
        row_err = reg_err[p.pred_reg];
        pred_valid = (row_err == 0xffffu) && (((reg_valid >> p.pred_reg) & 1u) != 0u);
        pred_true = pred_valid && (reg_bits[p.pred_reg] != 0ul);
    }

    const bool keep = in_range && (pred_valid ? pred_true : (p.emit_nulls != 0u));
    const uint bits = uint(ulong(simd_ballot(keep)));
    const uint valid_vote = p.write_mask_validity != 0u ? uint(ulong(simd_ballot(in_range && pred_valid))) : 0u;

    uint max_div0 = 0u, max_ovf = 0u, max_null = 0u;
    if (p.has_status != 0u) {
        const uint inv_row = in_range ? ~uint(row) : 0u;
        if (p.has_status & MA_PROJECT_STATUS_ERRORS) {
            max_div0 = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);
            max_ovf  = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);
        }
        if (p.has_status & MA_PROJECT_STATUS_NULL_EMIT) {
            max_null = simd_max((in_range && row_err == 0xffffu && !pred_valid) ? inv_row : 0u);
        }
    }

    const ulong w = ulong(gid) / 32ul;
    const ulong first_row = w * 32ul;
    if (lane == 0 && first_row < p.rows) {
        words[w] = bits;
        counts[w] = ulong(popcount(bits));
        if (p.write_mask_validity != 0u) {
            const ulong byte_count = (p.rows + 7ul) / 8ul;
            const ulong byte_first = w * 4ul;
            for (uint b = 0; b < 4u && byte_first + b < byte_count; ++b)
                mask_validity[byte_first + b] = uchar((valid_vote >> (b * 8u)) & 0xffu);
        }
        if (max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
        if (max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
        if (max_null) atomic_fetch_max_explicit(&status_words[2], max_null, memory_order_relaxed);
    }
}

#define MA_EXPR_FILTER_WORDS(NAME, DEFERRED)                                                                \
    [[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                   \
    kernel void NAME(constant MAExprFilterParams& p [[buffer(0)]],                                          \
                     device const MAChunk* all_chunks [[buffer(1)]],                                        \
                     device uint* words [[buffer(2)]],                                                      \
                     device ulong* counts [[buffer(3)]],                                                    \
                     device uchar* mask_validity [[buffer(4)]],                                             \
                     device atomic_uint* status_words [[buffer(5)]],                                        \
                     uint gid [[thread_position_in_grid]],                                                  \
                     ushort lane [[thread_index_in_simdgroup]]) {                                           \
        ma_expr_filter_words_body<DEFERRED>(p, all_chunks, words, counts, mask_validity, status_words, gid, lane); \
    }
MA_EXPR_FILTER_WORDS(ma_expr_filter_words, false)
MA_EXPR_FILTER_WORDS(ma_expr_filter_words_deferred, true)

template <bool Deferred>
static inline void ma_expr_count_body(constant MAExprFilterParams& p, device const MAChunk* all_chunks,
                                      device atomic_uint* status_words, threadgroup uint* partials, uint gid,
                                      uint tid, ushort lane, ushort group) {
    const bool checked = p.overflow_mode == 0u;
    const ulong stride = ulong(p.grid_groups) * MA_GPU_THREADS;
    uint selected = 0u;
    uint local_div0 = 0u;
    uint local_ovf = 0u;

    ulong reg_bits[MA_PROJECT_MAX_REGS];
    ushort reg_err[MA_PROJECT_MAX_REGS];
    uint reg_valid = 0u;

    for (ulong row = ulong(gid); row < p.rows; row += stride) {
        ma_eval_ssa<Deferred>(row, p.num_insts, checked, all_chunks, p.inputs, p.insts, reg_bits, reg_valid, reg_err);
        const ushort row_err = reg_err[p.pred_reg];
        if (row_err != 0xffffu) {
            const uint inv_row = ~uint(row);
            if ((row_err & 1u) == 0u) local_div0 = max(local_div0, inv_row);
            else local_ovf = max(local_ovf, inv_row);
        } else if (((reg_valid >> p.pred_reg) & 1u) != 0u && reg_bits[p.pred_reg] != 0ul) {
            ++selected;
        }
    }

    ma_add_count(selected, partials, &status_words[2], tid, lane, group);

    if (p.has_status & MA_PROJECT_STATUS_ERRORS) {
        const uint max_div0 = simd_max(local_div0);
        const uint max_ovf  = simd_max(local_ovf);
        if (lane == 0) {
            if (max_div0) atomic_fetch_max_explicit(&status_words[0], max_div0, memory_order_relaxed);
            if (max_ovf)  atomic_fetch_max_explicit(&status_words[1], max_ovf,  memory_order_relaxed);
        }
    }
}

#define MA_EXPR_COUNT(NAME, DEFERRED)                                                                       \
    [[max_total_threads_per_threadgroup(MA_GPU_THREADS)]]                                                   \
    kernel void NAME(constant MAExprFilterParams& p [[buffer(0)]],                                          \
                     device const MAChunk* all_chunks [[buffer(1)]],                                        \
                     device atomic_uint* status_words [[buffer(2)]],                                        \
                     uint gid [[thread_position_in_grid]],                                                  \
                     uint tid [[thread_index_in_threadgroup]],                                              \
                     ushort lane [[thread_index_in_simdgroup]],                                             \
                     ushort group [[simdgroup_index_in_threadgroup]]) {                                     \
        threadgroup uint partials[MA_GPU_SIMD_GROUPS];                                                      \
        ma_expr_count_body<DEFERRED>(p, all_chunks, status_words, partials, gid, tid, lane, group);         \
    }
MA_EXPR_COUNT(ma_expr_count, false)
MA_EXPR_COUNT(ma_expr_count_deferred, true)

