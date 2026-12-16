#include "gpu_jit.hpp"
#include "metal_device.hpp"
#include "../kernels/ma_kernels.h"
#include "../kernels/project.h"
#include "ma_msl_slices.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ma::detail::gpu {
namespace {

bool shader_validation_enabled() noexcept {
    const char* sv = std::getenv("MTL_SHADER_VALIDATION");
    return sv && sv[0] != '\0' && std::strcmp(sv, "0") != 0;
}

bool is_unsigned_pt(uint32_t t) noexcept { return t >= MA_PTYPE_U8 && t <= MA_PTYPE_U64; }
bool is_float_pt(uint32_t t) noexcept { return t == MA_PTYPE_F32 || t == MA_PTYPE_F64; }
bool is_int_pt(uint32_t t) noexcept { return t >= MA_PTYPE_I8 && t <= MA_PTYPE_U64; }

bool is_supported_pt(uint32_t t) noexcept {
    return t <= MA_PTYPE_F64 || t == MA_PTYPE_VALIDITY_ONLY;
}

const char* signed_min_expr(uint32_t t) noexcept {
    switch (t) {
    case MA_PTYPE_I8:  return "-128l";
    case MA_PTYPE_I16: return "-32768l";
    case MA_PTYPE_I32: return "-2147483648l";
    default:           return "(-9223372036854775807l - 1l)";
    }
}

void append_signed_fits(std::string& s, const std::string& v, uint32_t t) {
    switch (t) {
    case MA_PTYPE_I8:  s += "(" + v + " >= -128l && " + v + " <= 127l)"; break;
    case MA_PTYPE_I16: s += "(" + v + " >= -32768l && " + v + " <= 32767l)"; break;
    case MA_PTYPE_I32: s += "(" + v + " >= -2147483648l && " + v + " <= 2147483647l)"; break;
    default:           s += "true"; break;
    }
}

void append_unsigned_fits(std::string& s, const std::string& v, uint32_t t) {
    switch (t) {
    case MA_PTYPE_U8:  s += "(" + v + " <= 255ul)"; break;
    case MA_PTYPE_U16: s += "(" + v + " <= 65535ul)"; break;
    case MA_PTYPE_U32: s += "(" + v + " <= 4294967295ul)"; break;
    default:           s += "true"; break;
    }
}

std::string norm_int_expr(const std::string& u, uint32_t t) {
    switch (t) {
    case MA_PTYPE_BOOL: return "((" + u + ") & 1ul)";
    case MA_PTYPE_I8:   return "as_type<ulong>(long(char(uchar(" + u + "))))";
    case MA_PTYPE_I16:  return "as_type<ulong>(long(short(ushort(" + u + "))))";
    case MA_PTYPE_I32:  return "as_type<ulong>(long(int(uint(" + u + "))))";
    case MA_PTYPE_U8:   return "ulong(uchar(" + u + "))";
    case MA_PTYPE_U16:  return "ulong(ushort(" + u + "))";
    case MA_PTYPE_U32:  return "ulong(uint(" + u + "))";
    default:            return "(" + u + ")";
    }
}

std::string load_input_expr(uint32_t idx, uint32_t pt) {
    const std::string p = "p.inputs[" + std::to_string(idx) + "u]";
    switch (pt) {
    case MA_PTYPE_BOOL: return "(ma_bit((device const uchar*)" + p + ", row) ? 1ul : 0ul)";
    case MA_PTYPE_I8:   return "as_type<ulong>(long(((device const char*)" + p + ")[row]))";
    case MA_PTYPE_I16:  return "as_type<ulong>(long(((device const short*)" + p + ")[row]))";
    case MA_PTYPE_I32:  return "as_type<ulong>(long(((device const int*)" + p + ")[row]))";
    case MA_PTYPE_I64:  return "((device const ulong*)" + p + ")[row]";
    case MA_PTYPE_U8:   return "ulong(((device const uchar*)" + p + ")[row])";
    case MA_PTYPE_U16:  return "ulong(((device const ushort*)" + p + ")[row])";
    case MA_PTYPE_U32:  return "ulong(((device const uint*)" + p + ")[row])";
    case MA_PTYPE_U64:  return "((device const ulong*)" + p + ")[row]";
    case MA_PTYPE_F32:  return "ulong(((device const uint*)" + p + ")[row])";
    case MA_PTYPE_F64:  return "((device const ulong*)" + p + ")[row]";
    default:            return "0ul";
    }
}

std::string to_f64_expr(const std::string& v, uint32_t t, uint32_t& slices) {
    if (t == MA_PTYPE_F64) return v;
    slices |= msl_slices::kCasts;
    if (t == MA_PTYPE_F32) return "ma_f32_to_f64_bits(uint(" + v + "))";
    if (t == MA_PTYPE_BOOL || is_unsigned_pt(t)) return "ma_u64_to_f64_bits(" + v + ")";
    return "ma_i64_to_f64_bits(as_type<long>(" + v + "))";
}

std::string to_f32_expr(const std::string& v, uint32_t t, uint32_t& slices) {
    if (t == MA_PTYPE_F32) return "uint(" + v + ")";
    slices |= msl_slices::kCasts;
    if (t == MA_PTYPE_F64) return "ma_f64_to_f32_bits(" + v + ")";
    if (t == MA_PTYPE_BOOL || is_unsigned_pt(t)) return "ma_u64_to_f32_bits(" + v + ")";
    return "ma_i64_to_f32_bits(as_type<long>(" + v + "))";
}

std::string convert_promoted_expr(const std::string& v, uint32_t src_t, uint32_t out_t,
                                  uint32_t& slices, bool& need_cf32, bool& need_cf64) {
    if (src_t == out_t) return v;
    if (out_t == MA_PTYPE_F64) {
        need_cf64 = true;
        return "ma_jit_canon_f64(" + to_f64_expr(v, src_t, slices) + ")";
    }
    if (out_t == MA_PTYPE_F32) {
        need_cf32 = true;
        return "ulong(ma_jit_canon_f32(" + to_f32_expr(v, src_t, slices) + "))";
    }
    return v;
}

const char* cmp_op_token(uint32_t op) noexcept {
    switch (op) {
    case MA_POP_EQ: return "==";
    case MA_POP_NE: return "!=";
    case MA_POP_LT: return "<";
    case MA_POP_LE: return "<=";
    case MA_POP_GT: return ">";
    default:        return ">=";
    }
}

uint32_t close_slice_deps(uint32_t mask) noexcept {
    if (mask & msl_slices::kF32Add) mask |= msl_slices::kF32SoftAdd;
    if (mask & msl_slices::kF32Mul) mask |= msl_slices::kCasts | msl_slices::kF64Pack | msl_slices::kF64Mul;
    if (mask & (msl_slices::kF64Add | msl_slices::kF64Mul | msl_slices::kF64Div)) mask |= msl_slices::kF64Pack;
    return mask;
}

void append_msl_slices(std::string& out, uint32_t mask) {
    mask = close_slice_deps(mask);
    if (mask & msl_slices::kBit)        { out.append(msl_slices::kSliceBit); out.push_back('\n'); }
    if (mask & msl_slices::kF32SoftAdd) { out.append(msl_slices::kSliceF32SoftAdd); out.push_back('\n'); }
    if (mask & msl_slices::kCasts)      { out.append(msl_slices::kSliceCasts); out.push_back('\n'); }
    if (mask & msl_slices::kF64Pack)    { out.append(msl_slices::kSliceF64Pack); out.push_back('\n'); }
    if (mask & msl_slices::kF64Add)     { out.append(msl_slices::kSliceF64Add); out.push_back('\n'); }
    if (mask & msl_slices::kF64Mul)     { out.append(msl_slices::kSliceF64Mul); out.push_back('\n'); }
    if (mask & msl_slices::kF64Div)     { out.append(msl_slices::kSliceF64Div); out.push_back('\n'); }
    if (mask & msl_slices::kF32Add)     { out.append(msl_slices::kSliceF32Add); out.push_back('\n'); }
    if (mask & msl_slices::kF32Mul)     { out.append(msl_slices::kSliceF32Mul); out.push_back('\n'); }
    if (mask & msl_slices::kF32Div)     { out.append(msl_slices::kSliceF32Div); out.push_back('\n'); }
}

void append_preamble(std::string& out) {
    // Line 1 MUST disable FMA contraction (MTLMathModeSafe still contracts FMA on macOS 26.4 SDK).
    out += "#pragma clang fp contract(off)\n"
           "#include <metal_stdlib>\n"
           "using namespace metal;\n"
           "struct MAJitParams {\n"
           "    ulong rows;\n"
           "    ulong lits[64];\n"
           "    ulong inputs[24];\n"
           "    ulong input_valids[24];\n"
           "    ulong outputs[16];\n"
           "    ulong output_valids[16];\n"
           "    uint out_status_slots[16];\n"
           "    uint has_status;\n"
           "    uint reserved;\n"
           "};\n";
}

bool can_use_f32v4(bool stage_can_error, const std::vector<JitInputMeta>& inputs,
                   const std::vector<JitOutputMeta>& outputs, const std::vector<JitFoldedInst>& insts) noexcept {
    if (stage_can_error || outputs.empty()) return false;
    for (const auto& inp : inputs) {
        if (inp.ptype != MA_PTYPE_F32 || inp.has_validity || !inp.aligned16) return false;
    }
    for (const auto& out : outputs) {
        if (out.out_type != MA_PTYPE_F32 || out.has_validity || !out.aligned16) return false;
    }
    for (const auto& ins : insts) {
        if (ins.out_t != MA_PTYPE_F32) return false;
        switch (ins.op) {
        case MA_POP_COLUMN:
            if (ins.imm >= inputs.size()) return false;
            break;
        case kJitScalarF32:
            break;
        case MA_POP_NEG:
        case MA_POP_CAST_FLOAT32:
            if (ins.t0 != MA_PTYPE_F32) return false;
            break;
        case MA_POP_ADD:
        case MA_POP_SUB:
        case MA_POP_MUL:
        case MA_POP_DIV:
            if (ins.t0 != MA_PTYPE_F32 || ins.t1 != MA_PTYPE_F32) return false;
            break;
        default:
            return false;
        }
    }
    return true;
}

bool validate_op_and_regs(const JitFoldedInst& ins, size_t num_inputs,
                          const std::array<int32_t, MA_PROJECT_MAX_REGS>& active) noexcept {
    if (ins.dst >= MA_PROJECT_MAX_REGS) return false;
    if (!is_supported_pt(ins.out_t)) return false;
    auto need_reg = [&](uint32_t r) { return r < MA_PROJECT_MAX_REGS && active[r] >= 0; };
    switch (ins.op) {
    case MA_POP_COLUMN:
        return ins.imm < num_inputs;
    case MA_POP_SCALAR_I64:
    case MA_POP_SCALAR_F64:
    case MA_POP_SCALAR_BOOL:
    case kJitScalarF32:
    case kJitScalarI32:
        return true;
    case MA_POP_NEG:
    case MA_POP_NOT:
    case MA_POP_IS_NULL:
    case MA_POP_IS_VALID:
    case MA_POP_CAST_I64:
    case MA_POP_CAST_F64:
    case MA_POP_CAST_BOOL:
    case MA_POP_CAST_INT32:
    case MA_POP_CAST_FLOAT32:
        return need_reg(ins.r0);
    case MA_POP_ADD:
    case MA_POP_SUB:
    case MA_POP_MUL:
    case MA_POP_DIV:
    case MA_POP_EQ:
    case MA_POP_NE:
    case MA_POP_LT:
    case MA_POP_LE:
    case MA_POP_GT:
    case MA_POP_GE:
    case MA_POP_AND:
    case MA_POP_OR:
    case MA_POP_COALESCE:
        return need_reg(ins.r0) && need_reg(ins.r1);
    case MA_POP_IF_ELSE:
        return need_reg(ins.r0) && need_reg(ins.r1) && need_reg(ins.r2);
    default:
        return false;
    }
}

void hash_u32(CC_SHA256_CTX& ctx, uint32_t v) noexcept {
    CC_SHA256_Update(&ctx, &v, sizeof(v));
}

void compute_structural_hash(JitStageDesc& desc) noexcept {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    // Emitter format version tag.
    hash_u32(ctx, 0x58315631u); // "X1V1"
    hash_u32(ctx, static_cast<uint32_t>(desc.kind));
    hash_u32(ctx, desc.overflow_mode);
    hash_u32(ctx, (desc.track_err ? 1u : 0u) | (desc.has_nulls ? 2u : 0u) |
                  (desc.count_nulls ? 4u : 0u) | (desc.needs_status ? 8u : 0u));
    hash_u32(ctx, static_cast<uint32_t>(desc.inputs.size()));
    for (const auto& inp : desc.inputs) {
        hash_u32(ctx, inp.ptype);
        hash_u32(ctx, inp.has_validity ? 1u : 0u);
    }
    hash_u32(ctx, static_cast<uint32_t>(desc.insts.size()));
    for (size_t pc = 0; pc < desc.insts.size(); ++pc) {
        const auto& ins = desc.insts[pc];
        hash_u32(ctx, ins.op);
        hash_u32(ctx, ins.dst);
        hash_u32(ctx, ins.r0);
        hash_u32(ctx, ins.r1);
        hash_u32(ctx, ins.r2);
        hash_u32(ctx, ins.out_t);
        hash_u32(ctx, ins.t0);
        hash_u32(ctx, ins.t1);
        hash_u32(ctx, ins.t2);
        // Hash input index for COLUMN or literal slot index for SCALAR_* — NEVER literal bits!
        if (ins.op == MA_POP_COLUMN) {
            hash_u32(ctx, static_cast<uint32_t>(ins.imm));
        } else {
            hash_u32(ctx, desc.lit_slot_for_inst[pc]);
        }
    }
    hash_u32(ctx, static_cast<uint32_t>(desc.outputs.size()));
    for (const auto& out : desc.outputs) {
        hash_u32(ctx, out.src_reg);
        hash_u32(ctx, out.out_type);
        hash_u32(ctx, (out.has_validity ? 1u : 0u) | (out.count_nulls ? 2u : 0u));
    }
    CC_SHA256_Final(desc.key.data(), &ctx);
}

bool emit_f32v4_source(const JitStageDesc& desc, std::string& out) {
    uint32_t slices = 0;
    bool need_div = false;
    for (const auto& ins : desc.insts) {
        if (ins.op == MA_POP_ADD || ins.op == MA_POP_SUB) slices |= msl_slices::kF32Add;
        else if (ins.op == MA_POP_MUL) slices |= msl_slices::kF32Mul;
        else if (ins.op == MA_POP_DIV) { slices |= msl_slices::kF32Div; need_div = true; }
    }

    out.clear();
    out.reserve(4096);
    append_preamble(out);
    append_msl_slices(out, slices);
    out += "static inline uint ma_jit_canon_f32(uint u) {\n"
           "    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;\n"
           "}\n"
           "static inline uint4 ma_jit_non_normal(uint4 u) {\n"
           "    return select(uint4(0u), uint4(1u), ((u & 0x7fffffffu) - 0x00800000u) >= 0x7f000000u);\n"
           "}\n";
    if (need_div) {
        out += "static __attribute__((noinline)) uint4 ma_jit_div4(uint4 a, uint4 b) {\n"
               "    return uint4(ma_jit_canon_f32(ma_f32_div_ieee(a.x, b.x)),\n"
               "                 ma_jit_canon_f32(ma_f32_div_ieee(a.y, b.y)),\n"
               "                 ma_jit_canon_f32(ma_f32_div_ieee(a.z, b.z)),\n"
               "                 ma_jit_canon_f32(ma_f32_div_ieee(a.w, b.w)));\n"
               "}\n";
    }

    std::array<int32_t, MA_PROJECT_MAX_REGS> active{};
    active.fill(-1);
    std::string exact_body;
    std::string vec_body;
    exact_body.reserve(desc.insts.size() * 72);
    vec_body.reserve(desc.insts.size() * 96);

    for (size_t pc = 0; pc < desc.insts.size(); ++pc) {
        const auto& ins = desc.insts[pc];
        const std::string vn = "v" + std::to_string(pc);
        if (ins.op == MA_POP_COLUMN) {
            const std::string in_i = std::to_string(static_cast<uint32_t>(ins.imm)) + "u";
            exact_body += "    const uint " + vn + " = ((device const uint*)p.inputs[" + in_i + "])[row];\n";
            vec_body += "        const uint4 " + vn + "u = ((device const uint4*)p.inputs[" + in_i + "])[gid];\n"
                        "        bad |= ma_jit_non_normal(" + vn + "u);\n"
                        "        const float4 " + vn + " = as_type<float4>(" + vn + "u);\n";
        } else if (ins.op == kJitScalarF32) {
            const std::string li = std::to_string(desc.lit_slot_for_inst[pc]) + "u";
            exact_body += "    const uint " + vn + " = uint(p.lits[" + li + "]);\n";
            vec_body += "        const uint4 " + vn + "u = uint4(uint(p.lits[" + li + "]));\n"
                        "        bad |= ma_jit_non_normal(" + vn + "u);\n"
                        "        const float4 " + vn + " = as_type<float4>(" + vn + "u);\n";
        } else if (ins.op == MA_POP_NEG) {
            const std::string a = "v" + std::to_string(active[ins.r0]);
            exact_body += "    const uint " + vn + " = " + a + " ^ 0x80000000u;\n";
            vec_body += "        const float4 " + vn + " = as_type<float4>(as_type<uint4>(" + a + ") ^ 0x80000000u);\n";
        } else if (ins.op == MA_POP_CAST_FLOAT32) {
            const std::string a = "v" + std::to_string(active[ins.r0]);
            exact_body += "    const uint " + vn + " = ma_jit_canon_f32(" + a + ");\n";
            vec_body += "        const float4 " + vn + " = " + a + ";\n"
                        "        bad |= ma_jit_non_normal(as_type<uint4>(" + vn + "));\n";
        } else if (ins.op == MA_POP_ADD || ins.op == MA_POP_SUB || ins.op == MA_POP_MUL) {
            const std::string a = "v" + std::to_string(active[ins.r0]);
            const std::string b = "v" + std::to_string(active[ins.r1]);
            const char* fn = (ins.op == MA_POP_ADD) ? "ma_f32_add_ieee"
                           : (ins.op == MA_POP_SUB) ? "ma_f32_sub_ieee"
                                                    : "ma_f32_mul_ieee";
            const char* op = (ins.op == MA_POP_ADD) ? "+" : (ins.op == MA_POP_SUB) ? "-" : "*";
            exact_body += "    const uint " + vn + " = ma_jit_canon_f32(" + fn + "(" + a + ", " + b + "));\n";
            vec_body += "        const float4 " + vn + " = " + a + " " + op + " " + b + ";\n"
                        "        bad |= ma_jit_non_normal(as_type<uint4>(" + vn + "));\n";
        } else { // MA_POP_DIV
            const std::string a = "v" + std::to_string(active[ins.r0]);
            const std::string b = "v" + std::to_string(active[ins.r1]);
            exact_body += "    const uint " + vn + " = ma_jit_canon_f32(ma_f32_div_ieee(" + a + ", " + b + "));\n";
            vec_body += "        const uint4 " + vn + "u = ma_jit_div4(as_type<uint4>(" + a + "), as_type<uint4>(" + b + "));\n"
                        "        bad |= ma_jit_non_normal(" + vn + "u);\n"
                        "        const float4 " + vn + " = as_type<float4>(" + vn + "u);\n";
        }
        active[ins.dst] = static_cast<int32_t>(pc);
    }

    out += "static __attribute__((noinline)) void ma_jit_exact(constant MAJitParams& p, ulong row) {\n";
    out += exact_body;
    for (size_t k = 0; k < desc.outputs.size(); ++k) {
        const std::string src = "v" + std::to_string(active[desc.outputs[k].src_reg]);
        out += "    ((device uint*)p.outputs[" + std::to_string(k) + "u])[row] = " + src + ";\n";
    }
    out += "}\n"
           "[[max_total_threads_per_threadgroup(256)]]\n"
           "kernel void ma_jit_kernel(constant MAJitParams& p [[buffer(0)]],\n"
           "                          uint gid [[thread_position_in_grid]]) {\n"
           "    const ulong base = ulong(gid) * 4ul;\n"
           "    if (base >= p.rows) return;\n"
           "    if (base + 4ul <= p.rows) {\n"
           "        uint4 bad = uint4(0u);\n";
    out += vec_body;
    out += "        if ((bad.x | bad.y | bad.z | bad.w) == 0u) {\n";
    for (size_t k = 0; k < desc.outputs.size(); ++k) {
        const std::string src = "v" + std::to_string(active[desc.outputs[k].src_reg]);
        out += "            ((device uint4*)p.outputs[" + std::to_string(k) + "u])[gid] = as_type<uint4>(" + src + ");\n";
    }
    out += "            return;\n"
           "        }\n"
           "        for (uint i = 0u; i < 4u; ++i) ma_jit_exact(p, base + i);\n"
           "        return;\n"
           "    }\n"
           "    const uint rem = uint(p.rows - base);\n"
           "    for (uint i = 0u; i < rem; ++i) ma_jit_exact(p, base + i);\n"
           "}\n";
    return out.size() <= kJitMaxSourceBytes;
}

bool emit_scalar_source(const JitStageDesc& desc, std::string& out) {
    uint32_t slices = 0;
    bool need_cf32 = false;
    bool need_cf64 = false;
    bool need_trunc_i64 = false;
    bool need_f32_cmp = false;
    bool need_f64_cmp = false;
    bool need_bitmap_store = false;

    for (const auto& inp : desc.inputs) {
        if (inp.has_validity || inp.ptype == MA_PTYPE_BOOL) slices |= msl_slices::kBit;
    }
    for (const auto& o : desc.outputs) {
        if (o.has_validity || o.out_type == MA_PTYPE_BOOL) need_bitmap_store = true;
    }

    const bool checked = (desc.overflow_mode == 0u);
    const bool te = desc.track_err;
    const bool hn = desc.has_nulls;

    std::string body;
    body.reserve(desc.insts.size() * 140);
    std::array<int32_t, MA_PROJECT_MAX_REGS> active{};
    active.fill(-1);

    for (size_t pc = 0; pc < desc.insts.size(); ++pc) {
        const auto& ins = desc.insts[pc];
        const std::string id = std::to_string(pc);
        const std::string vn = "v" + id;
        const std::string okn = "ok" + id;
        const std::string en = "e" + id;
        const std::string div0_tok = std::to_string(static_cast<uint32_t>(pc << 1)) + "u";
        const std::string ovf_tok = std::to_string(static_cast<uint32_t>((pc << 1) | 1u)) + "u";

        body += "    ulong " + vn + " = 0ul;\n";
        if (hn) body += "    bool " + okn + " = false;\n";
        if (te) body += "    ushort " + en + " = 0xffffu;\n";

        const auto reg_v = [&](uint32_t r) { return "v" + std::to_string(active[r]); };
        const auto reg_ok = [&](uint32_t r) { return hn ? ("ok" + std::to_string(active[r])) : std::string("true"); };
        const auto reg_e = [&](uint32_t r) { return "e" + std::to_string(active[r]); };

        switch (ins.op) {
        case MA_POP_COLUMN: {
            const auto ii = static_cast<uint32_t>(ins.imm);
            const auto& inp = desc.inputs[ii];
            if (inp.has_validity) {
                body += "    if (ma_bit((device const uchar*)p.input_valids[" + std::to_string(ii) + "u], row)) {\n";
                if (hn) body += "        " + okn + " = true;\n";
                if (inp.ptype != MA_PTYPE_VALIDITY_ONLY) {
                    body += "        " + vn + " = " + load_input_expr(ii, inp.ptype) + ";\n";
                }
                body += "    }\n";
            } else {
                if (hn) body += "    " + okn + " = true;\n";
                if (inp.ptype != MA_PTYPE_VALIDITY_ONLY) {
                    body += "    " + vn + " = " + load_input_expr(ii, inp.ptype) + ";\n";
                }
            }
            break;
        }
        case MA_POP_SCALAR_I64:
        case MA_POP_SCALAR_F64:
        case MA_POP_SCALAR_BOOL:
        case kJitScalarF32:
        case kJitScalarI32: {
            const std::string li = std::to_string(desc.lit_slot_for_inst[pc]) + "u";
            if (hn) body += "    " + okn + " = true;\n";
            if (ins.op == MA_POP_SCALAR_BOOL) {
                body += "    " + vn + " = p.lits[" + li + "] & 1ul;\n";
            } else {
                body += "    " + vn + " = p.lits[" + li + "];\n";
            }
            break;
        }
        case MA_POP_IS_NULL:
        case MA_POP_IS_VALID: {
            if (te) {
                body += "    " + en + " = " + reg_e(ins.r0) + ";\n";
                body += "    if (" + en + " == 0xffffu) {\n";
            }
            if (hn) body += "        " + okn + " = true;\n";
            if (ins.op == MA_POP_IS_NULL) {
                body += "        " + vn + " = " + reg_ok(ins.r0) + " ? 0ul : 1ul;\n";
            } else {
                body += "        " + vn + " = " + reg_ok(ins.r0) + " ? 1ul : 0ul;\n";
            }
            if (te) body += "    }\n";
            break;
        }
        case MA_POP_IF_ELSE: {
            if (te) body += "    " + en + " = " + reg_e(ins.r0) + ";\n";
            body += "    if (";
            if (te) body += en + " == 0xffffu && ";
            body += reg_ok(ins.r0) + ") {\n";
            body += "        if (" + reg_v(ins.r0) + " != 0ul) {\n";
            if (te) body += "            " + en + " = " + reg_e(ins.r1) + ";\n";
            body += "            if (";
            if (te) body += en + " == 0xffffu && ";
            body += reg_ok(ins.r1) + ") {\n";
            if (hn) body += "                " + okn + " = true;\n";
            body += "                " + vn + " = " +
                    convert_promoted_expr(reg_v(ins.r1), ins.t1, ins.out_t, slices, need_cf32, need_cf64) + ";\n";
            body += "            }\n        } else {\n";
            if (te) body += "            " + en + " = " + reg_e(ins.r2) + ";\n";
            body += "            if (";
            if (te) body += en + " == 0xffffu && ";
            body += reg_ok(ins.r2) + ") {\n";
            if (hn) body += "                " + okn + " = true;\n";
            body += "                " + vn + " = " +
                    convert_promoted_expr(reg_v(ins.r2), ins.t2, ins.out_t, slices, need_cf32, need_cf64) + ";\n";
            body += "            }\n        }\n    }\n";
            break;
        }
        case MA_POP_COALESCE: {
            if (te) {
                body += "    " + en + " = " + reg_e(ins.r0) + ";\n";
                body += "    if (" + en + " == 0xffffu) {\n";
            }
            body += "        if (" + reg_ok(ins.r0) + ") {\n";
            if (hn) body += "            " + okn + " = true;\n";
            body += "            " + vn + " = " +
                    convert_promoted_expr(reg_v(ins.r0), ins.t0, ins.out_t, slices, need_cf32, need_cf64) + ";\n";
            body += "        } else {\n";
            if (te) body += "            " + en + " = " + reg_e(ins.r1) + ";\n";
            body += "            if (";
            if (te) body += en + " == 0xffffu && ";
            body += reg_ok(ins.r1) + ") {\n";
            if (hn) body += "                " + okn + " = true;\n";
            body += "                " + vn + " = " +
                    convert_promoted_expr(reg_v(ins.r1), ins.t1, ins.out_t, slices, need_cf32, need_cf64) + ";\n";
            body += "            }\n        }\n";
            if (te) body += "    }\n";
            break;
        }
        case MA_POP_AND:
        case MA_POP_OR: {
            if (te) {
                body += "    " + en + " = min(" + reg_e(ins.r0) + ", " + reg_e(ins.r1) + ");\n";
                body += "    if (" + en + " == 0xffffu) {\n";
            }
            const std::string lv = reg_ok(ins.r0);
            const std::string rv = reg_ok(ins.r1);
            const std::string lb = "(" + lv + " && (" + reg_v(ins.r0) + " != 0ul))";
            const std::string rb = "(" + rv + " && (" + reg_v(ins.r1) + " != 0ul))";
            if (ins.op == MA_POP_AND) {
                body += "        if ((" + lv + " && !" + lb + ") || (" + rv + " && !" + rb + ")) { ";
                if (hn) body += okn + " = true; ";
                body += vn + " = 0ul; }\n";
                body += "        else if (" + lv + " && " + rv + ") { ";
                if (hn) body += okn + " = true; ";
                body += vn + " = 1ul; }\n";
            } else {
                body += "        if ((" + lv + " && " + lb + ") || (" + rv + " && " + rb + ")) { ";
                if (hn) body += okn + " = true; ";
                body += vn + " = 1ul; }\n";
                body += "        else if (" + lv + " && " + rv + ") { ";
                if (hn) body += okn + " = true; ";
                body += vn + " = 0ul; }\n";
            }
            if (te) body += "    }\n";
            break;
        }
        case MA_POP_NOT:
        case MA_POP_NEG:
        case MA_POP_CAST_BOOL:
        case MA_POP_CAST_I64:
        case MA_POP_CAST_INT32:
        case MA_POP_CAST_FLOAT32:
        case MA_POP_CAST_F64: {
            if (te) body += "    " + en + " = " + reg_e(ins.r0) + ";\n";
            const bool guarded = te || hn;
            if (guarded) {
                body += "    if (";
                if (te) body += en + " == 0xffffu && ";
                body += reg_ok(ins.r0) + ") {\n";
            }
            if (hn) body += "        " + okn + " = true;\n";
            const std::string a = reg_v(ins.r0);
            if (ins.op == MA_POP_NOT) {
                body += "        " + vn + " = (" + a + " == 0ul) ? 1ul : 0ul;\n";
            } else if (ins.op == MA_POP_NEG) {
                if (ins.out_t == MA_PTYPE_F64) {
                    body += "        " + vn + " = " + a + " ^ 0x8000000000000000ul;\n";
                } else if (ins.out_t == MA_PTYPE_F32) {
                    body += "        " + vn + " = ulong(uint(" + a + ") ^ 0x80000000u);\n";
                } else {
                    body += "        const long s" + id + " = as_type<long>(" + a + ");\n";
                    if (te && checked) {
                        body += "        if (s" + id + " == " + signed_min_expr(ins.out_t) + ") " +
                                en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    }
                    body += "        " + vn + " = " + norm_int_expr("0ul - as_type<ulong>(s" + id + ")", ins.out_t) + ";\n";
                }
            } else if (ins.op == MA_POP_CAST_BOOL) {
                if (ins.t0 == MA_PTYPE_F64) body += "        " + vn + " = ((" + a + " & 0x7ffffffffffffffful) != 0ul) ? 1ul : 0ul;\n";
                else if (ins.t0 == MA_PTYPE_F32) body += "        " + vn + " = ((uint(" + a + ") & 0x7fffffffu) != 0u) ? 1ul : 0ul;\n";
                else body += "        " + vn + " = (" + a + " != 0ul) ? 1ul : 0ul;\n";
            } else if (ins.op == MA_POP_CAST_I64) {
                if (is_float_pt(ins.t0)) {
                    need_trunc_i64 = true;
                    const std::string f = to_f64_expr(a, ins.t0, slices);
                    if (te) {
                        body += "        " + vn + " = ma_jit_f64_trunc_i64(" + f + ", " +
                                (checked ? "true" : "false") + ", ushort(" + ovf_tok + "), " + en + ");\n";
                    } else {
                        body += "        ushort de" + id + " = 0xffffu;\n"
                                "        " + vn + " = ma_jit_f64_trunc_i64(" + f + ", false, 0u, de" + id + ");\n";
                    }
                } else if (ins.t0 == MA_PTYPE_U64) {
                    if (te && checked) {
                        body += "        if (" + a + " > 9223372036854775807ul) " +
                                en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    }
                    body += "        " + vn + " = " + a + ";\n";
                } else {
                    body += "        " + vn + " = " + a + ";\n";
                }
            } else if (ins.op == MA_POP_CAST_INT32) {
                if (is_float_pt(ins.t0)) {
                    need_trunc_i64 = true;
                    const std::string f = to_f64_expr(a, ins.t0, slices);
                    body += "        ushort te" + id + " = 0xffffu;\n"
                            "        const long tv" + id + " = as_type<long>(ma_jit_f64_trunc_i64(" + f +
                            ", true, ushort(" + ovf_tok + "), te" + id + "));\n"
                            "        if (te" + id + " != 0xffffu || tv" + id + " < -2147483648l || tv" + id + " > 2147483647l) {\n";
                    if (te && checked) body += "            " + en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    body += "            " + vn + " = 0ul;\n"
                            "        } else { " + vn + " = as_type<ulong>(tv" + id + "); }\n";
                } else if (is_unsigned_pt(ins.t0)) {
                    if (te && checked) {
                        body += "        if (" + a + " > 2147483647ul) " +
                                en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    }
                    body += "        " + vn + " = " + norm_int_expr(a, MA_PTYPE_I32) + ";\n";
                } else {
                    body += "        const long s" + id + " = as_type<long>(" + a + ");\n";
                    if (te && checked) {
                        body += "        if (s" + id + " < -2147483648l || s" + id + " > 2147483647l) " +
                                en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    }
                    body += "        " + vn + " = " + norm_int_expr(a, MA_PTYPE_I32) + ";\n";
                }
            } else if (ins.op == MA_POP_CAST_FLOAT32) {
                need_cf32 = true;
                body += "        " + vn + " = ulong(ma_jit_canon_f32(" + to_f32_expr(a, ins.t0, slices) + "));\n";
            } else { // MA_POP_CAST_F64
                need_cf64 = true;
                body += "        " + vn + " = ma_jit_canon_f64(" + to_f64_expr(a, ins.t0, slices) + ");\n";
            }
            if (guarded) body += "    }\n";
            break;
        }
        default: { // Binary arithmetic and comparisons
            if (te) body += "    " + en + " = min(" + reg_e(ins.r0) + ", " + reg_e(ins.r1) + ");\n";
            const bool guarded = te || hn;
            if (guarded) {
                body += "    if (";
                if (te) body += en + " == 0xffffu && ";
                body += reg_ok(ins.r0) + " && " + reg_ok(ins.r1) + ") {\n";
            }
            if (hn) body += "        " + okn + " = true;\n";
            const std::string a = reg_v(ins.r0);
            const std::string b = reg_v(ins.r1);
            if (ins.op >= MA_POP_EQ && ins.op <= MA_POP_GE) {
                if (ins.t2 == MA_PTYPE_F64) {
                    need_f64_cmp = true;
                    body += "        " + vn + " = ma_jit_f64_cmp(" + to_f64_expr(a, ins.t0, slices) + ", " +
                            to_f64_expr(b, ins.t1, slices) + ", " + std::to_string(ins.op) + "u) ? 1ul : 0ul;\n";
                } else if (ins.t2 == MA_PTYPE_F32) {
                    need_f32_cmp = true;
                    body += "        " + vn + " = ma_jit_f32_cmp(" + to_f32_expr(a, ins.t0, slices) + ", " +
                            to_f32_expr(b, ins.t1, slices) + ", " + std::to_string(ins.op) + "u) ? 1ul : 0ul;\n";
                } else if (ins.t2 == MA_PTYPE_U64 || ins.t2 == MA_PTYPE_BOOL) {
                    body += "        " + vn + " = (" + a + " " + cmp_op_token(ins.op) + " " + b + ") ? 1ul : 0ul;\n";
                } else {
                    body += "        " + vn + " = (as_type<long>(" + a + ") " + cmp_op_token(ins.op) +
                            " as_type<long>(" + b + ")) ? 1ul : 0ul;\n";
                }
            } else if (ins.out_t == MA_PTYPE_F64) {
                need_cf64 = true;
                const char* fn = nullptr;
                if (ins.op == MA_POP_ADD)      { slices |= msl_slices::kF64Add; fn = "ma_f64_add"; }
                else if (ins.op == MA_POP_SUB) { slices |= msl_slices::kF64Add; fn = "ma_f64_sub"; }
                else if (ins.op == MA_POP_MUL) { slices |= msl_slices::kF64Mul; fn = "ma_f64_mul"; }
                else                           { slices |= msl_slices::kF64Div; fn = "ma_f64_div"; }
                body += "        " + vn + " = ma_jit_canon_f64(" + fn + "(" +
                        to_f64_expr(a, ins.t0, slices) + ", " + to_f64_expr(b, ins.t1, slices) + "));\n";
            } else if (ins.out_t == MA_PTYPE_F32) {
                need_cf32 = true;
                const char* fn = nullptr;
                if (ins.op == MA_POP_ADD)      { slices |= msl_slices::kF32Add; fn = "ma_f32_add_ieee"; }
                else if (ins.op == MA_POP_SUB) { slices |= msl_slices::kF32Add; fn = "ma_f32_sub_ieee"; }
                else if (ins.op == MA_POP_MUL) { slices |= msl_slices::kF32Mul; fn = "ma_f32_mul_ieee"; }
                else                           { slices |= msl_slices::kF32Div; fn = "ma_f32_div_ieee"; }
                body += "        " + vn + " = ulong(ma_jit_canon_f32(" + fn + "(" +
                        to_f32_expr(a, ins.t0, slices) + ", " + to_f32_expr(b, ins.t1, slices) + ")));\n";
            } else if (is_unsigned_pt(ins.out_t)) {
                const std::string rn = "r" + id;
                if (ins.op == MA_POP_DIV) {
                    body += "        if (" + b + " == 0ul) {\n";
                    if (te && checked) body += "            " + en + " = min(" + en + ", ushort(" + div0_tok + "));\n";
                    if (hn) body += "            " + okn + " = false;\n";
                    body += "        } else {\n"
                            "            " + vn + " = " + norm_int_expr(a + " / " + b, ins.out_t) + ";\n"
                            "        }\n";
                } else {
                    const char* op = (ins.op == MA_POP_ADD) ? "+" : (ins.op == MA_POP_SUB) ? "-" : "*";
                    body += "        const ulong " + rn + " = " + a + " " + op + " " + b + ";\n";
                    if (te && checked) {
                        body += "        if (";
                        if (ins.op == MA_POP_ADD)      body += "(" + rn + " < " + a + ")";
                        else if (ins.op == MA_POP_SUB) body += "(" + a + " < " + b + ")";
                        else                           body += "(mulhi(" + a + ", " + b + ") != 0ul)";
                        body += " || !";
                        append_unsigned_fits(body, rn, ins.out_t);
                        body += ") " + en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    }
                    body += "        " + vn + " = " + norm_int_expr(rn, ins.out_t) + ";\n";
                }
            } else { // signed integer
                const std::string sa = "sa" + id;
                const std::string sb = "sb" + id;
                const std::string rn = "sr" + id;
                body += "        const long " + sa + " = as_type<long>(" + a + ");\n"
                        "        const long " + sb + " = as_type<long>(" + b + ");\n";
                if (ins.op == MA_POP_DIV) {
                    body += "        if (" + sb + " == 0l) {\n";
                    if (te && checked) body += "            " + en + " = min(" + en + ", ushort(" + div0_tok + "));\n";
                    if (hn) body += "            " + okn + " = false;\n";
                    body += "        } else if (" + sa + " == " + signed_min_expr(ins.out_t) + " && " + sb + " == -1l) {\n";
                    if (te && checked) body += "            " + en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    body += "            " + vn + " = " + norm_int_expr("as_type<ulong>(" + sa + ")", ins.out_t) + ";\n"
                            "        } else {\n"
                            "            " + vn + " = " + norm_int_expr("as_type<ulong>(" + sa + " / " + sb + ")", ins.out_t) + ";\n"
                            "        }\n";
                } else {
                    const char* op = (ins.op == MA_POP_ADD) ? "+" : (ins.op == MA_POP_SUB) ? "-" : "*";
                    body += "        const long " + rn + " = as_type<long>(as_type<ulong>(" + sa + ") " +
                            op + " as_type<ulong>(" + sb + "));\n";
                    if (te && checked) {
                        body += "        if (";
                        if (ins.op == MA_POP_ADD)      body += "(((" + sa + " ^ " + rn + ") & (" + sb + " ^ " + rn + ")) < 0l)";
                        else if (ins.op == MA_POP_SUB) body += "(((" + sa + " ^ " + sb + ") & (" + sa + " ^ " + rn + ")) < 0l)";
                        else                           body += "(mulhi(" + sa + ", " + sb + ") != (" + rn + " >> 63))";
                        body += " || !";
                        append_signed_fits(body, rn, ins.out_t);
                        body += ") " + en + " = min(" + en + ", ushort(" + ovf_tok + "));\n";
                    }
                    body += "        " + vn + " = " + norm_int_expr("as_type<ulong>(" + rn + ")", ins.out_t) + ";\n";
                }
            }
            if (guarded) body += "    }\n";
            break;
        }
        }

        if (te) {
            body += "    if (" + en + " != 0xffffu) { ";
            if (hn) body += okn + " = false; ";
            body += vn + " = 0ul; }\n";
        } else if (hn) {
            body += "    if (!" + okn + ") " + vn + " = 0ul;\n";
        }
        active[ins.dst] = static_cast<int32_t>(pc);
    }

    out.clear();
    out.reserve(body.size() + 4096);
    append_preamble(out);
    append_msl_slices(out, slices);
    if (need_cf32) {
        out += "static inline uint ma_jit_canon_f32(uint u) {\n"
               "    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;\n"
               "}\n";
    }
    if (need_cf64) {
        out += "static inline ulong ma_jit_canon_f64(ulong u) {\n"
               "    return (u & 0x7ffffffffffffffful) > 0x7ff0000000000000ul ? 0x7ff8000000000000ul : u;\n"
               "}\n";
    }
    if (need_trunc_i64) {
        out += "static inline ulong ma_jit_f64_trunc_i64(ulong bits, bool checked, ushort err_tok, thread ushort& dst_err) {\n"
               "    if (bits == 0xc3e0000000000000ul) return 0x8000000000000000ul;\n"
               "    const bool neg = (bits >> 63) != 0ul;\n"
               "    const uint exp = uint((bits >> 52) & 0x7fful);\n"
               "    const ulong frac = bits & 0x000ffffffffffffful;\n"
               "    if (exp >= 1086u) { if (checked) dst_err = min(dst_err, err_tok); return 0ul; }\n"
               "    if (exp < 1023u) return 0ul;\n"
               "    const uint p = exp - 1023u;\n"
               "    const ulong sig = (1ul << 52) | frac;\n"
               "    const ulong mag = p >= 52u ? (sig << (p - 52u)) : (sig >> (52u - p));\n"
               "    return neg ? (0ul - mag) : mag;\n"
               "}\n";
    }
    if (need_f32_cmp) {
        out += "static inline bool ma_jit_f32_cmp(uint a_bits, uint b_bits, uint op) {\n"
               "    const uint a_abs = a_bits & 0x7fffffffu;\n"
               "    const uint b_abs = b_bits & 0x7fffffffu;\n"
               "    if (a_abs > 0x7f800000u || b_abs > 0x7f800000u) return op == 13u;\n"
               "    const uint an = a_abs == 0u ? 0u : a_bits;\n"
               "    const uint bn = b_abs == 0u ? 0u : b_bits;\n"
               "    const int ak = (an >> 31) ? ~as_type<int>(a_abs) : as_type<int>(a_abs);\n"
               "    const int bk = (bn >> 31) ? ~as_type<int>(b_abs) : as_type<int>(b_abs);\n"
               "    switch (op) {\n"
               "    case 12u: return ak == bk;\n"
               "    case 13u: return ak != bk;\n"
               "    case 14u: return ak < bk;\n"
               "    case 15u: return ak <= bk;\n"
               "    case 16u: return ak > bk;\n"
               "    default:  return ak >= bk;\n"
               "    }\n"
               "}\n";
    }
    if (need_f64_cmp) {
        out += "static inline bool ma_jit_f64_cmp(ulong a_bits, ulong b_bits, uint op) {\n"
               "    const ulong a_abs = a_bits & 0x7ffffffffffffffful;\n"
               "    const ulong b_abs = b_bits & 0x7ffffffffffffffful;\n"
               "    if (a_abs > 0x7ff0000000000000ul || b_abs > 0x7ff0000000000000ul) return op == 13u;\n"
               "    const ulong an = a_abs == 0ul ? 0ul : a_bits;\n"
               "    const ulong bn = b_abs == 0ul ? 0ul : b_bits;\n"
               "    const long ak = (an >> 63) ? ~as_type<long>(a_abs) : as_type<long>(a_abs);\n"
               "    const long bk = (bn >> 63) ? ~as_type<long>(b_abs) : as_type<long>(b_abs);\n"
               "    switch (op) {\n"
               "    case 12u: return ak == bk;\n"
               "    case 13u: return ak != bk;\n"
               "    case 14u: return ak < bk;\n"
               "    case 15u: return ak <= bk;\n"
               "    case 16u: return ak > bk;\n"
               "    default:  return ak >= bk;\n"
               "    }\n"
               "}\n";
    }
    if (need_bitmap_store) {
        out += "static inline void ma_jit_store_bitmap(device uchar* dst, ulong byte_first, ulong byte_count, uint vote) {\n"
               "    if (byte_first + 4ul <= byte_count && ((reinterpret_cast<uintptr_t>(dst + byte_first) & uintptr_t(3u)) == 0u)) {\n"
               "        *(device uint*)(dst + byte_first) = vote;\n"
               "        return;\n"
               "    }\n"
               "    for (uint b = 0u; b < 4u && byte_first + b < byte_count; ++b)\n"
               "        dst[byte_first + b] = uchar((vote >> (b * 8u)) & 0xffu);\n"
               "}\n";
    }

    const bool simple_no_simd = !need_bitmap_store && !desc.needs_status;
    out += "[[max_total_threads_per_threadgroup(256)]]\n"
           "kernel void ma_jit_kernel(constant MAJitParams& p [[buffer(0)]],\n";
    if (desc.needs_status) {
        out += "                          device atomic_uint* status_words [[buffer(1)]],\n";
    }
    if (simple_no_simd) {
        out += "                          uint gid [[thread_position_in_grid]]) {\n"
               "    const ulong row = ulong(gid);\n"
               "    if (row >= p.rows) return;\n";
        out += body;
        for (size_t k = 0; k < desc.outputs.size(); ++k) {
            const auto& o = desc.outputs[k];
            const std::string ks = std::to_string(k) + "u";
            const std::string sv = "v" + std::to_string(active[o.src_reg]);
            switch (o.out_type) {
            case MA_PTYPE_I8:
            case MA_PTYPE_U8:  out += "    ((device uchar*)p.outputs[" + ks + "])[row] = uchar(" + sv + ");\n"; break;
            case MA_PTYPE_I16:
            case MA_PTYPE_U16: out += "    ((device ushort*)p.outputs[" + ks + "])[row] = ushort(" + sv + ");\n"; break;
            case MA_PTYPE_I32:
            case MA_PTYPE_U32:
            case MA_PTYPE_F32: out += "    ((device uint*)p.outputs[" + ks + "])[row] = uint(" + sv + ");\n"; break;
            default:           out += "    ((device ulong*)p.outputs[" + ks + "])[row] = " + sv + ";\n"; break;
            }
        }
        out += "}\n";
        return out.size() <= kJitMaxSourceBytes;
    }

    out += "                          uint gid [[thread_position_in_grid]],\n"
           "                          uint tid [[thread_index_in_threadgroup]],\n"
           "                          ushort lane [[thread_index_in_simdgroup]],\n"
           "                          ushort group [[simdgroup_index_in_threadgroup]]) {\n";
    if (desc.count_nulls) {
        out += "    threadgroup uint partials[8];\n";
    } else {
        out += "    (void)tid; (void)group;\n";
    }
    out += "    const ulong row = ulong(gid);\n"
           "    const bool in_range = row < p.rows;\n";
    for (size_t k = 0; k < desc.outputs.size(); ++k) {
        const std::string ks = std::to_string(k);
        out += "    ulong ov" + ks + " = 0ul;\n"
               "    bool ook" + ks + " = false;\n";
    }
    if (te) out += "    ushort row_err = 0xffffu;\n";
    out += "    if (in_range) {\n";
    out += body;
    for (size_t k = 0; k < desc.outputs.size(); ++k) {
        const auto& o = desc.outputs[k];
        const std::string ks = std::to_string(k);
        const std::string id = std::to_string(active[o.src_reg]);
        out += "        ook" + ks + " = " + (hn ? ("ok" + id) : std::string("true")) + ";\n"
               "        ov" + ks + " = ook" + ks + " ? v" + id + " : 0ul;\n";
        if (te) out += "        row_err = min(row_err, e" + id + ");\n";
    }
    out += "    }\n"
           "    const ulong word_row = (ulong(gid) / 32ul) * 32ul;\n";
    if (need_bitmap_store) {
        out += "    const ulong byte_count = (p.rows + 7ul) / 8ul;\n"
               "    const ulong byte_first = (ulong(gid) / 32ul) * 4ul;\n";
    }
    if (desc.count_nulls) {
        out += "    const uint active_mask = (word_row < p.rows) ? "
               "((p.rows - word_row >= 32ul) ? 0xffffffffu : ((1u << uint(p.rows - word_row)) - 1u)) : 0u;\n";
    }
    for (size_t k = 0; k < desc.outputs.size(); ++k) {
        const auto& o = desc.outputs[k];
        const std::string ks = std::to_string(k);
        const std::string ku = ks + "u";
        if (o.out_type == MA_PTYPE_BOOL) {
            out += "    {\n"
                   "        const uint bv = uint(ulong(simd_ballot(ook" + ks + " && (ov" + ks + " != 0ul))));\n"
                   "        if (lane == 0u && word_row < p.rows)\n"
                   "            ma_jit_store_bitmap((device uchar*)p.outputs[" + ku + "], byte_first, byte_count, bv);\n"
                   "    }\n";
        } else {
            out += "    if (in_range) ";
            switch (o.out_type) {
            case MA_PTYPE_I8:
            case MA_PTYPE_U8:  out += "((device uchar*)p.outputs[" + ku + "])[row] = uchar(ov" + ks + ");\n"; break;
            case MA_PTYPE_I16:
            case MA_PTYPE_U16: out += "((device ushort*)p.outputs[" + ku + "])[row] = ushort(ov" + ks + ");\n"; break;
            case MA_PTYPE_I32:
            case MA_PTYPE_U32:
            case MA_PTYPE_F32: out += "((device uint*)p.outputs[" + ku + "])[row] = uint(ov" + ks + ");\n"; break;
            default:           out += "((device ulong*)p.outputs[" + ku + "])[row] = ov" + ks + ";\n"; break;
            }
        }
        if (o.has_validity) {
            out += "    {\n"
                   "        const uint vv = uint(ulong(simd_ballot(ook" + ks + ")));\n";
            if (o.count_nulls && desc.count_nulls) {
                out += "        uint sn = 0u;\n"
                       "        if (lane == 0u && word_row < p.rows) {\n"
                       "            ma_jit_store_bitmap((device uchar*)p.output_valids[" + ku + "], byte_first, byte_count, vv);\n"
                       "            sn = popcount((~vv) & active_mask);\n"
                       "        }\n"
                       "        if (lane == 0u) partials[group] = sn;\n"
                       "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                       "        if (tid == 0u) {\n"
                       "            uint tot = 0u;\n"
                       "            for (uint g = 0u; g < 8u; ++g) tot += partials[g];\n"
                       "            if (tot) atomic_fetch_add_explicit(&status_words[p.out_status_slots[" + ku + "]], tot, memory_order_relaxed);\n"
                       "        }\n";
                if (k + 1u < desc.outputs.size()) {
                    out += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n";
                }
            } else {
                out += "        if (lane == 0u && word_row < p.rows)\n"
                       "            ma_jit_store_bitmap((device uchar*)p.output_valids[" + ku + "], byte_first, byte_count, vv);\n";
            }
            out += "    }\n";
        }
    }
    if (te) {
        out += "    if ((p.has_status & 1u) != 0u) {\n"
               "        const uint inv_row = in_range ? ~uint(row) : 0u;\n"
               "        const uint md = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) == 0u) ? inv_row : 0u);\n"
               "        const uint mo = simd_max((in_range && row_err != 0xffffu && (row_err & 1u) != 0u) ? inv_row : 0u);\n"
               "        if (lane == 0u && word_row < p.rows) {\n"
               "            if (md) atomic_fetch_max_explicit(&status_words[0], md, memory_order_relaxed);\n"
               "            if (mo) atomic_fetch_max_explicit(&status_words[1], mo, memory_order_relaxed);\n"
               "        }\n"
               "    }\n";
    }
    out += "}\n";
    return out.size() <= kJitMaxSourceBytes;
}

struct JitHashFunctor {
    size_t operator()(const JitHash& h) const noexcept {
        size_t v = 0;
        std::memcpy(&v, h.data(), sizeof(v));
        return v;
    }
};

enum class EntryStatus : uint8_t {
    Compiling = 0,
    Ready = 1,
    Failed = 2,
};

struct JitEntry {
    JitHash key{};
    EntryStatus status = EntryStatus::Compiling;
    MTL::ComputePipelineState* pso = nullptr;
    uint64_t generation = 0;
};

struct JitState {
    pid_t origin_pid = ::getpid();
    std::atomic<bool> shutting_down{false};
    dispatch_group_t group = nullptr;
    std::mutex mutex;
    uint64_t generation = 0;
    std::list<JitEntry> lru; // front = most recently used
    std::unordered_map<JitHash, std::list<JitEntry>::iterator, JitHashFunctor> index;
    JitStats stats{};

    JitState() : group(dispatch_group_create()) {}

    ~JitState() {
        // Never release inherited Metal/GCD objects across fork().
        if (::getpid() != origin_pid) return;
        for (auto& e : lru) {
            if (e.pso) {
                e.pso->release();
                e.pso = nullptr;
            }
        }
        if (group) {
            dispatch_release(group);
            group = nullptr;
        }
    }

    void evict_if_needed_locked() {
        while (lru.size() >= kJitMaxCacheEntries) {
            bool evicted = false;
            for (auto it = lru.end(); it != lru.begin();) {
                --it;
                if (it->status == EntryStatus::Compiling) continue;
                if (it->pso) {
                    it->pso->release();
                    it->pso = nullptr;
                }
                index.erase(it->key);
                lru.erase(it);
                ++stats.evictions;
                evicted = true;
                break;
            }
            if (!evicted) break;
        }
        stats.cache_size = lru.size();
    }
};

struct JitCacheHolder {
    std::shared_ptr<JitState> state;

    JitCacheHolder() : state(std::make_shared<JitState>()) {}

    ~JitCacheHolder() {
        // Non-blocking shutdown: never call std::thread::join() or dispatch_group_wait()
        // inside a static destructor; in-flight handlers hold shared_ptr<JitState>.
        if (state) state->shutting_down.store(true, std::memory_order_release);
    }
};

std::shared_ptr<JitState> jit_state() {
    static JitCacheHolder holder;
    return holder.state;
}

bool validate_pso(MTL::ComputePipelineState* pso) noexcept {
    if (!pso) return false;
    if (pso->threadExecutionWidth() != MA_GPU_SIMD_WIDTH) return false;
    if (pso->maxTotalThreadsPerThreadgroup() < MA_GPU_THREADS) return false;
    const size_t max_tg = shader_validation_enabled() ? 32768u : 16384u;
    if (pso->staticThreadgroupMemoryLength() > max_tg) return false;
    return true;
}

} // namespace

RetainedJitPso::~RetainedJitPso() {
    if (pso_ && ::getpid() == metal_process) {
        pso_->release();
    }
}

RetainedJitPso& RetainedJitPso::operator=(RetainedJitPso&& other) noexcept {
    if (this != &other) {
        if (pso_ && ::getpid() == metal_process) pso_->release();
        pso_ = other.pso_;
        other.pso_ = nullptr;
    }
    return *this;
}

JitMode jit_mode() noexcept {
    const char* env = std::getenv("MA_JIT");
    if (!env || env[0] == '\0' || std::strcmp(env, "0") == 0) return JitMode::Off;
    if (std::strcmp(env, "1") == 0) return JitMode::On;
    if (std::strcmp(env, "auto") == 0) return JitMode::Auto;
    return JitMode::Off;
}

bool jit_eligible_threshold(uint64_t rows, size_t folded_inst_count) noexcept {
    const JitMode mode = jit_mode();
    if (mode == JitMode::Off) return false;
    if (rows == 0 || rows >= UINT32_MAX || folded_inst_count < kJitMinInsts) return false;
    if (mode == JitMode::Auto) return rows >= kJitAutoMinRows;
    return true; // JitMode::On
}

bool jit_describe_stage(uint32_t overflow_mode, bool stage_can_error, bool has_status_null_cnt,
                        const std::vector<JitInputMeta>& inputs, const std::vector<JitOutputMeta>& outputs,
                        const std::vector<JitFoldedInst>& insts, JitStageDesc& desc) {
    if (inputs.size() > MA_PROJECT_MAX_INPUTS || outputs.empty() || outputs.size() > MA_PROJECT_MAX_OUTPUTS) {
        return false;
    }
    if (insts.size() < kJitMinInsts || insts.size() > MA_PROJECT_MAX_INSTS) return false;
    if (overflow_mode > 1u) return false;

    for (const auto& inp : inputs) {
        if (!is_supported_pt(inp.ptype)) return false;
    }
    for (const auto& out : outputs) {
        if (out.out_type > MA_PTYPE_F64 || out.src_reg >= MA_PROJECT_MAX_REGS) return false;
    }

    std::array<int32_t, MA_PROJECT_MAX_REGS> active{};
    active.fill(-1);

    desc = JitStageDesc{};
    desc.overflow_mode = overflow_mode;
    desc.inputs = inputs;
    desc.outputs = outputs;
    desc.insts = insts;
    desc.lit_slot_for_inst.assign(insts.size(), UINT32_MAX);

    bool any_int_div = false;
    for (size_t pc = 0; pc < insts.size(); ++pc) {
        const auto& ins = insts[pc];
        if (!validate_op_and_regs(ins, inputs.size(), active)) return false;
        if (ins.op == MA_POP_SCALAR_I64 || ins.op == MA_POP_SCALAR_F64 ||
            ins.op == MA_POP_SCALAR_BOOL || ins.op == kJitScalarF32 || ins.op == kJitScalarI32) {
            if (desc.num_lits >= kJitMaxLits) return false;
            const uint32_t slot = desc.num_lits++;
            desc.lit_slot_for_inst[pc] = slot;
            if (ins.op == MA_POP_SCALAR_BOOL) {
                desc.lits[slot] = ins.imm & 1ull;
            } else if (ins.op == kJitScalarF32) {
                desc.lits[slot] = static_cast<uint64_t>(static_cast<uint32_t>(ins.imm));
            } else if (ins.op == kJitScalarI32) {
                const auto s32 = static_cast<int32_t>(static_cast<uint32_t>(ins.imm));
                desc.lits[slot] = static_cast<uint64_t>(static_cast<int64_t>(s32));
            } else {
                desc.lits[slot] = ins.imm;
            }
        }
        if (ins.op == MA_POP_DIV && is_int_pt(ins.out_t)) any_int_div = true;
        active[ins.dst] = static_cast<int32_t>(pc);
    }
    for (const auto& out : outputs) {
        if (active[out.src_reg] < 0) return false;
    }

    if (can_use_f32v4(stage_can_error, inputs, outputs, insts)) {
        desc.kind = JitKernelKind::F32V4;
        desc.track_err = false;
        desc.has_nulls = false;
        desc.count_nulls = false;
        desc.needs_status = false;
    } else {
        desc.kind = JitKernelKind::Scalar;
        desc.track_err = stage_can_error && (overflow_mode == 0u);
        bool has_nulls = desc.track_err || any_int_div;
        for (const auto& inp : inputs) {
            if (inp.has_validity) has_nulls = true;
        }
        bool count_nulls = false;
        for (const auto& out : outputs) {
            if (out.has_validity) {
                has_nulls = true;
                if (has_status_null_cnt && out.count_nulls) count_nulls = true;
            }
        }
        desc.has_nulls = has_nulls;
        desc.count_nulls = count_nulls;
        desc.needs_status = desc.track_err || desc.count_nulls;
    }

    compute_structural_hash(desc);
    return true;
}

bool jit_emit_source(const JitStageDesc& desc, std::string& out_source) {
    if (desc.kind == JitKernelKind::F32V4) {
        return emit_f32v4_source(desc, out_source);
    }
    return emit_scalar_source(desc, out_source);
}

RetainedJitPso jit_lookup_or_enqueue(const JitStageDesc& desc, bool enqueue_if_missing) {
    require_original_process();
    auto state = jit_state();
    if (state->shutting_down.load(std::memory_order_acquire)) return {};

    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        auto it = state->index.find(desc.key);
        if (it != state->index.end()) {
            state->lru.splice(state->lru.begin(), state->lru, it->second);
            if (it->second->status == EntryStatus::Ready && it->second->pso) {
                ++state->stats.cache_hits;
                it->second->pso->retain();
                return RetainedJitPso(it->second->pso);
            }
            ++state->stats.cache_misses;
            return {};
        }
        ++state->stats.cache_misses;
        if (!enqueue_if_missing) return {};
        if (state->stats.pending_count >= kJitMaxPending) {
            ++state->stats.dropped_pending;
            return {};
        }
        state->evict_if_needed_locked();
        if (state->lru.size() >= kJitMaxCacheEntries) {
            ++state->stats.dropped_pending;
            return {};
        }
        gen = state->generation;
        state->lru.push_front(JitEntry{desc.key, EntryStatus::Compiling, nullptr, gen});
        state->index.emplace(desc.key, state->lru.begin());
        state->stats.cache_size = state->lru.size();
        ++state->stats.pending_count;
        ++state->stats.compiles_enqueued;
    }

    struct PendingGuard {
        std::shared_ptr<JitState> state;
        JitHash key;
        uint64_t gen;
        bool active = true;
        void disarm() noexcept { active = false; }
        ~PendingGuard() {
            if (!active || !state) return;
            std::lock_guard<std::mutex> lock(state->mutex);
            auto it = state->index.find(key);
            if (it != state->index.end() && it->second->generation == gen) {
                it->second->status = EntryStatus::Failed;
            }
            if (state->stats.pending_count > 0) --state->stats.pending_count;
            ++state->stats.compiles_failed;
        }
    } pending_guard{state, desc.key, gen, true};

    std::string source;
    if (!jit_emit_source(desc, source)) {
        return {};
    }

    AutoreleasePool pool;
    std::shared_ptr<DeviceOwner> dev_owner = shared_device();
    MTL::Device* device = dev_owner->device;
    auto ns_src = NS::TransferPtr(NS::String::alloc()->init(source.c_str(), NS::UTF8StringEncoding));
    auto opts = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    if (!ns_src || !opts) {
        return {};
    }
    opts->setLanguageVersion(MTL::LanguageVersion3_1);
    opts->setMathMode(MTL::MathModeSafe);
    opts->setMathFloatingPointFunctions(MTL::MathFloatingPointFunctionsPrecise);

    const JitHash key = desc.key;
    dispatch_group_enter(state->group);
    pending_guard.disarm();
    device->newLibrary(
        ns_src.get(),
        opts.get(),
        ^(MTL::Library* lib, NS::Error* /*err*/) {
            AutoreleasePool cb_pool;
            if (!state->shutting_down.load(std::memory_order_acquire) && ::getpid() == state->origin_pid) {
                MTL::ComputePipelineState* pso = nullptr;
                bool val_failed = false;
                if (lib) {
                    auto fn_name = NS::String::string("ma_jit_kernel", NS::UTF8StringEncoding);
                    MTL::Function* fn = lib->newFunction(fn_name);
                    if (fn) {
                        NS::Error* pso_err = nullptr;
                        MTL::ComputePipelineState* cand = dev_owner->device->newComputePipelineState(fn, &pso_err);
                        fn->release();
                        if (cand) {
                            if (validate_pso(cand)) {
                                pso = cand;
                            } else {
                                cand->release();
                                val_failed = true;
                            }
                        }
                    }
                }
                std::lock_guard<std::mutex> lock(state->mutex);
                if (state->stats.pending_count > 0) --state->stats.pending_count;
                auto it = state->index.find(key);
                if (it != state->index.end() && it->second->generation == gen &&
                    !state->shutting_down.load(std::memory_order_acquire)) {
                    if (pso) {
                        it->second->pso = pso;
                        it->second->status = EntryStatus::Ready;
                        ++state->stats.compiles_succeeded;
                        pso = nullptr;
                    } else {
                        it->second->status = EntryStatus::Failed;
                        ++state->stats.compiles_failed;
                        if (val_failed) ++state->stats.validation_failed;
                    }
                }
                if (pso) pso->release();
            } else {
                std::lock_guard<std::mutex> lock(state->mutex);
                if (state->stats.pending_count > 0) --state->stats.pending_count;
            }
            dispatch_group_leave(state->group);
        });
    return {};
}

bool jit_is_ready(const JitStageDesc& desc, bool enqueue_if_missing) {
    if (jit_mode() == JitMode::Off) return false;
    require_original_process();
    auto state = jit_state();
    if (state->shutting_down.load(std::memory_order_acquire)) return false;
    bool need_enqueue = false;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        auto it = state->index.find(desc.key);
        if (it != state->index.end()) {
            return it->second->status == EntryStatus::Ready && it->second->pso != nullptr;
        }
        need_enqueue = enqueue_if_missing;
    }
    if (need_enqueue) {
        (void)jit_lookup_or_enqueue(desc, true);
    }
    return false;
}

JitStats jit_stats() {
    auto state = jit_state();
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->stats;
}

void jit_wait_idle_for_test() {
    auto state = jit_state();
    if (::getpid() != state->origin_pid) return;
    dispatch_group_wait(state->group, DISPATCH_TIME_FOREVER);
}

void jit_reset_for_test() {
    auto state = jit_state();
    if (::getpid() != state->origin_pid) return;
    dispatch_group_wait(state->group, DISPATCH_TIME_FOREVER);
    std::lock_guard<std::mutex> lock(state->mutex);
    ++state->generation;
    for (auto& e : state->lru) {
        if (e.pso) {
            e.pso->release();
            e.pso = nullptr;
        }
    }
    state->lru.clear();
    state->index.clear();
    state->stats = JitStats{};
}

} // namespace ma::detail::gpu
