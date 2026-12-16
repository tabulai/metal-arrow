#pragma STDC FP_CONTRACT OFF
#include "selection_internal.hpp"
#include "ma/detail/gpu.hpp"
#include "ma/detail/options.hpp"
#include "ma/detail/parallel.hpp"
#include "ma/detail/policy.hpp"
#include "../kernels/project.h"
#include "../kernels/expr_sinks.h"
#include "../runtime/gpu_expr_sinks.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace ma::detail;
using namespace ma::detail::selection;
using ma::detail::selection::Rows;

bool nullable(const Schema& schema) { return (schema.flags & ARROW_FLAG_NULLABLE) != 0; }

BufferPtr allocate(ma_context* ctx, uint64_t bytes, Fill fill) {
    auto r = reserve(ctx, padded_capacity(bytes, ctx));
    return allocate_reserved(ctx, r, bytes, fill);
}

std::optional<uint32_t> ptype_of(const Schema& schema) {
    if (schema.dictionary || extension(schema)) return std::nullopt;
    if (schema.layout.kind == LayoutKind::Boolean && schema.format == "b") return MA_PTYPE_BOOL;
    if (schema.layout.kind != LayoutKind::Fixed || schema.format.size() != 1) return std::nullopt;
    switch (schema.format[0]) {
    case 'c': return MA_PTYPE_I8;
    case 's': return MA_PTYPE_I16;
    case 'i': return MA_PTYPE_I32;
    case 'l': return MA_PTYPE_I64;
    case 'C': return MA_PTYPE_U8;
    case 'S': return MA_PTYPE_U16;
    case 'I': return MA_PTYPE_U32;
    case 'L': return MA_PTYPE_U64;
    case 'f': return MA_PTYPE_F32;
    case 'g': return MA_PTYPE_F64;
    default:  return std::nullopt;
    }
}

std::shared_ptr<Schema> schema_for_ptype(uint32_t ptype, bool is_nullable, std::string name = "") {
    auto s = std::make_shared<Schema>();
    s->name = std::move(name);
    s->flags = is_nullable ? ARROW_FLAG_NULLABLE : 0;
    switch (ptype) {
    case MA_PTYPE_BOOL: s->format = "b"; s->layout = {LayoutKind::Boolean, 0}; break;
    case MA_PTYPE_I8:   s->format = "c"; s->layout = {LayoutKind::Fixed, 1}; break;
    case MA_PTYPE_I16:  s->format = "s"; s->layout = {LayoutKind::Fixed, 2}; break;
    case MA_PTYPE_I32:  s->format = "i"; s->layout = {LayoutKind::Fixed, 4}; break;
    case MA_PTYPE_I64:  s->format = "l"; s->layout = {LayoutKind::Fixed, 8}; break;
    case MA_PTYPE_U8:   s->format = "C"; s->layout = {LayoutKind::Fixed, 1}; break;
    case MA_PTYPE_U16:  s->format = "S"; s->layout = {LayoutKind::Fixed, 2}; break;
    case MA_PTYPE_U32:  s->format = "I"; s->layout = {LayoutKind::Fixed, 4}; break;
    case MA_PTYPE_U64:  s->format = "L"; s->layout = {LayoutKind::Fixed, 8}; break;
    case MA_PTYPE_F32:  s->format = "f"; s->layout = {LayoutKind::Fixed, 4}; break;
    default:            s->format = "g"; s->layout = {LayoutKind::Fixed, 8}; break;
    }
    return s;
}

bool is_signed_int(uint32_t t) { return t >= MA_PTYPE_I8 && t <= MA_PTYPE_I64; }
bool is_unsigned_int(uint32_t t) { return t >= MA_PTYPE_U8 && t <= MA_PTYPE_U64; }
bool is_int(uint32_t t) { return is_signed_int(t) || is_unsigned_int(t); }
bool is_float(uint32_t t) { return t == MA_PTYPE_F32 || t == MA_PTYPE_F64; }
bool is_numeric(uint32_t t) { return is_int(t) || is_float(t); }

uint32_t byte_width_of(uint32_t t) {
    switch (t) {
    case MA_PTYPE_I8:  case MA_PTYPE_U8:  return 1;
    case MA_PTYPE_I16: case MA_PTYPE_U16: return 2;
    case MA_PTYPE_I32: case MA_PTYPE_U32: case MA_PTYPE_F32: return 4;
    case MA_PTYPE_I64: case MA_PTYPE_U64: case MA_PTYPE_F64: return 8;
    default: return 0;
    }
}

uint32_t promote_numeric(uint32_t a, uint32_t b) {
    if (!is_numeric(a) || !is_numeric(b))
        throw Error(MA_ENOTSUP, "arithmetic operator requires numeric operands");
    if (a == MA_PTYPE_F64 || b == MA_PTYPE_F64) return MA_PTYPE_F64;
    if (a == MA_PTYPE_F32 || b == MA_PTYPE_F32) {
        const uint32_t other = a == MA_PTYPE_F32 ? b : a;
        if (other == MA_PTYPE_F32 || byte_width_of(other) <= 2) return MA_PTYPE_F32;
        return MA_PTYPE_F64;
    }
    if (a == b) return a;
    if (is_signed_int(a) && is_signed_int(b)) return std::max(a, b);
    if (is_unsigned_int(a) && is_unsigned_int(b)) return std::max(a, b);
    const uint32_t s = is_signed_int(a) ? a : b;
    const uint32_t u = is_unsigned_int(a) ? a : b;
    const uint32_t sw = byte_width_of(s), uw = byte_width_of(u);
    if (uw == 8) throw Error(MA_ENOTSUP, "mixed signed and uint64 operands require an explicit cast");
    if (uw < sw) return s;
    if (uw == 1) return MA_PTYPE_I16;
    if (uw == 2) return MA_PTYPE_I32;
    return MA_PTYPE_I64;
}

uint32_t cmp_domain_type(uint32_t a, uint32_t b) {
    if (a == MA_PTYPE_BOOL && b == MA_PTYPE_BOOL) return MA_PTYPE_BOOL;
    const uint32_t promo = promote_numeric(a, b);
    if (promo == MA_PTYPE_F64) return MA_PTYPE_F64;
    if (promo == MA_PTYPE_F32) return MA_PTYPE_F32;
    if (is_unsigned_int(promo)) return MA_PTYPE_U64;
    return MA_PTYPE_I64;
}

struct NodePlan {
    ma_expr_node spec{};
    std::shared_ptr<const Schema> schema;
    uint32_t ptype = UINT32_MAX;
    bool can_be_null = false;
    bool inst_can_error = false;
    bool needed = false;
};

std::vector<NodePlan> validate_dag(const TableView& source, const ma_expr_node* nodes, int64_t num_nodes,
                                   const ma_project_options& opts) {
    const bool checked = opts.overflow_mode == MA_OVERFLOW_CHECKED;
    std::vector<NodePlan> plans(static_cast<size_t>(num_nodes));
    for (int64_t i = 0; i < num_nodes; ++i) {
        const auto& node = checked_options(&nodes[i], MA_ARROW_ABI_VERSION);
        if (node.op > MA_EXPR_COALESCE)
            throw Error(MA_ENOTSUP, "unknown expression operator");
        auto& plan = plans[static_cast<size_t>(i)];
        plan.spec = node;

        switch (node.op) {
        case MA_EXPR_COLUMN: {
            if (node.lhs < 0 || static_cast<uint64_t>(node.lhs) >= source.columns.size() ||
                node.rhs != -1 || node.scalar_bits != 0)
                throw Error(MA_EINVAL, "invalid column reference expression node");
            plan.schema = source.columns[static_cast<size_t>(node.lhs)].schema;
            if (const auto pt = ptype_of(*plan.schema)) plan.ptype = *pt;
            plan.can_be_null = nullable(*plan.schema) || plan.schema->layout.kind == LayoutKind::Null;
            break;
        }
        case MA_EXPR_SCALAR_INT64:
        case MA_EXPR_SCALAR_FLOAT64:
        case MA_EXPR_SCALAR_BOOL: {
            if (node.lhs != -1 || node.rhs != -1)
                throw Error(MA_EINVAL, "scalar expression node cannot reference child nodes");
            if (node.op == MA_EXPR_SCALAR_BOOL && node.scalar_bits > 1)
                throw Error(MA_EINVAL, "Boolean scalar expression node requires 0 or 1");
            plan.ptype = node.op == MA_EXPR_SCALAR_INT64 ? MA_PTYPE_I64
                       : node.op == MA_EXPR_SCALAR_FLOAT64 ? MA_PTYPE_F64
                       : MA_PTYPE_BOOL;
            plan.schema = schema_for_ptype(plan.ptype, false);
            plan.can_be_null = false;
            break;
        }
        case MA_EXPR_NEG:
        case MA_EXPR_NOT:
        case MA_EXPR_IS_NULL:
        case MA_EXPR_IS_VALID:
        case MA_EXPR_CAST_INT64:
        case MA_EXPR_CAST_FLOAT64:
        case MA_EXPR_CAST_BOOL:
        case MA_EXPR_CAST_INT32:
        case MA_EXPR_CAST_FLOAT32: {
            if (node.lhs < 0 || node.lhs >= i || node.rhs != -1 || node.scalar_bits != 0)
                throw Error(MA_EINVAL, "invalid unary expression node");
            const auto& child = plans[static_cast<size_t>(node.lhs)];
            const bool child_null = child.can_be_null;
            if (node.op == MA_EXPR_IS_NULL || node.op == MA_EXPR_IS_VALID) {
                if (extension(*child.schema))
                    throw Error(MA_ENOTSUP, "IS_NULL and IS_VALID do not support extension types");
                plan.ptype = MA_PTYPE_BOOL;
                plan.schema = schema_for_ptype(MA_PTYPE_BOOL, false);
                plan.can_be_null = false;
            } else if (node.op == MA_EXPR_NOT) {
                if (child.ptype != MA_PTYPE_BOOL)
                    throw Error(MA_ENOTSUP, "logical NOT requires a Boolean operand");
                plan.ptype = MA_PTYPE_BOOL;
                plan.schema = schema_for_ptype(MA_PTYPE_BOOL, child_null);
                plan.can_be_null = child_null;
            } else if (node.op == MA_EXPR_NEG) {
                if (!is_signed_int(child.ptype) && !is_float(child.ptype))
                    throw Error(MA_ENOTSUP, "unary negation requires signed integer or float operand");
                plan.ptype = child.ptype;
                plan.schema = schema_for_ptype(plan.ptype, child_null);
                plan.can_be_null = child_null;
                plan.inst_can_error = checked && is_signed_int(child.ptype);
            } else if (node.op == MA_EXPR_CAST_BOOL) {
                if (child.ptype == UINT32_MAX)
                    throw Error(MA_ENOTSUP, "CAST_BOOL requires Boolean, integer or float operand");
                plan.ptype = MA_PTYPE_BOOL;
                plan.schema = schema_for_ptype(MA_PTYPE_BOOL, child_null);
                plan.can_be_null = child_null;
            } else if (node.op == MA_EXPR_CAST_INT32) {
                if (child.ptype == UINT32_MAX)
                    throw Error(MA_ENOTSUP, "CAST_INT32 requires Boolean, integer or float operand");
                plan.ptype = MA_PTYPE_I32;
                plan.schema = schema_for_ptype(MA_PTYPE_I32, child_null);
                plan.can_be_null = child_null;
                plan.inst_can_error = checked && (is_float(child.ptype) || child.ptype == MA_PTYPE_I64 ||
                                                  child.ptype == MA_PTYPE_U32 || child.ptype == MA_PTYPE_U64);
            } else if (node.op == MA_EXPR_CAST_INT64) {
                if (child.ptype == UINT32_MAX)
                    throw Error(MA_ENOTSUP, "CAST_INT64 requires Boolean, integer or float operand");
                plan.ptype = MA_PTYPE_I64;
                plan.schema = schema_for_ptype(MA_PTYPE_I64, child_null);
                plan.can_be_null = child_null;
                plan.inst_can_error = checked && (is_float(child.ptype) || child.ptype == MA_PTYPE_U64);
            } else if (node.op == MA_EXPR_CAST_FLOAT32) {
                if (child.ptype == UINT32_MAX)
                    throw Error(MA_ENOTSUP, "CAST_FLOAT32 requires Boolean, integer or float operand");
                plan.ptype = MA_PTYPE_F32;
                plan.schema = schema_for_ptype(MA_PTYPE_F32, child_null);
                plan.can_be_null = child_null;
            } else {
                if (child.ptype == UINT32_MAX)
                    throw Error(MA_ENOTSUP, "CAST_FLOAT64 requires Boolean, integer or float operand");
                plan.ptype = MA_PTYPE_F64;
                plan.schema = schema_for_ptype(MA_PTYPE_F64, child_null);
                plan.can_be_null = child_null;
            }
            break;
        }
        case MA_EXPR_IF_ELSE: {
            if (node.lhs < 0 || node.lhs >= i || node.rhs < 0 || node.rhs >= i ||
                node.scalar_bits >= static_cast<uint64_t>(i))
                throw Error(MA_EINVAL, "invalid IF_ELSE expression node");
            const auto& cond = plans[static_cast<size_t>(node.lhs)];
            const auto& tc = plans[static_cast<size_t>(node.rhs)];
            const auto& ec = plans[static_cast<size_t>(node.scalar_bits)];
            if (cond.ptype != MA_PTYPE_BOOL)
                throw Error(MA_ENOTSUP, "IF_ELSE condition requires a Boolean operand");
            if (tc.ptype == MA_PTYPE_BOOL && ec.ptype == MA_PTYPE_BOOL) {
                plan.ptype = MA_PTYPE_BOOL;
            } else {
                plan.ptype = promote_numeric(tc.ptype, ec.ptype);
            }
            plan.can_be_null = cond.can_be_null || tc.can_be_null || ec.can_be_null;
            plan.schema = schema_for_ptype(plan.ptype, plan.can_be_null);
            break;
        }
        case MA_EXPR_COALESCE: {
            if (node.lhs < 0 || node.lhs >= i || node.rhs < 0 || node.rhs >= i || node.scalar_bits != 0)
                throw Error(MA_EINVAL, "invalid binary expression node");
            const auto& lc = plans[static_cast<size_t>(node.lhs)];
            const auto& rc = plans[static_cast<size_t>(node.rhs)];
            if (lc.ptype == MA_PTYPE_BOOL && rc.ptype == MA_PTYPE_BOOL) {
                plan.ptype = MA_PTYPE_BOOL;
            } else {
                plan.ptype = promote_numeric(lc.ptype, rc.ptype);
            }
            plan.can_be_null = lc.can_be_null && rc.can_be_null;
            plan.schema = schema_for_ptype(plan.ptype, plan.can_be_null);
            break;
        }
        default: {
            if (node.lhs < 0 || node.lhs >= i || node.rhs < 0 || node.rhs >= i || node.scalar_bits != 0)
                throw Error(MA_EINVAL, "invalid binary expression node");
            const auto& lc = plans[static_cast<size_t>(node.lhs)];
            const auto& rc = plans[static_cast<size_t>(node.rhs)];
            const bool any_null = lc.can_be_null || rc.can_be_null;
            if (node.op == MA_EXPR_AND || node.op == MA_EXPR_OR) {
                if (lc.ptype != MA_PTYPE_BOOL || rc.ptype != MA_PTYPE_BOOL)
                    throw Error(MA_ENOTSUP, "logical AND/OR requires Boolean operands");
                plan.ptype = MA_PTYPE_BOOL;
                plan.can_be_null = any_null;
                plan.schema = schema_for_ptype(MA_PTYPE_BOOL, any_null);
            } else if (node.op >= MA_EXPR_EQ && node.op <= MA_EXPR_GE) {
                (void)cmp_domain_type(lc.ptype, rc.ptype);
                plan.ptype = MA_PTYPE_BOOL;
                plan.can_be_null = any_null;
                plan.schema = schema_for_ptype(MA_PTYPE_BOOL, any_null);
            } else {
                plan.ptype = promote_numeric(lc.ptype, rc.ptype);
                const bool div_wrap_null = node.op == MA_EXPR_DIV && is_int(plan.ptype) && !checked;
                plan.can_be_null = any_null || div_wrap_null;
                plan.schema = schema_for_ptype(plan.ptype, plan.can_be_null);
                plan.inst_can_error = checked && is_int(plan.ptype);
            }
            break;
        }
        }
    }
    return plans;
}

void propagate_needed(std::vector<NodePlan>& plans) {
    for (int64_t i = static_cast<int64_t>(plans.size()) - 1; i >= 0; --i) {
        if (!plans[static_cast<size_t>(i)].needed) continue;
        const auto& spec = plans[static_cast<size_t>(i)].spec;
        if (spec.op == MA_EXPR_COLUMN) continue;
        if (spec.lhs >= 0) plans[static_cast<size_t>(spec.lhs)].needed = true;
        if (spec.rhs >= 0) plans[static_cast<size_t>(spec.rhs)].needed = true;
        if (spec.op == MA_EXPR_IF_ELSE)
            plans[static_cast<size_t>(spec.scalar_bits)].needed = true;
    }
}

void check_gpu_dag(ma_context* context, const TableView& source, uint64_t rows, const std::vector<NodePlan>& plans) {
#if MA_ENABLE_METAL
    if (storage_kind(context) != MA_BUFFER_METAL || rows > UINT32_MAX)
        throw Error(MA_ENOTSUP, "GPU project requires Metal shared storage and fewer than 2^32 rows");
#else
    (void)context;
    (void)source;
    (void)rows;
    (void)plans;
    throw Error(MA_ENOTSUP, "GPU execution is disabled in this build");
#endif
    for (const auto& plan : plans) {
        if (!plan.needed || plan.spec.op != MA_EXPR_COLUMN) continue;
        const uint32_t pt = plan.ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plan.ptype;
        gpu::check_project_input(context, source.columns[static_cast<size_t>(plan.spec.lhs)], pt);
    }
}

bool every_root_nullable(const TableView& table) {
    return std::all_of(table.columns.begin(), table.columns.end(),
                       [](const ChunkedView& column) { return nullable(*column.schema); });
}

struct TargetRequest {
    size_t node_idx = 0;
    uint32_t slot = 0;
    std::shared_ptr<const Schema> schema;
    bool is_temp = false;
};

void node_children(const ma_expr_node& spec, int64_t (&kids)[3], size_t& count) {
    count = 0;
    if (spec.op == MA_EXPR_COLUMN) return;
    if (spec.lhs >= 0) kids[count++] = spec.lhs;
    if (spec.rhs >= 0) kids[count++] = spec.rhs;
    if (spec.op == MA_EXPR_IF_ELSE) kids[count++] = static_cast<int64_t>(spec.scalar_bits);
}

std::vector<size_t> collect_subgraph(const std::vector<NodePlan>& plans, const std::vector<int32_t>& materialized_slot,
                                     const std::vector<TargetRequest>& targets) {
    std::vector<uint8_t> mark(plans.size(), 0);
    for (const auto& t : targets) mark[t.node_idx] = 1;
    for (int64_t i = static_cast<int64_t>(plans.size()) - 1; i >= 0; --i) {
        const auto idx = static_cast<size_t>(i);
        if (!mark[idx]) continue;
        if (materialized_slot[idx] >= 0 || plans[idx].spec.op == MA_EXPR_COLUMN) continue;
        int64_t kids[3];
        size_t kc = 0;
        node_children(plans[idx].spec, kids, kc);
        for (size_t k = 0; k < kc; ++k) mark[static_cast<size_t>(kids[k])] = 1;
    }
    std::vector<size_t> sub;
    sub.reserve(plans.size());
    for (size_t i = 0; i < plans.size(); ++i)
        if (mark[i]) sub.push_back(i);
    return sub;
}

std::vector<size_t> sethi_ullman_order(const std::vector<NodePlan>& plans,
                                       const std::vector<int32_t>& materialized_slot,
                                       const std::vector<TargetRequest>& targets,
                                       const std::vector<size_t>& sub) {
    std::vector<uint32_t> label(plans.size(), 0);
    for (size_t idx : sub) {
        if (materialized_slot[idx] >= 0 || plans[idx].spec.op == MA_EXPR_COLUMN ||
            plans[idx].spec.op == MA_EXPR_SCALAR_INT64 || plans[idx].spec.op == MA_EXPR_SCALAR_FLOAT64 ||
            plans[idx].spec.op == MA_EXPR_SCALAR_BOOL) {
            label[idx] = 1;
            continue;
        }
        int64_t kids[3];
        size_t kc = 0;
        node_children(plans[idx].spec, kids, kc);
        uint32_t kl[3]{};
        for (size_t k = 0; k < kc; ++k) kl[k] = label[static_cast<size_t>(kids[k])];
        std::sort(kl, kl + kc, std::greater<uint32_t>());
        uint32_t need = 1;
        for (size_t k = 0; k < kc; ++k) need = std::max(need, kl[k] + static_cast<uint32_t>(k));
        label[idx] = need;
    }
    std::vector<uint8_t> visited(plans.size(), 0);
    std::vector<size_t> order;
    order.reserve(sub.size());
    auto dfs = [&](auto&& self, size_t idx) -> void {
        if (visited[idx]) return;
        visited[idx] = 1;
        if (materialized_slot[idx] < 0 && plans[idx].spec.op != MA_EXPR_COLUMN) {
            int64_t kids[3];
            size_t kc = 0;
            node_children(plans[idx].spec, kids, kc);
            size_t child_idx[3]{};
            for (size_t k = 0; k < kc; ++k) child_idx[k] = static_cast<size_t>(kids[k]);
            std::stable_sort(child_idx, child_idx + kc,
                             [&](size_t a, size_t b) { return label[a] > label[b]; });
            for (size_t k = 0; k < kc; ++k) self(self, child_idx[k]);
        }
        order.push_back(idx);
    };
    std::vector<size_t> roots;
    roots.reserve(targets.size());
    for (const auto& t : targets) roots.push_back(t.node_idx);
    std::stable_sort(roots.begin(), roots.end(), [&](size_t a, size_t b) { return label[a] > label[b]; });
    for (size_t r : roots) dfs(dfs, r);
    return order;
}

std::optional<gpu::ProjectStageSpec> try_build_stage_with_order(const TableView& source,
                                                                const std::vector<NodePlan>& plans,
                                                                const std::vector<int32_t>& materialized_slot,
                                                                const std::vector<TargetRequest>& targets,
                                                                const std::vector<size_t>& sub,
                                                                uint32_t& out_max_reg) {
    out_max_reg = UINT32_MAX;
    std::vector<uint8_t> pinned(plans.size(), 0);
    for (const auto& t : targets) pinned[t.node_idx] = 1;

    std::vector<uint32_t> uses(plans.size(), 0);
    for (size_t idx : sub) {
        if (materialized_slot[idx] >= 0 || plans[idx].spec.op == MA_EXPR_COLUMN) continue;
        int64_t kids[3];
        size_t kc = 0;
        node_children(plans[idx].spec, kids, kc);
        for (size_t k = 0; k < kc; ++k) ++uses[static_cast<size_t>(kids[k])];
    }

    gpu::ProjectStageSpec stage;
    stage.insts.reserve(sub.size());
    uint32_t free_mask = (1u << MA_PROJECT_MAX_REGS) - 1u;
    uint32_t peak_reg = 0;
    std::vector<uint32_t> reg_of(plans.size(), UINT32_MAX);

    auto find_or_add_input = [&](const gpu::ProjectInputSpec& cand) -> std::optional<uint32_t> {
        for (size_t i = 0; i < stage.inputs.size(); ++i) {
            if (stage.inputs[i].column == cand.column &&
                stage.inputs[i].prior_slot == cand.prior_slot &&
                stage.inputs[i].ptype == cand.ptype)
                return static_cast<uint32_t>(i);
        }
        if (stage.inputs.size() >= MA_PROJECT_MAX_INPUTS) return std::nullopt;
        stage.inputs.push_back(cand);
        return static_cast<uint32_t>(stage.inputs.size() - 1);
    };

    for (size_t idx : sub) {
        const auto& plan = plans[idx];
        const auto& spec = plan.spec;
        uint32_t op = spec.op;
        uint32_t r0 = 0, r1 = 0, r2 = 0;
        uint32_t out_t = plan.ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plan.ptype;
        uint32_t t0 = 0, t1 = 0, t2 = 0;
        uint64_t imm = 0;

        if (materialized_slot[idx] >= 0) {
            op = MA_POP_COLUMN;
            const auto inp_idx = find_or_add_input({nullptr, materialized_slot[idx], out_t});
            if (!inp_idx) return std::nullopt;
            imm = *inp_idx;
        } else if (spec.op == MA_EXPR_COLUMN) {
            op = MA_POP_COLUMN;
            const auto* col_ptr = &source.columns[static_cast<size_t>(spec.lhs)];
            const auto inp_idx = find_or_add_input({col_ptr, -1, out_t});
            if (!inp_idx) return std::nullopt;
            imm = *inp_idx;
        } else {
            if (plan.inst_can_error) stage.can_error = true;
            if (spec.op == MA_EXPR_SCALAR_INT64 || spec.op == MA_EXPR_SCALAR_FLOAT64 ||
                spec.op == MA_EXPR_SCALAR_BOOL) {
                imm = spec.scalar_bits;
            } else {
                int64_t kids[3];
                size_t kc = 0;
                node_children(spec, kids, kc);
                if (kc >= 1) {
                    const auto k0 = static_cast<size_t>(kids[0]);
                    r0 = reg_of[k0];
                    t0 = plans[k0].ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plans[k0].ptype;
                }
                if (kc >= 2) {
                    const auto k1 = static_cast<size_t>(kids[1]);
                    r1 = reg_of[k1];
                    t1 = plans[k1].ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plans[k1].ptype;
                }
                if (kc >= 3) {
                    const auto k2 = static_cast<size_t>(kids[2]);
                    r2 = reg_of[k2];
                    t2 = plans[k2].ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plans[k2].ptype;
                } else if (spec.op >= MA_EXPR_EQ && spec.op <= MA_EXPR_GE) {
                    t2 = cmp_domain_type(t0, t1);
                }
                for (size_t k = 0; k < kc; ++k) {
                    const auto ku = static_cast<size_t>(kids[k]);
                    if (--uses[ku] == 0 && !pinned[ku]) {
                        free_mask |= (1u << reg_of[ku]);
                    }
                }
            }
        }

        if (!free_mask) return std::nullopt;
        const uint32_t dst = static_cast<uint32_t>(std::countr_zero(free_mask));
        free_mask &= ~(1u << dst);
        reg_of[idx] = dst;
        if (dst > peak_reg) peak_reg = dst;

        if (uses[idx] == 0 && !pinned[idx]) {
            free_mask |= (1u << dst);
        }

        const uint32_t op_regs = (op & 0xffu) | ((dst & 0x3fu) << 8) | ((r0 & 0x3fu) << 14) |
                                 ((r1 & 0x3fu) << 20) | ((r2 & 0x3fu) << 26);
        const uint32_t types = (out_t & 0xffu) | ((t0 & 0xffu) << 8) | ((t1 & 0xffu) << 16) | ((t2 & 0xffu) << 24);
        stage.insts.push_back({imm, op_regs, types});
    }

    stage.outputs.reserve(targets.size());
    for (const auto& t : targets) {
        const auto& plan = plans[t.node_idx];
        stage.outputs.push_back({t.schema, t.slot, reg_of[t.node_idx], plan.ptype, plan.can_be_null, t.is_temp});
    }
    out_max_reg = peak_reg;
    return stage;
}

std::optional<gpu::ProjectStageSpec> try_build_stage(const TableView& source, const std::vector<NodePlan>& plans,
                                                     const std::vector<int32_t>& materialized_slot,
                                                     const std::vector<TargetRequest>& targets) {
    if (targets.empty() || targets.size() > MA_PROJECT_MAX_OUTPUTS) return std::nullopt;
    const auto sub = collect_subgraph(plans, materialized_slot, targets);
    if (sub.size() > MA_PROJECT_MAX_INSTS) return std::nullopt;

    bool any_err = false;
    for (size_t idx : sub) {
        if (materialized_slot[idx] < 0 && plans[idx].inst_can_error) {
            any_err = true;
            break;
        }
    }
    uint32_t nat_peak = UINT32_MAX;
    auto nat = try_build_stage_with_order(source, plans, materialized_slot, targets, sub, nat_peak);
    if (any_err || sub.size() <= 3) return nat;
    // For error-free subgraphs, prefer Sethi-Ullman order whenever it lowers peak register pressure
    // (unlocks 4-GPR / 8-GPR GPU kernels and avoids unnecessary spills).
    const auto su = sethi_ullman_order(plans, materialized_slot, targets, sub);
    uint32_t su_peak = UINT32_MAX;
    auto su_stage = try_build_stage_with_order(source, plans, materialized_slot, targets, su, su_peak);
    if (su_stage && (!nat || su_peak < nat_peak)) return su_stage;
    return nat;
}

void ensure_single_target_fits(const TableView& source, const std::vector<NodePlan>& plans,
                               std::vector<int32_t>& materialized_slot, uint32_t& next_slot,
                               const TargetRequest& target, std::vector<gpu::ProjectStageSpec>& stages) {
    while (true) {
        if (auto st = try_build_stage(source, plans, materialized_slot, {target})) {
            stages.push_back(std::move(*st));
            if (target.is_temp) materialized_slot[target.node_idx] = static_cast<int32_t>(target.slot);
            return;
        }
        const auto sub = collect_subgraph(plans, materialized_slot, {target});
        std::optional<size_t> best_spill;
        std::optional<gpu::ProjectStageSpec> best_stage;
        for (size_t cand : sub) {
            if (cand == target.node_idx) break;
            if (materialized_slot[cand] >= 0 || plans[cand].spec.op == MA_EXPR_COLUMN) continue;
            const auto cand_sub = collect_subgraph(plans, materialized_slot, {{cand, next_slot, nullptr, true}});
            if (cand_sub.size() < 2) continue;
            if (auto st = try_build_stage(source, plans, materialized_slot, {{cand, next_slot, nullptr, true}})) {
                best_spill = cand;
                best_stage = std::move(*st);
            }
        }
        if (!best_spill) throw Error(MA_EBACKEND, "failed to schedule expression DAG within register limits");
        stages.push_back(std::move(*best_stage));
        materialized_slot[*best_spill] = static_cast<int32_t>(next_slot++);
    }
}

std::vector<gpu::ProjectStageSpec> compile_project_stages(const TableView& source, const std::vector<NodePlan>& plans,
                                                          const std::vector<TargetRequest>& finals,
                                                          uint32_t& total_slots) {
    std::vector<gpu::ProjectStageSpec> stages;
    if (finals.empty()) return stages;
    std::vector<int32_t> materialized_slot(plans.size(), -1);
    size_t pos = 0;
    while (pos < finals.size()) {
        if (pos == 0 && finals.size() <= MA_PROJECT_MAX_OUTPUTS) {
            if (auto all = try_build_stage(source, plans, materialized_slot, finals)) {
                stages.push_back(std::move(*all));
                return stages;
            }
        }
        std::vector<TargetRequest> group{finals[pos]};
        auto best = try_build_stage(source, plans, materialized_slot, group);
        if (!best) {
            ensure_single_target_fits(source, plans, materialized_slot, total_slots, finals[pos], stages);
            materialized_slot[finals[pos].node_idx] = static_cast<int32_t>(finals[pos].slot);
            ++pos;
            continue;
        }
        size_t end = pos + 1;
        while (end < finals.size() && group.size() < MA_PROJECT_MAX_OUTPUTS) {
            group.push_back(finals[end]);
            if (auto next = try_build_stage(source, plans, materialized_slot, group)) {
                best = std::move(*next);
                ++end;
            } else {
                group.pop_back();
                break;
            }
        }
        stages.push_back(std::move(*best));
        for (size_t k = pos; k < end; ++k)
            materialized_slot[finals[k].node_idx] = static_cast<int32_t>(finals[k].slot);
        pos = end;
    }
    return stages;
}

gpu::ExprFilterPlan compile_filter_plan(const TableView& source, const std::vector<NodePlan>& plans,
                                        size_t predicate_node, uint32_t overflow_mode) {
    gpu::ExprFilterPlan res;
    res.overflow_mode = overflow_mode;
    res.can_be_null = plans[predicate_node].can_be_null;
    std::vector<int32_t> materialized_slot(plans.size(), -1);
    uint32_t next_slot = 0;

    while (true) {
        if (auto st = try_build_stage(source, plans, materialized_slot, {{predicate_node, 0, nullptr, true}})) {
            res.total_slots = next_slot;
            res.inputs = std::move(st->inputs);
            res.insts = std::move(st->insts);
            res.pred_reg = st->outputs[0].src_reg;
            res.can_error = st->can_error;
            return res;
        }
        const auto sub = collect_subgraph(plans, materialized_slot, {{predicate_node, 0, nullptr, true}});
        std::optional<size_t> best_spill;
        std::optional<gpu::ProjectStageSpec> best_stage;
        for (size_t cand : sub) {
            if (cand == predicate_node) break;
            if (materialized_slot[cand] >= 0 || plans[cand].spec.op == MA_EXPR_COLUMN) continue;
            const auto cand_sub = collect_subgraph(plans, materialized_slot, {{cand, next_slot, nullptr, true}});
            if (cand_sub.size() < 2) continue;
            if (auto st = try_build_stage(source, plans, materialized_slot, {{cand, next_slot, nullptr, true}})) {
                best_spill = cand;
                best_stage = std::move(*st);
            }
        }
        if (!best_spill) throw Error(MA_EBACKEND, "failed to schedule filter expression DAG within register limits");
        res.pre_stages.push_back(std::move(*best_stage));
        materialized_slot[*best_spill] = static_cast<int32_t>(next_slot++);
    }
}

std::optional<std::pair<size_t, gpu::IntegerPredicate>>
try_extract_integer_predicate(const TableView& source, const std::vector<NodePlan>& plans, size_t predicate_node) {
    const auto& root = plans[predicate_node].spec;
    if (root.op < MA_EXPR_EQ || root.op > MA_EXPR_GE) return std::nullopt;
    const auto& ln = plans[static_cast<size_t>(root.lhs)];
    const auto& rn = plans[static_cast<size_t>(root.rhs)];

    const NodePlan* col_node = nullptr;
    const NodePlan* lit_node = nullptr;
    uint32_t cmp_op = root.op - MA_EXPR_EQ;
    if (ln.spec.op == MA_EXPR_COLUMN && rn.spec.op == MA_EXPR_SCALAR_INT64) {
        col_node = &ln;
        lit_node = &rn;
    } else if (ln.spec.op == MA_EXPR_SCALAR_INT64 && rn.spec.op == MA_EXPR_COLUMN) {
        col_node = &rn;
        lit_node = &ln;
        switch (cmp_op) {
        case MA_COMPARE_LT: cmp_op = MA_COMPARE_GT; break;
        case MA_COMPARE_LE: cmp_op = MA_COMPARE_GE; break;
        case MA_COMPARE_GT: cmp_op = MA_COMPARE_LT; break;
        case MA_COMPARE_GE: cmp_op = MA_COMPARE_LE; break;
        default: break;
        }
    } else {
        return std::nullopt;
    }

    const auto col_idx = static_cast<size_t>(col_node->spec.lhs);
    const auto& col_schema = *source.columns[col_idx].schema;
    if (!integer_storage(col_schema) || extension(col_schema) || col_node->ptype == MA_PTYPE_U64)
        return std::nullopt;

    const int64_t lit = std::bit_cast<int64_t>(lit_node->spec.scalar_bits);
    int64_t lo = INT64_MIN, hi = INT64_MAX;
    switch (col_node->ptype) {
    case MA_PTYPE_I8:  lo = INT8_MIN;  hi = INT8_MAX;  break;
    case MA_PTYPE_I16: lo = INT16_MIN; hi = INT16_MAX; break;
    case MA_PTYPE_I32: lo = INT32_MIN; hi = INT32_MAX; break;
    case MA_PTYPE_I64: lo = INT64_MIN; hi = INT64_MAX; break;
    case MA_PTYPE_U8:  lo = 0;         hi = UINT8_MAX; break;
    case MA_PTYPE_U16: lo = 0;         hi = UINT16_MAX; break;
    case MA_PTYPE_U32: lo = 0;         hi = UINT32_MAX; break;
    default: return std::nullopt;
    }
    if (lit < lo || lit > hi) return std::nullopt;
    return std::make_pair(col_idx, gpu::IntegerPredicate{cmp_op, static_cast<uint64_t>(lit)});
}

// AND-only predicates over single-chunk columns evaluate in one GPU pass
// instead of the general register VM. Leaves are integer comparisons with an
// in-range literal or a column of the same type, is_valid(column), and a
// Boolean column or its negation. In DROP mode a row is kept exactly when
// every leaf is true and non-null, which is SQL's AND under Kleene logic.
struct ConjunctionPlan {
    std::vector<size_t> columns;   // source column per input
    std::vector<uint32_t> kinds;   // gpu::conj_* input kinds
    std::vector<gpu::ConjunctionTerm> terms;
};

std::optional<ConjunctionPlan>
try_extract_conjunction(const TableView& source, const std::vector<NodePlan>& plans, size_t predicate_node) {
    if (!source.rows) return std::nullopt;
    ConjunctionPlan out;
    auto integer_kind = [](uint32_t ptype) -> std::optional<uint32_t> {
        switch (ptype) {
        case MA_PTYPE_I8: return gpu::conj_i8;
        case MA_PTYPE_U8: return gpu::conj_u8;
        case MA_PTYPE_I16: return gpu::conj_i16;
        case MA_PTYPE_U16: return gpu::conj_u16;
        case MA_PTYPE_I32: return gpu::conj_i32;
        case MA_PTYPE_U32: return gpu::conj_u32;
        case MA_PTYPE_I64: return gpu::conj_i64;
        default: return std::nullopt;
        }
    };
    // Register a source column, upgrading a validity-only input when a later
    // leaf needs its values. Returns the input index.
    auto input = [&](const NodePlan& node, uint32_t kind) -> std::optional<uint32_t> {
        if (node.spec.op != MA_EXPR_COLUMN) return std::nullopt;
        const auto col = static_cast<size_t>(node.spec.lhs);
        const auto& column = source.columns[col];
        const auto& schema = *column.schema;
        if (schema.dictionary || extension(schema)) return std::nullopt;
        const auto layout = schema.layout.kind;
        if (kind == gpu::conj_none) {
            if (layout != LayoutKind::Fixed && layout != LayoutKind::Boolean && layout != LayoutKind::Binary)
                return std::nullopt;
        } else if (kind == gpu::conj_bool ? layout != LayoutKind::Boolean : !integer_storage(schema)) {
            return std::nullopt;
        }
        size_t nonempty = 0;
        for (const auto& chunk : *column.chunks) nonempty += chunk->length != 0;
        if (nonempty != 1) return std::nullopt;
        for (size_t i = 0; i < out.columns.size(); ++i) {
            if (out.columns[i] != col) continue;
            if (out.kinds[i] == gpu::conj_none) out.kinds[i] = kind;
            else if (kind != gpu::conj_none && out.kinds[i] != kind) return std::nullopt;
            return static_cast<uint32_t>(i);
        }
        if (out.columns.size() == gpu::conj_max_inputs) return std::nullopt;
        out.columns.push_back(col);
        out.kinds.push_back(kind);
        return static_cast<uint32_t>(out.columns.size() - 1);
    };
    auto in_range = [](uint32_t ptype, int64_t lit) {
        switch (ptype) {
        case MA_PTYPE_I8: return lit >= INT8_MIN && lit <= INT8_MAX;
        case MA_PTYPE_I16: return lit >= INT16_MIN && lit <= INT16_MAX;
        case MA_PTYPE_I32: return lit >= INT32_MIN && lit <= INT32_MAX;
        case MA_PTYPE_I64: return true;
        case MA_PTYPE_U8: return lit >= 0 && lit <= UINT8_MAX;
        case MA_PTYPE_U16: return lit >= 0 && lit <= UINT16_MAX;
        case MA_PTYPE_U32: return lit >= 0 && lit <= UINT32_MAX;
        default: return false;
        }
    };
    auto leaf = [&](const NodePlan& node) -> bool {
        if (out.terms.size() == gpu::conj_max_terms) return false;
        const auto& spec = node.spec;
        if (spec.op == MA_EXPR_IS_VALID) {
            const auto in = input(plans[static_cast<size_t>(spec.lhs)], gpu::conj_none);
            if (!in) return false;
            out.terms.push_back({gpu::conj_valid, *in, gpu::conj_scalar, 0});
            return true;
        }
        if (spec.op == MA_EXPR_COLUMN || spec.op == MA_EXPR_NOT) {
            const auto& operand = spec.op == MA_EXPR_NOT ? plans[static_cast<size_t>(spec.lhs)] : node;
            if (operand.ptype != MA_PTYPE_BOOL) return false;
            const auto in = input(operand, gpu::conj_bool);
            if (!in) return false;
            out.terms.push_back({spec.op == MA_EXPR_NOT ? gpu::conj_false : gpu::conj_true, *in, gpu::conj_scalar, 0});
            return true;
        }
        if (spec.op < MA_EXPR_EQ || spec.op > MA_EXPR_GE) return false;
        const auto& ln = plans[static_cast<size_t>(spec.lhs)];
        const auto& rn = plans[static_cast<size_t>(spec.rhs)];
        uint32_t op = spec.op - MA_EXPR_EQ;
        const auto flip = [](uint32_t cmp) {
            switch (cmp) {
            case MA_COMPARE_LT: return uint32_t{MA_COMPARE_GT};
            case MA_COMPARE_LE: return uint32_t{MA_COMPARE_GE};
            case MA_COMPARE_GT: return uint32_t{MA_COMPARE_LT};
            case MA_COMPARE_GE: return uint32_t{MA_COMPARE_LE};
            default: return cmp;
            }
        };
        if (ln.spec.op == MA_EXPR_COLUMN && rn.spec.op == MA_EXPR_COLUMN) {
            const auto kind = integer_kind(ln.ptype);
            if (!kind || ln.ptype != rn.ptype) return false;
            const auto a = input(ln, *kind), b = input(rn, *kind);
            if (!a || !b) return false;
            out.terms.push_back({op, *a, *b, 0});
            return true;
        }
        const NodePlan* col = &ln;
        const NodePlan* lit = &rn;
        if (ln.spec.op == MA_EXPR_SCALAR_INT64 && rn.spec.op == MA_EXPR_COLUMN) {
            col = &rn;
            lit = &ln;
            op = flip(op);
        }
        if (col->spec.op != MA_EXPR_COLUMN || lit->spec.op != MA_EXPR_SCALAR_INT64) return false;
        const auto kind = integer_kind(col->ptype);
        const auto value = std::bit_cast<int64_t>(lit->spec.scalar_bits);
        if (!kind || !in_range(col->ptype, value)) return false;
        const auto a = input(*col, *kind);
        if (!a) return false;
        out.terms.push_back({op, *a, gpu::conj_scalar, static_cast<uint64_t>(value)});
        return true;
    };
    // Flatten nested ANDs depth-first; any other operator rejects the plan.
    std::vector<size_t> pending{predicate_node};
    while (!pending.empty()) {
        const auto index = pending.back();
        pending.pop_back();
        const auto& node = plans[index];
        if (node.spec.op == MA_EXPR_AND) {
            pending.push_back(static_cast<size_t>(node.spec.rhs));
            pending.push_back(static_cast<size_t>(node.spec.lhs));
        } else if (!leaf(node)) {
            return std::nullopt;
        }
    }
    return out;
}

// ---- CPU SSA 256-row morsel evaluator (bit-exact match with ma_eval_ssa) ----

constexpr size_t kMorsel = 256;
constexpr size_t kMorselWords = kMorsel / 64;

struct ResolvedInputChunk {
    uint64_t begin = 0;
    uint64_t end = 0;
    const uint8_t* values = nullptr;
    const uint8_t* validity = nullptr;
    bool null_layout = false;
};

struct ResolvedProjectInput {
    bool is_slot = false;
    bool null_layout = false;
    uint32_t ptype = 0;
    const uint8_t* slot_vals = nullptr;
    const uint8_t* slot_valid = nullptr;
    std::vector<ResolvedInputChunk> chunks;
};

struct MorselState {
    alignas(64) uint64_t regs[MA_PROJECT_MAX_REGS][kMorsel];
    uint64_t valid[MA_PROJECT_MAX_REGS][kMorselWords];
    uint16_t err[MA_PROJECT_MAX_REGS][kMorsel];
};

inline uint64_t morsel_word_mask(size_t M, size_t w) noexcept {
    if (w * 64 >= M) return 0;
    const size_t rem = M - w * 64;
    return rem >= 64 ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1);
}

inline void set_all_valid_morsel(size_t M, uint64_t (&out)[kMorselWords]) noexcept {
    for (size_t w = 0; w < kMorselWords; ++w) out[w] = morsel_word_mask(M, w);
}

inline bool all_valid_morsel(size_t M, const uint64_t (&v)[kMorselWords]) noexcept {
    for (size_t w = 0; w < kMorselWords; ++w) {
        if (v[w] != morsel_word_mask(M, w)) return false;
    }
    return true;
}

inline bool none_valid_morsel(const uint64_t (&v)[kMorselWords]) noexcept {
    return (v[0] | v[1] | v[2] | v[3]) == 0;
}

inline bool mbit(const uint64_t (&v)[kMorselWords], size_t k) noexcept {
    return ((v[k >> 6] >> (k & 63)) & 1ull) != 0;
}

inline uint64_t popcount_morsel(const uint64_t (&v)[kMorselWords]) noexcept {
    return static_cast<uint64_t>(std::popcount(v[0]) + std::popcount(v[1]) +
                                 std::popcount(v[2]) + std::popcount(v[3]));
}

inline void extract_bitmap_morsel(const uint8_t* bmp, uint64_t bit_offset, size_t M,
                                  uint64_t (&out)[kMorselWords]) noexcept {
    out[0] = out[1] = out[2] = out[3] = 0;
    const size_t nw = (M + 63) / 64;
    for (size_t w = 0; w < nw; ++w) {
        const auto cnt = static_cast<unsigned>(std::min<size_t>(64, M - w * 64));
        out[w] = cpu::load_bits(bmp, bit_offset + w * 64, cnt);
    }
}

inline void pack_bool_regs_morsel(const uint64_t* reg_ptr, size_t M,
                                  uint64_t (&out)[kMorselWords]) noexcept {
    out[0] = out[1] = out[2] = out[3] = 0;
    const size_t nw = (M + 63) / 64;
    for (size_t w = 0; w < nw; ++w) {
        const size_t lim = std::min<size_t>(64, M - w * 64);
        const uint64_t* rp = reg_ptr + w * 64;
        uint64_t word = 0;
        for (size_t b = 0; b < lim; ++b) word |= (rp[b] != 0ull ? 1ull : 0ull) << b;
        out[w] = word;
    }
}

inline void unpack_bool_words_morsel(const uint64_t (&words)[kMorselWords], size_t M,
                                     uint64_t* dst) noexcept {
    for (size_t k = 0; k < M; ++k) {
        dst[k] = (words[k >> 6] >> (k & 63)) & 1ull;
    }
}

inline void copy_masked_regs(uint64_t* dst, const uint64_t* src,
                             const uint64_t (&valid)[kMorselWords], size_t M) noexcept {
    if (all_valid_morsel(M, valid)) {
        std::memcpy(dst, src, M * sizeof(uint64_t));
    } else if (none_valid_morsel(valid)) {
        std::memset(dst, 0, M * sizeof(uint64_t));
    } else {
        for (size_t k = 0; k < M; ++k) {
            const uint64_t mask = uint64_t{0} - ((valid[k >> 6] >> (k & 63)) & 1ull);
            dst[k] = src[k] & mask;
        }
    }
}

uint64_t load_single_reg_bits(const uint8_t* values, uint64_t idx, uint32_t pt) noexcept {
    switch (pt) {
    case MA_PTYPE_BOOL: return cpu::bit(values, idx) ? 1ull : 0ull;
    case MA_PTYPE_I8:   { int8_t v; std::memcpy(&v, values + idx, 1); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
    case MA_PTYPE_I16:  { int16_t v; std::memcpy(&v, values + idx * 2, 2); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
    case MA_PTYPE_I32:  { int32_t v; std::memcpy(&v, values + idx * 4, 4); return static_cast<uint64_t>(static_cast<int64_t>(v)); }
    case MA_PTYPE_I64:  { uint64_t v; std::memcpy(&v, values + idx * 8, 8); return v; }
    case MA_PTYPE_U8:   { uint8_t v; std::memcpy(&v, values + idx, 1); return v; }
    case MA_PTYPE_U16:  { uint16_t v; std::memcpy(&v, values + idx * 2, 2); return v; }
    case MA_PTYPE_U32:  { uint32_t v; std::memcpy(&v, values + idx * 4, 4); return v; }
    case MA_PTYPE_U64:  { uint64_t v; std::memcpy(&v, values + idx * 8, 8); return v; }
    case MA_PTYPE_F32:  { uint32_t v; std::memcpy(&v, values + idx * 4, 4); return v; }
    case MA_PTYPE_F64:  { uint64_t v; std::memcpy(&v, values + idx * 8, 8); return v; }
    default:            return 0;
    }
}

void load_contiguous_values_morsel(const uint8_t* values, uint64_t loc0, size_t M, uint32_t pt,
                                   const uint64_t (&valid)[kMorselWords], uint64_t* dst) noexcept {
    if (pt == MA_PTYPE_VALIDITY_ONLY || none_valid_morsel(valid)) {
        std::memset(dst, 0, M * sizeof(uint64_t));
        return;
    }
    switch (pt) {
    case MA_PTYPE_BOOL: {
        uint64_t bwords[kMorselWords];
        extract_bitmap_morsel(values, loc0, M, bwords);
        for (size_t w = 0; w < kMorselWords; ++w) bwords[w] &= valid[w];
        unpack_bool_words_morsel(bwords, M, dst);
        return;
    }
    case MA_PTYPE_I8: {
        const auto* p = reinterpret_cast<const int8_t*>(values + loc0);
        for (size_t k = 0; k < M; ++k) dst[k] = static_cast<uint64_t>(static_cast<int64_t>(p[k]));
        break;
    }
    case MA_PTYPE_I16: {
        const uint8_t* p = values + loc0 * 2;
        for (size_t k = 0; k < M; ++k) {
            int16_t v;
            std::memcpy(&v, p + k * 2, 2);
            dst[k] = static_cast<uint64_t>(static_cast<int64_t>(v));
        }
        break;
    }
    case MA_PTYPE_I32: {
        const uint8_t* p = values + loc0 * 4;
        for (size_t k = 0; k < M; ++k) {
            int32_t v;
            std::memcpy(&v, p + k * 4, 4);
            dst[k] = static_cast<uint64_t>(static_cast<int64_t>(v));
        }
        break;
    }
    case MA_PTYPE_I64:
    case MA_PTYPE_U64:
    case MA_PTYPE_F64:
        std::memcpy(dst, values + loc0 * 8, M * 8);
        break;
    case MA_PTYPE_U8: {
        const uint8_t* p = values + loc0;
        for (size_t k = 0; k < M; ++k) dst[k] = p[k];
        break;
    }
    case MA_PTYPE_U16: {
        const uint8_t* p = values + loc0 * 2;
        for (size_t k = 0; k < M; ++k) {
            uint16_t v;
            std::memcpy(&v, p + k * 2, 2);
            dst[k] = v;
        }
        break;
    }
    case MA_PTYPE_U32:
    case MA_PTYPE_F32: {
        const uint8_t* p = values + loc0 * 4;
        for (size_t k = 0; k < M; ++k) {
            uint32_t v;
            std::memcpy(&v, p + k * 4, 4);
            dst[k] = v;
        }
        break;
    }
    default:
        std::memset(dst, 0, M * sizeof(uint64_t));
        return;
    }
    if (!all_valid_morsel(M, valid)) {
        for (size_t k = 0; k < M; ++k) {
            dst[k] &= uint64_t{0} - ((valid[k >> 6] >> (k & 63)) & 1ull);
        }
    }
}

void load_input_morsel(const ResolvedProjectInput& inp, uint64_t row0, size_t M,
                       uint64_t (&out_valid)[kMorselWords], uint64_t* out_regs) noexcept {
    if (inp.is_slot) {
        if (inp.slot_valid) {
            extract_bitmap_morsel(inp.slot_valid, row0, M, out_valid);
        } else {
            set_all_valid_morsel(M, out_valid);
        }
        load_contiguous_values_morsel(inp.slot_vals, row0, M, inp.ptype, out_valid, out_regs);
        return;
    }
    if (inp.null_layout || inp.chunks.empty()) {
        out_valid[0] = out_valid[1] = out_valid[2] = out_valid[3] = 0;
        std::memset(out_regs, 0, M * sizeof(uint64_t));
        return;
    }
    size_t ci = 0;
    if (inp.chunks.size() > 1) {
        const auto it = std::upper_bound(
            inp.chunks.begin(), inp.chunks.end(), row0,
            [](uint64_t r, const ResolvedInputChunk& c) { return r < c.end; });
        ci = static_cast<size_t>(it - inp.chunks.begin());
    }
    const auto& c0 = inp.chunks[ci];
    if (row0 + M <= c0.end) {
        if (c0.null_layout) {
            out_valid[0] = out_valid[1] = out_valid[2] = out_valid[3] = 0;
            std::memset(out_regs, 0, M * sizeof(uint64_t));
            return;
        }
        const uint64_t loc0 = row0 - c0.begin;
        if (c0.validity) {
            extract_bitmap_morsel(c0.validity, loc0, M, out_valid);
        } else {
            set_all_valid_morsel(M, out_valid);
        }
        load_contiguous_values_morsel(c0.values, loc0, M, inp.ptype, out_valid, out_regs);
        return;
    }

    out_valid[0] = out_valid[1] = out_valid[2] = out_valid[3] = 0;
    for (size_t k = 0; k < M; ++k) {
        const uint64_t r = row0 + k;
        while (r >= inp.chunks[ci].end) ++ci;
        const auto& ch = inp.chunks[ci];
        if (ch.null_layout) {
            out_regs[k] = 0;
            continue;
        }
        const uint64_t loc = r - ch.begin;
        const bool is_v = !ch.validity || cpu::bit(ch.validity, loc);
        if (is_v) {
            out_valid[k >> 6] |= (1ull << (k & 63));
            out_regs[k] = (inp.ptype == MA_PTYPE_VALIDITY_ONLY) ? 0ull : load_single_reg_bits(ch.values, loc, inp.ptype);
        } else {
            out_regs[k] = 0;
        }
    }
}

uint32_t canon_f32(uint32_t u) noexcept {
    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
}

uint64_t canon_f64(uint64_t u) noexcept {
    return (u & 0x7fffffffffffffffull) > 0x7ff0000000000000ull ? 0x7ff8000000000000ull : u;
}

uint64_t norm_int_reg(uint64_t bits, uint32_t t) noexcept {
    switch (t) {
    case MA_PTYPE_BOOL: return bits & 1ull;
    case MA_PTYPE_I8:   return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(static_cast<uint8_t>(bits))));
    case MA_PTYPE_I16:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(static_cast<uint16_t>(bits))));
    case MA_PTYPE_I32:  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(bits))));
    case MA_PTYPE_I64:  return bits;
    case MA_PTYPE_U8:   return static_cast<uint8_t>(bits);
    case MA_PTYPE_U16:  return static_cast<uint16_t>(bits);
    case MA_PTYPE_U32:  return static_cast<uint32_t>(bits);
    default:            return bits;
    }
}

double reg_to_f64(uint64_t bits, uint32_t t) noexcept {
    if (t == MA_PTYPE_F64) return std::bit_cast<double>(bits);
    if (t == MA_PTYPE_F32) return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(bits)));
    if (t == MA_PTYPE_BOOL || is_unsigned_int(t)) return static_cast<double>(bits);
    return static_cast<double>(std::bit_cast<int64_t>(bits));
}

float reg_to_f32(uint64_t bits, uint32_t t) noexcept {
    if (t == MA_PTYPE_F32) return std::bit_cast<float>(static_cast<uint32_t>(bits));
    if (t == MA_PTYPE_F64) return static_cast<float>(std::bit_cast<double>(bits));
    if (t == MA_PTYPE_BOOL || is_unsigned_int(t)) return static_cast<float>(bits);
    return static_cast<float>(std::bit_cast<int64_t>(bits));
}

uint64_t convert_promoted_cpu(uint64_t bits, uint32_t src_t, uint32_t out_t) noexcept {
    if (src_t == out_t) return bits;
    if (out_t == MA_PTYPE_F64) return canon_f64(std::bit_cast<uint64_t>(reg_to_f64(bits, src_t)));
    if (out_t == MA_PTYPE_F32) return canon_f32(std::bit_cast<uint32_t>(reg_to_f32(bits, src_t)));
    return bits;
}

bool signed_fits(int64_t v, uint32_t t) noexcept {
    switch (t) {
    case MA_PTYPE_I8:  return v >= INT8_MIN && v <= INT8_MAX;
    case MA_PTYPE_I16: return v >= INT16_MIN && v <= INT16_MAX;
    case MA_PTYPE_I32: return v >= INT32_MIN && v <= INT32_MAX;
    default:           return true;
    }
}

bool unsigned_fits(uint64_t v, uint32_t t) noexcept {
    switch (t) {
    case MA_PTYPE_U8:  return v <= UINT8_MAX;
    case MA_PTYPE_U16: return v <= UINT16_MAX;
    case MA_PTYPE_U32: return v <= UINT32_MAX;
    default:           return true;
    }
}

int64_t signed_min_of(uint32_t t) noexcept {
    switch (t) {
    case MA_PTYPE_I8:  return INT8_MIN;
    case MA_PTYPE_I16: return INT16_MIN;
    case MA_PTYPE_I32: return INT32_MIN;
    default:           return INT64_MIN;
    }
}

void record_row_err(parallel::EarliestError& earliest_err, uint64_t global_row, uint16_t err) noexcept {
    const uint64_t key = (global_row << 8) | static_cast<uint64_t>(err & 0xffu);
    if ((err & 1u) == 0u) {
        earliest_err.record(key, MA_EINVAL, "integer division by zero");
    } else {
        earliest_err.record(key, MA_EOVERFLOW, "integer overflow in projection");
    }
}

void eval_morsel_inst_with_err(const gpu::ProjectInstSpec& inst, uint32_t pc, bool checked,
                               size_t M, MorselState& ms) noexcept {
    const uint32_t op    = inst.op_regs & 0xffu;
    const uint32_t dst   = (inst.op_regs >> 8) & 0x3fu;
    const uint32_t r0    = (inst.op_regs >> 14) & 0x3fu;
    const uint32_t r1    = (inst.op_regs >> 20) & 0x3fu;
    const uint32_t r2    = (inst.op_regs >> 26) & 0x3fu;
    const uint32_t out_t = inst.types & 0xffu;
    const uint32_t t0    = (inst.types >> 8) & 0xffu;
    const uint32_t t1    = (inst.types >> 16) & 0xffu;
    const uint32_t t2    = (inst.types >> 24) & 0xffu;

    const auto div0_tok = static_cast<uint16_t>(pc << 1);
    const auto ovf_tok  = static_cast<uint16_t>((pc << 1) | 1u);

    uint64_t tmp_bits[kMorsel];
    uint16_t tmp_err[kMorsel];
    uint64_t out_valid[kMorselWords]{};

    for (size_t k = 0; k < M; ++k) {
        bool valid = false;
        uint64_t out_bits = 0;
        uint16_t dst_err = 0xffffu;

        const bool v0_ok = mbit(ms.valid[r0], k);
        const bool v1_ok = mbit(ms.valid[r1], k);
        const bool v2_ok = mbit(ms.valid[r2], k);
        const uint64_t b0 = ms.regs[r0][k];
        const uint64_t b1 = ms.regs[r1][k];
        const uint64_t b2 = ms.regs[r2][k];
        const uint16_t e0 = ms.err[r0][k];
        const uint16_t e1 = ms.err[r1][k];
        const uint16_t e2 = ms.err[r2][k];

        if (op == MA_POP_IS_NULL || op == MA_POP_IS_VALID) {
            dst_err = e0;
            if (dst_err == 0xffffu) {
                valid = true;
                out_bits = (op == MA_POP_IS_NULL) ? (v0_ok ? 0ull : 1ull) : (v0_ok ? 1ull : 0ull);
            }
        } else if (op == MA_POP_IF_ELSE) {
            dst_err = e0;
            if (dst_err == 0xffffu && v0_ok) {
                const bool cond = b0 != 0ull;
                dst_err = cond ? e1 : e2;
                const bool br_ok = cond ? v1_ok : v2_ok;
                if (dst_err == 0xffffu && br_ok) {
                    valid = true;
                    out_bits = convert_promoted_cpu(cond ? b1 : b2, cond ? t1 : t2, out_t);
                }
            }
        } else if (op == MA_POP_COALESCE) {
            dst_err = e0;
            if (dst_err == 0xffffu) {
                if (v0_ok) {
                    valid = true;
                    out_bits = convert_promoted_cpu(b0, t0, out_t);
                } else {
                    dst_err = e1;
                    if (dst_err == 0xffffu && v1_ok) {
                        valid = true;
                        out_bits = convert_promoted_cpu(b1, t1, out_t);
                    }
                }
            }
        } else if (op == MA_POP_AND || op == MA_POP_OR) {
            dst_err = std::min(e0, e1);
            if (dst_err == 0xffffu) {
                const bool lb = v0_ok && (b0 != 0ull);
                const bool rb = v1_ok && (b1 != 0ull);
                if (op == MA_POP_AND) {
                    if ((v0_ok && !lb) || (v1_ok && !rb)) { valid = true; out_bits = 0ull; }
                    else if (v0_ok && v1_ok) { valid = true; out_bits = 1ull; }
                } else {
                    if ((v0_ok && lb) || (v1_ok && rb)) { valid = true; out_bits = 1ull; }
                    else if (v0_ok && v1_ok) { valid = true; out_bits = 0ull; }
                }
            }
        } else if (op == MA_POP_NEG || op == MA_POP_NOT || op == MA_POP_CAST_I64 ||
                   op == MA_POP_CAST_F64 || op == MA_POP_CAST_BOOL ||
                   op == MA_POP_CAST_INT32 || op == MA_POP_CAST_FLOAT32) {
            dst_err = e0;
            if (dst_err == 0xffffu && v0_ok) {
                valid = true;
                if (op == MA_POP_NOT) {
                    out_bits = (b0 == 0ull) ? 1ull : 0ull;
                } else if (op == MA_POP_NEG) {
                    if (out_t == MA_PTYPE_F64) {
                        out_bits = b0 ^ 0x8000000000000000ull;
                    } else if (out_t == MA_PTYPE_F32) {
                        out_bits = static_cast<uint32_t>(b0) ^ 0x80000000u;
                    } else {
                        const int64_t a = std::bit_cast<int64_t>(b0);
                        if (checked && a == signed_min_of(out_t)) dst_err = std::min(dst_err, ovf_tok);
                        out_bits = norm_int_reg(0ull - static_cast<uint64_t>(a), out_t);
                    }
                } else if (op == MA_POP_CAST_BOOL) {
                    if (t0 == MA_PTYPE_F64) out_bits = ((b0 & 0x7fffffffffffffffull) != 0ull) ? 1ull : 0ull;
                    else if (t0 == MA_PTYPE_F32) out_bits = ((static_cast<uint32_t>(b0) & 0x7fffffffu) != 0u) ? 1ull : 0ull;
                    else out_bits = (b0 != 0ull) ? 1ull : 0ull;
                } else if (op == MA_POP_CAST_I64) {
                    if (is_float(t0)) {
                        const double d = reg_to_f64(b0, t0);
                        if (!std::isfinite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
                            if (checked) dst_err = std::min(dst_err, ovf_tok);
                            out_bits = 0ull;
                        } else {
                            out_bits = static_cast<uint64_t>(static_cast<int64_t>(d));
                        }
                    } else if (t0 == MA_PTYPE_U64) {
                        if (checked && b0 > static_cast<uint64_t>(INT64_MAX)) dst_err = std::min(dst_err, ovf_tok);
                        out_bits = b0;
                    } else {
                        out_bits = b0;
                    }
                } else if (op == MA_POP_CAST_INT32) {
                    if (is_float(t0)) {
                        const double d = reg_to_f64(b0, t0);
                        if (!std::isfinite(d) || d <= -2147483649.0 || d >= 2147483648.0) {
                            if (checked) dst_err = std::min(dst_err, ovf_tok);
                            out_bits = 0ull;
                        } else {
                            out_bits = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(d)));
                        }
                    } else if (is_unsigned_int(t0)) {
                        if (b0 > static_cast<uint64_t>(INT32_MAX) && checked) dst_err = std::min(dst_err, ovf_tok);
                        out_bits = norm_int_reg(b0, MA_PTYPE_I32);
                    } else {
                        const int64_t s = std::bit_cast<int64_t>(b0);
                        if ((s < INT32_MIN || s > INT32_MAX) && checked) dst_err = std::min(dst_err, ovf_tok);
                        out_bits = norm_int_reg(b0, MA_PTYPE_I32);
                    }
                } else if (op == MA_POP_CAST_FLOAT32) {
                    out_bits = canon_f32(std::bit_cast<uint32_t>(reg_to_f32(b0, t0)));
                } else {
                    out_bits = canon_f64(std::bit_cast<uint64_t>(reg_to_f64(b0, t0)));
                }
            }
        } else {
            dst_err = std::min(e0, e1);
            if (dst_err == 0xffffu && v0_ok && v1_ok) {
                valid = true;
                if (op >= MA_POP_EQ && op <= MA_POP_GE) {
                    bool cmp = false;
                    if (t2 == MA_PTYPE_F64 || t2 == MA_PTYPE_F32) {
                        const double a = t2 == MA_PTYPE_F32 ? static_cast<double>(reg_to_f32(b0, t0)) : reg_to_f64(b0, t0);
                        const double b = t2 == MA_PTYPE_F32 ? static_cast<double>(reg_to_f32(b1, t1)) : reg_to_f64(b1, t1);
                        switch (op) {
                        case MA_POP_EQ: cmp = a == b; break;
                        case MA_POP_NE: cmp = a != b; break;
                        case MA_POP_LT: cmp = a < b; break;
                        case MA_POP_LE: cmp = a <= b; break;
                        case MA_POP_GT: cmp = a > b; break;
                        default:        cmp = a >= b; break;
                        }
                    } else if (t2 == MA_PTYPE_U64 || t2 == MA_PTYPE_BOOL) {
                        switch (op) {
                        case MA_POP_EQ: cmp = b0 == b1; break;
                        case MA_POP_NE: cmp = b0 != b1; break;
                        case MA_POP_LT: cmp = b0 < b1; break;
                        case MA_POP_LE: cmp = b0 <= b1; break;
                        case MA_POP_GT: cmp = b0 > b1; break;
                        default:        cmp = b0 >= b1; break;
                        }
                    } else {
                        const int64_t a = std::bit_cast<int64_t>(b0);
                        const int64_t b = std::bit_cast<int64_t>(b1);
                        switch (op) {
                        case MA_POP_EQ: cmp = a == b; break;
                        case MA_POP_NE: cmp = a != b; break;
                        case MA_POP_LT: cmp = a < b; break;
                        case MA_POP_LE: cmp = a <= b; break;
                        case MA_POP_GT: cmp = a > b; break;
                        default:        cmp = a >= b; break;
                        }
                    }
                    out_bits = cmp ? 1ull : 0ull;
                } else if (out_t == MA_PTYPE_F64) {
                    const double a = reg_to_f64(b0, t0);
                    const double b = reg_to_f64(b1, t1);
                    double r = 0;
                    switch (op) {
                    case MA_POP_ADD: r = a + b; break;
                    case MA_POP_SUB: r = a - b; break;
                    case MA_POP_MUL: r = a * b; break;
                    default:         r = a / b; break;
                    }
                    out_bits = canon_f64(std::bit_cast<uint64_t>(r));
                } else if (out_t == MA_PTYPE_F32) {
                    const float a = reg_to_f32(b0, t0);
                    const float b = reg_to_f32(b1, t1);
                    float r = 0;
                    switch (op) {
                    case MA_POP_ADD: r = a + b; break;
                    case MA_POP_SUB: r = a - b; break;
                    case MA_POP_MUL: r = a * b; break;
                    default:         r = a / b; break;
                    }
                    out_bits = canon_f32(std::bit_cast<uint32_t>(r));
                } else if (is_unsigned_int(out_t)) {
                    const uint64_t a = b0;
                    const uint64_t b = b1;
                    unsigned __int128 w = 0;
                    bool ovf = false;
                    if (op == MA_POP_ADD) {
                        w = static_cast<unsigned __int128>(a) + b;
                        ovf = (w > UINT64_MAX) || !unsigned_fits(static_cast<uint64_t>(w), out_t);
                    } else if (op == MA_POP_SUB) {
                        w = static_cast<uint64_t>(a - b);
                        ovf = (a < b) || !unsigned_fits(static_cast<uint64_t>(w), out_t);
                    } else if (op == MA_POP_MUL) {
                        w = static_cast<unsigned __int128>(a) * b;
                        ovf = (w > UINT64_MAX) || !unsigned_fits(static_cast<uint64_t>(w), out_t);
                    } else {
                        if (b == 0) {
                            if (checked) dst_err = std::min(dst_err, div0_tok);
                            valid = false;
                        } else {
                            w = a / b;
                        }
                    }
                    if (checked && ovf) dst_err = std::min(dst_err, ovf_tok);
                    out_bits = valid ? norm_int_reg(static_cast<uint64_t>(w), out_t) : 0ull;
                } else {
                    const int64_t a = std::bit_cast<int64_t>(b0);
                    const int64_t b = std::bit_cast<int64_t>(b1);
                    uint64_t r = 0;
                    bool ovf = false;
                    if (op == MA_POP_ADD) {
                        const __int128 w = static_cast<__int128>(a) + b;
                        r = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
                        ovf = (w < INT64_MIN || w > INT64_MAX) || !signed_fits(static_cast<int64_t>(w), out_t);
                    } else if (op == MA_POP_SUB) {
                        const __int128 w = static_cast<__int128>(a) - b;
                        r = static_cast<uint64_t>(a) - static_cast<uint64_t>(b);
                        ovf = (w < INT64_MIN || w > INT64_MAX) || !signed_fits(static_cast<int64_t>(w), out_t);
                    } else if (op == MA_POP_MUL) {
                        const __int128 w = static_cast<__int128>(a) * b;
                        r = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
                        ovf = (w < INT64_MIN || w > INT64_MAX) || !signed_fits(static_cast<int64_t>(w), out_t);
                    } else {
                        if (b == 0) {
                            if (checked) dst_err = std::min(dst_err, div0_tok);
                            valid = false;
                        } else if (a == signed_min_of(out_t) && b == -1) {
                            if (checked) ovf = true;
                            r = static_cast<uint64_t>(a);
                        } else {
                            r = static_cast<uint64_t>(a / b);
                        }
                    }
                    if (checked && ovf) dst_err = std::min(dst_err, ovf_tok);
                    out_bits = valid ? norm_int_reg(r, out_t) : 0ull;
                }
            }
        }

        if (dst_err != 0xffffu) valid = false;
        tmp_err[k] = dst_err;
        if (valid) {
            out_valid[k >> 6] |= (1ull << (k & 63));
            tmp_bits[k] = out_bits;
        } else {
            tmp_bits[k] = 0ull;
        }
    }

    std::memcpy(ms.regs[dst], tmp_bits, M * sizeof(uint64_t));
    std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
    std::memcpy(ms.err[dst], tmp_err, M * sizeof(uint16_t));
}

bool eval_ssa_morsel(uint64_t row0, size_t M, bool checked,
                     const std::vector<ResolvedProjectInput>& inputs,
                     const std::vector<gpu::ProjectInstSpec>& insts,
                     MorselState& ms) noexcept {
    bool any_err = false;
    alignas(64) uint64_t tmp[kMorsel];

    auto activate_err_and_eval = [&](const gpu::ProjectInstSpec& inst, uint32_t pc) noexcept {
        std::fill_n(&ms.err[0][0], MA_PROJECT_MAX_REGS * kMorsel, uint16_t{0xffffu});
        any_err = true;
        eval_morsel_inst_with_err(inst, pc, checked, M, ms);
    };

    for (uint32_t pc = 0; pc < insts.size(); ++pc) {
        const auto& inst = insts[pc];
        const uint32_t op    = inst.op_regs & 0xffu;
        const uint32_t dst   = (inst.op_regs >> 8) & 0x3fu;
        const uint32_t r0    = (inst.op_regs >> 14) & 0x3fu;
        const uint32_t r1    = (inst.op_regs >> 20) & 0x3fu;
        const uint32_t r2    = (inst.op_regs >> 26) & 0x3fu;
        const uint32_t out_t = inst.types & 0xffu;
        const uint32_t t0    = (inst.types >> 8) & 0xffu;
        const uint32_t t1    = (inst.types >> 16) & 0xffu;
        const uint32_t t2    = (inst.types >> 24) & 0xffu;

        if (op == MA_POP_COLUMN) {
            const auto ii = static_cast<uint32_t>(inst.imm);
            load_input_morsel(inputs[ii], row0, M, ms.valid[dst], ms.regs[dst]);
            if (any_err) std::fill_n(ms.err[dst], M, uint16_t{0xffffu});
            continue;
        }
        if (op == MA_POP_SCALAR_I64 || op == MA_POP_SCALAR_F64 || op == MA_POP_SCALAR_BOOL) {
            set_all_valid_morsel(M, ms.valid[dst]);
            const uint64_t val = (op == MA_POP_SCALAR_BOOL) ? (inst.imm & 1ull) : inst.imm;
            std::fill_n(ms.regs[dst], M, val);
            if (any_err) std::fill_n(ms.err[dst], M, uint16_t{0xffffu});
            continue;
        }

        if (any_err) {
            eval_morsel_inst_with_err(inst, pc, checked, M, ms);
            continue;
        }

        uint64_t out_valid[kMorselWords]{};

        if (op == MA_POP_IS_NULL || op == MA_POP_IS_VALID) {
            set_all_valid_morsel(M, out_valid);
            uint64_t res_words[kMorselWords];
            for (size_t w = 0; w < kMorselWords; ++w) {
                res_words[w] = (op == MA_POP_IS_NULL)
                    ? (~ms.valid[r0][w] & out_valid[w])
                    : ms.valid[r0][w];
            }
            unpack_bool_words_morsel(res_words, M, ms.regs[dst]);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            continue;
        }

        if (op == MA_POP_AND || op == MA_POP_OR) {
            uint64_t lb[kMorselWords], rb[kMorselWords], out_true[kMorselWords];
            pack_bool_regs_morsel(ms.regs[r0], M, lb);
            pack_bool_regs_morsel(ms.regs[r1], M, rb);
            for (size_t w = 0; w < kMorselWords; ++w) {
                const uint64_t wmask = morsel_word_mask(M, w);
                const uint64_t lv = ms.valid[r0][w] & wmask;
                const uint64_t rv = ms.valid[r1][w] & wmask;
                const uint64_t lt = lv & lb[w];
                const uint64_t rt = rv & rb[w];
                const uint64_t lf = lv & ~lb[w];
                const uint64_t rf = rv & ~rb[w];
                if (op == MA_POP_AND) {
                    const uint64_t kf = lf | rf;
                    const uint64_t kt = lt & rt;
                    out_valid[w] = kf | kt;
                    out_true[w] = kt;
                } else {
                    const uint64_t kt = lt | rt;
                    const uint64_t kf = lf & rf;
                    out_valid[w] = kt | kf;
                    out_true[w] = kt;
                }
            }
            unpack_bool_words_morsel(out_true, M, ms.regs[dst]);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            continue;
        }

        if (op == MA_POP_IF_ELSE) {
            const uint64_t* c_reg = ms.regs[r0];
            const uint64_t* t_reg = ms.regs[r1];
            const uint64_t* f_reg = ms.regs[r2];
            const bool alias = (dst == r0 || dst == r1 || dst == r2);
            uint64_t* dst_reg = alias ? tmp : ms.regs[dst];
            uint64_t* dst_val = alias ? out_valid : ms.valid[dst];
            const size_t nwords = (M + 63) >> 6;
            for (size_t w = nwords; w < kMorselWords; ++w) dst_val[w] = 0ull;
            if (t1 == out_t && t2 == out_t) {
                for (size_t w = 0; w < nwords; ++w) {
                    const size_t base = w << 6;
                    const size_t cnt = std::min<size_t>(64, M - base);
                    const uint64_t vc = ms.valid[r0][w];
                    const uint64_t vt = ms.valid[r1][w];
                    const uint64_t vf = ms.valid[r2][w];
                    uint64_t cw = 0ull;
                    for (size_t b = 0; b < cnt; ++b) {
                        const uint64_t is_true = static_cast<uint64_t>(c_reg[base + b] != 0ull);
                        cw |= (is_true << b);
                        const uint64_t cm = 0ull - is_true;
                        dst_reg[base + b] = (t_reg[base + b] & cm) | (f_reg[base + b] & ~cm);
                    }
                    const uint64_t vw = vc & ((cw & vt) | (~cw & vf));
                    dst_val[w] = vw;
                    const uint64_t full = (cnt == 64) ? ~0ull : ((1ull << cnt) - 1ull);
                    if (vw != full) {
                        for (size_t b = 0; b < cnt; ++b) {
                            const uint64_t vm = 0ull - ((vw >> b) & 1ull);
                            dst_reg[base + b] &= vm;
                        }
                    }
                }
            } else {
                for (size_t w = 0; w < nwords; ++w) dst_val[w] = 0ull;
                for (size_t k = 0; k < M; ++k) {
                    if (!mbit(ms.valid[r0], k)) {
                        dst_reg[k] = 0;
                        continue;
                    }
                    const bool cond = c_reg[k] != 0ull;
                    const bool bv = cond ? mbit(ms.valid[r1], k) : mbit(ms.valid[r2], k);
                    if (bv) {
                        dst_val[k >> 6] |= (1ull << (k & 63));
                        dst_reg[k] = convert_promoted_cpu(cond ? t_reg[k] : f_reg[k], cond ? t1 : t2, out_t);
                    } else {
                        dst_reg[k] = 0;
                    }
                }
            }
            if (alias) {
                std::memcpy(ms.regs[dst], tmp, M * sizeof(uint64_t));
                std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            }
            continue;
        }

        if (op == MA_POP_COALESCE) {
            const bool alias = (dst == r0 || dst == r1);
            uint64_t* dst_reg = alias ? tmp : ms.regs[dst];
            uint64_t* dst_val = alias ? out_valid : ms.valid[dst];
            const uint64_t* a = ms.regs[r0];
            const uint64_t* b = ms.regs[r1];
            const size_t nwords = (M + 63) >> 6;
            for (size_t w = 0; w < kMorselWords; ++w) dst_val[w] = ms.valid[r0][w] | ms.valid[r1][w];
            if (t0 == out_t && t1 == out_t) {
                for (size_t w = 0; w < nwords; ++w) {
                    const size_t base = w << 6;
                    const size_t cnt = std::min<size_t>(64, M - base);
                    const uint64_t v0w = ms.valid[r0][w];
                    const uint64_t v1w = ms.valid[r1][w];
                    for (size_t bit = 0; bit < cnt; ++bit) {
                        const uint64_t m0 = 0ull - ((v0w >> bit) & 1ull);
                        const uint64_t m1 = 0ull - ((v1w >> bit) & 1ull);
                        dst_reg[base + bit] = (a[base + bit] & m0) | (b[base + bit] & (~m0 & m1));
                    }
                }
            } else {
                for (size_t k = 0; k < M; ++k) {
                    if (mbit(ms.valid[r0], k)) dst_reg[k] = convert_promoted_cpu(a[k], t0, out_t);
                    else if (mbit(ms.valid[r1], k)) dst_reg[k] = convert_promoted_cpu(b[k], t1, out_t);
                    else dst_reg[k] = 0ull;
                }
            }
            if (alias) {
                std::memcpy(ms.regs[dst], tmp, M * sizeof(uint64_t));
                std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            }
            continue;
        }

        if (op == MA_POP_NEG || op == MA_POP_NOT || op == MA_POP_CAST_I64 ||
            op == MA_POP_CAST_F64 || op == MA_POP_CAST_BOOL ||
            op == MA_POP_CAST_INT32 || op == MA_POP_CAST_FLOAT32) {
            std::memcpy(out_valid, ms.valid[r0], sizeof(out_valid));
            const uint64_t* a = ms.regs[r0];
            bool err_seen = false;

            if (op == MA_POP_NOT) {
                for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] == 0ull) ? 1ull : 0ull;
            } else if (op == MA_POP_NEG) {
                if (out_t == MA_PTYPE_F64) {
                    for (size_t k = 0; k < M; ++k) tmp[k] = a[k] ^ 0x8000000000000000ull;
                } else if (out_t == MA_PTYPE_F32) {
                    for (size_t k = 0; k < M; ++k) tmp[k] = static_cast<uint32_t>(a[k]) ^ 0x80000000u;
                } else {
                    const int64_t smin = signed_min_of(out_t);
                    for (size_t k = 0; k < M; ++k) {
                        const int64_t sv = std::bit_cast<int64_t>(a[k]);
                        if (checked && sv == smin && mbit(out_valid, k)) { err_seen = true; break; }
                        tmp[k] = norm_int_reg(0ull - static_cast<uint64_t>(sv), out_t);
                    }
                }
            } else if (op == MA_POP_CAST_BOOL) {
                if (t0 == MA_PTYPE_F64) {
                    for (size_t k = 0; k < M; ++k) tmp[k] = ((a[k] & 0x7fffffffffffffffull) != 0ull) ? 1ull : 0ull;
                } else if (t0 == MA_PTYPE_F32) {
                    for (size_t k = 0; k < M; ++k) tmp[k] = ((static_cast<uint32_t>(a[k]) & 0x7fffffffu) != 0u) ? 1ull : 0ull;
                } else {
                    for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] != 0ull) ? 1ull : 0ull;
                }
            } else if (op == MA_POP_CAST_I64) {
                if (is_float(t0)) {
                    for (size_t k = 0; k < M; ++k) {
                        const double d = reg_to_f64(a[k], t0);
                        if (!std::isfinite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
                            if (checked && mbit(out_valid, k)) { err_seen = true; break; }
                            tmp[k] = 0ull;
                        } else {
                            tmp[k] = static_cast<uint64_t>(static_cast<int64_t>(d));
                        }
                    }
                } else if (t0 == MA_PTYPE_U64) {
                    for (size_t k = 0; k < M; ++k) {
                        if (checked && a[k] > static_cast<uint64_t>(INT64_MAX) && mbit(out_valid, k)) {
                            err_seen = true;
                            break;
                        }
                        tmp[k] = a[k];
                    }
                } else {
                    std::memcpy(tmp, a, M * sizeof(uint64_t));
                }
            } else if (op == MA_POP_CAST_INT32) {
                if (is_float(t0)) {
                    for (size_t k = 0; k < M; ++k) {
                        const double d = reg_to_f64(a[k], t0);
                        if (!std::isfinite(d) || d <= -2147483649.0 || d >= 2147483648.0) {
                            if (checked && mbit(out_valid, k)) { err_seen = true; break; }
                            tmp[k] = 0ull;
                        } else {
                            tmp[k] = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(d)));
                        }
                    }
                } else if (is_unsigned_int(t0)) {
                    for (size_t k = 0; k < M; ++k) {
                        if (checked && a[k] > static_cast<uint64_t>(INT32_MAX) && mbit(out_valid, k)) {
                            err_seen = true;
                            break;
                        }
                        tmp[k] = norm_int_reg(a[k], MA_PTYPE_I32);
                    }
                } else {
                    for (size_t k = 0; k < M; ++k) {
                        const int64_t s = std::bit_cast<int64_t>(a[k]);
                        if (checked && (s < INT32_MIN || s > INT32_MAX) && mbit(out_valid, k)) {
                            err_seen = true;
                            break;
                        }
                        tmp[k] = norm_int_reg(a[k], MA_PTYPE_I32);
                    }
                }
            } else if (op == MA_POP_CAST_FLOAT32) {
                for (size_t k = 0; k < M; ++k) tmp[k] = canon_f32(std::bit_cast<uint32_t>(reg_to_f32(a[k], t0)));
            } else {
                for (size_t k = 0; k < M; ++k) tmp[k] = canon_f64(std::bit_cast<uint64_t>(reg_to_f64(a[k], t0)));
            }

            if (err_seen) {
                activate_err_and_eval(inst, pc);
            } else {
                copy_masked_regs(ms.regs[dst], tmp, out_valid, M);
                std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            }
            continue;
        }

        // Binary comparisons and arithmetic
        for (size_t w = 0; w < kMorselWords; ++w) out_valid[w] = ms.valid[r0][w] & ms.valid[r1][w];
        const uint64_t* a = ms.regs[r0];
        const uint64_t* b = ms.regs[r1];

        if (op >= MA_POP_EQ && op <= MA_POP_GE) {
            if (t2 == MA_PTYPE_F64 && t0 == MA_PTYPE_F64 && t1 == MA_PTYPE_F64) {
                for (size_t k = 0; k < M; ++k) {
                    const double fa = std::bit_cast<double>(a[k]);
                    const double fb = std::bit_cast<double>(b[k]);
                    bool cmp = false;
                    switch (op) {
                    case MA_POP_EQ: cmp = fa == fb; break;
                    case MA_POP_NE: cmp = fa != fb; break;
                    case MA_POP_LT: cmp = fa < fb; break;
                    case MA_POP_LE: cmp = fa <= fb; break;
                    case MA_POP_GT: cmp = fa > fb; break;
                    default:        cmp = fa >= fb; break;
                    }
                    tmp[k] = cmp ? 1ull : 0ull;
                }
            } else if (t2 == MA_PTYPE_F64 || t2 == MA_PTYPE_F32) {
                for (size_t k = 0; k < M; ++k) {
                    const double fa = t2 == MA_PTYPE_F32 ? static_cast<double>(reg_to_f32(a[k], t0)) : reg_to_f64(a[k], t0);
                    const double fb = t2 == MA_PTYPE_F32 ? static_cast<double>(reg_to_f32(b[k], t1)) : reg_to_f64(b[k], t1);
                    bool cmp = false;
                    switch (op) {
                    case MA_POP_EQ: cmp = fa == fb; break;
                    case MA_POP_NE: cmp = fa != fb; break;
                    case MA_POP_LT: cmp = fa < fb; break;
                    case MA_POP_LE: cmp = fa <= fb; break;
                    case MA_POP_GT: cmp = fa > fb; break;
                    default:        cmp = fa >= fb; break;
                    }
                    tmp[k] = cmp ? 1ull : 0ull;
                }
            } else if (t2 == MA_PTYPE_U64 || t2 == MA_PTYPE_BOOL) {
                switch (op) {
                case MA_POP_EQ: for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] == b[k]) ? 1ull : 0ull; break;
                case MA_POP_NE: for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] != b[k]) ? 1ull : 0ull; break;
                case MA_POP_LT: for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] <  b[k]) ? 1ull : 0ull; break;
                case MA_POP_LE: for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] <= b[k]) ? 1ull : 0ull; break;
                case MA_POP_GT: for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] >  b[k]) ? 1ull : 0ull; break;
                default:        for (size_t k = 0; k < M; ++k) tmp[k] = (a[k] >= b[k]) ? 1ull : 0ull; break;
                }
            } else {
                const auto* sa = reinterpret_cast<const int64_t*>(a);
                const auto* sb = reinterpret_cast<const int64_t*>(b);
                switch (op) {
                case MA_POP_EQ: for (size_t k = 0; k < M; ++k) tmp[k] = (sa[k] == sb[k]) ? 1ull : 0ull; break;
                case MA_POP_NE: for (size_t k = 0; k < M; ++k) tmp[k] = (sa[k] != sb[k]) ? 1ull : 0ull; break;
                case MA_POP_LT: for (size_t k = 0; k < M; ++k) tmp[k] = (sa[k] <  sb[k]) ? 1ull : 0ull; break;
                case MA_POP_LE: for (size_t k = 0; k < M; ++k) tmp[k] = (sa[k] <= sb[k]) ? 1ull : 0ull; break;
                case MA_POP_GT: for (size_t k = 0; k < M; ++k) tmp[k] = (sa[k] >  sb[k]) ? 1ull : 0ull; break;
                default:        for (size_t k = 0; k < M; ++k) tmp[k] = (sa[k] >= sb[k]) ? 1ull : 0ull; break;
                }
            }
            copy_masked_regs(ms.regs[dst], tmp, out_valid, M);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            continue;
        }

        if (out_t == MA_PTYPE_F64) {
            if (t0 == MA_PTYPE_F64 && t1 == MA_PTYPE_F64) {
                switch (op) {
                case MA_POP_ADD:
                    for (size_t k = 0; k < M; ++k)
                        tmp[k] = canon_f64(std::bit_cast<uint64_t>(std::bit_cast<double>(a[k]) + std::bit_cast<double>(b[k])));
                    break;
                case MA_POP_SUB:
                    for (size_t k = 0; k < M; ++k)
                        tmp[k] = canon_f64(std::bit_cast<uint64_t>(std::bit_cast<double>(a[k]) - std::bit_cast<double>(b[k])));
                    break;
                case MA_POP_MUL:
                    for (size_t k = 0; k < M; ++k)
                        tmp[k] = canon_f64(std::bit_cast<uint64_t>(std::bit_cast<double>(a[k]) * std::bit_cast<double>(b[k])));
                    break;
                default:
                    for (size_t k = 0; k < M; ++k)
                        tmp[k] = canon_f64(std::bit_cast<uint64_t>(std::bit_cast<double>(a[k]) / std::bit_cast<double>(b[k])));
                    break;
                }
            } else {
                for (size_t k = 0; k < M; ++k) {
                    const double fa = reg_to_f64(a[k], t0);
                    const double fb = reg_to_f64(b[k], t1);
                    double r = 0;
                    switch (op) {
                    case MA_POP_ADD: r = fa + fb; break;
                    case MA_POP_SUB: r = fa - fb; break;
                    case MA_POP_MUL: r = fa * fb; break;
                    default:         r = fa / fb; break;
                    }
                    tmp[k] = canon_f64(std::bit_cast<uint64_t>(r));
                }
            }
            copy_masked_regs(ms.regs[dst], tmp, out_valid, M);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            continue;
        }

        if (out_t == MA_PTYPE_F32) {
            if (t0 == MA_PTYPE_F32 && t1 == MA_PTYPE_F32) {
                switch (op) {
                case MA_POP_ADD:
                    for (size_t k = 0; k < M; ++k) {
                        const float r = std::bit_cast<float>(static_cast<uint32_t>(a[k])) +
                                        std::bit_cast<float>(static_cast<uint32_t>(b[k]));
                        tmp[k] = canon_f32(std::bit_cast<uint32_t>(r));
                    }
                    break;
                case MA_POP_SUB:
                    for (size_t k = 0; k < M; ++k) {
                        const float r = std::bit_cast<float>(static_cast<uint32_t>(a[k])) -
                                        std::bit_cast<float>(static_cast<uint32_t>(b[k]));
                        tmp[k] = canon_f32(std::bit_cast<uint32_t>(r));
                    }
                    break;
                case MA_POP_MUL:
                    for (size_t k = 0; k < M; ++k) {
                        const float r = std::bit_cast<float>(static_cast<uint32_t>(a[k])) *
                                        std::bit_cast<float>(static_cast<uint32_t>(b[k]));
                        tmp[k] = canon_f32(std::bit_cast<uint32_t>(r));
                    }
                    break;
                default:
                    for (size_t k = 0; k < M; ++k) {
                        const float r = std::bit_cast<float>(static_cast<uint32_t>(a[k])) /
                                        std::bit_cast<float>(static_cast<uint32_t>(b[k]));
                        tmp[k] = canon_f32(std::bit_cast<uint32_t>(r));
                    }
                    break;
                }
            } else {
                for (size_t k = 0; k < M; ++k) {
                    const float fa = reg_to_f32(a[k], t0);
                    const float fb = reg_to_f32(b[k], t1);
                    float r = 0;
                    switch (op) {
                    case MA_POP_ADD: r = fa + fb; break;
                    case MA_POP_SUB: r = fa - fb; break;
                    case MA_POP_MUL: r = fa * fb; break;
                    default:         r = fa / fb; break;
                    }
                    tmp[k] = canon_f32(std::bit_cast<uint32_t>(r));
                }
            }
            copy_masked_regs(ms.regs[dst], tmp, out_valid, M);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            continue;
        }

        if (op == MA_POP_DIV) {
            bool err_seen = false;
            if (is_unsigned_int(out_t)) {
                for (size_t k = 0; k < M; ++k) {
                    if (!mbit(out_valid, k)) { tmp[k] = 0; continue; }
                    if (b[k] == 0ull) {
                        if (checked) { err_seen = true; break; }
                        out_valid[k >> 6] &= ~(1ull << (k & 63));
                        tmp[k] = 0;
                    } else {
                        tmp[k] = norm_int_reg(a[k] / b[k], out_t);
                    }
                }
            } else {
                const int64_t smin = signed_min_of(out_t);
                for (size_t k = 0; k < M; ++k) {
                    if (!mbit(out_valid, k)) { tmp[k] = 0; continue; }
                    const int64_t sa = std::bit_cast<int64_t>(a[k]);
                    const int64_t sb = std::bit_cast<int64_t>(b[k]);
                    if (sb == 0) {
                        if (checked) { err_seen = true; break; }
                        out_valid[k >> 6] &= ~(1ull << (k & 63));
                        tmp[k] = 0;
                    } else if (sa == smin && sb == -1) {
                        if (checked) { err_seen = true; break; }
                        tmp[k] = norm_int_reg(static_cast<uint64_t>(sa), out_t);
                    } else {
                        tmp[k] = norm_int_reg(static_cast<uint64_t>(sa / sb), out_t);
                    }
                }
            }
            if (err_seen) {
                activate_err_and_eval(inst, pc);
            } else {
                std::memcpy(ms.regs[dst], tmp, M * sizeof(uint64_t));
                std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            }
            continue;
        }

        // Integer ADD, SUB, MUL
        if (!checked) {
            switch (op) {
            case MA_POP_ADD: for (size_t k = 0; k < M; ++k) tmp[k] = a[k] + b[k]; break;
            case MA_POP_SUB: for (size_t k = 0; k < M; ++k) tmp[k] = a[k] - b[k]; break;
            default:         for (size_t k = 0; k < M; ++k) tmp[k] = a[k] * b[k]; break;
            }
            if (out_t != MA_PTYPE_I64 && out_t != MA_PTYPE_U64) {
                for (size_t k = 0; k < M; ++k) tmp[k] = norm_int_reg(tmp[k], out_t);
            }
            copy_masked_regs(ms.regs[dst], tmp, out_valid, M);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
            continue;
        }

        // Checked integer ADD, SUB, MUL using hardware overflow intrinsics
        auto run_checked_int = [&]<class T>() -> bool {
            bool ovf_any = false;
            for (size_t k = 0; k < M; ++k) {
                const T ta = static_cast<T>(a[k]);
                const T tb = static_cast<T>(b[k]);
                T tr{};
                bool ovf = false;
                if (op == MA_POP_ADD) ovf = __builtin_add_overflow(ta, tb, &tr);
                else if (op == MA_POP_SUB) ovf = __builtin_sub_overflow(ta, tb, &tr);
                else ovf = __builtin_mul_overflow(ta, tb, &tr);
                if constexpr (std::is_signed_v<T>) {
                    tmp[k] = static_cast<uint64_t>(static_cast<int64_t>(tr));
                } else {
                    tmp[k] = static_cast<uint64_t>(tr);
                }
                if (ovf && mbit(out_valid, k)) ovf_any = true;
            }
            return ovf_any;
        };

        bool err_seen = false;
        switch (out_t) {
        case MA_PTYPE_I8:  err_seen = run_checked_int.template operator()<int8_t>(); break;
        case MA_PTYPE_I16: err_seen = run_checked_int.template operator()<int16_t>(); break;
        case MA_PTYPE_I32: err_seen = run_checked_int.template operator()<int32_t>(); break;
        case MA_PTYPE_I64: err_seen = run_checked_int.template operator()<int64_t>(); break;
        case MA_PTYPE_U8:  err_seen = run_checked_int.template operator()<uint8_t>(); break;
        case MA_PTYPE_U16: err_seen = run_checked_int.template operator()<uint16_t>(); break;
        case MA_PTYPE_U32: err_seen = run_checked_int.template operator()<uint32_t>(); break;
        default:           err_seen = run_checked_int.template operator()<uint64_t>(); break;
        }

        if (err_seen) {
            activate_err_and_eval(inst, pc);
        } else {
            copy_masked_regs(ms.regs[dst], tmp, out_valid, M);
            std::memcpy(ms.valid[dst], out_valid, sizeof(out_valid));
        }
    }

    return any_err;
}

struct CpuSlotBuf {
    std::shared_ptr<const Schema> schema;
    BufferPtr values;
    BufferPtr validity;
    uint8_t* val_ptr = nullptr;
    uint8_t* valid_ptr = nullptr;
    uint64_t nulls = 0;
    uint32_t out_type = 0;
    bool can_be_null = false;
    bool is_temp = false;
};

std::vector<ResolvedProjectInput> resolve_stage_inputs(ma_context* ctx,
                                                       const std::vector<gpu::ProjectInputSpec>& inputs,
                                                       const std::vector<CpuSlotBuf>& slots) {
    std::vector<ResolvedProjectInput> resolved(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto& ri = resolved[i];
        ri.ptype = inputs[i].ptype;
        if (inputs[i].prior_slot >= 0) {
            const auto& sb = slots[static_cast<size_t>(inputs[i].prior_slot)];
            ri.is_slot = true;
            ri.slot_vals = sb.val_ptr;
            ri.slot_valid = sb.valid_ptr;
            continue;
        }
        const ChunkedView* v = inputs[i].column;
        if (v->schema->layout.kind == LayoutKind::Null) {
            ri.null_layout = true;
            continue;
        }
        uint64_t offset = 0;
        ri.chunks.reserve(v->chunks->size());
        for (const auto& ch_ptr : *v->chunks) {
            const auto& arr = *ch_ptr;
            if (arr.length == 0) continue;
            ResolvedInputChunk rc;
            rc.begin = offset;
            rc.end = offset + static_cast<uint64_t>(arr.length);
            offset = rc.end;
            if (arr.schema->layout.kind == LayoutKind::Null) {
                rc.null_layout = true;
            } else if (ri.ptype == MA_PTYPE_VALIDITY_ONLY) {
                if (arr.null_count != 0 && !arr.buffers.empty() && arr.buffers[0]) {
                    rc.validity = read(arr.buffers[0].get(), ctx).data;
                }
            } else {
                const Rows rw = rows_of(ctx, arr);
                rc.values = rw.values;
                rc.validity = rw.validity;
            }
            ri.chunks.push_back(rc);
        }
    }
    return resolved;
}

void store_morsel_output(const MorselState& ms, uint32_t src_reg, uint32_t out_type,
                         uint64_t row0, size_t M, CpuSlotBuf& sb, uint64_t& local_nulls) noexcept {
    const uint64_t valid_cnt = popcount_morsel(ms.valid[src_reg]);
    local_nulls += (M - valid_cnt);
    if (sb.valid_ptr) {
        std::memcpy(sb.valid_ptr + (row0 >> 3), ms.valid[src_reg], static_cast<size_t>(cpu::bitmap_bytes(M)));
    }
    const uint64_t* src64 = ms.regs[src_reg];
    switch (out_type) {
    case MA_PTYPE_BOOL: {
        uint64_t bwords[kMorselWords];
        pack_bool_regs_morsel(src64, M, bwords);
        std::memcpy(sb.val_ptr + (row0 >> 3), bwords, static_cast<size_t>(cpu::bitmap_bytes(M)));
        break;
    }
    case MA_PTYPE_I8:
    case MA_PTYPE_U8: {
        uint8_t* dst8 = sb.val_ptr + row0;
        for (size_t k = 0; k < M; ++k) dst8[k] = static_cast<uint8_t>(src64[k]);
        break;
    }
    case MA_PTYPE_I16:
    case MA_PTYPE_U16: {
        uint8_t* dst16 = sb.val_ptr + row0 * 2;
        for (size_t k = 0; k < M; ++k) {
            const auto v = static_cast<uint16_t>(src64[k]);
            std::memcpy(dst16 + k * 2, &v, 2);
        }
        break;
    }
    case MA_PTYPE_I32:
    case MA_PTYPE_U32:
    case MA_PTYPE_F32: {
        uint8_t* dst32 = sb.val_ptr + row0 * 4;
        for (size_t k = 0; k < M; ++k) {
            const auto v = static_cast<uint32_t>(src64[k]);
            std::memcpy(dst32 + k * 4, &v, 4);
        }
        break;
    }
    default:
        std::memcpy(sb.val_ptr + row0 * 8, src64, M * 8);
        break;
    }
}

uint64_t cpu_value_bytes(uint32_t ptype, uint64_t rows) {
    if (ptype == MA_PTYPE_BOOL) return cpu::bitmap_bytes(rows);
    return cpu::multiply(rows, byte_width_of(ptype), "projection output size overflow");
}

void run_cpu_temp_stages(ma_context* ctx, uint64_t rows, bool checked,
                         const std::vector<gpu::ProjectStageSpec>& pre_stages, std::vector<CpuSlotBuf>& slots) {
    const uint64_t bmp_bytes = cpu::bitmap_bytes(rows);
    for (const auto& st : pre_stages) {
        const auto resolved_inputs = resolve_stage_inputs(ctx, st.inputs, slots);
        for (const auto& out : st.outputs) {
            auto& sb = slots[out.slot];
            sb.out_type = out.out_type;
            sb.can_be_null = out.can_be_null;
            sb.is_temp = true;
            sb.values = allocate(ctx, cpu_value_bytes(out.out_type, rows), Fill::unfilled);
            sb.val_ptr = mutable_data(sb.values.get());
            if (out.can_be_null) {
                sb.validity = allocate(ctx, bmp_bytes, Fill::unfilled);
                sb.valid_ptr = mutable_data(sb.validity.get());
            }
        }

        parallel::EarliestError earliest_err;
        parallel::parallel_ranges(rows, 16384, kMorsel, [&](unsigned, uint64_t rb, uint64_t re) {
            MorselState ms;
            uint64_t dummy_nulls = 0;
            for (uint64_t row0 = rb; row0 < re; row0 += kMorsel) {
                if (earliest_err.min_key() < (row0 << 8)) break;
                const size_t M = static_cast<size_t>(std::min<uint64_t>(kMorsel, re - row0));
                const bool has_err = eval_ssa_morsel(row0, M, checked, resolved_inputs, st.insts, ms);
                if (has_err) {
                    for (size_t k = 0; k < M; ++k) {
                        uint16_t row_err = 0xffffu;
                        for (const auto& out : st.outputs) row_err = std::min(row_err, ms.err[out.src_reg][k]);
                        if (row_err != 0xffffu) {
                            record_row_err(earliest_err, row0 + k, row_err);
                            return;
                        }
                    }
                }
                for (const auto& out : st.outputs) {
                    store_morsel_output(ms, out.src_reg, out.out_type, row0, M, slots[out.slot], dummy_nulls);
                }
            }
        });
        earliest_err.rethrow();
    }
}

std::vector<std::shared_ptr<const ArrayData>>
eval_cpu_stages(ma_context* ctx, uint64_t rows, uint32_t overflow_mode, uint32_t total_slots,
                const std::vector<gpu::ProjectStageSpec>& stages) {
    std::vector<CpuSlotBuf> slots(total_slots);
    for (const auto& st : stages) {
        for (const auto& out : st.outputs) {
            auto& sb = slots[out.slot];
            sb.schema = out.schema;
            sb.out_type = out.out_type;
            sb.can_be_null = out.can_be_null;
            sb.is_temp = out.is_temp;
        }
    }
    if (!rows) {
        std::vector<std::shared_ptr<const ArrayData>> empty_res;
        for (uint32_t slot = 0; slot < total_slots; ++slot) {
            if (!slots[slot].is_temp && slots[slot].schema)
                empty_res.push_back(result_array(ctx, std::move(slots[slot].schema), 0, 0, nullptr, nullptr));
        }
        return empty_res;
    }

    const uint64_t bmp_bytes = cpu::bitmap_bytes(rows);
    uint64_t reserved_cap = 0;
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        auto& sb = slots[slot];
        if (sb.is_temp || !sb.schema) continue;
        reserved_cap = cpu::add(reserved_cap, padded_capacity(cpu_value_bytes(sb.out_type, rows), ctx),
                                "projection output capacity overflow");
        if (sb.can_be_null)
            reserved_cap = cpu::add(reserved_cap, padded_capacity(bmp_bytes, ctx),
                                    "projection output capacity overflow");
    }
    auto reservation = reserve(ctx, reserved_cap);
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        auto& sb = slots[slot];
        if (sb.is_temp || !sb.schema) continue;
        sb.values = allocate_reserved(ctx, reservation, cpu_value_bytes(sb.out_type, rows), Fill::unfilled);
        sb.val_ptr = mutable_data(sb.values.get());
        if (sb.can_be_null) {
            sb.validity = allocate_reserved(ctx, reservation, bmp_bytes, Fill::unfilled);
            sb.valid_ptr = mutable_data(sb.validity.get());
        }
    }

    const bool checked = overflow_mode == MA_OVERFLOW_CHECKED;
    for (const auto& st : stages) {
        const auto resolved_inputs = resolve_stage_inputs(ctx, st.inputs, slots);
        for (const auto& out : st.outputs) {
            if (!out.is_temp) continue;
            auto& sb = slots[out.slot];
            sb.values = allocate(ctx, cpu_value_bytes(out.out_type, rows), Fill::unfilled);
            sb.val_ptr = mutable_data(sb.values.get());
            if (out.can_be_null) {
                sb.validity = allocate(ctx, bmp_bytes, Fill::unfilled);
                sb.valid_ptr = mutable_data(sb.validity.get());
            }
        }

        const size_t n_outs = st.outputs.size();
        std::array<std::array<uint64_t, MA_PROJECT_MAX_OUTPUTS>, parallel::max_lanes> lane_nulls{};
        parallel::EarliestError earliest_err;

        const unsigned used_lanes = parallel::parallel_ranges(rows, 16384, kMorsel, [&](unsigned lane, uint64_t rb, uint64_t re) {
            MorselState ms;
            std::array<uint64_t, MA_PROJECT_MAX_OUTPUTS> my_nulls{};
            for (uint64_t row0 = rb; row0 < re; row0 += kMorsel) {
                if (earliest_err.min_key() < (row0 << 8)) break;
                const size_t M = static_cast<size_t>(std::min<uint64_t>(kMorsel, re - row0));
                const bool has_err = eval_ssa_morsel(row0, M, checked, resolved_inputs, st.insts, ms);
                if (has_err) {
                    for (size_t k = 0; k < M; ++k) {
                        uint16_t row_err = 0xffffu;
                        for (const auto& out : st.outputs) row_err = std::min(row_err, ms.err[out.src_reg][k]);
                        if (row_err != 0xffffu) {
                            record_row_err(earliest_err, row0 + k, row_err);
                            return;
                        }
                    }
                }
                for (size_t oi = 0; oi < n_outs; ++oi) {
                    const auto& out = st.outputs[oi];
                    store_morsel_output(ms, out.src_reg, out.out_type, row0, M, slots[out.slot], my_nulls[oi]);
                }
            }
            lane_nulls[lane] = my_nulls;
        });

        earliest_err.rethrow();

        for (size_t oi = 0; oi < n_outs; ++oi) {
            uint64_t total_n = 0;
            for (unsigned l = 0; l < used_lanes; ++l) total_n += lane_nulls[l][oi];
            slots[st.outputs[oi].slot].nulls = total_n;
        }
    }

    std::vector<std::shared_ptr<const ArrayData>> res;
    res.reserve(total_slots);
    for (uint32_t slot = 0; slot < total_slots; ++slot) {
        auto& sb = slots[slot];
        if (sb.is_temp || !sb.schema) continue;
        if (!sb.nulls) sb.validity.reset();
        res.push_back(result_array(ctx, std::move(sb.schema), static_cast<int64_t>(rows),
                                   static_cast<int64_t>(sb.nulls), std::move(sb.validity), std::move(sb.values)));
    }
    return res;
}

OneChunk eval_cpu_filter_mask(ma_context* ctx, uint64_t rows, uint32_t mode, bool nullable_root,
                              const gpu::ExprFilterPlan& expr) {
    const bool emit = mode == MA_NULL_SELECTION_EMIT_NULL;
    if (!rows) {
        auto s = schema_for_ptype(MA_PTYPE_BOOL, expr.can_be_null);
        return OneChunk(result_array(ctx, std::move(s), 0, 0, nullptr, nullptr));
    }

    const bool checked = expr.overflow_mode == MA_OVERFLOW_CHECKED;
    std::vector<CpuSlotBuf> slots(expr.total_slots);
    if (!expr.pre_stages.empty()) run_cpu_temp_stages(ctx, rows, checked, expr.pre_stages, slots);

    const uint64_t bmp_bytes = cpu::bitmap_bytes(rows);
    const bool need_validity = emit && expr.can_be_null && nullable_root;
    const uint64_t cap = need_validity
        ? cpu::add(padded_capacity(bmp_bytes, ctx), padded_capacity(bmp_bytes, ctx), "filter mask capacity overflow")
        : padded_capacity(bmp_bytes, ctx);
    auto reservation = reserve(ctx, cap);
    auto mask_vals = allocate_reserved(ctx, reservation, bmp_bytes, Fill::unfilled);
    auto* val_ptr = mutable_data(mask_vals.get());
    BufferPtr mask_valid;
    uint8_t* valid_ptr = nullptr;
    if (need_validity) {
        mask_valid = allocate_reserved(ctx, reservation, bmp_bytes, Fill::unfilled);
        valid_ptr = mutable_data(mask_valid.get());
    }

    const auto resolved_inputs = resolve_stage_inputs(ctx, expr.inputs, slots);
    std::array<uint64_t, parallel::max_lanes> lane_nulls{};
    parallel::EarliestError earliest_err;

    const unsigned used_lanes = parallel::parallel_ranges(rows, 16384, kMorsel, [&](unsigned lane, uint64_t rb, uint64_t re) {
        MorselState ms;
        uint64_t my_nulls = 0;
        for (uint64_t row0 = rb; row0 < re; row0 += kMorsel) {
            if (earliest_err.min_key() < (row0 << 8)) break;
            const size_t M = static_cast<size_t>(std::min<uint64_t>(kMorsel, re - row0));
            const bool has_err = eval_ssa_morsel(row0, M, checked, resolved_inputs, expr.insts, ms);
            const uint32_t pr = expr.pred_reg;
            if (has_err) {
                for (size_t k = 0; k < M; ++k) {
                    const uint16_t row_err = ms.err[pr][k];
                    if (row_err != 0xffffu) {
                        record_row_err(earliest_err, row0 + k, row_err);
                        return;
                    }
                    if (emit && !nullable_root && !mbit(ms.valid[pr], k)) {
                        earliest_err.record(((row0 + k) << 8) | 0xfeu, MA_EINVAL,
                                            "emitted null selection would add a null to a non-nullable root field");
                        return;
                    }
                }
            } else if (emit && !nullable_root && !all_valid_morsel(M, ms.valid[pr])) {
                for (size_t k = 0; k < M; ++k) {
                    if (!mbit(ms.valid[pr], k)) {
                        earliest_err.record(((row0 + k) << 8) | 0xfeu, MA_EINVAL,
                                            "emitted null selection would add a null to a non-nullable root field");
                        return;
                    }
                }
            }

            const uint64_t valid_cnt = popcount_morsel(ms.valid[pr]);
            my_nulls += (M - valid_cnt);
            if (valid_ptr) {
                std::memcpy(valid_ptr + (row0 >> 3), ms.valid[pr], static_cast<size_t>(cpu::bitmap_bytes(M)));
            }
            uint64_t bwords[kMorselWords];
            pack_bool_regs_morsel(ms.regs[pr], M, bwords);
            for (size_t w = 0; w < kMorselWords; ++w) bwords[w] &= ms.valid[pr][w];
            std::memcpy(val_ptr + (row0 >> 3), bwords, static_cast<size_t>(cpu::bitmap_bytes(M)));
        }
        lane_nulls[lane] = my_nulls;
    });

    earliest_err.rethrow();

    uint64_t nulls = 0;
    for (unsigned l = 0; l < used_lanes; ++l) nulls += lane_nulls[l];
    if (!nulls) mask_valid.reset();
    auto s = schema_for_ptype(MA_PTYPE_BOOL, mask_valid != nullptr);
    return OneChunk(result_array(ctx, std::move(s), static_cast<int64_t>(rows),
                                 mask_valid ? static_cast<int64_t>(nulls) : 0,
                                 std::move(mask_valid), std::move(mask_vals)));
}

uint64_t eval_cpu_count_expr(ma_context* ctx, uint64_t rows, const gpu::ExprFilterPlan& expr) {
    if (!rows) return 0;
    const bool checked = expr.overflow_mode == MA_OVERFLOW_CHECKED;
    std::vector<CpuSlotBuf> slots(expr.total_slots);
    if (!expr.pre_stages.empty()) run_cpu_temp_stages(ctx, rows, checked, expr.pre_stages, slots);

    const auto resolved_inputs = resolve_stage_inputs(ctx, expr.inputs, slots);
    std::array<uint64_t, parallel::max_lanes> lane_selected{};
    parallel::EarliestError earliest_err;

    const unsigned used_lanes = parallel::parallel_ranges(rows, 16384, kMorsel, [&](unsigned lane, uint64_t rb, uint64_t re) {
        MorselState ms;
        uint64_t my_sel = 0;
        for (uint64_t row0 = rb; row0 < re; row0 += kMorsel) {
            if (earliest_err.min_key() < (row0 << 8)) break;
            const size_t M = static_cast<size_t>(std::min<uint64_t>(kMorsel, re - row0));
            const bool has_err = eval_ssa_morsel(row0, M, checked, resolved_inputs, expr.insts, ms);
            const uint32_t pr = expr.pred_reg;
            if (has_err) {
                for (size_t k = 0; k < M; ++k) {
                    const uint16_t row_err = ms.err[pr][k];
                    if (row_err != 0xffffu) {
                        record_row_err(earliest_err, row0 + k, row_err);
                        return;
                    }
                }
            }
            uint64_t bwords[kMorselWords];
            pack_bool_regs_morsel(ms.regs[pr], M, bwords);
            for (size_t w = 0; w < kMorselWords; ++w) {
                my_sel += static_cast<uint64_t>(std::popcount(bwords[w] & ms.valid[pr][w]));
            }
        }
        lane_selected[lane] = my_sel;
    });

    earliest_err.rethrow();

    uint64_t selected = 0;
    for (unsigned l = 0; l < used_lanes; ++l) selected += lane_selected[l];
    return selected;
}

ChunkedPtr rename_chunked(ma_context* ctx, const ChunkedView& src, ma_chunked_column* raw_handle,
                          const std::string& name) {
    if (src.schema->name == name && raw_handle) {
        ma_chunked_retain(raw_handle);
        return ChunkedPtr(raw_handle);
    }
    auto renamed_schema = std::make_shared<Schema>(*src.schema);
    renamed_schema->name = name;
    std::vector<std::shared_ptr<const ArrayData>> chunks;
    chunks.reserve(src.chunks->size());
    for (const auto& ch : *src.chunks) {
        auto copy = std::make_shared<ArrayData>(*ch);
        copy->schema = renamed_schema;
        chunks.push_back(std::move(copy));
    }
    return make_chunked(ctx, std::move(renamed_schema), std::move(chunks));
}

void check_execution(ma_execution execution) {
    if (execution != MA_EXECUTION_CPU && execution != MA_EXECUTION_GPU && execution != MA_EXECUTION_AUTO)
        throw Error(MA_EINVAL, "invalid execution mode");
}

bool is_scalar_op(uint32_t op) noexcept {
    return op == MA_EXPR_SCALAR_INT64 || op == MA_EXPR_SCALAR_FLOAT64 || op == MA_EXPR_SCALAR_BOOL;
}

bool has_f64_math(const std::vector<NodePlan>& plans) noexcept {
    for (const auto& p : plans) {
        if (!p.needed || p.ptype != MA_PTYPE_F64) continue;
        const uint32_t op = p.spec.op;
        if (op == MA_EXPR_ADD || op == MA_EXPR_SUB || op == MA_EXPR_MUL || op == MA_EXPR_DIV) return true;
    }
    return false;
}

uint32_t count_needed_expr_complexity(const std::vector<NodePlan>& plans, uint64_t base_ops = 0) noexcept {
    uint64_t ops = base_ops;
    for (const auto& p : plans) {
        if (!p.needed) continue;
        if (p.spec.op != MA_EXPR_COLUMN && !is_scalar_op(p.spec.op)) ++ops;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(UINT32_MAX, std::max<uint64_t>(1, ops)));
}

void inspect_needed_expr_columns(const TableView& source, const std::vector<NodePlan>& plans,
                                 policy::Workload& workload) noexcept {
    std::vector<uint8_t> seen(source.columns.size(), 0);
    for (const auto& p : plans) {
        if (!p.needed || p.spec.op != MA_EXPR_COLUMN) continue;
        const auto idx = static_cast<size_t>(p.spec.lhs);
        if (idx < source.columns.size() && !seen[idx]) {
            seen[idx] = 1;
            policy::inspect_chunked(source.columns[idx], workload);
        }
    }
}
} // namespace

extern "C" ma_status ma_table_project(ma_context* context, const ma_table* table,
                                      const ma_expr_node* nodes, int64_t num_nodes,
                                      const int64_t* output_nodes, const char* const* output_names,
                                      int64_t num_outputs, const ma_project_options* options,
                                      ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "project output pointer is null");
        check_execution(execution);
        const auto source = table_data(table, context);
        if (num_nodes < 0 || num_outputs < 0)
            throw Error(MA_EINVAL, "negative projection node or output count");
        if ((num_nodes > 0 && !nodes) || (num_outputs > 0 && (!output_nodes || !output_names)))
            throw Error(MA_EINVAL, "missing projection nodes or outputs");

        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.overflow_mode > MA_OVERFLOW_WRAP)
            throw Error(MA_ENOTSUP, "unknown projection overflow mode");

        auto plans = validate_dag(source, nodes, num_nodes, opts);

        std::set<std::string> seen_names;
        for (int64_t o = 0; o < num_outputs; ++o) {
            if (!output_names[o]) throw Error(MA_EINVAL, "projection output column name is null");
            if (!seen_names.insert(output_names[o]).second)
                throw Error(MA_EINVAL, "duplicate projection output column name");
            if (output_nodes[o] < 0 || output_nodes[o] >= num_nodes)
                throw Error(MA_EINVAL, "projection output node index is out of range");
            plans[static_cast<size_t>(output_nodes[o])].needed = true;
        }
        propagate_needed(plans);

        const auto rows = static_cast<uint64_t>(source.rows);

        std::vector<TargetRequest> finals;
        std::vector<int32_t> computed_idx_for_out(static_cast<size_t>(num_outputs), -1);
        std::vector<int32_t> unique_slot_for_node(plans.size(), -1);
        uint32_t total_slots = 0;
        for (int64_t o = 0; o < num_outputs; ++o) {
            const auto node_idx = static_cast<size_t>(output_nodes[o]);
            if (plans[node_idx].spec.op == MA_EXPR_COLUMN) continue;
            if (unique_slot_for_node[node_idx] < 0) {
                const uint32_t slot = total_slots++;
                unique_slot_for_node[node_idx] = static_cast<int32_t>(slot);
                finals.push_back({node_idx, slot, schema_for_ptype(plans[node_idx].ptype, plans[node_idx].can_be_null,
                                                                   output_names[o]), false});
            }
            computed_idx_for_out[static_cast<size_t>(o)] = unique_slot_for_node[node_idx];
        }

        const uint32_t num_unique_finals = total_slots;
        auto stages = compile_project_stages(source, plans, finals, total_slots);

        policy::Workload workload;
        workload.kind = policy::OpKind::Project;
        workload.rows = rows;
        workload.complexity = count_needed_expr_complexity(plans, finals.size());
        {
            std::vector<const ChunkedView*> seen_cols;
            for (const auto& st : stages) {
                for (const auto& in : st.inputs) {
                    if (in.prior_slot >= 0 || !in.column) continue;
                    if (std::find(seen_cols.begin(), seen_cols.end(), in.column) == seen_cols.end()) {
                        seen_cols.push_back(in.column);
                        policy::inspect_chunked(*in.column, workload);
                    }
                }
            }
        }
        const bool f64_math = (execution == MA_EXECUTION_AUTO) && has_f64_math(plans);
        if (execution == MA_EXECUTION_AUTO && !finals.empty() && !f64_math &&
            workload.saw_f32_input && !workload.saw_non_f32_input && workload.complexity >= 4) {
            policy::Workload probe = workload;
            probe.has_fast_f32_gpu_path = true;
            if (policy::resolve_execution(context, execution, probe)) {
                workload.has_fast_f32_gpu_path =
                    gpu::project_has_fast_f32_path(context, rows, opts.overflow_mode, stages);
            }
        }
        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && (finals.empty() || f64_math)) on_gpu = false;

        auto assemble_projected_table = [&](std::vector<std::shared_ptr<const ArrayData>>&& computed_arrays) {
            std::vector<std::unique_ptr<OneChunk>> one_chunks(num_unique_finals);
            for (uint32_t s = 0; s < num_unique_finals; ++s)
                one_chunks[s] = std::make_unique<OneChunk>(std::move(computed_arrays[s]));

            auto root = std::make_shared<Schema>();
            root->format = "+s";
            root->layout.kind = LayoutKind::Struct;
            root->metadata = source.schema->metadata;
            std::vector<ChunkedPtr> out_columns;
            out_columns.reserve(static_cast<size_t>(num_outputs));
            for (int64_t o = 0; o < num_outputs; ++o) {
                const auto node_idx = static_cast<size_t>(output_nodes[o]);
                const auto& plan = plans[node_idx];
                const std::string col_name(output_names[o]);
                ChunkedPtr col;
                if (plan.spec.op == MA_EXPR_COLUMN) {
                    const auto src_idx = static_cast<size_t>(plan.spec.lhs);
                    col = rename_chunked(context, source.columns[src_idx], (*source.handles)[src_idx].get(), col_name);
                } else {
                    const auto slot = static_cast<size_t>(computed_idx_for_out[static_cast<size_t>(o)]);
                    col = rename_chunked(context, one_chunks[slot]->view(), nullptr, col_name);
                }
                root->children.push_back(chunked_data(col.get(), context).schema);
                out_columns.push_back(std::move(col));
            }
            return make_table(context, std::move(root), std::move(out_columns), source.rows, {});
        };

        if (on_gpu) {
            try {
                check_gpu_dag(context, source, rows, plans);
                GpuOperationScope gpu_scope(context, true);
                auto computed_arrays = gpu::project_stages(context, rows, opts.overflow_mode, total_slots, stages);
                auto result_tbl = assemble_projected_table(std::move(computed_arrays));
                gpu_scope.complete();
                *out = result_tbl.release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        auto computed_arrays = eval_cpu_stages(context, rows, opts.overflow_mode, total_slots, stages);
        auto result_tbl = assemble_projected_table(std::move(computed_arrays));
        *out = result_tbl.release();
    });
}

extern "C" ma_status ma_table_filter_expr(ma_context* context, const ma_table* table,
                                          const ma_expr_node* nodes, int64_t num_nodes,
                                          int64_t predicate_node, uint32_t null_selection,
                                          const ma_project_options* options,
                                          ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter_expr output pointer is null");
        check_execution(execution);
        if (null_selection != MA_NULL_SELECTION_DROP && null_selection != MA_NULL_SELECTION_EMIT_NULL)
            throw Error(MA_EINVAL, "invalid null selection behavior");
        const auto source = table_data(table, context);
        if (num_nodes <= 0 || !nodes)
            throw Error(MA_EINVAL, "missing filter expression nodes");

        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.overflow_mode > MA_OVERFLOW_WRAP)
            throw Error(MA_ENOTSUP, "unknown projection overflow mode");

        auto plans = validate_dag(source, nodes, num_nodes, opts);
        if (predicate_node < 0 || predicate_node >= num_nodes)
            throw Error(MA_EINVAL, "filter predicate node index is out of range");
        if (plans[static_cast<size_t>(predicate_node)].ptype != MA_PTYPE_BOOL)
            throw Error(MA_EINVAL, "filter predicate expression must produce a Boolean result");

        plans[static_cast<size_t>(predicate_node)].needed = true;
        propagate_needed(plans);

        const auto rows = static_cast<uint64_t>(source.rows);
        const auto pred_idx = static_cast<size_t>(predicate_node);
        const bool nullable_root = every_root_nullable(source);

        policy::Workload workload;
        workload.kind = policy::OpKind::Select;
        workload.rows = rows;
        workload.complexity = count_needed_expr_complexity(plans, source.columns.size());
        policy::inspect_table(source, workload);

        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && has_f64_math(plans)) on_gpu = false;
        if (on_gpu) {
            try {
                check_gpu_dag(context, source, rows, plans);
                if (null_selection == MA_NULL_SELECTION_DROP) {
                    if (const auto fast = try_extract_integer_predicate(source, plans, pred_idx)) {
                        GpuOperationScope gpu_scope(context, true);
                        auto res = filter_table(context, source, source.columns[fast->first], MA_NULL_SELECTION_DROP, true,
                                                &fast->second);
                        gpu_scope.complete();
                        *out = res.release();
                        return;
                    }
                    if (const auto conj = try_extract_conjunction(source, plans, pred_idx)) {
                        GpuOperationScope gpu_scope(context, true);
                        std::vector<ChunkedView> inputs;
                        inputs.reserve(conj->columns.size());
                        for (const auto col : conj->columns) inputs.push_back(source.columns[col]);
                        auto bits = gpu::conjunction_mask(context, inputs, conj->kinds, conj->terms, rows);
                        const OneChunk mask(result_array(context, schema_for_ptype(MA_PTYPE_BOOL, false),
                                                         static_cast<int64_t>(rows), 0, nullptr, std::move(bits)));
                        auto res = filter_table(context, source, mask.view(), MA_NULL_SELECTION_DROP, true);
                        gpu_scope.complete();
                        *out = res.release();
                        return;
                    }
                }
                const auto expr_plan = compile_filter_plan(source, plans, pred_idx, opts.overflow_mode);
                GpuOperationScope gpu_scope(context, true);
                auto filtered = gpu::filter_expr(context, source.columns, rows, null_selection, nullable_root, expr_plan);
                std::vector<ChunkedPtr> columns;
                columns.reserve(source.columns.size());
                for (size_t idx = 0; idx < filtered.columns.size(); ++idx)
                    columns.push_back(make_chunked(context, source.columns[idx].schema, std::move(filtered.columns[idx])));
                auto res = make_table(context, source.schema, std::move(columns), static_cast<int64_t>(filtered.rows), {});
                gpu_scope.complete();
                *out = res.release();
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        const auto expr_plan = compile_filter_plan(source, plans, pred_idx, opts.overflow_mode);
        const auto mask = eval_cpu_filter_mask(context, rows, null_selection, nullable_root, expr_plan);
        *out = filter_table(context, source, mask.view(), null_selection, false).release();
    });
}

extern "C" ma_status ma_table_count_expr(ma_context* context, const ma_table* table,
                                         const ma_expr_node* nodes, int64_t num_nodes,
                                         int64_t predicate_node, const ma_project_options* options,
                                         ma_execution execution, uint64_t* out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "count_expr output pointer is null");
        check_execution(execution);
        const auto source = table_data(table, context);
        if (num_nodes <= 0 || !nodes)
            throw Error(MA_EINVAL, "missing count expression nodes");

        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.overflow_mode > MA_OVERFLOW_WRAP)
            throw Error(MA_ENOTSUP, "unknown projection overflow mode");

        auto plans = validate_dag(source, nodes, num_nodes, opts);
        if (predicate_node < 0 || predicate_node >= num_nodes)
            throw Error(MA_EINVAL, "count predicate node index is out of range");
        if (plans[static_cast<size_t>(predicate_node)].ptype != MA_PTYPE_BOOL)
            throw Error(MA_EINVAL, "count predicate expression must produce a Boolean result");

        plans[static_cast<size_t>(predicate_node)].needed = true;
        propagate_needed(plans);

        const auto rows = static_cast<uint64_t>(source.rows);
        const auto pred_idx = static_cast<size_t>(predicate_node);

        policy::Workload workload;
        workload.kind = policy::OpKind::Scan;
        workload.rows = rows;
        workload.complexity = count_needed_expr_complexity(plans, 0);
        inspect_needed_expr_columns(source, plans, workload);

        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && has_f64_math(plans)) on_gpu = false;
        if (on_gpu) {
            try {
                check_gpu_dag(context, source, rows, plans);
                if (const auto fast = try_extract_integer_predicate(source, plans, pred_idx)) {
                    GpuOperationScope gpu_scope(context, true);
                    const uint64_t cnt = gpu::count_where(context, source.columns[fast->first], fast->second);
                    gpu_scope.complete();
                    *out = cnt;
                    return;
                }
                const auto expr_plan = compile_filter_plan(source, plans, pred_idx, opts.overflow_mode);
                GpuOperationScope gpu_scope(context, true);
                const uint64_t cnt = gpu::count_expr(context, rows, expr_plan);
                gpu_scope.complete();
                *out = cnt;
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        const auto expr_plan = compile_filter_plan(source, plans, pred_idx, opts.overflow_mode);
        *out = eval_cpu_count_expr(context, rows, expr_plan);
    });
}

// =============================================================================
// Wave 3C S3: Split-phase DAG scheduler, CPU reference oracles, and 3 additive
// C ABI v1 fused expression sink entry points.
// =============================================================================
namespace {

struct TableHandleGuard {
    ma_table* ptr = nullptr;
    TableHandleGuard() = default;
    explicit TableHandleGuard(ma_table* p) : ptr(p) {}
    ~TableHandleGuard() { if (ptr) ma_table_release(ptr); }
    TableHandleGuard(const TableHandleGuard&) = delete;
    TableHandleGuard& operator=(const TableHandleGuard&) = delete;
    ma_table* release() noexcept { ma_table* p = ptr; ptr = nullptr; return p; }
};

struct ColumnHandleGuard {
    ma_column* ptr = nullptr;
    ~ColumnHandleGuard() { if (ptr) ma_column_release(ptr); }
    ColumnHandleGuard() = default;
    ColumnHandleGuard(const ColumnHandleGuard&) = delete;
    ColumnHandleGuard& operator=(const ColumnHandleGuard&) = delete;
};

struct ChunkedHandleGuard {
    ma_chunked_column* ptr = nullptr;
    ~ChunkedHandleGuard() { if (ptr) ma_chunked_release(ptr); }
    ChunkedHandleGuard() = default;
    ChunkedHandleGuard(const ChunkedHandleGuard&) = delete;
    ChunkedHandleGuard& operator=(const ChunkedHandleGuard&) = delete;
};

void check_sub_status(ma_context* ctx, ma_status st) {
    if (st != MA_OK) {
        char buf[512]{};
        if (ctx && ma_context_error_copy(ctx, buf, sizeof(buf)) == MA_OK && buf[0] != '\0') {
            throw Error(st, std::string(buf));
        }
        throw Error(st, ma_status_message(st));
    }
}

bool is_binary_agg_op(uint32_t op) noexcept {
    return op == MA_AGG_COV_SAMP || op == MA_AGG_CORR || op == MA_AGG_REGR_R2;
}

std::shared_ptr<Schema> make_sink_agg_schema(uint32_t op, const Schema* col_sc, std::string name) {
    auto out = std::make_shared<Schema>();
    out->name = std::move(name);
    switch (op) {
    case MA_AGG_COUNT_ALL:
    case MA_AGG_COUNT_VALID:
        out->format = "l";
        out->layout = {LayoutKind::Fixed, 8};
        out->flags = 0;
        return out;
    case MA_AGG_SUM: {
        out->flags = 0;
        if (col_sc->format == "f") {
            out->format = "f";
            out->layout = {LayoutKind::Fixed, 4};
        } else if (col_sc->format == "g") {
            out->format = "g";
            out->layout = {LayoutKind::Fixed, 8};
        } else if (col_sc->layout.kind == LayoutKind::Fixed && col_sc->format.size() == 1 &&
                   std::string_view("CSIL").find(col_sc->format[0]) != std::string_view::npos) {
            out->format = "L";
            out->layout = {LayoutKind::Fixed, 8};
        } else {
            out->format = "l";
            out->layout = {LayoutKind::Fixed, 8};
        }
        return out;
    }
    case MA_AGG_MIN:
    case MA_AGG_MAX:
    case MA_AGG_FIRST:
    case MA_AGG_LAST: {
        auto copy = std::make_shared<Schema>(*col_sc);
        copy->name = out->name;
        copy->metadata.reset();
        copy->flags |= ARROW_FLAG_NULLABLE;
        return copy;
    }
    default:
        out->format = "g";
        out->layout = {LayoutKind::Fixed, 8};
        out->flags = ARROW_FLAG_NULLABLE;
        return out;
    }
}

ma_group_aggregate_options validate_group_agg_options(const ma_group_aggregate_options* options) {
    const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION, MA_GROUP_DROP_NULL_KEYS);
    if (opts.order > MA_FACTORIZE_SORTED)
        throw Error(MA_ENOTSUP, "unknown group aggregate order");
    if (opts.overflow_mode > MA_OVERFLOW_WRAP)
        throw Error(MA_ENOTSUP, "unknown group aggregate overflow mode");
    if (opts.float_equivalence > MA_FLOAT_EQUIVALENCE_NUMERIC)
        throw Error(MA_ENOTSUP, "unknown float equivalence mode");
    if ((opts.flags & ~MA_GROUP_DROP_NULL_KEYS) != 0u)
        throw Error(MA_ENOTSUP, "unknown group aggregate flags");
    return opts;
}

std::vector<ma_agg_spec> validate_expr_aggs(const std::vector<NodePlan>& plans,
                                            const ma_agg_spec* aggs, const char* const* agg_names,
                                            int64_t num_aggs, std::set<std::string>& seen_names) {
    if (num_aggs < 0) throw Error(MA_EINVAL, "negative aggregate count");
    if (num_aggs > 0 && (!aggs || !agg_names))
        throw Error(MA_EINVAL, "missing aggregate specs or names");
    const auto nnodes = static_cast<int64_t>(plans.size());
    std::vector<ma_agg_spec> out;
    out.reserve(static_cast<size_t>(num_aggs));
    for (int64_t i = 0; i < num_aggs; ++i) {
        if (!agg_names[i]) throw Error(MA_EINVAL, "aggregate output name is null");
        if (!seen_names.insert(agg_names[i]).second)
            throw Error(MA_EINVAL, "duplicate output column name");
        const auto& sp = checked_options(&aggs[i], MA_ARROW_ABI_VERSION);
        if (sp.op > MA_AGG_LAST) throw Error(MA_ENOTSUP, "unknown aggregation operator");
        if (sp.op == MA_AGG_COUNT_ALL) {
            if (sp.column != -1 || sp.aux_column != -1)
                throw Error(MA_EINVAL, "COUNT_ALL cannot reference expression nodes");
            out.push_back(sp);
            continue;
        }
        if (is_binary_agg_op(sp.op)) {
            if (sp.column < 0 || sp.column >= nnodes || sp.aux_column < 0 || sp.aux_column >= nnodes)
                throw Error(MA_EINVAL, "binary aggregate node index is out of range");
            const auto& p0 = plans[static_cast<size_t>(sp.column)];
            const auto& p1 = plans[static_cast<size_t>(sp.aux_column)];
            if (p0.ptype == UINT32_MAX || !is_numeric(p0.ptype) ||
                p1.ptype == UINT32_MAX || !is_numeric(p1.ptype))
                throw Error(MA_ENOTSUP, "binary statistical aggregation requires numeric expressions");
            out.push_back(sp);
            continue;
        }
        if (sp.column < 0 || sp.column >= nnodes || sp.aux_column != -1)
            throw Error(MA_EINVAL, "invalid unary aggregate node index");
        const auto& pc = plans[static_cast<size_t>(sp.column)];
        if (extension(*pc.schema))
            throw Error(MA_ENOTSUP, "aggregation does not support extension types");
        if (sp.op == MA_AGG_SUM || sp.op == MA_AGG_MEAN) {
            if (pc.ptype == UINT32_MAX)
                throw Error(MA_ENOTSUP, "SUM/MEAN require numeric or Boolean expressions");
        } else if (sp.op == MA_AGG_MIN || sp.op == MA_AGG_MAX) {
            const Schema& target = pc.schema->dictionary ? *pc.schema->dictionary : *pc.schema;
            (void)spec_of(target);
        } else if (sp.op == MA_AGG_VAR_SAMP || sp.op == MA_AGG_STD_SAMP || sp.op == MA_AGG_MEDIAN) {
            if (pc.ptype == UINT32_MAX || !is_numeric(pc.ptype))
                throw Error(MA_ENOTSUP, "statistical aggregation requires a numeric expression");
        }
        out.push_back(sp);
    }
    return out;
}

// Compute whether an expression node is guaranteed to evaluate to NULL without
// raising any error when EVERY MA_EXPR_COLUMN returns NULL (used for EMIT_NULL
// optimization in ma_expr_filter_project_scatter).
struct NullEvalInfo {
    bool guaranteed_null = false;
    bool may_error = false;
};

std::vector<NullEvalInfo> analyze_all_null_row(const std::vector<NodePlan>& plans) {
    std::vector<NullEvalInfo> info(plans.size());
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto& pl = plans[i];
        const auto& sp = pl.spec;
        switch (sp.op) {
        case MA_EXPR_COLUMN:
            info[i] = {true, false};
            break;
        case MA_EXPR_SCALAR_INT64:
        case MA_EXPR_SCALAR_FLOAT64:
        case MA_EXPR_SCALAR_BOOL:
            info[i] = {false, false};
            break;
        case MA_EXPR_IS_NULL:
        case MA_EXPR_IS_VALID:
            info[i] = {false, info[static_cast<size_t>(sp.lhs)].may_error};
            break;
        case MA_EXPR_COALESCE: {
            const auto& l = info[static_cast<size_t>(sp.lhs)];
            const auto& r = info[static_cast<size_t>(sp.rhs)];
            info[i] = {l.guaranteed_null && r.guaranteed_null && !l.may_error && !r.may_error,
                       l.may_error || (l.guaranteed_null && r.may_error)};
            break;
        }
        case MA_EXPR_IF_ELSE: {
            const auto& c = info[static_cast<size_t>(sp.lhs)];
            const auto& t = info[static_cast<size_t>(sp.rhs)];
            const auto& e = info[static_cast<size_t>(sp.scalar_bits)];
            if (c.guaranteed_null && !c.may_error) info[i] = {true, false};
            else info[i] = {false, c.may_error || t.may_error || e.may_error};
            break;
        }
        case MA_EXPR_AND:
        case MA_EXPR_OR: {
            const auto& l = info[static_cast<size_t>(sp.lhs)];
            const auto& r = info[static_cast<size_t>(sp.rhs)];
            info[i] = {l.guaranteed_null && r.guaranteed_null && !l.may_error && !r.may_error,
                       l.may_error || r.may_error};
            break;
        }
        case MA_EXPR_NEG:
        case MA_EXPR_NOT:
        case MA_EXPR_CAST_INT64:
        case MA_EXPR_CAST_FLOAT64:
        case MA_EXPR_CAST_BOOL:
        case MA_EXPR_CAST_INT32:
        case MA_EXPR_CAST_FLOAT32: {
            const auto& c = info[static_cast<size_t>(sp.lhs)];
            const bool err = c.may_error || (!c.guaranteed_null && pl.inst_can_error);
            info[i] = {c.guaranteed_null && !err, err};
            break;
        }
        default: {
            const auto& l = info[static_cast<size_t>(sp.lhs)];
            const auto& r = info[static_cast<size_t>(sp.rhs)];
            const bool err = l.may_error || r.may_error ||
                             (!l.guaranteed_null && !r.guaranteed_null && pl.inst_can_error);
            info[i] = {(l.guaranteed_null || r.guaranteed_null) && !err, err};
            break;
        }
        }
    }
    return info;
}

struct SplitPhaseCompiled {
    std::vector<gpu::SinkInputSpec> inputs;
    std::vector<gpu::ProjectInstSpec> insts;
    uint32_t pred_num_insts = 0;
    uint32_t key_num_insts = 0;
    uint32_t pred_reg = 0;
    uint32_t key_reg = 0;
    std::vector<uint32_t> agg_regs;
    uint32_t peak_reg = 0;
    bool pred_can_error = false;
    bool body_can_error = false;
    bool body_self_contained = false;
    bool uses_dim_payload = false;
};

// Strictly split-phase DAG scheduler: Phase A [0, pred_num_insts) contains ONLY
// predicate nodes; Phase B [pred_num_insts, total) contains body nodes (with
// optional key subgraph emitted first so HLL sketch stops at key_num_insts).
// sethi_ullman_order is ONLY ever run strictly within Phase A or within Phase B,
// never across the split boundary, so Phase B ops are NEVER hoisted ahead of
// pred_num_insts.
std::optional<SplitPhaseCompiled> try_compile_split_phase_mode(
    const std::vector<const ChunkedView*>& col_ptrs, size_t fact_col_count,
    const std::vector<NodePlan>& plans, std::optional<size_t> pred_node,
    std::optional<size_t> key_node, const std::vector<std::optional<size_t>>& agg_nodes,
    bool share_readonly_regs, uint32_t max_allowed_regs) {
    const size_t N = plans.size();
    const std::vector<int32_t> no_mat(N, -1);

    std::vector<size_t> pred_sub;
    std::vector<uint8_t> in_pred(N, 0);
    bool pred_err = false;
    if (pred_node) {
        pred_sub = collect_subgraph(plans, no_mat, {{*pred_node, 0, nullptr, true}});
        for (size_t idx : pred_sub) {
            in_pred[idx] = 1;
            if (plans[idx].inst_can_error) pred_err = true;
        }
    }

    std::vector<TargetRequest> body_targets;
    if (key_node) body_targets.push_back({*key_node, 0, nullptr, true});
    for (const auto& an : agg_nodes) {
        if (an) body_targets.push_back({*an, 0, nullptr, true});
    }

    std::vector<size_t> body_sub;
    bool body_err = false;
    if (!body_targets.empty()) {
        body_sub = collect_subgraph(plans, no_mat, body_targets);
        for (size_t idx : body_sub) {
            if (plans[idx].inst_can_error) body_err = true;
        }
    }

    // Only share read-only error-free column/scalar nodes across Phase A -> B.
    std::vector<uint8_t> shared(N, 0);
    bool any_shared = false;
    if (share_readonly_regs && pred_node) {
        for (size_t idx : body_sub) {
            if (!in_pred[idx]) continue;
            const uint32_t op = plans[idx].spec.op;
            if (op == MA_EXPR_COLUMN || is_scalar_op(op)) {
                shared[idx] = 1;
                any_shared = true;
            }
        }
    }

    // Order Phase A strictly within pred_sub.
    std::vector<size_t> pred_order = pred_sub;
    if (pred_node && !pred_err && pred_sub.size() > 3) {
        pred_order = sethi_ullman_order(plans, no_mat, {{*pred_node, 0, nullptr, true}}, pred_sub);
    }

    // Order Phase B strictly within body_sub \ shared, emitting key_sub before agg-only nodes.
    std::vector<size_t> key_order;
    std::vector<uint8_t> emitted_b(N, 0);
    for (size_t i = 0; i < N; ++i) {
        if (shared[i]) emitted_b[i] = 1;
    }
    auto filter_unemitted = [&](const std::vector<size_t>& ord) {
        std::vector<size_t> out;
        out.reserve(ord.size());
        for (size_t idx : ord) {
            if (!emitted_b[idx]) {
                emitted_b[idx] = 1;
                out.push_back(idx);
            }
        }
        return out;
    };
    if (key_node) {
        auto ksub = collect_subgraph(plans, no_mat, {{*key_node, 0, nullptr, true}});
        if (!body_err && ksub.size() > 3) {
            ksub = sethi_ullman_order(plans, no_mat, {{*key_node, 0, nullptr, true}}, ksub);
        }
        key_order = filter_unemitted(ksub);
    }
    std::vector<size_t> agg_order;
    if (!agg_nodes.empty()) {
        std::vector<TargetRequest> at;
        for (const auto& an : agg_nodes) {
            if (an) at.push_back({*an, 0, nullptr, true});
        }
        if (!at.empty()) {
            auto asub = collect_subgraph(plans, no_mat, at);
            if (!body_err && asub.size() > 3) {
                asub = sethi_ullman_order(plans, no_mat, at, asub);
            }
            agg_order = filter_unemitted(asub);
        }
    }

    const size_t total_insts = pred_order.size() + key_order.size() + agg_order.size();
    if (total_insts > MA_PROJECT_MAX_INSTS) return std::nullopt;

    SplitPhaseCompiled res;
    res.pred_can_error = pred_err;
    res.body_can_error = body_err;
    res.body_self_contained = !any_shared;
    res.agg_regs.assign(agg_nodes.size(), 0u);
    res.insts.reserve(total_insts);

    auto find_or_add_input = [&](size_t col_idx, uint32_t pt) -> std::optional<uint32_t> {
        const bool is_dim = col_idx >= fact_col_count;
        const ChunkedView* ptr = col_ptrs[col_idx];
        for (size_t i = 0; i < res.inputs.size(); ++i) {
            if (res.inputs[i].column == ptr && res.inputs[i].ptype == pt && res.inputs[i].is_dim == is_dim)
                return static_cast<uint32_t>(i);
        }
        if (res.inputs.size() >= MA_PROJECT_MAX_INPUTS) return std::nullopt;
        if (is_dim) res.uses_dim_payload = true;
        res.inputs.push_back({ptr, pt, is_dim});
        return static_cast<uint32_t>(res.inputs.size() - 1);
    };

    const uint32_t reg_limit_mask = (max_allowed_regs >= 32u) ? ~0u : ((1u << max_allowed_regs) - 1u);
    uint32_t free_mask = reg_limit_mask;
    std::vector<uint32_t> reg_of(N, UINT32_MAX);
    uint32_t peak_reg = 0;

    auto emit_inst = [&](size_t idx, std::vector<uint32_t>& uses, const std::vector<uint8_t>& pinned) -> bool {
        const auto& pl = plans[idx];
        const auto& sp = pl.spec;
        uint32_t op = sp.op;
        uint32_t r0 = 0, r1 = 0, r2 = 0;
        const uint32_t out_t = pl.ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : pl.ptype;
        uint32_t t0 = 0, t1 = 0, t2 = 0;
        uint64_t imm = 0;
        if (sp.op == MA_EXPR_COLUMN) {
            op = MA_POP_COLUMN;
            const auto ii = find_or_add_input(static_cast<size_t>(sp.lhs), out_t);
            if (!ii) return false;
            imm = *ii;
        } else if (is_scalar_op(sp.op)) {
            imm = sp.scalar_bits;
        } else {
            int64_t kids[3];
            size_t kc = 0;
            node_children(sp, kids, kc);
            if (kc >= 1) {
                const auto k0 = static_cast<size_t>(kids[0]);
                r0 = reg_of[k0];
                t0 = plans[k0].ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plans[k0].ptype;
            }
            if (kc >= 2) {
                const auto k1 = static_cast<size_t>(kids[1]);
                r1 = reg_of[k1];
                t1 = plans[k1].ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plans[k1].ptype;
            }
            if (kc >= 3) {
                const auto k2 = static_cast<size_t>(kids[2]);
                r2 = reg_of[k2];
                t2 = plans[k2].ptype == UINT32_MAX ? MA_PTYPE_VALIDITY_ONLY : plans[k2].ptype;
            } else if (sp.op >= MA_EXPR_EQ && sp.op <= MA_EXPR_GE) {
                t2 = cmp_domain_type(t0, t1);
            }
            for (size_t k = 0; k < kc; ++k) {
                const auto ku = static_cast<size_t>(kids[k]);
                if (--uses[ku] == 0 && !pinned[ku]) {
                    free_mask |= (1u << reg_of[ku]);
                }
            }
        }
        if (!free_mask) return false;
        const uint32_t dst = static_cast<uint32_t>(std::countr_zero(free_mask));
        free_mask &= ~(1u << dst);
        reg_of[idx] = dst;
        if (dst > peak_reg) peak_reg = dst;
        if (uses[idx] == 0 && !pinned[idx]) free_mask |= (1u << dst);
        const uint32_t op_regs = (op & 0xffu) | ((dst & 0x3fu) << 8) | ((r0 & 0x3fu) << 14) |
                                 ((r1 & 0x3fu) << 20) | ((r2 & 0x3fu) << 26);
        const uint32_t types = (out_t & 0xffu) | ((t0 & 0xffu) << 8) | ((t1 & 0xffu) << 16) | ((t2 & 0xffu) << 24);
        res.insts.push_back({imm, op_regs, types});
        return true;
    };

    // Phase A register allocation (pin pred_node and any shared read-only nodes).
    if (pred_node) {
        std::vector<uint32_t> p_uses(N, 0);
        for (size_t idx : pred_order) {
            if (plans[idx].spec.op == MA_EXPR_COLUMN) continue;
            int64_t kids[3];
            size_t kc = 0;
            node_children(plans[idx].spec, kids, kc);
            for (size_t k = 0; k < kc; ++k) ++p_uses[static_cast<size_t>(kids[k])];
        }
        std::vector<uint8_t> p_pin(N, 0);
        p_pin[*pred_node] = 1;
        for (size_t i = 0; i < N; ++i) {
            if (shared[i]) p_pin[i] = 1;
        }
        for (size_t idx : pred_order) {
            if (!emit_inst(idx, p_uses, p_pin)) return std::nullopt;
        }
        res.pred_reg = reg_of[*pred_node];
        res.pred_num_insts = static_cast<uint32_t>(res.insts.size());

        // Release pred_reg (unless it is itself shared into Phase B).
        free_mask = reg_limit_mask;
        for (size_t i = 0; i < N; ++i) {
            if (shared[i]) {
                free_mask &= ~(1u << reg_of[i]);
            } else {
                reg_of[i] = UINT32_MAX;
            }
        }
    }

    // Phase B register allocation (key_order then agg_order).
    std::vector<uint32_t> b_uses(N, 0);
    auto add_uses = [&](const std::vector<size_t>& ord) {
        for (size_t idx : ord) {
            if (plans[idx].spec.op == MA_EXPR_COLUMN) continue;
            int64_t kids[3];
            size_t kc = 0;
            node_children(plans[idx].spec, kids, kc);
            for (size_t k = 0; k < kc; ++k) ++b_uses[static_cast<size_t>(kids[k])];
        }
    };
    add_uses(key_order);
    add_uses(agg_order);
    std::vector<uint8_t> b_pin(N, 0);
    if (key_node) b_pin[*key_node] = 1;
    for (const auto& an : agg_nodes) {
        if (an) b_pin[*an] = 1;
    }

    for (size_t idx : key_order) {
        if (!emit_inst(idx, b_uses, b_pin)) return std::nullopt;
    }
    res.key_num_insts = static_cast<uint32_t>(res.insts.size());
    if (key_node) res.key_reg = reg_of[*key_node];

    for (size_t idx : agg_order) {
        if (!emit_inst(idx, b_uses, b_pin)) return std::nullopt;
    }
    for (size_t a = 0; a < agg_nodes.size(); ++a) {
        if (agg_nodes[a]) res.agg_regs[a] = reg_of[*agg_nodes[a]];
    }
    res.peak_reg = peak_reg;
    return res;
}

std::optional<SplitPhaseCompiled> try_compile_split_phase(
    const std::vector<const ChunkedView*>& col_ptrs, size_t fact_col_count,
    const std::vector<NodePlan>& plans, std::optional<size_t> pred_node,
    std::optional<size_t> key_node, const std::vector<std::optional<size_t>>& agg_nodes,
    bool prefer_self_contained = false) {
    if (!prefer_self_contained && pred_node) {
        // Share read-only CSE column registers across Phase A -> B when peak_reg < 8 (<= 8 regs).
        if (auto shared = try_compile_split_phase_mode(col_ptrs, fact_col_count, plans, pred_node,
                                                       key_node, agg_nodes, true, 8u)) {
            return shared;
        }
    }
    if (auto reload = try_compile_split_phase_mode(col_ptrs, fact_col_count, plans, pred_node,
                                                   key_node, agg_nodes, false, MA_PROJECT_MAX_REGS)) {
        return reload;
    }
    if (pred_node) {
        // Last chance if reloading exceeded 64 insts: try sharing up to 16 regs.
        return try_compile_split_phase_mode(col_ptrs, fact_col_count, plans, pred_node,
                                            key_node, agg_nodes, true, MA_PROJECT_MAX_REGS);
    }
    return std::nullopt;
}

bool classify_sink_agg(const ma_agg_spec& sp, uint32_t in_ptype, uint64_t rows, bool is_global,
                       bool wrap_sum, uint32_t& out_sink_op, uint8_t& out_wrap64) noexcept {
    out_wrap64 = 0;
    switch (sp.op) {
    case MA_AGG_COUNT_ALL:
        out_sink_op = MA_SINK_AGG_COUNT_ALL;
        return true;
    case MA_AGG_COUNT_VALID:
        if (in_ptype == UINT32_MAX) return false;
        out_sink_op = MA_SINK_AGG_COUNT_VALID;
        return true;
    case MA_AGG_SUM:
        // Explicitly exclude SUM(f32/f64) to preserve ADR 0006 64-row positional tree.
        if (is_signed_int(in_ptype) || in_ptype == MA_PTYPE_BOOL) {
            out_sink_op = MA_SINK_AGG_SUM_SIGNED;
            out_wrap64 = (!is_global && wrap_sum) ? 1u : 0u;
            return true;
        }
        if (is_unsigned_int(in_ptype)) {
            out_sink_op = MA_SINK_AGG_SUM_UNSIGNED;
            out_wrap64 = (!is_global && wrap_sum) ? 1u : 0u;
            return true;
        }
        return false;
    case MA_AGG_MEAN:
        if (!is_global) return false;
        // Exact integer MEAN matching FastAggKind::MeanExactInt bit-for-bit (sum <= 2^53).
        if (in_ptype == MA_PTYPE_BOOL || in_ptype == MA_PTYPE_I8 || in_ptype == MA_PTYPE_I16 ||
            (in_ptype == MA_PTYPE_I32 && rows <= (1ULL << 21))) {
            out_sink_op = MA_SINK_AGG_MEAN_SIGNED;
            return true;
        }
        if (in_ptype == MA_PTYPE_U8 || in_ptype == MA_PTYPE_U16 ||
            (in_ptype == MA_PTYPE_U32 && rows <= (1ULL << 21))) {
            out_sink_op = MA_SINK_AGG_MEAN_UNSIGNED;
            return true;
        }
        return false;
    case MA_AGG_MIN:
        if (in_ptype == UINT32_MAX) return false;
        out_sink_op = MA_SINK_AGG_MIN;
        return true;
    case MA_AGG_MAX:
        if (in_ptype == UINT32_MAX) return false;
        out_sink_op = MA_SINK_AGG_MAX;
        return true;
    case MA_AGG_FIRST:
        if (!is_global || in_ptype == UINT32_MAX) return false;
        out_sink_op = MA_SINK_AGG_FIRST;
        return true;
    case MA_AGG_LAST:
        if (!is_global || in_ptype == UINT32_MAX) return false;
        out_sink_op = MA_SINK_AGG_LAST;
        return true;
    default:
        return false;
    }
}

TablePtr assemble_agg_sink_table(ma_context* context, const std::shared_ptr<const Schema>& root_meta_src,
                                 gpu::AggSinkResult&& res) {
    auto root = std::make_shared<Schema>();
    root->format = "+s";
    root->layout.kind = LayoutKind::Struct;
    if (root_meta_src) root->metadata = root_meta_src->metadata;
    std::vector<ChunkedPtr> cols;
    cols.reserve((res.key_col ? 1 : 0) + res.agg_cols.size());
    auto wrap_col = [&](ColumnPtr&& c) {
        auto arr = column_data(c.get(), context);
        std::vector<std::shared_ptr<const ArrayData>> ch;
        if (arr->length > 0) ch.push_back(arr);
        auto ck = make_chunked(context, arr->schema, std::move(ch));
        root->children.push_back(arr->schema);
        cols.push_back(std::move(ck));
    };
    if (res.key_col) wrap_col(std::move(res.key_col));
    for (auto& ac : res.agg_cols) wrap_col(std::move(ac));
    return make_table(context, std::move(root), std::move(cols), static_cast<int64_t>(res.num_rows), {});
}

bool is_star_join_key_ptype(uint32_t pt) noexcept {
    return pt == MA_PTYPE_I32 || pt == MA_PTYPE_I64 || pt == MA_PTYPE_U32 || pt == MA_PTYPE_U64;
}

bool is_star_region_ptype(uint32_t pt) noexcept {
    return pt == MA_PTYPE_BOOL || is_int(pt);
}

ma_table* run_unfused_filter_project(ma_context* context, const ma_table* table,
                                     const ma_expr_node* nodes, int64_t num_nodes,
                                     int64_t predicate_node, uint32_t null_selection,
                                     const int64_t* output_nodes, const char* const* output_names,
                                     int64_t num_outputs, const ma_project_options* options,
                                     ma_execution exec) {
    TableHandleGuard filtered;
    check_sub_status(context, ma_table_filter_expr(context, table, nodes, num_nodes, predicate_node,
                                                   null_selection, options, exec, &filtered.ptr));
    TableHandleGuard projected;
    check_sub_status(context, ma_table_project(context, filtered.ptr, nodes, num_nodes, output_nodes,
                                               output_names, num_outputs, options, exec, &projected.ptr));
    return projected.release();
}

ma_table* run_unfused_filter_aggregate(ma_context* context, const ma_table* table,
                                       const ma_expr_node* nodes, int64_t num_nodes,
                                       int64_t predicate_node,
                                       const int64_t* key_nodes, const char* const* key_names, int64_t num_keys,
                                       const std::vector<ma_agg_spec>& checked_aggs,
                                       const char* const* agg_names, int64_t num_aggs,
                                       const ma_project_options* expr_options,
                                       const ma_group_aggregate_options* agg_options,
                                       ma_execution exec) {
    TableHandleGuard filtered;
    const ma_table* stage_tbl = table;
    if (predicate_node >= 0) {
        check_sub_status(context, ma_table_filter_expr(context, table, nodes, num_nodes, predicate_node,
                                                       MA_NULL_SELECTION_DROP, expr_options, exec, &filtered.ptr));
        stage_tbl = filtered.ptr;
    }

    // Build minimal projected table: one column per key (distinct index for
    // ma_table_group_aggregate) followed by deduplicated unique agg value nodes.
    std::vector<int64_t> proj_nodes;
    std::vector<std::string> proj_name_strs;
    std::vector<int64_t> key_col_indices;
    key_col_indices.reserve(static_cast<size_t>(num_keys));
    for (int64_t k = 0; k < num_keys; ++k) {
        key_col_indices.push_back(static_cast<int64_t>(proj_nodes.size()));
        proj_nodes.push_back(key_nodes[k]);
        proj_name_strs.emplace_back(key_names[k]);
    }
    auto find_or_add_val = [&](int64_t nidx) -> int64_t {
        for (size_t i = static_cast<size_t>(num_keys); i < proj_nodes.size(); ++i) {
            if (proj_nodes[i] == nidx) return static_cast<int64_t>(i);
        }
        const auto cid = static_cast<int64_t>(proj_nodes.size());
        proj_nodes.push_back(nidx);
        // Generate a name guaranteed not to collide with key_names.
        std::string nm = "__ma_s3_v" + std::to_string(cid);
        while (std::find(proj_name_strs.begin(), proj_name_strs.end(), nm) != proj_name_strs.end()) {
            nm.push_back('_');
        }
        proj_name_strs.push_back(std::move(nm));
        return cid;
    };
    std::vector<ma_agg_spec> mapped_aggs = checked_aggs;
    for (auto& sp : mapped_aggs) {
        if (sp.column >= 0) sp.column = find_or_add_val(sp.column);
        if (sp.aux_column >= 0) sp.aux_column = find_or_add_val(sp.aux_column);
    }
    std::vector<const char*> proj_names;
    proj_names.reserve(proj_name_strs.size());
    for (const auto& s : proj_name_strs) proj_names.push_back(s.c_str());

    TableHandleGuard projected;
    check_sub_status(context, ma_table_project(context, stage_tbl, nodes, num_nodes,
                                               proj_nodes.empty() ? nullptr : proj_nodes.data(),
                                               proj_names.empty() ? nullptr : proj_names.data(),
                                               static_cast<int64_t>(proj_nodes.size()),
                                               expr_options, exec, &projected.ptr));

    TableHandleGuard result;
    check_sub_status(context, ma_table_group_aggregate(
        context, projected.ptr,
        key_col_indices.empty() ? nullptr : key_col_indices.data(), num_keys,
        mapped_aggs.empty() ? nullptr : mapped_aggs.data(),
        agg_names, num_aggs, agg_options, exec, &result.ptr));
    return result.release();
}

ma_table* run_unfused_star_expr_aggregate(
    ma_context* context, const ma_table* fact, const ma_table* dim,
    const TableView& fact_view, const TableView& dim_view,
    int64_t fact_key_column, int64_t dim_key_column,
    int64_t dim_region_column, const char* region_name,
    const ma_expr_node* nodes, int64_t num_nodes,
    int64_t predicate_node, const std::vector<NodePlan>& combined_plans,
    const std::vector<ma_agg_spec>& checked_aggs, const char* const* agg_names, int64_t num_aggs,
    const ma_join_options& jopts, const ma_project_options& eopts, const ma_group_aggregate_options& aopts,
    ma_execution exec) {
    const auto F = static_cast<int64_t>(fact_view.columns.size());
    const auto D = static_cast<int64_t>(dim_view.columns.size());

    // Step 1: Optional fact-side filter (remap predicate subgraph using fact cols only).
    TableHandleGuard filtered_fact;
    const ma_table* cur_fact = fact;
    if (predicate_node >= 0) {
        std::vector<ma_expr_node> pred_nodes(nodes, nodes + num_nodes);
        // Unneeded nodes referencing dim columns would fail fact-only validate_dag;
        // replace unreferenced dim column nodes with dummy scalar 0.
        std::vector<uint8_t> in_pred(static_cast<size_t>(num_nodes), 0);
        in_pred[static_cast<size_t>(predicate_node)] = 1;
        for (int64_t i = num_nodes - 1; i >= 0; --i) {
            if (!in_pred[static_cast<size_t>(i)]) continue;
            const auto& sp = nodes[i];
            if (sp.op == MA_EXPR_COLUMN) continue;
            if (sp.lhs >= 0) in_pred[static_cast<size_t>(sp.lhs)] = 1;
            if (sp.rhs >= 0) in_pred[static_cast<size_t>(sp.rhs)] = 1;
            if (sp.op == MA_EXPR_IF_ELSE) in_pred[static_cast<size_t>(sp.scalar_bits)] = 1;
        }
        for (int64_t i = 0; i < num_nodes; ++i) {
            if (!in_pred[static_cast<size_t>(i)]) {
                pred_nodes[static_cast<size_t>(i)] = ma_expr_node{
                    sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 0, {0, 0}};
            }
        }
        check_sub_status(context, ma_table_filter_expr(context, fact, pred_nodes.data(), num_nodes,
                                                       predicate_node, MA_NULL_SELECTION_DROP,
                                                       &eopts, exec, &filtered_fact.ptr));
        cur_fact = filtered_fact.ptr;
    }

    // Step 2: Join indexers (validates dim uniqueness even when cur_fact is empty).
    ma_join_indexers_result jres{};
    check_sub_status(context, ma_table_join_indexers(context, cur_fact, dim,
                                                     &fact_key_column, &dim_key_column, 1,
                                                     &jopts, exec, &jres));
    ColumnHandleGuard left_idx_guard;
    left_idx_guard.ptr = jres.left_indices;
    ColumnHandleGuard right_idx_guard;
    right_idx_guard.ptr = jres.right_indices;

    const auto cur_fact_view = table_data(cur_fact, context);

    // Build combined minimal table: col 0 = joined dim_region (renamed to region_name),
    // followed by each fact/dim column referenced by aggregate nodes.
    std::vector<int64_t> col_remap(static_cast<size_t>(F + D), -1);
    std::vector<ChunkedPtr> joined_cols;
    auto joined_root = std::make_shared<Schema>();
    joined_root->format = "+s";
    joined_root->layout.kind = LayoutKind::Struct;
    joined_root->metadata = fact_view.schema->metadata;

    auto wrap_idx_chunked = [&](ma_column* idx_col) -> ChunkedPtr {
        auto arr = column_data(idx_col, context);
        std::vector<std::shared_ptr<const ArrayData>> ch;
        if (arr->length > 0) ch.push_back(arr);
        return make_chunked(context, arr->schema, std::move(ch));
    };
    ChunkedPtr left_idx_ck = jres.left_indices ? wrap_idx_chunked(jres.left_indices) : nullptr;
    ChunkedPtr right_idx_ck = wrap_idx_chunked(jres.right_indices);

    auto take_side = [&](const ChunkedView& src_col, ma_chunked_column* src_handle, bool is_right,
                         const std::string& nm, bool force_nullable) -> ChunkedPtr {
        ChunkedPtr taken_ptr;
        if (!is_right && !left_idx_ck) {
            taken_ptr = rename_chunked(context, src_col, src_handle, nm);
        } else {
            ChunkedHandleGuard taken_raw;
            check_sub_status(context, ma_chunked_take(context, src_handle,
                                                      is_right ? right_idx_ck.get() : left_idx_ck.get(),
                                                      exec, &taken_raw.ptr));
            taken_ptr = rename_chunked(context, chunked_data(taken_raw.ptr, context), taken_raw.ptr, nm);
        }
        if (force_nullable) {
            const auto tv = chunked_data(taken_ptr.get(), context);
            if (!nullable(*tv.schema)) {
                auto sc = std::make_shared<Schema>(*tv.schema);
                sc->flags |= ARROW_FLAG_NULLABLE;
                std::vector<std::shared_ptr<const ArrayData>> ch = *tv.chunks;
                for (auto& a : ch) {
                    auto copy = std::make_shared<ArrayData>(*a);
                    copy->schema = sc;
                    a = std::move(copy);
                }
                taken_ptr = make_chunked(context, std::move(sc), std::move(ch));
            }
        }
        return taken_ptr;
    };

    const bool is_left = (jopts.kind == MA_JOIN_LEFT);
    {
        auto rc = take_side(dim_view.columns[static_cast<size_t>(dim_region_column)],
                            (*dim_view.handles)[static_cast<size_t>(dim_region_column)].get(),
                            true, region_name, is_left);
        joined_root->children.push_back(chunked_data(rc.get(), context).schema);
        joined_cols.push_back(std::move(rc));
        col_remap[static_cast<size_t>(F + dim_region_column)] = 0;
    }

    // Mark only aggregate-reachable nodes.
    std::vector<uint8_t> in_agg(static_cast<size_t>(num_nodes), 0);
    for (const auto& sp : checked_aggs) {
        if (sp.column >= 0) in_agg[static_cast<size_t>(sp.column)] = 1;
        if (sp.aux_column >= 0) in_agg[static_cast<size_t>(sp.aux_column)] = 1;
    }
    for (int64_t i = num_nodes - 1; i >= 0; --i) {
        if (!in_agg[static_cast<size_t>(i)]) continue;
        const auto& sp = combined_plans[static_cast<size_t>(i)].spec;
        if (sp.op == MA_EXPR_COLUMN) continue;
        if (sp.lhs >= 0) in_agg[static_cast<size_t>(sp.lhs)] = 1;
        if (sp.rhs >= 0) in_agg[static_cast<size_t>(sp.rhs)] = 1;
        if (sp.op == MA_EXPR_IF_ELSE) in_agg[static_cast<size_t>(sp.scalar_bits)] = 1;
    }

    std::vector<ma_expr_node> remapped_nodes(static_cast<size_t>(num_nodes));
    for (int64_t i = 0; i < num_nodes; ++i) {
        if (!in_agg[static_cast<size_t>(i)]) {
            remapped_nodes[static_cast<size_t>(i)] = ma_expr_node{
                sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_SCALAR_INT64, 0, -1, -1, 0, {0, 0}};
            continue;
        }
        remapped_nodes[static_cast<size_t>(i)] = nodes[i];
        if (nodes[i].op == MA_EXPR_COLUMN) {
            const auto orig = static_cast<size_t>(nodes[i].lhs);
            if (col_remap[orig] < 0) {
                const auto cid = static_cast<int64_t>(joined_cols.size());
                std::string nm = "__ma_star_c" + std::to_string(cid);
                if (nm == region_name) nm.push_back('_');
                ChunkedPtr col;
                if (orig < static_cast<size_t>(F)) {
                    col = take_side(cur_fact_view.columns[orig], (*cur_fact_view.handles)[orig].get(),
                                    false, nm, false);
                } else {
                    const size_t di = orig - static_cast<size_t>(F);
                    col = take_side(dim_view.columns[di], (*dim_view.handles)[di].get(),
                                    true, nm, is_left);
                }
                joined_root->children.push_back(chunked_data(col.get(), context).schema);
                joined_cols.push_back(std::move(col));
                col_remap[orig] = cid;
            }
            remapped_nodes[static_cast<size_t>(i)].lhs = col_remap[orig];
        }
    }

    // Add node referencing column 0 (region) for key_nodes[0].
    const int64_t region_node_idx = static_cast<int64_t>(remapped_nodes.size());
    remapped_nodes.push_back(ma_expr_node{
        sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}});

    auto joined_tbl = make_table(context, std::move(joined_root), std::move(joined_cols), jres.num_rows, {});
    return run_unfused_filter_aggregate(context, joined_tbl.get(),
                                        remapped_nodes.data(), static_cast<int64_t>(remapped_nodes.size()),
                                        -1, &region_node_idx, &region_name, 1,
                                        checked_aggs, agg_names, num_aggs, &eopts, &aopts, exec);
}

} // namespace

extern "C" ma_status ma_table_filter_project(ma_context* context, const ma_table* table,
                                             const ma_expr_node* nodes, int64_t num_nodes,
                                             int64_t predicate_node, uint32_t null_selection,
                                             const int64_t* output_nodes, const char* const* output_names,
                                             int64_t num_outputs, const ma_project_options* options,
                                             ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter_project output pointer is null");
        check_execution(execution);
        if (null_selection != MA_NULL_SELECTION_DROP && null_selection != MA_NULL_SELECTION_EMIT_NULL)
            throw Error(MA_EINVAL, "invalid null selection behavior");
        const auto source = table_data(table, context);
        if (num_nodes <= 0 || !nodes || num_outputs < 0)
            throw Error(MA_EINVAL, "invalid filter_project node or output count");
        if (num_outputs > 0 && (!output_nodes || !output_names))
            throw Error(MA_EINVAL, "missing filter_project output nodes or names");

        const auto& opts = checked_options(options, MA_ARROW_ABI_VERSION);
        if (opts.overflow_mode > MA_OVERFLOW_WRAP)
            throw Error(MA_ENOTSUP, "unknown projection overflow mode");

        auto plans = validate_dag(source, nodes, num_nodes, opts);
        if (predicate_node < 0 || predicate_node >= num_nodes)
            throw Error(MA_EINVAL, "filter_project predicate node index is out of range");
        if (plans[static_cast<size_t>(predicate_node)].ptype != MA_PTYPE_BOOL)
            throw Error(MA_EINVAL, "filter_project predicate expression must produce a Boolean result");

        std::set<std::string> seen_names;
        for (int64_t o = 0; o < num_outputs; ++o) {
            if (!output_names[o]) throw Error(MA_EINVAL, "filter_project output column name is null");
            if (!seen_names.insert(output_names[o]).second)
                throw Error(MA_EINVAL, "duplicate filter_project output column name");
            if (output_nodes[o] < 0 || output_nodes[o] >= num_nodes)
                throw Error(MA_EINVAL, "filter_project output node index is out of range");
            plans[static_cast<size_t>(output_nodes[o])].needed = true;
        }
        const auto pred_idx = static_cast<size_t>(predicate_node);
        plans[pred_idx].needed = true;
        propagate_needed(plans);

        const auto rows = static_cast<uint64_t>(source.rows);
        const bool nullable_root = every_root_nullable(source);

        policy::Workload workload;
        workload.kind = policy::OpKind::Project;
        workload.rows = rows;
        workload.complexity = count_needed_expr_complexity(plans, static_cast<uint64_t>(num_outputs) + 1u);
        inspect_needed_expr_columns(source, plans, workload);
        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && has_f64_math(plans)) on_gpu = false;

        if (on_gpu) {
            try {
                check_gpu_dag(context, source, rows, plans);

                // Collect unique output targets (all primitive for single-stage scatter).
                bool all_prim = true;
                std::vector<TargetRequest> body_targets;
                std::vector<int32_t> unique_slot(plans.size(), -1);
                std::vector<size_t> out_to_slot(static_cast<size_t>(num_outputs), 0);
                for (int64_t o = 0; o < num_outputs; ++o) {
                    const auto nidx = static_cast<size_t>(output_nodes[o]);
                    if (plans[nidx].ptype == UINT32_MAX) {
                        all_prim = false;
                        break;
                    }
                    if (unique_slot[nidx] < 0) {
                        const auto slot = static_cast<uint32_t>(body_targets.size());
                        unique_slot[nidx] = static_cast<int32_t>(slot);
                        std::shared_ptr<Schema> osc;
                        if (plans[nidx].spec.op == MA_EXPR_COLUMN) {
                            osc = std::make_shared<Schema>(*plans[nidx].schema);
                            osc->name = output_names[o];
                        } else {
                            osc = schema_for_ptype(plans[nidx].ptype, plans[nidx].can_be_null, output_names[o]);
                        }
                        body_targets.push_back({nidx, slot, std::move(osc), false});
                    }
                    out_to_slot[static_cast<size_t>(o)] = static_cast<size_t>(unique_slot[nidx]);
                }

                std::vector<int32_t> no_mat(plans.size(), -1);
                std::optional<gpu::ProjectStageSpec> body_stage;
                if (all_prim && !body_targets.empty() && body_targets.size() <= MA_PROJECT_MAX_OUTPUTS) {
                    body_stage = try_build_stage(source, plans, no_mat, body_targets);
                }

                if (all_prim && (body_targets.empty() || body_stage.has_value())) {
                    gpu::FilterProjectSinkPlan fp_plan;
                    fp_plan.pred = compile_filter_plan(source, plans, pred_idx, opts.overflow_mode);
                    fp_plan.has_pred = true;
                    fp_plan.null_selection = null_selection;
                    fp_plan.nullable_root = nullable_root;
                    fp_plan.overflow_mode = opts.overflow_mode;
                    if (body_stage) {
                        fp_plan.body_can_error = body_stage->can_error;
                        fp_plan.body_inputs.reserve(body_stage->inputs.size());
                        for (const auto& bi : body_stage->inputs) {
                            fp_plan.body_inputs.push_back({bi.column, bi.ptype, false});
                        }
                        fp_plan.body_insts = std::move(body_stage->insts);
                        fp_plan.body_outputs = std::move(body_stage->outputs);
                        if (null_selection == MA_NULL_SELECTION_EMIT_NULL && fp_plan.pred.can_be_null) {
                            const auto null_info = analyze_all_null_row(plans);
                            for (size_t k = 0; k < body_targets.size(); ++k) {
                                const auto& ni = null_info[body_targets[k].node_idx];
                                if (ni.guaranteed_null && !ni.may_error) {
                                    fp_plan.strict_mask |= (1u << static_cast<uint32_t>(k));
                                } else {
                                    fp_plan.eval_nonstrict_on_null = true;
                                }
                            }
                        }
                    }

                    GpuOperationScope gpu_scope(context, true);
                    auto fres = gpu::expr_filter_project(context, rows, fp_plan);

                    std::vector<std::unique_ptr<OneChunk>> one_chunks(fres.arrays.size());
                    for (size_t s = 0; s < fres.arrays.size(); ++s) {
                        one_chunks[s] = std::make_unique<OneChunk>(std::move(fres.arrays[s]));
                    }
                    auto root = std::make_shared<Schema>();
                    root->format = "+s";
                    root->layout.kind = LayoutKind::Struct;
                    root->metadata = source.schema->metadata;
                    std::vector<ChunkedPtr> out_cols;
                    out_cols.reserve(static_cast<size_t>(num_outputs));
                    for (int64_t o = 0; o < num_outputs; ++o) {
                        const size_t s = out_to_slot[static_cast<size_t>(o)];
                        auto col = rename_chunked(context, one_chunks[s]->view(), nullptr, output_names[o]);
                        root->children.push_back(chunked_data(col.get(), context).schema);
                        out_cols.push_back(std::move(col));
                    }
                    auto tbl = make_table(context, std::move(root), std::move(out_cols),
                                          static_cast<int64_t>(fres.rows), {});
                    gpu_scope.complete();
                    *out = tbl.release();
                    return;
                }

                // Multi-stage spilled body (or non-primitive passthrough): decline S3 fusion
                // cleanly (never evaluate body pre-stages on filtered-out rows).
                *out = run_unfused_filter_project(context, table, nodes, num_nodes, predicate_node,
                                                  null_selection, output_nodes, output_names, num_outputs,
                                                  options, execution);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        *out = run_unfused_filter_project(context, table, nodes, num_nodes, predicate_node,
                                          null_selection, output_nodes, output_names, num_outputs,
                                          options, MA_EXECUTION_CPU);
    });
}

extern "C" ma_status ma_table_filter_aggregate(ma_context* context, const ma_table* table,
                                               const ma_expr_node* nodes, int64_t num_nodes,
                                               int64_t predicate_node,
                                               const int64_t* key_nodes, const char* const* key_names,
                                               int64_t num_keys,
                                               const ma_agg_spec* aggs, const char* const* agg_names,
                                               int64_t num_aggs,
                                               const ma_project_options* expr_options,
                                               const ma_group_aggregate_options* agg_options,
                                               ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "filter_aggregate output pointer is null");
        check_execution(execution);
        const auto source = table_data(table, context);
        if (num_nodes < 0 || num_keys < 0 || num_aggs < 0)
            throw Error(MA_EINVAL, "negative filter_aggregate count");
        if (num_nodes > 0 && !nodes)
            throw Error(MA_EINVAL, "missing filter_aggregate expression nodes");
        if (num_keys > 0 && (!key_nodes || !key_names))
            throw Error(MA_EINVAL, "missing filter_aggregate keys or key names");

        const auto& eopts = checked_options(expr_options, MA_ARROW_ABI_VERSION);
        if (eopts.overflow_mode > MA_OVERFLOW_WRAP)
            throw Error(MA_ENOTSUP, "unknown projection overflow mode");
        const auto aopts = validate_group_agg_options(agg_options);

        auto plans = validate_dag(source, nodes, num_nodes, eopts);
        std::optional<size_t> pred_opt;
        if (predicate_node != -1) {
            if (predicate_node < 0 || predicate_node >= num_nodes)
                throw Error(MA_EINVAL, "filter_aggregate predicate node index is out of range");
            if (plans[static_cast<size_t>(predicate_node)].ptype != MA_PTYPE_BOOL)
                throw Error(MA_EINVAL, "filter_aggregate predicate must produce a Boolean result");
            pred_opt = static_cast<size_t>(predicate_node);
            plans[*pred_opt].needed = true;
        }

        std::set<std::string> seen_names;
        for (int64_t k = 0; k < num_keys; ++k) {
            if (!key_names[k]) throw Error(MA_EINVAL, "filter_aggregate key name is null");
            if (!seen_names.insert(key_names[k]).second)
                throw Error(MA_EINVAL, "duplicate output column name");
            if (key_nodes[k] < 0 || key_nodes[k] >= num_nodes)
                throw Error(MA_EINVAL, "filter_aggregate key node index is out of range");
            plans[static_cast<size_t>(key_nodes[k])].needed = true;
        }
        auto checked_aggs = validate_expr_aggs(plans, aggs, agg_names, num_aggs, seen_names);
        for (const auto& sp : checked_aggs) {
            if (sp.column >= 0) plans[static_cast<size_t>(sp.column)].needed = true;
            if (sp.aux_column >= 0) plans[static_cast<size_t>(sp.aux_column)].needed = true;
        }
        propagate_needed(plans);

        if (aopts.max_cardinality > 0) {
            if (num_keys != 1)
                throw Error(MA_EINVAL, "max_cardinality requires a single integer group key");
            const auto& kpl = plans[static_cast<size_t>(key_nodes[0])];
            if (kpl.ptype == UINT32_MAX || !is_int(kpl.ptype))
                throw Error(MA_EINVAL, "max_cardinality requires a single non-dictionary integer group key");
        }

        const auto rows = static_cast<uint64_t>(source.rows);
        policy::Workload workload;
        workload.kind = policy::OpKind::GroupReduce;
        workload.rows = rows;
        workload.complexity = count_needed_expr_complexity(plans, static_cast<uint64_t>(num_aggs + num_keys + 1));
        inspect_needed_expr_columns(source, plans, workload);
        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && has_f64_math(plans)) on_gpu = false;
        // For global agg in AUTO mode, keep small tables on CPU and enable resident GPU for >= 1M rows.
        if (execution == MA_EXECUTION_AUTO && num_keys == 0 && rows < (1ULL << 20)) on_gpu = false;

        if (on_gpu) {
            try {
                check_gpu_dag(context, source, rows, plans);
                const bool is_global = (num_keys == 0);
                const bool is_grouped_1k = (num_keys == 1) && (rows < UINT32_MAX);
                const bool skip_nan = (aopts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC);
                const bool wrap_sum = (aopts.overflow_mode == MA_OVERFLOW_WRAP);

                bool can_fuse = (is_global || is_grouped_1k) &&
                                static_cast<uint64_t>(num_aggs) <= MA_SINK_MAX_AGGS;
                if (can_fuse && is_grouped_1k) {
                    const uint32_t kpt = plans[static_cast<size_t>(key_nodes[0])].ptype;
                    if (!is_star_region_ptype(kpt)) can_fuse = false;
                }
                std::vector<uint32_t> sink_ops(checked_aggs.size(), 0);
                std::vector<uint8_t> wrap_flags(checked_aggs.size(), 0);
                std::vector<std::optional<size_t>> agg_node_opts(checked_aggs.size());
                if (can_fuse) {
                    for (size_t i = 0; i < checked_aggs.size(); ++i) {
                        const auto& sp = checked_aggs[i];
                        const uint32_t ipt = (sp.column >= 0) ? plans[static_cast<size_t>(sp.column)].ptype : 0u;
                        if (!classify_sink_agg(sp, ipt, rows, is_global, wrap_sum, sink_ops[i], wrap_flags[i])) {
                            can_fuse = false;
                            break;
                        }
                        if (sp.column >= 0) agg_node_opts[i] = static_cast<size_t>(sp.column);
                    }
                }

                if (can_fuse) {
                    std::vector<const ChunkedView*> col_ptrs(source.columns.size());
                    for (size_t i = 0; i < source.columns.size(); ++i) col_ptrs[i] = &source.columns[i];
                    const std::optional<size_t> key_opt =
                        is_grouped_1k ? std::optional<size_t>(static_cast<size_t>(key_nodes[0])) : std::nullopt;
                    if (auto comp = try_compile_split_phase(col_ptrs, col_ptrs.size(), plans,
                                                            pred_opt, key_opt, agg_node_opts, false)) {
                        std::vector<gpu::ExprAggPlanSpec> agg_specs;
                        agg_specs.reserve(checked_aggs.size());
                        for (size_t i = 0; i < checked_aggs.size(); ++i) {
                            const auto& sp = checked_aggs[i];
                            const Schema* csc = (sp.column >= 0) ? plans[static_cast<size_t>(sp.column)].schema.get()
                                                                 : nullptr;
                            const uint32_t ipt = (sp.column >= 0) ? plans[static_cast<size_t>(sp.column)].ptype : 0u;
                            agg_specs.push_back({sp.op, sink_ops[i], comp->agg_regs[i], ipt,
                                                 make_sink_agg_schema(sp.op, csc, agg_names[i]),
                                                 skip_nan, wrap_flags[i] != 0});
                        }

                        GpuOperationScope gpu_scope(context, true);
                        std::optional<gpu::AggSinkResult> gres;
                        if (is_global) {
                            gpu::GlobalAggSinkPlan gp;
                            gp.has_pred = pred_opt.has_value();
                            gp.pred_num_insts = comp->pred_num_insts;
                            gp.pred_reg = comp->pred_reg;
                            gp.overflow_mode = eopts.overflow_mode;
                            gp.agg_overflow_mode = aopts.overflow_mode;
                            gp.pred_can_error = comp->pred_can_error;
                            gp.body_can_error = comp->body_can_error;
                            gp.inputs = std::move(comp->inputs);
                            gp.insts = std::move(comp->insts);
                            gp.aggs = std::move(agg_specs);
                            gres = gpu::expr_global_agg(context, rows, gp);
                        } else {
                            const auto kn = static_cast<size_t>(key_nodes[0]);
                            std::shared_ptr<Schema> ksc;
                            if (plans[kn].spec.op == MA_EXPR_COLUMN) {
                                ksc = std::make_shared<Schema>(*plans[kn].schema);
                                ksc->name = key_names[0];
                            } else {
                                ksc = schema_for_ptype(plans[kn].ptype, plans[kn].can_be_null, key_names[0]);
                            }
                            gpu::GroupAggSinkPlan gp;
                            gp.has_pred = pred_opt.has_value();
                            gp.pred_num_insts = comp->pred_num_insts;
                            gp.key_num_insts = comp->key_num_insts;
                            gp.pred_reg = comp->pred_reg;
                            gp.key_reg = comp->key_reg;
                            gp.key_ptype = plans[kn].ptype;
                            gp.key_schema = std::move(ksc);
                            gp.overflow_mode = eopts.overflow_mode;
                            gp.agg_overflow_mode = aopts.overflow_mode;
                            gp.pred_can_error = comp->pred_can_error;
                            gp.body_can_error = comp->body_can_error;
                            gp.sorted_order = (aopts.order == MA_FACTORIZE_SORTED);
                            gp.drop_null_keys = (aopts.flags & MA_GROUP_DROP_NULL_KEYS) != 0u;
                            gp.body_self_contained = comp->body_self_contained;
                            gp.max_cardinality = aopts.max_cardinality;
                            gp.inputs = std::move(comp->inputs);
                            gp.insts = std::move(comp->insts);
                            gp.aggs = std::move(agg_specs);
                            gres = gpu::expr_group_agg(context, rows, gp);
                        }
                        if (gres) {
                            auto tbl = assemble_agg_sink_table(context, source.schema, std::move(*gres));
                            gpu_scope.complete();
                            *out = tbl.release();
                            return;
                        }
                    }
                }

                // Fall back to unfused GPU pipeline (or CPU under AUTO).
                *out = run_unfused_filter_aggregate(context, table, nodes, num_nodes, predicate_node,
                                                    key_nodes, key_names, num_keys, checked_aggs, agg_names,
                                                    num_aggs, expr_options, agg_options, execution);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        *out = run_unfused_filter_aggregate(context, table, nodes, num_nodes, predicate_node,
                                            key_nodes, key_names, num_keys, checked_aggs, agg_names,
                                            num_aggs, expr_options, agg_options, MA_EXECUTION_CPU);
    });
}

extern "C" ma_status ma_table_star_expr_aggregate(ma_context* context, const ma_table* fact, const ma_table* dim,
                                                  int64_t fact_key_column, int64_t dim_key_column,
                                                  int64_t dim_region_column, const char* region_name,
                                                  const ma_expr_node* nodes, int64_t num_nodes,
                                                  int64_t predicate_node,
                                                  const ma_agg_spec* aggs, const char* const* agg_names,
                                                  int64_t num_aggs,
                                                  const ma_join_options* join_options,
                                                  const ma_project_options* expr_options,
                                                  const ma_group_aggregate_options* agg_options,
                                                  ma_execution execution, ma_table** out) {
    return api(context, [&] {
        if (!out) throw Error(MA_EINVAL, "star_expr_aggregate output pointer is null");
        check_execution(execution);
        const auto fact_view = table_data(fact, context);
        const auto dim_view = table_data(dim, context);
        const auto F = static_cast<int64_t>(fact_view.columns.size());
        const auto D = static_cast<int64_t>(dim_view.columns.size());
        if (fact_key_column < 0 || fact_key_column >= F)
            throw Error(MA_EINVAL, "fact_key_column is out of range");
        if (dim_key_column < 0 || dim_key_column >= D)
            throw Error(MA_EINVAL, "dim_key_column is out of range");
        if (dim_region_column < 0 || dim_region_column >= D)
            throw Error(MA_EINVAL, "dim_region_column is out of range");
        if (!region_name) throw Error(MA_EINVAL, "region_name is null");
        if (num_nodes < 0 || num_aggs < 0)
            throw Error(MA_EINVAL, "negative star_expr_aggregate count");
        if (num_nodes > 0 && !nodes)
            throw Error(MA_EINVAL, "missing star_expr_aggregate expression nodes");

        const auto& jopts = checked_options(join_options, MA_ARROW_ABI_VERSION);
        if (jopts.kind > MA_JOIN_ANTI) throw Error(MA_ENOTSUP, "unknown join kind");
        if (jopts.kind != MA_JOIN_INNER && jopts.kind != MA_JOIN_LEFT)
            throw Error(MA_ENOTSUP, "star_expr_aggregate supports only INNER and LEFT joins");
        if (jopts.null_keys > MA_NULL_KEYS_NEVER) throw Error(MA_ENOTSUP, "unknown join null_keys mode");
        if (jopts.uniqueness > MA_JOIN_BUILD_UNIQUE) throw Error(MA_ENOTSUP, "unknown join uniqueness mode");
        if (jopts.uniqueness != MA_JOIN_BUILD_UNIQUE)
            throw Error(MA_ENOTSUP, "star_expr_aggregate requires MA_JOIN_BUILD_UNIQUE");
        if (jopts.flags != 0u) throw Error(MA_ENOTSUP, "unsupported join flags for star_expr_aggregate");

        const auto& eopts = checked_options(expr_options, MA_ARROW_ABI_VERSION);
        if (eopts.overflow_mode > MA_OVERFLOW_WRAP)
            throw Error(MA_ENOTSUP, "unknown projection overflow mode");
        const auto aopts = validate_group_agg_options(agg_options);

        // Validate DAG over virtual combined table [fact cols 0..F-1, dim cols F..F+D-1].
        TableView combined_view;
        combined_view.rows = fact_view.rows;
        combined_view.schema = fact_view.schema;
        combined_view.columns.reserve(static_cast<size_t>(F + D));
        for (const auto& c : fact_view.columns) combined_view.columns.push_back(c);
        for (const auto& c : dim_view.columns) {
            ChunkedView dc = c;
            if (jopts.kind == MA_JOIN_LEFT && !nullable(*dc.schema)) {
                auto nsc = std::make_shared<Schema>(*dc.schema);
                nsc->flags |= ARROW_FLAG_NULLABLE;
                dc.schema = std::move(nsc);
            }
            combined_view.columns.push_back(std::move(dc));
        }

        auto plans = validate_dag(combined_view, nodes, num_nodes, eopts);
        std::optional<size_t> pred_opt;
        if (predicate_node != -1) {
            if (predicate_node < 0 || predicate_node >= num_nodes)
                throw Error(MA_EINVAL, "star_expr_aggregate predicate node index is out of range");
            if (plans[static_cast<size_t>(predicate_node)].ptype != MA_PTYPE_BOOL)
                throw Error(MA_EINVAL, "star_expr_aggregate predicate must produce a Boolean result");
            pred_opt = static_cast<size_t>(predicate_node);
            // Enforce fact-only column refs inside predicate subgraph.
            const std::vector<int32_t> no_mat(plans.size(), -1);
            for (size_t idx : collect_subgraph(plans, no_mat, {{*pred_opt, 0, nullptr, true}})) {
                if (plans[idx].spec.op == MA_EXPR_COLUMN && plans[idx].spec.lhs >= F)
                    throw Error(MA_EINVAL, "star_expr_aggregate predicate cannot reference dimension columns");
            }
            plans[*pred_opt].needed = true;
        }

        std::set<std::string> seen_names;
        seen_names.insert(region_name);
        auto checked_aggs = validate_expr_aggs(plans, aggs, agg_names, num_aggs, seen_names);
        for (const auto& sp : checked_aggs) {
            if (sp.column >= 0) plans[static_cast<size_t>(sp.column)].needed = true;
            if (sp.aux_column >= 0) plans[static_cast<size_t>(sp.aux_column)].needed = true;
        }
        propagate_needed(plans);

        const auto reg_pt_opt = ptype_of(*dim_view.columns[static_cast<size_t>(dim_region_column)].schema);
        if (aopts.max_cardinality > 0 && (!reg_pt_opt || !is_int(*reg_pt_opt)))
            throw Error(MA_EINVAL, "max_cardinality requires a non-dictionary integer region column");

        const auto fact_rows = static_cast<uint64_t>(fact_view.rows);
        const auto dim_rows = static_cast<uint64_t>(dim_view.rows);

        policy::Workload workload;
        workload.kind = policy::OpKind::Join;
        workload.rows = fact_rows;
        workload.complexity = count_needed_expr_complexity(plans, static_cast<uint64_t>(num_aggs + 2));
        policy::inspect_chunked(fact_view.columns[static_cast<size_t>(fact_key_column)], workload);
        policy::inspect_chunked(dim_view.columns[static_cast<size_t>(dim_key_column)], workload);
        policy::inspect_chunked(dim_view.columns[static_cast<size_t>(dim_region_column)], workload);
        inspect_needed_expr_columns(combined_view, plans, workload);
        bool on_gpu = policy::resolve_execution(context, execution, workload);
        if (execution == MA_EXECUTION_AUTO && has_f64_math(plans)) on_gpu = false;

        if (on_gpu) {
            try {
                const auto fk_pt = ptype_of(*fact_view.columns[static_cast<size_t>(fact_key_column)].schema);
                const auto dk_pt = ptype_of(*dim_view.columns[static_cast<size_t>(dim_key_column)].schema);
                const bool same_key_type = fk_pt && dk_pt && (*fk_pt == *dk_pt) && is_star_join_key_ptype(*fk_pt);
                const bool ok_region = reg_pt_opt && is_star_region_ptype(*reg_pt_opt);
                const bool skip_nan = (aopts.float_equivalence == MA_FLOAT_EQUIVALENCE_NUMERIC);
                const bool wrap_sum = (aopts.overflow_mode == MA_OVERFLOW_WRAP);

                bool can_fuse = (fact_rows < UINT32_MAX) && (dim_rows < UINT32_MAX) &&
                                same_key_type && ok_region && jopts.max_output_rows == 0 &&
                                static_cast<uint64_t>(num_aggs) <= MA_SINK_MAX_AGGS;
                std::vector<uint32_t> sink_ops(checked_aggs.size(), 0);
                std::vector<uint8_t> wrap_flags(checked_aggs.size(), 0);
                std::vector<std::optional<size_t>> agg_node_opts(checked_aggs.size());
                if (can_fuse) {
                    for (size_t i = 0; i < checked_aggs.size(); ++i) {
                        const auto& sp = checked_aggs[i];
                        const uint32_t ipt = (sp.column >= 0) ? plans[static_cast<size_t>(sp.column)].ptype : 0u;
                        if (!classify_sink_agg(sp, ipt, fact_rows, false, wrap_sum, sink_ops[i], wrap_flags[i])) {
                            can_fuse = false;
                            break;
                        }
                        if (sp.column >= 0) agg_node_opts[i] = static_cast<size_t>(sp.column);
                    }
                }

                if (can_fuse) {
                    check_gpu_dag(context, combined_view, std::max(fact_rows, dim_rows), plans);
                    gpu::check_project_input(context, fact_view.columns[static_cast<size_t>(fact_key_column)], *fk_pt);
                    gpu::check_project_input(context, dim_view.columns[static_cast<size_t>(dim_key_column)], *dk_pt);
                    gpu::check_project_input(context, dim_view.columns[static_cast<size_t>(dim_region_column)],
                                             *reg_pt_opt);

                    std::vector<const ChunkedView*> col_ptrs;
                    col_ptrs.reserve(static_cast<size_t>(F + D));
                    for (const auto& c : fact_view.columns) col_ptrs.push_back(&c);
                    for (const auto& c : dim_view.columns) col_ptrs.push_back(&c);

                    if (auto comp = try_compile_split_phase(col_ptrs, static_cast<size_t>(F), plans,
                                                            pred_opt, std::nullopt, agg_node_opts, false)) {
                        auto r_sc = std::make_shared<Schema>(
                            *dim_view.columns[static_cast<size_t>(dim_region_column)].schema);
                        r_sc->name = region_name;
                        if (jopts.kind == MA_JOIN_LEFT) r_sc->flags |= ARROW_FLAG_NULLABLE;

                        gpu::StarExprAggSinkPlan sp_plan;
                        sp_plan.fact_key = &fact_view.columns[static_cast<size_t>(fact_key_column)];
                        sp_plan.dim_key = &dim_view.columns[static_cast<size_t>(dim_key_column)];
                        sp_plan.dim_region = &dim_view.columns[static_cast<size_t>(dim_region_column)];
                        sp_plan.fact_key_ptype = *fk_pt;
                        sp_plan.dim_key_ptype = *dk_pt;
                        sp_plan.region_ptype = *reg_pt_opt;
                        sp_plan.region_out_schema = std::move(r_sc);
                        sp_plan.join_kind = jopts.kind;
                        sp_plan.match_nulls = (jopts.null_keys == MA_NULL_KEYS_MATCH);
                        sp_plan.has_pred = pred_opt.has_value();
                        sp_plan.pred_num_insts = comp->pred_num_insts;
                        sp_plan.pred_reg = comp->pred_reg;
                        sp_plan.overflow_mode = eopts.overflow_mode;
                        sp_plan.agg_overflow_mode = aopts.overflow_mode;
                        sp_plan.pred_can_error = comp->pred_can_error;
                        sp_plan.body_can_error = comp->body_can_error;
                        sp_plan.sorted_order = (aopts.order == MA_FACTORIZE_SORTED);
                        sp_plan.drop_null_keys = (aopts.flags & MA_GROUP_DROP_NULL_KEYS) != 0u;
                        sp_plan.uses_dim_payload = comp->uses_dim_payload;
                        sp_plan.max_cardinality = aopts.max_cardinality;
                        sp_plan.inputs = std::move(comp->inputs);
                        sp_plan.insts = std::move(comp->insts);
                        sp_plan.aggs.reserve(checked_aggs.size());
                        for (size_t i = 0; i < checked_aggs.size(); ++i) {
                            const auto& sp = checked_aggs[i];
                            const Schema* csc = (sp.column >= 0) ? plans[static_cast<size_t>(sp.column)].schema.get()
                                                                 : nullptr;
                            const uint32_t ipt = (sp.column >= 0) ? plans[static_cast<size_t>(sp.column)].ptype : 0u;
                            sp_plan.aggs.push_back({sp.op, sink_ops[i], comp->agg_regs[i], ipt,
                                                    make_sink_agg_schema(sp.op, csc, agg_names[i]),
                                                    skip_nan, wrap_flags[i] != 0});
                        }

                        GpuOperationScope gpu_scope(context, true);
                        try {
                            if (auto sres = gpu::star_expr_agg(context, fact_rows, dim_rows, sp_plan)) {
                                auto tbl = assemble_agg_sink_table(context, fact_view.schema, std::move(*sres));
                                gpu_scope.complete();
                                *out = tbl.release();
                                return;
                            }
                        } catch (const Error& err) {
                            // If duplicate dim key fired while a checked fact predicate could error,
                            // check predicate first so pred errors strictly precede join uniqueness error.
                            if (err.status == MA_ENOTSUP && pred_opt && comp->pred_can_error &&
                                eopts.overflow_mode == MA_OVERFLOW_CHECKED) {
                                const auto fplan = compile_filter_plan(fact_view, plans, *pred_opt,
                                                                       eopts.overflow_mode);
                                (void)gpu::count_expr(context, fact_rows, fplan);
                            }
                            throw;
                        }
                    }
                }

                *out = run_unfused_star_expr_aggregate(context, fact, dim, fact_view, dim_view,
                                                       fact_key_column, dim_key_column, dim_region_column,
                                                       region_name, nodes, num_nodes, predicate_node, plans,
                                                       checked_aggs, agg_names, num_aggs, jopts, eopts, aopts,
                                                       execution);
                return;
            } catch (const Error& err) {
                if (!policy::should_fallback_to_cpu(execution, err)) throw;
            }
        }

        *out = run_unfused_star_expr_aggregate(context, fact, dim, fact_view, dim_view,
                                               fact_key_column, dim_key_column, dim_region_column,
                                               region_name, nodes, num_nodes, predicate_node, plans,
                                               checked_aggs, agg_names, num_aggs, jopts, eopts, aopts,
                                               MA_EXECUTION_CPU);
    });
}
