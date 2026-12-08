#pragma STDC FP_CONTRACT OFF
// Focused Wave 3B S3-f32 + scalar cast constant fold + Wave 3C S3 4 fused
// bytecode sink tests (bit-exact CPU vs GPU differential + error/overflow
// precedence + EMIT_NULL non-strict semantics + 8B MIN/MAX CAS re-eval).
#include "ma_arrow.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

struct Ctx {
    ma_context* h = nullptr;
    explicit Ctx(uint32_t kind, uint64_t limit = 512ull << 20, bool poison = true) {
        ma_context_options o{};
        o.struct_size = sizeof(o);
        o.abi_version = MA_RUNTIME_ABI_VERSION;
        o.storage_kind = kind;
        o.flags = poison ? MA_CONTEXT_POISON_UNWRITTEN : 0u;
        o.memory_limit_bytes = limit;
        CHECK(ma_context_create(&o, &h) == MA_OK);
    }
    ~Ctx() {
        if (h) {
            ma_memory_info mi{};
            mi.struct_size = sizeof(mi);
            mi.abi_version = MA_RUNTIME_ABI_VERSION;
            CHECK(ma_context_memory_info(h, &mi) == MA_OK);
            CHECK(mi.owned_bytes == 0 && mi.borrowed_bytes == 0 && mi.reserved_bytes == 0 && mi.allocation_count == 0);
            ma_context_release(h);
        }
    }
};

struct Tbl {
    ma_table* h = nullptr;
    Tbl() = default;
    explicit Tbl(ma_table* p) : h(p) {}
    ~Tbl() { if (h) ma_table_release(h); }
    Tbl(const Tbl&) = delete;
    Tbl& operator=(const Tbl&) = delete;
    Tbl(Tbl&& o) noexcept : h(o.h) { o.h = nullptr; }
    Tbl& operator=(Tbl&& o) noexcept { if (this != &o) { if (h) ma_table_release(h); h = o.h; o.h = nullptr; } return *this; }
};

struct ColSpec {
    std::string name;
    std::string fmt;
    bool nullable = true;
    int64_t len = 0;
    std::vector<uint8_t> values;
    std::vector<uint8_t> validity; // empty if all-valid & no bitmap
    int64_t null_count = 0;
};

template <typename T>
ColSpec make_col(std::string name, std::string fmt, const std::vector<T>& vals,
                 const std::vector<bool>& valid = {}, bool nullable = true) {
    ColSpec c;
    c.name = std::move(name);
    c.fmt = std::move(fmt);
    c.nullable = nullable;
    c.len = static_cast<int64_t>(vals.size());
    c.values.resize(vals.size() * sizeof(T));
    if (!vals.empty()) std::memcpy(c.values.data(), vals.data(), c.values.size());
    if (!valid.empty()) {
        CHECK(valid.size() == vals.size());
        c.validity.assign((vals.size() + 7) / 8, 0);
        for (size_t i = 0; i < valid.size(); ++i) {
            if (valid[i]) c.validity[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
            else ++c.null_count;
        }
    }
    return c;
}

ColSpec make_bool_col(std::string name, const std::vector<bool>& vals,
                      const std::vector<bool>& valid = {}, bool nullable = true) {
    ColSpec c;
    c.name = std::move(name);
    c.fmt = "b";
    c.nullable = nullable;
    c.len = static_cast<int64_t>(vals.size());
    c.values.assign((vals.size() + 7) / 8, 0);
    for (size_t i = 0; i < vals.size(); ++i) {
        if (vals[i]) c.values[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
    }
    if (!valid.empty()) {
        CHECK(valid.size() == vals.size());
        c.validity.assign((vals.size() + 7) / 8, 0);
        for (size_t i = 0; i < valid.size(); ++i) {
            if (valid[i]) c.validity[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
            else ++c.null_count;
        }
    }
    return c;
}

ma_column* import_col_slice(ma_context* ctx, const ColSpec& c) {
    ArrowSchema sc{};
    sc.format = c.fmt.c_str();
    sc.name = c.name.c_str();
    sc.flags = c.nullable ? ARROW_FLAG_NULLABLE : 0;
    sc.release = [](ArrowSchema* s) { s->release = nullptr; };

    const void* bufs[2] = {
        c.validity.empty() ? nullptr : c.validity.data(),
        c.values.empty() ? nullptr : c.values.data(),
    };
    ArrowArray arr{};
    arr.length = c.len;
    arr.null_count = c.null_count;
    arr.n_buffers = 2;
    arr.buffers = bufs;
    arr.release = [](ArrowArray* a) { a->release = nullptr; };

    ma_column* out = nullptr;
    CHECK(ma_column_import(ctx, &arr, &sc, nullptr, &out) == MA_OK);
    return out;
}

Tbl build_table(ma_context* ctx, const std::vector<ColSpec>& cols, int64_t rows = -1) {
    if (rows < 0) rows = cols.empty() ? 0 : cols[0].len;
    std::vector<ma_chunked_column*> cks;
    std::vector<ArrowSchema> fields(cols.size());
    std::vector<ArrowSchema*> fptrs(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        ma_column* mc = import_col_slice(ctx, cols[i]);
        CHECK(ma_column_export_schema(mc, &fields[i]) == MA_OK);
        ma_chunked_column* ck = nullptr;
        CHECK(ma_chunked_create(ctx, &fields[i], &mc, 1, &ck) == MA_OK);
        ma_column_release(mc);
        cks.push_back(ck);
        fptrs[i] = &fields[i];
    }
    ArrowSchema root{};
    root.format = "+s";
    root.n_children = static_cast<int64_t>(cols.size());
    root.children = fptrs.empty() ? nullptr : fptrs.data();
    root.release = [](ArrowSchema* s) { s->release = nullptr; };
    ma_table* tbl = nullptr;
    CHECK(ma_table_create(ctx, &root, cks.empty() ? nullptr : cks.data(),
                          static_cast<int64_t>(cols.size()), rows, &tbl) == MA_OK);
    for (auto* ck : cks) ma_chunked_release(ck);
    for (auto& f : fields) if (f.release) f.release(&f);
    return Tbl(tbl);
}

// Export table to flat raw buffers per column for exact bit-for-bit comparison.
struct ExportedCol {
    std::string name;
    std::string fmt;
    int64_t flags = 0;
    int64_t len = 0;
    int64_t null_count = 0;
    std::vector<uint8_t> valid_bits; // 1 byte per row: 0 or 1
    std::vector<uint64_t> raw_vals;  // bit pattern per row (0 when null)
};

std::vector<ExportedCol> export_table(ma_table* tbl) {
    ArrowArrayStream stream{};
    CHECK(ma_table_export_stream(tbl, &stream) == MA_OK);
    ArrowSchema root{};
    CHECK(stream.get_schema(&stream, &root) == 0);
    std::vector<ExportedCol> res(static_cast<size_t>(root.n_children));
    for (int64_t c = 0; c < root.n_children; ++c) {
        res[static_cast<size_t>(c)].name = root.children[c]->name ? root.children[c]->name : "";
        res[static_cast<size_t>(c)].fmt = root.children[c]->format ? root.children[c]->format : "";
        res[static_cast<size_t>(c)].flags = root.children[c]->flags;
    }
    while (true) {
        ArrowArray batch{};
        CHECK(stream.get_next(&stream, &batch) == 0);
        if (!batch.release) break;
        for (int64_t c = 0; c < root.n_children; ++c) {
            auto& ec = res[static_cast<size_t>(c)];
            const ArrowArray* ch = batch.children[c];
            const auto* vb = reinterpret_cast<const uint8_t*>(ch->buffers[0]);
            const auto* db = reinterpret_cast<const uint8_t*>(ch->buffers[1]);
            for (int64_t r = 0; r < ch->length; ++r) {
                const uint64_t idx = static_cast<uint64_t>(ch->offset + r);
                const bool ok = !vb || (((vb[idx >> 3] >> (idx & 7)) & 1u) != 0u);
                ec.valid_bits.push_back(ok ? 1 : 0);
                if (!ok) {
                    ec.raw_vals.push_back(0);
                    ++ec.null_count;
                    continue;
                }
                uint64_t v = 0;
                if (ec.fmt == "b") v = (db[idx >> 3] >> (idx & 7)) & 1u;
                else if (ec.fmt == "c" || ec.fmt == "C") v = db[idx];
                else if (ec.fmt == "s" || ec.fmt == "S") std::memcpy(&v, db + idx * 2, 2);
                else if (ec.fmt == "i" || ec.fmt == "I" || ec.fmt == "f") std::memcpy(&v, db + idx * 4, 4);
                else std::memcpy(&v, db + idx * 8, 8);
                ec.raw_vals.push_back(v);
            }
            ec.len += ch->length;
        }
        batch.release(&batch);
    }
    if (root.release) root.release(&root);
    if (stream.release) stream.release(&stream);
    return res;
}

void assert_tables_bit_equal(ma_table* a, ma_table* b, const char* label) {
    const auto ea = export_table(a);
    const auto eb = export_table(b);
    if (ea.size() != eb.size()) {
        std::fprintf(stderr, "FAIL [%s]: ncols %zu vs %zu\n", label, ea.size(), eb.size());
        std::abort();
    }
    for (size_t c = 0; c < ea.size(); ++c) {
        if (ea[c].name != eb[c].name || ea[c].fmt != eb[c].fmt || ea[c].flags != eb[c].flags ||
            ea[c].len != eb[c].len || ea[c].null_count != eb[c].null_count) {
            std::fprintf(stderr,
                         "FAIL [%s] col %zu metadata mismatch: (%s,%s,f=%lld,n=%lld,nc=%lld) vs (%s,%s,f=%lld,n=%lld,nc=%lld)\n",
                         label, c, ea[c].name.c_str(), ea[c].fmt.c_str(), (long long)ea[c].flags,
                         (long long)ea[c].len, (long long)ea[c].null_count,
                         eb[c].name.c_str(), eb[c].fmt.c_str(), (long long)eb[c].flags,
                         (long long)eb[c].len, (long long)eb[c].null_count);
            std::abort();
        }
        for (int64_t r = 0; r < ea[c].len; ++r) {
            const auto i = static_cast<size_t>(r);
            if (ea[c].valid_bits[i] != eb[c].valid_bits[i] || ea[c].raw_vals[i] != eb[c].raw_vals[i]) {
                std::fprintf(stderr,
                             "FAIL [%s] col %zu (%s) row %lld: (v=%u, 0x%016llx) vs (v=%u, 0x%016llx)\n",
                             label, c, ea[c].name.c_str(), (long long)r,
                             ea[c].valid_bits[i], (unsigned long long)ea[c].raw_vals[i],
                             eb[c].valid_bits[i], (unsigned long long)eb[c].raw_vals[i]);
                std::abort();
            }
        }
    }
}

ma_expr_node nd(uint32_t op, int64_t lhs = -1, int64_t rhs = -1, uint64_t sbits = 0) {
    return ma_expr_node{sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, op, 0, lhs, rhs, sbits, {0, 0}};
}
ma_expr_node nd_i64(int64_t v) { return nd(MA_EXPR_SCALAR_INT64, -1, -1, std::bit_cast<uint64_t>(v)); }
ma_expr_node nd_f64(double v) { return nd(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(v)); }
ma_expr_node nd_bool(bool v) { return nd(MA_EXPR_SCALAR_BOOL, -1, -1, v ? 1u : 0u); }

ma_project_options popts(uint32_t ovf = MA_OVERFLOW_CHECKED) {
    return ma_project_options{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, ovf, 0, {0, 0}};
}
ma_group_aggregate_options aopts(uint32_t ord = MA_FACTORIZE_FIRST, uint32_t ovf = MA_OVERFLOW_CHECKED,
                                 uint32_t feq = MA_FLOAT_EQUIVALENCE_NUMERIC, uint32_t flags = 0,
                                 uint64_t max_card = 0) {
    return ma_group_aggregate_options{sizeof(ma_group_aggregate_options), MA_ARROW_ABI_VERSION,
                                      ord, ovf, feq, flags, max_card, {0, 0}};
}
ma_join_options jopts(uint32_t kind = MA_JOIN_LEFT, uint32_t nkeys = MA_NULL_KEYS_NEVER) {
    return ma_join_options{sizeof(ma_join_options), MA_ARROW_ABI_VERSION, kind, nkeys,
                           MA_JOIN_BUILD_UNIQUE, 0, 0, {0, 0}};
}
ma_agg_spec aspec(uint32_t op, int64_t col = -1, int64_t aux = -1) {
    return ma_agg_spec{sizeof(ma_agg_spec), MA_ARROW_ABI_VERSION, op, 0, col, aux, {0, 0}};
}

// ---- Test 1: S3-f32 (ma_project_fused_f32_v4_r4/r8) + CAST constant fold ---
void test_s3_f32_and_cast_fold(ma_context* ctx) {
    // Exhaustive IEEE edge cases + FMA non-contraction + random normal values + odd tails.
    const std::vector<uint32_t> specials = {
        0x00000000u, 0x80000000u, // +0, -0
        0x00000001u, 0x80000001u, // min subnormal
        0x00000002u, 0x00000003u, // subnormal ties
        0x00400000u, 0x007fffffu, // max subnormal
        0x00800000u, 0x80800000u, // min normal
        0x3f800000u, 0xbf800000u, // +1, -1
        0x3f800001u, 0xbf800002u, // FMA non-contraction probe: 1 + 2^-23, -(1 + 2^-22)
        0x33800000u, 0x20000000u, // small powers of two (subnormal product boundary)
        0x1f800000u, 0x1fc00000u,
        0x7f7fffffu, 0xff7fffffu, // +-FLT_MAX
        0x7f800000u, 0xff800000u, // +-Inf
        0x7fc00000u, 0x7fc12345u, 0x7fa00001u, 0xffc0cafeu, // canonical & non-canonical NaNs
    };
    std::mt19937 rng(20261208u);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

    for (size_t n : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(31), size_t(1027)}) {
        std::vector<uint32_t> a(n), b(n), c(n);
        for (size_t i = 0; i < n; ++i) {
            if (i < specials.size() * specials.size() && n == 1027) {
                a[i] = specials[i % specials.size()];
                b[i] = specials[(i / specials.size()) % specials.size()];
                c[i] = specials[(i * 7 + 3) % specials.size()];
            } else {
                a[i] = std::bit_cast<uint32_t>(dist(rng));
                b[i] = std::bit_cast<uint32_t>(dist(rng));
                c[i] = std::bit_cast<uint32_t>(dist(rng));
            }
        }
        auto tbl = build_table(ctx, {make_col("a", "f", a), make_col("b", "f", b), make_col("c", "f", c)});
        const auto po = popts();

        // (a) 1-op scalar CAST_FLOAT32 fold -> hits ma_project_bin_f32_v4
        {
            const std::vector<ma_expr_node> nodes = {
                nd(MA_EXPR_COLUMN, 0),
                nd_f64(1.375),
                nd(MA_EXPR_CAST_FLOAT32, 1),
                nd(MA_EXPR_ADD, 0, 2),
            };
            const int64_t on = 3;
            const char* nm = "y";
            Tbl cpu_t, gpu_t;
            CHECK(ma_table_project(ctx, tbl.h, nodes.data(), 4, &on, &nm, 1, &po, MA_EXECUTION_CPU, &cpu_t.h) == MA_OK);
            CHECK(ma_table_project(ctx, tbl.h, nodes.data(), 4, &on, &nm, 1, &po, MA_EXECUTION_GPU, &gpu_t.h) == MA_OK);
            assert_tables_bit_equal(cpu_t.h, gpu_t.h, "s3_f32_scalar_fold_add");
        }
        // (b) Multi-op pure f32 DAG (r4, 4-op polynomial + scalar fold)
        {
            const std::vector<ma_expr_node> nodes = {
                nd(MA_EXPR_COLUMN, 0),
                nd(MA_EXPR_COLUMN, 1),
                nd(MA_EXPR_COLUMN, 2),
                nd_f64(2.5),
                nd(MA_EXPR_CAST_FLOAT32, 3),
                nd(MA_EXPR_MUL, 0, 1),
                nd(MA_EXPR_ADD, 5, 2),
                nd(MA_EXPR_SUB, 6, 4),
                nd(MA_EXPR_NEG, 7),
                nd(MA_EXPR_MUL, 8, 0),
            };
            const int64_t on = 9;
            const char* nm = "poly";
            Tbl cpu_t, gpu_t;
            CHECK(ma_table_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), &on, &nm, 1, &po, MA_EXECUTION_CPU, &cpu_t.h) == MA_OK);
            CHECK(ma_table_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), &on, &nm, 1, &po, MA_EXECUTION_GPU, &gpu_t.h) == MA_OK);
            assert_tables_bit_equal(cpu_t.h, gpu_t.h, "s3_f32_v4_r4_poly");
        }
        // (c) Multi-output pure f32 DAG with DIV (r8)
        {
            const std::vector<ma_expr_node> nodes = {
                nd(MA_EXPR_COLUMN, 0), // 0: a
                nd(MA_EXPR_COLUMN, 1), // 1: b
                nd(MA_EXPR_COLUMN, 2), // 2: c
                nd(MA_EXPR_ADD, 0, 1), // 3: a+b
                nd(MA_EXPR_SUB, 0, 1), // 4: a-b
                nd(MA_EXPR_MUL, 0, 2), // 5: a*c
                nd(MA_EXPR_DIV, 1, 2), // 6: b/c
                nd(MA_EXPR_ADD, 3, 5), // 7: (a+b)+(a*c)
                nd(MA_EXPR_SUB, 4, 6), // 8: (a-b)-(b/c)
                nd(MA_EXPR_MUL, 7, 8), // 9
            };
            const int64_t outs[] = {7, 8, 9, 6};
            const char* nms[] = {"o0", "o1", "o2", "o3"};
            Tbl cpu_t, gpu_t;
            CHECK(ma_table_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), outs, nms, 4, &po, MA_EXECUTION_CPU, &cpu_t.h) == MA_OK);
            CHECK(ma_table_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), outs, nms, 4, &po, MA_EXECUTION_GPU, &gpu_t.h) == MA_OK);
            assert_tables_bit_equal(cpu_t.h, gpu_t.h, "s3_f32_v4_r8_div_multi");
        }
    }

    // Explicit FMA non-contraction check: (1 + 2^-23) * (1 + 2^-23) - (1 + 2^-22) == 0x00000000
    {
        const std::vector<uint32_t> x(16, 0x3f800001u);
        const std::vector<uint32_t> y(16, 0x3f800002u);
        auto tbl = build_table(ctx, {make_col("x", "f", x), make_col("y", "f", y)});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1),
            nd(MA_EXPR_MUL, 0, 0), nd(MA_EXPR_SUB, 2, 1),
        };
        const int64_t on = 3;
        const char* nm = "z";
        const auto po = popts();
        Tbl gpu_t;
        CHECK(ma_table_project(ctx, tbl.h, nodes.data(), 4, &on, &nm, 1, &po, MA_EXECUTION_GPU, &gpu_t.h) == MA_OK);
        const auto ex = export_table(gpu_t.h);
        for (uint64_t b : ex[0].raw_vals) CHECK(b == 0u);
    }

    // Lossless vs lossy CAST_INT32(SCALAR_INT64) constant fold
    {
        const std::vector<int32_t> v = {1, -5, 100, INT32_MAX - 10, INT32_MIN + 10, 0, 7, 9};
        auto tbl = build_table(ctx, {make_col("v", "i", v)});
        const auto po_chk = popts(MA_OVERFLOW_CHECKED);
        const auto po_wrap = popts(MA_OVERFLOW_WRAP);
        // Lossless: v + int32(10)
        const std::vector<ma_expr_node> ok_nodes = {
            nd(MA_EXPR_COLUMN, 0), nd_i64(10), nd(MA_EXPR_CAST_INT32, 1), nd(MA_EXPR_ADD, 0, 2),
        };
        const int64_t on = 3;
        const char* nm = "r";
        Tbl ct, gt;
        CHECK(ma_table_project(ctx, tbl.h, ok_nodes.data(), 4, &on, &nm, 1, &po_chk, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_project(ctx, tbl.h, ok_nodes.data(), 4, &on, &nm, 1, &po_chk, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "cast_i32_lossless_fold");
        // Overflow in v + int32(11)
        const std::vector<ma_expr_node> ovf_nodes = {
            nd(MA_EXPR_COLUMN, 0), nd_i64(11), nd(MA_EXPR_CAST_INT32, 1), nd(MA_EXPR_ADD, 0, 2),
        };
        ma_table* tmp = nullptr;
        CHECK(ma_table_project(ctx, tbl.h, ovf_nodes.data(), 4, &on, &nm, 1, &po_chk, MA_EXECUTION_GPU, &tmp) == MA_EOVERFLOW);
        CHECK(tmp == nullptr);
        // Lossy scalar CAST_INT32(1LL << 40) MUST NOT fold -> MA_EOVERFLOW in checked mode!
        const std::vector<ma_expr_node> lossy_nodes = {
            nd(MA_EXPR_COLUMN, 0), nd_i64(int64_t{1} << 40), nd(MA_EXPR_CAST_INT32, 1), nd(MA_EXPR_ADD, 0, 2),
        };
        CHECK(ma_table_project(ctx, tbl.h, lossy_nodes.data(), 4, &on, &nm, 1, &po_chk, MA_EXECUTION_GPU, &tmp) == MA_EOVERFLOW);
        Tbl cw, gw;
        CHECK(ma_table_project(ctx, tbl.h, lossy_nodes.data(), 4, &on, &nm, 1, &po_wrap, MA_EXECUTION_CPU, &cw.h) == MA_OK);
        CHECK(ma_table_project(ctx, tbl.h, lossy_nodes.data(), 4, &on, &nm, 1, &po_wrap, MA_EXECUTION_GPU, &gw.h) == MA_OK);
        assert_tables_bit_equal(cw.h, gw.h, "cast_i32_lossy_wrap");
    }
    std::printf("  [PASS] test_s3_f32_and_cast_fold\n");
}

// ---- Test 2: Sink (a) ma_table_filter_project -------------------------------
void test_filter_project(ma_context* ctx) {
    const size_t n = 1000;
    std::vector<int64_t> a(n), b(n);
    std::vector<bool> va(n), vb(n), flag(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<int64_t>(i % 17) - 5;
        b[i] = (i % 5 == 0) ? 0 : static_cast<int64_t>((i % 9) + 1);
        va[i] = (i % 11 != 0);
        vb[i] = (i % 13 != 0);
        flag[i] = (i % 3 == 0);
    }
    auto tbl = build_table(ctx, {
        make_col("a", "l", a, va, true),
        make_col("b", "l", b, vb, true),
        make_bool_col("f", flag, {}, true),
    });
    const auto po = popts(MA_OVERFLOW_CHECKED);

    // (a) DROP: filtered-out rows have b == 0; body evaluates a / b -> MUST SUCCEED!
    {
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0),    // 0: a
            nd(MA_EXPR_COLUMN, 1),    // 1: b
            nd(MA_EXPR_COLUMN, 2),    // 2: f
            nd_i64(0),                // 3: 0
            nd(MA_EXPR_NE, 1, 3),     // 4: b != 0 (pred)
            nd(MA_EXPR_DIV, 0, 1),    // 5: a / b
            nd(MA_EXPR_IS_NULL, 0),   // 6: is_null(a)
            nd(MA_EXPR_NOT, 2),       // 7: !f
            nd(MA_EXPR_ADD, 0, 1),    // 8: a + b
        };
        const int64_t outs[] = {5, 6, 7, 8, 0};
        const char* nms[] = {"q", "na", "nf", "s", "a_copy"};
        Tbl ct, gt;
        CHECK(ma_table_filter_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), 4,
                                      MA_NULL_SELECTION_DROP, outs, nms, 5, &po, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), 4,
                                      MA_NULL_SELECTION_DROP, outs, nms, 5, &po, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "fp_drop_div_safe");
    }

    // (b) 0 surviving rows with literal 1/0 in body -> MUST SUCCEED with empty typed columns!
    {
        const std::vector<ma_expr_node> nodes = {
            nd_bool(false),           // 0: pred = false
            nd_i64(1), nd_i64(0),     // 1, 2
            nd(MA_EXPR_DIV, 1, 2),    // 3: 1 / 0
        };
        const int64_t on = 3;
        const char* nm = "boom";
        Tbl ct, gt;
        CHECK(ma_table_filter_project(ctx, tbl.h, nodes.data(), 4, 0, MA_NULL_SELECTION_DROP,
                                      &on, &nm, 1, &po, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_project(ctx, tbl.h, nodes.data(), 4, 0, MA_NULL_SELECTION_DROP,
                                      &on, &nm, 1, &po, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "fp_zero_surviving_1div0");
        CHECK(export_table(gt.h)[0].len == 0);
    }

    // (c) EMIT_NULL non-strict expressions: is_null(a)->TRUE, coalesce(a, 42)->42, false&a->FALSE, a+5->NULL
    {
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0),     // 0: a
            nd_i64(0),                 // 1: 0
            nd(MA_EXPR_GT, 0, 1),      // 2: a > 0 (null when a is null!)
            nd(MA_EXPR_IS_NULL, 0),    // 3: is_null(a) -> TRUE on emitted null
            nd(MA_EXPR_IS_VALID, 0),   // 4: is_valid(a) -> FALSE on emitted null
            nd_i64(42),                // 5: 42
            nd(MA_EXPR_COALESCE, 0, 5),// 6: coalesce(a, 42) -> 42 on emitted null
            nd_i64(5),                 // 7: 5
            nd(MA_EXPR_ADD, 0, 7),     // 8: a + 5 -> NULL on emitted null (strict)
            nd_bool(false),            // 9: false
            nd(MA_EXPR_COLUMN, 2),     // 10: f
            nd(MA_EXPR_AND, 9, 10),    // 11: false AND f -> FALSE on emitted null
        };
        const int64_t outs[] = {3, 4, 6, 8, 11};
        const char* nms[] = {"isn", "isv", "coal", "strict", "kand"};
        Tbl ct, gt;
        CHECK(ma_table_filter_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), 2,
                                      MA_NULL_SELECTION_EMIT_NULL, outs, nms, 5, &po, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_project(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), 2,
                                      MA_NULL_SELECTION_EMIT_NULL, outs, nms, 5, &po, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "fp_emit_null_nonstrict");
    }

    // (d) EMIT_NULL with literal 1/0 (and a + (1/0)) on emitted null row -> MA_EINVAL!
    {
        auto all_null_pred = build_table(ctx, {make_col<int64_t>("a", "l", {10, 20}, {false, false}, true)});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd_i64(0), nd(MA_EXPR_GT, 0, 1),
            nd_i64(1), nd(MA_EXPR_DIV, 3, 1), nd(MA_EXPR_ADD, 0, 4),
        };
        const int64_t on1 = 4, on2 = 5;
        const char* nm = "e";
        ma_table* out = nullptr;
        CHECK(ma_table_filter_project(ctx, all_null_pred.h, nodes.data(), 6, 2, MA_NULL_SELECTION_EMIT_NULL,
                                      &on1, &nm, 1, &po, MA_EXECUTION_CPU, &out) == MA_EINVAL);
        CHECK(ma_table_filter_project(ctx, all_null_pred.h, nodes.data(), 6, 2, MA_NULL_SELECTION_EMIT_NULL,
                                      &on1, &nm, 1, &po, MA_EXECUTION_GPU, &out) == MA_EINVAL);
        CHECK(ma_table_filter_project(ctx, all_null_pred.h, nodes.data(), 6, 2, MA_NULL_SELECTION_EMIT_NULL,
                                      &on2, &nm, 1, &po, MA_EXECUTION_CPU, &out) == MA_EINVAL);
        CHECK(ma_table_filter_project(ctx, all_null_pred.h, nodes.data(), 6, 2, MA_NULL_SELECTION_EMIT_NULL,
                                      &on2, &nm, 1, &po, MA_EXECUTION_GPU, &out) == MA_EINVAL);
    }

    // (e) EMIT_NULL on table with unreferenced non-nullable column -> MA_EINVAL!
    {
        auto nn_tbl = build_table(ctx, {
            make_col<int64_t>("a", "l", {1, 2}, {false, true}, true),
            make_col<int64_t>("dead_nn", "l", {9, 9}, {}, false),
        });
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd_i64(0), nd(MA_EXPR_GT, 0, 1),
        };
        const int64_t on = 0;
        const char* nm = "a";
        ma_table* out = nullptr;
        CHECK(ma_table_filter_project(ctx, nn_tbl.h, nodes.data(), 3, 2, MA_NULL_SELECTION_EMIT_NULL,
                                      &on, &nm, 1, &po, MA_EXECUTION_CPU, &out) == MA_EINVAL);
        CHECK(ma_table_filter_project(ctx, nn_tbl.h, nodes.data(), 3, 2, MA_NULL_SELECTION_EMIT_NULL,
                                      &on, &nm, 1, &po, MA_EXECUTION_GPU, &out) == MA_EINVAL);
    }

    // (f) Error precedence: pred overflow at row 100 beats body div0 at row 5!
    {
        std::vector<int64_t> x(120, 1), y(120, 1);
        y[5] = 0;          // body div0 (MA_EINVAL) at row 5
        x[100] = INT64_MAX; // pred overflow (MA_EOVERFLOW) at row 100
        auto ptbl = build_table(ctx, {make_col("x", "l", x), make_col("y", "l", y)});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1), nd_i64(1),
            nd(MA_EXPR_ADD, 0, 2), nd(MA_EXPR_GT, 3, 2), // pred: (x + 1) > 1
            nd(MA_EXPR_DIV, 2, 1),                       // body: 1 / y
        };
        const int64_t on = 5;
        const char* nm = "q";
        ma_table* out = nullptr;
        CHECK(ma_table_filter_project(ctx, ptbl.h, nodes.data(), 6, 4, MA_NULL_SELECTION_DROP,
                                      &on, &nm, 1, &po, MA_EXECUTION_CPU, &out) == MA_EOVERFLOW);
        CHECK(ma_table_filter_project(ctx, ptbl.h, nodes.data(), 6, 4, MA_NULL_SELECTION_DROP,
                                      &on, &nm, 1, &po, MA_EXECUTION_GPU, &out) == MA_EOVERFLOW);
    }

    // (g) TG compaction boundary counts (0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 254, 255, 256)
    //     + partial final TG (rows % 256 != 0) exercising BOOL & nullable bitmap shifts (shift != 0,
    //     grp_cnt > 32 - shift), EMIT_NULL + nonstrict, and wrap-mode integer DIV by 0 on non-null inputs.
    {
        const uint32_t tg_counts[] = {0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 254, 255, 256, 3, 29, 0, 17};
        const size_t n = std::size(tg_counts) * 256u + 19u;
        std::mt19937 rng(4242);
        std::vector<int64_t> a(n, -1), d(n, 3);
        std::vector<bool> va(n, true), vd(n, true);
        for (size_t tg = 0; tg < std::size(tg_counts); ++tg) {
            std::vector<size_t> offs(256);
            for (size_t i = 0; i < 256; ++i) offs[i] = i;
            for (size_t i = 255; i > 0; --i) std::swap(offs[i], offs[rng() % (i + 1)]);
            for (uint32_t k = 0; k < tg_counts[tg]; ++k) a[tg * 256 + offs[k]] = static_cast<int64_t>(k + 1);
        }
        for (size_t i = std::size(tg_counts) * 256u; i < n; i += 3) a[i] = static_cast<int64_t>(i);
        for (size_t i = 0; i < n; ++i) {
            if (i % 5 == 0) d[i] = 0;
            if (i % 13 == 0) va[i] = false;
            if (i % 7 == 0) vd[i] = false;
        }
        // Non-null inputs with wrap integer DIV by 0 (must keep output validity bitmap!).
        auto nn_div = build_table(ctx, {make_col("a", "l", a), make_col("d", "l", d)});
        const std::vector<ma_expr_node> dnodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1), nd_i64(0),
            nd(MA_EXPR_GT, 0, 2),          // 3: pred a > 0
            nd(MA_EXPR_DIV, 0, 1),         // 4: a / d (synthesizes NULL when d == 0)
            nd(MA_EXPR_GT, 4, 2),          // 5: (a / d) > 0 (nullable BOOL across shifts)
            nd(MA_EXPR_ADD, 0, 1),         // 6: a + d
        };
        const int64_t douts[] = {4, 5, 6};
        const char* dnms[] = {"q", "qb", "s"};
        const auto pow = popts(MA_OVERFLOW_WRAP);
        Tbl cd, gd;
        CHECK(ma_table_filter_project(ctx, nn_div.h, dnodes.data(), 7, 3, MA_NULL_SELECTION_DROP,
                                      douts, dnms, 3, &pow, MA_EXECUTION_CPU, &cd.h) == MA_OK);
        CHECK(ma_table_filter_project(ctx, nn_div.h, dnodes.data(), 7, 3, MA_NULL_SELECTION_DROP,
                                      douts, dnms, 3, &pow, MA_EXECUTION_GPU, &gd.h) == MA_OK);
        assert_tables_bit_equal(cd.h, gd.h, "fp_tg_compact_wrap_div_nonnull");

        // Nullable pred + EMIT_NULL + nonstrict IS_NULL/COALESCE + BOOL across shifts.
        auto en_tbl = build_table(ctx, {make_col("a", "l", a, va), make_col("d", "l", d, vd)});
        const std::vector<ma_expr_node> enodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1), nd_i64(0), nd_i64(77),
            nd(MA_EXPR_GT, 0, 2),          // 4: pred a > 0
            nd(MA_EXPR_IS_NULL, 1),        // 5: nonstrict BOOL
            nd(MA_EXPR_COALESCE, 1, 3),    // 6: nonstrict i64
            nd(MA_EXPR_GT, 1, 2),          // 7: strict nullable BOOL
        };
        const int64_t eouts[] = {5, 6, 7};
        const char* enms[] = {"isn", "coa", "gtb"};
        Tbl ce, ge;
        CHECK(ma_table_filter_project(ctx, en_tbl.h, enodes.data(), 8, 4, MA_NULL_SELECTION_EMIT_NULL,
                                      eouts, enms, 3, &po, MA_EXECUTION_CPU, &ce.h) == MA_OK);
        CHECK(ma_table_filter_project(ctx, en_tbl.h, enodes.data(), 8, 4, MA_NULL_SELECTION_EMIT_NULL,
                                      eouts, enms, 3, &po, MA_EXECUTION_GPU, &ge.h) == MA_OK);
        assert_tables_bit_equal(ce.h, ge.h, "fp_tg_compact_emit_null_shifts");
    }
    std::printf("  [PASS] test_filter_project\n");
}

// ---- Test 3: Sink (b) ma_expr_global_agg ------------------------------------
void test_global_agg(ma_context* ctx) {
    // 96-bit signed SUM exact cancellation: [INT64_MAX, 1, -1] == INT64_MAX
    {
        auto tbl = build_table(ctx, {make_col<int64_t>("v", "l", {INT64_MAX, 1, -1, 100}, {true, true, true, true})});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd_i64(100), nd(MA_EXPR_NE, 0, 1),
        };
        const ma_agg_spec aggs[] = {
            aspec(MA_AGG_COUNT_ALL), aspec(MA_AGG_COUNT_VALID, 0), aspec(MA_AGG_SUM, 0),
            aspec(MA_AGG_MIN, 0), aspec(MA_AGG_MAX, 0), aspec(MA_AGG_FIRST, 0), aspec(MA_AGG_LAST, 0),
        };
        const char* nms[] = {"ca", "cv", "s", "mn", "mx", "fi", "la"};
        const auto po = popts(MA_OVERFLOW_CHECKED);
        const auto ao = aopts(MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED);
        Tbl ct, gt;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 3, 2, nullptr, nullptr, 0,
                                        aggs, nms, 7, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 3, 2, nullptr, nullptr, 0,
                                        aggs, nms, 7, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "global_agg_96b_cancel");
        // Without filtering out 100 -> checked SUM overflow MA_EOVERFLOW!
        ma_table* tmp = nullptr;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 1, -1, nullptr, nullptr, 0,
                                        aggs, nms, 3, &po, &ao, MA_EXECUTION_GPU, &tmp) == MA_EOVERFLOW);
        // With wrap mode -> succeeds and matches CPU!
        const auto aow = aopts(MA_FACTORIZE_FIRST, MA_OVERFLOW_WRAP);
        Tbl cw, gw;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 1, -1, nullptr, nullptr, 0,
                                        aggs, nms, 3, &po, &aow, MA_EXECUTION_CPU, &cw.h) == MA_OK);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 1, -1, nullptr, nullptr, 0,
                                        aggs, nms, 3, &po, &aow, MA_EXECUTION_GPU, &gw.h) == MA_OK);
        assert_tables_bit_equal(cw.h, gw.h, "global_agg_wrap_sum");
    }

    // Multi-TG global agg with MEAN(i32), float MIN/MAX/COUNT_VALID/FIRST/LAST w/ NaN & -0.0/+0.0
    {
        const size_t n = 10000;
        std::vector<int32_t> x(n);
        std::vector<double> d(n);
        std::vector<bool> vx(n), vd(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = static_cast<int32_t>(i % 199) - 90;
            d[i] = (i % 97 == 0) ? std::numeric_limits<double>::quiet_NaN()
                 : (i == 50) ? -0.0 : (i == 51) ? 0.0
                 : (static_cast<double>(i % 300) - 150.0) * 0.25;
            vx[i] = (i % 7 != 0);
            vd[i] = (i % 9 != 0);
        }
        auto tbl = build_table(ctx, {make_col("x", "i", x, vx), make_col("d", "g", d, vd)});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1),
            nd_i64(-20), nd(MA_EXPR_GT, 0, 2),
        };
        const ma_agg_spec aggs[] = {
            aspec(MA_AGG_COUNT_ALL), aspec(MA_AGG_MEAN, 0),
            aspec(MA_AGG_COUNT_VALID, 1), aspec(MA_AGG_MIN, 1), aspec(MA_AGG_MAX, 1),
            aspec(MA_AGG_FIRST, 1), aspec(MA_AGG_LAST, 1),
        };
        const char* nms[] = {"ca", "mx_i", "cv_d", "mn_d", "mx_d", "fi_d", "la_d"};
        const auto po = popts();
        for (uint32_t feq : {uint32_t(MA_FLOAT_EQUIVALENCE_NUMERIC), uint32_t(MA_FLOAT_EQUIVALENCE_BITWISE)}) {
            const auto ao = aopts(MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED, feq);
            Tbl ct, gt;
            CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, 3, nullptr, nullptr, 0,
                                            aggs, nms, 7, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
            CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, 3, nullptr, nullptr, 0,
                                            aggs, nms, 7, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
            assert_tables_bit_equal(ct.h, gt.h, feq ? "global_agg_numeric" : "global_agg_bitwise");
        }
        // Excluded SUM(f64) still produces bit-exact result via fallback!
        const ma_agg_spec fsum = aspec(MA_AGG_SUM, 1);
        const char* fnm = "sf";
        const auto ao = aopts();
        Tbl ct, gt;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, 3, nullptr, nullptr, 0,
                                        &fsum, &fnm, 1, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, 3, nullptr, nullptr, 0,
                                        &fsum, &fnm, 1, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "global_agg_f64_sum_fallback");
    }

    // 0 surviving rows with 1/0 in body -> emits 1 row and succeeds!
    {
        auto tbl = build_table(ctx, {make_col<int64_t>("a", "l", {1, 2, 3})});
        const std::vector<ma_expr_node> nodes = {
            nd_bool(false), nd_i64(1), nd_i64(0), nd(MA_EXPR_DIV, 1, 2),
        };
        const ma_agg_spec aggs[] = {aspec(MA_AGG_COUNT_ALL), aspec(MA_AGG_SUM, 3), aspec(MA_AGG_MIN, 3)};
        const char* nms[] = {"ca", "s", "mn"};
        const auto po = popts();
        const auto ao = aopts();
        Tbl ct, gt;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, 0, nullptr, nullptr, 0,
                                        aggs, nms, 3, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, 0, nullptr, nullptr, 0,
                                        aggs, nms, 3, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "global_agg_zero_surviving_1div0");
    }
    std::printf("  [PASS] test_global_agg\n");
}

// ---- Test 4: Sink (c) ma_expr_group_{hll_sketch,dense,hash_multi} -----------
void test_group_agg(ma_context* ctx) {
    // Both dense (G=64) and sparse wide 64-bit keys (G=5000, negative + upper 20-bit tags!)
    for (bool sparse : {false, true}) {
        const size_t n = sparse ? 25000 : 8000;
        std::vector<int64_t> k(n), a(n);
        std::vector<int32_t> b(n);
        std::vector<double> d(n);
        std::vector<bool> vk(n), va(n);
        for (size_t i = 0; i < n; ++i) {
            if (sparse) {
                const int64_t g = static_cast<int64_t>(i % 5000);
                // Exercise all 64 bits (22+22+20 tagged limbs) + negative keys!
                k[i] = (g % 2 == 0) ? ((g << 44) ^ (g << 22) ^ (g * 17))
                                    : -((g << 40) ^ (g * 31) ^ 5);
            } else {
                k[i] = static_cast<int64_t>(i % 64);
            }
            a[i] = (i == 10) ? INT64_MIN : (i == 11) ? INT64_MAX : static_cast<int64_t>((i * 37) % 1000) - 500;
            b[i] = (i == 12) ? INT32_MIN : (i == 13) ? INT32_MAX : static_cast<int32_t>((i % 201) - 100);
            d[i] = (i % 101 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                  : static_cast<double>(static_cast<int64_t>(i % 777) - 388) * 1.125;
            vk[i] = (i % 19 != 0);
            va[i] = (i % 13 != 0);
        }
        auto tbl = build_table(ctx, {
            make_col("k", "l", k, vk),
            make_col("a", "l", a, va),
            make_col("b", "i", b),
            make_col("d", "g", d),
        });
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0),      // 0: k
            nd(MA_EXPR_COLUMN, 1),      // 1: a
            nd(MA_EXPR_COLUMN, 2),      // 2: b (i32)
            nd(MA_EXPR_COLUMN, 3),      // 3: d
            nd_i64(-50),                // 4: -50 (i64)
            nd(MA_EXPR_CAST_INT32, 4),  // 5: -50 (i32)
            nd(MA_EXPR_GT, 2, 5),       // 6: pred = b > -50
            nd_i64(2),                  // 7: 2
            nd(MA_EXPR_MUL, 1, 7),      // 8: a * 2 (wrap)
        };
        const int64_t kn = 0;
        const char* knm = "k";
        const ma_agg_spec aggs[] = {
            aspec(MA_AGG_COUNT_ALL),
            aspec(MA_AGG_COUNT_VALID, 1),
            aspec(MA_AGG_SUM, 2),       // i32 sum (3w or 2w)
            aspec(MA_AGG_MIN, 2),       // 32b min (incl. INT32_MAX enc32==0!)
            aspec(MA_AGG_MAX, 2),       // 32b max (incl. INT32_MIN enc32==0!)
            aspec(MA_AGG_MIN, 8),       // 64b computed min ([[noinline]] CAS re-eval!)
            aspec(MA_AGG_MAX, 3),       // 64b f64 max ([[noinline]] CAS re-eval + NaN!)
        };
        const char* anms[] = {"ca", "cv", "sb", "mnb", "mxb", "mna2", "mxd"};
        const auto po = popts(MA_OVERFLOW_WRAP);
        for (uint32_t ord : {uint32_t(MA_FACTORIZE_FIRST), uint32_t(MA_FACTORIZE_SORTED)}) {
            for (uint32_t drop : {0u, uint32_t(MA_GROUP_DROP_NULL_KEYS)}) {
                const auto ao = aopts(ord, MA_OVERFLOW_CHECKED, MA_FLOAT_EQUIVALENCE_NUMERIC, drop);
                Tbl ct, gt;
                const auto st_c = ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), 6,
                                                            &kn, &knm, 1, aggs, anms, 7, &po, &ao, MA_EXECUTION_CPU, &ct.h);
                if (st_c != MA_OK) {
                    char eb[512]{};
                    ma_context_error_copy(ctx, eb, sizeof(eb));
                    std::fprintf(stderr, "CPU group_agg failed: %d (%s) sparse=%d ord=%u drop=%u\n",
                                 int(st_c), eb, int(sparse), ord, drop);
                    std::abort();
                }
                const auto st_g = ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), (int64_t)nodes.size(), 6,
                                                            &kn, &knm, 1, aggs, anms, 7, &po, &ao, MA_EXECUTION_GPU, &gt.h);
                if (st_g != MA_OK) {
                    char eb[512]{};
                    ma_context_error_copy(ctx, eb, sizeof(eb));
                    std::fprintf(stderr, "GPU group_agg failed: %d (%s) sparse=%d ord=%u drop=%u\n",
                                 int(st_g), eb, int(sparse), ord, drop);
                    std::abort();
                }
                assert_tables_bit_equal(ct.h, gt.h, sparse ? "group_sparse" : "group_dense");
            }
        }
    }

    // body_err on a NULL-key row with drop_null_keys = true MUST still fire MA_EINVAL!
    {
        auto tbl = build_table(ctx, {
            make_col<int64_t>("k", "l", {1, 0, 2}, {true, false, true}),
            make_col<int64_t>("d", "l", {1, 0, 1}),
        });
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1), nd_i64(10), nd(MA_EXPR_DIV, 2, 1),
        };
        const int64_t kn = 0;
        const char* knm = "k";
        const ma_agg_spec agg = aspec(MA_AGG_SUM, 3);
        const char* anm = "s";
        const auto po = popts(MA_OVERFLOW_CHECKED);
        const auto ao = aopts(MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED, MA_FLOAT_EQUIVALENCE_NUMERIC,
                              MA_GROUP_DROP_NULL_KEYS);
        ma_table* tmp = nullptr;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, -1, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_CPU, &tmp) == MA_EINVAL);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 4, -1, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_GPU, &tmp) == MA_EINVAL);
    }

    // max_cardinality violation -> MA_EINVAL (unless filtered out!)
    {
        auto tbl = build_table(ctx, {
            make_col<int64_t>("k", "l", {0, 2, 50, 1}),
            make_col<int64_t>("v", "l", {10, 20, 30, 40}),
        });
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1), nd_i64(25), nd(MA_EXPR_NE, 1, 2),
            nd_i64(30), nd(MA_EXPR_NE, 1, 4),
        };
        const int64_t kn = 0;
        const char* knm = "k";
        const ma_agg_spec agg = aspec(MA_AGG_SUM, 1);
        const char* anm = "s";
        const auto po = popts();
        const auto ao = aopts(MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED, MA_FLOAT_EQUIVALENCE_NUMERIC, 0, 8);
        ma_table* tmp = nullptr;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 6, 3, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_GPU, &tmp) == MA_EINVAL);
        Tbl ct, gt;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 6, 5, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 6, 5, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "group_max_card_filtered");
    }

    // CSE'd computed key expression (a + b) reused from predicate: must NOT be misclassified as
    // pure_filter_gb (stays fused in <= 2 CBs on high-cardinality keys rather than aborting to unfused).
    {
        const size_t n = 8192;
        std::vector<int64_t> a(n), b(n), v(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = static_cast<int64_t>(i % 1024u);
            b[i] = static_cast<int64_t>((i * 7u) % 2048u) - 512;
            v[i] = static_cast<int64_t>(i & 31u) - 10;
        }
        auto tbl = build_table(ctx, {make_col("a", "l", a), make_col("b", "l", b), make_col("v", "l", v)});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 0), nd(MA_EXPR_COLUMN, 1), nd(MA_EXPR_COLUMN, 2),
            nd(MA_EXPR_ADD, 0, 1), nd_i64(0), nd(MA_EXPR_GT, 3, 4), // 3: a+b, 5: (a+b) > 0
        };
        const int64_t kn = 3;
        const char* knm = "ab";
        const ma_agg_spec agg = aspec(MA_AGG_SUM, 2);
        const char* anm = "s";
        const auto po = popts(MA_OVERFLOW_WRAP);
        const auto ao = aopts(MA_FACTORIZE_SORTED, MA_OVERFLOW_CHECKED);
        ma_execution_info e0{};
        e0.struct_size = sizeof(e0);
        e0.abi_version = MA_RUNTIME_ABI_VERSION;
        ma_execution_info e1 = e0;
        CHECK(ma_context_execution_info(ctx, &e0) == MA_OK);
        Tbl ct, gt;
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 6, 5, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        CHECK(ma_context_execution_info(ctx, &e1) == MA_OK);
        CHECK(e1.gpu_command_buffers - e0.gpu_command_buffers == 2u);
        CHECK(ma_table_filter_aggregate(ctx, tbl.h, nodes.data(), 6, 5, &kn, &knm, 1,
                                        &agg, &anm, 1, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "group_cse_key_stays_fused");
    }
    std::printf("  [PASS] test_group_agg\n");
}

// ---- Test 5: Sink (d) ma_star_expr_{build_dense,dense,sparse} ---------------
void test_star_expr_agg(ma_context* ctx) {
    // Test i32, i64, u32, u64 keys (with u32 > INT32_MAX and u64 > INT64_MAX for sorted unsigned binary search!),
    // INNER and LEFT joins, dim payload arithmetic sum(qty * dim_price), 64b MIN/MAX on dim payload,
    // dense tagged vs untagged vs sparse (G=5000), order FIRST vs SORTED, drop_null_keys, checked & wrap.
    {
        const size_t D = 600;
        const size_t F = 12000;
        std::vector<int32_t> dk(D), dr(D);
        std::vector<int64_t> dp(D);
        std::vector<bool> vdk(D, true), vdr(D, true);
        for (size_t i = 0; i < D; ++i) {
            dk[i] = static_cast<int32_t>(i);
            dr[i] = static_cast<int32_t>(i % 40);
            dp[i] = static_cast<int64_t>((i % 17) + 1) * 1000000000ll;
            if (i == 5) vdk[i] = false;
            if (i % 23 == 0) vdr[i] = false;
        }
        std::vector<int32_t> fk(F), qty(F);
        std::vector<bool> vfk(F, true);
        for (size_t i = 0; i < F; ++i) {
            fk[i] = static_cast<int32_t>(i % (D + 50)); // includes unmatched keys
            qty[i] = static_cast<int32_t>(i % 20) - 3;
            if (i % 15 == 0) vfk[i] = false;
        }
        auto fact = build_table(ctx, {make_col("fk", "i", fk, vfk), make_col("qty", "i", qty)});
        auto dim = build_table(ctx, {make_col("dk", "i", dk, vdk), make_col("reg", "i", dr, vdr),
                                     make_col("price", "l", dp)});
        // Combined cols: 0=fk, 1=qty, 2=dk, 3=reg, 4=price
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 1),      // 0: qty (i32)
            nd_i64(0),                  // 1: 0 (i64)
            nd(MA_EXPR_CAST_INT32, 1),  // 2: 0 (i32)
            nd(MA_EXPR_GT, 0, 2),       // 3: pred qty > 0
            nd(MA_EXPR_CAST_INT64, 0),  // 4: i64(qty)
            nd(MA_EXPR_COLUMN, 4),      // 5: dim.price (i64, NULL on unmatched LEFT!)
            nd(MA_EXPR_MUL, 4, 5),      // 6: qty * price (i64)
        };
        const ma_agg_spec aggs[] = {
            aspec(MA_AGG_COUNT_ALL),
            aspec(MA_AGG_COUNT_VALID, 6),
            aspec(MA_AGG_SUM, 6),
            aspec(MA_AGG_MIN, 6),
            aspec(MA_AGG_MAX, 6),
        };
        const char* anms[] = {"n", "nv", "rev", "mn", "mx"};
        const auto po = popts(MA_OVERFLOW_CHECKED);
        for (uint32_t jk : {uint32_t(MA_JOIN_INNER), uint32_t(MA_JOIN_LEFT)}) {
            for (uint32_t nk : {uint32_t(MA_NULL_KEYS_NEVER), uint32_t(MA_NULL_KEYS_MATCH)}) {
                for (uint32_t ord : {uint32_t(MA_FACTORIZE_FIRST), uint32_t(MA_FACTORIZE_SORTED)}) {
                    for (uint32_t drop : {0u, uint32_t(MA_GROUP_DROP_NULL_KEYS)}) {
                        const auto jo = jopts(jk, nk);
                        const auto ao = aopts(ord, MA_OVERFLOW_CHECKED, MA_FLOAT_EQUIVALENCE_NUMERIC, drop);
                        Tbl ct, gt;
                        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "region",
                                                           nodes.data(), (int64_t)nodes.size(), 3,
                                                           aggs, anms, 5, &jo, &po, &ao,
                                                           MA_EXECUTION_CPU, &ct.h) == MA_OK);
                        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "region",
                                                           nodes.data(), (int64_t)nodes.size(), 3,
                                                           aggs, anms, 5, &jo, &po, &ao,
                                                           MA_EXECUTION_GPU, &gt.h) == MA_OK);
                        assert_tables_bit_equal(ct.h, gt.h, "star_i32_dim_payload");
                    }
                }
            }
        }
    }

    // Unsigned u64 keys > INT64_MAX + sparse > 4096 groups (exercises unsigned sorted binary search + parallel radix sort!)
    {
        const size_t D = 5000;
        const size_t F = 15000;
        const uint64_t hi_base = uint64_t{1} << 63;
        std::vector<uint64_t> dk(D), dr(D), fk(F), amt(F);
        for (size_t i = 0; i < D; ++i) {
            dk[i] = hi_base + i * 13u;
            dr[i] = hi_base + (i * 97u) % 4500u;
        }
        for (size_t i = 0; i < F; ++i) {
            fk[i] = hi_base + (i % (D + 200)) * 13u;
            amt[i] = (i % 100) + 1;
        }
        auto fact = build_table(ctx, {make_col("fk", "L", fk), make_col("amt", "L", amt)});
        auto dim = build_table(ctx, {make_col("dk", "L", dk), make_col("reg", "L", dr)});
        const std::vector<ma_expr_node> nodes = {nd(MA_EXPR_COLUMN, 1)};
        const ma_agg_spec aggs[] = {aspec(MA_AGG_COUNT_ALL), aspec(MA_AGG_SUM, 0), aspec(MA_AGG_MAX, 0)};
        const char* anms[] = {"n", "s", "mx"};
        const auto jo = jopts(MA_JOIN_INNER, MA_NULL_KEYS_NEVER);
        const auto po = popts(MA_OVERFLOW_WRAP);
        const auto ao = aopts(MA_FACTORIZE_SORTED, MA_OVERFLOW_WRAP);
        Tbl ct, gt;
        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "reg",
                                           nodes.data(), 1, -1, aggs, anms, 3,
                                           &jo, &po, &ao, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "reg",
                                           nodes.data(), 1, -1, aggs, anms, 3,
                                           &jo, &po, &ao, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "star_u64_hi_sorted_sparse");
    }

    // INNER unmatched row with 1/0 in body MUST succeed; LEFT unmatched row w/ drop_null_keys=true MUST fire MA_EINVAL!
    {
        auto fact = build_table(ctx, {make_col<uint32_t>("fk", "I", {1u, 99u}),
                                      make_col<int64_t>("d", "l", {2, 0})});
        auto dim = build_table(ctx, {make_col<uint32_t>("dk", "I", {1u, 2u}),
                                     make_col<uint32_t>("reg", "I", {10u, 20u})});
        const std::vector<ma_expr_node> nodes = {
            nd(MA_EXPR_COLUMN, 1), nd_i64(100), nd(MA_EXPR_DIV, 1, 0),
        };
        const ma_agg_spec agg = aspec(MA_AGG_SUM, 2);
        const char* anm = "s";
        const auto po = popts(MA_OVERFLOW_CHECKED);
        const auto ao_drop = aopts(MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED, MA_FLOAT_EQUIVALENCE_NUMERIC,
                                   MA_GROUP_DROP_NULL_KEYS);
        const auto ji = jopts(MA_JOIN_INNER);
        Tbl ct, gt;
        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "reg",
                                           nodes.data(), 3, -1, &agg, &anm, 1,
                                           &ji, &po, &ao_drop, MA_EXECUTION_CPU, &ct.h) == MA_OK);
        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "reg",
                                           nodes.data(), 3, -1, &agg, &anm, 1,
                                           &ji, &po, &ao_drop, MA_EXECUTION_GPU, &gt.h) == MA_OK);
        assert_tables_bit_equal(ct.h, gt.h, "star_inner_unmatched_1div0_ok");

        const auto jl = jopts(MA_JOIN_LEFT);
        ma_table* tmp = nullptr;
        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "reg",
                                           nodes.data(), 3, -1, &agg, &anm, 1,
                                           &jl, &po, &ao_drop, MA_EXECUTION_CPU, &tmp) == MA_EINVAL);
        CHECK(ma_table_star_expr_aggregate(ctx, fact.h, dim.h, 0, 0, 1, "reg",
                                           nodes.data(), 3, -1, &agg, &anm, 1,
                                           &jl, &po, &ao_drop, MA_EXECUTION_GPU, &tmp) == MA_EINVAL);
    }

    // Duplicate dim key -> MA_ENOTSUP even on empty fact table!
    {
        auto empty_fact = build_table(ctx, {make_col<int64_t>("fk", "l", {}), make_col<int64_t>("v", "l", {})}, 0);
        auto dup_dim = build_table(ctx, {make_col<int64_t>("dk", "l", {1, 1}), make_col<int64_t>("reg", "l", {0, 1})});
        const ma_agg_spec agg = aspec(MA_AGG_COUNT_ALL);
        const char* anm = "n";
        const auto jo = jopts(MA_JOIN_LEFT);
        const auto po = popts();
        const auto ao = aopts();
        ma_table* tmp = nullptr;
        CHECK(ma_table_star_expr_aggregate(ctx, empty_fact.h, dup_dim.h, 0, 0, 1, "reg",
                                           nullptr, 0, -1, &agg, &anm, 1,
                                           &jo, &po, &ao, MA_EXECUTION_GPU, &tmp) == MA_ENOTSUP);
    }
    std::printf("  [PASS] test_star_expr_agg\n");
}

} // namespace

int main() {
    Ctx ctx(MA_BUFFER_METAL);
    test_s3_f32_and_cast_fold(ctx.h);
    test_filter_project(ctx.h);
    test_global_agg(ctx.h);
    test_group_agg(ctx.h);
    test_star_expr_agg(ctx.h);
    std::printf("All S3-f32 & S3 fused sink tests passed!\n");
    return 0;
}
