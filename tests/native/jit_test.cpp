// Wave 3D X1: Dedicated unit tests for phase-1 in-memory async runtime fused MSL JIT.
// Exercises:
//   1. Default MA_JIT=0 disabled (zero compiles, zero hits).
//   2. Mandatory FMA non-contraction: (1 + 2^-23)^2 - (1 + 2^-22) == 0.0f (0x00000000,
//      NOT 0x28800000) on BOTH float4 F32V4 and scalar f32 JIT kernels, plus f64
//      (1 + 2^-52)^2 - (1 + 2^-51) == 0.0.
//   3. MA_JIT=auto thresholds: rows < 4,194,304 and insts < 3 do not trigger;
//      rows >= 4,194,304 && insts >= 3 (non-bin_*) compiles & hits on Call #2.
//   4. Structural SHA-256 hash excludes scalar literals (p.lits[64] reuse with 0 recompile).
//   5. Zero user strings in emitted MSL source, line 1 #pragma clang fp contract(off),
//      <= 64 KiB cap, and build-generated ma_msl.h slices.
//   6. Multi-op pure-f32 with >8 live regs, subnormals, -0.0, NaN canonicalization, div,
//      plus mixed i64/i32/u32/u64/f64/bool, nullable inputs, multi-output, if_else/coalesce,
//      checked overflow & div-by-zero precedence parity vs CPU.
//   7. LRU eviction above cap 256, concurrent 8-thread dispatch safety, and fork() guard.
#include "gpu_jit.hpp"
#include "ma_arrow.h"
#include "ma_runtime.h"
#include "../kernels/project.h"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::abort();                                                                             \
        }                                                                                             \
    } while (0)

namespace {

using namespace ma::detail::gpu;

struct EnvGuard {
    std::string name;
    bool had = false;
    std::string prev;
    explicit EnvGuard(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had = true;
            prev = cur;
        }
        if (val) ::setenv(n, val, 1);
        else ::unsetenv(n);
    }
    ~EnvGuard() {
        if (had) ::setenv(name.c_str(), prev.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

ma_context* make_metal_context() {
    ma_context_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MA_RUNTIME_ABI_VERSION;
    opts.storage_kind = MA_BUFFER_METAL;
    opts.memory_limit_bytes = 512ull << 20;
    if (const char* p = std::getenv("MA_S1_POISON"); p && p[0] != '\0' && std::strcmp(p, "0") != 0) {
        opts.flags |= MA_CONTEXT_POISON_UNWRITTEN;
    }
    ma_context* ctx = nullptr;
    const ma_status st = ma_context_create(&opts, &ctx);
    CHECK(st == MA_OK && ctx != nullptr);
    return ctx;
}

template <class T>
ma_chunked_column* import_fixed(ma_context* ctx, const char* fmt, const char* name,
                                const std::vector<T>& vals, const std::vector<uint8_t>* validity = nullptr) {
    ArrowSchema sc{};
    sc.format = fmt;
    sc.name = name;
    sc.flags = validity ? ARROW_FLAG_NULLABLE : 0;
    sc.release = [](ArrowSchema* s) { s->release = nullptr; };

    const void* bufs[2] = {validity ? validity->data() : nullptr, vals.empty() ? nullptr : vals.data()};
    ArrowArray arr{};
    arr.length = static_cast<int64_t>(vals.size());
    arr.null_count = -1;
    arr.offset = 0;
    arr.n_buffers = 2;
    arr.buffers = bufs;
    arr.release = [](ArrowArray* a) { a->release = nullptr; };

    ma_column* col = nullptr;
    CHECK(ma_column_import(ctx, &arr, &sc, nullptr, &col) == MA_OK);
    ArrowSchema fsc{};
    CHECK(ma_column_export_schema(col, &fsc) == MA_OK);
    ma_chunked_column* chk = nullptr;
    CHECK(ma_chunked_create(ctx, &fsc, &col, 1, &chk) == MA_OK);
    fsc.release(&fsc);
    ma_column_release(col);
    return chk;
}

ma_table* make_table(ma_context* ctx, const std::vector<ma_chunked_column*>& cols, int64_t rows) {
    std::vector<ArrowSchema> fields(cols.size());
    std::vector<ArrowSchema*> ptrs(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        CHECK(ma_chunked_export_schema(cols[i], &fields[i]) == MA_OK);
        ptrs[i] = &fields[i];
    }
    ArrowSchema root{};
    root.format = "+s";
    root.n_children = static_cast<int64_t>(cols.size());
    root.children = ptrs.data();
    root.release = [](ArrowSchema* s) { s->release = nullptr; };
    ma_table* tbl = nullptr;
    CHECK(ma_table_create(ctx, &root, cols.data(), static_cast<int64_t>(cols.size()), rows, &tbl) == MA_OK);
    for (auto& f : fields) {
        if (f.release) f.release(&f);
    }
    return tbl;
}

ma_expr_node make_node(uint32_t op, int64_t lhs = -1, int64_t rhs = -1, uint64_t sbits = 0) {
    ma_expr_node n{};
    n.struct_size = sizeof(n);
    n.abi_version = MA_ARROW_ABI_VERSION;
    n.op = op;
    n.flags = 0;
    n.lhs = lhs;
    n.rhs = rhs;
    n.scalar_bits = sbits;
    return n;
}

template <class T>
std::vector<T> export_col(ma_table* tbl, int64_t col_idx, std::vector<uint8_t>* out_valid = nullptr) {
    ma_chunked_column* chk = nullptr;
    CHECK(ma_table_get_column(tbl, col_idx, &chk) == MA_OK);
    ma_column* col = nullptr;
    CHECK(ma_chunked_get_chunk(chk, 0, &col) == MA_OK);
    ArrowArray arr{};
    ArrowSchema sc{};
    CHECK(ma_column_export(col, &arr, &sc) == MA_OK);
    const auto n = static_cast<size_t>(arr.length);
    std::vector<T> out(n);
    if (n > 0 && arr.buffers[1]) {
        std::memcpy(out.data(), static_cast<const uint8_t*>(arr.buffers[1]) + static_cast<size_t>(arr.offset) * sizeof(T),
                    n * sizeof(T));
    }
    if (out_valid) {
        out_valid->assign(n, 1u);
        if (arr.buffers[0]) {
            const auto* vb = static_cast<const uint8_t*>(arr.buffers[0]);
            for (size_t i = 0; i < n; ++i) {
                const size_t bit = static_cast<size_t>(arr.offset) + i;
                (*out_valid)[i] = (vb[bit >> 3] >> (bit & 7u)) & 1u;
            }
        }
    }
    arr.release(&arr);
    sc.release(&sc);
    ma_column_release(col);
    ma_chunked_release(chk);
    return out;
}

ma_table* run_project(ma_context* ctx, ma_table* tbl, const std::vector<ma_expr_node>& nodes,
                      const std::vector<int64_t>& outs, const std::vector<const char*>& names,
                      uint32_t overflow_mode, ma_execution exec, ma_status expected_status = MA_OK) {
    ma_project_options opts{};
    opts.struct_size = sizeof(opts);
    opts.abi_version = MA_ARROW_ABI_VERSION;
    opts.overflow_mode = overflow_mode;
    ma_table* out = nullptr;
    const ma_status st = ma_table_project(ctx, tbl, nodes.data(), static_cast<int64_t>(nodes.size()),
                                          outs.data(), names.data(), static_cast<int64_t>(outs.size()),
                                          &opts, exec, &out);
    CHECK(st == expected_status);
    return out;
}

void test_default_off_and_source_invariants(ma_context* ctx) {
    EnvGuard eg("MA_JIT", nullptr);
    jit_reset_for_test();
    CHECK(jit_mode() == JitMode::Off);
    CHECK(!jit_eligible_threshold(16'000'000, 10));

    // Malicious column name MUST NEVER appear in emitted MSL source.
    std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    auto* ca = import_fixed(ctx, "f", "\"; system(\"evil\"); //", a);
    auto* tbl = make_table(ctx, {ca}, 8);
    std::vector<ma_expr_node> nodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_MUL, 0, 0),
        make_node(MA_EXPR_ADD, 1, 0),
        make_node(MA_EXPR_SUB, 2, 0),
    };
    auto* r = run_project(ctx, tbl, nodes, {3}, {"\"; evil_out //"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    ma_table_release(r);
    const auto st0 = jit_stats();
    CHECK(st0.compiles_enqueued == 0 && st0.cache_hits == 0);

    // Direct emitter checks: line 1 pragma, zero user strings, <= 64 KiB.
    JitStageDesc desc{};
    std::vector<JitInputMeta> im{{MA_PTYPE_F32, false, true}};
    std::vector<JitOutputMeta> om{{0, MA_PTYPE_F32, 0, false, false, true}};
    std::vector<JitFoldedInst> fi{
        {0, MA_POP_COLUMN, 0, 0, 0, 0, MA_PTYPE_F32, 0, 0, 0, true},
        {0x3f800001u, kJitScalarF32, 1, 0, 0, 0, MA_PTYPE_F32, 0, 0, 0, true},
        {0, MA_POP_MUL, 2, 0, 1, 0, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0, true},
        {0, MA_POP_SUB, 0, 2, 1, 0, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0, true},
    };
    CHECK(jit_describe_stage(0, false, false, im, om, fi, desc));
    CHECK(desc.kind == JitKernelKind::F32V4);
    std::string src;
    CHECK(jit_emit_source(desc, src));
    CHECK(src.size() <= kJitMaxSourceBytes);
    CHECK(src.rfind("#pragma clang fp contract(off)\n", 0) == 0);
    CHECK(src.find("evil") == std::string::npos);
    CHECK(src.find("3f800001") == std::string::npos); // literal NOT baked into MSL!
    CHECK(src.find("p.lits[0u]") != std::string::npos);

    // Changing literal produces the EXACT SAME structural SHA-256 key.
    JitStageDesc desc2{};
    fi[1].imm = 0x40400000u; // 3.0f
    CHECK(jit_describe_stage(0, false, false, im, om, fi, desc2));
    CHECK(desc.key == desc2.key);
    CHECK(desc.lits[0] != desc2.lits[0]);

    ma_table_release(tbl);
    ma_chunked_release(ca);
    std::printf("  [PASS] test_default_off_and_source_invariants\n");
}

void test_fma_non_contraction(ma_context* ctx) {
    EnvGuard eg("MA_JIT", "1");
    jit_reset_for_test();

    // Critical live toolchain hazard: (1 + 2^-23)^2 - (1 + 2^-22) MUST equal 0x00000000,
    // NOT 0x28800000 (2^-46, contracted FMA under MTLMathModeSafe without pragma!).
    const float f_a = std::bit_cast<float>(0x3f800001u); // 1 + 2^-23
    const float f_b = std::bit_cast<float>(0x3f800002u); // 1 + 2^-22
    constexpr size_t N = 259; // includes full float4 lanes + non-multiple-of-4 tail
    std::vector<float> va(N, f_a);
    std::vector<float> vb(N, f_b);
    // Also include a non-zero normal FMA sensitivity value + subnormals + -0.0 + NaN.
    va[4] = std::bit_cast<float>(0x00000001u); // min subnormal
    vb[4] = std::bit_cast<float>(0x80000000u); // -0.0f
    va[5] = std::bit_cast<float>(0x7fc00123u); // non-canonical qNaN
    vb[5] = 1.0f;

    auto* ca = import_fixed(ctx, "f", "a", va);
    auto* cb = import_fixed(ctx, "f", "b", vb);
    auto* tbl = make_table(ctx, {ca, cb}, static_cast<int64_t>(N));

    // (a * a) - b  (4 folded insts, non-bin_*, Kind::F32V4)
    std::vector<ma_expr_node> nodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_MUL, 0, 0),
        make_node(MA_EXPR_SUB, 2, 1),
    };
    // Call #1 runs Tier 2 and enqueues async JIT compile.
    auto* r1 = run_project(ctx, tbl, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    const auto st1 = jit_stats();
    CHECK(st1.compiles_enqueued == 1 && st1.compiles_succeeded == 1 && st1.compiles_failed == 0);

    // Call #2 MUST execute the JIT-compiled F32V4 PSO!
    auto* r2 = run_project(ctx, tbl, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    const auto st2 = jit_stats();
    CHECK(st2.cache_hits == 1);

    auto* r_cpu = run_project(ctx, tbl, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);
    const auto got2 = export_col<uint32_t>(r2, 0);
    const auto exp = export_col<uint32_t>(r_cpu, 0);
    CHECK(got2[0] == 0x00000000u); // exact non-contracted zero! (0x28800000 would mean contracted FMA!)
    CHECK(got2[258] == 0x00000000u); // tail row exact!
    CHECK(got2[5] == 0x7fc00000u); // canonical qNaN!
    CHECK(got2 == exp);

    // Also test Kind::Scalar f32 (with nullable input forcing Scalar path) for FMA non-contraction!
    std::vector<uint8_t> vmask((N + 7) / 8, 0xffu);
    vmask[0] &= static_cast<uint8_t>(~(1u << 7)); // row 7 null
    auto* can = import_fixed(ctx, "f", "an", va, &vmask);
    auto* tbl_n = make_table(ctx, {can, cb}, static_cast<int64_t>(N));
    auto* rn1 = run_project(ctx, tbl_n, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    auto* rn2 = run_project(ctx, tbl_n, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    CHECK(jit_stats().cache_hits == 2);
    auto* rn_cpu = run_project(ctx, tbl_n, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);
    std::vector<uint8_t> gv, ev;
    const auto gotn = export_col<uint32_t>(rn2, 0, &gv);
    const auto expn = export_col<uint32_t>(rn_cpu, 0, &ev);
    CHECK(gv == ev && gv[7] == 0u);
    CHECK(gotn[0] == 0x00000000u);
    for (size_t i = 0; i < N; ++i) {
        if (ev[i]) CHECK(gotn[i] == expn[i]);
    }

    // Also test f64 FMA non-contraction: (1 + 2^-52)^2 - (1 + 2^-51) == 0.0
    const double d_a = std::bit_cast<double>(0x3ff0000000000001ull);
    const double d_b = std::bit_cast<double>(0x3ff0000000000002ull);
    std::vector<double> da(64, d_a), db(64, d_b);
    auto* cda = import_fixed(ctx, "g", "da", da);
    auto* cdb = import_fixed(ctx, "g", "db", db);
    auto* tbl_d = make_table(ctx, {cda, cdb}, 64);
    auto* rd1 = run_project(ctx, tbl_d, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    auto* rd2 = run_project(ctx, tbl_d, nodes, {3}, {"out"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    CHECK(jit_stats().cache_hits == 3);
    const auto gotd = export_col<uint64_t>(rd2, 0);
    CHECK(gotd[0] == 0x0000000000000000ull);

    ma_table_release(r1); ma_table_release(r2); ma_table_release(r_cpu);
    ma_table_release(rn1); ma_table_release(rn2); ma_table_release(rn_cpu);
    ma_table_release(rd1); ma_table_release(rd2);
    ma_table_release(tbl); ma_table_release(tbl_n); ma_table_release(tbl_d);
    ma_chunked_release(ca); ma_chunked_release(cb); ma_chunked_release(can);
    ma_chunked_release(cda); ma_chunked_release(cdb);
    std::printf("  [PASS] test_fma_non_contraction\n");
}

void test_literal_independence_and_complex_dags(ma_context* ctx) {
    EnvGuard eg("MA_JIT", "1");
    jit_reset_for_test();

    constexpr size_t N = 513;
    std::vector<float> a(N), b(N), c(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.375f;
        b[i] = static_cast<float>(static_cast<int>((i * 7) % 31) - 15) * 0.25f + 0.5f;
        c[i] = static_cast<float>((i % 13) + 1) * 0.125f;
    }
    auto* ca = import_fixed(ctx, "f", "a", a);
    auto* cb = import_fixed(ctx, "f", "b", b);
    auto* cc = import_fixed(ctx, "f", "c", c);
    auto* tbl = make_table(ctx, {ca, cb, cc}, static_cast<int64_t>(N));

    auto build_scaled = [](double k1, double k2) {
        return std::vector<ma_expr_node>{
            make_node(MA_EXPR_COLUMN, 0),
            make_node(MA_EXPR_COLUMN, 1),
            make_node(MA_EXPR_COLUMN, 2),
            make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(k1)),
            make_node(MA_EXPR_CAST_FLOAT32, 3),
            make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(k2)),
            make_node(MA_EXPR_CAST_FLOAT32, 5),
            make_node(MA_EXPR_MUL, 0, 4),
            make_node(MA_EXPR_MUL, 1, 6),
            make_node(MA_EXPR_ADD, 7, 8),
            make_node(MA_EXPR_DIV, 9, 2),
        };
    };

    const auto n1 = build_scaled(1.5, 2.25);
    const auto n2 = build_scaled(0.0, -7.75); // includes 0.0f literal (non-normal!) reusing same PSO!
    auto* r1 = run_project(ctx, tbl, n1, {10}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    CHECK(jit_stats().compiles_enqueued == 1);

    // Different constants -> SAME structural SHA-256 key -> instant cache hit, 0 new compile!
    auto* r2 = run_project(ctx, tbl, n2, {10}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    const auto st = jit_stats();
    CHECK(st.compiles_enqueued == 1 && st.cache_hits == 1);
    auto* r2_cpu = run_project(ctx, tbl, n2, {10}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);
    CHECK(export_col<uint32_t>(r2, 0) == export_col<uint32_t>(r2_cpu, 0));

    // >8 live registers / deep 16-op f32 chain exceeding S3-f32's 8-reg cap.
    std::vector<ma_expr_node> deep{
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_COLUMN, 2),
    };
    std::vector<int64_t> wide;
    for (int k = 0; k < 10; ++k) {
        const auto sc = static_cast<int64_t>(deep.size());
        deep.push_back(make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(1.0 + 0.125 * k)));
        const auto cf = static_cast<int64_t>(deep.size());
        deep.push_back(make_node(MA_EXPR_CAST_FLOAT32, sc));
        const auto mul = static_cast<int64_t>(deep.size());
        deep.push_back(make_node(MA_EXPR_MUL, k % 3, cf));
        wide.push_back(mul);
    }
    int64_t acc = wide[0];
    for (size_t k = 1; k < wide.size(); ++k) {
        const auto add = static_cast<int64_t>(deep.size());
        deep.push_back(make_node(MA_EXPR_ADD, acc, wide[k]));
        acc = add;
    }
    auto* rd1 = run_project(ctx, tbl, deep, {acc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    auto* rd2 = run_project(ctx, tbl, deep, {acc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    auto* rd_cpu = run_project(ctx, tbl, deep, {acc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);
    CHECK(jit_stats().cache_hits >= 2);
    CHECK(export_col<uint32_t>(rd2, 0) == export_col<uint32_t>(rd_cpu, 0));

    // Mixed int64 checked overflow, div0 precedence, wrap mode, if_else/coalesce, multi-output.
    std::vector<int64_t> ia = {10, 20, std::numeric_limits<int64_t>::max(), 40, -50, 60};
    std::vector<int64_t> ib = {2, 5, 1, 0, 5, 3};
    std::vector<uint8_t> iv = {0b00111111u};
    auto* cia = import_fixed(ctx, "l", "ia", ia, &iv);
    auto* cib = import_fixed(ctx, "l", "ib", ib, &iv);
    auto* itbl = make_table(ctx, {cia, cib}, 6);
    std::vector<ma_expr_node> inodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_ADD, 0, 1),  // row 2 overflows i64
        make_node(MA_EXPR_DIV, 0, 1),  // row 3 divides by zero
        make_node(MA_EXPR_SUB, 2, 3),
    };
    // Row 2 overflow happens BEFORE row 3 div0 -> MA_EOVERFLOW!
    (void)run_project(ctx, itbl, inodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU, MA_EOVERFLOW);
    jit_wait_idle_for_test();
    const uint64_t h_before = jit_stats().cache_hits;
    (void)run_project(ctx, itbl, inodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU, MA_EOVERFLOW);
    CHECK(jit_stats().cache_hits == h_before + 1);

    // Swap: row 1 div0 BEFORE row 2 overflow -> MA_EINVAL!
    ib[1] = 0;
    auto* cib2 = import_fixed(ctx, "l", "ib", ib, &iv);
    auto* itbl2 = make_table(ctx, {cia, cib2}, 6);
    (void)run_project(ctx, itbl2, inodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU, MA_EINVAL);
    CHECK(jit_stats().cache_hits == h_before + 2);

    // Wrap mode turns div0 into NULL and wraps overflow without error.
    auto* iw1 = run_project(ctx, itbl2, inodes, {2, 3, 4}, {"s", "q", "d"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    auto* iw2 = run_project(ctx, itbl2, inodes, {2, 3, 4}, {"s", "q", "d"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
    auto* iw_cpu = run_project(ctx, itbl2, inodes, {2, 3, 4}, {"s", "q", "d"}, MA_OVERFLOW_WRAP, MA_EXECUTION_CPU);
    for (int64_t col = 0; col < 3; ++col) {
        std::vector<uint8_t> gv, ev;
        const auto g = export_col<int64_t>(iw2, col, &gv);
        const auto e = export_col<int64_t>(iw_cpu, col, &ev);
        CHECK(gv == ev);
        for (size_t i = 0; i < g.size(); ++i) {
            if (ev[i]) CHECK(g[i] == e[i]);
        }
    }

    ma_table_release(r1); ma_table_release(r2); ma_table_release(r2_cpu);
    ma_table_release(rd1); ma_table_release(rd2); ma_table_release(rd_cpu);
    ma_table_release(iw1); ma_table_release(iw2); ma_table_release(iw_cpu);
    ma_table_release(tbl); ma_table_release(itbl); ma_table_release(itbl2);
    ma_chunked_release(ca); ma_chunked_release(cb); ma_chunked_release(cc);
    ma_chunked_release(cia); ma_chunked_release(cib); ma_chunked_release(cib2);
    std::printf("  [PASS] test_literal_independence_and_complex_dags\n");
}

void test_auto_thresholds(ma_context* ctx) {
    EnvGuard eg("MA_JIT", "auto");
    jit_reset_for_test();
    CHECK(jit_mode() == JitMode::Auto);
    CHECK(!jit_eligible_threshold(kJitAutoMinRows - 1, 4));
    CHECK(!jit_eligible_threshold(kJitAutoMinRows, 2));
    CHECK(jit_eligible_threshold(kJitAutoMinRows, 3));

    // Verify 4,194,304 rows compiles under MA_JIT=auto and hits on Call #2.
    constexpr size_t N = kJitAutoMinRows;
    std::vector<float> a(N, 1.25f);
    std::vector<float> b(N, 2.5f);
    auto* ca = import_fixed(ctx, "f", "a", a);
    auto* cb = import_fixed(ctx, "f", "b", b);
    auto* tbl = make_table(ctx, {ca, cb}, static_cast<int64_t>(N));

    // Single-op fast-bin expressions MUST NOT trigger JIT under MA_JIT=auto OR MA_JIT=1.
    std::vector<ma_expr_node> bin_add = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_ADD, 0, 1),
    };
    std::vector<ma_expr_node> bin_div = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_DIV, 0, 1),
    };
    std::vector<ma_expr_node> bin_smul = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(1.5)),
        make_node(MA_EXPR_CAST_FLOAT32, 1),
        make_node(MA_EXPR_MUL, 0, 2),
    };
    for (const char* mode_str : {"auto", "1"}) {
        EnvGuard mg("MA_JIT", mode_str);
        auto* r_add = run_project(ctx, tbl, bin_add, {2}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
        auto* r_div = run_project(ctx, tbl, bin_div, {2}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
        auto* r_sm = run_project(ctx, tbl, bin_smul, {3}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
        ma_table_release(r_add);
        ma_table_release(r_div);
        ma_table_release(r_sm);
        CHECK(jit_stats().compiles_enqueued == 0);
    }
    {
        std::vector<int64_t> ia(1024, 7), ib(1024, 11);
        auto* cia = import_fixed(ctx, "l", "ia", ia);
        auto* cib = import_fixed(ctx, "l", "ib", ib);
        auto* itbl = make_table(ctx, {cia, cib}, 1024);
        EnvGuard mg("MA_JIT", "1");
        auto* riw = run_project(ctx, itbl, bin_add, {2}, {"z"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        auto* ric = run_project(ctx, itbl, bin_add, {2}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
        ma_table_release(riw);
        ma_table_release(ric);
        ma_table_release(itbl);
        ma_chunked_release(cia);
        ma_chunked_release(cib);
        CHECK(jit_stats().compiles_enqueued == 0);
    }

    // 2-inst unary -a (< 3 insts) MUST NOT trigger JIT.
    std::vector<ma_expr_node> u_nodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_NEG, 0),
    };
    auto* ru = run_project(ctx, tbl, u_nodes, {1}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    ma_table_release(ru);
    CHECK(jit_stats().compiles_enqueued == 0);

    // Bandwidth-bound short pure-f32 DAG matching S3-f32 (2 ops <= 2 inputs + 1 output = 3 streams)
    // stays on S3-f32 under MA_JIT=auto (avoids unnecessary async XPC compile).
    std::vector<ma_expr_node> bw_nodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_MUL, 0, 1),
        make_node(MA_EXPR_SUB, 2, 0),
    };
    auto* rbw = run_project(ctx, tbl, bw_nodes, {3}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    ma_table_release(rbw);
    CHECK(jit_stats().compiles_enqueued == 0);

    // Multi-stage bandwidth-bound pure-f32 stage matching S3-f32 also stays on S3-f32 under MA_JIT=auto.
    {
        std::vector<ma_expr_node> ms_nodes;
        ms_nodes.push_back(make_node(MA_EXPR_COLUMN, 0));
        ms_nodes.push_back(make_node(MA_EXPR_COLUMN, 1));
        int64_t ch = 0;
        for (int k = 0; k < 60; ++k) {
            ms_nodes.push_back(make_node(MA_EXPR_ADD, ch, 1));
            ch = static_cast<int64_t>(ms_nodes.size() - 1);
        }
        // Output 0: heavy 60-op chain (compute-bound -> 1 JIT compile).
        // Output 1: short 2-op (a * b) - a spilled to its own stage (BW-bound -> 0 JIT compiles!).
        ms_nodes.push_back(make_node(MA_EXPR_MUL, 0, 1));
        const int64_t mul_i = static_cast<int64_t>(ms_nodes.size() - 1);
        ms_nodes.push_back(make_node(MA_EXPR_SUB, mul_i, 0));
        const int64_t bw_i = static_cast<int64_t>(ms_nodes.size() - 1);
        auto* rms = run_project(ctx, tbl, ms_nodes, {ch, bw_i}, {"heavy", "bw"}, MA_OVERFLOW_CHECKED,
                                MA_EXECUTION_GPU);
        jit_wait_idle_for_test();
        CHECK(jit_stats().compiles_enqueued == 1u);
        ma_table_release(rms);
        jit_reset_for_test();
    }

    // Compute-bound multi-op pure-f32 DAG (6 ops > 2 inputs + 1 output = 3 streams) at 4,194,304 rows
    // DOES trigger async JIT under MA_JIT=auto and hits on Call #2.
    std::vector<ma_expr_node> m_nodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_MUL, 0, 1),
        make_node(MA_EXPR_SUB, 2, 0),
        make_node(MA_EXPR_ADD, 3, 1),
        make_node(MA_EXPR_MUL, 4, 0),
        make_node(MA_EXPR_SUB, 5, 1),
        make_node(MA_EXPR_ADD, 6, 0),
    };
    auto* rm1 = run_project(ctx, tbl, m_nodes, {7}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    CHECK(jit_stats().compiles_enqueued == 1 && jit_stats().compiles_succeeded == 1);
    auto* rm2 = run_project(ctx, tbl, m_nodes, {7}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    CHECK(jit_stats().cache_hits == 1);
    const float exp_v = ((((1.25f * 2.5f - 1.25f) + 2.5f) * 1.25f) - 2.5f) + 1.25f;
    const auto g = export_col<float>(rm2, 0);
    CHECK(g[0] == exp_v && g[N - 1] == exp_v);

    ma_table_release(rm1); ma_table_release(rm2);
    ma_table_release(tbl);
    ma_chunked_release(ca); ma_chunked_release(cb);

    // Multi-stage checked temp overflow (INT64_MIN + INT64_MIN wraps to 0; INT64_MAX + 1 -> 0
    // on error in bytecode/JIT) followed by division MUST report MA_EOVERFLOW (not MA_EINVAL
    // division by zero) for both nullable=true and nullable=false schemas under MA_JIT=0 and 1.
    for (bool schema_nullable : {true, false}) {
        for (int64_t bad_a : {INT64_MIN, INT64_MAX}) {
            const int64_t bad_b = (bad_a == INT64_MIN) ? INT64_MIN : 1;
            constexpr size_t M = 64;
            std::vector<int64_t> va(M, 1), vb(M, 1), vx0(M, 1), vx1(M, 2);
            va[7] = bad_a;
            vb[7] = bad_b;
            auto imp_i64 = [&](const char* nm, const std::vector<int64_t>& vals) {
                ArrowSchema sc{};
                sc.format = "l";
                sc.name = nm;
                sc.flags = schema_nullable ? ARROW_FLAG_NULLABLE : 0;
                sc.release = [](ArrowSchema* s) { s->release = nullptr; };
                const void* bufs[2] = {nullptr, vals.data()};
                ArrowArray arr{};
                arr.length = static_cast<int64_t>(vals.size());
                arr.null_count = 0;
                arr.n_buffers = 2;
                arr.buffers = bufs;
                arr.release = [](ArrowArray* a) { a->release = nullptr; };
                ma_column* c = nullptr;
                CHECK(ma_column_import(ctx, &arr, &sc, nullptr, &c) == MA_OK);
                ArrowSchema fsc{};
                CHECK(ma_column_export_schema(c, &fsc) == MA_OK);
                ma_chunked_column* chk = nullptr;
                CHECK(ma_chunked_create(ctx, &fsc, &c, 1, &chk) == MA_OK);
                fsc.release(&fsc);
                ma_column_release(c);
                return chk;
            };
            auto* ca_i = imp_i64("a", va);
            auto* cb_i = imp_i64("b", vb);
            auto* cx0 = imp_i64("x0", vx0);
            auto* cx1 = imp_i64("x1", vx1);
            auto* itbl = make_table(ctx, {ca_i, cb_i, cx0, cx1}, static_cast<int64_t>(M));
            std::vector<ma_expr_node> en;
            en.push_back(make_node(MA_EXPR_COLUMN, 0)); // 0: a
            en.push_back(make_node(MA_EXPR_COLUMN, 1)); // 1: b
            en.push_back(make_node(MA_EXPR_COLUMN, 2)); // 2: x0
            en.push_back(make_node(MA_EXPR_COLUMN, 3)); // 3: x1
            int64_t cur = 2;
            for (int k = 0; k < 60; ++k) {
                en.push_back(make_node(MA_EXPR_ADD, cur, 3));
                cur = static_cast<int64_t>(en.size() - 1);
            }
            en.push_back(make_node(MA_EXPR_ADD, 0, 1)); // a + b -> spilled temp stage
            const int64_t t0_idx = static_cast<int64_t>(en.size() - 1);
            en.push_back(make_node(MA_EXPR_DIV, cur, t0_idx)); // ch / (a + b)
            const int64_t root_idx = static_cast<int64_t>(en.size() - 1);
            const char* oname = "o";
            ma_project_options popts{};
            popts.struct_size = sizeof(popts);
            popts.abi_version = MA_RUNTIME_ABI_VERSION;
            popts.overflow_mode = MA_OVERFLOW_CHECKED;
            for (const char* jm : {"0", "1"}) {
                EnvGuard jg("MA_JIT", jm);
                jit_reset_for_test();
                ma_table* out_t = nullptr;
                const ma_status st1 = ma_table_project(ctx, itbl, en.data(), static_cast<int64_t>(en.size()),
                                                       &root_idx, &oname, 1, &popts, MA_EXECUTION_GPU, &out_t);
                CHECK(st1 == MA_EOVERFLOW && out_t == nullptr);
                if (jm[0] == '1') {
                    jit_wait_idle_for_test();
                    const ma_status st2 = ma_table_project(ctx, itbl, en.data(), static_cast<int64_t>(en.size()),
                                                           &root_idx, &oname, 1, &popts, MA_EXECUTION_GPU, &out_t);
                    CHECK(st2 == MA_EOVERFLOW && out_t == nullptr);
                }
            }
            ma_table_release(itbl);
            ma_chunked_release(ca_i); ma_chunked_release(cb_i);
            ma_chunked_release(cx0); ma_chunked_release(cx1);
        }
    }
    std::printf("  [PASS] test_auto_thresholds\n");
}

void test_concurrent_dispatch_and_fork_guard(ma_context* ctx) {
    EnvGuard eg("MA_JIT", "1");
    jit_reset_for_test();

    constexpr size_t N = 2048;
    std::vector<float> a(N, 1.5f), b(N, -0.5f);
    auto* ca = import_fixed(ctx, "f", "a", a);
    auto* cb = import_fixed(ctx, "f", "b", b);
    auto* tbl = make_table(ctx, {ca, cb}, static_cast<int64_t>(N));
    std::vector<ma_expr_node> nodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_ADD, 0, 1),
        make_node(MA_EXPR_MUL, 2, 0),
        make_node(MA_EXPR_SUB, 3, 1),
    };
    // Warm up then stress with 8 concurrent threads.
    auto* rw = run_project(ctx, tbl, nodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    ma_table_release(rw);
    jit_wait_idle_for_test();

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&] {
            for (int iter = 0; iter < 8; ++iter) {
                auto* r = run_project(ctx, tbl, nodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
                const auto v = export_col<float>(r, 0);
                if (v[0] != 2.0f || v[N - 1] != 2.0f) ++failures;
                ma_table_release(r);
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(failures.load() == 0);
    CHECK(jit_stats().cache_hits >= 64);

    // Fork safety: child process calling jit_lookup_or_enqueue must throw MA_ESTATE (not touch Metal).
    JitStageDesc desc{};
    std::vector<JitInputMeta> im{{MA_PTYPE_F32, false, true}};
    std::vector<JitOutputMeta> om{{0, MA_PTYPE_F32, 0, false, false, true}};
    std::vector<JitFoldedInst> fi{
        {0, MA_POP_COLUMN, 0, 0, 0, 0, MA_PTYPE_F32, 0, 0, 0, true},
        {0, MA_POP_MUL, 1, 0, 0, 0, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0, true},
        {0, MA_POP_ADD, 0, 1, 0, 0, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0, true},
    };
    CHECK(jit_describe_stage(0, false, false, im, om, fi, desc));
    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        try {
            (void)jit_lookup_or_enqueue(desc, true);
            ::_exit(2); // should have thrown MA_ESTATE
        } catch (const ma::detail::Error& e) {
            ::_exit(e.status == MA_ESTATE ? 0 : 3);
        } catch (...) {
            ::_exit(4);
        }
    }
    int status = 0;
    CHECK(::waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    ma_table_release(tbl);
    ma_chunked_release(ca);
    ma_chunked_release(cb);
    std::printf("  [PASS] test_concurrent_dispatch_and_fork_guard\n");
}

void test_ternary_coalesce_kleene_casts_and_auto_promotion(ma_context* ctx) {
    EnvGuard eg("MA_JIT", "1");
    jit_reset_for_test();

    // Test if_else & coalesce short-circuit error suppression (untaken 1/0 must NOT error!),
    // Kleene 3-valued AND/OR, is_null/is_valid, not, comparisons (-0.0 == +0.0, NaN != NaN),
    // and float/int/bool casts.
    std::vector<int64_t> ia = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<int64_t> ib = {2, 0, 5, 0, 10, 0, 7, 4};
    std::vector<uint8_t> iv_a = {0b10111011u}; // rows 2 and 6 null
    std::vector<float> fa = {-0.0f, std::numeric_limits<float>::quiet_NaN(), 1.5f, -2.5f, 0.0f, 3.25f, 4.0f, 5.0f};
    std::vector<float> fb = {+0.0f, std::numeric_limits<float>::quiet_NaN(), 1.5f, 2.5f, -0.0f, 1.0f, 9.0f, 5.0f};
    auto* cia = import_fixed(ctx, "l", "ia", ia, &iv_a);
    auto* cib = import_fixed(ctx, "l", "ib", ib);
    auto* cfa = import_fixed(ctx, "f", "fa", fa);
    auto* cfb = import_fixed(ctx, "f", "fb", fb);
    auto* tbl = make_table(ctx, {cia, cib, cfa, cfb}, 8);

    std::vector<ma_expr_node> nodes = {
        make_node(MA_EXPR_COLUMN, 0),                              // 0: ia (nullable)
        make_node(MA_EXPR_COLUMN, 1),                              // 1: ib (has zeros at 1,3,5)
        make_node(MA_EXPR_COLUMN, 2),                              // 2: fa
        make_node(MA_EXPR_COLUMN, 3),                              // 3: fb
        make_node(MA_EXPR_SCALAR_INT64, -1, -1, 0),                // 4: 0
        make_node(MA_EXPR_SCALAR_INT64, -1, -1, 99),               // 5: 99
        make_node(MA_EXPR_NE, 1, 4),                               // 6: ib != 0
        make_node(MA_EXPR_DIV, 0, 1),                              // 7: ia / ib (div0 at 1,3,5)
        make_node(MA_EXPR_IF_ELSE, 6, 7, 5),                       // 8: if ib!=0 then ia/ib else 99 (NO error!)
        make_node(MA_EXPR_COALESCE, 0, 5),                         // 9: coalesce(ia, 99)
        make_node(MA_EXPR_EQ, 2, 3),                               // 10: fa == fb (-0==+0 true, NaN==NaN false)
        make_node(MA_EXPR_NE, 2, 3),                               // 11: fa != fb (NaN!=NaN true)
        make_node(MA_EXPR_IS_NULL, 0),                             // 12: is_null(ia)
        make_node(MA_EXPR_IS_VALID, 0),                            // 13: is_valid(ia)
        make_node(MA_EXPR_GT, 0, 4),                               // 14: ia > 0 (null at 2,6)
        make_node(MA_EXPR_AND, 14, 10),                            // 15: Kleene AND (null & false == false!)
        make_node(MA_EXPR_OR, 14, 10),                             // 16: Kleene OR (null | true == true!)
        make_node(MA_EXPR_NOT, 11),                                // 17: not(fa != fb)
        make_node(MA_EXPR_CAST_INT32, 9),                          // 18: cast_i32(coalesce)
        make_node(MA_EXPR_CAST_FLOAT64, 18),                       // 19: cast_f64
        make_node(MA_EXPR_CAST_INT64, 19),                         // 20: cast_i64
        make_node(MA_EXPR_CAST_BOOL, 2),                           // 21: cast_bool(fa) (-0.0 -> false)
    };
    const std::vector<int64_t> outs = {8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21};
    const std::vector<const char*> names = {"o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "o9", "o10", "o11"};
    auto* r1 = run_project(ctx, tbl, nodes, outs, names, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    const uint64_t hb = jit_stats().cache_hits;
    auto* r2 = run_project(ctx, tbl, nodes, outs, names, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    CHECK(jit_stats().cache_hits == hb + 1);
    auto* rc = run_project(ctx, tbl, nodes, outs, names, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);

    auto check_i64 = [&](int64_t idx) {
        std::vector<uint8_t> gv, ev;
        const auto g = export_col<int64_t>(r2, idx, &gv);
        const auto e = export_col<int64_t>(rc, idx, &ev);
        CHECK(gv == ev);
        for (size_t i = 0; i < g.size(); ++i) if (ev[i]) CHECK(g[i] == e[i]);
    };
    auto check_bool = [&](int64_t idx) {
        ma_chunked_column *gc = nullptr, *ec = nullptr;
        ma_column *gm = nullptr, *em = nullptr;
        CHECK(ma_table_get_column(r2, idx, &gc) == MA_OK);
        CHECK(ma_table_get_column(rc, idx, &ec) == MA_OK);
        CHECK(ma_chunked_get_chunk(gc, 0, &gm) == MA_OK);
        CHECK(ma_chunked_get_chunk(ec, 0, &em) == MA_OK);
        ArrowArray ga{}, ea{}; ArrowSchema gs{}, es{};
        CHECK(ma_column_export(gm, &ga, &gs) == MA_OK);
        CHECK(ma_column_export(em, &ea, &es) == MA_OK);
        CHECK(ga.length == ea.length && ga.null_count == ea.null_count);
        for (int64_t i = 0; i < ga.length; ++i) {
            const bool gv = !ga.buffers[0] || ((static_cast<const uint8_t*>(ga.buffers[0])[i >> 3] >> (i & 7)) & 1u);
            const bool ev = !ea.buffers[0] || ((static_cast<const uint8_t*>(ea.buffers[0])[i >> 3] >> (i & 7)) & 1u);
            CHECK(gv == ev);
            if (ev) {
                const bool gb = (static_cast<const uint8_t*>(ga.buffers[1])[i >> 3] >> (i & 7)) & 1u;
                const bool eb = (static_cast<const uint8_t*>(ea.buffers[1])[i >> 3] >> (i & 7)) & 1u;
                CHECK(gb == eb);
            }
        }
        ga.release(&ga); gs.release(&gs); ea.release(&ea); es.release(&es);
        ma_column_release(gm); ma_column_release(em);
        ma_chunked_release(gc); ma_chunked_release(ec);
    };
    check_i64(0);
    check_i64(1);
    for (int64_t bi : {2, 3, 4, 5, 6, 7, 8, 11}) check_bool(bi);
    CHECK(export_col<int32_t>(r2, 9) == export_col<int32_t>(rc, 9));
    check_i64(10);

    // AUTO policy hook: nullable multi-op pure-f32 (not matched by S3-f32) enqueues async JIT
    // on Call #1 (running CPU with 0 stall) and promotes to GPU X1 PSO on Call #2!
    constexpr size_t BN = 600'000;
    std::vector<float> pa(BN, 1.5f), pb(BN, 2.25f);
    std::vector<uint8_t> pv((BN + 7) / 8, 0xffu);
    pv[0] &= 0xfeu;
    auto* cpa = import_fixed(ctx, "f", "pa", pa, &pv);
    auto* cpb = import_fixed(ctx, "f", "pb", pb);
    auto* ptbl = make_table(ctx, {cpa, cpb}, static_cast<int64_t>(BN));
    std::vector<ma_expr_node> pnodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_ADD, 0, 1),
        make_node(MA_EXPR_MUL, 2, 0),
        make_node(MA_EXPR_SUB, 3, 1),
        make_node(MA_EXPR_ADD, 4, 0),
    };
    auto gpu_ops = [&] {
        ma_execution_info info{};
        info.struct_size = sizeof(info);
        info.abi_version = MA_RUNTIME_ABI_VERSION;
        CHECK(ma_context_execution_info(ctx, &info) == MA_OK);
        return info.gpu_operations;
    };
    const uint64_t ops0 = gpu_ops();
    auto* ap1 = run_project(ctx, ptbl, pnodes, {5}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_AUTO);
    CHECK(gpu_ops() == ops0); // Call #1 ran CPU (0 ms compile stall) while enqueueing X1
    jit_wait_idle_for_test();
    const uint64_t h_auto = jit_stats().cache_hits;
    auto* ap2 = run_project(ctx, ptbl, pnodes, {5}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_AUTO);
    CHECK(gpu_ops() > ops0); // Call #2 promoted to GPU via X1 has_fast_f32_gpu_path!
    CHECK(jit_stats().cache_hits == h_auto + 1);
    std::vector<uint8_t> gv1, gv2;
    CHECK(export_col<uint32_t>(ap1, 0, &gv1)[1] == export_col<uint32_t>(ap2, 0, &gv2)[1]);
    CHECK(gv1[0] == 0u && gv2[0] == 0u);

    ma_table_release(r1); ma_table_release(r2); ma_table_release(rc);
    ma_table_release(ap1); ma_table_release(ap2);
    ma_table_release(tbl); ma_table_release(ptbl);
    ma_chunked_release(cia); ma_chunked_release(cib); ma_chunked_release(cfa); ma_chunked_release(cfb);
    ma_chunked_release(cpa); ma_chunked_release(cpb);

    // Multi-stage (> 64 insts) DAG: tests both nullable i64 and pure-f32 temp slot handoff
    // on Call #1 (Tier-2 fallback while compiling async) AND Call #2 (X1 JIT).
    constexpr size_t MN = 129;
    std::vector<float> mf(MN, 1.015625f);
    std::vector<int64_t> mi(MN, 3);
    std::vector<uint8_t> miv((MN + 7) / 8, 0xffu);
    miv[0] &= static_cast<uint8_t>(~(1u << 5)); // row 5 null
    auto* cmf = import_fixed(ctx, "f", "mf", mf);
    auto* cmi = import_fixed(ctx, "l", "mi", mi, &miv);
    auto* mtbl = make_table(ctx, {cmf, cmi}, static_cast<int64_t>(MN));
    std::vector<ma_expr_node> fnodes = {
        make_node(MA_EXPR_COLUMN, 0),
        make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(0.5)),
        make_node(MA_EXPR_CAST_FLOAT32, 1),
    };
    int64_t facc = 0;
    for (int step = 0; step < 72; ++step) {
        const auto next = static_cast<int64_t>(fnodes.size());
        fnodes.push_back(make_node((step & 1) ? MA_EXPR_SUB : MA_EXPR_ADD, facc, (step % 3 == 0) ? 0 : 2));
        facc = next;
    }
    auto* mf1 = run_project(ctx, mtbl, fnodes, {facc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    const uint64_t mh0 = jit_stats().cache_hits;
    auto* mf2 = run_project(ctx, mtbl, fnodes, {facc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    auto* mfc = run_project(ctx, mtbl, fnodes, {facc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);
    CHECK(jit_stats().cache_hits >= mh0 + 2); // 2 stages both hit JIT!
    CHECK(export_col<uint32_t>(mf1, 0) == export_col<uint32_t>(mfc, 0));
    CHECK(export_col<uint32_t>(mf2, 0) == export_col<uint32_t>(mfc, 0));

    std::vector<ma_expr_node> inodes2 = {
        make_node(MA_EXPR_COLUMN, 1),
        make_node(MA_EXPR_SCALAR_INT64, -1, -1, 1),
    };
    int64_t iacc = 0;
    for (int step = 0; step < 72; ++step) {
        const auto next = static_cast<int64_t>(inodes2.size());
        inodes2.push_back(make_node((step & 1) ? MA_EXPR_SUB : MA_EXPR_ADD, iacc, 1));
        iacc = next;
    }
    auto* mi1 = run_project(ctx, mtbl, inodes2, {iacc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    jit_wait_idle_for_test();
    const uint64_t mhi0 = jit_stats().cache_hits;
    auto* mi2 = run_project(ctx, mtbl, inodes2, {iacc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_GPU);
    auto* mic = run_project(ctx, mtbl, inodes2, {iacc}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_CPU);
    CHECK(jit_stats().cache_hits >= mhi0 + 2);
    std::vector<uint8_t> mv1, mv2, mvc;
    const auto mg1 = export_col<int64_t>(mi1, 0, &mv1);
    const auto mg2 = export_col<int64_t>(mi2, 0, &mv2);
    const auto mgc = export_col<int64_t>(mic, 0, &mvc);
    CHECK(mv1 == mvc && mv2 == mvc && mvc[5] == 0u);
    for (size_t i = 0; i < MN; ++i) {
        if (mvc[i]) CHECK(mg1[i] == mgc[i] && mg2[i] == mgc[i]);
    }
    ma_table_release(mf1); ma_table_release(mf2); ma_table_release(mfc);
    ma_table_release(mi1); ma_table_release(mi2); ma_table_release(mic);
    ma_table_release(mtbl); ma_chunked_release(cmf); ma_chunked_release(cmi);
    std::printf("  [PASS] test_ternary_coalesce_kleene_casts_and_auto_promotion\n");
}

void test_multistage_wrap_null_narrow_ints_and_cache_caps(ma_context* ctx) {
    EnvGuard eg("MA_JIT", "1");
    jit_reset_for_test();

    // 1. Regression: 2-stage wrap-mode expression with ONLY non-null 16B-aligned f32 inputs
    // where stage 0 synthesizes NULLs via integer DIV by zero (cast_int64 / cast_int64 -> f32).
    // Call #2 (X1 JIT) must preserve the temp slot validity bitmap identically to CPU and Call #1.
    {
        std::vector<float> fa = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
        std::vector<float> fb = {2.0f, 0.0f, 5.0f, 0.0f, 10.0f, 0.0f, 7.0f, 0.0f};
        auto* ca = import_fixed(ctx, "f", "a", fa);
        auto* cb = import_fixed(ctx, "f", "b", fb);
        auto* tbl = make_table(ctx, {ca, cb}, static_cast<int64_t>(fa.size()));
        std::vector<ma_expr_node> nodes = {
            make_node(MA_EXPR_COLUMN, 0),
            make_node(MA_EXPR_COLUMN, 1),
            make_node(MA_EXPR_CAST_INT64, 0),
            make_node(MA_EXPR_CAST_INT64, 1),
            make_node(MA_EXPR_DIV, 2, 3),
            make_node(MA_EXPR_CAST_FLOAT32, 4),
        };
        int64_t acc = 5;
        for (int i = 1; i <= 50; ++i) {
            const auto s64 = static_cast<int64_t>(nodes.size());
            nodes.push_back(make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(double(i))));
            const auto s32 = static_cast<int64_t>(nodes.size());
            nodes.push_back(make_node(MA_EXPR_CAST_FLOAT32, s64));
            const auto mul = static_cast<int64_t>(nodes.size());
            nodes.push_back(make_node(MA_EXPR_MUL, 0, s32));
            const auto add = static_cast<int64_t>(nodes.size());
            nodes.push_back(make_node(MA_EXPR_ADD, acc, mul));
            acc = add;
        }
        const auto isn = static_cast<int64_t>(nodes.size());
        nodes.push_back(make_node(MA_EXPR_IS_NULL, acc));

        auto* rc = run_project(ctx, tbl, nodes, {acc, isn}, {"out", "isn"}, MA_OVERFLOW_WRAP, MA_EXECUTION_CPU);
        auto* r1 = run_project(ctx, tbl, nodes, {acc, isn}, {"out", "isn"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        jit_wait_idle_for_test();
        const uint64_t h0 = jit_stats().cache_hits;
        auto* r2 = run_project(ctx, tbl, nodes, {acc, isn}, {"out", "isn"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        CHECK(jit_stats().cache_hits > h0);

        std::vector<uint8_t> vc, v1, v2;
        const auto oc = export_col<uint32_t>(rc, 0, &vc);
        const auto o1 = export_col<uint32_t>(r1, 0, &v1);
        const auto o2 = export_col<uint32_t>(r2, 0, &v2);
        CHECK(vc == v1 && vc == v2);
        for (size_t i = 0; i < fa.size(); ++i) {
            CHECK(vc[i] == ((i & 1u) == 0u ? 1u : 0u));
            if (vc[i]) CHECK(o1[i] == oc[i] && o2[i] == oc[i]);
        }
        ma_table_release(rc); ma_table_release(r1); ma_table_release(r2);
        ma_table_release(tbl); ma_chunked_release(ca); ma_chunked_release(cb);
    }

    // 2. AUTO policy must not enqueue async XPC compiles for tiny rows or f64-math expressions.
    {
        jit_reset_for_test();
        std::vector<float> fa(16, 1.5f), fb(16, 2.5f);
        auto* ca = import_fixed(ctx, "f", "a", fa);
        auto* cb = import_fixed(ctx, "f", "b", fb);
        auto* tbl = make_table(ctx, {ca, cb}, 16);
        std::vector<ma_expr_node> nodes = {
            make_node(MA_EXPR_COLUMN, 0),
            make_node(MA_EXPR_COLUMN, 1),
            make_node(MA_EXPR_ADD, 0, 1),
            make_node(MA_EXPR_MUL, 2, 0),
            make_node(MA_EXPR_SUB, 3, 1),
        };
        auto* rt = run_project(ctx, tbl, nodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_AUTO);
        CHECK(jit_stats().compiles_enqueued == 0);
        ma_table_release(rt);
        ma_table_release(tbl); ma_chunked_release(ca); ma_chunked_release(cb);

        constexpr size_t BN = 300'000;
        std::vector<float> ba(BN, 1.5f);
        auto* cba = import_fixed(ctx, "f", "a", ba);
        auto* btbl = make_table(ctx, {cba}, static_cast<int64_t>(BN));
        std::vector<ma_expr_node> f64_nodes = {
            make_node(MA_EXPR_COLUMN, 0),
            make_node(MA_EXPR_SCALAR_FLOAT64, -1, -1, std::bit_cast<uint64_t>(2.0)),
            make_node(MA_EXPR_MUL, 0, 1),
            make_node(MA_EXPR_ADD, 2, 1),
            make_node(MA_EXPR_SUB, 3, 1),
        };
        auto* rf = run_project(ctx, btbl, f64_nodes, {4}, {"z"}, MA_OVERFLOW_CHECKED, MA_EXECUTION_AUTO);
        CHECK(jit_stats().compiles_enqueued == 0);
        ma_table_release(rf);
        ma_table_release(btbl); ma_chunked_release(cba);
    }

    // 3. Narrow signed/unsigned integer INT_MIN / -1 (checked & wrap) and u64 > INT64_MAX hit JIT.
    {
        jit_reset_for_test();
        std::vector<int8_t> i8a = {-128, -10, 0, 127};
        std::vector<int8_t> i8b = {-1, 3, 1, 1};
        auto* c8a = import_fixed(ctx, "c", "a", i8a);
        auto* c8b = import_fixed(ctx, "c", "b", i8b);
        auto* t8 = make_table(ctx, {c8a, c8b}, 4);
        std::vector<ma_expr_node> dnodes = {
            make_node(MA_EXPR_COLUMN, 0),
            make_node(MA_EXPR_COLUMN, 1),
            make_node(MA_EXPR_DIV, 0, 1),
            make_node(MA_EXPR_ADD, 2, 1),
        };
        auto* w1 = run_project(ctx, t8, dnodes, {3}, {"z"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        jit_wait_idle_for_test();
        const uint64_t h0 = jit_stats().cache_hits;
        auto* w2 = run_project(ctx, t8, dnodes, {3}, {"z"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        auto* wc = run_project(ctx, t8, dnodes, {3}, {"z"}, MA_OVERFLOW_WRAP, MA_EXECUTION_CPU);
        CHECK(jit_stats().cache_hits == h0 + 1);
        CHECK(export_col<int8_t>(w1, 0) == export_col<int8_t>(wc, 0));
        CHECK(export_col<int8_t>(w2, 0) == export_col<int8_t>(wc, 0));
        ma_table_release(w1); ma_table_release(w2); ma_table_release(wc);

        // Checked INT8_MIN / -1 -> MA_EOVERFLOW on both Call #1 and JIT Call #2.
        ma_project_options popts{};
        popts.struct_size = sizeof(popts);
        popts.abi_version = MA_ARROW_ABI_VERSION;
        popts.overflow_mode = MA_OVERFLOW_CHECKED;
        const int64_t root = 3;
        const char* nm = "z";
        ma_table* err_out = nullptr;
        CHECK(ma_table_project(ctx, t8, dnodes.data(), 4, &root, &nm, 1, &popts, MA_EXECUTION_GPU, &err_out) ==
              MA_EOVERFLOW);
        jit_wait_idle_for_test();
        const uint64_t h1 = jit_stats().cache_hits;
        CHECK(ma_table_project(ctx, t8, dnodes.data(), 4, &root, &nm, 1, &popts, MA_EXECUTION_GPU, &err_out) ==
              MA_EOVERFLOW);
        CHECK(jit_stats().cache_hits == h1 + 1);
        ma_table_release(t8); ma_chunked_release(c8a); ma_chunked_release(c8b);

        // u64 > INT64_MAX comparison + checked cast_int64 overflow.
        std::vector<uint64_t> u64a = {0ull, (1ull << 63) + 5ull, UINT64_MAX, 42ull};
        std::vector<uint64_t> u64b = {1ull, (1ull << 63) - 1ull, UINT64_MAX, 42ull};
        auto* cua = import_fixed(ctx, "L", "a", u64a);
        auto* cub = import_fixed(ctx, "L", "b", u64b);
        auto* tu = make_table(ctx, {cua, cub}, 4);
        std::vector<ma_expr_node> unodes = {
            make_node(MA_EXPR_COLUMN, 0),
            make_node(MA_EXPR_COLUMN, 1),
            make_node(MA_EXPR_GT, 0, 1),
            make_node(MA_EXPR_CAST_INT64, 0),
        };
        auto* u1 = run_project(ctx, tu, unodes, {2, 3}, {"gt", "c64"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        jit_wait_idle_for_test();
        const uint64_t hu = jit_stats().cache_hits;
        auto* u2 = run_project(ctx, tu, unodes, {2, 3}, {"gt", "c64"}, MA_OVERFLOW_WRAP, MA_EXECUTION_GPU);
        auto* uc = run_project(ctx, tu, unodes, {2, 3}, {"gt", "c64"}, MA_OVERFLOW_WRAP, MA_EXECUTION_CPU);
        CHECK(jit_stats().cache_hits == hu + 1);
        CHECK(export_col<int64_t>(u2, 1) == export_col<int64_t>(uc, 1));
        ma_table_release(u1); ma_table_release(u2); ma_table_release(uc);
        const int64_t uroot = 3;
        CHECK(ma_table_project(ctx, tu, unodes.data(), 4, &uroot, &nm, 1, &popts, MA_EXECUTION_GPU, &err_out) ==
              MA_EOVERFLOW);
        jit_wait_idle_for_test();
        CHECK(ma_table_project(ctx, tu, unodes.data(), 4, &uroot, &nm, 1, &popts, MA_EXECUTION_GPU, &err_out) ==
              MA_EOVERFLOW);
        ma_table_release(tu); ma_chunked_release(cua); ma_chunked_release(cub);
    }

    // 4. kJitMaxLits (> 64 scalar literals) rejection in jit_describe_stage.
    {
        std::vector<JitInputMeta> in_m = {{MA_PTYPE_I64, false, true}};
        std::vector<JitOutputMeta> out_m = {{0u, MA_PTYPE_I64, 0u, false, false, true}};
        std::vector<JitFoldedInst> linsts;
        for (uint32_t i = 0; i < 65u; ++i) {
            linsts.push_back({i, MA_POP_SCALAR_I64, 0u, 0u, 0u, 0u, MA_PTYPE_I64, 0u, 0u, 0u, true});
        }
        JitStageDesc d{};
        CHECK(!jit_describe_stage(0u, false, false, in_m, out_m, linsts, d));
    }

    // 5. Bounded pending cap (kJitMaxPending == 8) drop-on-full & LRU eviction (> kJitMaxCacheEntries == 256).
    {
        jit_reset_for_test();
        auto make_distinct_desc = [](uint32_t tag) {
            std::vector<JitInputMeta> in_m = {{MA_PTYPE_F32, false, true}};
            std::vector<JitOutputMeta> out_m = {{1u, MA_PTYPE_F32, 0u, false, false, true}};
            // Encode 9 bits of `tag` as ADD vs SUB sequence -> 512 distinct tiny structural SHA-256 hashes.
            std::vector<JitFoldedInst> insts;
            insts.push_back({0u, MA_POP_COLUMN, 0u, 0u, 0u, 0u, MA_PTYPE_F32, 0u, 0u, 0u, true});
            insts.push_back({0u, MA_POP_ADD, 1u, 0u, 0u, 0u, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0u, true});
            for (uint32_t bit = 0; bit < 9u; ++bit) {
                const uint32_t op = ((tag >> bit) & 1u) ? MA_POP_SUB : MA_POP_ADD;
                insts.push_back({0u, op, 1u, 1u, 0u, 0u, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0u, true});
            }
            JitStageDesc d{};
            CHECK(jit_describe_stage(0u, false, false, in_m, out_m, insts, d));
            return d;
        };

        // Burst enqueue uncached shaders without waiting to reliably trigger drop-on-full
        // (pending_count capped at kJitMaxPending = 8) even when macOS MTLCompilerService
        // already cached the fixed 9-bit LRU descriptors from a prior test invocation.
        const uint64_t burst_nonce =
            (static_cast<uint64_t>(::getpid()) << 24) ^
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        auto make_uncached_desc = [&](uint32_t idx) {
            std::vector<JitInputMeta> in_m = {{MA_PTYPE_F32, false, true}};
            std::vector<JitOutputMeta> out_m = {{1u, MA_PTYPE_F32, 0u, false, false, true}};
            std::vector<JitFoldedInst> insts;
            insts.push_back({0u, MA_POP_COLUMN, 0u, 0u, 0u, 0u, MA_PTYPE_F32, 0u, 0u, 0u, true});
            insts.push_back({0u, MA_POP_ADD, 1u, 0u, 0u, 0u, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0u, true});
            const uint64_t sig = burst_nonce ^ (uint64_t{idx} * 0x9e3779b97f4a7c15ull);
            for (uint32_t bit = 0; bit < 32u; ++bit) {
                const uint32_t sel = static_cast<uint32_t>((sig >> (bit * 2u)) & 3u);
                const uint32_t op = (sel == 0u) ? MA_POP_ADD : (sel == 1u) ? MA_POP_SUB : MA_POP_MUL;
                insts.push_back({0u, op, 1u, 1u, 0u, 0u, MA_PTYPE_F32, MA_PTYPE_F32, MA_PTYPE_F32, 0u, true});
            }
            JitStageDesc d{};
            CHECK(jit_describe_stage(0u, false, false, in_m, out_m, insts, d));
            return d;
        };
        for (uint32_t i = 0; i < 40u; ++i) {
            (void)jit_lookup_or_enqueue(make_uncached_desc(i), true);
        }
        const JitStats burst = jit_stats();
        CHECK(burst.dropped_pending > 0);
        jit_wait_idle_for_test();
        jit_reset_for_test();

        // Populate 262 distinct entries draining between batches to exercise LRU eviction (> 256).
        for (uint32_t i = 0; i < 262u; ++i) {
            (void)jit_lookup_or_enqueue(make_distinct_desc(i), true);
            if ((i + 1u) % kJitMaxPending == 0u) jit_wait_idle_for_test();
        }
        jit_wait_idle_for_test();
        const JitStats after = jit_stats();
        CHECK(after.cache_size <= kJitMaxCacheEntries);
        CHECK(after.evictions >= 6u);
        CHECK(after.pending_count == 0u);
    }
    std::printf("  [PASS] test_multistage_wrap_null_narrow_ints_and_cache_caps\n");
}

} // namespace

int main() {
    ma_context* ctx = make_metal_context();
    test_default_off_and_source_invariants(ctx);
    test_fma_non_contraction(ctx);
    test_literal_independence_and_complex_dags(ctx);
    test_auto_thresholds(ctx);
    test_ternary_coalesce_kleene_casts_and_auto_promotion(ctx);
    test_multistage_wrap_null_narrow_ints_and_cache_caps(ctx);
    test_concurrent_dispatch_and_fork_guard(ctx);
    ma_context_release(ctx);
    std::printf("All Wave 3D X1 JIT tests passed!\n");
    return 0;
}
