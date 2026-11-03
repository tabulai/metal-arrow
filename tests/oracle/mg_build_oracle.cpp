// metal-graph's own Graph::build as an out-of-process oracle for the CSR
// construction composition (ADR 0006). Linked from metal-graph's static mgcore
// by build_mg_oracle.sh; metal-arrow never links metal-graph.
//
// stdin:  u64 n_edges, u32 V, u32 directed, u32 weighted, u32 src[n],
//         u32 dst[n], f32 weights[n] (when weighted).
// stdout: u32 status (0 built), then a u32-length message on failure, or
//         named arrays: u32 name length, name, u64 count, u32 element size,
//         bytes. Scalars are one-element u64 arrays. Timings and the process
//         footprint are reported too: build_ns (Graph::build) and in_ns (the
//         lazy IN orientation), one entry per build, and footprint_peak_delta
//         (bytes above the footprint before the first build).
// MA_MG_ORACLE_REPS builds that many times, releasing each graph before the
// next; the arrays come from the last build.
#include "graph/graph.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach.h>
#include <string>
#include <vector>

namespace {
template<class T> void read_all(T* data, size_t count) {
    if (count && std::fread(data, sizeof(T), count, stdin) != count) {
        std::fprintf(stderr, "short input\n");
        std::exit(2);
    }
}
void emit(const char* name, const void* data, uint64_t count, uint32_t size) {
    const uint32_t length = static_cast<uint32_t>(std::strlen(name));
    std::fwrite(&length, 4, 1, stdout);
    std::fwrite(name, 1, length, stdout);
    std::fwrite(&count, 8, 1, stdout);
    std::fwrite(&size, 4, 1, stdout);
    if (count) std::fwrite(data, size, count, stdout);
}
void scalar(const char* name, uint64_t value) { emit(name, &value, 1, 8); }
// metal-graph buffers hold at least 4 bytes: emit logical lengths only.
void orientation(const char* prefix, const mg::Orientation& o, uint32_t V, bool weighted, bool orig) {
    const std::string p = prefix;
    emit((p + "row_offsets").c_str(), o.row_offsets->as<uint32_t>(), uint64_t(V) + 1, 4);
    emit((p + "col_indices").c_str(), o.e_stored ? o.col_indices->as<uint32_t>() : nullptr, o.e_stored, 4);
    if (weighted) emit((p + "weights").c_str(), o.e_stored ? o.weights->as<float>() : nullptr, o.e_stored, 4);
    if (orig) emit((p + "edge_orig").c_str(), o.e_stored ? o.edge_orig->as<uint32_t>() : nullptr, o.e_stored, 4);
}
template<class T> void vector(const char* name, const std::vector<T>& values) {
    emit(name, values.data(), values.size(), sizeof(T));
}
struct Footprint {
    uint64_t now, peak;
};
Footprint footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        return {0, 0};
    return {info.phys_footprint, static_cast<uint64_t>(info.ledger_phys_footprint_peak)};
}
uint64_t since(std::chrono::steady_clock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}
} // namespace

int main() {
    setenv("MG_FORCE_CPU", "1", 1); // before metal-graph's runtime first initializes
    uint64_t n = 0;
    uint32_t V = 0, directed = 0, weighted = 0;
    read_all(&n, 1);
    read_all(&V, 1);
    read_all(&directed, 1);
    read_all(&weighted, 1);
    std::vector<uint32_t> src(n), dst(n);
    std::vector<float> w(weighted ? n : 0);
    read_all(src.data(), n);
    read_all(dst.data(), n);
    read_all(w.data(), w.size());
    try {
        const char* text = std::getenv("MA_MG_ORACLE_REPS");
        const int reps = text ? std::max(1, std::atoi(text)) : 1;
        std::vector<uint64_t> build_ns, in_ns;
        std::shared_ptr<mg::Graph> g;
        const Footprint before = footprint();
        for (int rep = 0; rep < reps; ++rep) {
            g.reset();
            auto start = std::chrono::steady_clock::now();
            g = mg::Graph::build(src.data(), dst.data(), weighted ? w.data() : nullptr, n, V, directed != 0);
            build_ns.push_back(since(start));
            start = std::chrono::steady_clock::now();
            g->orientation(mg::Dir::in);
            in_ns.push_back(since(start));
        }
        const Footprint after = footprint();
        const mg::Orientation& in = g->orientation(mg::Dir::in);
        const uint32_t ok = 0;
        std::fwrite(&ok, 4, 1, stdout);
        scalar("V", g->V);
        scalar("E_input", g->E_input);
        scalar("stored_edges", g->stored_edges());
        vector("canon_of_user", g->canon_of_user);
        vector("user_of_canon", g->user_of_canon);
        vector("edges_src_canon", g->edges_src_canon());
        vector("edges_dst_canon", g->edges_dst_canon());
        vector("edges_orig_id", g->edges_orig_id());
        orientation("out_", g->orientation(mg::Dir::out), V, weighted, true);
        if (directed) orientation("in_", in, V, weighted, false);
        vector("build_ns", build_ns);
        vector("in_ns", in_ns);
        scalar("footprint_peak_delta", after.peak > before.now ? after.peak - before.now : 0);
    } catch (const std::exception& error) {
        const uint32_t failed = 1, length = static_cast<uint32_t>(std::strlen(error.what()));
        std::fwrite(&failed, 4, 1, stdout);
        std::fwrite(&length, 4, 1, stdout);
        std::fwrite(error.what(), 1, length, stdout);
    }
    return 0;
}
