// ABI conformance: the status each public options and info struct returns today
// for a short struct_size, an unknown abi_version, unknown flag bits, nonzero
// reserved fields and out-of-range enum values, through every entry point that
// reads it. docs/s1/abi-conventions.md sets the rule for new entry points: a
// short struct is MA_EINVAL; an unknown version, flag bit, reserved field or
// enum value is MA_ENOTSUP, so callers can probe for support; an invalid
// combination is MA_EINVAL. Structs that predate the rule keep MA_EINVAL and
// are allowlisted there. Changing a status pinned here is an ABI change.
//
// Each probe changes one field of a struct the entry point accepts, so the
// valid baseline (MA_OK) shows that field alone decides. A rejection must
// leave outputs and inputs unchanged, leak nothing and record a diagnostic.
// Entry points that take ma_execution run in CPU, AUTO and GPU modes. The
// context has CPU storage, so a CPU-only build runs every probe: a valid
// forced-GPU call is MA_ENOTSUP, and each struct rejection equals the CPU's,
// diagnostic included, because struct checks precede the GPU capability check,
// except in entry points without a GPU route, which refuse GPU execution
// before reading their options. Run with --table to print every probe.
//
// Today's statuses ("-": no such field; "ignored": output-only, not read):
//
//   struct                     short   version  flags    reserved  enum and value fields
//   Legacy MA_EINVAL:
//   ma_context_options         EINVAL  EINVAL   EINVAL   EINVAL    storage_kind EINVAL; memory_limit_bytes 0
//                                                                  or external > limit EINVAL
//   ma_arrow_import_options    EINVAL  EINVAL   EINVAL   EINVAL    copy_policy EINVAL; max_rows < 0 EINVAL
//   ma_factorize_options       EINVAL  EINVAL   EINVAL   EINVAL    order, null_policy, float_equivalence
//                                                                  EINVAL; SENTINEL when encoding EINVAL
//   ma_sort_key                -       -        -        EINVAL    order EINVAL
//   ma_memory_info             EINVAL  EINVAL   -        ignored   -
//   ma_execution_info          EINVAL  EINVAL   -        ignored   -
//   ma_column_info             EINVAL  EINVAL   -        -         -
//   ma_chunked_info            EINVAL  EINVAL   -        -         -
//   ma_table_info              EINVAL  EINVAL   -        -         -
//   Unknown version, flags and reserved fields -> MA_ENOTSUP:
//   ma_buffer_view             EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   kind ENOTSUP
//   ma_predicate_options       EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   op ENOTSUP; scalar out of range EINVAL
//   ma_expr_node               EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   op ENOTSUP; bad child/scalar EINVAL
//   ma_project_options         EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   overflow_mode ENOTSUP
//   ma_top_k_options           EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   group_order, null_placement, float_equivalence
//                                                                  ENOTSUP; k < 0 EINVAL
//   ma_agg_spec                EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   op ENOTSUP; bad column/aux_column EINVAL
//   ma_group_aggregate_options EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   order, overflow_mode, float_equivalence ENOTSUP
//   ma_join_options            EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   kind, null_keys, uniqueness ENOTSUP
//   ma_fixed_width_view        EINVAL  ENOTSUP  -        ENOTSUP   byte_width outside 1,2,4,8,16 ENOTSUP
//                                                                  (take indices: EINVAL); a supported width
//                                                                  the argument refuses EINVAL
//   ma_host_view               EINVAL  ENOTSUP  -        ENOTSUP   byte_width, value_class ENOTSUP; a class
//                                                                  the route refuses ENOTSUP
//   ma_host_scan_options       EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   overflow other than WRAP ENOTSUP
//   ma_host_rank_options       EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   method ENOTSUP
//   ma_coo_to_csr_options      EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   offset_width, position_width EINVAL
//   ma_segment_reduce_options  EINVAL  ENOTSUP  ENOTSUP  ENOTSUP   op, value_type EINVAL (legacy enums);
//                                                                  value_type of another width EINVAL;
//                                                                  float MIN/MAX ENOTSUP
//
// Also pinned: NULL import and factorize options select the defaults, while
// NULL context, CSR or segment options, a NULL buffer view and a NULL required
// fixed-width view are MA_EINVAL. A struct_size beyond today's struct (zero
// tail) is accepted; info structs then report today's struct_size and write
// nothing past it. Scalar enum arguments (execution, copy policy, sort order,
// null placement, null selection) are legacy MA_EINVAL.
#include "ma_arrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s failed line %d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
bool print_table = false;
uint64_t probes = 0, calls = 0;

const char* status_name(ma_status status) {
    switch (status) {
    case MA_OK: return "MA_OK";
    case MA_EINVAL: return "MA_EINVAL";
    case MA_ENOTSUP: return "MA_ENOTSUP";
    case MA_EOVERFLOW: return "MA_EOVERFLOW";
    case MA_EOOM: return "MA_EOOM";
    case MA_ETIMEOUT: return "MA_ETIMEOUT";
    case MA_EBACKEND: return "MA_EBACKEND";
    case MA_ESTATE: return "MA_ESTATE";
    }
    return "unknown status";
}
const char* mode_name(ma_execution mode) {
    return mode == MA_EXECUTION_CPU ? "CPU" : mode == MA_EXECUTION_AUTO ? "AUTO" : "GPU";
}
ma_memory_info memory(ma_context* context) {
    ma_memory_info info{};
    info.struct_size = sizeof(info);
    info.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &info) == MA_OK);
    return info;
}
std::string diagnostic(ma_context* context) {
    char text[512];
    CHECK(ma_context_error_copy(context, text, sizeof(text)) == MA_OK);
    return text;
}

// An entry point under test. context: where a call records its diagnostic and
// charges storage (null when it has none). execution: it takes ma_execution.
// gpu_route: forced GPU passes the struct checks to the GPU capability check;
// otherwise the entry point refuses GPU execution before reading its options.
struct Entry {
    const char* name;
    ma_context* context;
    bool execution;
    bool gpu_route;
};

// One probe through every execution mode the entry point takes; expected is
// the CPU and AUTO status. call(mode) returns the status and releases whatever
// a successful call produced. A rejection that AUTO or GPU shares with the CPU
// carries the CPU's diagnostic too, so a struct check that moved behind the
// GPU capability check cannot hide behind an equal MA_ENOTSUP.
void probe(const Entry& entry, const char* what, ma_status expected,
           const std::function<ma_status(ma_execution)>& call) {
    ++probes;
    const ma_execution modes[] = {MA_EXECUTION_CPU, MA_EXECUTION_AUTO, MA_EXECUTION_GPU};
    std::string cpu_message;
    for (size_t index = 0; index < (entry.execution ? std::size(modes) : 1); ++index) {
        const ma_execution mode = modes[index];
        // CPU storage: forced GPU stops at the capability check unless a struct check failed first.
        const bool shared = mode != MA_EXECUTION_GPU || (expected != MA_OK && entry.gpu_route);
        const ma_status want = shared ? expected : MA_ENOTSUP;
        const ma_memory_info before = entry.context ? memory(entry.context) : ma_memory_info{};
        const ma_status got = call(mode);
        ++calls;
        const std::string message = entry.context && got != MA_OK ? diagnostic(entry.context) : std::string();
        if (got != want) {
            std::fprintf(stderr, "%s, %s, %s execution: got %s '%s', expected %s\n", entry.name, what,
                         mode_name(mode), status_name(got), message.c_str(), status_name(want));
            std::abort();
        }
        if (index == 0) cpu_message = message;
        else if (shared && message != cpu_message) {
            std::fprintf(stderr, "%s, %s, %s execution: diagnostic '%s' differs from the CPU's '%s'\n", entry.name,
                         what, mode_name(mode), message.c_str(), cpu_message.c_str());
            std::abort();
        }
        if (entry.context) {
            const ma_memory_info after = memory(entry.context);
            CHECK(after.owned_bytes == before.owned_bytes && after.borrowed_bytes == before.borrowed_bytes);
            CHECK(after.allocation_count == before.allocation_count && after.reserved_bytes == 0);
            CHECK(got == MA_OK || !message.empty());
        }
        if (print_table && index == 0)
            std::printf("%-32s %-36s %-10s %s\n", entry.name, what, status_name(got), message.c_str());
    }
}

// Output storage holding a marker byte, which a failed call must leave intact.
template<class T> struct Out {
    T value;
    Out() { std::memset(static_cast<void*>(&value), 0x5a, sizeof(T)); }
    bool untouched() const {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
        return std::all_of(bytes, bytes + sizeof(T), [](unsigned char byte) { return byte == 0x5a; });
    }
};
void release(ma_context* value) { ma_context_release(value); }
void release(ma_buffer* value) { ma_buffer_release(value); }
void release(ma_column* value) { ma_column_release(value); }
void release(ma_chunked_column* value) { ma_chunked_release(value); }
void release(ma_table* value) { ma_table_release(value); }
void release(const ma_import_result& value) { ma_buffer_release(value.buffer); }
void release(const ma_fixed_width_result& value) {
    ma_buffer_release(value.values);
    ma_buffer_release(value.validity);
}
void release(const ma_sort_pairs_result& value) {
    ma_buffer_release(value.keys);
    ma_buffer_release(value.values);
}
void release(const ma_coo_result& value) {
    for (auto* buffer : {value.rows, value.columns, value.values, value.ids}) ma_buffer_release(buffer);
}
void release(const ma_csr_result& value) {
    for (auto* buffer : {value.offsets, value.columns, value.values, value.positions}) ma_buffer_release(buffer);
}
void release(const ma_factorize_result& value) {
    for (auto* column : {value.codes, value.uniques, value.representatives}) ma_column_release(column);
}
void release(const ma_table_factorize_result& value) {
    ma_column_release(value.codes);
    ma_table_release(value.uniques);
    ma_column_release(value.representatives);
}
void release(const ma_join_indexers_result& value) {
    ma_column_release(value.left_indices);
    ma_column_release(value.right_indices);
}
// Runs call(&output): a successful result is released, a failure must have
// left the output alone.
template<class T, class Call> ma_status produce(Call&& call) {
    Out<T> out;
    const ma_status status = call(&out.value);
    if (status == MA_OK) release(out.value);
    else CHECK(out.untouched());
    return status;
}

// A struct followed by a tail its struct_size may claim.
template<class T> struct Padded {
    T value;
    unsigned char tail[16];
};
// One field of the valid struct changed; call(&struct, mode) runs the entry point.
template<class T, class Change, class Call>
void changed(const Entry& entry, const char* what, ma_status expected, const T& valid, Change&& change, Call&& call) {
    T value = valid;
    change(value);
    probe(entry, what, expected, [&](ma_execution mode) { return call(&value, mode); });
}
// The size-tag cases every input struct shares.
template<class T, class Call>
void tag_probes(const Entry& entry, const T& valid, uint32_t version, ma_status null_status, ma_status version_status,
                Call&& call) {
    probe(entry, "valid", MA_OK, [&](ma_execution mode) { return call(&valid, mode); });
    probe(entry, "NULL", null_status, [&](ma_execution mode) { return call(static_cast<const T*>(nullptr), mode); });
    changed(entry, "struct_size - 1", MA_EINVAL, valid, [](T& v) { v.struct_size = sizeof(T) - 1; }, call);
    changed(entry, "struct_size 0", MA_EINVAL, valid, [](T& v) { v.struct_size = 0; }, call);
    changed(entry, "abi_version 0", version_status, valid, [](T& v) { v.abi_version = 0; }, call);
    changed(entry, "abi_version + 1", version_status, valid, [&](T& v) { v.abi_version = version + 1; }, call);
    Padded<T> padded{};
    padded.value = valid;
    padded.value.struct_size = sizeof(padded);
    probe(entry, "struct_size + 16, zero tail", MA_OK, [&](ma_execution mode) { return call(&padded.value, mode); });
}
// An info struct: the caller sets struct_size and abi_version and the call
// fills in the rest. A rejection writes nothing; success reports today's
// struct_size and writes nothing past it. The marker bytes every output field
// starts with show that output-only fields, reserved ones included, are not read.
template<class T, class Get> void info_probes(const Entry& entry, uint32_t version, Get&& get) {
    const auto run = [&](const char* what, ma_status expected, bool null, uint32_t size, uint32_t abi) {
        probe(entry, what, expected, [&](ma_execution) {
            Padded<T> block;
            std::memset(static_cast<void*>(&block), 0x5a, sizeof(block));
            block.value.struct_size = size;
            block.value.abi_version = abi;
            unsigned char before[sizeof(block)];
            std::memcpy(before, &block, sizeof(block));
            const ma_status status = get(null ? nullptr : &block.value);
            if (status != MA_OK) {
                CHECK(std::memcmp(before, &block, sizeof(block)) == 0);
            } else {
                CHECK(block.value.struct_size == sizeof(T) && block.value.abi_version == version);
                CHECK(std::memcmp(before + offsetof(Padded<T>, tail), block.tail, sizeof(block.tail)) == 0);
            }
            return status;
        });
    };
    run("valid, output fields 0x5a", MA_OK, false, sizeof(T), version);
    run("NULL", MA_EINVAL, true, sizeof(T), version);
    run("struct_size - 1", MA_EINVAL, false, sizeof(T) - 1, version);
    run("struct_size 0", MA_EINVAL, false, 0, version);
    run("abi_version 0", MA_EINVAL, false, sizeof(T), 0);
    run("abi_version + 1", MA_EINVAL, false, sizeof(T), version + 1);
    run("struct_size + 16", MA_OK, false, sizeof(Padded<T>), version);
}

// Host bytes copied into the context, viewed as one fixed-width array.
struct Buffer {
    ma_buffer* handle = nullptr;
    uint64_t length;
    uint32_t width;
    template<class T> Buffer(ma_context* context, const std::vector<T>& values)
        : length(values.size()), width(sizeof(T)) {
        CHECK(ma_buffer_copy_from_host(context, values.data(), values.size() * sizeof(T), &handle) == MA_OK);
    }
    ~Buffer() { ma_buffer_release(handle); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ma_fixed_width_view view() const {
        ma_fixed_width_view result{};
        result.struct_size = sizeof(result);
        result.abi_version = MA_RUNTIME_ABI_VERSION;
        result.values = handle;
        result.length = length;
        result.byte_width = width;
        return result;
    }
};

// A borrowed Arrow array without nulls; import snapshots it. Success consumes
// both roots (release becomes NULL); failure leaves them with the caller.
struct Producer {
    ArrowSchema schema{};
    ArrowArray array{};
    const void* buffers[2];
    Producer(const char* format, const void* values, int64_t length) : buffers{nullptr, values} {
        schema.format = format;
        schema.name = "key";
        schema.flags = ARROW_FLAG_NULLABLE;
        schema.release = [](ArrowSchema* self) { self->release = nullptr; };
        array.length = length;
        array.n_buffers = 2;
        array.buffers = buffers;
        array.release = [](ArrowArray* self) { self->release = nullptr; };
    }
    ~Producer() {
        if (array.release) array.release(&array);
        if (schema.release) schema.release(&schema);
    }
    Producer(const Producer&) = delete;
    Producer& operator=(const Producer&) = delete;
};
const int32_t key_values[] = {7, 5, 7};
const uint8_t mask_bits[] = {0x05}; // true, false, true

ma_column* import_column(ma_context* context, const char* format, const void* values) {
    Producer producer(format, values, 3);
    ma_column* result = nullptr;
    CHECK(ma_column_import(context, &producer.array, &producer.schema, nullptr, &result) == MA_OK);
    return result;
}

struct Fixtures {
    ma_context* ctx;
    Buffer keys{ctx, std::vector<uint32_t>{3, 1, 2}};        // unsigned and segment keys
    Buffer values{ctx, std::vector<int32_t>{10, 20, 30}};    // payloads and segment values
    Buffer indices{ctx, std::vector<int64_t>{0, 2}};         // int64 take and uint64 gather indices
    Buffer permutation{ctx, std::vector<uint32_t>{2, 0, 1}};
    Buffer rows{ctx, std::vector<uint32_t>{0, 1, 2}};        // COO rows and CSR row keys, < 3
    Buffer columns{ctx, std::vector<uint32_t>{1, 2, 0}};
    Buffer offsets{ctx, std::vector<uint64_t>{0, 2, 3}};     // two segments
    ma_column* key_column = import_column(ctx, "i", key_values);
    ma_column* mask = import_column(ctx, "b", mask_bits);
    ma_chunked_column* chunked = nullptr;                    // key_column as one chunk
    ma_table* table = nullptr;                               // one field: chunked
    ma_buffer_view exported{};                               // a live descriptor of keys

    explicit Fixtures(ma_context* context) : ctx(context) {
        ArrowSchema field{};
        CHECK(ma_column_export_schema(key_column, &field) == MA_OK);
        CHECK(ma_chunked_create(ctx, &field, &key_column, 1, &chunked) == MA_OK);
        ArrowSchema* children[] = {&field};
        ArrowSchema root{};
        root.format = "+s";
        root.n_children = 1;
        root.children = children;
        root.release = [](ArrowSchema* self) { self->release = nullptr; };
        CHECK(ma_table_create(ctx, &root, &chunked, 1, 3, &table) == MA_OK);
        field.release(&field);
        CHECK(ma_buffer_export(keys.handle, &exported) == MA_OK);
    }
    ~Fixtures() {
        exported.release(exported.owner);
        ma_table_release(table);
        ma_chunked_release(chunked);
        ma_column_release(mask);
        ma_column_release(key_column);
    }
    Fixtures(const Fixtures&) = delete;
    Fixtures& operator=(const Fixtures&) = delete;
};

void context_options() {
    const Entry entry{"ma_context_create", nullptr, false, false};
    ma_context_options valid{};
    valid.struct_size = sizeof(valid);
    valid.abi_version = MA_RUNTIME_ABI_VERSION;
    valid.storage_kind = MA_BUFFER_CPU;
    valid.memory_limit_bytes = 1 << 20;
    const auto call = [](const ma_context_options* options, ma_execution) {
        return produce<ma_context*>([&](ma_context** out) { return ma_context_create(options, out); });
    };
    using T = ma_context_options;
    tag_probes(entry, valid, MA_RUNTIME_ABI_VERSION, MA_EINVAL, MA_EINVAL, call);
    changed(entry, "flags MA_CONTEXT_POISON_UNWRITTEN", MA_OK, valid,
            [](T& v) { v.flags = MA_CONTEXT_POISON_UNWRITTEN; }, call);
    changed(entry, "flags next bit", MA_EINVAL, valid, [](T& v) { v.flags = MA_CONTEXT_POISON_UNWRITTEN << 1; }, call);
    changed(entry, "flags bit 31", MA_EINVAL, valid, [](T& v) { v.flags = 1u << 31; }, call);
    changed(entry, "reserved[0]", MA_EINVAL, valid, [](T& v) { v.reserved[0] = 1; }, call);
    changed(entry, "reserved[1]", MA_EINVAL, valid, [](T& v) { v.reserved[1] = 1; }, call);
    changed(entry, "storage_kind 0", MA_EINVAL, valid, [](T& v) { v.storage_kind = 0; }, call);
    changed(entry, "storage_kind 3", MA_EINVAL, valid, [](T& v) { v.storage_kind = 3; }, call);
    changed(entry, "memory_limit_bytes 0", MA_EINVAL, valid, [](T& v) { v.memory_limit_bytes = 0; }, call);
    changed(entry, "external_reservation_bytes > limit", MA_EINVAL, valid,
            [](T& v) { v.external_reservation_bytes = v.memory_limit_bytes + 1; }, call);
}

void info_structs(const Fixtures& f) {
    info_probes<ma_memory_info>({"ma_context_memory_info", f.ctx, false, false}, MA_RUNTIME_ABI_VERSION,
                                [&](ma_memory_info* out) { return ma_context_memory_info(f.ctx, out); });
    info_probes<ma_execution_info>({"ma_context_execution_info", f.ctx, false, false}, MA_RUNTIME_ABI_VERSION,
                                   [&](ma_execution_info* out) { return ma_context_execution_info(f.ctx, out); });
    info_probes<ma_column_info>({"ma_column_get_info", f.ctx, false, false}, MA_ARROW_ABI_VERSION,
                                [&](ma_column_info* out) { return ma_column_get_info(f.key_column, out); });
    info_probes<ma_chunked_info>({"ma_chunked_get_info", f.ctx, false, false}, MA_ARROW_ABI_VERSION,
                                 [&](ma_chunked_info* out) { return ma_chunked_get_info(f.chunked, out); });
    info_probes<ma_table_info>({"ma_table_get_info", f.ctx, false, false}, MA_ARROW_ABI_VERSION,
                               [&](ma_table_info* out) { return ma_table_get_info(f.table, out); });
}

void buffer_views(const Fixtures& f) {
    using T = ma_buffer_view;
    const auto validate = [](const T* view, ma_execution) { return ma_buffer_validate(view, 1); };
    const auto import = [&](const T* view, ma_execution) {
        return produce<ma_import_result>(
            [&](ma_import_result* out) { return ma_buffer_import(f.ctx, view, MA_COPY_AUTO, out); });
    };
    const Entry entries[] = {{"ma_buffer_validate", nullptr, false, false}, {"ma_buffer_import", f.ctx, false, false}};
    for (const auto& entry : entries) {
        const auto call = [&](const T* view, ma_execution mode) {
            return entry.context ? import(view, mode) : validate(view, mode);
        };
        tag_probes(entry, f.exported, MA_BUFFER_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
        changed(entry, "flags next bit", MA_ENOTSUP, f.exported,
                [](T& v) { v.flags |= MA_BUFFER_PRODUCER_COMPLETE << 1; }, call);
        changed(entry, "flags bit 31", MA_ENOTSUP, f.exported, [](T& v) { v.flags |= 1u << 31; }, call);
        changed(entry, "reserved[0]", MA_ENOTSUP, f.exported, [](T& v) { v.reserved[0] = 1; }, call);
        changed(entry, "reserved[1]", MA_ENOTSUP, f.exported, [](T& v) { v.reserved[1] = 1; }, call);
        changed(entry, "kind 0", MA_ENOTSUP, f.exported, [](T& v) { v.kind = 0; }, call);
        changed(entry, "kind 3", MA_ENOTSUP, f.exported, [](T& v) { v.kind = 3; }, call);
    }
}

// Every fixed-width view argument of every raw primitive.
void fixed_width_views(const Fixtures& f) {
    using View = const ma_fixed_width_view*;
    ma_context* ctx = f.ctx;
    const auto K = f.keys.view(), V = f.values.view(), I = f.indices.view(), P = f.permutation.view();
    const auto R = f.rows.view(), C = f.columns.view(), O = f.offsets.view();
    ma_coo_to_csr_options csr{};
    csr.struct_size = sizeof(csr);
    csr.abi_version = MA_RUNTIME_ABI_VERSION;
    csr.num_rows = csr.num_columns = 3;
    csr.offset_width = csr.position_width = 8;
    ma_segment_reduce_options sum{};
    sum.struct_size = sizeof(sum);
    sum.abi_version = MA_RUNTIME_ABI_VERSION;
    sum.op = MA_SEGMENT_SUM;
    sum.value_type = MA_VALUE_INT32;
    const auto take = [&](View values, View indices, ma_execution mode) {
        return produce<ma_fixed_width_result>(
            [&](ma_fixed_width_result* out) { return ma_cpu_take(ctx, values, indices, mode, out); });
    };
    const auto sort_pairs = [&](View keys, View values, ma_execution mode) {
        return produce<ma_sort_pairs_result>(
            [&](ma_sort_pairs_result* out) { return ma_cpu_sort_pairs(ctx, keys, values, 32, mode, out); });
    };
    const auto gather = [&](View values, View indices, ma_execution mode) {
        return produce<ma_buffer*>([&](ma_buffer** out) { return ma_cpu_gather(ctx, values, indices, mode, out); });
    };
    const auto symmetrize = [&](View rows, View columns, View values, ma_execution mode) {
        return produce<ma_coo_result>([&](ma_coo_result* out) {
            return ma_cpu_symmetrize_coo(ctx, rows, columns, values, 3, UINT64_MAX, 8, mode, out);
        });
    };
    const auto to_csr = [&](View rows, View columns, View values, ma_execution mode) {
        return produce<ma_csr_result>(
            [&](ma_csr_result* out) { return ma_cpu_coo_to_csr(ctx, rows, columns, values, &csr, mode, out); });
    };
    const auto reduce = [&](View offsets, View values, ma_execution mode) {
        return produce<ma_fixed_width_result>(
            [&](ma_fixed_width_result* out) { return ma_cpu_segment_reduce(ctx, offsets, values, &sum, mode, out); });
    };
    struct Argument {
        const char* name;
        ma_fixed_width_view valid;
        bool optional;          // NULL selects "no values"
        ma_status odd_width;    // byte_width outside 1, 2, 4, 8, 16
        uint32_t refused_width; // a supported width the argument refuses (MA_EINVAL), or 0
        std::function<ma_status(View, ma_execution)> call;
    };
    using M = ma_execution;
    const Argument arguments[] = {
        {"ma_cpu_take values", V, false, MA_ENOTSUP, 0, [&](View v, M m) { return take(v, &I, m); }},
        {"ma_cpu_take indices", I, false, MA_EINVAL, 4, [&](View v, M m) { return take(&V, v, m); }},
        {"ma_cpu_sort_pairs keys", K, false, MA_ENOTSUP, 2, [&](View v, M m) { return sort_pairs(v, &V, m); }},
        {"ma_cpu_sort_pairs values", V, true, MA_ENOTSUP, 0, [&](View v, M m) { return sort_pairs(&K, v, m); }},
        {"ma_cpu_invert_permutation", P, false, MA_ENOTSUP, 2,
         [&](View v, M m) {
             return produce<ma_buffer*>([&](ma_buffer** out) { return ma_cpu_invert_permutation(ctx, v, m, out); });
         }},
        {"ma_cpu_histogram keys", K, false, MA_ENOTSUP, 2,
         [&](View v, M m) {
             return produce<ma_buffer*>([&](ma_buffer** out) { return ma_cpu_histogram(ctx, v, 4, 8, m, out); });
         }},
        {"ma_cpu_sort_positions keys", K, false, MA_ENOTSUP, 2,
         [&](View v, M m) {
             return produce<ma_buffer*>(
                 [&](ma_buffer** out) { return ma_cpu_sort_positions(ctx, v, 32, MA_SORT_ASCENDING, 8, m, out); });
         }},
        {"ma_cpu_gather values", V, false, MA_ENOTSUP, 0, [&](View v, M m) { return gather(v, &I, m); }},
        {"ma_cpu_gather indices", I, false, MA_ENOTSUP, 2, [&](View v, M m) { return gather(&V, v, m); }},
        {"ma_cpu_symmetrize_coo rows", R, false, MA_ENOTSUP, 2, [&](View v, M m) { return symmetrize(v, &C, &V, m); }},
        {"ma_cpu_symmetrize_coo columns", C, false, MA_ENOTSUP, 2,
         [&](View v, M m) { return symmetrize(&R, v, &V, m); }},
        {"ma_cpu_symmetrize_coo values", V, true, MA_ENOTSUP, 0, [&](View v, M m) { return symmetrize(&R, &C, v, m); }},
        {"ma_cpu_coo_to_csr rows", R, false, MA_ENOTSUP, 2, [&](View v, M m) { return to_csr(v, &C, &V, m); }},
        {"ma_cpu_coo_to_csr columns", C, false, MA_ENOTSUP, 2, [&](View v, M m) { return to_csr(&R, v, &V, m); }},
        {"ma_cpu_coo_to_csr values", V, true, MA_ENOTSUP, 0, [&](View v, M m) { return to_csr(&R, &C, v, m); }},
        {"ma_cpu_segment_boundaries keys", K, false, MA_ENOTSUP, 0,
         [&](View v, M m) {
             return produce<ma_buffer*>([&](ma_buffer** out) { return ma_cpu_segment_boundaries(ctx, v, m, out); });
         }},
        {"ma_cpu_segment_reduce offsets", O, false, MA_ENOTSUP, 2, [&](View v, M m) { return reduce(v, &V, m); }},
        {"ma_cpu_segment_reduce values", V, false, MA_ENOTSUP, 2, [&](View v, M m) { return reduce(&O, v, m); }},
    };
    using T = ma_fixed_width_view;
    for (const auto& argument : arguments) {
        const Entry entry{argument.name, ctx, true, true};
        tag_probes(entry, argument.valid, MA_RUNTIME_ABI_VERSION, argument.optional ? MA_OK : MA_EINVAL, MA_ENOTSUP,
                   argument.call);
        changed(entry, "reserved", MA_ENOTSUP, argument.valid, [](T& v) { v.reserved = 1; }, argument.call);
        changed(entry, "byte_width 3", argument.odd_width, argument.valid, [](T& v) { v.byte_width = 3; },
                argument.call);
        changed(entry, "byte_width 0", argument.odd_width, argument.valid, [](T& v) { v.byte_width = 0; },
                argument.call);
        if (argument.refused_width)
            changed(entry, "byte_width the argument refuses", MA_EINVAL, argument.valid,
                    [&](T& v) { v.byte_width = argument.refused_width; }, argument.call);
    }
}

void csr_options(const Fixtures& f) {
    using T = ma_coo_to_csr_options;
    const Entry entry{"ma_cpu_coo_to_csr", f.ctx, true, true};
    const auto R = f.rows.view(), C = f.columns.view();
    T valid{};
    valid.struct_size = sizeof(valid);
    valid.abi_version = MA_RUNTIME_ABI_VERSION;
    valid.num_rows = valid.num_columns = 3;
    valid.offset_width = valid.position_width = 8;
    const auto call = [&](const T* options, ma_execution mode) {
        return produce<ma_csr_result>(
            [&](ma_csr_result* out) { return ma_cpu_coo_to_csr(f.ctx, &R, &C, nullptr, options, mode, out); });
    };
    tag_probes(entry, valid, MA_RUNTIME_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
    changed(entry, "flags bit 0", MA_ENOTSUP, valid, [](T& v) { v.flags = 1; }, call);
    changed(entry, "flags bit 31", MA_ENOTSUP, valid, [](T& v) { v.flags = 1u << 31; }, call);
    changed(entry, "reserved0", MA_ENOTSUP, valid, [](T& v) { v.reserved0 = 1; }, call);
    changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
    changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
    changed(entry, "offset_width 0", MA_EINVAL, valid, [](T& v) { v.offset_width = 0; }, call);
    changed(entry, "offset_width 2", MA_EINVAL, valid, [](T& v) { v.offset_width = 2; }, call);
    changed(entry, "position_width 2", MA_EINVAL, valid, [](T& v) { v.position_width = 2; }, call);
    changed(entry, "position_width 0 (none)", MA_OK, valid, [](T& v) { v.position_width = 0; }, call);
}

void segment_options(const Fixtures& f) {
    using T = ma_segment_reduce_options;
    const Entry entry{"ma_cpu_segment_reduce", f.ctx, true, true};
    const auto O = f.offsets.view(), V = f.values.view();
    T valid{};
    valid.struct_size = sizeof(valid);
    valid.abi_version = MA_RUNTIME_ABI_VERSION;
    valid.op = MA_SEGMENT_SUM;
    valid.value_type = MA_VALUE_INT32;
    const auto call = [&](const T* options, ma_execution mode) {
        return produce<ma_fixed_width_result>(
            [&](ma_fixed_width_result* out) { return ma_cpu_segment_reduce(f.ctx, &O, &V, options, mode, out); });
    };
    tag_probes(entry, valid, MA_RUNTIME_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
    changed(entry, "flags bit 0", MA_ENOTSUP, valid, [](T& v) { v.flags = 1; }, call);
    changed(entry, "flags bit 31", MA_ENOTSUP, valid, [](T& v) { v.flags = 1u << 31; }, call);
    changed(entry, "reserved0", MA_ENOTSUP, valid, [](T& v) { v.reserved0 = 1; }, call);
    changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
    changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
    // Legacy enums: tests/s1/test_native_construction.py pins op 3 and value_type 7 too.
    changed(entry, "op 3", MA_EINVAL, valid, [](T& v) { v.op = 3; }, call);
    changed(entry, "op UINT32_MAX", MA_EINVAL, valid, [](T& v) { v.op = UINT32_MAX; }, call);
    changed(entry, "value_type 0", MA_EINVAL, valid, [](T& v) { v.value_type = 0; }, call);
    changed(entry, "value_type 7", MA_EINVAL, valid, [](T& v) { v.value_type = 7; }, call);
    changed(entry, "value_type of another width", MA_EINVAL, valid, [](T& v) { v.value_type = MA_VALUE_INT64; },
            call);
    changed(entry, "float MIN", MA_ENOTSUP, valid, [](T& v) {
        v.op = MA_SEGMENT_MIN;
        v.value_type = MA_VALUE_FLOAT32;
    }, call);
}

void import_options(const Fixtures& f) {
    using T = ma_arrow_import_options;
    ma_context* ctx = f.ctx;
    T valid{};
    valid.struct_size = sizeof(valid);
    valid.abi_version = MA_ARROW_ABI_VERSION;
    valid.copy_policy = MA_COPY_AUTO;
    valid.max_chunks = MA_ARROW_MAX_CHUNKS;
    valid.max_rows = std::numeric_limits<int64_t>::max();
    const auto column = [&](const T* options, ma_execution) {
        Producer producer("i", key_values, 3);
        const ma_status status = produce<ma_column*>([&](ma_column** out) {
            return ma_column_import(ctx, &producer.array, &producer.schema, options, out);
        });
        if (status == MA_OK) CHECK(!producer.array.release && !producer.schema.release);
        else CHECK(producer.array.release && producer.schema.release);
        return status;
    };
    // Each stream is fresh: an import may advance its input.
    const auto chunked = [&](const T* options, ma_execution) {
        ArrowArrayStream stream{};
        CHECK(ma_chunked_export_stream(f.chunked, &stream) == MA_OK);
        const ma_status status = produce<ma_chunked_column*>(
            [&](ma_chunked_column** out) { return ma_chunked_import_stream(ctx, &stream, options, out); });
        CHECK(stream.release);
        stream.release(&stream);
        return status;
    };
    const auto table = [&](const T* options, ma_execution) {
        ArrowArrayStream stream{};
        CHECK(ma_table_export_stream(f.table, &stream) == MA_OK);
        const ma_status status =
            produce<ma_table*>([&](ma_table** out) { return ma_table_import_stream(ctx, &stream, options, out); });
        CHECK(stream.release);
        stream.release(&stream);
        return status;
    };
    const struct {
        Entry entry;
        std::function<ma_status(const T*, ma_execution)> call;
    } entries[] = {
        {{"ma_column_import", ctx, false, false}, column},
        {{"ma_chunked_import_stream", ctx, false, false}, chunked},
        {{"ma_table_import_stream", ctx, false, false}, table},
    };
    for (const auto& [entry, call] : entries) {
        tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_OK, MA_EINVAL, call);
        changed(entry, "flags bit 0", MA_EINVAL, valid, [](T& v) { v.flags = 1; }, call);
        changed(entry, "flags bit 31", MA_EINVAL, valid, [](T& v) { v.flags = 1u << 31; }, call);
        changed(entry, "reserved[0]", MA_EINVAL, valid, [](T& v) { v.reserved[0] = 1; }, call);
        changed(entry, "reserved[1]", MA_EINVAL, valid, [](T& v) { v.reserved[1] = 1; }, call);
        changed(entry, "copy_policy 3", MA_EINVAL, valid, [](T& v) { v.copy_policy = 3; }, call);
        changed(entry, "copy_policy UINT32_MAX", MA_EINVAL, valid, [](T& v) { v.copy_policy = UINT32_MAX; }, call);
        changed(entry, "max_rows -1", MA_EINVAL, valid, [](T& v) { v.max_rows = -1; }, call);
    }
}

void factorize_options(const Fixtures& f) {
    using T = ma_factorize_options;
    using M = ma_execution;
    ma_context* ctx = f.ctx;
    const int64_t first = 0;
    T valid{};
    valid.struct_size = sizeof(valid);
    valid.abi_version = MA_ARROW_ABI_VERSION;
    valid.order = MA_FACTORIZE_FIRST;
    valid.null_policy = MA_FACTORIZE_NULLS_MASK;
    valid.float_equivalence = MA_FLOAT_EQUIVALENCE_BITWISE;
    // Both factorization and dictionary encode validate options before checking GPU capability.
    const struct {
        Entry entry;
        bool encodes;
        std::function<ma_status(const T*, M)> call;
    } entries[] = {
        {{"ma_column_factorize", ctx, true, true}, false,
         [&](const T* o, M m) {
             return produce<ma_factorize_result>(
                 [&](ma_factorize_result* out) { return ma_column_factorize(ctx, f.key_column, o, m, out); });
         }},
        {{"ma_chunked_factorize", ctx, true, true}, false,
         [&](const T* o, M m) {
             return produce<ma_factorize_result>(
                 [&](ma_factorize_result* out) { return ma_chunked_factorize(ctx, f.chunked, o, m, out); });
         }},
        {{"ma_table_factorize", ctx, true, true}, false,
         [&](const T* o, M m) {
             return produce<ma_table_factorize_result>([&](ma_table_factorize_result* out) {
                 return ma_table_factorize(ctx, f.table, &first, 1, o, m, out);
             });
         }},
        {{"ma_column_dictionary_encode", ctx, true, true}, true,
         [&](const T* o, M m) {
             return produce<ma_column*>(
                 [&](ma_column** out) { return ma_column_dictionary_encode(ctx, f.key_column, o, m, out); });
         }},
        {{"ma_chunked_dictionary_encode", ctx, true, true}, true,
         [&](const T* o, M m) {
             return produce<ma_chunked_column*>(
                 [&](ma_chunked_column** out) { return ma_chunked_dictionary_encode(ctx, f.chunked, o, m, out); });
         }},
        {{"ma_table_dictionary_encode", ctx, true, true}, true,
         [&](const T* o, M m) {
             return produce<ma_table*>(
                 [&](ma_table** out) { return ma_table_dictionary_encode(ctx, f.table, &first, 1, o, m, out); });
         }},
    };
    for (const auto& [entry, encodes, call] : entries) {
        tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_OK, MA_EINVAL, call);
        changed(entry, "flags bit 0", MA_EINVAL, valid, [](T& v) { v.flags = 1; }, call);
        changed(entry, "flags bit 31", MA_EINVAL, valid, [](T& v) { v.flags = 1u << 31; }, call);
        changed(entry, "reserved[0]", MA_EINVAL, valid, [](T& v) { v.reserved[0] = 1; }, call);
        changed(entry, "reserved[1]", MA_EINVAL, valid, [](T& v) { v.reserved[1] = 1; }, call);
        changed(entry, "order 2", MA_EINVAL, valid, [](T& v) { v.order = 2; }, call);
        changed(entry, "null_policy 3", MA_EINVAL, valid, [](T& v) { v.null_policy = 3; }, call);
        changed(entry, "float_equivalence 2", MA_EINVAL, valid, [](T& v) { v.float_equivalence = 2; }, call);
        changed(entry, "null_policy SENTINEL", encodes ? MA_EINVAL : MA_OK, valid,
                [](T& v) { v.null_policy = MA_FACTORIZE_NULLS_SENTINEL; }, call);
    }
}

template<class Call>
void predicate_option_probes(const Entry& entry, Call&& call) {
    using T = ma_predicate_options;
    const T valid{sizeof(T), MA_ARROW_ABI_VERSION, MA_COMPARE_GT, 0, 1, {0, 0}};
    tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
    changed(entry, "flags", MA_ENOTSUP, valid, [](T& v) { v.flags = 1; }, call);
    changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
    changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
    changed(entry, "op 6", MA_ENOTSUP, valid, [](T& v) { v.op = 6; }, call);
    changed(entry, "scalar above int32", MA_EINVAL, valid, [](T& v) { v.scalar_bits = uint64_t{1} << 32; }, call);
}

void predicate_options(const Fixtures& f) {
    predicate_option_probes({"ma_table_filter_where", f.ctx, true, true}, [&](const ma_predicate_options* options, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) { return ma_table_filter_where(f.ctx, f.table, 0, options, mode, out); });
    });
    predicate_option_probes({"ma_chunked_count_where", f.ctx, true, true}, [&](const ma_predicate_options* options, ma_execution mode) {
        Out<uint64_t> count;
        const auto status = ma_chunked_count_where(f.ctx, f.chunked, options, mode, &count.value);
        if (status == MA_OK) CHECK(count.value == 3);
        else CHECK(count.untouched());
        return status;
    });
}

// Fused ingestion (ADR 0022). The count, select, filter and running-sum routes
// have no GPU route; the rank route sorts on the GPU when that is forced.
void host_routes(const Fixtures& f) {
    static const int64_t payload[] = {10, 20, 30};
    const ma_host_view key{sizeof(ma_host_view), MA_ARROW_ABI_VERSION, key_values, nullptr, 0, 3, sizeof(int32_t),
                           MA_HOST_SIGNED, 0};
    const ma_host_view values{sizeof(ma_host_view), MA_ARROW_ABI_VERSION, payload, nullptr, 0, 3, sizeof(int64_t),
                              MA_HOST_SIGNED, 0};
    const ma_predicate_options greater{sizeof(ma_predicate_options), MA_ARROW_ABI_VERSION, MA_COMPARE_GT, 0, 1, {0, 0}};
    const auto count = [&](const ma_host_view* view, const ma_predicate_options* options, ma_execution mode) {
        Out<uint64_t> matches;
        const auto status = ma_host_count_where(f.ctx, view, options, mode, &matches.value);
        if (status == MA_OK) CHECK(matches.value == 3);
        else CHECK(matches.untouched());
        return status;
    };
    {
        using T = ma_host_view;
        const Entry entry{"ma_host_count_where", f.ctx, true, false};
        const auto call = [&](const T* view, ma_execution mode) { return count(view, &greater, mode); };
        tag_probes(entry, key, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
        changed(entry, "view.reserved", MA_ENOTSUP, key, [](T& v) { v.reserved = 1; }, call);
        changed(entry, "view.byte_width 3", MA_ENOTSUP, key, [](T& v) { v.byte_width = 3; }, call);
        changed(entry, "view.value_class 3", MA_ENOTSUP, key, [](T& v) { v.value_class = 3; }, call);
        changed(entry, "view.value_class FLOAT", MA_ENOTSUP, key, [](T& v) { v.value_class = MA_HOST_FLOAT; }, call);
        changed(entry, "view.values NULL", MA_EINVAL, key, [](T& v) { v.values = nullptr; }, call);
    }
    predicate_option_probes({"ma_host_count_where", f.ctx, true, false},
                            [&](const ma_predicate_options* options, ma_execution mode) {
        return count(&key, options, mode);
    });
    predicate_option_probes({"ma_host_select_where", f.ctx, true, false},
                            [&](const ma_predicate_options* options, ma_execution mode) {
        return produce<ma_buffer*>([&](ma_buffer** out) {
            return ma_host_select_where(f.ctx, &key, &values, &values, options, mode, out);
        });
    });
    predicate_option_probes({"ma_host_filter_where", f.ctx, true, false},
                            [&](const ma_predicate_options* options, ma_execution mode) {
        Out<ma_buffer*> out;
        Out<uint64_t> rows;
        const auto status = ma_host_filter_where(f.ctx, &key, &values, 1, options, mode, &out.value, &rows.value);
        if (status == MA_OK) {
            CHECK(rows.value == 3);
            release(out.value);
        } else {
            CHECK(out.untouched() && rows.untouched());
        }
        return status;
    });
    {
        using T = ma_host_scan_options;
        const Entry entry{"ma_host_cum_sum", f.ctx, true, false};
        const T valid{sizeof(T), MA_ARROW_ABI_VERSION, MA_OVERFLOW_WRAP, 0, {0, 0}};
        const auto call = [&](const T* options, ma_execution mode) {
            return produce<ma_buffer*>([&](ma_buffer** out) { return ma_host_cum_sum(f.ctx, &key, options, mode, out); });
        };
        tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
        changed(entry, "flags", MA_ENOTSUP, valid, [](T& v) { v.flags = 1; }, call);
        changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
        changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
        changed(entry, "overflow CHECKED", MA_ENOTSUP, valid, [](T& v) { v.overflow = MA_OVERFLOW_CHECKED; }, call);
        changed(entry, "overflow 2", MA_ENOTSUP, valid, [](T& v) { v.overflow = 2; }, call);
    }
    {
        using T = ma_host_rank_options;
        const Entry entry{"ma_host_rank", f.ctx, true, true};
        const T valid{sizeof(T), MA_ARROW_ABI_VERSION, MA_RANK_MIN, 0, {0, 0}};
        const auto call = [&](const T* options, ma_execution mode) {
            return produce<ma_buffer*>([&](ma_buffer** out) { return ma_host_rank(f.ctx, &key, options, mode, out); });
        };
        tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
        changed(entry, "flags", MA_ENOTSUP, valid, [](T& v) { v.flags = 1; }, call);
        changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
        changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
        changed(entry, "method 5", MA_ENOTSUP, valid, [](T& v) { v.method = 5; }, call);
    }
}

void project_options(const Fixtures& f) {
    const Entry entry{"ma_table_project", f.ctx, true, true};
    const ma_expr_node valid_node{sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 0, -1, 0, {0, 0}};
    const ma_project_options valid_opts{sizeof(ma_project_options), MA_ARROW_ABI_VERSION, MA_OVERFLOW_CHECKED, 0, {0, 0}};
    const int64_t out_node = 0;
    const char* out_name = "out";

    const auto opts_call = [&](const ma_project_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_project(f.ctx, f.table, &valid_node, 1, &out_node, &out_name, 1, opts, mode, out);
        });
    };
    tag_probes(entry, valid_opts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, opts_call);
    changed(entry, "options.flags", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.flags = 1; }, opts_call);
    changed(entry, "options.reserved[0]", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.reserved[0] = 1; }, opts_call);
    changed(entry, "options.reserved[1]", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.reserved[1] = 1; }, opts_call);
    changed(entry, "options.overflow_mode 2", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.overflow_mode = 2; }, opts_call);

    const auto node_call = [&](const ma_expr_node* node, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_project(f.ctx, f.table, node, 1, &out_node, &out_name, 1, &valid_opts, mode, out);
        });
    };
    tag_probes(entry, valid_node, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, node_call);
    changed(entry, "node.flags", MA_ENOTSUP, valid_node, [](ma_expr_node& v) { v.flags = 1; }, node_call);
    changed(entry, "node.reserved[0]", MA_ENOTSUP, valid_node, [](ma_expr_node& v) { v.reserved[0] = 1; }, node_call);
    changed(entry, "node.reserved[1]", MA_ENOTSUP, valid_node, [](ma_expr_node& v) { v.reserved[1] = 1; }, node_call);
    changed(entry, "node.op 27", MA_ENOTSUP, valid_node, [](ma_expr_node& v) { v.op = 27; }, node_call);
    changed(entry, "node.rhs != -1 on column", MA_EINVAL, valid_node, [](ma_expr_node& v) { v.rhs = 0; }, node_call);
    changed(entry, "node.scalar_bits != 0 on column", MA_EINVAL, valid_node, [](ma_expr_node& v) { v.scalar_bits = 1; }, node_call);
    changed(entry, "scalar_bool > 1", MA_EINVAL, valid_node,
            [](ma_expr_node& v) {
                v.op = MA_EXPR_SCALAR_BOOL;
                v.lhs = -1;
                v.scalar_bits = 2;
            },
            node_call);

    const ma_expr_node bool_nodes[2] = {
        valid_node,
        {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IS_VALID, 0, 0, -1, 0, {0, 0}},
    };
    const Entry filt_entry{"ma_table_filter_expr", f.ctx, true, true};
    const auto filt_opts_call = [&](const ma_project_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_expr(f.ctx, f.table, bool_nodes, 2, 1, MA_NULL_SELECTION_DROP, opts, mode, out);
        });
    };
    tag_probes(filt_entry, valid_opts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, filt_opts_call);
    changed(filt_entry, "options.flags", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.flags = 1; }, filt_opts_call);
    changed(filt_entry, "options.reserved[0]", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.reserved[0] = 1; }, filt_opts_call);
    changed(filt_entry, "options.reserved[1]", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.reserved[1] = 1; }, filt_opts_call);
    changed(filt_entry, "options.overflow_mode 2", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.overflow_mode = 2; }, filt_opts_call);

    probe(filt_entry, "null_selection 2", MA_EINVAL, [&](ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_expr(f.ctx, f.table, bool_nodes, 2, 1, 2u, &valid_opts, mode, out);
        });
    });
    probe(filt_entry, "predicate_node out of range", MA_EINVAL, [&](ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_expr(f.ctx, f.table, bool_nodes, 2, 2, MA_NULL_SELECTION_DROP, &valid_opts, mode, out);
        });
    });
    probe(filt_entry, "non-Boolean predicate_node", MA_EINVAL, [&](ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_expr(f.ctx, f.table, bool_nodes, 2, 0, MA_NULL_SELECTION_DROP, &valid_opts, mode, out);
        });
    });

    const Entry cnt_entry{"ma_table_count_expr", f.ctx, true, true};
    const auto cnt_opts_call = [&](const ma_project_options* opts, ma_execution mode) {
        Out<uint64_t> count;
        const auto status = ma_table_count_expr(f.ctx, f.table, bool_nodes, 2, 1, opts, mode, &count.value);
        if (status == MA_OK) CHECK(count.value == 3);
        else CHECK(count.untouched());
        return status;
    };
    tag_probes(cnt_entry, valid_opts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, cnt_opts_call);
    changed(cnt_entry, "options.flags", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.flags = 1; }, cnt_opts_call);
    changed(cnt_entry, "options.reserved[0]", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.reserved[0] = 1; }, cnt_opts_call);
    changed(cnt_entry, "options.reserved[1]", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.reserved[1] = 1; }, cnt_opts_call);
    changed(cnt_entry, "options.overflow_mode 2", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.overflow_mode = 2; }, cnt_opts_call);
    probe(cnt_entry, "non-Boolean predicate_node", MA_EINVAL, [&](ma_execution mode) {
        Out<uint64_t> count;
        const auto st = ma_table_count_expr(f.ctx, f.table, bool_nodes, 2, 0, &valid_opts, mode, &count.value);
        CHECK(count.untouched());
        return st;
    });
    probe(cnt_entry, "negative predicate_node", MA_EINVAL, [&](ma_execution mode) {
        Out<uint64_t> count;
        const auto st = ma_table_count_expr(f.ctx, f.table, bool_nodes, 2, -1, &valid_opts, mode, &count.value);
        CHECK(count.untouched());
        return st;
    });

    // Additive C ABI v1 fused expression sinks (S3).
    const int64_t fp_out_node = 0;
    const char* fp_out_name = "v";
    const Entry fp_entry{"ma_table_filter_project", f.ctx, true, true};
    const auto fp_opts_call = [&](const ma_project_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_project(f.ctx, f.table, bool_nodes, 2, 1, MA_NULL_SELECTION_DROP,
                                           &fp_out_node, &fp_out_name, 1, opts, mode, out);
        });
    };
    tag_probes(fp_entry, valid_opts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, fp_opts_call);
    changed(fp_entry, "options.flags", MA_ENOTSUP, valid_opts, [](ma_project_options& v) { v.flags = 1; }, fp_opts_call);
    changed(fp_entry, "options.overflow_mode 2", MA_ENOTSUP, valid_opts,
            [](ma_project_options& v) { v.overflow_mode = 2; }, fp_opts_call);
    probe(fp_entry, "null_selection 2", MA_EINVAL, [&](ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_project(f.ctx, f.table, bool_nodes, 2, 1, 2u,
                                           &fp_out_node, &fp_out_name, 1, &valid_opts, mode, out);
        });
    });
    probe(fp_entry, "non-Boolean predicate_node", MA_EINVAL, [&](ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_project(f.ctx, f.table, bool_nodes, 2, 0, MA_NULL_SELECTION_DROP,
                                           &fp_out_node, &fp_out_name, 1, &valid_opts, mode, out);
        });
    });

    const ma_agg_spec s3_agg{sizeof(ma_agg_spec), MA_ARROW_ABI_VERSION, MA_AGG_SUM, 0, 0, -1, {0, 0}};
    const char* s3_kname = "k";
    const char* s3_aname = "s";
    const ma_group_aggregate_options s3_aopts{sizeof(ma_group_aggregate_options), MA_ARROW_ABI_VERSION,
                                              MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED,
                                              MA_FLOAT_EQUIVALENCE_NUMERIC, 0, 0, {0, 0}};
    const Entry fa_entry{"ma_table_filter_aggregate", f.ctx, true, true};
    const auto fa_eopts_call = [&](const ma_project_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_aggregate(f.ctx, f.table, bool_nodes, 2, 1, &out_node, &s3_kname, 1,
                                             &s3_agg, &s3_aname, 1, opts, &s3_aopts, mode, out);
        });
    };
    const auto fa_aopts_call = [&](const ma_group_aggregate_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_aggregate(f.ctx, f.table, bool_nodes, 2, -1, nullptr, nullptr, 0,
                                             &s3_agg, &s3_aname, 1, &valid_opts, opts, mode, out);
        });
    };
    tag_probes(fa_entry, valid_opts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, fa_eopts_call);
    tag_probes(fa_entry, s3_aopts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, fa_aopts_call);
    changed(fa_entry, "agg_opts.flags 2", MA_ENOTSUP, s3_aopts,
            [](ma_group_aggregate_options& v) { v.flags = 2; }, fa_aopts_call);
    changed(fa_entry, "agg_opts.order 2", MA_ENOTSUP, s3_aopts,
            [](ma_group_aggregate_options& v) { v.order = 2; }, fa_aopts_call);
    probe(fa_entry, "duplicate key/agg name", MA_EINVAL, [&](ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_filter_aggregate(f.ctx, f.table, bool_nodes, 2, -1, &out_node, &s3_aname, 1,
                                             &s3_agg, &s3_aname, 1, &valid_opts, &s3_aopts, mode, out);
        });
    });

    const int32_t dkeys[] = {5, 7};
    Producer dprod("i", dkeys, 2);
    dprod.schema.name = "dk";
    dprod.schema.flags = 0;
    ma_column* dcol = nullptr;
    CHECK(ma_column_import(f.ctx, &dprod.array, &dprod.schema, nullptr, &dcol) == MA_OK);
    ArrowSchema dfield{};
    CHECK(ma_column_export_schema(dcol, &dfield) == MA_OK);
    ma_chunked_column* dck = nullptr;
    CHECK(ma_chunked_create(f.ctx, &dfield, &dcol, 1, &dck) == MA_OK);
    ArrowSchema* dch[] = {&dfield};
    ArrowSchema droot{};
    droot.format = "+s";
    droot.n_children = 1;
    droot.children = dch;
    droot.release = [](ArrowSchema* self) { self->release = nullptr; };
    ma_table* dtable = nullptr;
    CHECK(ma_table_create(f.ctx, &droot, &dck, 1, 2, &dtable) == MA_OK);
    dfield.release(&dfield);
    ma_chunked_release(dck);
    ma_column_release(dcol);

    const ma_join_options s3_jopts{sizeof(ma_join_options), MA_ARROW_ABI_VERSION, MA_JOIN_LEFT,
                                   MA_NULL_KEYS_NEVER, MA_JOIN_BUILD_UNIQUE, 0, 0, {0, 0}};
    const Entry se_entry{"ma_table_star_expr_aggregate", f.ctx, true, true};
    const auto se_jopts_call = [&](const ma_join_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_star_expr_aggregate(f.ctx, f.table, dtable, 0, 0, 0, "reg",
                                                bool_nodes, 2, 1, &s3_agg, &s3_aname, 1,
                                                opts, &valid_opts, &s3_aopts, mode, out);
        });
    };
    tag_probes(se_entry, s3_jopts, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, se_jopts_call);
    changed(se_entry, "join.kind SEMI", MA_ENOTSUP, s3_jopts, [](ma_join_options& v) { v.kind = MA_JOIN_SEMI; },
            se_jopts_call);
    changed(se_entry, "join.uniqueness ANY", MA_ENOTSUP, s3_jopts,
            [](ma_join_options& v) { v.uniqueness = MA_JOIN_BUILD_ANY; }, se_jopts_call);
    changed(se_entry, "join.flags 1", MA_ENOTSUP, s3_jopts, [](ma_join_options& v) { v.flags = 1; }, se_jopts_call);
    probe(se_entry, "dim column in predicate", MA_EINVAL, [&](ma_execution mode) {
        const ma_expr_node bad_pred[2] = {
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_COLUMN, 0, 1, -1, 0, {0, 0}},
            {sizeof(ma_expr_node), MA_ARROW_ABI_VERSION, MA_EXPR_IS_VALID, 0, 0, -1, 0, {0, 0}},
        };
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_star_expr_aggregate(f.ctx, f.table, dtable, 0, 0, 0, "reg",
                                                bad_pred, 2, 1, &s3_agg, &s3_aname, 1,
                                                &s3_jopts, &valid_opts, &s3_aopts, mode, out);
        });
    });
    ma_table_release(dtable);
}

void top_k_options(const Fixtures& f) {
    using T = ma_top_k_options;
    const Entry entry{"ma_table_top_k", f.ctx, true, true};
    const int64_t gkey = 0;
    const ma_sort_key okey{0, MA_SORT_DESCENDING, 0};
    const T valid{sizeof(T), MA_ARROW_ABI_VERSION, MA_FACTORIZE_FIRST, MA_NULLS_AT_END,
                  MA_FLOAT_EQUIVALENCE_NUMERIC, 0, 1, 0, {0, 0}};
    const auto call = [&](const T* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_top_k(f.ctx, f.table, &gkey, 1, &okey, 1, opts, mode, out);
        });
    };
    tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
    changed(entry, "flags 4", MA_ENOTSUP, valid, [](T& v) { v.flags = 4; }, call);
    changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
    changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
    changed(entry, "group_order 2", MA_ENOTSUP, valid, [](T& v) { v.group_order = 2; }, call);
    changed(entry, "null_placement 2", MA_ENOTSUP, valid, [](T& v) { v.null_placement = 2; }, call);
    changed(entry, "float_equivalence 2", MA_ENOTSUP, valid, [](T& v) { v.float_equivalence = 2; }, call);
    changed(entry, "k -1", MA_EINVAL, valid, [](T& v) { v.k = -1; }, call);

    const auto sort_call = [&](const ma_sort_key* sk, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_top_k(f.ctx, f.table, &gkey, 1, sk, 1, &valid, mode, out);
        });
    };
    changed(entry, "order_key.reserved", MA_EINVAL, okey, [](ma_sort_key& v) { v.reserved = 1; }, sort_call);
    changed(entry, "order_key.order 2", MA_EINVAL, okey, [](ma_sort_key& v) { v.order = 2; }, sort_call);
}

void group_aggregate_options(const Fixtures& f) {
    const Entry entry{"ma_table_group_aggregate", f.ctx, true, true};
    const int64_t gkey = 0;
    const ma_agg_spec valid_agg{sizeof(ma_agg_spec), MA_ARROW_ABI_VERSION, MA_AGG_SUM, 0, 0, -1, {0, 0}};
    const char* agg_name = "sum";
    const ma_group_aggregate_options valid_opts{sizeof(ma_group_aggregate_options), MA_ARROW_ABI_VERSION,
                                                MA_FACTORIZE_FIRST, MA_OVERFLOW_CHECKED,
                                                MA_FLOAT_EQUIVALENCE_NUMERIC, 0, 0, {0, 0}};
    const auto opts_call = [&](const ma_group_aggregate_options* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_group_aggregate(f.ctx, f.table, &gkey, 1, &valid_agg, &agg_name, 1, opts, mode, out);
        });
    };
    probe(entry, "valid v1", MA_OK, [&](ma_execution mode) { return opts_call(&valid_opts, mode); });
    probe(entry, "NULL", MA_EINVAL, [&](ma_execution mode) { return opts_call(nullptr, mode); });
    changed(entry, "struct_size - 1", MA_EINVAL, valid_opts,
            [](ma_group_aggregate_options& v) { v.struct_size = sizeof(ma_group_aggregate_options) - 1; }, opts_call);
    changed(entry, "struct_size 0", MA_EINVAL, valid_opts,
            [](ma_group_aggregate_options& v) { v.struct_size = 0; }, opts_call);
    changed(entry, "abi_version 0", MA_ENOTSUP, valid_opts,
            [](ma_group_aggregate_options& v) { v.abi_version = 0; }, opts_call);
    changed(entry, "abi_version 3", MA_ENOTSUP, valid_opts,
            [](ma_group_aggregate_options& v) { v.abi_version = 3; }, opts_call);
    {
        Padded<ma_group_aggregate_options> padded{};
        padded.value = valid_opts;
        padded.value.struct_size = sizeof(padded);
        probe(entry, "struct_size + 16, zero tail", MA_OK, [&](ma_execution mode) { return opts_call(&padded.value, mode); });
    }
    // v1 rejects undefined flags AND v2-only FP flags (ADR 0023).
    changed(entry, "v1 options.flags 2", MA_ENOTSUP, valid_opts, [](ma_group_aggregate_options& v) { v.flags = 2; }, opts_call);
    changed(entry, "v1 options.flags RELAXED_FP", MA_ENOTSUP, valid_opts,
            [](ma_group_aggregate_options& v) { v.flags = MA_GROUP_RELAXED_FP; }, opts_call);
    changed(entry, "v1 options.flags UNORDERED_FP", MA_ENOTSUP, valid_opts,
            [](ma_group_aggregate_options& v) { v.flags = MA_GROUP_UNORDERED_FP; }, opts_call);
    // v2 accepts MA_GROUP_RELAXED_FP and MA_GROUP_UNORDERED_FP, rejects unknown bits.
    ma_group_aggregate_options valid_v2 = valid_opts;
    valid_v2.abi_version = 2;
    probe(entry, "valid v2 flags=0", MA_OK, [&](ma_execution mode) { return opts_call(&valid_v2, mode); });
    changed(entry, "v2 RELAXED_FP", MA_OK, valid_v2,
            [](ma_group_aggregate_options& v) { v.flags = MA_GROUP_RELAXED_FP; }, opts_call);
    changed(entry, "v2 UNORDERED_FP", MA_OK, valid_v2,
            [](ma_group_aggregate_options& v) { v.flags = MA_GROUP_UNORDERED_FP; }, opts_call);
    changed(entry, "v2 all valid flags", MA_OK, valid_v2,
            [](ma_group_aggregate_options& v) {
                v.flags = MA_GROUP_DROP_NULL_KEYS | MA_GROUP_RELAXED_FP | MA_GROUP_UNORDERED_FP;
            },
            opts_call);
    changed(entry, "v2 options.flags 2", MA_ENOTSUP, valid_v2,
            [](ma_group_aggregate_options& v) { v.flags = 2; }, opts_call);
    changed(entry, "v2 options.flags 16", MA_ENOTSUP, valid_v2,
            [](ma_group_aggregate_options& v) { v.flags = 1u << 4; }, opts_call);
    changed(entry, "options.reserved[0]", MA_ENOTSUP, valid_opts, [](ma_group_aggregate_options& v) { v.reserved[0] = 1; }, opts_call);
    changed(entry, "options.reserved[1]", MA_ENOTSUP, valid_opts, [](ma_group_aggregate_options& v) { v.reserved[1] = 1; }, opts_call);
    changed(entry, "options.order 2", MA_ENOTSUP, valid_opts, [](ma_group_aggregate_options& v) { v.order = 2; }, opts_call);
    changed(entry, "options.overflow_mode 2", MA_ENOTSUP, valid_opts, [](ma_group_aggregate_options& v) { v.overflow_mode = 2; }, opts_call);
    changed(entry, "options.float_equivalence 2", MA_ENOTSUP, valid_opts, [](ma_group_aggregate_options& v) { v.float_equivalence = 2; }, opts_call);

    const auto agg_call = [&](const ma_agg_spec* spec, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_group_aggregate(f.ctx, f.table, &gkey, 1, spec, &agg_name, 1, &valid_opts, mode, out);
        });
    };
    tag_probes(entry, valid_agg, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, agg_call);
    changed(entry, "agg.flags", MA_ENOTSUP, valid_agg, [](ma_agg_spec& v) { v.flags = 1; }, agg_call);
    changed(entry, "agg.reserved[0]", MA_ENOTSUP, valid_agg, [](ma_agg_spec& v) { v.reserved[0] = 1; }, agg_call);
    changed(entry, "agg.reserved[1]", MA_ENOTSUP, valid_agg, [](ma_agg_spec& v) { v.reserved[1] = 1; }, agg_call);
    changed(entry, "agg.op 14", MA_ENOTSUP, valid_agg, [](ma_agg_spec& v) { v.op = 14; }, agg_call);
    changed(entry, "agg.aux_column != -1 on unary", MA_EINVAL, valid_agg, [](ma_agg_spec& v) { v.aux_column = 0; }, agg_call);
}

void join_options(const Fixtures& f) {
    using T = ma_join_options;
    const int32_t rvals[] = {5, 7};
    Producer rprod("i", rvals, 2);
    rprod.schema.name = "rkey";
    rprod.schema.flags = 0;
    ma_column* rcol = nullptr;
    CHECK(ma_column_import(f.ctx, &rprod.array, &rprod.schema, nullptr, &rcol) == MA_OK);
    ArrowSchema rfield{};
    CHECK(ma_column_export_schema(rcol, &rfield) == MA_OK);
    ma_chunked_column* rchunked = nullptr;
    CHECK(ma_chunked_create(f.ctx, &rfield, &rcol, 1, &rchunked) == MA_OK);
    ArrowSchema* rchildren[] = {&rfield};
    ArrowSchema rroot{};
    rroot.format = "+s";
    rroot.n_children = 1;
    rroot.children = rchildren;
    rroot.release = [](ArrowSchema* self) { self->release = nullptr; };
    ma_table* rtable = nullptr;
    CHECK(ma_table_create(f.ctx, &rroot, &rchunked, 1, 2, &rtable) == MA_OK);
    rfield.release(&rfield);
    ma_chunked_release(rchunked);
    ma_column_release(rcol);

    const int64_t k0 = 0;
    const T valid{sizeof(T), MA_ARROW_ABI_VERSION, MA_JOIN_INNER, MA_NULL_KEYS_NEVER,
                  MA_JOIN_BUILD_UNIQUE, 0, 0, {0, 0}};

    const auto run_suite = [&](const char* name, auto call) {
        const Entry entry{name, f.ctx, true, true};
        tag_probes(entry, valid, MA_ARROW_ABI_VERSION, MA_EINVAL, MA_ENOTSUP, call);
        changed(entry, "flags 2", MA_ENOTSUP, valid, [](T& v) { v.flags = 2; }, call);
        changed(entry, "reserved[0]", MA_ENOTSUP, valid, [](T& v) { v.reserved[0] = 1; }, call);
        changed(entry, "reserved[1]", MA_ENOTSUP, valid, [](T& v) { v.reserved[1] = 1; }, call);
        changed(entry, "kind 4", MA_ENOTSUP, valid, [](T& v) { v.kind = 4; }, call);
        changed(entry, "null_keys 2", MA_ENOTSUP, valid, [](T& v) { v.null_keys = 2; }, call);
        changed(entry, "uniqueness 2", MA_ENOTSUP, valid, [](T& v) { v.uniqueness = 2; }, call);
    };

    const auto call_indexers = [&](const T* opts, ma_execution mode) {
        return produce<ma_join_indexers_result>([&](ma_join_indexers_result* out) {
            return ma_table_join_indexers(f.ctx, f.table, rtable, &k0, &k0, 1, opts, mode, out);
        });
    };
    const auto call_join = [&](const T* opts, ma_execution mode) {
        return produce<ma_table*>([&](ma_table** out) {
            return ma_table_join(f.ctx, f.table, rtable, &k0, &k0, 1, "_l", "_r", opts, mode, out);
        });
    };
    const auto call_writable = [&](const T* opts, ma_execution mode) {
        Out<ma_writable_buffer*> lease;
        Out<int64_t> rows;
        ArrowSchema schema{};
        const ma_status st = ma_table_join_writable(f.ctx, f.table, rtable, &k0, &k0, 1, "_l", "_r",
                                                    opts, mode, &schema, &lease.value, 1, &rows.value);
        if (st == MA_OK) {
            if (schema.release) schema.release(&schema);
            ma_writable_buffer_release(lease.value);
        } else {
            CHECK(lease.untouched() && rows.untouched() && !schema.release);
        }
        return st;
    };

    run_suite("ma_table_join_indexers", call_indexers);
    run_suite("ma_table_join", call_join);
    run_suite("ma_table_join_writable", call_writable);

    const T right_idx_valid{sizeof(T), MA_ARROW_ABI_VERSION, MA_JOIN_LEFT, MA_NULL_KEYS_MATCH,
                            MA_JOIN_BUILD_UNIQUE, MA_JOIN_WRITABLE_RIGHT_INDEXER, 0, {0, 0}};
    changed({"ma_table_join_indexers", f.ctx, true, true}, "WRITABLE_RIGHT_INDEXER", MA_EINVAL,
            right_idx_valid, [](T&) {}, call_indexers);
    changed({"ma_table_join", f.ctx, true, true}, "WRITABLE_RIGHT_INDEXER", MA_EINVAL,
            right_idx_valid, [](T&) {}, call_join);
    const Entry writable_entry{"ma_table_join_writable", f.ctx, true, true};
    probe(writable_entry, "WRITABLE_RIGHT_INDEXER valid", MA_OK,
          [&](ma_execution mode) { return call_writable(&right_idx_valid, mode); });
    changed(writable_entry, "WRITABLE_RIGHT_INDEXER INNER", MA_ENOTSUP, right_idx_valid,
            [](T& v) { v.kind = MA_JOIN_INNER; }, call_writable);
    changed(writable_entry, "WRITABLE_RIGHT_INDEXER BUILD_ANY", MA_ENOTSUP, right_idx_valid,
            [](T& v) { v.uniqueness = MA_JOIN_BUILD_ANY; }, call_writable);

    ma_table_release(rtable);
}

void sort_keys(const Fixtures& f) {
    using T = ma_sort_key;
    const Entry entry{"ma_table_sort_indices", f.ctx, true, true};
    const T valid{0, MA_SORT_ASCENDING, 0};
    const auto call = [&](const T* key, ma_execution mode) {
        return produce<ma_column*>(
            [&](ma_column** out) { return ma_table_sort_indices(f.ctx, f.table, key, 1, MA_NULLS_AT_END, mode, out); });
    };
    probe(entry, "valid", MA_OK, [&](ma_execution mode) { return call(&valid, mode); });
    changed(entry, "reserved", MA_EINVAL, valid, [](T& v) { v.reserved = 1; }, call);
    changed(entry, "order 2", MA_EINVAL, valid, [](T& v) { v.order = 2; }, call);
}

// Enumerations passed as scalar arguments. Execution 0 stays within the C++
// range of ma_execution, so the cast is defined.
void scalar_enums(const Fixtures& f) {
    ma_context* ctx = f.ctx;
    const auto K = f.keys.view();
    const auto zero = static_cast<ma_execution>(0);
    probe({"ma_cpu_segment_boundaries", ctx, false, false}, "execution 0", MA_EINVAL, [&](ma_execution) {
        return produce<ma_buffer*>([&](ma_buffer** out) { return ma_cpu_segment_boundaries(ctx, &K, zero, out); });
    });
    probe({"ma_column_factorize", ctx, false, false}, "execution 0", MA_EINVAL, [&](ma_execution) {
        return produce<ma_factorize_result>(
            [&](ma_factorize_result* out) { return ma_column_factorize(ctx, f.key_column, nullptr, zero, out); });
    });
    probe({"ma_buffer_import", ctx, false, false}, "copy_policy 3", MA_EINVAL, [&](ma_execution) {
        return produce<ma_import_result>([&](ma_import_result* out) {
            return ma_buffer_import(ctx, &f.exported, static_cast<ma_copy_policy>(3), out);
        });
    });
    const Entry sort{"ma_column_sort_indices", ctx, true, true};
    const auto sort_call = [&](uint32_t order, uint32_t placement, ma_execution mode) {
        return produce<ma_column*>(
            [&](ma_column** out) { return ma_column_sort_indices(ctx, f.key_column, order, placement, mode, out); });
    };
    probe(sort, "valid", MA_OK, [&](ma_execution mode) { return sort_call(MA_SORT_ASCENDING, MA_NULLS_AT_END, mode); });
    probe(sort, "execution 0", MA_EINVAL, [&](ma_execution) { return sort_call(MA_SORT_ASCENDING, MA_NULLS_AT_END, zero); });
    probe(sort, "order 2", MA_EINVAL, [&](ma_execution mode) { return sort_call(2, MA_NULLS_AT_END, mode); });
    probe(sort, "null_placement 2", MA_EINVAL, [&](ma_execution mode) { return sort_call(MA_SORT_ASCENDING, 2, mode); });
    const Entry filter{"ma_column_filter", ctx, true, true};
    const auto filter_call = [&](uint32_t selection, ma_execution mode) {
        return produce<ma_column*>(
            [&](ma_column** out) { return ma_column_filter(ctx, f.key_column, f.mask, selection, mode, out); });
    };
    probe(filter, "valid", MA_OK, [&](ma_execution mode) { return filter_call(MA_NULL_SELECTION_DROP, mode); });
    probe(filter, "null_selection 2", MA_EINVAL, [&](ma_execution mode) { return filter_call(2, mode); });
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--table") == 0) print_table = true;
    else if (argc != 1) return 2;
    ma_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_CPU;
    options.memory_limit_bytes = 64 << 20;
    ma_context* ctx = nullptr;
    CHECK(ma_context_create(&options, &ctx) == MA_OK);
    context_options();
    {
        const Fixtures fixtures(ctx);
        info_structs(fixtures);
        buffer_views(fixtures);
        fixed_width_views(fixtures);
        csr_options(fixtures);
        segment_options(fixtures);
        import_options(fixtures);
        factorize_options(fixtures);
        predicate_options(fixtures);
        host_routes(fixtures);
        project_options(fixtures);
        top_k_options(fixtures);
        group_aggregate_options(fixtures);
        join_options(fixtures);
        sort_keys(fixtures);
        scalar_enums(fixtures);
    }
    const ma_memory_info end = memory(ctx);
    CHECK(end.owned_bytes == 0 && end.borrowed_bytes == 0 && end.allocation_count == 0 && end.reserved_bytes == 0);
    ma_context_release(ctx);
    std::printf("ABI conformance: %llu probes in %llu calls matched today's struct statuses\n",
                static_cast<unsigned long long>(probes), static_cast<unsigned long long>(calls));
    return 0;
}
