#include "ma_runtime.h"
#include "ma/detail/storage.hpp"
#include <Metal/Metal.hpp>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_statistics.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unistd.h>
using namespace ma::detail;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
extern "C" ma_status ma_probe_set_cache_discard(uint32_t);
extern "C" ma_status ma_probe_cache_discard_info(uint32_t*, uint64_t*, uint64_t);
extern "C" ma_status ma_probe_page_info(uint64_t*, uint64_t);
namespace {
uint64_t checks = 0;
const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
std::array<uint64_t,10> page_info() {
    std::array<uint64_t,10> result{};
    CHECK(ma_probe_page_info(result.data(), result.size()) == MA_OK);
    return result;
}
void no_actual_discard() {
    uint32_t mode = 99;
    std::array<uint64_t,10> values{};
    CHECK(ma_probe_cache_discard_info(&mode, values.data(), values.size()) == MA_OK && mode == 2);
    for (auto value : values) CHECK(value == 0);
}
void policy_cases() {
    std::array<int32_t,8> statuses{};
    std::array<uint32_t,8> flags{};
    flags.fill(VM_PAGE_QUERY_PAGE_PRESENT);
    auto decision = probe_page_decision(statuses,flags);
    CHECK(decision.present == 8 && decision.paged_out == 0 && !decision.triggered);
    flags[0] = VM_PAGE_QUERY_PAGE_PAGED_OUT;
    CHECK(!probe_page_decision(statuses,flags).triggered);
    flags[1] = VM_PAGE_QUERY_PAGE_PAGED_OUT;
    CHECK(probe_page_decision(statuses,flags).triggered);
    for (uint32_t unknown : {0u,0x11u,0x2u,0x80u,0x40u,0x101u,0x80000000u}) {
        flags[7] = unknown;
        decision = probe_page_decision(statuses,flags);
        CHECK(decision.paged_out == 2 && decision.other == 1 && !decision.triggered);
        ++checks;
    }
    flags[7] = VM_PAGE_QUERY_PAGE_PRESENT;
    statuses[7] = KERN_FAILURE;
    decision = probe_page_decision(statuses,flags);
    CHECK(decision.paged_out == 2 && decision.query_failures == 1 && !decision.triggered);
    statuses[7] = 0;
    for (size_t index = 0; index < flags.size(); ++index) flags[index] |= 0x2c;
    decision = probe_page_decision(statuses,flags);
    CHECK(decision.present == 6 && decision.paged_out == 2 && decision.triggered);
    checks += 5;
}
void geometry_cases() {
    for (uintptr_t base : {uintptr_t{0x100000},uintptr_t{0x100040}}) {
        uint64_t last = 0;
        for (size_t index=0; index<8; ++index) {
            const auto offset=probe_page_sample_offset(base,probe_page_min_capacity,page,index);
            CHECK(offset>last && (base+offset)%page==0 && offset>page && offset+page<probe_page_min_capacity);
            last=offset;
            ++checks;
        }
    }
    for (const auto& args : std::array<std::array<uint64_t,4>,5>{{
            {0x100000,probe_page_min_capacity-1,page,0},
            {0x100001,probe_page_min_capacity,page,0},
            {0x100000,probe_page_min_capacity,3,0},
            {0x100000,probe_page_min_capacity,page,8},
            {UINTPTR_MAX-63,probe_page_min_capacity,page,0}}}) {
        bool rejected=false;
        try { probe_page_sample_offset(args[0],args[1],args[2],args[3]); }
        catch(const Error& error) { rejected=error.status==MA_EINVAL; }
        CHECK(rejected);
        ++checks;
    }
}
struct Context {
    ma_context* value=nullptr;
    Context() {
        ma_context_options options{};
        options.struct_size=sizeof(options);
        options.abi_version=MA_RUNTIME_ABI_VERSION;
        options.storage_kind=MA_BUFFER_METAL;
        options.memory_limit_bytes=uint64_t{1}<<30;
        CHECK(ma_context_create(&options,&value)==MA_OK);
    }
    ~Context() { ma_context_release(value); }
};
BufferPtr allocation(ma_context* context,uint64_t logical) {
    auto reservation=reserve(context,padded_capacity(logical,context));
    return allocate_reserved(context,reservation,logical,Fill::unfilled);
}
void print_os_state(const char* label,ma_buffer* owned) {
    const auto base=reinterpret_cast<uintptr_t>(read(owned).data);
    std::array<int32_t,8> statuses{};
    std::array<uint32_t,8> flags{};
    for(size_t index=0;index<8;++index) {
        integer_t disposition=0,refs=0;
        const auto offset=probe_page_sample_offset(base,owned_capacity(owned),page,index);
        statuses[index]=mach_vm_page_query(mach_task_self(),base+offset,&disposition,&refs);
        flags[index]=static_cast<uint32_t>(disposition);
    }
    std::printf("PAGE_OS_CASE %s statuses=[%d,%d,%d,%d,%d,%d,%d,%d] flags=[%u,%u,%u,%u,%u,%u,%u,%u]\n",label,
        statuses[0],statuses[1],statuses[2],statuses[3],statuses[4],statuses[5],statuses[6],statuses[7],
        flags[0],flags[1],flags[2],flags[3],flags[4],flags[5],flags[6],flags[7]);
    const auto decision=probe_page_decision(statuses,flags);
    CHECK(decision.query_failures==0 && decision.paged_out==0 && !decision.triggered);
}
void actual_owned_metal(bool resident) {
    Context context;
    CHECK(ma_probe_set_cache_discard(0)==MA_OK);
    const auto logical=probe_page_min_capacity-64;
    auto buffer=allocation(context.value,logical);
    CHECK(owned_capacity(buffer.get())==probe_page_min_capacity);
    auto* metal=static_cast<MTL::Buffer*>(device_view(buffer.get(),context.value).resource);
    CHECK(metal->setPurgeableState(MTL::PurgeableStateEmpty)==MTL::PurgeableStateNonVolatile);
    CHECK(metal->setPurgeableState(MTL::PurgeableStateNonVolatile)==MTL::PurgeableStateEmpty);
    CHECK(metal->setPurgeableState(MTL::PurgeableStateKeepCurrent)==MTL::PurgeableStateNonVolatile);
    // This unpublished test resource has no live readers. The native backend
    // guarantees pointer alignment; the transition is checked before access.
    CHECK(metal->contents()==read(buffer.get()).data);
    if(resident) {
        auto* bytes=static_cast<volatile uint8_t*>(metal->contents());
        for(size_t index=0;index<8;++index)
            bytes[probe_page_sample_offset(reinterpret_cast<uintptr_t>(metal->contents()),probe_page_min_capacity,page,index)]=0x5a;
    }
    print_os_state(resident?"resident":"discarded-demand-zero",buffer.get());
    buffer.reset();
    CHECK(ma_probe_set_cache_discard(2)==MA_OK);
    auto reuse=allocation(context.value,logical);
    const auto counts=page_info();
    CHECK(counts[0]==1 && counts[1]==8 && counts[3]==0 && counts[5]==0 && counts[6]>0
          && counts[7]==0 && counts[8]==1 && counts[9]==0);
    CHECK(counts[2]+counts[4]==8);
    if(resident) CHECK(counts[2]==8 && counts[4]==0);
    else CHECK(counts[4]>0); // Missing PRESENT is deliberately not PAGED_OUT.
    no_actual_discard();
    checks+=3;
}
void small_and_controls() {
    Context context;
    CHECK(ma_probe_set_cache_discard(2)==MA_OK);
    auto pack=allocation(context.value,240000000);
    CHECK(owned_capacity(pack.get())<probe_page_min_capacity);
    pack.reset();
    pack=allocation(context.value,240000000);
    const auto counters=page_info();
    for(size_t index=0;index<9;++index) CHECK(counters[index]==0);
    CHECK(counters[9]==1);
    no_actual_discard();
    CHECK(ma_probe_page_info(nullptr,10)==MA_EINVAL);
    std::array<uint64_t,10> unchanged{};
    unchanged.fill(19);
    CHECK(ma_probe_page_info(unchanged.data(),9)==MA_EINVAL);
    for(auto value:unchanged) CHECK(value==19);
    CHECK(ma_probe_set_cache_discard(0)==MA_OK);
    for(auto value:page_info()) CHECK(value==0);
    checks+=3;
}
}
int main() {
    policy_cases();
    geometry_cases();
    actual_owned_metal(false);
    actual_owned_metal(true);
    small_and_controls();
    std::printf("PASS: %llu conditional page policy, geometry, actual OS metadata, threshold and API checks.\n",
                static_cast<unsigned long long>(checks));
}
