#include "ma/detail/column.hpp"
#include "ma/detail/cpu.hpp"
#include "ma/detail/keys.hpp"
#include "selection_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <unordered_set>
#include <unistd.h>

namespace {
using namespace ma::detail;
void check_native_array_process(const ArrowArray*);
uint64_t add(uint64_t a, uint64_t b) {
    uint64_t result;
    if (ma_checked_add(a,b,&result) != MA_OK) throw Error(MA_EOVERFLOW,"Arrow size addition overflow");
    return result;
}
uint64_t mul(uint64_t a, uint64_t b) {
    uint64_t result;
    if (ma_checked_mul(a,b,&result) != MA_OK) throw Error(MA_EOVERFLOW,"Arrow size multiplication overflow");
    return result;
}
uint64_t bits_size(uint64_t bits) { return bits / 8 + (bits % 8 != 0); }
const uint8_t* address(const void* base, uint64_t offset, uint64_t length) {
    if (!base) {
        if (length) throw Error(MA_EINVAL,"missing Arrow data buffer");
        return nullptr;
    }
    const auto location = reinterpret_cast<uintptr_t>(base);
    const auto end = add(add(location,offset),length);
    if (end > std::numeric_limits<uintptr_t>::max()) throw Error(MA_EOVERFLOW,"Arrow address range overflow");
    return reinterpret_cast<const uint8_t*>(location + offset);
}
uint64_t offset_at(const void* base, uint64_t index, uint32_t width) {
    const auto* bytes = address(base,mul(index,width),width);
    if (width == 4) {
        int32_t value; std::memcpy(&value,bytes,4);
        if (value < 0) throw Error(MA_EINVAL,"negative Arrow offset");
        return static_cast<uint64_t>(value);
    }
    int64_t value; std::memcpy(&value,bytes,8);
    if (value < 0) throw Error(MA_EINVAL,"negative Arrow offset");
    return static_cast<uint64_t>(value);
}
bool valid_bit(const void* base, uint64_t index) {
    if (!base) return true;
    return (*address(base,index / 8,1) >> (index % 8)) & 1;
}
bool utf8(const uint8_t* data, uint64_t size) {
    for (uint64_t i=0;i<size;) {
        uint32_t value=data[i++], count=0, minimum=0;
        if (value < 0x80) continue;
        if (value >= 0xc2 && value <= 0xdf) { value &= 31; count=1; minimum=0x80; }
        else if (value >= 0xe0 && value <= 0xef) { value &= 15; count=2; minimum=0x800; }
        else if (value >= 0xf0 && value <= 0xf4) { value &= 7; count=3; minimum=0x10000; }
        else return false;
        if (count > size-i) return false;
        for (uint32_t j=0;j<count;++j) { const auto ch=data[i++]; if ((ch&0xc0)!=0x80) return false; value=(value<<6)|(ch&63); }
        if (value<minimum || value>0x10ffff || (value>=0xd800 && value<=0xdfff)) return false;
    }
    return true;
}
// Buffers of live exports, by first byte. A consumer that wraps an export and
// re-exports it (PyArrow does) installs its own release callback but passes our
// buffer pointers through, so import recognizes exports by buffer, not by root.
// An entry lives exactly as long as the export owner holding it; a hit is only
// used while its buffer is still alive (weak_ptr) and in the import context.
struct ExportRegistry {
    pid_t pid = getpid();
    std::mutex mutex;
    std::multimap<const void*, std::weak_ptr<ma_buffer>> buffers;
};
using Registration = std::multimap<const void*, std::weak_ptr<ma_buffer>>::iterator;
// A forked child gets a fresh registry: the parent's may be locked by a thread
// that does not exist in the child, and its buffers are unusable there anyway.
ExportRegistry& export_registry() {
    static std::atomic<ExportRegistry*> current{nullptr};
    auto* registry = current.load(std::memory_order_acquire);
    if (registry && registry->pid == getpid()) return *registry;
    auto* fresh = new ExportRegistry; // an inherited registry is deliberately leaked
    if (current.compare_exchange_strong(registry, fresh, std::memory_order_acq_rel)) return *fresh;
    delete fresh;
    return *registry;
}
// The live exported buffer of ctx spanning exactly [start, start + bytes), if any.
SharedBuffer exported_buffer(ma_context* ctx, const uint8_t* start, uint64_t bytes) {
    if (!start || !bytes) return {};
    std::vector<std::weak_ptr<ma_buffer>> candidates;
    {
        auto& registry = export_registry();
        std::lock_guard lock(registry.mutex);
        const auto range = registry.buffers.equal_range(start);
        for (auto entry = range.first; entry != range.second; ++entry) candidates.push_back(entry->second);
    }
    for (const auto& candidate : candidates) {
        auto buffer = candidate.lock();
        if (!buffer) continue;
        try {
            const auto view = read(buffer.get(), ctx); // throws for another context or process
            if (view.data == start && view.size == bytes) return buffer;
        } catch (const Error&) {}
    }
    return {};
}
struct BufferPlan {
    enum class Kind { Copy, Bitmap, Offsets, Zero, Retain } kind = Kind::Zero;
    const void* source = nullptr;
    uint64_t bytes = 0, start = 0, count = 0, base = 0;
    uint32_t width = 0;
    SharedBuffer retained; // Retain: an existing native buffer holding exactly these bytes
};
struct ArrayPlan {
    std::shared_ptr<const Schema> schema;
    int64_t length = 0, null_count = 0;
    std::vector<BufferPlan> buffers;
    std::vector<std::unique_ptr<ArrayPlan>> children;
    std::unique_ptr<ArrayPlan> dictionary;
    // capacity counts every payload buffer; reserve only the ones to allocate.
    uint64_t copied = 0, capacity = 0, reserve = 0, empty_arrays = 0;
};
struct Planner {
    ma_context* context;
    uint64_t nodes = 0;
    std::unordered_set<const ArrowArray*> active;
    bool retain = true; // false for MA_COPY_ALWAYS
    // After validation: share a buffer instead of copying it when its exact
    // normalized bytes already are one of ctx's live exported buffers. Offsets
    // must already start at zero and bitmaps on a byte, with zero tail bits.
    void adopt(BufferPlan& buffer) const {
        if (!retain || !buffer.bytes) return;
        const uint8_t* start = nullptr;
        if (buffer.kind == BufferPlan::Kind::Copy) start = static_cast<const uint8_t*>(buffer.source);
        else if (buffer.kind == BufferPlan::Kind::Bitmap) {
            if (buffer.start % 8) return;
            start = address(buffer.source, buffer.start / 8, buffer.bytes);
        } else if (buffer.kind == BufferPlan::Kind::Offsets) {
            if (buffer.base) return;
            start = address(buffer.source, mul(buffer.start, buffer.width), buffer.bytes);
        } else return;
        auto native = exported_buffer(context, start, buffer.bytes);
        if (!native) return;
        if (buffer.kind == BufferPlan::Kind::Bitmap && buffer.count % 8 &&
            (start[buffer.bytes - 1] >> (buffer.count % 8)))
            return;
        buffer.kind = BufferPlan::Kind::Retain;
        buffer.retained = std::move(native);
    }
    std::unique_ptr<ArrayPlan> build(const ArrowArray* input, std::shared_ptr<const Schema> schema,
                                    uint64_t start, uint64_t length, uint32_t depth=0) {
        if (!input || !input->release) throw Error(MA_EINVAL,"Arrow array is missing or released");
        check_native_array_process(input);
        if (depth > 64 || ++nodes > 65536) throw Error(MA_EINVAL,"Arrow array nesting/node limit exceeded");
        if (!active.insert(input).second) throw Error(MA_EINVAL,"cyclic Arrow array");
        struct Pop { std::unordered_set<const ArrowArray*>& set; const ArrowArray* pointer; ~Pop(){set.erase(pointer);} } pop{active,input};
        if (input->length < 0 || input->offset < 0 || input->null_count < -1 || input->null_count > input->length)
            throw Error(MA_EINVAL,"invalid Arrow length, offset or null count");
        if (add(static_cast<uint64_t>(input->offset),static_cast<uint64_t>(input->length)) > INT64_MAX)
            throw Error(MA_EOVERFLOW,"Arrow offset plus length exceeds int64");
        if (add(start,length) > static_cast<uint64_t>(input->length)) throw Error(MA_EINVAL,"Arrow child range is too short");
        if (input->n_children != static_cast<int64_t>(schema->children.size()) || (input->n_children && !input->children))
            throw Error(MA_EINVAL,"Arrow children disagree with schema");
        if (bool(input->dictionary) != bool(schema->dictionary)) throw Error(MA_EINVAL,"Arrow dictionary disagrees with schema");
        const auto kind=schema->layout.kind;
        const int64_t buffer_count = kind==LayoutKind::Null ? 0 :
            (kind==LayoutKind::Struct || kind==LayoutKind::FixedList ? 1 : (kind==LayoutKind::Binary ? 3 : 2));
        if (input->n_buffers != buffer_count || (buffer_count && !input->buffers))
            throw Error(MA_EINVAL,"Arrow buffer count disagrees with physical layout");
        auto result=std::make_unique<ArrayPlan>();
        result->schema=std::move(schema); result->length=static_cast<int64_t>(length);
        result->buffers.resize(static_cast<size_t>(buffer_count));
        result->empty_arrays=length==0;
        const auto physical=add(static_cast<uint64_t>(input->offset),start);
        const void* validity=buffer_count ? input->buffers[0] : nullptr;
        uint64_t nulls=0;
        if (kind==LayoutKind::Null) nulls=length;
        else {
            if (!validity && input->null_count>0) throw Error(MA_EINVAL,"nulls require an Arrow validity bitmap");
            if (length && validity) {
                address(validity,0,bits_size(add(physical,length)));
                // The entire bitmap range is checked above; count complete
                // words rather than validating its address again for each bit.
                nulls=length-cpu::count_set(static_cast<const uint8_t*>(validity),physical,length);
            }
        }
        if (input->null_count >= 0 && ((start==0 && length==static_cast<uint64_t>(input->length)) || input->null_count==0) &&
            nulls != static_cast<uint64_t>(input->null_count))
            throw Error(MA_EINVAL,"Arrow null count disagrees with bitmap");
        // Preserve field nullability as schema metadata. Physical child nulls
        // can be masked by a null parent even for a non-nullable child field;
        // a local bitmap check cannot validate that logical ancestor contract.
        result->null_count=static_cast<int64_t>(nulls);
        if (kind!=LayoutKind::Null && nulls)
            result->buffers[0]={BufferPlan::Kind::Bitmap,validity,bits_size(length),physical,length,0,0,{}};
        const auto& layout=result->schema->layout;
        if (kind==LayoutKind::Fixed) {
            const auto bytes=mul(length,layout.byte_width);
            const auto* data = length && input->buffers[1] ? address(input->buffers[1],mul(physical,layout.byte_width),bytes) : nullptr;
            if (bytes && !data && nulls!=length) throw Error(MA_EINVAL,"missing non-null Arrow values");
            result->buffers[1]={data ? BufferPlan::Kind::Copy : BufferPlan::Kind::Zero,data,bytes,0,0,0,0,{}};
        } else if (kind==LayoutKind::Boolean) {
            if (length && !input->buffers[1] && nulls!=length) throw Error(MA_EINVAL,"missing Arrow boolean values");
            if (length && input->buffers[1]) address(input->buffers[1],0,bits_size(add(physical,length)));
            result->buffers[1]={input->buffers[1] ? BufferPlan::Kind::Bitmap : BufferPlan::Kind::Zero,input->buffers[1],bits_size(length),physical,length,0,0,{}};
        } else if (kind==LayoutKind::Binary || kind==LayoutKind::List) {
            uint64_t begin=0,end=0;
            if (length) {
                begin=offset_at(input->buffers[1],physical,layout.offset_width); end=begin;
                for (uint64_t i=1;i<=length;++i) {
                    const auto next=offset_at(input->buffers[1],physical+i,layout.offset_width);
                    if (next<end) throw Error(MA_EINVAL,"non-monotonic Arrow offsets");
                    end=next;
                }
            }
            result->buffers[1]={length ? BufferPlan::Kind::Offsets : BufferPlan::Kind::Zero,input->buffers[1],mul(add(length,1),layout.offset_width),physical,add(length,1),begin,layout.offset_width,{}};
            if (kind==LayoutKind::Binary) {
                const auto bytes=end-begin;
                const auto* data=bytes ? address(input->buffers[2],begin,bytes) : nullptr;
                result->buffers[2]={BufferPlan::Kind::Copy,data,bytes,0,0,0,0,{}};
                if (result->schema->format=="u" || result->schema->format=="U") {
                    for (uint64_t i=0;i<length;++i) if (valid_bit(validity,physical+i)) {
                        const auto left=offset_at(input->buffers[1],physical+i,layout.offset_width);
                        const auto right=offset_at(input->buffers[1],physical+i+1,layout.offset_width);
                        if (right>left && !utf8(address(input->buffers[2],left,right-left),right-left))
                            throw Error(MA_EINVAL,"invalid UTF-8 Arrow string");
                    }
                }
            } else {
                result->children.push_back(build(input->children[0],result->schema->children[0],begin,end-begin,depth+1));
            }
        } else if (kind==LayoutKind::Struct || kind==LayoutKind::FixedList) {
            const uint64_t child_start=length ? (kind==LayoutKind::FixedList ? mul(physical,static_cast<uint64_t>(layout.list_size)) : physical) : 0;
            const uint64_t child_length=kind==LayoutKind::FixedList ? mul(length,static_cast<uint64_t>(layout.list_size)) : length;
            for (size_t i=0;i<result->schema->children.size();++i)
                result->children.push_back(build(input->children[i],result->schema->children[i],child_start,child_length,depth+1));
        }
        if (input->dictionary) {
            if (input->dictionary->length < 0) throw Error(MA_EINVAL,"negative dictionary length");
            result->dictionary=build(input->dictionary,result->schema->dictionary,0,static_cast<uint64_t>(input->dictionary->length),depth+1);
            // Dictionary indices are integer storage. Check defined indices only.
            const bool is_signed=std::string("csil").find(result->schema->format)!=std::string::npos;
            for (uint64_t i=0;i<length;++i) if (valid_bit(validity,physical+i)) {
                const auto* bytes=address(input->buffers[1],mul(physical+i,layout.byte_width),layout.byte_width);
                uint64_t index=0;
                if (is_signed) {
                    int64_t signed_index=0;
                    if (layout.byte_width==1) {int8_t value;std::memcpy(&value,bytes,1);signed_index=value;}
                    else if (layout.byte_width==2) {int16_t value;std::memcpy(&value,bytes,2);signed_index=value;}
                    else if (layout.byte_width==4) {int32_t value;std::memcpy(&value,bytes,4);signed_index=value;}
                    else std::memcpy(&signed_index,bytes,8);
                    if (signed_index<0) throw Error(MA_EINVAL,"negative Arrow dictionary index");
                    index=static_cast<uint64_t>(signed_index);
                } else {
                    if (layout.byte_width==1) {uint8_t value;std::memcpy(&value,bytes,1);index=value;}
                    else if (layout.byte_width==2) {uint16_t value;std::memcpy(&value,bytes,2);index=value;}
                    else if (layout.byte_width==4) {uint32_t value;std::memcpy(&value,bytes,4);index=value;}
                    else std::memcpy(&index,bytes,8);
                }
                if (index>=static_cast<uint64_t>(input->dictionary->length)) throw Error(MA_EINVAL,"Arrow dictionary index exceeds dictionary");
            }
        }
        for (auto& buffer:result->buffers) if (buffer.bytes) {
            adopt(buffer);
            if (buffer.kind==BufferPlan::Kind::Retain) {
                result->capacity=add(result->capacity,owned_capacity(buffer.retained.get()));
                continue;
            }
            const auto padded=padded_capacity(buffer.bytes,context);
            result->capacity=add(result->capacity,padded);
            result->copied=add(result->copied,buffer.bytes);
            result->reserve=add(result->reserve,padded);
        }
        auto accumulate=[&](const ArrayPlan& child) {
            result->copied=add(result->copied,child.copied); result->capacity=add(result->capacity,child.capacity);
            result->reserve=add(result->reserve,child.reserve);
            result->empty_arrays=add(result->empty_arrays,child.empty_arrays);
        };
        for (const auto& child:result->children) accumulate(*child);
        if (result->dictionary) accumulate(*result->dictionary);
        return result;
    }
};
std::shared_ptr<const ArrayData> materialize(ma_context* ctx, const ArrayPlan& plan, Reservation& reservation,
                                            bool gpu_key_snapshot = false) {
    auto result=std::make_shared<ArrayData>();
    result->schema=plan.schema;result->length=plan.length;result->null_count=plan.null_count;
    result->copied_bytes=plan.copied; result->owned_capacity_bytes=plan.capacity;result->normalized_empty_arrays=plan.empty_arrays;
    result->buffers.reserve(plan.buffers.size());
    for (const auto& buffer:plan.buffers) {
        if (!buffer.bytes) {result->buffers.emplace_back();continue;}
        if (buffer.kind==BufferPlan::Kind::Retain) {result->buffers.push_back(buffer.retained);continue;}
        // Copy and Bitmap overwrite every logical byte, including the last
        // partial bitmap byte. Keep zero fill for Zero and Offsets buffers.
        const auto fill=buffer.kind==BufferPlan::Kind::Copy || buffer.kind==BufferPlan::Kind::Bitmap
            ? Fill::unfilled : Fill::zero;
        bool from_cache = false;
        auto output=allocate_reserved(ctx,reservation,buffer.bytes,fill,&from_cache);
        auto* data=mutable_data(output.get());
        if (buffer.kind==BufferPlan::Kind::Copy) {
            const auto bytes = static_cast<size_t>(buffer.bytes);
            if (gpu_key_snapshot && from_cache) copy_metal_key_values(data, buffer.source, bytes);
            else std::memcpy(data, buffer.source, bytes);
        } else if (buffer.kind==BufferPlan::Kind::Bitmap) {
            const auto* source=static_cast<const uint8_t*>(buffer.source);
            if (buffer.start%8==0) {
                std::memcpy(data,source+buffer.start/8,static_cast<size_t>(buffer.bytes));
                if (buffer.count%8) data[buffer.bytes-1]&=static_cast<uint8_t>((1u<<(buffer.count%8))-1);
            } else {
                cpu::BitWriter writer(data);
                writer.copy(source,buffer.start,buffer.count);
                writer.finish();
            }
        } else if (buffer.kind==BufferPlan::Kind::Offsets) {
            for (uint64_t i=0;i<buffer.count;++i) {
                const auto value=offset_at(buffer.source,buffer.start+i,buffer.width)-buffer.base;
                if (buffer.width==4) {const auto small=static_cast<int32_t>(value);std::memcpy(data+i*4,&small,4);}
                else {const auto large=static_cast<int64_t>(value);std::memcpy(data+i*8,&large,8);}
            }
        }
        result->buffers.emplace_back(std::move(output));
    }
    for (const auto& child:plan.children) result->children.push_back(materialize(ctx,*child,reservation));
    if (plan.dictionary) result->dictionary=materialize(ctx,*plan.dictionary,reservation);
    return result;
}
void release_array(ArrowArray& array) noexcept { if (array.release) {try {array.release(&array);}catch(...){} array.release=nullptr;} }
struct BorrowedArray {
    ArrowArray array{};
    ~BorrowedArray() { release_array(array); }
};

void require_witness(const void* allocation, uint64_t capacity, const void* buffer,
                     uint64_t offset, uint64_t length) {
    const auto start = reinterpret_cast<uintptr_t>(address(buffer, offset, length));
    const auto base = reinterpret_cast<uintptr_t>(allocation);
    const auto end = add(base, capacity);
    if (!allocation || start < base || start > end || length > end - start)
        throw Error(MA_ENOTSUP, "integer key bytes lie outside their immutable owner");
}
void release_schema(ArrowSchema& schema) noexcept { if (schema.release) {try {schema.release(&schema);}catch(...){} schema.release=nullptr;} }
struct ArrayOwner {
    pid_t pid=getpid();
    std::shared_ptr<const ArrayData> data;
    std::vector<const void*> buffers;
    std::vector<ArrowArray*> children;
    ArrowArray* dictionary=nullptr;
    ExportRegistry* registry=nullptr;
    std::vector<Registration> registrations;
    ~ArrayOwner() {
        if (registry && registry->pid==getpid() && !registrations.empty()) {
            std::lock_guard lock(registry->mutex);
            for (const auto& entry:registrations) registry->buffers.erase(entry);
        }
        for (auto* child:children) {release_array(*child);delete child;}
        if (dictionary) {release_array(*dictionary);delete dictionary;}
    }
};
void exported_release(ArrowArray* array) noexcept {
    if (!array || !array->release) return;
    auto* owner=static_cast<ArrayOwner*>(array->private_data);
    if (!owner || owner->pid!=getpid()) return;
    array->release=nullptr;array->private_data=nullptr;
    delete owner;
}
void export_view(std::shared_ptr<const ArrayData> data,int64_t offset,int64_t length,int64_t null_count,ArrowArray* out) {
    if (!out || out->release) throw Error(MA_EINVAL,"Arrow array output must be released");
    auto owner=std::make_unique<ArrayOwner>(); owner->data=std::move(data);
    const auto& value=*owner->data;
    owner->buffers.reserve(value.buffers.size());
    for (const auto& buffer:value.buffers) owner->buffers.push_back(buffer ? read(buffer.get()).data : nullptr);
    {
        auto& registry=export_registry();
        owner->registry=&registry;
        owner->registrations.reserve(value.buffers.size());
        std::lock_guard lock(registry.mutex);
        for (size_t i=0;i<value.buffers.size();++i)
            if (owner->buffers[i] && read(value.buffers[i].get()).size)
                owner->registrations.push_back(registry.buffers.emplace(owner->buffers[i],value.buffers[i]));
    }
    owner->children.reserve(value.children.size());
    for (const auto& child:value.children) {
        auto item=std::make_unique<ArrowArray>();
        export_array(child,item.get());owner->children.push_back(item.release());
    }
    if (value.dictionary) {auto item=std::make_unique<ArrowArray>();export_array(value.dictionary,item.get());owner->dictionary=item.release();}
    ArrowArray result{};
    result.length=length;result.null_count=null_count;result.offset=offset;result.n_buffers=static_cast<int64_t>(owner->buffers.size());
    result.n_children=static_cast<int64_t>(owner->children.size());result.buffers=owner->buffers.empty()?nullptr:owner->buffers.data();
    result.children=owner->children.empty()?nullptr:owner->children.data();result.dictionary=owner->dictionary;
    result.release=exported_release;result.private_data=owner.get();*out=result;owner.release();
}
void check_native_array_process(const ArrowArray* array) {
    if (array->release != exported_release) return;
    const auto* owner=static_cast<const ArrayOwner*>(array->private_data);
    if (!owner || owner->pid!=getpid())
        throw Error(MA_ESTATE,"inherited Arrow array is unusable after fork");
}
}

struct ma_column {
    std::atomic<uint64_t> refs{1};
    pid_t pid=getpid();
    ma_context* context;
    std::shared_ptr<const ma::detail::ArrayData> data;
    ma_column(ma_context* ctx,std::shared_ptr<const ma::detail::ArrayData> value):context(ctx),data(std::move(value)){ma_context_retain(context);}
    ~ma_column(){ma_context_release(context);}
};
namespace ma::detail {
ma_arrow_import_options import_options(const ma_arrow_import_options* input) {
    ma_arrow_import_options result{sizeof(result),MA_ARROW_ABI_VERSION,MA_COPY_AUTO,0,1048576,INT64_MAX,{0,0}};
    if (input) {
        if (input->struct_size<sizeof(*input) || input->abi_version!=MA_ARROW_ABI_VERSION || input->flags || input->reserved[0] || input->reserved[1] || input->max_rows<0)
            throw Error(MA_EINVAL,"invalid Arrow import options");
        result=*input;
    }
    if (result.copy_policy!=MA_COPY_AUTO && result.copy_policy!=MA_COPY_NEVER && result.copy_policy!=MA_COPY_ALWAYS)
        throw Error(MA_EINVAL,"invalid Arrow copy policy");
    return result;
}
std::shared_ptr<const ArrayData> import_array_data(ma_context* ctx,const ArrowArray* array,std::shared_ptr<const Schema> schema,
                                                  const ma_arrow_import_options& options, ma_execution execution) {
    check_context(ctx);
    if (!array || array->length<0) throw Error(MA_EINVAL,"invalid Arrow array length");
    if (array->length>options.max_rows) throw Error(MA_EOOM,"Arrow array exceeds declared row bound");
    const bool gpu_key_snapshot = cpu::gpu_route(execution) && storage_kind(ctx) == MA_BUFFER_METAL &&
                                  selection::integer_storage(*schema) && !extension(*schema);
    Planner planner{ctx,0,{},options.copy_policy!=MA_COPY_ALWAYS};
    auto plan=planner.build(array,std::move(schema),0,static_cast<uint64_t>(array->length));
    // NEVER admits only arrays whose every payload byte is already ctx's: its
    // own unmodified exports. Foreign capacities are unknown, so no borrowing.
    if (options.copy_policy==MA_COPY_NEVER && plan->copied)
        throw Error(MA_ENOTSUP,"MA_COPY_NEVER: Arrow array is not an unmodified export of this context");
    auto reservation=reserve(ctx,plan->reserve);
    return materialize(ctx,*plan,reservation,gpu_key_snapshot);
}
const std::shared_ptr<const ArrayData>& column_data(const ma_column* column,ma_context* expected) {
    if (!column) throw Error(MA_EINVAL,"null column");
    if (column->pid!=getpid()) throw Error(MA_ESTATE,"inherited Arrow column is unusable after fork");
    if (expected) {check_context(expected);if (column->context!=expected) throw Error(MA_EINVAL,"column belongs to another context");}
    return column->data;
}
ColumnPtr make_column(ma_context* ctx,std::shared_ptr<const ArrayData> data) {
    check_context(ctx);return ColumnPtr(new ma_column(ctx,std::move(data)));
}
void export_array(std::shared_ptr<const ArrayData> data,ArrowArray* out) {
    if (!data) throw Error(MA_EINVAL,"missing Arrow array data");
    const auto length=data->length,null_count=data->null_count;
    export_view(std::move(data),0,length,null_count,out);
}
void export_slice(std::shared_ptr<const ArrayData> data,int64_t offset,int64_t length,ArrowArray* out) {
    if (!data || offset<0 || length<0 || offset>data->length-length) throw Error(MA_EINVAL,"invalid Arrow array slice");
    int64_t nulls=0;
    if (data->schema->layout.kind==LayoutKind::Null) nulls=length;
    else if (data->buffers[0])
        nulls=length-static_cast<int64_t>(cpu::count_set(read(data->buffers[0].get()).data,static_cast<uint64_t>(offset),static_cast<uint64_t>(length)));
    export_view(std::move(data),offset,length,nulls,out);
}
void export_batch(const std::vector<ColumnSlice>& columns,int64_t length,ArrowArray* out) {
    if (!out || out->release) throw Error(MA_EINVAL,"Arrow array output must be released");
    auto owner=std::make_unique<ArrayOwner>();
    owner->buffers.push_back(nullptr);
    owner->children.reserve(columns.size());
    for (const auto& column:columns) {
        if (column.length!=length) throw Error(MA_EINVAL,"record batch columns have different lengths");
        auto item=std::make_unique<ArrowArray>();
        export_slice(column.data,column.offset,column.length,item.get());owner->children.push_back(item.release());
    }
    ArrowArray result{};
    result.length=length;result.n_buffers=1;result.buffers=owner->buffers.data();
    result.n_children=static_cast<int64_t>(owner->children.size());result.children=owner->children.empty()?nullptr:owner->children.data();
    result.release=exported_release;result.private_data=owner.get();*out=result;owner.release();
}
}
namespace {
template<class Fn> ma_status column_api(const ma_column* column,Fn&& fn) noexcept {
    try {ma::detail::column_data(column);return ma::detail::api(column->context,std::forward<Fn>(fn));}
    catch(const ma::detail::Error& error){return error.status;}catch(...){return MA_EBACKEND;}
}
}
namespace {
struct SnapshotBitmap {
    const uint8_t* source;
    uint64_t start, count;
};

// Append one input validity slice. Only the byte shared with the preceding
// slice is read from the destination. Full interior bytes can be copied or
// shifted in bulk, and the final partial byte always has zero padding bits.
void append_snapshot_validity(uint8_t* output, uint64_t written, const SnapshotBitmap& part) {
    using ma::detail::cpu::load_bits;
    using ma::detail::cpu::low_bits;
    auto* dst = output + written / 8;
    uint64_t start = part.start, left = part.count;
    const auto used = static_cast<unsigned>(written % 8);
    if (used) {
        const auto n = static_cast<unsigned>(std::min<uint64_t>(8 - used, left));
        const auto bits = part.source ? load_bits(part.source, start, n) : low_bits(n);
        *dst++ |= static_cast<uint8_t>(bits << used);
        start += n;
        left -= n;
    }
    const size_t bytes = static_cast<size_t>(left / 8);
    if (bytes) {
        if (!part.source) {
            std::memset(dst, 0xff, bytes);
        } else {
            const auto* src = part.source + start / 8;
            const auto shift = static_cast<unsigned>(start % 8);
            if (!shift) {
                std::memcpy(dst, src, bytes);
            } else {
                // Each output byte spans two adjacent logical source bytes.
                for (size_t i = 0; i < bytes; ++i)
                    dst[i] = static_cast<uint8_t>((src[i] >> shift) | (src[i + 1] << (8 - shift)));
            }
        }
    }
    const auto tail = static_cast<unsigned>(left % 8);
    if (tail) dst[bytes] = static_cast<uint8_t>(part.source ? load_bits(part.source, start + bytes * 8, tail)
                                                            : low_bits(tail));
}
}

extern "C" {
ma_status ma_chunked_snapshot_i64_for_gpu(ma_context* ctx, const ArrowSchema* schema, const ArrowArray* chunks,
                                         int64_t num_chunks, ma_chunked_column** out, uint64_t* copied_bytes) {
    using namespace ma::detail;
    return api(ctx, [&] {
        if (!out || !copied_bytes || static_cast<void*>(out) == static_cast<void*>(copied_bytes) ||
            num_chunks < 0 || (num_chunks && !chunks))
            throw Error(MA_EINVAL, "invalid fact snapshot arguments");
        if (static_cast<uint64_t>(num_chunks) > MA_ARROW_MAX_CHUNKS)
            throw Error(MA_EOOM, "fact snapshot exceeds native chunk limit");
        auto type = clone_schema(schema);
        if (type->format != "l" || type->dictionary || extension(*type) || storage_kind(ctx) != MA_BUFFER_METAL)
            throw Error(MA_ENOTSUP, "fact snapshot requires plain Int64 and Metal storage");

        std::vector<SnapshotSpan> values;
        std::vector<SnapshotBitmap> validity;
        values.reserve(static_cast<size_t>(num_chunks));
        validity.reserve(static_cast<size_t>(num_chunks));
        uint64_t rows = 0, nulls = 0, empty_chunks = 0, separate_capacity = 0;
        for (int64_t i = 0; i < num_chunks; ++i) {
            if (chunks[i].length < 0) throw Error(MA_EINVAL, "negative fact chunk length");
            Planner planner{ctx, 0, {}};
            auto plan = planner.build(&chunks[i], type, 0, static_cast<uint64_t>(chunks[i].length));
            const auto& bitmap = plan->buffers[0];
            const auto& data = plan->buffers[1];
            if (bitmap.kind == BufferPlan::Kind::Retain || data.kind == BufferPlan::Kind::Retain)
                throw Error(MA_ENOTSUP, "use the ordinary importer for retained native exports");
            if (!plan->length) {
                ++empty_chunks;
                continue;
            }
            separate_capacity = add(separate_capacity, plan->capacity);
            rows = add(rows, static_cast<uint64_t>(plan->length));
            const auto end = mul(rows, sizeof(int64_t));
            if (end > SIZE_MAX) throw Error(MA_EOVERFLOW, "fact snapshot exceeds host address space");
            nulls += static_cast<uint64_t>(plan->null_count);
            values.push_back({static_cast<const uint8_t*>(data.source), static_cast<size_t>(end)});
            validity.push_back({static_cast<const uint8_t*>(bitmap.source), bitmap.start,
                                static_cast<uint64_t>(plan->length)});
        }

        const uint64_t value_bytes = mul(rows, sizeof(int64_t)), bitmap_bytes = nulls ? bits_size(rows) : 0;
        const auto capacity = add(value_bytes ? padded_capacity(value_bytes, ctx) : 0,
                                  bitmap_bytes ? padded_capacity(bitmap_bytes, ctx) : 0);
        // A small nullable chunk can force a full-column bitmap alongside many
        // all-valid chunks. Preserve the space available to the subsequent GPU query.
        if (capacity > separate_capacity)
            throw Error(MA_ENOTSUP, "packing fact validity would increase retained buffer capacity");
        auto reservation = reserve(ctx, capacity);
        auto result = std::make_shared<ArrayData>();
        result->schema = type;
        result->length = static_cast<int64_t>(rows);
        result->null_count = static_cast<int64_t>(nulls);
        result->copied_bytes = add(value_bytes, bitmap_bytes);
        result->owned_capacity_bytes = capacity;
        result->normalized_empty_arrays = empty_chunks;
        result->buffers.resize(2);
        if (value_bytes) {
            bool reused = false;
            result->buffers[1] = allocate_reserved(ctx, reservation, value_bytes, Fill::unfilled, &reused);
            copy_metal_snapshot_values(mutable_data(result->buffers[1].get()), values.data(), values.size(), reused);
        }
        if (bitmap_bytes) {
            result->buffers[0] = allocate_reserved(ctx, reservation, bitmap_bytes, Fill::unfilled);
            auto* dst = mutable_data(result->buffers[0].get());
            uint64_t written = 0;
            for (const auto& part : validity) {
                append_snapshot_validity(dst, written, part);
                written += part.count;
            }
        }
        std::vector<std::shared_ptr<const ArrayData>> packed;
        if (num_chunks) packed.push_back(result);
        auto collection = make_chunked(ctx, std::move(type), std::move(packed));
        *copied_bytes = result->copied_bytes;
        *out = collection.release();
    });
}

ma_status ma_column_import(ma_context* ctx,ArrowArray* array,ArrowSchema* schema,const ma_arrow_import_options* options,ma_column** out) {
    return ma_column_import_for_execution(ctx, array, schema, options, MA_EXECUTION_CPU, out);
}
ma_status ma_column_import_for_execution(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
                                         const ma_arrow_import_options* options, ma_execution execution, ma_column** out) {
    return ma::detail::api(ctx,[&] {
        if (!out || !array || !schema) throw Error(MA_EINVAL,"null Arrow import argument");
        const auto settings=ma::detail::import_options(options);
        auto copied_schema=ma::detail::clone_schema(schema);
        auto data=ma::detail::import_array_data(ctx,array,std::move(copied_schema),settings,execution);
        auto column=ma::detail::make_column(ctx,std::move(data));
        // Move producer roots only after every fallible allocation/validation.
        ArrowArray moved_array=*array;ArrowSchema moved_schema=*schema;
        array->release=nullptr;schema->release=nullptr;
        release_array(moved_array);release_schema(moved_schema);
        *out=column.release();
    });
}
ma_status ma_column_import_integer_nocopy(ma_context* ctx, ArrowArray* array, ArrowSchema* schema,
        const void* values_base, uint64_t values_capacity, const void* validity_base, uint64_t validity_capacity,
        ma_column** out) {
    using namespace ma::detail;
    return api(ctx, [&] {
        if (!out || !array || !schema || array->length < 0) throw Error(MA_EINVAL, "invalid integer import arguments");
        if (storage_kind(ctx) != MA_BUFFER_METAL) throw Error(MA_ENOTSUP, "no-copy import requires Metal storage");
        const auto type = clone_schema(schema);
        if (!selection::integer_storage(*type) || extension(*type))
            throw Error(MA_ENOTSUP, "no-copy import requires a plain integer key");
        if (!array->release || array->offset < 0 || array->n_buffers != 2 || !array->buffers)
            throw Error(MA_EINVAL, "invalid Arrow integer array descriptor");
        check_native_array_process(array);
        const auto length = static_cast<uint64_t>(array->length);
        const auto offset = static_cast<uint64_t>(array->offset);
        const auto end_row = add(offset, length);
        if (end_row > INT64_MAX) throw Error(MA_EOVERFLOW, "Arrow offset plus length exceeds int64");
        // Planner counts nulls by reading the bitmap. Verify the exact sliced
        // byte spans first, including a possibly partial first/last bitmap byte.
        if (length && array->buffers[0])
            require_witness(validity_base, validity_capacity, array->buffers[0], offset / 8, bits_size(end_row) - offset / 8);
        if (length && array->buffers[1])
            require_witness(values_base, values_capacity, array->buffers[1], mul(offset, type->layout.byte_width),
                            mul(length, type->layout.byte_width));
        Planner planner{ctx, 0, {}, false};
        const auto plan = planner.build(array, type, 0, length);

        auto data = std::make_shared<ArrayData>();
        data->schema = type;
        data->length = plan->length;
        data->null_count = plan->null_count;
        data->normalized_empty_arrays = plan->empty_arrays;
        data->buffers.resize(2);
        auto owner = std::make_shared<BorrowedArray>();
        const auto& values = plan->buffers[1];
        if (values.bytes && (!values.source || reinterpret_cast<uintptr_t>(values.source) % type->layout.byte_width))
            throw Error(MA_ENOTSUP, "no-copy import requires element-aligned integer values");
        const auto& valid = plan->buffers[0];
        const uint8_t* bitmap = nullptr;
        if (valid.bytes) {
            if (valid.start % 8) throw Error(MA_ENOTSUP, "no-copy validity must start on a byte boundary");
            bitmap = address(valid.source, valid.start / 8, valid.bytes);
            if (valid.count % 8 && (bitmap[valid.bytes - 1] >> (valid.count % 8)))
                throw Error(MA_ENOTSUP, "no-copy validity requires zero unused tail bits");
        }
        // IPC commonly places the bitmap immediately before the values. A
        // first Metal registration can split the VM region of their shared
        // boundary page. Register adjoining spans of the same owner together.
        const uint64_t v = reinterpret_cast<uintptr_t>(values.source);
        const uint64_t b = reinterpret_cast<uintptr_t>(bitmap);
        const auto v_end = add(v, values.bytes), b_end = add(b, valid.bytes);
        const auto page = static_cast<uint64_t>(getpagesize());
        if (bitmap && values.bytes && values_base == validity_base && values_capacity == validity_capacity &&
            v / page <= (b_end - 1) / page && b / page <= (v_end - 1) / page) {
            const auto first = std::min(v, b), end = std::max(v_end, b_end);
            auto pages = wrap_immutable(ctx, reinterpret_cast<const void*>(first), end - first,
                                        values_base, values_capacity, owner);
            const auto slice = [&](uint64_t addr, uint64_t size) {
                ma_buffer* part = nullptr;
                const auto rc = ma_buffer_slice(pages.get(), addr - first, size, &part);
                if (rc != MA_OK) throw Error(rc, "failed to slice no-copy key registration");
                return SharedBuffer(BufferPtr(part));
            };
            data->buffers[0] = slice(b, valid.bytes);
            data->buffers[1] = slice(v, values.bytes);
        } else {
            if (values.bytes)
                data->buffers[1] = wrap_immutable(ctx, values.source, values.bytes, values_base, values_capacity, owner);
            if (bitmap)
                data->buffers[0] = wrap_immutable(ctx, bitmap, valid.bytes, validity_base, validity_capacity, owner);
        }
        auto column = make_column(ctx, std::move(data));
        owner->array = *array;
        array->release = nullptr;
        ArrowSchema moved_schema = *schema;
        schema->release = nullptr;
        release_schema(moved_schema);
        *out = column.release();
    });
}
void ma_column_retain(ma_column* value){if(value && value->pid==getpid())value->refs.fetch_add(1,std::memory_order_relaxed);}
void ma_column_release(ma_column* value){if(value && value->pid==getpid() && value->refs.fetch_sub(1,std::memory_order_acq_rel)==1)delete value;}
ma_status ma_column_get_info(const ma_column* column,ma_column_info* out) {
    return column_api(column,[&] {
        if(!out || out->struct_size<sizeof(*out) || out->abi_version!=MA_ARROW_ABI_VERSION)throw Error(MA_EINVAL,"initialize column info size/version");
        const auto& d=*column->data;
        *out={sizeof(*out),MA_ARROW_ABI_VERSION,d.length,d.null_count,0,d.copied_bytes,d.owned_capacity_bytes,d.normalized_empty_arrays};
    });
}
ma_status ma_column_export(const ma_column* column,ArrowArray* out_array,ArrowSchema* out_schema) {
    return column_api(column,[&] {
        if(!out_array || out_array->release || !out_schema || out_schema->release)throw Error(MA_EINVAL,"Arrow export outputs must be released");
        ArrowArray array{};ArrowSchema schema{};
        try {ma::detail::export_array(column->data,&array);ma::detail::export_schema(column->data->schema,&schema);}
        catch(...){release_array(array);release_schema(schema);throw;}
        *out_array=array;*out_schema=schema;
    });
}
ma_status ma_column_export_schema(const ma_column* column,ArrowSchema* out) {
    return column_api(column,[&] {ma::detail::export_schema(column->data->schema,out);});
}
}
