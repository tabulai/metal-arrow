#include "ma_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "C ABI failed line %d: %s\n", __LINE__, #x); abort(); } } while (0)

int main(void) {
    ma_context_options options = {0};
    options.struct_size = sizeof(options);
    options.abi_version = MA_RUNTIME_ABI_VERSION;
    options.storage_kind = MA_BUFFER_CPU;
    options.memory_limit_bytes = 256;
    ma_context* context = NULL;
    CHECK(ma_context_create(&options, &context) == MA_OK);
    const unsigned char input[] = {17, 0, 251};
    ma_buffer* buffer = NULL;
    CHECK(ma_buffer_copy_from_host(context, input, sizeof(input), &buffer) == MA_OK);
    ma_buffer* slice = NULL;
    CHECK(ma_buffer_slice(buffer, 1, 2, &slice) == MA_OK);
    const void* data = NULL;
    uint64_t bytes = 999;
    CHECK(ma_buffer_data(slice, &data, &bytes) == MA_OK);
    CHECK(bytes == 2 && memcmp(data, input + 1, 2) == 0);
    ma_memory_info memory = {0};
    memory.struct_size = sizeof(memory);
    memory.abi_version = MA_RUNTIME_ABI_VERSION;
    CHECK(ma_context_memory_info(context, &memory) == MA_OK);
    CHECK(memory.allocation_count == 1 && memory.owned_bytes == 128);
    CHECK(memory.reserved_bytes == 0 && memory.cached_bytes == 0);
    CHECK(memory.external_accounting_complete == 0);
    ma_buffer* sentinel = buffer;
    CHECK(ma_buffer_zeros(context, UINT64_MAX, &sentinel) == MA_EOVERFLOW);
    CHECK(sentinel == buffer);
    char error[512];
    CHECK(ma_context_error_copy(context, error, sizeof(error)) == MA_OK);
    CHECK(error[0] != 0);
    ma_buffer_view exported;
    memset(&exported, 0, sizeof(exported));
    CHECK(ma_buffer_export(slice, &exported) == MA_OK);
    CHECK(exported.byte_offset == 1 && exported.byte_length == 2);
    ma_buffer_release(slice);
    CHECK(ma_buffer_release_slot(&buffer) == MA_OK && buffer == NULL);
    CHECK(ma_buffer_release_slot(&buffer) == MA_OK);
    CHECK(ma_context_release_slot(&context) == MA_OK && context == NULL);
    CHECK(ma_context_release_slot(&context) == MA_OK);
    /* The exported native owner, not a context/Python lifetime, pins storage. */
    CHECK(memcmp((unsigned char*)exported.host_base + exported.byte_offset, input + 1, 2) == 0);
    exported.release(exported.owner);
    CHECK(strcmp(ma_status_message(MA_EOOM), "") != 0);
    puts("S1 C API, ownership, accounting and failure outputs passed");
    return 0;
}
