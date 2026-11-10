#pragma once
#include "ma/detail/backend.hpp"

namespace ma::detail {
// Common envelope for versioned options. Check size before reading any
// subsequent field so callers built with shorter headers fail safely.
template<class T> const T& checked_options(const T* options, uint32_t version, uint32_t allowed_flags = 0) {
    if (!options || options->struct_size < sizeof(T))
        throw Error(MA_EINVAL, "missing or short options struct");
    if (options->abi_version != version || (options->flags & ~allowed_flags) ||
        options->reserved[0] || options->reserved[1])
        throw Error(MA_ENOTSUP, "unsupported options version, flags or reserved field");
    return *options;
}
}
