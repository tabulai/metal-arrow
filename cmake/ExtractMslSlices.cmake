# Extract verbatim helper slices from src/kernels/ma_msl.h for Wave 3D X1 JIT.
# Zero drift: fails loudly if any function anchor in ma_msl.h moves or renames.
#   cmake -DIN=<ma_msl.h> -DOUT=<ma_msl_slices.hpp> -P ExtractMslSlices.cmake
file(READ "${IN}" _src)

function(ma_slice _out_var _start_anchor _end_anchor _min_pos _next_pos_var)
  string(FIND "${_src}" "${_start_anchor}" _spos)
  if(_spos LESS 0)
    message(FATAL_ERROR "ExtractMslSlices: missing start anchor '${_start_anchor}' in ${IN}")
  endif()
  if(_spos LESS ${_min_pos})
    message(FATAL_ERROR "ExtractMslSlices: anchor '${_start_anchor}' out of order (${_spos} < ${_min_pos})")
  endif()
  if("${_end_anchor}" STREQUAL "#endif")
    string(FIND "${_src}" "#endif" _epos REVERSE)
  else()
    string(FIND "${_src}" "${_end_anchor}" _epos)
  endif()
  if(_epos LESS 0 OR NOT _epos GREATER _spos)
    message(FATAL_ERROR "ExtractMslSlices: missing/invalid end anchor '${_end_anchor}' after '${_start_anchor}'")
  endif()
  math(EXPR _len "${_epos} - ${_spos}")
  string(SUBSTRING "${_src}" ${_spos} ${_len} _chunk)
  string(FIND "${_chunk}" ")MA_MSL_SLICE" _delim_hit)
  if(NOT _delim_hit LESS 0)
    message(FATAL_ERROR "ExtractMslSlices: raw-string delimiter collision in slice '${_start_anchor}'")
  endif()
  set(${_out_var} "${_chunk}" PARENT_SCOPE)
  set(${_next_pos_var} ${_epos} PARENT_SCOPE)
endfunction()

set(_pos 0)
ma_slice(_s_bit          "inline bool ma_bit("                      "inline uint ma_find("                     ${_pos} _pos)
ma_slice(_s_f32_soft_add "static inline uint ma_fadd32_soft("       "static inline ulong ma_f32_to_f64_bits("  ${_pos} _pos)
ma_slice(_s_casts        "static inline ulong ma_f32_to_f64_bits("  "static inline ulong ma_f64_pack_rne("     ${_pos} _pos)
ma_slice(_s_f64_pack     "static inline ulong ma_f64_pack_rne("     "static inline ulong ma_f64_add("          ${_pos} _pos)
ma_slice(_s_f64_add      "static inline ulong ma_f64_add("          "static inline ulong ma_f64_mul("          ${_pos} _pos)
ma_slice(_s_f64_mul      "static inline ulong ma_f64_mul("          "static inline ulong ma_f64_div("          ${_pos} _pos)
ma_slice(_s_f64_div      "static inline ulong ma_f64_div("          "static inline uint ma_f32_add_ieee("      ${_pos} _pos)
ma_slice(_s_f32_add      "static inline uint ma_f32_add_ieee("      "static inline uint ma_f32_mul_ieee("      ${_pos} _pos)
ma_slice(_s_f32_mul      "static inline uint ma_f32_mul_ieee("      "static inline uint ma_f32_div_ieee("      ${_pos} _pos)
ma_slice(_s_f32_div      "static inline uint ma_f32_div_ieee("      "#endif"                                   ${_pos} _pos)

get_filename_component(_out_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")
file(WRITE "${OUT}"
"#pragma once
// Auto-generated from src/kernels/ma_msl.h by cmake/ExtractMslSlices.cmake.
// Do not edit directly.
#include <cstdint>
#include <string_view>

namespace ma::detail::gpu::msl_slices {

inline constexpr uint32_t kBit        = 1u << 0;
inline constexpr uint32_t kF32SoftAdd = 1u << 1;
inline constexpr uint32_t kCasts      = 1u << 2;
inline constexpr uint32_t kF64Pack    = 1u << 3;
inline constexpr uint32_t kF64Add     = 1u << 4;
inline constexpr uint32_t kF64Mul     = 1u << 5;
inline constexpr uint32_t kF64Div     = 1u << 6;
inline constexpr uint32_t kF32Add     = 1u << 7;
inline constexpr uint32_t kF32Mul     = 1u << 8;
inline constexpr uint32_t kF32Div     = 1u << 9;

inline constexpr std::string_view kSliceBit = R\"MA_MSL_SLICE(${_s_bit})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF32SoftAdd = R\"MA_MSL_SLICE(${_s_f32_soft_add})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceCasts = R\"MA_MSL_SLICE(${_s_casts})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF64Pack = R\"MA_MSL_SLICE(${_s_f64_pack})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF64Add = R\"MA_MSL_SLICE(${_s_f64_add})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF64Mul = R\"MA_MSL_SLICE(${_s_f64_mul})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF64Div = R\"MA_MSL_SLICE(${_s_f64_div})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF32Add = R\"MA_MSL_SLICE(${_s_f32_add})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF32Mul = R\"MA_MSL_SLICE(${_s_f32_mul})MA_MSL_SLICE\";
inline constexpr std::string_view kSliceF32Div = R\"MA_MSL_SLICE(${_s_f32_div})MA_MSL_SLICE\";

} // namespace ma::detail::gpu::msl_slices
")
