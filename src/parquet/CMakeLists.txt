# Keep Arrow C++ outside the core and the portable abi3 wheel. Only load the
# reader next to its matching core and with its matching Arrow C++ ABI.
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
  "import pyarrow as pa; print(pa.get_include(), pa.get_library_dirs()[0], pa.cpp_build_info.so_version, sep=';')"
  OUTPUT_VARIABLE _arrow OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(GET _arrow 0 _includes)
list(GET _arrow 1 _libdir)
list(GET _arrow 2 _abi)
add_library(ma_parquet SHARED scan.cpp ordered_sum.cpp)
target_include_directories(ma_parquet SYSTEM PRIVATE "${_includes}")
target_link_libraries(ma_parquet PRIVATE macore)
if(MA_ENABLE_METAL)
  target_sources(ma_parquet PRIVATE price_totals.cpp customer_counts.cpp tpch_q01_06.cpp tpch_q07_12.cpp tpch_q13_17.cpp tpch_q18_22.cpp)
  target_compile_definitions(ma_parquet PRIVATE MA_ENABLE_METAL=1)
  target_include_directories(ma_parquet SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_compile_options(ma_parquet PRIVATE -fblocks)
  target_link_libraries(ma_parquet PRIVATE "-framework Metal" "-framework Foundation")
endif()
foreach(_lib IN ITEMS parquet arrow)
  find_library(_${_lib}_library NAMES "lib${_lib}.${_abi}.dylib" "lib${_lib}.so.${_abi}" "${_lib}"
    PATHS "${_libdir}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
  target_link_libraries(ma_parquet PRIVATE "${_${_lib}_library}")
endforeach()
set(MA_ARROW_LIBRARY "${_arrow_library}" PARENT_SCOPE)
target_compile_options(ma_parquet PRIVATE -Wall -Wextra -Wpedantic)
# Bundled Zstd decompressor, faster than the copy inside Arrow C++ (see
# third_party/zstd/README.md). Hidden symbols cannot collide with Arrow's.
set(_zstd "${PROJECT_SOURCE_DIR}/third_party/zstd/lib")
add_library(ma_zstd OBJECT
  "${_zstd}/common/debug.c" "${_zstd}/common/entropy_common.c" "${_zstd}/common/error_private.c"
  "${_zstd}/common/fse_decompress.c" "${_zstd}/common/xxhash.c" "${_zstd}/common/zstd_common.c"
  "${_zstd}/decompress/huf_decompress.c" "${_zstd}/decompress/zstd_ddict.c"
  "${_zstd}/decompress/zstd_decompress.c" "${_zstd}/decompress/zstd_decompress_block.c")
target_compile_definitions(ma_zstd PUBLIC ZSTD_DISABLE_ASM "ZSTDLIB_VISIBLE=" "ZSTDERRORLIB_VISIBLE=")
target_include_directories(ma_zstd SYSTEM PUBLIC "${_zstd}")
set_target_properties(ma_zstd PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_sources(ma_parquet PRIVATE $<TARGET_OBJECTS:ma_zstd>)
target_compile_definitions(ma_parquet PRIVATE ZSTD_DISABLE_ASM "ZSTDLIB_VISIBLE=" "ZSTDERRORLIB_VISIBLE=")
target_include_directories(ma_parquet SYSTEM PRIVATE "${_zstd}")
set_target_properties(ma_parquet PROPERTIES
  OUTPUT_NAME "metalarrow_parquet_${_abi}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
# What the plugin's headers need, for native tests that include them.
if(MA_ENABLE_METAL)
  add_library(ma_parquet_headers INTERFACE)
  target_link_libraries(ma_parquet_headers INTERFACE macore "${_parquet_library}" "${_arrow_library}"
    "-framework Metal" "-framework Foundation")
  target_include_directories(ma_parquet_headers SYSTEM INTERFACE "${_includes}" "${MA_METAL_CPP_DIR}" "${_zstd}")
  target_compile_definitions(ma_parquet_headers INTERFACE MA_ENABLE_METAL=1
    ZSTD_DISABLE_ASM "ZSTDLIB_VISIBLE=" "ZSTDERRORLIB_VISIBLE=")
  target_compile_options(ma_parquet_headers INTERFACE -fblocks)
  target_sources(ma_parquet_headers INTERFACE $<TARGET_OBJECTS:ma_zstd>)
endif()
