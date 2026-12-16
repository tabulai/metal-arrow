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
  target_sources(ma_parquet PRIVATE price_totals.cpp customer_counts.cpp)
  target_include_directories(ma_parquet SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_compile_options(ma_parquet PRIVATE -fblocks)
  target_link_libraries(ma_parquet PRIVATE "-framework Metal" "-framework Foundation")
endif()
foreach(_lib IN ITEMS parquet arrow)
  find_library(_${_lib}_library NAMES "lib${_lib}.${_abi}.dylib" "lib${_lib}.so.${_abi}" "${_lib}"
    PATHS "${_libdir}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
  target_link_libraries(ma_parquet PRIVATE "${_${_lib}_library}")
endforeach()
target_compile_options(ma_parquet PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(ma_parquet PROPERTIES
  OUTPUT_NAME "metalarrow_parquet_${_abi}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
