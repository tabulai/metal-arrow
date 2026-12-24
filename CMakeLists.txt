cmake_minimum_required(VERSION 3.24)
# Set before project() initializes the Apple toolchain. Runtime qualification of
# this deployment target is separate from building against it on newer macOS.
if(CMAKE_HOST_APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum supported macOS target")
endif()
project(metal_arrow VERSION 0.1.3 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Descriptor ABI shared by the S0 probe and the experimental S1 native core.
add_library(ma_contract STATIC src/runtime/buffer_contract.cpp)
target_include_directories(ma_contract PUBLIC include)
set_target_properties(ma_contract PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
option(MA_ENABLE_METAL "Enable lazy shared Metal storage in the native core" OFF)
option(MA_ENABLE_PIPELINE_ARCHIVE "Precompile selected Metal pipelines when metal-tt is available" ON)
set(MA_PIPELINE_ARCHIVE_TARGET "" CACHE STRING "Archive macOS version; empty uses the selected SDK version")
# Vendored Apple metal-cpp headers (third_party/metal-cpp/PINNED_VERSION.md).
set(MA_METAL_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp"
  CACHE PATH "metal-cpp header directory")
# Build trees configured before the headers were vendored cached the sibling
# metal-graph checkout as the default; move them to the pinned copy.
if(MA_METAL_CPP_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/../metal-graph/third_party/metal-cpp")
  message(STATUS "MA_METAL_CPP_DIR: replacing the old sibling default with third_party/metal-cpp")
  set(MA_METAL_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp"
    CACHE PATH "metal-cpp header directory" FORCE)
endif()
add_library(macore SHARED src/runtime/storage.cpp src/runtime/policy.cpp src/python/ctypes_dlpack.cpp
  src/cpu/primitives.cpp src/cpu/sort.cpp src/cpu/construction.cpp
  src/column/schema.cpp src/column/column.cpp src/column/chunked.cpp
  src/column/selection.cpp src/column/predicate.cpp src/column/host_scan.cpp src/column/host_rank.cpp
  src/column/project.cpp
  src/column/top_k.cpp
  src/column/table.cpp src/column/keys.cpp src/column/sort.cpp
  src/cpu/segment_stats.cpp
  src/column/encode.cpp src/column/relational_join.cpp src/column/relational_group.cpp)
add_library(metal_arrow::core ALIAS macore)
set_target_properties(macore PROPERTIES OUTPUT_NAME metalarrow)
target_include_directories(macore PUBLIC include)
target_link_libraries(macore PRIVATE ma_contract Threads::Threads)
target_compile_options(macore PRIVATE -Wall -Wextra -Wpedantic)
option(MA_ENABLE_PARQUET "Build the optional Parquet reader against the local PyArrow libraries" OFF)
if(MA_ENABLE_PARQUET)
  add_subdirectory(src/parquet)
endif()
if(MA_ENABLE_METAL)
  if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    message(FATAL_ERROR "Shared Metal storage requires Apple Silicon macOS")
  endif()
  target_compile_definitions(macore PRIVATE MA_ENABLE_METAL=1)
  if(NOT EXISTS "${MA_METAL_CPP_DIR}/Metal/Metal.hpp")
    message(FATAL_ERROR "Set MA_METAL_CPP_DIR to a metal-cpp header checkout")
  endif()
  # Kernels -> metallib -> C array embedded in the library, loaded on the
  # first GPU route. The Metal compiler defaults to fast math; the routes
  # promise exact results, so disable it and floating-point contraction.
  find_program(XCRUN xcrun REQUIRED)
  set(MA_METAL_SOURCES src/kernels/scan.metal src/kernels/take.metal src/kernels/radix.metal
    src/kernels/permute.metal src/kernels/columns.metal src/kernels/construction.metal
    src/kernels/select.metal src/kernels/predicate.metal src/kernels/project.metal
    src/kernels/expr_sinks.metal
    src/kernels/relational_join.metal src/kernels/relational_group.metal src/kernels/group_top2.metal
    src/kernels/group_range.metal src/kernels/dense_group_reduce.metal src/kernels/group_layout.metal
    src/kernels/group_correlation.metal)
  if(MA_ENABLE_PARQUET)
    list(APPEND MA_METAL_SOURCES src/kernels/price_totals.metal src/kernels/customer_counts.metal
      src/kernels/zstd_decode.metal src/kernels/zstd_text.metal src/kernels/tpch_fused.metal)
  endif()
  # Every kernel header: an edit to any of them recompiles every kernel.
  file(GLOB MA_METAL_HEADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.h)
  set(_ma_air_files)
  foreach(_source IN LISTS MA_METAL_SOURCES)
    get_filename_component(_name ${_source} NAME_WE)
    set(_air ${CMAKE_CURRENT_BINARY_DIR}/kernels/${_name}.air)
    add_custom_command(OUTPUT ${_air}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/kernels
      COMMAND ${XCRUN} -sdk macosx metal -std=metal3.1 -O2
              -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}
              -fno-fast-math -ffp-contract=off -Wall -Wextra
              -c ${CMAKE_CURRENT_SOURCE_DIR}/${_source} -o ${_air}
      DEPENDS ${_source} ${MA_METAL_HEADERS}
      COMMENT "Compiling ${_source}"
      VERBATIM)
    list(APPEND _ma_air_files ${_air})
  endforeach()
  set(MA_METALLIB ${CMAKE_CURRENT_BINARY_DIR}/kernels/metal_arrow.metallib)
  add_custom_command(OUTPUT ${MA_METALLIB}
    COMMAND ${XCRUN} -sdk macosx metallib ${_ma_air_files} -o ${MA_METALLIB}
    DEPENDS ${_ma_air_files}
    COMMENT "Linking metal_arrow.metallib"
    VERBATIM)
  set(MA_METALLIB_C ${CMAKE_CURRENT_BINARY_DIR}/kernels/metallib_embedded.c)
  add_custom_command(OUTPUT ${MA_METALLIB_C}
    COMMAND ${CMAKE_COMMAND} -DIN=${MA_METALLIB} -DOUT=${MA_METALLIB_C} -DNAME=ma_metallib
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedMetallib.cmake
    DEPENDS ${MA_METALLIB} cmake/EmbedMetallib.cmake
    COMMENT "Embedding metal_arrow.metallib"
    VERBATIM)
  # These default compute descriptors match the runtime's two dense relational
  # pipelines. Build native GPU binaries offline, never by executing a query.
  # apple7 selects Apple Silicon architectures supported by the archive target
  # and toolchain. Match the SDK: a current driver may reject native binaries
  # compiled for an older target, even when the function hashes match. This
  # does not change the library's deployment target; archive misses use the IR.
  if(MA_ENABLE_PIPELINE_ARCHIVE)
    execute_process(COMMAND ${XCRUN} -sdk macosx -find metal-tt
      RESULT_VARIABLE _ma_metal_tt_status OUTPUT_QUIET ERROR_QUIET)
    if(_ma_metal_tt_status EQUAL 0)
      set(_ma_archive_target "${MA_PIPELINE_ARCHIVE_TARGET}")
      if(NOT _ma_archive_target)
        execute_process(COMMAND ${XCRUN} -sdk macosx --show-sdk-version
          OUTPUT_VARIABLE _ma_archive_target OUTPUT_STRIP_TRAILING_WHITESPACE
          COMMAND_ERROR_IS_FATAL ANY)
      endif()
      if(NOT _ma_archive_target MATCHES "^[0-9]+\\.[0-9]+(\\.[0-9]+)?$")
        message(FATAL_ERROR "MA_PIPELINE_ARCHIVE_TARGET must be a macOS version, such as 26.4")
      endif()
      message(STATUS "Precompiling Metal pipelines for macOS ${_ma_archive_target} Apple-family7+ GPUs")
      set(MA_PIPELINE_ARCHIVE ${CMAKE_CURRENT_BINARY_DIR}/kernels/metal_arrow_pipelines.metalarc)
      set(_ma_archive_stamp ${CMAKE_CURRENT_BINARY_DIR}/kernels/pipeline_archive.stamp)
      set(_ma_archive_header ${CMAKE_CURRENT_BINARY_DIR}/generated/relational_pipelines_table.h)
      # Generate the archived-kernel name table directly from RelationalPipelines.mtlp-json
      # so metal_compute.cpp has no hardcoded strcmp list (keeps .metalarc size unchanged).
      file(READ "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RelationalPipelines.mtlp-json" _ma_archive_json)
      string(JSON _ma_archive_list GET "${_ma_archive_json}" "pipelines" "compute_pipelines")
      string(JSON _ma_archive_len LENGTH "${_ma_archive_list}")
      set(_ma_archive_entries "")
      math(EXPR _ma_archive_last "${_ma_archive_len} - 1")
      if(_ma_archive_len GREATER 0)
        foreach(_ma_idx RANGE 0 ${_ma_archive_last})
          string(JSON _ma_fn GET "${_ma_archive_list}" ${_ma_idx} "compute_function")
          string(REGEX REPLACE "^.*#" "" _ma_fn_name "${_ma_fn}")
          string(APPEND _ma_archive_entries "    \"${_ma_fn_name}\",\n")
        endforeach()
      endif()
      string(CONCAT _ma_archive_header_content
        "// Auto-generated from cmake/RelationalPipelines.mtlp-json; do not edit.\n"
        "#pragma once\n"
        "#include <array>\n"
        "#include <string_view>\n"
        "inline constexpr std::array<std::string_view, ${_ma_archive_len}> kArchivedMetalPipelines = {\n"
        "${_ma_archive_entries}};\n")
      file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
      set(_ma_archive_header_tmp "${_ma_archive_header}.tmp")
      file(WRITE "${_ma_archive_header_tmp}" "${_ma_archive_header_content}")
      execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_ma_archive_header_tmp}" "${_ma_archive_header}")
      file(REMOVE "${_ma_archive_header_tmp}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RelationalPipelines.mtlp-json")
      # S5b-strip: feed metal-tt a stripped hot-only metallib linked solely from
      # relational_join.air so the 14 fat GPU slices don't each embed the full 404-kernel MTLB.
      set(_ma_archive_metallib ${CMAKE_CURRENT_BINARY_DIR}/kernels/metal_arrow_archive.metallib)
      set(_ma_archive_air ${CMAKE_CURRENT_BINARY_DIR}/kernels/relational_join.air)
      add_custom_command(OUTPUT ${_ma_archive_metallib}
        COMMAND ${XCRUN} -sdk macosx metallib ${_ma_archive_air} -o ${_ma_archive_metallib}
        DEPENDS ${_ma_archive_air}
        COMMENT "Linking stripped metal_arrow_archive.metallib"
        VERBATIM)
      add_custom_command(OUTPUT ${_ma_archive_stamp}
        BYPRODUCTS ${MA_PIPELINE_ARCHIVE}
        COMMAND ${CMAKE_COMMAND} -DXCRUN=${XCRUN} -DTARGET_VERSION=${_ma_archive_target}
                -DMETALLIB_DIR=${CMAKE_CURRENT_BINARY_DIR}/kernels
                -DDESCRIPTORS=${CMAKE_CURRENT_SOURCE_DIR}/cmake/RelationalPipelines.mtlp-json
                -DARCHIVE=${MA_PIPELINE_ARCHIVE} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/PipelineArchive.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${_ma_archive_stamp}
        DEPENDS ${_ma_archive_metallib} cmake/RelationalPipelines.mtlp-json cmake/PipelineArchive.cmake
        COMMENT "Precompiling relational Metal pipelines"
        VERBATIM)
      add_custom_target(ma_pipeline_archive DEPENDS ${_ma_archive_stamp})
      add_dependencies(macore ma_pipeline_archive)
      target_compile_definitions(macore PRIVATE MA_HAS_PIPELINE_ARCHIVE=1)
      target_include_directories(macore PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
      # The loader uses the dylib's sibling path, including custom output
      # directories and multi-config builds. A changed archive must recopy even
      # when no C++ source changed, so it is also a link dependency.
      set_property(TARGET macore APPEND PROPERTY LINK_DEPENDS ${_ma_archive_stamp})
      add_custom_command(TARGET macore POST_BUILD
        COMMAND ${CMAKE_COMMAND} -DARCHIVE=${MA_PIPELINE_ARCHIVE}
                -DDESTINATION=$<TARGET_FILE_DIR:macore>/metal_arrow_pipelines.metalarc
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/PipelineArchive.cmake
        VERBATIM)
    else()
      message(STATUS "metal-tt unavailable; retaining runtime Metal pipeline compilation")
    endif()
  endif()
  # Wave 3D X1: generate verbatim helper slices of src/kernels/ma_msl.h at build time (zero drift).
  set(MA_MSL_SLICES_H ${CMAKE_CURRENT_BINARY_DIR}/generated/ma_msl_slices.hpp)
  add_custom_command(OUTPUT ${MA_MSL_SLICES_H}
    COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/ma_msl.h
            -DOUT=${MA_MSL_SLICES_H} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ExtractMslSlices.cmake
    DEPENDS src/kernels/ma_msl.h cmake/ExtractMslSlices.cmake
    COMMENT "Generating ma_msl_slices.hpp for X1 runtime MSL JIT"
    VERBATIM)
  add_custom_target(ma_msl_slices DEPENDS ${MA_MSL_SLICES_H})
  add_dependencies(macore ma_msl_slices)
  target_include_directories(macore PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  target_sources(macore PRIVATE src/runtime/metal_storage.cpp src/runtime/metal_compute.cpp
    src/runtime/gpu_primitives.cpp src/runtime/gpu_columns.cpp src/runtime/gpu_construction.cpp
    src/runtime/gpu_filter_count.cpp src/runtime/gpu_project.cpp src/runtime/gpu_jit.cpp
    src/runtime/gpu_expr_sinks.cpp
    src/runtime/gpu_relational_join.cpp src/runtime/gpu_relational_group.cpp
    src/runtime/gpu_group_top2.cpp src/runtime/gpu_group_range.cpp
    src/runtime/dense_group_reduce.cpp src/runtime/group_layout.cpp src/runtime/group_correlation.cpp
    ${MA_METALLIB_C})
  # Third-party headers: their pedantic warnings are not ours.
  target_include_directories(macore SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_compile_options(macore PRIVATE -fblocks)
  target_link_libraries(macore PRIVATE "-framework Metal" "-framework Foundation")
else()
  target_sources(macore PRIVATE src/runtime/metal_disabled.cpp)
endif()
enable_testing()
# Registers one native test executable under the GPU configurations it
# supports, keeping the established test names:
#   PLAIN      <name>, the executable as built (contexts choose their storage)
#   POISONED   <name>_poisoned, unwritten output bytes read 0xA5
#   METAL      <name>_shared_storage, with METAL_ARG (Metal builds only)
#   VALIDATED  <name>_validated, under the Metal API validator, which aborts on
#              misuse, and shader validation, whose reports fail the test
#              (Metal builds only; METAL_ARG is passed when given). It also
#              sets MA_ASSERT_INTERNAL=1, reserved for routes that skip checks on
#              data they produced themselves: they will run those checks as
#              assertions (ADR 0009). No route skips one yet.
# ma_add_gpu_test(<name> <target> [PLAIN] [POISONED] [METAL] [VALIDATED]
#             [METAL_ARG <arg>] [ARGS <args>...])
function(ma_add_gpu_test name target)
  cmake_parse_arguments(MA "PLAIN;POISONED;METAL;VALIDATED" "METAL_ARG" "ARGS" ${ARGN})
  if(MA_PLAIN)
    add_test(NAME ${name} COMMAND ${target} ${MA_ARGS})
  endif()
  if(MA_POISONED)
    add_test(NAME ${name}_poisoned COMMAND ${target} ${MA_ARGS})
    set_tests_properties(${name}_poisoned PROPERTIES ENVIRONMENT MA_TEST_POISON_UNWRITTEN=1)
  endif()
  if(MA_ENABLE_METAL AND MA_METAL)
    add_test(NAME ${name}_shared_storage COMMAND ${target} ${MA_METAL_ARG} ${MA_ARGS})
  endif()
  if(MA_ENABLE_METAL AND MA_VALIDATED)
    add_test(NAME ${name}_validated COMMAND ${target} ${MA_METAL_ARG} ${MA_ARGS})
    set_tests_properties(${name}_validated PROPERTIES
      ENVIRONMENT "MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1;MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1;MA_ASSERT_INTERNAL=1"
      FAIL_REGULAR_EXPRESSION "executing kernel function;Invalid device;Invalid threadgroup")
  endif()
endfunction()
add_executable(ma_contract_test tests/native/contract_test.cpp)
target_link_libraries(ma_contract_test PRIVATE ma_contract)
add_test(NAME descriptor_contract COMMAND ma_contract_test)
add_executable(ma_c_header_test tests/native/c_header_test.c)
target_link_libraries(ma_c_header_test PRIVATE ma_contract)
add_test(NAME c_header COMMAND ma_c_header_test)
add_executable(ma_pipeline_cache_test tests/native/pipeline_cache_test.cpp)
target_link_libraries(ma_pipeline_cache_test PRIVATE Threads::Threads)
add_test(NAME pipeline_cache COMMAND ma_pipeline_cache_test)
# Parts of the Parquet reader that need neither files nor the library.
foreach(name IN ITEMS dict_indices row_filters snappy)
  add_executable(ma_${name}_test tests/native/${name}_test.cpp)
  target_link_libraries(ma_${name}_test PRIVATE ma_contract Threads::Threads)
  add_test(NAME ${name} COMMAND ma_${name}_test)
endforeach()
if(TARGET ma_parquet_headers)
  # Parts of the reader and of the TPC-H plans that need Arrow's or Metal's headers.
  foreach(name IN ITEMS decode_wave text_pages zstd_gpu column_pages page_layouts ordered_words tpch_stream)
    add_executable(ma_${name}_test tests/native/${name}_test.cpp)
    target_include_directories(ma_${name}_test PRIVATE src/runtime)
    target_link_libraries(ma_${name}_test PRIVATE ma_parquet_headers Threads::Threads)
  endforeach()
  ma_add_gpu_test(decode_wave ma_decode_wave_test PLAIN VALIDATED)
  ma_add_gpu_test(text_pages ma_text_pages_test PLAIN VALIDATED)
  # Arrow C++ exports the compressor that makes some of the frames, as for zstd_fast below.
  ma_add_gpu_test(zstd_gpu ma_zstd_gpu_test PLAIN VALIDATED ARGS "${MA_ARROW_LIBRARY}")
  foreach(name IN ITEMS column_pages page_layouts ordered_words tpch_stream)
    add_test(NAME ${name} COMMAND ma_${name}_test)
  endforeach()
endif()
add_executable(ma_parquet_footer_test tests/native/parquet_footer_test.cpp)
target_link_libraries(ma_parquet_footer_test PRIVATE ma_contract Threads::Threads)
add_test(NAME parquet_footer COMMAND ma_parquet_footer_test)
foreach(name IN ITEMS storage cpu metal_storage)
  add_executable(ma_${name}_test tests/native/${name}_test.cpp)
  target_link_libraries(ma_${name}_test PRIVATE macore Threads::Threads)
endforeach()

add_executable(ma_arrow_c_test tests/native/arrow_c_test.c)
target_link_libraries(ma_arrow_c_test PRIVATE macore)
add_test(NAME arrow_c_api COMMAND ma_arrow_c_test)
add_test(NAME storage COMMAND ma_storage_test)
add_test(NAME cpu_primitives COMMAND ma_cpu_test)
if(MA_ENABLE_METAL)
  target_compile_definitions(ma_metal_storage_test PRIVATE MA_TEST_METAL_DEVICE)
  target_include_directories(ma_metal_storage_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_link_libraries(ma_metal_storage_test PRIVATE "-framework Metal" "-framework Foundation")
  add_test(NAME shared_metal_storage COMMAND ma_metal_storage_test)
  add_test(NAME cpu_primitives_shared_storage COMMAND ma_cpu_test --metal)
else()
  add_test(NAME disabled_metal_storage COMMAND ma_metal_storage_test --disabled)
endif()
add_executable(ma_runtime_c_test tests/native/runtime_c_test.c)
target_link_libraries(ma_runtime_c_test PRIVATE macore)
add_test(NAME runtime_c_api COMMAND ma_runtime_c_test)

foreach(name IN ITEMS arrow_schema arrow_column arrow_stream arrow_selection arrow_table sort encode buffer_cache
             construction)
  add_executable(ma_${name}_test tests/native/${name}_test.cpp)
  target_link_libraries(ma_${name}_test PRIVATE macore Threads::Threads)
  if(NOT name STREQUAL "construction")
    add_test(NAME ${name} COMMAND ma_${name}_test)
  endif()
endforeach()
ma_add_gpu_test(construction ma_construction_test PLAIN METAL VALIDATED METAL_ARG --metal)
# The Parquet reader's own Zstd decoder, next to the bundled libzstd.
if(TARGET ma_zstd)
  add_executable(ma_zstd_sequences_test tests/native/zstd_sequences_test.cpp)
  target_link_libraries(ma_zstd_sequences_test PRIVATE macore ma_zstd)
  add_test(NAME zstd_sequences COMMAND ma_zstd_sequences_test)
endif()
# Fused ingestion (ADR 0022): host routes on CPU storage and, with --metal, on Metal
# storage, where the rank route also sorts on the GPU.
add_executable(ma_host_routes_test tests/native/host_routes_test.cpp)
target_link_libraries(ma_host_routes_test PRIVATE macore Threads::Threads)
ma_add_gpu_test(host_routes ma_host_routes_test PLAIN POISONED METAL VALIDATED METAL_ARG --metal)
add_executable(ma_metal_cache_policy_test tests/native/metal_cache_policy_test.cpp)
target_include_directories(ma_metal_cache_policy_test PRIVATE src/runtime)
target_link_libraries(ma_metal_cache_policy_test PRIVATE macore)
if(MA_ENABLE_METAL)
  target_compile_definitions(ma_metal_cache_policy_test PRIVATE MA_TEST_METAL=1)
  target_include_directories(ma_metal_cache_policy_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_link_libraries(ma_metal_cache_policy_test PRIVATE "-framework Metal" "-framework Foundation")
endif()
ma_add_gpu_test(metal_cache_policy ma_metal_cache_policy_test PLAIN VALIDATED)
# Unwritten output bytes read 0xA5 in these runs, not the zeros the tests expect.
foreach(name IN ITEMS arrow_selection arrow_table encode)
  add_test(NAME ${name}_poisoned COMMAND ma_${name}_test)
  set_tests_properties(${name}_poisoned PROPERTIES ENVIRONMENT MA_TEST_POISON_UNWRITTEN=1)
endforeach()
if(MA_ENABLE_METAL)
  add_test(NAME arrow_columns_shared_storage COMMAND ma_arrow_column_test --metal)
  add_test(NAME arrow_selection_shared_storage COMMAND ma_arrow_selection_test --metal)
  add_test(NAME arrow_tables_shared_storage COMMAND ma_arrow_table_test --metal)
  add_test(NAME sort_shared_storage COMMAND ma_sort_test --metal)
  add_test(NAME encode_shared_storage COMMAND ma_encode_test --metal)
  add_test(NAME buffer_cache_shared_storage COMMAND ma_buffer_cache_test --metal)
  # GPU routes: plain, and under the Metal API and shader validators (these
  # executables create Metal-storage, poisoned contexts themselves).
  add_executable(ma_gpu_test tests/native/gpu_test.cpp)
  target_link_libraries(ma_gpu_test PRIVATE macore Threads::Threads)
  ma_add_gpu_test(gpu_primitives ma_gpu_test PLAIN VALIDATED)
  add_executable(ma_gpu_columns_test tests/native/gpu_columns_test.cpp)
  target_link_libraries(ma_gpu_columns_test PRIVATE macore Threads::Threads)
  ma_add_gpu_test(gpu_columns ma_gpu_columns_test PLAIN VALIDATED)
  add_executable(ma_fused_star_test tests/native/fused_star_test.cpp)
  target_link_libraries(ma_fused_star_test PRIVATE macore Threads::Threads)
  ma_add_gpu_test(fused_star ma_fused_star_test PLAIN VALIDATED)
  add_executable(ma_expr_sinks_test tests/native/expr_sinks_test.cpp)
  target_link_libraries(ma_expr_sinks_test PRIVATE macore Threads::Threads)
  ma_add_gpu_test(expr_sinks ma_expr_sinks_test PLAIN POISONED VALIDATED)
  # Batch dispatch guards, through the core's internal C++ symbols.
  add_executable(ma_batch_guard_test tests/native/batch_guard_test.cpp)
  target_include_directories(ma_batch_guard_test PRIVATE src/runtime)
  target_include_directories(ma_batch_guard_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_link_libraries(ma_batch_guard_test PRIVATE macore "-framework Metal" "-framework Foundation")
  ma_add_gpu_test(batch_guards ma_batch_guard_test PLAIN VALIDATED)
  if(MA_ENABLE_PARQUET)
    # The two halves of TPC-H Q1, through headers of the plugin and the core's internal symbols.
    add_executable(ma_tpch_q01_test tests/native/tpch_q01_test.cpp)
    target_include_directories(ma_tpch_q01_test PRIVATE src/parquet)
    target_include_directories(ma_tpch_q01_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
    target_compile_definitions(ma_tpch_q01_test PRIVATE MA_ENABLE_METAL=1)
    target_compile_options(ma_tpch_q01_test PRIVATE -Wall -Wextra)
    target_link_libraries(ma_tpch_q01_test PRIVATE macore ma_zstd "-framework Metal" "-framework Foundation")
    ma_add_gpu_test(tpch_q01 ma_tpch_q01_test PLAIN VALIDATED)
  endif()
  add_executable(ma_jit_test tests/native/jit_test.cpp)
  target_include_directories(ma_jit_test PRIVATE src/runtime)
  target_include_directories(ma_jit_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_link_libraries(ma_jit_test PRIVATE macore Threads::Threads "-framework Metal" "-framework Foundation")
  ma_add_gpu_test(jit ma_jit_test PLAIN POISONED VALIDATED)
endif()
if(MA_ENABLE_PARQUET)
  # The CPU's Zstd decoder against libzstd. Arrow C++ exports the compressor that makes many of its frames.
  add_executable(ma_zstd_fast_test tests/native/zstd_fast_test.cpp)
  target_include_directories(ma_zstd_fast_test PRIVATE include src src/parquet)
  target_link_libraries(ma_zstd_fast_test PRIVATE ma_zstd)
  add_test(NAME zstd_fast COMMAND ma_zstd_fast_test "${MA_ARROW_LIBRARY}")
  # The GPU's Zstd kernels, compiled for the CPU, with damaged pages. The sanitizers have to see all that the kernels
  # touch, so this test has them in every build. It brings its own runtime and is not linked to the core. With the
  # thread sanitizer it only checks lanes that run at the same time. The kernels run in fibers, which are not for it.
  if(MA_ENABLE_METAL)
    add_executable(ma_zstd_kernels_test tests/native/zstd_kernels_test.cpp tests/native/zstd_kernels_on_cpu.cpp)
    target_include_directories(ma_zstd_kernels_test PRIVATE tests/native/metal_on_cpu include src src/parquet)
    target_include_directories(ma_zstd_kernels_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
    target_compile_options(ma_zstd_kernels_test PRIVATE -fblocks)
    target_link_libraries(ma_zstd_kernels_test PRIVATE ma_zstd "-framework Metal" "-framework Foundation")
    if(CMAKE_CXX_FLAGS MATCHES "fsanitize=thread")
      set_source_files_properties(tests/native/zstd_kernels_on_cpu.cpp PROPERTIES COMPILE_OPTIONS -fno-sanitize=thread)
    else()
      target_compile_options(ma_zstd_kernels_test PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined
        -fno-omit-frame-pointer)
      target_link_options(ma_zstd_kernels_test PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME zstd_kernels COMMAND ma_zstd_kernels_test "${MA_ARROW_LIBRARY}")
  endif()
endif()
# ABI layout and conformance tests, and the kernel inventory (Metal builds).
include(tests/native/x0_tests.cmake)

option(MA_S0_METAL_PROBE "Build the Python/Metal feasibility probe" OFF)
if(MA_S0_METAL_PROBE)
  if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    message(FATAL_ERROR "The S0 Metal probe requires Apple Silicon macOS")
  endif()
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind CONFIG REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -c "import pyarrow; print(pyarrow.get_include())"
    OUTPUT_VARIABLE ARROW_HEADERS OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  if(NOT EXISTS "${MA_METAL_CPP_DIR}/Metal/Metal.hpp")
    message(FATAL_ERROR "Set MA_METAL_CPP_DIR to a metal-cpp header checkout")
  endif()
  nanobind_add_module(_ma_s0_native probes/native/metal_probe.cpp)
  target_include_directories(_ma_s0_native PRIVATE "${MA_METAL_CPP_DIR}" "${ARROW_HEADERS}")
  target_compile_options(_ma_s0_native PRIVATE -fblocks)
  target_link_libraries(_ma_s0_native PRIVATE ma_contract "-framework Metal" "-framework Foundation")
  set_target_properties(_ma_s0_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
endif()

option(MA_BUILD_PYTHON_EXT "Build the abi3 CPython native bindings module" ON)
if(MA_BUILD_PYTHON_EXT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/python/native_module.cpp")
  find_package(Python3 3.11 QUIET COMPONENTS Development.SABIModule)
  if(Python3_Development.SABIModule_FOUND)
    Python3_add_library(_ma_native MODULE USE_SABI 3.11 WITH_SOABI src/python/native_module.cpp)
  else()
    find_package(Python3 3.11 QUIET COMPONENTS Development.Module)
    if(Python3_Development.Module_FOUND)
      Python3_add_library(_ma_native MODULE WITH_SOABI src/python/native_module.cpp)
      target_compile_definitions(_ma_native PRIVATE Py_LIMITED_API=0x030B0000)
    endif()
  endif()
  if(TARGET _ma_native)
    target_include_directories(_ma_native PRIVATE include)
    target_compile_options(_ma_native PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(_ma_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endif()
endif()

# Python wheel (scikit-build-core): ship the shared core and abi3 extension
# inside the metal_arrow package.
if(SKBUILD)
  add_custom_target(ma_wheel DEPENDS macore _ma_native)
  install(TARGETS macore LIBRARY DESTINATION metal_arrow/lib COMPONENT python)
  if(TARGET ma_parquet)
    add_dependencies(ma_wheel ma_parquet)
    # Resolve the sibling core and PyArrow's versioned libraries from the
    # installed packages, independent of the isolated build environment.
    set_target_properties(ma_parquet PROPERTIES
      INSTALL_RPATH "@loader_path;@loader_path/../../pyarrow")
    install(TARGETS ma_parquet LIBRARY DESTINATION metal_arrow/lib COMPONENT python)
  endif()
  if(MA_PIPELINE_ARCHIVE)
    install(FILES ${MA_PIPELINE_ARCHIVE} DESTINATION metal_arrow/lib COMPONENT python OPTIONAL)
  endif()
  if(TARGET _ma_native)
    install(TARGETS _ma_native LIBRARY DESTINATION metal_arrow COMPONENT python)
  endif()
endif()
