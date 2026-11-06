# X0 ABI and kernel inventory tests. Included from the top-level CMakeLists.txt
# after the GPU test block, whose MA_METALLIB and MA_METAL_CPP_DIR it uses.
#   abi_layout       public struct layouts and ABI constants, pinned at compile time (C11)
#   abi_conformance  option/info struct statuses, on CPU storage (CPU-only builds too)
#   kernel_inventory every kernel in the built metallib against the kernel conventions (Metal builds),
#                    plus its self-test over a fixture that breaks them
#   batch_params_*   the typed Batch::dispatch static_asserts, by compiling misuses that must fail
add_executable(ma_abi_layout_test ${CMAKE_CURRENT_LIST_DIR}/abi_layout.c)
target_include_directories(ma_abi_layout_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
set_target_properties(ma_abi_layout_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(ma_abi_layout_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME abi_layout COMMAND ma_abi_layout_test)

add_executable(ma_abi_conformance_test ${CMAKE_CURRENT_LIST_DIR}/abi_conformance_test.cpp)
target_link_libraries(ma_abi_conformance_test PRIVATE macore Threads::Threads)
target_compile_options(ma_abi_conformance_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME abi_conformance COMMAND ma_abi_conformance_test)

if(MA_ENABLE_METAL)
  if(NOT MA_METALLIB)
    message(FATAL_ERROR "kernel_inventory needs MA_METALLIB, the metallib built for macore")
  endif()
  add_executable(ma_kernel_inventory_test ${CMAKE_CURRENT_LIST_DIR}/kernel_inventory_test.cpp)
  target_include_directories(ma_kernel_inventory_test SYSTEM PRIVATE "${MA_METAL_CPP_DIR}")
  target_compile_definitions(ma_kernel_inventory_test PRIVATE MA_METALLIB_PATH="${MA_METALLIB}")
  target_compile_options(ma_kernel_inventory_test PRIVATE -fblocks -Wall -Wextra)
  target_link_libraries(ma_kernel_inventory_test PRIVATE "-framework Metal" "-framework Foundation")
  # The metallib is a custom-command output that macore embeds, so building
  # macore first builds the file this test loads at run time.
  add_dependencies(ma_kernel_inventory_test macore)
  add_test(NAME kernel_inventory COMMAND ma_kernel_inventory_test)
  # Self-test: a fixture metallib whose kernels break the naming and the
  # threadgroup-memory conventions; the inventory must report each one.
  set(MA_INVENTORY_FIXTURE_AIR ${CMAKE_CURRENT_BINARY_DIR}/tests/inventory_violations.air)
  set(MA_INVENTORY_FIXTURE ${CMAKE_CURRENT_BINARY_DIR}/tests/inventory_violations.metallib)
  add_custom_command(OUTPUT ${MA_INVENTORY_FIXTURE}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tests
    COMMAND ${XCRUN} -sdk macosx metal -std=metal3.1 -O2 -c ${CMAKE_CURRENT_LIST_DIR}/inventory_violations.metal
            -o ${MA_INVENTORY_FIXTURE_AIR}
    COMMAND ${XCRUN} -sdk macosx metallib ${MA_INVENTORY_FIXTURE_AIR} -o ${MA_INVENTORY_FIXTURE}
    DEPENDS ${CMAKE_CURRENT_LIST_DIR}/inventory_violations.metal
    COMMENT "Building the kernel inventory fixture" VERBATIM)
  add_custom_target(ma_inventory_fixture DEPENDS ${MA_INVENTORY_FIXTURE})
  add_dependencies(ma_kernel_inventory_test ma_inventory_fixture)
  add_test(NAME kernel_inventory_rejects_name COMMAND ma_kernel_inventory_test ${MA_INVENTORY_FIXTURE})
  set_tests_properties(kernel_inventory_rejects_name PROPERTIES
    PASS_REGULAR_EXPRESSION "inventory_unprefixed: name lacks the ma_ prefix")
  add_test(NAME kernel_inventory_rejects_memory COMMAND ma_kernel_inventory_test ${MA_INVENTORY_FIXTURE})
  set_tests_properties(kernel_inventory_rejects_memory PROPERTIES
    PASS_REGULAR_EXPRESSION "ma_inventory_large_threadgroup: static threadgroup memory 20480 bytes exceeds 16384")

  # Compile-time Batch guards: each misuse must fail to compile with its own
  # static_assert message (tests/native/batch_params_misuse.cpp). The compiler
  # runs with -fsyntax-only, so no test leaves a build artifact behind.
  set(_ma_misuse_flags -std=c++20 -fsyntax-only -I${PROJECT_SOURCE_DIR}/include
      -I${PROJECT_SOURCE_DIR}/src/runtime -isystem ${MA_METAL_CPP_DIR})
  if(CMAKE_OSX_SYSROOT)
    list(APPEND _ma_misuse_flags -isysroot ${CMAKE_OSX_SYSROOT})
  endif()
  foreach(_case IN ITEMS "not_multiple_of_8|1|kernel parameter structs are a multiple of 8 bytes"
                         "not_trivially_copyable|2|kernel parameters are copied with setBytes"
                         "over_4_kib|3|setBytes takes at most 4 KiB")
    string(REPLACE "|" ";" _parts "${_case}")
    list(GET _parts 0 _name)
    list(GET _parts 1 _misuse)
    list(GET _parts 2 _message)
    add_test(NAME batch_params_${_name}
             COMMAND ${CMAKE_CXX_COMPILER} ${_ma_misuse_flags} -DMA_MISUSE=${_misuse}
                     ${CMAKE_CURRENT_LIST_DIR}/batch_params_misuse.cpp)
    set_tests_properties(batch_params_${_name} PROPERTIES PASS_REGULAR_EXPRESSION "${_message}")
  endforeach()
endif()
