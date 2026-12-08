# Precompile and copy the Metal pipeline archive. Fail loudly if metal-tt fails
# (use -DMA_ENABLE_PIPELINE_ARCHIVE=OFF to opt out of offline compilation).
if(DEFINED DESTINATION)
  if(NOT EXISTS "${ARCHIVE}")
    message(FATAL_ERROR "Expected Metal pipeline archive is missing: ${ARCHIVE}")
  endif()
  file(COPY_FILE "${ARCHIVE}" "${DESTINATION}" ONLY_IF_DIFFERENT)
else()
  execute_process(COMMAND "${XCRUN}" -sdk macosx metal-tt
    -target air64-apple-macos${TARGET_VERSION} -gpu-family apple7 -compress-resources
    -L "${METALLIB_DIR}" "${DESCRIPTORS}" -o "${ARCHIVE}"
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    file(REMOVE "${ARCHIVE}")
    message(FATAL_ERROR "metal-tt failed (exit ${status}) building pipeline archive ${ARCHIVE} from ${DESCRIPTORS}")
  endif()
  if(NOT EXISTS "${ARCHIVE}")
    message(FATAL_ERROR "metal-tt exited 0 but did not produce ${ARCHIVE}")
  endif()
endif()
