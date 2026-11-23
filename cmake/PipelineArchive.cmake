# Keep the embedded metallib usable when offline compilation is unsupported.
if(DEFINED DESTINATION)
  if(EXISTS "${ARCHIVE}")
    file(COPY_FILE "${ARCHIVE}" "${DESTINATION}" ONLY_IF_DIFFERENT)
  else()
    file(REMOVE "${DESTINATION}")
  endif()
else()
  execute_process(COMMAND "${XCRUN}" -sdk macosx metal-tt
    -target air64-apple-macos${TARGET_VERSION} -gpu-family apple7 -compress-resources
    -L "${METALLIB_DIR}" "${DESCRIPTORS}" -o "${ARCHIVE}"
    RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    file(REMOVE "${ARCHIVE}")
    message(WARNING "metal-tt could not build the optional pipeline archive; using runtime compilation")
  endif()
endif()
