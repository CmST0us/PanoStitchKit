execute_process(COMMAND "${CACHED}" RESULT_VARIABLE cached_status
    OUTPUT_VARIABLE cached ERROR_VARIABLE cached_error TIMEOUT 60)
if(NOT cached_status STREQUAL "0")
    message(FATAL_ERROR "Cached solver failed: ${cached_status}: ${cached_error}")
endif()
execute_process(COMMAND "${REFERENCE}" RESULT_VARIABLE reference_status
    OUTPUT_VARIABLE reference ERROR_VARIABLE reference_error TIMEOUT 60)
if(NOT reference_status STREQUAL "0")
    message(FATAL_ERROR "Reference solver failed: ${reference_status}: ${reference_error}")
endif()
if(NOT cached STREQUAL reference)
    message(FATAL_ERROR "Cached and per-read gray conversion flow fields differ")
endif()
message(STATUS "All flow field float bits match. ${cached_error}")
