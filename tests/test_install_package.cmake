# Integration check for an install tree that has moved since installation.
set(stage "${BINARY_ROOT}/package-test")
file(REMOVE_RECURSE "${stage}")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BINARY_ROOT}" --prefix "${stage}/original"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "SDK install failed: ${output}\n${error}")
endif()
file(RENAME "${stage}/original" "${stage}/relocated")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_ROOT}/examples/sdk-consumer"
    -B "${stage}/consumer" "-DCMAKE_PREFIX_PATH=${stage}/relocated"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Installed SDK configure failed: ${output}\n${error}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${stage}/consumer"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Installed SDK link failed: ${output}\n${error}")
endif()
execute_process(COMMAND "${stage}/consumer/sdk-consumer"
    WORKING_DIRECTORY "${stage}" RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0 OR NOT output MATCHES "package-test/relocated/share/PanoStitchKit")
    message(FATAL_ERROR "Consumer did not resolve relocated resources: ${output}\n${error}")
endif()
if(EXISTS "${stage}/relocated/bin/pano-stitch")
    execute_process(COMMAND "${stage}/relocated/bin/pano-stitch" --check-resources
        WORKING_DIRECTORY "${stage}" RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL 0 OR NOT output MATCHES "package-test/relocated/share/PanoStitchKit")
        message(FATAL_ERROR "CLI did not resolve relocated resources: ${output}\n${error}")
    endif()
endif()
message(STATUS "Relocated SDK consumer and CLI passed")
