# Integration check for an install tree that has moved since installation.
set(stage "${BINARY_ROOT}/package-test/${CONFIG}")
file(REMOVE_RECURSE "${stage}")
set(config_args)
set(consumer_args "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=${stage}/consumer/bin")
if(CONFIG)
    list(APPEND config_args --config "${CONFIG}")
    string(TOUPPER "${CONFIG}" upper_config)
    list(APPEND consumer_args "-DCMAKE_BUILD_TYPE=${CONFIG}"
        "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_${upper_config}=${stage}/consumer/bin")
endif()
if(OSX_ARCHITECTURES)
    list(APPEND consumer_args "-DCMAKE_OSX_ARCHITECTURES=${OSX_ARCHITECTURES}")
endif()
if(OSX_DEPLOYMENT_TARGET)
    list(APPEND consumer_args "-DCMAKE_OSX_DEPLOYMENT_TARGET=${OSX_DEPLOYMENT_TARGET}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BINARY_ROOT}" ${config_args} --prefix "${stage}/original"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "SDK install failed: ${output}\n${error}")
endif()
file(RENAME "${stage}/original" "${stage}/relocated")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE_ROOT}/examples/sdk-consumer"
    -B "${stage}/consumer" -G "${GENERATOR}" "-DCMAKE_PREFIX_PATH=${stage}/relocated" ${consumer_args}
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Installed SDK configure failed: ${output}\n${error}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${stage}/consumer" ${config_args}
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Installed SDK link failed: ${output}\n${error}")
endif()
execute_process(COMMAND "${stage}/consumer/bin/sdk-consumer"
    WORKING_DIRECTORY "${stage}" RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
set(expected "resources=${stage}/relocated/${INSTALL_DATADIR}/PanoStitchKit/1.2.11-build28782")
string(FIND "${output}" "${expected}" resource_position)
if(NOT status EQUAL 0 OR resource_position EQUAL -1)
    message(FATAL_ERROR "Consumer did not resolve relocated resources: ${output}\n${error}")
endif()
# 旧实现的 `pano-stitch --check-resources` 此前在这里再验一遍重定位。它退场之后
# 这条由上面的 sdk-consumer 单独承担：那一条走的是**安装出来的 SDK 头与库**，
# 而不是一个命令行开关，覆盖面更宽。
message(STATUS "Relocated SDK consumer passed")
