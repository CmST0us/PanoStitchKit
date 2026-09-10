set(_resource_roots "${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT};${PANOSTITCHKIT_MODEL_ROOT}")
if(PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP)
    list(APPEND _resource_roots "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rockchip")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" "-DRESOURCE_ROOTS=${_resource_roots}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyResources.cmake" RESULT_VARIABLE _verified)
if(NOT _verified EQUAL 0)
    message(FATAL_ERROR "Required runtime resources are incomplete; see the diagnostic above")
endif()
add_custom_target(verify-resources ALL
    COMMAND "${CMAKE_COMMAND}" "-DRESOURCE_ROOTS=${_resource_roots}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyResources.cmake"
    COMMENT "Checking runtime resource integrity" VERBATIM)
# Compatibility with existing SDK integration commands.
add_custom_target(verify-dji-resources DEPENDS verify-resources)
add_custom_target(verify-dji-models DEPENDS verify-resources)
