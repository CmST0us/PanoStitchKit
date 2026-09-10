add_library(pano_bridge_dji_osv STATIC
    src/dji_osv_metadata.cpp
)
add_library(Pano::BridgeDjiOsv ALIAS pano_bridge_dji_osv)

target_include_directories(pano_bridge_dji_osv
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# 这条对旧库的依赖是刻意的、有退出条件的破例，见 README。
target_link_libraries(pano_bridge_dji_osv
    PUBLIC Pano::CameraDji PanoStitchKit::panostitchkit)
target_compile_features(pano_bridge_dji_osv PUBLIC cxx_std_20)
set_target_properties(pano_bridge_dji_osv PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_bridge_dji_osv tests/test_dji_osv_metadata.cpp)
    target_link_libraries(pano_test_bridge_dji_osv
        PRIVATE Pano::BridgeDjiOsv)
    set_target_properties(pano_test_bridge_dji_osv PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME bridge.dji_osv COMMAND pano_test_bridge_dji_osv)
    set_tests_properties(bridge.dji_osv PROPERTIES
        TIMEOUT 120 LABELS "bridge")
endif()
