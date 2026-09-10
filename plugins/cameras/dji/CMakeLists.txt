# DJI OQ 系列相机 profile。机型语义的唯一转换点。
# 只依赖 Contracts：不解析容器，不读文件，不引入旧 SDK 类型。

add_library(pano_camera_dji STATIC
    src/camera_profile.cpp
)
add_library(Pano::CameraDji ALIAS pano_camera_dji)

target_include_directories(pano_camera_dji
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_camera_dji PUBLIC Pano::Contracts)
target_compile_features(pano_camera_dji PUBLIC cxx_std_20)
set_target_properties(pano_camera_dji PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_camera_dji tests/test_camera_profile.cpp)
    target_link_libraries(pano_test_camera_dji PRIVATE Pano::CameraDji)
    set_target_properties(pano_test_camera_dji PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME plugin.camera.dji COMMAND pano_test_camera_dji)
    set_tests_properties(plugin.camera.dji PROPERTIES
        TIMEOUT 120 LABELS "modules;plugins")
endif()
