# HEVC 码流描述：hvcC 记录与 length-prefixed access unit 的边界校验。
#
# 没有任何平台依赖——不用 FFmpeg、不用 VideoToolbox。hvcC 是容器与码流之间的
# 描述，谁解码、谁封装都不改变它的字节布局，所以它属于容器插件。

add_library(pano_container_hevc STATIC
    src/configuration.cpp
)
add_library(Pano::ContainerHevc ALIAS pano_container_hevc)

target_include_directories(pano_container_hevc
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_container_hevc PUBLIC Pano::Core)
target_compile_features(pano_container_hevc PUBLIC cxx_std_20)
set_target_properties(pano_container_hevc PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_container_hevc tests/test_configuration.cpp)
    target_link_libraries(pano_test_container_hevc PRIVATE Pano::ContainerHevc)
    set_target_properties(pano_test_container_hevc PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME container.hevc.configuration COMMAND pano_test_container_hevc)
    set_tests_properties(container.hevc.configuration PROPERTIES
        TIMEOUT 60 LABELS "modules;containers")
endif()
