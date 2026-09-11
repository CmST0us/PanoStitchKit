# HEVC 码流描述：hvcC 记录、Annex-B ↔ length-prefixed 的换装，以及 SPS 里
# hvcC 需要的那几个字段。
#
# 没有任何平台依赖——不用 FFmpeg、不用 VideoToolbox。这些都是容器与码流之间的
# 描述，谁解码、谁封装都不改变字节布局，所以它属于容器插件。编解码 provider
# 引用这里，而不是反过来让容器去依赖某个平台的编解码头。

add_library(pano_container_hevc STATIC
    src/bitstream.cpp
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
