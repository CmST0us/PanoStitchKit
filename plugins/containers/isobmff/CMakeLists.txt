# ISO BMFF 容器读取。只做盒子遍历与样本定位，不解样本内容——
# 这是它能被相机插件、编解码 provider 和工具共用的前提。
# 没有任何平台依赖：不碰 GPU、codec 或 OS 特有的 I/O。

add_library(pano_container_isobmff STATIC
    src/reader.cpp
)
add_library(Pano::ContainerIsoBmff ALIAS pano_container_isobmff)

target_include_directories(pano_container_isobmff
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_container_isobmff PUBLIC Pano::Core)
target_compile_features(pano_container_isobmff PUBLIC cxx_std_20)
set_target_properties(pano_container_isobmff PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_isobmff tests/test_reader.cpp)
    target_link_libraries(pano_test_isobmff PRIVATE Pano::ContainerIsoBmff)
    set_target_properties(pano_test_isobmff PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME container.isobmff COMMAND pano_test_isobmff)
    set_tests_properties(container.isobmff PROPERTIES
        TIMEOUT 120 LABELS "modules;containers")
endif()
