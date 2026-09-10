# Host provider：不依赖任何加速硬件的可移植实现。
# 它是每个已发布配方的功能基线：平台 provider 加速合法阶段，缺能力时
# 这里必须仍然能跑出完整正确的结果。

add_library(pano_host_provider STATIC
    src/ordinary_fixed16.cpp
    src/p010_bt709.cpp
)
add_library(Pano::HostProvider ALIAS pano_host_provider)

target_include_directories(pano_host_provider
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_host_provider PUBLIC Pano::Core)
target_compile_features(pano_host_provider PUBLIC cxx_std_20)
set_target_properties(pano_host_provider PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_host_p010 tests/test_p010_bt709.cpp)
    target_link_libraries(pano_test_host_p010 PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_p010 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.p010 COMMAND pano_test_host_p010)
    set_tests_properties(provider.host.p010 PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")
endif()
