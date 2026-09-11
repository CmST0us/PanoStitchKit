# Rockchip MPP provider。
#
# 目前只包含 MPP 紧凑 10 bit 排布的解包——它是**纯函数**，不需要 librockchip_mpp，
# 因此在任何机器上都编译、都测试。aarch64 上还能同时覆盖 NEON 与标量两条路径，
# 所以 Apple Silicon 的 Mac 也是这一条的有效测试机。
#
# 解码器本身按探测结果加入（cmake/Rockchip.cmake，必须在 platforms 之前跑完）。

add_library(pano_provider_rockchip_mpp STATIC src/p010_unpack.cpp)
add_library(Pano::ProviderRockchipMpp ALIAS pano_provider_rockchip_mpp)

target_include_directories(pano_provider_rockchip_mpp
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_rockchip_mpp PUBLIC Pano::Core)
target_compile_features(pano_provider_rockchip_mpp PUBLIC cxx_std_20)
set_target_properties(pano_provider_rockchip_mpp PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_provider_rockchip_mpp tests/test_p010_unpack.cpp)
    target_link_libraries(pano_test_provider_rockchip_mpp
        PRIVATE Pano::ProviderRockchipMpp)
    set_target_properties(pano_test_provider_rockchip_mpp PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.mpp_p010 COMMAND pano_test_provider_rockchip_mpp)
    set_tests_properties(provider.rockchip.mpp_p010 PROPERTIES
        TIMEOUT 60 LABELS "modules;providers")
endif()
