# RGA provider：DMA-BUF 之间的格式转换与缩放。
#
# 与容器插件同一套模式：有 librga 就编真实实现，没有就编"诚实报告不可用"的那
# 一份，两者产出同一个 target。探测在 cmake/Rockchip.cmake 里，**必须**在
# add_subdirectory(platforms) 之前跑完——跑在后面时这里会永远选到 unavailable，
# 而且不报错。

if(PANOSTITCHKIT_HAS_RGA)
    set(PANO_RGA_SOURCE src/rga_im2d.cpp)
else()
    set(PANO_RGA_SOURCE src/rga_unavailable.cpp)
endif()

# 适配层与"有没有 librga"无关：它调 convertDmaBuf，而那两份实现都提供了。
# 没有 RGA 时 supports() 如实说不——那本身就是这一层要验的契约之一。
add_library(pano_provider_rockchip_rga STATIC
    ${PANO_RGA_SOURCE}
    src/image_processing.cpp)
add_library(Pano::ProviderRockchipRga ALIAS pano_provider_rockchip_rga)

target_include_directories(pano_provider_rockchip_rga
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_rockchip_rga
    PUBLIC Pano::Core Pano::Contracts Pano::InteropDmaBuf)
if(PANOSTITCHKIT_HAS_RGA)
    target_include_directories(pano_provider_rockchip_rga
        PRIVATE "${PANOSTITCHKIT_RGA_INCLUDE_DIR}")
    target_link_libraries(pano_provider_rockchip_rga PRIVATE PanoStitchKit::RGA)
endif()
target_compile_features(pano_provider_rockchip_rga PUBLIC cxx_std_20)
set_target_properties(pano_provider_rockchip_rga PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_rga_image_processing
        tests/test_image_processing.cpp)
    target_link_libraries(pano_test_rga_image_processing
        PRIVATE Pano::ProviderRockchipRga Pano::HostProvider)
    set_target_properties(pano_test_rga_image_processing PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.rga_image_processing
        COMMAND pano_test_rga_image_processing)
    set_tests_properties(provider.rockchip.rga_image_processing PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")

    add_executable(pano_test_provider_rockchip_rga tests/test_rga.cpp)
    target_link_libraries(pano_test_provider_rockchip_rga
        PRIVATE Pano::ProviderRockchipRga Pano::InteropDmaBuf)
    set_target_properties(pano_test_provider_rockchip_rga PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.rga COMMAND pano_test_provider_rockchip_rga)
    set_tests_properties(provider.rockchip.rga PROPERTIES
        TIMEOUT 60 SKIP_RETURN_CODE 77 LABELS "modules;providers")
endif()
