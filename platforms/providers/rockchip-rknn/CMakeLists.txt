# RKNN provider：NPU 上的两进两出光流推理。
#
# 与 MPP / RGA 同一套模式：有 librknnrt 就编真实实现，没有就编"诚实报告不可用"
# 的那一份，两者产出同一个 target。探测在 cmake/Rockchip.cmake 里，**必须**在
# add_subdirectory(platforms) 之前跑完——跑在后面时这里会永远选到 unavailable，
# 而且不报错。

if(PANOSTITCHKIT_HAS_RKNN)
    set(PANO_RKNN_SOURCE src/rknn_runtime.cpp)
else()
    set(PANO_RKNN_SOURCE src/rknn_unavailable.cpp)
endif()

add_library(pano_provider_rockchip_rknn STATIC ${PANO_RKNN_SOURCE})
add_library(Pano::ProviderRockchipRknn ALIAS pano_provider_rockchip_rknn)

target_include_directories(pano_provider_rockchip_rknn
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# HostProvider 在这里只提供 image_view.hpp 里的 constexpr 通道换算：同一个
# ChannelOrder 的分量位置不该在第二个地方再写一遍。
target_link_libraries(pano_provider_rockchip_rknn
    PUBLIC Pano::Core Pano::Contracts
    PRIVATE Pano::HostProvider)
if(PANOSTITCHKIT_HAS_RKNN)
    target_include_directories(pano_provider_rockchip_rknn
        PRIVATE "${PANOSTITCHKIT_RKNN_INCLUDE_DIR}")
    target_link_libraries(pano_provider_rockchip_rknn
        PRIVATE PanoStitchKit::RKNN)
endif()
target_compile_features(pano_provider_rockchip_rknn PUBLIC cxx_std_20)
set_target_properties(pano_provider_rockchip_rknn PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_rknn_inference tests/test_rknn_inference.cpp)
    target_link_libraries(pano_test_rknn_inference
        PRIVATE Pano::ProviderRockchipRknn Pano::HostProvider)
    # 模型是提取出来的**数据资产**（普通 blob，不走 LFS），所以板子上 checkout
    # 之后它就在那儿。路径用绝对路径传进去：ctest 的工作目录不是源码树。
    if(EXISTS "${PANOSTITCHKIT_RKNN_TEST_MODEL}")
        target_compile_definitions(pano_test_rknn_inference PRIVATE
            "PANO_RKNN_TEST_MODEL=\"${PANOSTITCHKIT_RKNN_TEST_MODEL}\"")
    endif()
    set_target_properties(pano_test_rknn_inference PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.rknn_inference
        COMMAND pano_test_rknn_inference)
    set_tests_properties(provider.rockchip.rknn_inference PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "modules;providers")
endif()
