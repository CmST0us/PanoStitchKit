# RKNN provider：NPU 上的两进两出光流推理。
#
# 与 MPP / RGA 同一套模式：有 librknnrt 就编真实实现，没有就编"诚实报告不可用"
# 的那一份，两者产出同一个 target。探测在 cmake/Rockchip.cmake 里，**必须**在
# add_subdirectory(platforms) 之前跑完——跑在后面时这里会永远选到 unavailable，
# 而且不报错。

if(PANOSTITCHKIT_HAS_RKNN)
    # 自定义算子单独一个翻译单元：它与 `RknnInference` 没有共享状态，而它要引
    # 厂商的第二个头 `rknn_custom_op.h`。
    set(PANO_RKNN_SOURCE src/rknn_runtime.cpp src/grid_sample_custom_op.cpp
                         src/rknn_tensor_session.cpp)
else()
    set(PANO_RKNN_SOURCE src/rknn_unavailable.cpp)
endif()
# 链清单的解析到处都编：它是纯文本处理，而它是这一层唯一容易写错的部分。
list(APPEND PANO_RKNN_SOURCE src/rknn_chain_manifest.cpp)

add_library(pano_provider_rockchip_rknn STATIC ${PANO_RKNN_SOURCE})
add_library(Pano::ProviderRockchipRknn ALIAS pano_provider_rockchip_rknn)

target_include_directories(pano_provider_rockchip_rknn
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# HostProvider 提供两样东西：image_view.hpp 里的 constexpr 通道换算（同一个
# ChannelOrder 的分量位置不该在第二个地方再写一遍），以及自定义算子 `cstGridSample`
# 真正调用的 `gridSampleBilinearBatch`——**数值只有一份**，见 rknn_custom_ops.hpp。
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
