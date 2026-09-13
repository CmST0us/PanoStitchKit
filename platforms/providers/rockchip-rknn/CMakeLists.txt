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

    # 链清单的解析。**在哪儿都跑**：纯文本处理，不碰厂商的 API。
    add_executable(pano_test_rknn_chain_manifest tests/test_rknn_chain_manifest.cpp)
    target_link_libraries(pano_test_rknn_chain_manifest
        PRIVATE Pano::ProviderRockchipRknn)
    set_target_properties(pano_test_rknn_chain_manifest PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.rockchip.rknn_chain_manifest
        COMMAND pano_test_rknn_chain_manifest)
    set_tests_properties(provider.rockchip.rknn_chain_manifest PROPERTIES
        TIMEOUT 60 LABELS "modules;providers")

    # 切开之后的 NNFlow。产物 389 MB，进不了仓库，所以路径由
    # `PANOSTITCHKIT_NNFLOW_CHAIN_DIR` 指进来，没设就返回 77。
    if(PANOSTITCHKIT_HAS_RKNN)
        add_executable(pano_test_nnflow_chain tests/test_nnflow_chain.cpp)
        target_link_libraries(pano_test_nnflow_chain
            PRIVATE Pano::ProviderRockchipRknn)
        if(PANOSTITCHKIT_NNFLOW_CHAIN_DIR)
            target_compile_definitions(pano_test_nnflow_chain PRIVATE
                "PANO_NNFLOW_CHAIN_DIR=\"${PANOSTITCHKIT_NNFLOW_CHAIN_DIR}\"")
        endif()
        set_target_properties(pano_test_nnflow_chain PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
        add_test(NAME provider.rockchip.nnflow_chain COMMAND pano_test_nnflow_chain)
        set_tests_properties(provider.rockchip.nnflow_chain PROPERTIES
            TIMEOUT 900 SKIP_RETURN_CODE 77 LABELS "modules;providers")
    endif()

    # 自定义算子的回路。**只有板子能答**：编译期的工具链对"CPU 上有没有这个
    # kernel"是沉默的（D-7 就是这么漏掉的）。
    #
    # 与其余用例不同，它**只在有 RKNN 的平台存在**：被测的是厂商那套 C API 的
    # 集成，用例本身要 include `rknn_api.h` 与 `rknn_custom_op.h`。写成"到处都
    # 编、没有就返回 77"的话，这两个头在 macOS 上就得有替身，而那替身会把
    # "签名对不对"这件事一起替掉。
    if(PANOSTITCHKIT_HAS_RKNN)
        add_executable(pano_test_rknn_grid_sample_custom_op
            tests/test_grid_sample_custom_op.cpp)
        target_link_libraries(pano_test_rknn_grid_sample_custom_op
            PRIVATE Pano::ProviderRockchipRknn PanoStitchKit::RKNN)
        target_include_directories(pano_test_rknn_grid_sample_custom_op
            PRIVATE "${PANOSTITCHKIT_RKNN_INCLUDE_DIR}")
        target_compile_definitions(pano_test_rknn_grid_sample_custom_op PRIVATE
            "PANO_GRID_SAMPLE_FIXTURES=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/data/grid-sample\"")
        if(EXISTS "${PANOSTITCHKIT_RKNN_TEST_MODEL}")
            # 顺带量"在不含自定义算子的模型上注册会不会被拒"——那决定
            # `RknnInference::create()` 能不能无条件注册。
            target_compile_definitions(pano_test_rknn_grid_sample_custom_op PRIVATE
                "PANO_RKNN_TEST_MODEL=\"${PANOSTITCHKIT_RKNN_TEST_MODEL}\"")
        endif()
        set_target_properties(pano_test_rknn_grid_sample_custom_op PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
        add_test(NAME provider.rockchip.grid_sample_custom_op
            COMMAND pano_test_rknn_grid_sample_custom_op)
        set_tests_properties(provider.rockchip.grid_sample_custom_op PROPERTIES
            TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "modules;providers")
    endif()
endif()
