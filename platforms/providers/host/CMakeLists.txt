# Host provider：不依赖任何加速硬件的可移植实现。
# 它是每个已发布配方的功能基线：平台 provider 加速合法阶段，缺能力时
# 这里必须仍然能跑出完整正确的结果。

add_library(pano_host_provider STATIC
    src/color_statistics.cpp
    src/device_services.cpp
    src/resource_access.cpp
    src/resource_pool.cpp
    src/worker_pool.cpp
    src/compensation_correct.cpp
    src/compensation_prepare.cpp
    src/edge_light.cpp
    src/flow_resample.cpp
    src/flow_temporal.cpp
    src/global_rotation.cpp
    src/grid_sample.cpp
    src/gaussian_blur.cpp
    src/histogram_statistics.cpp
    src/image_view.cpp
    src/metal_compatible_math.cpp
    src/ordinary_fixed16.cpp
    src/p010_bt709.cpp
    src/nv12_bt709.cpp
    src/rgba16_warp.cpp
    src/seam_blend.cpp
    src/sun_glare.cpp
    src/domain_interop.cpp
)
add_library(Pano::HostProvider ALIAS pano_host_provider)

target_include_directories(pano_host_provider
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
find_package(ZLIB REQUIRED)
target_link_libraries(pano_host_provider
    PUBLIC Pano::Core Pano::Contracts PRIVATE ZLIB::ZLIB Pano::InteropNegotiator)
# Metal 倒数修正表只在实现文件里展开，不进公开头文件。
target_include_directories(pano_host_provider PRIVATE src)
target_compile_features(pano_host_provider PUBLIC cxx_std_20)
set_target_properties(pano_host_provider PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    # 归一化坐标的双线性重采样。预言器是 ONNX 的 GridSample，所以它在任何机器上都跑。
    add_executable(pano_test_host_grid_sample tests/test_grid_sample.cpp)
    target_link_libraries(pano_test_host_grid_sample PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_grid_sample PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.grid_sample COMMAND pano_test_host_grid_sample)
    set_tests_properties(provider.host.grid_sample PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_flow_align_corners
        tests/test_flow_align_corners.cpp)
    target_link_libraries(pano_test_host_flow_align_corners
        PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_flow_align_corners PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.flow_align_corners
        COMMAND pano_test_host_flow_align_corners)
    set_tests_properties(provider.host.flow_align_corners PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_upload tests/test_upload.cpp)
    target_link_libraries(pano_test_host_upload
        PRIVATE Pano::HostProvider Pano::Platform)
    set_target_properties(pano_test_host_upload PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.upload COMMAND pano_test_host_upload)
    set_tests_properties(provider.host.upload PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_parallel_for tests/test_parallel_for.cpp)
    target_link_libraries(pano_test_host_parallel_for PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_parallel_for PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.parallel_for
        COMMAND pano_test_host_parallel_for)
    set_tests_properties(provider.host.parallel_for PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_worker_pool tests/test_worker_pool.cpp)
    target_link_libraries(pano_test_host_worker_pool PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_worker_pool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.worker_pool COMMAND pano_test_host_worker_pool)
    set_tests_properties(provider.host.worker_pool PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_nv12 tests/test_nv12_bt709.cpp)
    target_link_libraries(pano_test_host_nv12 PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_nv12 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.nv12 COMMAND pano_test_host_nv12)
    set_tests_properties(provider.host.nv12 PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_p010 tests/test_p010_bt709.cpp)
    target_link_libraries(pano_test_host_p010 PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_p010 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.p010 COMMAND pano_test_host_p010)
    set_tests_properties(provider.host.p010 PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_photometric tests/test_photometric.cpp)
    target_link_libraries(pano_test_host_photometric PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_photometric PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.photometric COMMAND pano_test_host_photometric)
    set_tests_properties(provider.host.photometric PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_host_resource_pool tests/test_resource_pool.cpp)
    target_link_libraries(pano_test_host_resource_pool PRIVATE Pano::HostProvider)
    set_target_properties(pano_test_host_resource_pool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.host.resource_pool
        COMMAND pano_test_host_resource_pool)
    set_tests_properties(provider.host.resource_pool PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")
endif()

# 浮点收缩**逐文件**跟随来源。src/seam_blend.cpp 的两个核在旧工程里
# （cmake/Library.cmake 的 -ffp-contract=off 列表）都关闭了收缩：显式写出的
# 乘加序列不得被重组成 fma，否则过渡带上会与 GPU 差一个量化级。
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_property(SOURCE
        src/color_statistics.cpp
    src/compensation_correct.cpp
        src/compensation_prepare.cpp
        src/edge_light.cpp
    src/seam_blend.cpp
        APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    # src/gaussian_blur.cpp 对应旧的 mps_gaussian_portable.cpp，它**不在**
    # 旧工程的关闭列表里，所以这里也不关——关掉会让逐位对照失败。
    #
    # src/rgba16_warp.cpp 同理（对应旧的 rgba16_flow.cpp）。它一度被误加进上面
    # 这张表：往源码列表里插一行时连带插进了这里，因为两处都出现 seam_blend.cpp。
    # 后果是 46/8976 个像素差 1 —— 逐位对照抓到了，但
    # `asset_inventory.py --check` 的 FP_CONTRACT_TARGETS 抓不到：那张表检查的是
    # **缺**了 pragma，不是**多**了编译选项。
endif()
