# OpenGL ES provider。
#
# 只在有 GPU 栈的部署里真正可用，但**在所有平台都能编译**：EGL 与 GLES 全部
# 走 dlopen，公开头文件不引入任何 Khronos 头。这让"这台机器上没有 GLES"
# 成为一个可以返回的结果，而不是配置期找不到头文件——与 Metal provider 同一
# 条规则。
#
# 手写的类型/常量/函数签名由 src/gl_conformance.cpp 在有真实头文件的平台上
# 用 static_assert 锁住；该 TU 只取类型，不链接 libEGL / libGLESv2。

add_library(pano_provider_gles STATIC
    src/context.cpp
    src/fence.cpp
    src/discovery.cpp
    src/dmabuf_import.cpp
    src/external_sampling.cpp
    src/gl_api.cpp
    src/kernels/rgba8.cpp
    src/kernels/ai_resample.cpp
    src/kernels/cylinder.cpp
    src/kernels/global_rotation.cpp
    src/mesh_slot.cpp
    src/kernels/p010_convert.cpp
    src/kernels/pano_rect.cpp
    src/resource_cache.cpp
    src/resource_access.cpp
    src/resource_pool.cpp
    src/transfer.cpp
    src/gl_conformance.cpp
    src/domain_interop.cpp
    src/device_services.cpp
)
add_library(Pano::ProviderGles ALIAS pano_provider_gles)

target_include_directories(pano_provider_gles
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_gles PUBLIC Pano::Core Pano::Contracts Pano::Platform Pano::InteropDmaBuf Pano::InteropNegotiator)
target_compile_features(pano_provider_gles PUBLIC cxx_std_20)
set_target_properties(pano_provider_gles PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
if(NOT WIN32)
    # dlopen 在 glibc 2.34 之前在 libdl 里。
    target_link_libraries(pano_provider_gles PUBLIC ${CMAKE_DL_LIBS})
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_gles_fence tests/test_fence.cpp)
    target_link_libraries(pano_test_gles_fence PRIVATE Pano::ProviderGles)
    set_target_properties(pano_test_gles_fence PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.gles.fence COMMAND pano_test_gles_fence)
    set_tests_properties(provider.gles.fence PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")

    add_executable(pano_test_provider_gles_resource_pool
        tests/test_resource_pool.cpp)
    target_link_libraries(pano_test_provider_gles_resource_pool
        PRIVATE Pano::ProviderGles Pano::HostProvider)
    set_target_properties(pano_test_provider_gles_resource_pool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.gles.resource_pool
        COMMAND pano_test_provider_gles_resource_pool)
    set_tests_properties(provider.gles.resource_pool PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")

    add_executable(pano_test_provider_gles tests/test_context.cpp)
    target_link_libraries(pano_test_provider_gles PRIVATE Pano::ProviderGles Pano::InteropDmaBuf)
    set_target_properties(pano_test_provider_gles PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.gles.context COMMAND pano_test_provider_gles)
    # 没有 GPU 栈时用例返回 77 表示跳过，而不是失败——"没有 GLES"是合法结果。
    set_tests_properties(provider.gles.context PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")

    # 外部采样的改写是纯字符串变换，任何机器上都跑——它不需要 GPU，所以不给
    # SKIP_RETURN_CODE：这里没有"这台机器不支持"这种合法结果。
    add_executable(pano_test_gles_external_sampling tests/test_external_sampling.cpp)
    target_link_libraries(pano_test_gles_external_sampling PRIVATE Pano::ProviderGles)
    set_target_properties(pano_test_gles_external_sampling PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.gles.external_sampling
        COMMAND pano_test_gles_external_sampling)
    set_tests_properties(provider.gles.external_sampling PROPERTIES
        TIMEOUT 60 LABELS "modules;providers")
endif()
