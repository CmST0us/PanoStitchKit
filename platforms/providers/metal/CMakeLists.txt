# Apple Metal provider。
#
# 只在 Apple 平台构建进产品，但**在所有平台都能编译**：运行期垫片通过
# dlopen 调用，头文件不引入 Metal 的 Objective-C 头。这让"系统上没有 Metal"
# 成为一个可以返回的结果，而不是链接期的失败。

add_library(pano_provider_metal STATIC
    src/compute_pass.cpp
    src/context.cpp
    src/native_frame.cpp
    src/transfer.cpp
    src/discovery.cpp
    src/kernels/cylinder.cpp
    src/kernels/p010_convert.cpp
    src/kernels/global_rotation.cpp
    src/kernels/pano_rect.cpp
    src/objc_runtime.cpp
    src/render_pass.cpp
    src/resource_cache.cpp
    src/resource_access.cpp
    src/resource_pool.cpp
    src/domain_interop.cpp
    src/device_services.cpp
)
add_library(Pano::ProviderMetal ALIAS pano_provider_metal)

target_include_directories(pano_provider_metal
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_provider_metal PUBLIC Pano::Core Pano::Contracts Pano::Platform Pano::InteropNegotiator)
target_compile_features(pano_provider_metal PUBLIC cxx_std_20)
set_target_properties(pano_provider_metal PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_provider_metal_resource_pool
        tests/test_resource_pool.cpp)
    target_link_libraries(pano_test_provider_metal_resource_pool
        PRIVATE Pano::ProviderMetal Pano::HostProvider)
    set_target_properties(pano_test_provider_metal_resource_pool PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.metal.resource_pool
        COMMAND pano_test_provider_metal_resource_pool)
    set_tests_properties(provider.metal.resource_pool PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")

    add_executable(pano_test_provider_metal tests/test_context.cpp)
    target_link_libraries(pano_test_provider_metal PRIVATE Pano::ProviderMetal)
    set_target_properties(pano_test_provider_metal PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.metal.context COMMAND pano_test_provider_metal)
    set_tests_properties(provider.metal.context PROPERTIES
        TIMEOUT 120 LABELS "modules;providers")

    add_executable(pano_test_provider_metal_native_frame tests/test_native_frame.cpp)
    target_link_libraries(pano_test_provider_metal_native_frame
        PRIVATE Pano::ProviderMetal)
    set_target_properties(pano_test_provider_metal_native_frame PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.metal.native_frame
        COMMAND pano_test_provider_metal_native_frame)
    set_tests_properties(provider.metal.native_frame PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")
endif()
