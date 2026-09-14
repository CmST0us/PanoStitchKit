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

# 全局旋转那条着色器是**预编译 AIR**，不是运行时编译的源码串。
#
# 另外三个 kernel 的 MSL 就写在各自的 .cpp 里，编译发生在运行时；这一条不行——
# 它的常量是从 DJI Studio 抽出来的 AIR 里**按位型**取的（`uintBitsToFloat`），
# 而重写成 MSL 源码会让那些常量经过一次十进制往返。所以这里在构建期把那两份
# `.air.ll` 汇成 metallib 再嵌成一个头文件，运行时 provider 自己注册它。
#
# AIR 源码是**已提取的素材**（数据，不是 DJI 的编译产物），现在还住在旧树的
# `src/metal/` 下；旧库退场时它们跟着这个 provider 走。
#
# 只在 Apple 上生成：`air-as` 与 `metallib` 是 Xcode 的工具。非 Apple 那一半用
# 桩，两半的入口由 `check-boundaries.sh --rule platform-stub-parity` 核对。
if(APPLE AND PSK_METAL_TOOLS_FOUND)
    set(PSK_METAL_PROVIDER_AIR_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation_metallib.hpp")
    set(PSK_METAL_PROVIDER_METALLIB
        "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation.metallib")
    set(PSK_METAL_PROVIDER_AIR_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/global_rotation_vertex.air.ll"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/global_rotation_fragment.air.ll"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/global_rotation_coordinates.air.ll")
    add_custom_command(OUTPUT "${PSK_METAL_PROVIDER_AIR_HEADER}"
        BYPRODUCTS "${PSK_METAL_PROVIDER_METALLIB}"
        COMMAND "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/scripts/build_global_rotation_air.py"
            "${PSK_METAL_PROVIDER_METALLIB}"
            --header "${PSK_METAL_PROVIDER_AIR_HEADER}"
            --air-as "${PSK_air-as_EXECUTABLE}"
            --metallib "${PSK_metallib_EXECUTABLE}"
            --sources "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        DEPENDS "${PROJECT_SOURCE_DIR}/scripts/build_global_rotation_air.py"
                ${PSK_METAL_PROVIDER_AIR_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/p010_convert.cpp"
        COMMENT "Building the Metal provider's embedded global rotation AIR"
        VERBATIM)
    target_sources(pano_provider_metal PRIVATE "${PSK_METAL_PROVIDER_AIR_HEADER}")
    target_include_directories(pano_provider_metal
        PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(pano_provider_metal
        PRIVATE PANO_METAL_EMBEDDED_GLOBAL_ROTATION_AIR=1)
endif()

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

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_rotation_p010 tests/test_rotation_p010.cpp)
    target_link_libraries(pano_test_rotation_p010 PRIVATE Pano::ProviderMetal)
    set_target_properties(pano_test_rotation_p010 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME provider.metal.rotation_p010 COMMAND pano_test_rotation_p010)
    set_tests_properties(provider.metal.rotation_p010 PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;providers")
endif()
