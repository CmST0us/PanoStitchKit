# 跨资源域连接的真实协商方。
#
# 它不认识任何域的名字：判断完全来自两端 adapter 的回答（见头文件）。因此它
# 不链接任何 provider——各域的 adapter 由各自的 provider 提供，由组合层登记。

add_library(pano_interop_negotiator STATIC src/negotiator.cpp)
add_library(Pano::InteropNegotiator ALIAS pano_interop_negotiator)

target_include_directories(pano_interop_negotiator
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_interop_negotiator PUBLIC Pano::Core Pano::Contracts)
target_compile_features(pano_interop_negotiator PUBLIC cxx_std_20)
set_target_properties(pano_interop_negotiator PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_interop_negotiator tests/test_negotiator.cpp)
    target_link_libraries(pano_test_interop_negotiator
        PRIVATE Pano::InteropNegotiator)
    set_target_properties(pano_test_interop_negotiator PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME interop.negotiator COMMAND pano_test_interop_negotiator)
    set_tests_properties(interop.negotiator PROPERTIES
        TIMEOUT 60 LABELS "modules;interop")

    # P3 出口门的三条负面路径。用替身 provider——验的是策略与协商，与硬件无关。
    add_executable(pano_test_interop_policy_paths tests/test_policy_paths.cpp)
    target_link_libraries(pano_test_interop_policy_paths
        PRIVATE Pano::InteropNegotiator Pano::HostProvider Pano::InteropDmaBuf
                Pano::Runtime)
    set_target_properties(pano_test_interop_policy_paths PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME interop.policy_paths COMMAND pano_test_interop_policy_paths)
    set_tests_properties(interop.policy_paths PROPERTIES
        TIMEOUT 60 LABELS "modules;interop")

    # **只有这个用例链接 provider。** 库本身不链接它们——协商方不认识域名。
    # 这一条在两个平台上验的东西不同，而两边都有断言：macOS 上 Metal 可用而
    # GLES 不可用，板子上 GLES 有 DMA-BUF 导入扩展，于是那条零拷贝边是真的。
    add_executable(pano_test_interop_real_domains tests/test_real_domains.cpp)
    target_link_libraries(pano_test_interop_real_domains
        PRIVATE Pano::InteropNegotiator Pano::HostProvider Pano::InteropDmaBuf
                Pano::ProviderGles Pano::ProviderMetal)
    set_target_properties(pano_test_interop_real_domains PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME interop.real_domains
        COMMAND pano_test_interop_real_domains)
    set_tests_properties(interop.real_domains PROPERTIES
        TIMEOUT 120 LABELS "modules;interop")
endif()
