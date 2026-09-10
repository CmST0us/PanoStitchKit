# DJI Studio 私有 runtime 的数值对照 Host。产品库不包含它们。
#
# 这些实现在运行期 dlopen DJI Studio 自己的编译产物（DualStitcher、ml_fis、
# libdInfer、libMNN、openmcv2 以及由 PanoPreview 派生的 bundle），因此只能
# 作为验证 oracle 使用，不能进入任何交付闭包。开启方式：
#
#   cmake --preset macos-dev -DPANOSTITCHKIT_BUILD_DJI_HOST_HARNESS=ON
#
# 真正跑出数值需要本机安装对应版本的 DJI Studio；未安装时 Host 会 fail-closed。

if(NOT APPLE)
    message(FATAL_ERROR "The DJI host harness only exists for macOS arm64")
endif()

add_library(psk_dji_host_harness STATIC
    src/dji_eis_runtime.cpp
    src/high_precision.cpp
    src/high_precision_compensation.cpp
    src/high_precision_seams.cpp
    src/ml_fis_runtime_lease.cpp
    src/pis_flow_ab_sep.cpp
    src/pis_flow_ai_ab.cpp
    src/pis_flow_ai_sep_host.cpp
    src/raw_stitcher.cpp
    src/traditional_compensation.cpp
)
add_library(PanoStitchKit::DjiHostHarness ALIAS psk_dji_host_harness)

target_include_directories(psk_dji_host_harness
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(psk_dji_host_harness PUBLIC PanoStitchKit::panostitchkit)
target_compile_features(psk_dji_host_harness PUBLIC cxx_std_17)
set_target_properties(psk_dji_host_harness PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

# 研究制品不安装，也不参与 install 闭包。
set_target_properties(psk_dji_host_harness PROPERTIES EXCLUDE_FROM_ALL FALSE)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(psk_test_dji_hosts tests/test_dji_hosts.cpp)
    target_link_libraries(psk_test_dji_hosts PRIVATE PanoStitchKit::DjiHostHarness)
    target_include_directories(psk_test_dji_hosts PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME research.dji_hosts COMMAND psk_test_dji_hosts)
    set_tests_properties(research.dji_hosts PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "research")
endif()
