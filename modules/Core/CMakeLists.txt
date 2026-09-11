# PanoCore：有理数时间、身份、错误与 Result。
# 不依赖文件系统、相机厂商、媒体库、GPU 或插件注册表——这条约束由
# tools/dev/check-boundaries.sh 的 no-vendor-headers 规则守住。

add_library(pano_core STATIC
    src/cpu_affinity.cpp
    src/error.cpp
    src/half.cpp
    src/identifiers.cpp
    src/math.cpp
    src/time.cpp
    src/wire.cpp
)
add_library(Pano::Core ALIAS pano_core)

target_include_directories(pano_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(pano_core PUBLIC cxx_std_20)
set_target_properties(pano_core PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(PANOSTITCHKIT_BUILD_TESTS)
    pano_module_test(core time)
    pano_module_test(core identifiers)
    pano_module_test(core error)
    pano_module_test(core math)
    pano_module_test(core half)
    pano_module_test(core digest)
    pano_module_test(core wire)
    pano_module_test(core cpu_affinity)
endif()
