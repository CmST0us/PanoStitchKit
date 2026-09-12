# PanoPlatform：聚合设备与能力，绑定资源服务。
# 依赖 Contracts；不包含任何供应商头，也不决定配方、画质与回退政策。

add_library(pano_platform STATIC
    src/platform.cpp
    src/upload.cpp
)
add_library(Pano::Platform ALIAS pano_platform)

target_include_directories(pano_platform
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(pano_platform PUBLIC Pano::Contracts)
target_compile_features(pano_platform PUBLIC cxx_std_20)
set_target_properties(pano_platform PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(PANOSTITCHKIT_BUILD_TESTS)
    pano_module_test(platform catalog)
endif()
