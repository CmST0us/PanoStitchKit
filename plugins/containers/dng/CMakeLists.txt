# DNG/TIFF 容器里的 DJI 私有元数据。
# 只解析文件，不认识任何渲染或几何语义——那些在配方与相机插件里。

add_library(pano_container_dng STATIC
    src/metadata.cpp
)
add_library(Pano::ContainerDng ALIAS pano_container_dng)

target_include_directories(pano_container_dng
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_container_dng PUBLIC Pano::Core)
target_compile_features(pano_container_dng PUBLIC cxx_std_20)
set_target_properties(pano_container_dng PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
