# 组合根。**唯一允许同时依赖 `platforms/` 与 `plugins/` 的地方。**
#
# 架构的每一层都刻意不认识别的层，那意味着没有任何一层能把它们装起来；在这一层
# 之前，唯一装得起来的地方是测试文件——于是"新架构能跑"这句话只对测试成立。

add_library(pano_assembly STATIC
    src/clip_transport.cpp
    src/high_precision.cpp
    src/studio1211_bindings.cpp
    src/studio1211_geometry.cpp
    src/machine.cpp
    src/rga_output.cpp
    src/studio1211.cpp
    src/traditional.cpp
)
add_library(Pano::Assembly ALIAS pano_assembly)

target_include_directories(pano_assembly
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# The public MachineOptions contains a portable Apple policy value. Declare
# its provider dependency on every platform; non-Apple builds use its stubs,
# and only the APPLE branch below links Apple frameworks.
target_link_libraries(pano_assembly
    PUBLIC Pano::Kit Pano::Platform Pano::Runtime
           Pano::HostProvider Pano::ProviderMetal Pano::ProviderGles
           Pano::ProviderAppleVideo
           Pano::InteropDmaBuf Pano::InteropNegotiator
           Pano::ProviderRockchipRga Pano::ProviderRockchipMpp
           Pano::ProviderRockchipRknn
           Pano::RecipeStudio1211 Pano::RecipeStudio1211Metal
           Pano::RecipeStudio1211Gles Pano::RecipeHighPrecision
           Pano::RecipeTraditional Pano::RecipeTraditionalMetal Pano::RecipeTraditionalGles
           Pano::ContainerOsv Pano::ContainerMp4 Pano::CameraDji)
if(APPLE)
    target_sources(pano_assembly PRIVATE src/apple_video_bridge.mm)
    set_source_files_properties(src/apple_video_bridge.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(pano_assembly PUBLIC
        "-framework Metal" "-framework CoreVideo" "-framework Foundation")
endif()
target_compile_features(pano_assembly PUBLIC cxx_std_20)
set_target_properties(pano_assembly PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
