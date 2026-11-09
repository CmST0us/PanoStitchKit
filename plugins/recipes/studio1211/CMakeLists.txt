# studio1211 配方。数值复刻属于版本化配方：这里保留经验证的运算顺序，
# 新的过渡曲线属于新的配方版本，不能就地改写既有参考语义。

add_library(pano_recipe_studio1211 STATIC
    src/ab_sun_glare.cpp
    src/panorama_remap.cpp
    src/flow_stitch.cpp
    src/stitch.cpp
    src/studio_dispatch.cpp
    src/studio_stitch.cpp
    src/warped_blend.cpp
    src/quaternion_slerp.cpp
    src/view_hold.cpp
    src/view_hold_builder.cpp
    src/ai_flow.cpp
    src/ai_stitch.cpp
    src/ai_compensation.cpp
    src/compensation_alpha.cpp
    src/compensation_tables.cpp
    src/column_compensation_build.cpp
    src/compensation_frame.cpp
    src/compensation_pipeline.cpp
    src/compensation_gains.cpp
    src/compensation_histogram.cpp
    src/compensation_postprocess.cpp
    src/dynamic_seam.cpp
    src/edge_compensation.cpp
    src/eis.cpp
    src/global_rotation.cpp
    src/eis_rotation.cpp
    src/eis_runtime.cpp
    src/exposure.cpp
    src/exposure_field.cpp
    src/multiband.cpp
    src/multiband_weights.cpp
    src/nn_color.cpp
    src/optical_flow.cpp
    src/oq101_configuration.cpp
    src/ai_compute.cpp
    src/compensate_pair.cpp
    src/coreml_inference.cpp
    src/host_compute.cpp
    src/host_inference.cpp
    src/oq101_geometry.cpp
    src/oq101_graph.cpp
    src/oq101_bindings.cpp
    src/pano_mesh.cpp
    src/pano_rect.cpp
    src/projection.cpp
    src/resources.cpp
    src/seam.cpp
    src/slice_sampling.cpp
)
add_library(Pano::RecipeStudio1211 ALIAS pano_recipe_studio1211)

target_include_directories(pano_recipe_studio1211
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# 网格生成用 host provider 的行并行：逐行独立，并行与串行逐位相同。
find_package(ZLIB REQUIRED)
target_link_libraries(pano_recipe_studio1211
    PUBLIC Pano::Contracts Pano::HostProvider Pano::Runtime
           Pano::ProviderAppleCoreMl Pano::CameraDji
    PRIVATE ZLIB::ZLIB)
target_compile_features(pano_recipe_studio1211 PUBLIC cxx_std_20)
set_target_properties(pano_recipe_studio1211 PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

# 浮点收缩设置**逐文件**跟随其来源，不设 target 级开关。
#
# 这不是风格问题：迁移 exposure.cpp 时给它加上 -ffp-contract=off，结果与旧
# 实现出现 16,235 处逐位差异；移除后立即逐位相同。数值代码的行为由源码**加上
# 编译选项**共同决定，只搬源码会静默改变结果。
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # 对应旧的 seam_blend_portable.cpp 一类：显式乘加序列不得被重组为 fma。
    set_property(SOURCE src/multiband_weights.cpp
        APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    # 旧的 buildRenderFrame 顶上写着 `#pragma clang fp contract(off)`；
    # 它里面唯一的浮点运算是 alpha 帽长度的 ceil，重组成 fma 会让长度差一。
    set_property(SOURCE src/column_compensation_build.cpp
        APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    # src/exposure.cpp 与 src/seam.cpp 在旧工程中**没有**关闭收缩，
    # 因此这里也不关闭——否则逐位对照会失败。
endif()

# GLES 后端的配方 kernel。单独一个目标，理由同下面的 Metal 版。
add_library(pano_recipe_studio1211_gles STATIC
    src/gles_compute.cpp
    # 补偿统计量前置的 GLES 实现。与 kernel 适配放在同一个目标里：两者都只在
    # 有 GLES 的机器上才装得起来。
    src/gles_compensation_statistics.cpp)
add_library(Pano::RecipeStudio1211Gles ALIAS pano_recipe_studio1211_gles)
target_link_libraries(pano_recipe_studio1211_gles
    PUBLIC Pano::RecipeStudio1211 Pano::ProviderGles Pano::InteropDmaBuf)
target_compile_features(pano_recipe_studio1211_gles PUBLIC cxx_std_20)
set_target_properties(pano_recipe_studio1211_gles PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

# Metal 后端的配方 kernel。**单独一个目标**：RK3588 上把 Metal provider 链进
# 配方是纯粹的死重量，而 Metal provider 本身在所有平台都能编译，所以这里用
# 目标切分而不是 #ifdef。
add_library(pano_recipe_studio1211_metal STATIC src/metal_compute.cpp src/metal_compensation.cpp src/metal_ai_images.cpp src/metal_ai_compute.cpp)
add_library(Pano::RecipeStudio1211Metal ALIAS pano_recipe_studio1211_metal)
target_link_libraries(pano_recipe_studio1211_metal
    PUBLIC Pano::RecipeStudio1211 Pano::ProviderMetal)
target_compile_features(pano_recipe_studio1211_metal PUBLIC cxx_std_20)
set_target_properties(pano_recipe_studio1211_metal PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
