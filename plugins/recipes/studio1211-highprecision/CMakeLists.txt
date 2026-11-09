# HighPrecision 配方。
#
# 与 `studio1211`（ordinary）是**两个配方**：共用 Core / Contracts / host provider，
# 但各有各的 kernel 与数值链。P4 要证明的正是"新增配方不需要修改导出主流程"，
# 所以它不链 `Pano::RecipeStudio1211`——真要链上了，那句话就不成立了。

add_library(pano_recipe_highprecision STATIC
    src/compute.cpp
    src/flow_resample.cpp
    src/inference.cpp
    src/models.cpp
    src/post_process.cpp
    src/metal_post.cpp
    src/metal_prepare.cpp
    src/prepare.cpp
    src/temporal.cpp
    src/tensor.cpp
)
add_library(Pano::RecipeHighPrecision ALIAS pano_recipe_highprecision)

target_include_directories(pano_recipe_highprecision
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_recipe_highprecision
    PUBLIC Pano::Core Pano::Contracts Pano::HostProvider Pano::Runtime
           Pano::ProviderAppleCoreMl Pano::CameraDji Pano::ProviderMetal)
target_compile_features(pano_recipe_highprecision PUBLIC cxx_std_20)
set_target_properties(pano_recipe_highprecision PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
