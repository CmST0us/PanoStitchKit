# 传统（PISFlowAB）配方。
#
# 它**链** `Pano::RecipeStudio1211`，而 HighPrecision 不链。两者的理由是同一条、
# 结论相反：不要复制被冻结的数值。
#
# 传统链的接缝那一步就是 `stitchFlowSeams`——DJI Studio 1.2.11 的 PISFlowAB，
# 与 AI 那条链共用去眩光、曝光补偿、覆盖扫描、融合的同一批逐位对照过的入口。
# 再抄一份等于让同一个算法有两个会各自漂移的副本。HighPrecision 的数值链真的
# 不同（CoreML 的三个模型），共用不到任何东西，所以那边不链。
#
# 两边一致的是**另一件事**：`modules/Runtime`、`modules/Kit`、`modules/Contracts`
# 都不知道这两个配方存在。那才是"新增配方不需要修改导出主流程"要证明的。

add_library(pano_recipe_traditional STATIC src/compute.cpp)
add_library(Pano::RecipeTraditional ALIAS pano_recipe_traditional)

target_include_directories(pano_recipe_traditional
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_recipe_traditional
    PUBLIC Pano::Core Pano::Contracts Pano::HostProvider Pano::Runtime
           Pano::RecipeStudio1211)
target_compile_features(pano_recipe_traditional PUBLIC cxx_std_20)
set_target_properties(pano_recipe_traditional PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

add_library(pano_recipe_traditional_metal STATIC src/metal_blend.cpp)
add_library(Pano::RecipeTraditionalMetal ALIAS pano_recipe_traditional_metal)
target_link_libraries(pano_recipe_traditional_metal
    PUBLIC Pano::RecipeTraditional Pano::ProviderMetal)
target_compile_features(pano_recipe_traditional_metal PUBLIC cxx_std_20)
set_target_properties(pano_recipe_traditional_metal PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

add_library(pano_recipe_traditional_gles STATIC src/gles_blend.cpp)
add_library(Pano::RecipeTraditionalGles ALIAS pano_recipe_traditional_gles)
target_link_libraries(pano_recipe_traditional_gles
    PUBLIC Pano::RecipeTraditional Pano::ProviderGles)
target_compile_features(pano_recipe_traditional_gles PUBLIC cxx_std_20)
set_target_properties(pano_recipe_traditional_gles PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
