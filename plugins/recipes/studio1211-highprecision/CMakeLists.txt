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

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_highprecision_compute tests/test_compute.cpp)
    target_link_libraries(pano_test_highprecision_compute
        PRIVATE Pano::RecipeHighPrecision Pano::Testing)
    set_target_properties(pano_test_highprecision_compute PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.highprecision.compute
        COMMAND pano_test_highprecision_compute)
    set_tests_properties(recipe.highprecision.compute PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    # warp 与 blend 跑真模型的回归守卫。**它填的是退场留下的洞**：那条唯一的数值
    # 用例的预言器是旧实现。非 Apple 与缺模型包的机器上返回 77。
    add_executable(pano_test_highprecision_post tests/test_post_processing.cpp)
    target_link_libraries(pano_test_highprecision_post
        PRIVATE Pano::RecipeHighPrecision)
    target_compile_definitions(pano_test_highprecision_post PRIVATE
        PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
    set_target_properties(pano_test_highprecision_post PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.highprecision.post_processing
        COMMAND pano_test_highprecision_post)
    set_tests_properties(recipe.highprecision.post_processing PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    # 我们自己那份 warp，对着 Core ML 验过的 NumPy 参照的摘要。**没有 Core ML
    # 也跑**：摘要是提交进来的，所以这条在板子上同样是判据。
    add_executable(pano_test_highprecision_warp tests/test_warp_post_process.cpp)
    target_link_libraries(pano_test_highprecision_warp
        PRIVATE Pano::RecipeHighPrecision)
    target_compile_definitions(pano_test_highprecision_warp PRIVATE
        "PANO_WARP_DIGEST=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/data/warp-digest.f32\"")
    set_target_properties(pano_test_highprecision_warp PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.highprecision.warp COMMAND pano_test_highprecision_warp)
    set_tests_properties(recipe.highprecision.warp PROPERTIES
        TIMEOUT 600 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    add_executable(pano_test_highprecision_tensor tests/test_tensor.cpp)
    target_link_libraries(pano_test_highprecision_tensor
        PRIVATE Pano::RecipeHighPrecision)
    set_target_properties(pano_test_highprecision_tensor PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.highprecision.tensor
        COMMAND pano_test_highprecision_tensor)
    set_tests_properties(recipe.highprecision.tensor PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_highprecision_pyramid tests/test_pyramid.cpp)
    target_link_libraries(pano_test_highprecision_pyramid PRIVATE Pano::RecipeHighPrecision)
    set_target_properties(pano_test_highprecision_pyramid PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.highprecision.pyramid COMMAND pano_test_highprecision_pyramid)
    set_tests_properties(recipe.highprecision.pyramid PROPERTIES
        TIMEOUT 30 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_highprecision_metal_prepare tests/test_metal_prepare.cpp)
    target_link_libraries(pano_test_highprecision_metal_prepare PRIVATE Pano::RecipeHighPrecision)
    add_test(NAME recipe.highprecision.metal_prepare COMMAND pano_test_highprecision_metal_prepare)
    set_tests_properties(recipe.highprecision.metal_prepare PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_highprecision_temporal tests/test_temporal.cpp)
    target_link_libraries(pano_test_highprecision_temporal PRIVATE Pano::RecipeHighPrecision)
    add_test(NAME recipe.highprecision.temporal COMMAND pano_test_highprecision_temporal)
    set_tests_properties(recipe.highprecision.temporal PROPERTIES TIMEOUT 30 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_highprecision_metal_post tests/test_metal_post.cpp)
    target_link_libraries(pano_test_highprecision_metal_post PRIVATE Pano::RecipeHighPrecision)
    add_test(NAME recipe.highprecision.metal_post COMMAND pano_test_highprecision_metal_post)
    set_tests_properties(recipe.highprecision.metal_post PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_highprecision_flow_resample tests/test_flow_resample.cpp)
    target_link_libraries(pano_test_highprecision_flow_resample PRIVATE Pano::RecipeHighPrecision)
    add_test(NAME recipe.highprecision.flow_resample COMMAND pano_test_highprecision_flow_resample)
endif()
