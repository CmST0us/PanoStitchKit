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
# 详见 docs/validation/fp-contract-hypothesis.md。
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

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_recipe_multiband tests/test_multiband_weights.cpp)
    target_link_libraries(pano_test_recipe_multiband
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_multiband PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.multiband
        COMMAND pano_test_recipe_multiband)
    set_tests_properties(recipe.studio1211.multiband PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_heading tests/test_heading_math.cpp)
    target_link_libraries(pano_test_recipe_heading
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_heading PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.heading
        COMMAND pano_test_recipe_heading)
    set_tests_properties(recipe.studio1211.heading PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_oq101_execute
        tests/test_oq101_execute.cpp)
    target_link_libraries(pano_test_recipe_oq101_execute
        PRIVATE Pano::RecipeStudio1211 Pano::HostProvider Pano::Testing)
    set_target_properties(pano_test_recipe_oq101_execute PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.oq101_execute
        COMMAND pano_test_recipe_oq101_execute)
    set_tests_properties(recipe.studio1211.oq101_execute PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_ai_flow_split tests/test_ai_flow_split.cpp)
    target_link_libraries(pano_test_recipe_ai_flow_split
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_ai_flow_split PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.ai_flow_split
        COMMAND pano_test_recipe_ai_flow_split)
    set_tests_properties(recipe.studio1211.ai_flow_split PROPERTIES
        TIMEOUT 600 LABELS "modules;recipes")

    add_executable(pano_test_recipe_host_inference
        tests/test_host_inference.cpp)
    target_link_libraries(pano_test_recipe_host_inference
        PRIVATE Pano::RecipeStudio1211 Pano::HostProvider)
    set_target_properties(pano_test_recipe_host_inference PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.host_inference
        COMMAND pano_test_recipe_host_inference)
    set_tests_properties(recipe.studio1211.host_inference PROPERTIES
        TIMEOUT 300 LABELS "modules;recipes")

    add_executable(pano_test_recipe_gles_compute tests/test_gles_compute.cpp)
    target_link_libraries(pano_test_recipe_gles_compute
        PRIVATE Pano::RecipeStudio1211Gles Pano::HostProvider Pano::Runtime)
    set_target_properties(pano_test_recipe_gles_compute PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.gles_compute
        COMMAND pano_test_recipe_gles_compute)
    add_test(NAME recipe.studio1211.gles_fisheye_resize
        COMMAND pano_test_recipe_gles_compute --resize)
    set_tests_properties(recipe.studio1211.gles_fisheye_resize PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 60 LABELS "modules;recipes")
    set_tests_properties(recipe.studio1211.gles_compute PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    add_executable(pano_test_recipe_gles_dmabuf
        tests/test_gles_dmabuf_compute.cpp)
    target_link_libraries(pano_test_recipe_gles_dmabuf
        PRIVATE Pano::RecipeStudio1211Gles Pano::HostProvider
                Pano::InteropDmaBuf)
    set_target_properties(pano_test_recipe_gles_dmabuf PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.gles_dmabuf
        COMMAND pano_test_recipe_gles_dmabuf)
    set_tests_properties(recipe.studio1211.gles_dmabuf PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    add_executable(pano_test_recipe_gles_cylinder
        tests/test_gles_cylinder_compute.cpp)
    target_link_libraries(pano_test_recipe_gles_cylinder
        PRIVATE Pano::RecipeStudio1211Gles Pano::HostProvider Pano::Platform)
    set_target_properties(pano_test_recipe_gles_cylinder PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.gles_cylinder
        COMMAND pano_test_recipe_gles_cylinder)
    set_tests_properties(recipe.studio1211.gles_cylinder PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    add_executable(pano_test_recipe_metal_cylinder
        tests/test_metal_cylinder_compute.cpp)
    target_link_libraries(pano_test_recipe_metal_cylinder
        PRIVATE Pano::RecipeStudio1211Metal Pano::HostProvider Pano::Platform)
    set_target_properties(pano_test_recipe_metal_cylinder PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.metal_cylinder
        COMMAND pano_test_recipe_metal_cylinder)
    set_tests_properties(recipe.studio1211.metal_cylinder PROPERTIES
        TIMEOUT 300 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    add_executable(pano_test_recipe_metal_compute tests/test_metal_compute.cpp)
    target_link_libraries(pano_test_recipe_metal_compute
        PRIVATE Pano::RecipeStudio1211Metal Pano::HostProvider Pano::Runtime)
    set_target_properties(pano_test_recipe_metal_compute PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.metal_compute
        COMMAND pano_test_recipe_metal_compute)
    set_tests_properties(recipe.studio1211.metal_compute PROPERTIES
        TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;recipes")

    add_executable(pano_test_recipe_host_compute tests/test_host_compute.cpp)
    target_link_libraries(pano_test_recipe_host_compute
        PRIVATE Pano::RecipeStudio1211 Pano::HostProvider)
    set_target_properties(pano_test_recipe_host_compute PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.host_compute
        COMMAND pano_test_recipe_host_compute)
    set_tests_properties(recipe.studio1211.host_compute PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_ai_stages tests/test_ai_stages.cpp)
    target_link_libraries(pano_test_recipe_ai_stages
        PRIVATE Pano::RecipeStudio1211 Pano::Runtime Pano::Platform
                Pano::HostProvider Pano::Testing)
    set_target_properties(pano_test_recipe_ai_stages PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.ai_stages
        COMMAND pano_test_recipe_ai_stages)
    set_tests_properties(recipe.studio1211.ai_stages PROPERTIES
        TIMEOUT 900 LABELS "modules;recipes")

    add_executable(pano_test_recipe_oq101_chain tests/test_oq101_chain.cpp)
    target_link_libraries(pano_test_recipe_oq101_chain
        PRIVATE Pano::RecipeStudio1211 Pano::Runtime Pano::Platform
                Pano::HostProvider Pano::Testing)
    set_target_properties(pano_test_recipe_oq101_chain PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.oq101_chain
        COMMAND pano_test_recipe_oq101_chain)
    set_tests_properties(recipe.studio1211.oq101_chain PROPERTIES
        TIMEOUT 900 LABELS "modules;recipes")

    add_executable(pano_test_recipe_oq101_compensated_chain
        tests/test_oq101_compensated_chain.cpp)
    target_link_libraries(pano_test_recipe_oq101_compensated_chain
        PRIVATE Pano::RecipeStudio1211 Pano::Runtime Pano::Platform
                Pano::HostProvider Pano::Testing)
    set_target_properties(pano_test_recipe_oq101_compensated_chain PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.oq101_compensated_chain
        COMMAND pano_test_recipe_oq101_compensated_chain)
    set_tests_properties(recipe.studio1211.oq101_compensated_chain PROPERTIES
        TIMEOUT 900 LABELS "modules;recipes")

    add_executable(pano_test_recipe_oq101_limits tests/test_oq101_limits.cpp)
    target_link_libraries(pano_test_recipe_oq101_limits
        PRIVATE Pano::RecipeStudio1211 Pano::Runtime Pano::Platform
                Pano::HostProvider Pano::Testing)
    set_target_properties(pano_test_recipe_oq101_limits PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.oq101_limits
        COMMAND pano_test_recipe_oq101_limits)
    set_tests_properties(recipe.studio1211.oq101_limits PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_compensation_driver
        tests/test_compensation_driver.cpp)
    target_link_libraries(pano_test_recipe_compensation_driver
        PRIVATE Pano::RecipeStudio1211 Pano::HostProvider)
    set_target_properties(pano_test_recipe_compensation_driver PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.compensation_driver
        COMMAND pano_test_recipe_compensation_driver)
    set_tests_properties(recipe.studio1211.compensation_driver PROPERTIES
        TIMEOUT 600 LABELS "modules;recipes")

    add_executable(pano_test_recipe_oq101_geometry
        tests/test_oq101_geometry.cpp)
    target_link_libraries(pano_test_recipe_oq101_geometry
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_oq101_geometry PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.oq101_geometry
        COMMAND pano_test_recipe_oq101_geometry)
    set_tests_properties(recipe.studio1211.oq101_geometry PROPERTIES
        TIMEOUT 600 LABELS "modules;recipes")

    add_executable(pano_test_recipe_compensation_tables
        tests/test_compensation_tables.cpp)
    target_link_libraries(pano_test_recipe_compensation_tables
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_compensation_tables PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.compensation_tables
        COMMAND pano_test_recipe_compensation_tables)
    set_tests_properties(recipe.studio1211.compensation_tables PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_recipe_oq101_graph tests/test_oq101_graph.cpp)
    target_link_libraries(pano_test_recipe_oq101_graph
        PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_recipe_oq101_graph PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.oq101_graph
        COMMAND pano_test_recipe_oq101_graph)
    set_tests_properties(recipe.studio1211.oq101_graph PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_metal_compensation tests/test_metal_compensation.cpp)
    target_link_libraries(pano_test_metal_compensation PRIVATE Pano::RecipeStudio1211Metal)
    set_target_properties(pano_test_metal_compensation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.metal_compensation COMMAND pano_test_metal_compensation)
    set_tests_properties(recipe.studio1211.metal_compensation PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_metal_ai_images tests/test_metal_ai_images.cpp)
    target_link_libraries(pano_test_metal_ai_images PRIVATE Pano::RecipeStudio1211Metal)
    set_target_properties(pano_test_metal_ai_images PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.metal_ai_images COMMAND pano_test_metal_ai_images)
    set_tests_properties(recipe.studio1211.metal_ai_images PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_coreml_preparation tests/test_coreml_preparation.cpp)
    target_link_libraries(pano_test_coreml_preparation PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_coreml_preparation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.coreml_preparation COMMAND pano_test_coreml_preparation)
    set_tests_properties(recipe.studio1211.coreml_preparation PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS "modules;recipes;resources")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_ai_temporal_bytes tests/test_ai_temporal_bytes.cpp)
    target_link_libraries(pano_test_ai_temporal_bytes PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_ai_temporal_bytes PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.ai_temporal_bytes COMMAND pano_test_ai_temporal_bytes)
    set_tests_properties(recipe.studio1211.ai_temporal_bytes PROPERTIES TIMEOUT 120 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_compensation_validation tests/test_compensation_validation.cpp)
    target_compile_features(pano_test_compensation_validation PRIVATE cxx_std_20)
    set_target_properties(pano_test_compensation_validation PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.compensation_validation COMMAND pano_test_compensation_validation)
    set_tests_properties(recipe.studio1211.compensation_validation PROPERTIES TIMEOUT 120 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_gles_compensation_statistics tests/test_gles_compensation_statistics.cpp)
    target_link_libraries(pano_test_gles_compensation_statistics PRIVATE Pano::RecipeStudio1211Gles)
    set_target_properties(pano_test_gles_compensation_statistics PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.gles_compensation_statistics COMMAND pano_test_gles_compensation_statistics)
    set_tests_properties(recipe.studio1211.gles_compensation_statistics PROPERTIES
        TIMEOUT 60 SKIP_RETURN_CODE 77 LABELS "modules;recipes")
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_flow_gray_cache tests/test_flow_gray_cache.cpp)
    # The reference TU resolves the solver symbols before the static library;
    # all other dependencies and numerical compiler flags stay identical.
    add_executable(pano_test_flow_gray_reference
        tests/test_flow_gray_cache.cpp src/optical_flow.cpp)
    target_compile_definitions(pano_test_flow_gray_reference
        PRIVATE PANO_TEST_UNCACHED_GRAY_BYTES=1 PANO_TEST_SERIAL_DIRECTIONS=1)
    foreach(target pano_test_flow_gray_cache pano_test_flow_gray_reference)
        target_link_libraries(${target} PRIVATE Pano::RecipeStudio1211)
        set_target_properties(${target} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    endforeach()
    add_test(NAME recipe.studio1211.flow_gray_cache COMMAND ${CMAKE_COMMAND}
        -DCACHED=$<TARGET_FILE:pano_test_flow_gray_cache>
        -DREFERENCE=$<TARGET_FILE:pano_test_flow_gray_reference>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_flow_gray_cache.cmake)
    set_tests_properties(recipe.studio1211.flow_gray_cache PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_ab_low_images tests/test_ab_low_images.cpp)
    target_link_libraries(pano_test_ab_low_images PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_ab_low_images PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.ab_low_images COMMAND pano_test_ab_low_images)
    set_tests_properties(recipe.studio1211.ab_low_images PROPERTIES
        TIMEOUT 120 LABELS "modules;recipes")

    add_executable(pano_test_flow_warp_coordinates tests/test_flow_warp_coordinates.cpp)
    target_link_libraries(pano_test_flow_warp_coordinates PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_flow_warp_coordinates PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.flow_warp_coordinates COMMAND pano_test_flow_warp_coordinates)
    set_tests_properties(recipe.studio1211.flow_warp_coordinates PROPERTIES
        TIMEOUT 60 LABELS "modules;recipes")

    add_executable(pano_test_exposure_rounding tests/test_exposure_rounding.cpp)
    target_link_libraries(pano_test_exposure_rounding PRIVATE Pano::RecipeStudio1211)
    set_target_properties(pano_test_exposure_rounding PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.exposure_rounding COMMAND pano_test_exposure_rounding)
    set_tests_properties(recipe.studio1211.exposure_rounding PROPERTIES
        TIMEOUT 60 LABELS "modules;recipes")

    add_executable(pano_test_native_compensation_statistics tests/test_native_compensation_statistics.cpp)
    target_link_libraries(pano_test_native_compensation_statistics PRIVATE Pano::RecipeStudio1211Gles)
    set_target_properties(pano_test_native_compensation_statistics PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME recipe.studio1211.native_compensation_statistics COMMAND pano_test_native_compensation_statistics)
    set_tests_properties(recipe.studio1211.native_compensation_statistics PROPERTIES TIMEOUT 60 LABELS "modules;recipes")
endif()
