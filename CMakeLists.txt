cmake_minimum_required(VERSION 3.16)

project(PanoStitchKit VERSION 0.1.0 LANGUAGES CXX)

option(PANOSTITCHKIT_BUILD_TOOLS "Build command-line tools" ON)
option(PANOSTITCHKIT_BUILD_TESTS "Build tests" ON)
set(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/dji-studio/1.1.45-build26798"
    CACHE PATH "DJI Studio 1.1.45 build 26798 algorithm resource root")

add_library(panostitchkit STATIC
    src/dng_metadata.cpp
    src/dji_eis_runtime.cpp
    src/dji_studio_resources.cpp
    src/eis.cpp
    src/eis_global_render.cpp
    src/eis_mesh.cpp
    src/exposure.cpp
    src/flow.cpp
    src/high_precision.cpp
    src/high_precision_compensation.cpp
    src/math.cpp
    src/ml_fis_runtime_lease.cpp
    src/multiband.cpp
    src/nn_color.cpp
    src/pano_rect.cpp
    src/pis_flow_ab_sep.cpp
    src/pis_flow_ab_sun_glare.cpp
    src/pis_flow_ai.cpp
    src/pis_flow_ai_ab.cpp
    src/pis_flow_ai_sep.cpp
    src/projection.cpp
    src/raw_stitcher.cpp
    src/rgba16_flow.cpp
    src/seam.cpp
    src/stitcher.cpp
    src/sun_glare.cpp
    src/traditional_compensation.cpp
    src/video_metadata.cpp
)
add_library(PanoStitchKit::panostitchkit ALIAS panostitchkit)

find_package(ZLIB REQUIRED)
target_link_libraries(panostitchkit PUBLIC ZLIB::ZLIB)

target_compile_features(panostitchkit PUBLIC cxx_std_17)
target_compile_definitions(panostitchkit PRIVATE
    PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT}"
)
target_include_directories(panostitchkit
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
set_target_properties(panostitchkit PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

if(PANOSTITCHKIT_BUILD_TOOLS)
    add_executable(pano_inspect tools/pano_inspect.cpp)
    target_link_libraries(pano_inspect PRIVATE PanoStitchKit::panostitchkit)

    add_executable(
        pano_stitch_dji_remap_stream
        tools/pano_stitch_dji_remap_stream.cpp
    )
    target_link_libraries(
        pano_stitch_dji_remap_stream
        PRIVATE PanoStitchKit::panostitchkit
    )

    # 该工具会加载 DJI Studio 私有 arm64 Host，并用 dup/dup2 隔离 MNN
    # stdout；其他平台仍可构建可移植 SDK 与静态 remap 工具。
    if(APPLE)
        add_executable(
            pano_stitch_dji_mnn_stream
            tools/pano_stitch_dji_mnn_stream.cpp
        )
        target_link_libraries(
            pano_stitch_dji_mnn_stream
            PRIVATE PanoStitchKit::panostitchkit
        )

        add_executable(
            pano_stitch_dji_eis_mnn_10bit_stream
            tools/pano_stitch_dji_eis_mnn_10bit_stream.cpp
        )
        target_link_libraries(
            pano_stitch_dji_eis_mnn_10bit_stream
            PRIVATE PanoStitchKit::panostitchkit
        )
    endif()
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    enable_testing()
    add_executable(panostitchkit_tests tests/test_main.cpp)
    target_link_libraries(panostitchkit_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_tests COMMAND panostitchkit_tests)

    add_executable(
        panostitchkit_eis_global_render_tests
        tests/test_eis_global_render.cpp
    )
    target_link_libraries(
        panostitchkit_eis_global_render_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_eis_global_render_tests
        COMMAND panostitchkit_eis_global_render_tests
    )

    add_executable(
        panostitchkit_eis_cpu_cylinder_tests
        tests/test_eis_cpu_cylinder.cpp
    )
    target_link_libraries(
        panostitchkit_eis_cpu_cylinder_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_eis_cpu_cylinder_tests
        COMMAND panostitchkit_eis_cpu_cylinder_tests
    )

    add_executable(
        panostitchkit_rgba16_float_path_tests
        tests/test_rgba16_float_path.cpp
    )
    target_link_libraries(
        panostitchkit_rgba16_float_path_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_rgba16_float_path_tests
        COMMAND panostitchkit_rgba16_float_path_tests
    )

    add_executable(
        panostitchkit_cylinder_cpst_tests
        tests/test_cylinder_cpst.cpp
    )
    target_link_libraries(
        panostitchkit_cylinder_cpst_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_cylinder_cpst_tests
        COMMAND panostitchkit_cylinder_cpst_tests
    )
endif()

add_custom_target(verify-dji-resources
    COMMAND ${CMAKE_COMMAND} -E chdir
        "${PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT}"
        shasum -a 256 -c SHA256SUMS
    COMMENT "Verifying DJI Studio 1.1.45 algorithm resources"
    VERBATIM
)
add_custom_target(verify-dji-models)
add_dependencies(verify-dji-models verify-dji-resources)
