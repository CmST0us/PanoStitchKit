cmake_minimum_required(VERSION 3.16)

project(PanoStitchKit VERSION 0.1.0 LANGUAGES CXX)

option(PANOSTITCHKIT_BUILD_TOOLS "Build command-line tools" ON)
option(PANOSTITCHKIT_BUILD_TESTS "Build tests" ON)
option(
    PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX
    "Enable optional FFmpeg/libavformat OSV demux support"
    ON
)
option(
    PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX
    "Enable optional FFmpeg/libavformat HEVC MP4 mux support"
    ON
)
option(
    PANOSTITCHKIT_ENABLE_GLES_GPU
    "Enable optional EGL/OpenGL ES 3.1 GPU compute backend"
    ON
)
option(
    PANOSTITCHKIT_ENABLE_CUDA_GPU
    "Enable optional CUDA driver-API GPU compute backend"
    ON
)
set(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/dji-studio/1.1.45-build26798"
    CACHE PATH "DJI Studio 1.1.45 build 26798 algorithm resource root")

set(PANOSTITCHKIT_VIDEO_CODEC_SOURCE src/video_toolbox_codec_stub.cpp)
set(PANOSTITCHKIT_METAL_P010_SOURCE src/metal_p010_stub.cpp)
if(APPLE)
    enable_language(OBJCXX)
    set(PANOSTITCHKIT_VIDEO_CODEC_SOURCE src/video_toolbox_codec.mm)
    set(PANOSTITCHKIT_METAL_P010_SOURCE src/metal_p010.mm)
endif()

set(PANOSTITCHKIT_OSV_DEMUX_SOURCE src/osv_demuxer_stub.cpp)
set(PANOSTITCHKIT_HEVC_MP4_MUX_SOURCE src/hevc_mp4_muxer_stub.cpp)
set(PANOSTITCHKIT_HW_VIDEO_CODEC_SOURCE src/hw_video_codec_stub.cpp)
set(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX OFF)
set(PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX OFF)
if(PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX OR
   PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(
            PANOSTITCHKIT_FFMPEG
            QUIET
            IMPORTED_TARGET
            libavformat
            libavcodec
            libavutil
        )
        if(TARGET PkgConfig::PANOSTITCHKIT_FFMPEG)
            if(PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX)
                set(PANOSTITCHKIT_OSV_DEMUX_SOURCE src/osv_demuxer_ffmpeg.cpp)
                set(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX ON)
            endif()
            if(PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX)
                set(PANOSTITCHKIT_HEVC_MP4_MUX_SOURCE
                    src/hevc_mp4_muxer_ffmpeg.cpp)
                set(PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX ON)
            endif()
            # VAAPI/CUDA 硬件编解码与容器能力共用同一组 FFmpeg 库。
            set(PANOSTITCHKIT_HW_VIDEO_CODEC_SOURCE
                src/hw_video_codec_ffmpeg.cpp)
        endif()
    endif()
endif()

# GPU 计算后端只需要头文件：EGL/GLES 与 CUDA 驱动都在运行期 dlopen，
# 因此库本身不会对 libEGL/libGLESv2/libcuda 产生链接期依赖。
set(PANOSTITCHKIT_GLES_GPU_SOURCE src/gpu_compute_gles_stub.cpp)
set(PANOSTITCHKIT_HAS_GLES_GPU OFF)
if(PANOSTITCHKIT_ENABLE_GLES_GPU AND NOT APPLE)
    find_path(PANOSTITCHKIT_EGL_INCLUDE_DIR EGL/egl.h)
    find_path(PANOSTITCHKIT_GLES_INCLUDE_DIR GLES3/gl31.h)
    if(PANOSTITCHKIT_EGL_INCLUDE_DIR AND PANOSTITCHKIT_GLES_INCLUDE_DIR)
        set(PANOSTITCHKIT_GLES_GPU_SOURCE src/gpu_compute_gles.cpp)
        set(PANOSTITCHKIT_HAS_GLES_GPU ON)
    endif()
endif()

set(PANOSTITCHKIT_CUDA_GPU_SOURCE src/gpu_compute_cuda_stub.cpp)
set(PANOSTITCHKIT_HAS_CUDA_GPU OFF)
if(PANOSTITCHKIT_ENABLE_CUDA_GPU AND NOT APPLE)
    find_path(PANOSTITCHKIT_CUDA_INCLUDE_DIR cuda.h
        PATHS /usr/local/cuda/include /usr/include)
    if(PANOSTITCHKIT_CUDA_INCLUDE_DIR)
        set(PANOSTITCHKIT_CUDA_GPU_SOURCE src/gpu_compute_cuda.cpp)
        set(PANOSTITCHKIT_HAS_CUDA_GPU ON)
    endif()
endif()

add_library(panostitchkit STATIC
    src/gpu_compute.cpp
    ${PANOSTITCHKIT_GLES_GPU_SOURCE}
    ${PANOSTITCHKIT_CUDA_GPU_SOURCE}
    src/gpu_stage_validation.cpp
    src/hevc_annexb.cpp
    ${PANOSTITCHKIT_HW_VIDEO_CODEC_SOURCE}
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
    src/hevc_configuration.cpp
    ${PANOSTITCHKIT_HEVC_MP4_MUX_SOURCE}
    src/math.cpp
    src/metal_gpu.cpp
    ${PANOSTITCHKIT_METAL_P010_SOURCE}
    src/ml_fis_runtime_lease.cpp
    src/multiband.cpp
    src/nn_color.cpp
    src/oq101_main10_stitcher.cpp
    ${PANOSTITCHKIT_OSV_DEMUX_SOURCE}
    src/osv_frame_scheduler.cpp
    src/pano_rect.cpp
    src/p010_bt709.cpp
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
    src/unorm16_half.cpp
    src/video_metadata.cpp
    ${PANOSTITCHKIT_VIDEO_CODEC_SOURCE}
)
add_library(PanoStitchKit::panostitchkit ALIAS panostitchkit)

find_package(ZLIB REQUIRED)
target_link_libraries(panostitchkit PUBLIC ZLIB::ZLIB)

if(PANOSTITCHKIT_HAS_GLES_GPU)
    target_include_directories(panostitchkit PRIVATE
        ${PANOSTITCHKIT_EGL_INCLUDE_DIR} ${PANOSTITCHKIT_GLES_INCLUDE_DIR})
endif()
if(PANOSTITCHKIT_HAS_CUDA_GPU)
    target_include_directories(panostitchkit PRIVATE
        ${PANOSTITCHKIT_CUDA_INCLUDE_DIR})
endif()
if(PANOSTITCHKIT_HAS_GLES_GPU OR PANOSTITCHKIT_HAS_CUDA_GPU)
    # 两个后端都用 dlopen 解析驱动符号。
    target_link_libraries(panostitchkit PUBLIC ${CMAKE_DL_LIBS})
endif()

if(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX OR
   PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
    target_link_libraries(
        panostitchkit
        PRIVATE PkgConfig::PANOSTITCHKIT_FFMPEG
    )
endif()
if(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX)
    target_compile_definitions(
        panostitchkit
        PRIVATE PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX=1
    )
endif()

if(APPLE)
    find_library(PANOSTITCHKIT_COREFOUNDATION_FRAMEWORK CoreFoundation)
    find_library(PANOSTITCHKIT_COREMEDIA_FRAMEWORK CoreMedia)
    find_library(PANOSTITCHKIT_COREVIDEO_FRAMEWORK CoreVideo)
    find_library(PANOSTITCHKIT_FOUNDATION_FRAMEWORK Foundation)
    find_library(PANOSTITCHKIT_METAL_FRAMEWORK Metal)
    find_library(PANOSTITCHKIT_VIDEOTOOLBOX_FRAMEWORK VideoToolbox)
    if(NOT PANOSTITCHKIT_COREFOUNDATION_FRAMEWORK OR
       NOT PANOSTITCHKIT_COREMEDIA_FRAMEWORK OR
       NOT PANOSTITCHKIT_COREVIDEO_FRAMEWORK OR
       NOT PANOSTITCHKIT_FOUNDATION_FRAMEWORK OR
       NOT PANOSTITCHKIT_METAL_FRAMEWORK OR
       NOT PANOSTITCHKIT_VIDEOTOOLBOX_FRAMEWORK)
        message(FATAL_ERROR
            "VideoToolbox/Metal P010 requires Apple video frameworks")
    endif()
    target_link_libraries(
        panostitchkit
        PUBLIC
            ${PANOSTITCHKIT_COREFOUNDATION_FRAMEWORK}
            ${PANOSTITCHKIT_COREMEDIA_FRAMEWORK}
            ${PANOSTITCHKIT_COREVIDEO_FRAMEWORK}
            ${PANOSTITCHKIT_FOUNDATION_FRAMEWORK}
            ${PANOSTITCHKIT_METAL_FRAMEWORK}
            ${PANOSTITCHKIT_VIDEOTOOLBOX_FRAMEWORK}
    )
endif()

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
if(APPLE)
    set_target_properties(panostitchkit PROPERTIES
        OBJCXX_STANDARD 17
        OBJCXX_STANDARD_REQUIRED ON
        OBJCXX_EXTENSIONS OFF
    )
endif()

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

    add_executable(
        pano_benchmark_gpu_compute
        tools/pano_benchmark_gpu_compute.cpp
    )
    target_link_libraries(
        pano_benchmark_gpu_compute
        PRIVATE PanoStitchKit::panostitchkit
    )

    add_executable(
        pano_benchmark_cpu_pipeline
        tools/pano_benchmark_cpu_pipeline.cpp
    )
    target_link_libraries(
        pano_benchmark_cpu_pipeline
        PRIVATE PanoStitchKit::panostitchkit
    )

    add_executable(
        pano_benchmark_metal_global
        tools/pano_benchmark_metal_global.cpp
    )
    target_link_libraries(
        pano_benchmark_metal_global
        PRIVATE PanoStitchKit::panostitchkit
    )

    add_executable(
        pano_benchmark_metal_stages
        tools/pano_benchmark_metal_stages.cpp
    )
    target_link_libraries(
        pano_benchmark_metal_stages
        PRIVATE PanoStitchKit::panostitchkit
    )

    add_executable(
        pano_benchmark_metal_p010
        tools/pano_benchmark_metal_p010.cpp
    )
    target_link_libraries(
        pano_benchmark_metal_p010
        PRIVATE PanoStitchKit::panostitchkit
    )

    add_executable(
        pano_osv_demux_probe
        tools/pano_osv_demux_probe.cpp
    )
    target_link_libraries(
        pano_osv_demux_probe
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

        add_executable(
            pano_videotoolbox_probe
            tools/pano_videotoolbox_probe.cpp
        )
        target_link_libraries(
            pano_videotoolbox_probe
            PRIVATE PanoStitchKit::panostitchkit
        )

        if(PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
            add_executable(
                pano_videotoolbox_mp4_mux_probe
                tools/pano_videotoolbox_mp4_mux_probe.cpp
            )
            target_link_libraries(
                pano_videotoolbox_mp4_mux_probe
                PRIVATE PanoStitchKit::panostitchkit
            )
        endif()

        if(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX AND
           PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
            add_executable(
                pano_stitch_dji_osv_main10
                tools/pano_stitch_dji_osv_main10.mm
            )
            set_target_properties(
                pano_stitch_dji_osv_main10
                PROPERTIES
                    OBJCXX_STANDARD 17
                    OBJCXX_STANDARD_REQUIRED ON
                    OBJCXX_EXTENSIONS OFF
            )
            target_link_libraries(
                pano_stitch_dji_osv_main10
                PRIVATE PanoStitchKit::panostitchkit
            )
        endif()

        if(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX)
            find_library(PANOSTITCHKIT_METAL_FRAMEWORK Metal)
            if(NOT PANOSTITCHKIT_METAL_FRAMEWORK)
                message(FATAL_ERROR
                    "OSV VideoToolbox decode probe requires Metal.framework")
            endif()
            add_executable(
                pano_osv_videotoolbox_decode_probe
                tools/pano_osv_videotoolbox_decode_probe.mm
            )
            set_target_properties(
                pano_osv_videotoolbox_decode_probe
                PROPERTIES
                    OBJCXX_STANDARD 17
                    OBJCXX_STANDARD_REQUIRED ON
                    OBJCXX_EXTENSIONS OFF
            )
            target_link_libraries(
                pano_osv_videotoolbox_decode_probe
                PRIVATE
                    PanoStitchKit::panostitchkit
                    ${PANOSTITCHKIT_METAL_FRAMEWORK}
            )
        endif()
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
        panostitchkit_metal_gpu_tests
        tests/test_metal_gpu.cpp
    )
    target_link_libraries(
        panostitchkit_metal_gpu_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_metal_gpu_tests
        COMMAND panostitchkit_metal_gpu_tests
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

    add_executable(
        panostitchkit_video_toolbox_codec_tests
        tests/test_video_toolbox_codec.cpp
    )
    target_link_libraries(
        panostitchkit_video_toolbox_codec_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_video_toolbox_codec_tests
        COMMAND panostitchkit_video_toolbox_codec_tests
    )

    add_executable(
        panostitchkit_unorm16_half_tests
        tests/test_unorm16_half.cpp
    )
    target_link_libraries(
        panostitchkit_unorm16_half_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_unorm16_half_tests
        COMMAND panostitchkit_unorm16_half_tests
    )

    add_executable(
        panostitchkit_p010_bt709_tests
        tests/test_p010_bt709.cpp
    )
    target_link_libraries(
        panostitchkit_p010_bt709_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_p010_bt709_tests
        COMMAND panostitchkit_p010_bt709_tests
    )

    if(APPLE)
        add_executable(
            panostitchkit_metal_p010_tests
            tests/test_metal_p010.mm
        )
        set_target_properties(
            panostitchkit_metal_p010_tests
            PROPERTIES
                OBJCXX_STANDARD 17
                OBJCXX_STANDARD_REQUIRED ON
                OBJCXX_EXTENSIONS OFF
        )
        target_link_libraries(
            panostitchkit_metal_p010_tests
            PRIVATE PanoStitchKit::panostitchkit
        )
        add_test(
            NAME panostitchkit_metal_p010_tests
            COMMAND panostitchkit_metal_p010_tests
        )

        add_executable(
            panostitchkit_pis_flow_ai_sep_metal_tests
            tests/test_pis_flow_ai_sep_metal.mm
        )
        set_target_properties(
            panostitchkit_pis_flow_ai_sep_metal_tests
            PROPERTIES
                OBJCXX_STANDARD 17
                OBJCXX_STANDARD_REQUIRED ON
                OBJCXX_EXTENSIONS OFF
        )
        target_compile_definitions(
            panostitchkit_pis_flow_ai_sep_metal_tests
            PRIVATE
                PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT}"
        )
        target_link_libraries(
            panostitchkit_pis_flow_ai_sep_metal_tests
            PRIVATE PanoStitchKit::panostitchkit
        )
        add_test(
            NAME panostitchkit_pis_flow_ai_sep_metal_tests
            COMMAND panostitchkit_pis_flow_ai_sep_metal_tests
        )
    endif()

    add_executable(
        panostitchkit_hevc_configuration_tests
        tests/test_hevc_configuration.cpp
    )
    target_link_libraries(
        panostitchkit_hevc_configuration_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_hevc_configuration_tests
        COMMAND panostitchkit_hevc_configuration_tests
    )

    add_executable(
        panostitchkit_hevc_mp4_muxer_tests
        tests/test_hevc_mp4_muxer.cpp
    )
    target_link_libraries(
        panostitchkit_hevc_mp4_muxer_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_hevc_mp4_muxer_tests
        COMMAND panostitchkit_hevc_mp4_muxer_tests
    )

    add_executable(
        panostitchkit_osv_demuxer_tests
        tests/test_osv_demuxer.cpp
    )
    target_link_libraries(
        panostitchkit_osv_demuxer_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_osv_demuxer_tests
        COMMAND panostitchkit_osv_demuxer_tests
    )

    add_executable(
        panostitchkit_osv_frame_scheduler_tests
        tests/test_osv_frame_scheduler.cpp
    )
    target_link_libraries(
        panostitchkit_osv_frame_scheduler_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_osv_frame_scheduler_tests
        COMMAND panostitchkit_osv_frame_scheduler_tests
    )

    # 没有可用 GPU 后端的构建机上返回 77（skip），契约部分仍会执行。
    add_executable(
        panostitchkit_hw_video_codec_tests
        tests/test_hw_video_codec.cpp
    )
    target_link_libraries(
        panostitchkit_hw_video_codec_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_hw_video_codec_tests
        COMMAND panostitchkit_hw_video_codec_tests
    )
    set_tests_properties(
        panostitchkit_hw_video_codec_tests
        PROPERTIES SKIP_RETURN_CODE 77
    )

    add_executable(
        panostitchkit_gpu_compute_tests
        tests/test_gpu_compute.cpp
    )
    target_link_libraries(
        panostitchkit_gpu_compute_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_gpu_compute_tests
        COMMAND panostitchkit_gpu_compute_tests
    )
    set_tests_properties(
        panostitchkit_gpu_compute_tests
        PROPERTIES SKIP_RETURN_CODE 77
    )

    add_executable(
        panostitchkit_oq101_main10_stitcher_tests
        tests/test_oq101_main10_stitcher.cpp
    )
    target_link_libraries(
        panostitchkit_oq101_main10_stitcher_tests
        PRIVATE PanoStitchKit::panostitchkit
    )
    add_test(
        NAME panostitchkit_oq101_main10_stitcher_tests
        COMMAND panostitchkit_oq101_main10_stitcher_tests
    )

    if(TARGET pano_videotoolbox_probe)
        add_test(
            NAME panostitchkit_videotoolbox_probe
            COMMAND pano_videotoolbox_probe
        )
        set_tests_properties(
            panostitchkit_videotoolbox_probe
            PROPERTIES SKIP_RETURN_CODE 77
        )
    endif()
endif()

# macOS 自带 shasum(1)，Linux/coreutils 提供的是 sha256sum(1)；两者对同一份
# SHA256SUMS 的校验语义一致，按平台选择实际可用的那个。
if(APPLE)
    set(PANOSTITCHKIT_SHA256_CHECK shasum -a 256 -c)
else()
    set(PANOSTITCHKIT_SHA256_CHECK sha256sum -c)
endif()
add_custom_target(verify-dji-resources
    COMMAND ${CMAKE_COMMAND} -E chdir
        "${PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT}"
        ${PANOSTITCHKIT_SHA256_CHECK} SHA256SUMS
    COMMENT "Verifying DJI Studio 1.1.45 algorithm resources"
    VERBATIM
)
add_custom_target(verify-dji-models)
add_dependencies(verify-dji-models verify-dji-resources)
