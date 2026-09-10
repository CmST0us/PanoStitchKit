cmake_minimum_required(VERSION 3.16)

project(PanoStitchKit VERSION 0.1.0 LANGUAGES CXX)

# Single-config SDK builds should not silently ship unoptimized CPU stages.
# Explicit Debug/RelWithDebInfo choices and multi-config generators are preserved.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

option(PANOSTITCHKIT_BUILD_TOOLS "Build command-line tools" ON)
option(PANOSTITCHKIT_BUILD_TESTS "Build tests" ON)
option(PANOSTITCHKIT_TEST_PRIVATE_HOST_1145
    "Run research integration tests requiring DJI Studio 1.1.45 private binaries" OFF)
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
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(PANOSTITCHKIT_INSTALL_RESOURCES "Install the standalone 1.2.11 algorithm data" ON)
set(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/dji-studio/1.2.11-build28782"
    CACHE PATH "DJI Studio 1.2.11 build 28782 source algorithm resource root")
set(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT
    ""
    CACHE PATH "Optional external DJI Studio 1.1.45 research resource root (not bundled)")

set(PANOSTITCHKIT_AI_RESAMPLE_SOURCE src/pis_flow_ai_threshold_portable.cpp src/pis_flow_ai_warp_stub.cpp
        src/pis_flow_ai_resample_gles.cpp)
set(PANOSTITCHKIT_AI_TEMPORAL_SOURCE src/pis_flow_ai_temporal_portable.cpp)
set(PANOSTITCHKIT_COREML_SOURCE src/pis_flow_ai_coreml_portable.cpp src/high_precision_coreml_stub.cpp)
set(PANOSTITCHKIT_VIDEO_CODEC_SOURCE src/video_toolbox_codec_stub.cpp)
set(PANOSTITCHKIT_METAL_P010_SOURCE src/metal_p010_stub.cpp)
if(APPLE)
    enable_language(OBJCXX)
    set(PANOSTITCHKIT_AI_RESAMPLE_SOURCE src/pis_flow_ai_warp.mm
        src/pis_flow_ai_resample.mm)
    set(PANOSTITCHKIT_AI_TEMPORAL_SOURCE src/pis_flow_ai_temporal.mm)
    set(PANOSTITCHKIT_COREML_SOURCE src/pis_flow_ai_coreml.mm src/high_precision_coreml.mm src/high_precision_flow_coreml.mm src/high_precision_post_coreml.mm)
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
    src/dji_model_resource.cpp
    src/high_precision_tensor.cpp
    src/high_precision_prepare.cpp
    src/high_precision_temporal.cpp src/high_precision_pipeline.cpp
    src/pis_flow_ai_coreml_output.cpp
    src/pis_flow_ai_coreml_images.cpp
    ${PANOSTITCHKIT_COREML_SOURCE}
    ${PANOSTITCHKIT_AI_TEMPORAL_SOURCE}
    ${PANOSTITCHKIT_AI_RESAMPLE_SOURCE}
    src/pis_flow_ai_estimator.cpp
    src/pis_flow_ai_pipeline.cpp
    src/pis_flow_ai_prepare.cpp
    src/pis_flow_ai_portable.cpp
    src/pis_flow_ai_fixed16.cpp
    src/pis_flow_ai_ordinary.cpp
    src/pis_flow_ai_temporal_pipeline.cpp
    src/dji_studio_resources.cpp
    src/eis.cpp
    src/eis_rotation.cpp
    src/eis_stabilizer.cpp
    src/eis_global_render.cpp
    src/eis_mesh.cpp
    src/compensated_blend_portable.cpp
    src/seam_blend_portable.cpp
    src/compensation_correct_portable.cpp
    src/edge_light_portable.cpp
    src/edge_mask_portable.cpp
    src/compensation_prepare_portable.cpp
    src/mps_gaussian_portable.cpp
    src/compensation_color_portable.cpp
    src/compensation_histogram_portable.cpp
    src/compensation_histogram.cpp src/compensation_gains.cpp src/edge_compensation.cpp src/compensation_frame.cpp src/compensation_images.cpp src/compensation_postprocess.cpp src/compensation_alpha.cpp src/exposure.cpp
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
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Keep shader coordinate stages explicit; only named std::fma operations fuse.
    set_property(SOURCE src/compensation_prepare_portable.cpp src/edge_light_portable.cpp src/compensation_correct_portable.cpp src/seam_blend_portable.cpp src/compensated_blend_portable.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()


find_package(ZLIB REQUIRED)
target_link_libraries(panostitchkit PUBLIC ZLIB::ZLIB)

if(PANOSTITCHKIT_HAS_GLES_GPU)
    target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_GLES_GPU=1)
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

target_sources(panostitchkit PRIVATE src/mpp_video_decoder.cpp src/mpp_video_encoder.cpp src/rga_video.cpp)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(PANOSTITCHKIT_RGA_INCLUDE_DIR im2d.h PATH_SUFFIXES rga)
    find_path(PANOSTITCHKIT_MNN_INCLUDE_DIR MNN/Interpreter.hpp)
    find_library(PANOSTITCHKIT_MNN_LIBRARY NAMES MNN)
    find_path(PANOSTITCHKIT_RKNN_INCLUDE_DIR rknn_api.h)
    find_library(PANOSTITCHKIT_RKNN_LIBRARY NAMES rknnrt)
    if(PANOSTITCHKIT_RKNN_INCLUDE_DIR AND PANOSTITCHKIT_RKNN_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_RKNN=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_RKNN_INCLUDE_DIR}")
        target_link_libraries(panostitchkit PRIVATE "${PANOSTITCHKIT_RKNN_LIBRARY}")
    endif()
    if(PANOSTITCHKIT_MNN_INCLUDE_DIR AND PANOSTITCHKIT_MNN_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_MNN=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_MNN_INCLUDE_DIR}")
        target_link_libraries(panostitchkit PRIVATE "${PANOSTITCHKIT_MNN_LIBRARY}")
    endif()
    find_library(PANOSTITCHKIT_RGA_LIBRARY NAMES rga librga.so.2)
    if(PANOSTITCHKIT_RGA_INCLUDE_DIR AND PANOSTITCHKIT_RGA_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_RGA=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_RGA_INCLUDE_DIR}")
        target_link_libraries(panostitchkit PRIVATE "${PANOSTITCHKIT_RGA_LIBRARY}")
    endif()
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(PANOSTITCHKIT_MPP_INCLUDE_DIR rk_mpi.h PATH_SUFFIXES rockchip)
    find_library(PANOSTITCHKIT_MPP_LIBRARY NAMES rockchip_mpp librockchip_mpp.so.1)
    if(PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_MPP=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}")
        target_link_libraries(panostitchkit PRIVATE "${PANOSTITCHKIT_MPP_LIBRARY}")
    endif()
endif()

if(APPLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(PSK_GLOBAL_AIR_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation_metallib.hpp")
    add_custom_command(OUTPUT "${PSK_GLOBAL_AIR_HEADER}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_global_rotation_air.py"
            "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation.metallib" --header "${PSK_GLOBAL_AIR_HEADER}"
        DEPENDS tools/build_global_rotation_air.py src/metal/global_rotation_vertex.air.ll src/metal/global_rotation_fragment.air.ll
        VERBATIM)
    target_sources(panostitchkit PRIVATE src/global_rotation_library.mm "${PSK_GLOBAL_AIR_HEADER}")
    target_include_directories(panostitchkit PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    find_library(PANOSTITCHKIT_MPS_FRAMEWORK MetalPerformanceShaders)
    find_library(PANOSTITCHKIT_COREML_FRAMEWORK CoreML)
    find_library(PANOSTITCHKIT_COREFOUNDATION_FRAMEWORK CoreFoundation)
    find_library(PANOSTITCHKIT_COREMEDIA_FRAMEWORK CoreMedia)
    find_library(PANOSTITCHKIT_COREVIDEO_FRAMEWORK CoreVideo)
    find_library(PANOSTITCHKIT_FOUNDATION_FRAMEWORK Foundation)
    find_library(PANOSTITCHKIT_METAL_FRAMEWORK Metal)
    find_library(PANOSTITCHKIT_VIDEOTOOLBOX_FRAMEWORK VideoToolbox)
    if(NOT PANOSTITCHKIT_MPS_FRAMEWORK OR
       NOT PANOSTITCHKIT_COREML_FRAMEWORK OR
       NOT PANOSTITCHKIT_COREFOUNDATION_FRAMEWORK OR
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
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_MPS_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework MetalPerformanceShaders>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_COREML_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework CoreML>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_COREFOUNDATION_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework CoreFoundation>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_COREMEDIA_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework CoreMedia>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_COREVIDEO_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework CoreVideo>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_FOUNDATION_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework Foundation>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_METAL_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework Metal>"
            "$<BUILD_INTERFACE:${PANOSTITCHKIT_VIDEOTOOLBOX_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework VideoToolbox>"
    )
endif()

target_compile_features(panostitchkit PUBLIC cxx_std_17)
target_compile_definitions(panostitchkit PRIVATE
    PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT}"
)
target_include_directories(panostitchkit
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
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
    add_executable(pano_probe_global_rotation tools/probe_global_rotation.cpp)
    target_link_libraries(pano_probe_global_rotation PRIVATE PanoStitchKit::panostitchkit)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET PkgConfig::PANOSTITCHKIT_FFMPEG)
        find_path(PANOSTITCHKIT_MPP_INCLUDE_DIR rk_mpi.h PATH_SUFFIXES rockchip)
        find_library(PANOSTITCHKIT_MPP_LIBRARY NAMES rockchip_mpp librockchip_mpp.so.1)
        if(PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY)
            add_executable(pano_mpp_encode_header_probe tools/pano_mpp_encode_header_probe.cpp)
            target_include_directories(pano_mpp_encode_header_probe PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}")
            target_link_libraries(pano_mpp_encode_header_probe PRIVATE "${PANOSTITCHKIT_MPP_LIBRARY}")
            add_executable(pano_mpp_encode_frame_probe tools/pano_mpp_encode_frame_probe.cpp)
            target_include_directories(pano_mpp_encode_frame_probe PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}")
            target_link_libraries(pano_mpp_encode_frame_probe PRIVATE "${PANOSTITCHKIT_MPP_LIBRARY}")
            add_executable(pano_mpp_decode_probe tools/pano_mpp_decode_probe.cpp)
            target_include_directories(pano_mpp_decode_probe PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}")
            target_link_libraries(pano_mpp_decode_probe PRIVATE "${PANOSTITCHKIT_MPP_LIBRARY}" PkgConfig::PANOSTITCHKIT_FFMPEG)
        endif()
    endif()
    add_executable(pano_verify_first_conv tools/nn/verify_first_conv_cpp.cpp)
    target_link_libraries(pano_verify_first_conv PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_verify_ordinary_cpp tools/nn/verify_ordinary_cpp.cpp)
    target_link_libraries(pano_verify_ordinary_cpp PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_ai_resample_probe tools/pano_ai_resample_probe.cpp)
    target_link_libraries(pano_ai_resample_probe PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_ai_box_probe tools/pano_ai_box_probe.cpp)
    target_link_libraries(pano_ai_box_probe PRIVATE PanoStitchKit::panostitchkit)
    if(APPLE)
        add_executable(pano_research_metal_reciprocal tools/research_metal_reciprocal.mm)
        target_link_libraries(pano_research_metal_reciprocal PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_metal_division tools/research_metal_division.mm)
        target_link_libraries(pano_research_metal_division PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_metal_trigonometry tools/research_metal_trigonometry.mm)
        target_link_libraries(pano_research_metal_trigonometry PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_global_rotation_coordinates tools/research_global_rotation_coordinates.mm)
        target_link_libraries(pano_research_global_rotation_coordinates PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_ai_threshold_steps tools/research_ai_threshold_steps.mm)
        target_link_libraries(pano_research_ai_threshold_steps PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_metal_sampler_cancellation tools/research_metal_sampler_cancellation.mm)
        target_link_libraries(pano_research_metal_sampler_cancellation PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_verify_warp_source_sampling tools/verify_warp_source_sampling.cpp)
        target_link_libraries(pano_verify_warp_source_sampling PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_verify_warp_source_sampling PRIVATE -ffp-contract=off)
        add_executable(pano_verify_warp_source_coordinates tools/verify_warp_source_coordinates.cpp)
        target_link_libraries(pano_verify_warp_source_coordinates PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_verify_warp_source_coordinates PRIVATE -ffp-contract=off)
        add_executable(pano_research_ai_warp_coordinates tools/research_ai_warp_coordinates.mm)
        target_link_libraries(pano_research_ai_warp_coordinates PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_ai_warp_samples tools/research_ai_warp_samples.mm)
        target_link_libraries(pano_research_ai_warp_samples PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_research_metal_raster_uv tools/research_metal_raster_uv.mm)
        target_link_libraries(pano_research_metal_raster_uv PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_capture_ai_threshold tools/capture_ai_threshold.mm)
        target_link_libraries(pano_capture_ai_threshold PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_capture_ai_box tools/capture_ai_box.mm)
        target_link_libraries(pano_capture_ai_box PRIVATE PanoStitchKit::panostitchkit)
    endif()
    add_executable(pano_osv_mpp_decode tools/pano_osv_mpp_decode.cpp)
    target_link_libraries(pano_osv_mpp_decode PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_stitch_basic_stream tools/pano_stitch_basic_stream.cpp)
    target_link_libraries(pano_stitch_basic_stream PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_stitch_linux tools/pano_stitch_linux.cpp)
    target_link_libraries(pano_stitch_linux PRIVATE PanoStitchKit::panostitchkit)
    if(NOT APPLE)
        add_executable(pano_benchmark_ai_finish tools/benchmark_ai_finish_cpu.cpp)
        target_link_libraries(pano_benchmark_ai_finish PRIVATE PanoStitchKit::panostitchkit)
        # Manual lifecycle regression needs caller-provided OSV/model resources
        # and Rockchip MPP/GLES hardware; it is not a fixture-free CTest.
        add_executable(pano_test_dma_lookahead tools/test_dma_lookahead.cpp)
        target_link_libraries(pano_test_dma_lookahead PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_test_gles_native_preparation tools/test_gles_native_preparation.cpp)
        target_link_libraries(pano_test_gles_native_preparation PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_test_gles_packed_preparation tools/test_gles_packed_preparation.cpp)
        target_link_libraries(pano_test_gles_packed_preparation PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_test_gles_resident_overlap tools/test_gles_resident_overlap.cpp)
        target_link_libraries(pano_test_gles_resident_overlap PRIVATE PanoStitchKit::panostitchkit)
        # Generated images only; manually run on GLES + DMA-heap hardware.
        add_executable(pano_test_gles_resident_images tools/test_gles_resident_images.cpp)
        target_link_libraries(pano_test_gles_resident_images PRIVATE PanoStitchKit::panostitchkit)
        # Optional generated-input port probe; SDK itself loads GLES dynamically.
        find_path(PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR EGL/egl.h)
        find_path(PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR GLES3/gl31.h)
        find_path(PANOSTITCHKIT_PROBE_DRM_INCLUDE_DIR drm_fourcc.h PATH_SUFFIXES libdrm)
        find_library(PANOSTITCHKIT_PROBE_EGL_LIBRARY EGL)
        find_library(PANOSTITCHKIT_PROBE_GLES_LIBRARY GLESv2)
        if(PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR AND PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR
           AND PANOSTITCHKIT_PROBE_EGL_LIBRARY AND PANOSTITCHKIT_PROBE_GLES_LIBRARY)
            add_executable(pano_probe_gles_edge_statistics EXCLUDE_FROM_ALL tools/probe_gles_edge_statistics.cpp)
            target_include_directories(pano_probe_gles_edge_statistics PRIVATE
                "${PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR}" "${PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR}")
            target_link_libraries(pano_probe_gles_edge_statistics PRIVATE PanoStitchKit::panostitchkit
                "${PANOSTITCHKIT_PROBE_EGL_LIBRARY}" "${PANOSTITCHKIT_PROBE_GLES_LIBRARY}")
            add_executable(pano_probe_gles_ordinary_statistics EXCLUDE_FROM_ALL tools/probe_gles_ordinary_statistics.cpp)
            target_include_directories(pano_probe_gles_ordinary_statistics PRIVATE
                "${PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR}" "${PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR}")
            target_link_libraries(pano_probe_gles_ordinary_statistics PRIVATE PanoStitchKit::panostitchkit
                "${PANOSTITCHKIT_PROBE_EGL_LIBRARY}" "${PANOSTITCHKIT_PROBE_GLES_LIBRARY}")
        endif()
        if((PANOSTITCHKIT_RGA_INCLUDE_DIR AND PANOSTITCHKIT_RGA_LIBRARY)
           OR (PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY))
            if(PANOSTITCHKIT_RGA_INCLUDE_DIR AND PANOSTITCHKIT_RGA_LIBRARY)
                # Generated images; manually compare FD submission and imported buffers.
                add_executable(pano_benchmark_rga_buffers tools/benchmark_rga_buffers.cpp)
                target_include_directories(pano_benchmark_rga_buffers PRIVATE "${PANOSTITCHKIT_RGA_INCLUDE_DIR}")
                target_link_libraries(pano_benchmark_rga_buffers PRIVATE PanoStitchKit::panostitchkit "${PANOSTITCHKIT_RGA_LIBRARY}")
                if(PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY)
                    # Generated color bars; manually validate encoded colors and DMA reuse.
                    add_executable(pano_test_mpp_rgba EXCLUDE_FROM_ALL tools/test_mpp_rgba.cpp)
                    target_link_libraries(pano_test_mpp_rgba PRIVATE PanoStitchKit::panostitchkit)
                endif()
            endif()
            if(PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR AND PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR
               AND PANOSTITCHKIT_PROBE_DRM_INCLUDE_DIR AND PANOSTITCHKIT_PROBE_EGL_LIBRARY
               AND PANOSTITCHKIT_PROBE_GLES_LIBRARY)
                if(PANOSTITCHKIT_RGA_INCLUDE_DIR AND PANOSTITCHKIT_RGA_LIBRARY)
                    add_executable(pano_test_gles_nv12_planes EXCLUDE_FROM_ALL tools/test_gles_nv12_planes.cpp)
                    target_include_directories(pano_test_gles_nv12_planes PRIVATE
                        "${PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR}" "${PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR}"
                        "${PANOSTITCHKIT_PROBE_DRM_INCLUDE_DIR}")
                    target_link_libraries(pano_test_gles_nv12_planes PRIVATE PanoStitchKit::panostitchkit
                        "${PANOSTITCHKIT_PROBE_EGL_LIBRARY}" "${PANOSTITCHKIT_PROBE_GLES_LIBRARY}")
                endif()
                if(PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY)
                    add_executable(pano_probe_mpp_afbc EXCLUDE_FROM_ALL tools/probe_mpp_afbc.cpp)
                    target_include_directories(pano_probe_mpp_afbc PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}"
                        "${PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR}" "${PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR}"
                        "${PANOSTITCHKIT_PROBE_DRM_INCLUDE_DIR}")
                    target_link_libraries(pano_probe_mpp_afbc PRIVATE PanoStitchKit::panostitchkit
                        "${PANOSTITCHKIT_MPP_LIBRARY}" "${PANOSTITCHKIT_PROBE_EGL_LIBRARY}" "${PANOSTITCHKIT_PROBE_GLES_LIBRARY}")
                endif()
            endif()
        endif()
        if(PANOSTITCHKIT_RKNN_INCLUDE_DIR AND PANOSTITCHKIT_RKNN_LIBRARY)
            if(PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR AND PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR
               AND PANOSTITCHKIT_PROBE_DRM_INCLUDE_DIR AND PANOSTITCHKIT_PROBE_EGL_LIBRARY
               AND PANOSTITCHKIT_PROBE_GLES_LIBRARY)
                add_executable(pano_probe_rknn_gles_input EXCLUDE_FROM_ALL tools/nn/probe_rknn_gles_input.cpp)
                target_include_directories(pano_probe_rknn_gles_input PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
                    "${PANOSTITCHKIT_RKNN_INCLUDE_DIR}" "${PANOSTITCHKIT_PROBE_EGL_INCLUDE_DIR}"
                    "${PANOSTITCHKIT_PROBE_GLES_INCLUDE_DIR}" "${PANOSTITCHKIT_PROBE_DRM_INCLUDE_DIR}")
                target_link_libraries(pano_probe_rknn_gles_input PRIVATE PanoStitchKit::panostitchkit
                    "${PANOSTITCHKIT_RKNN_LIBRARY}" "${PANOSTITCHKIT_PROBE_EGL_LIBRARY}" "${PANOSTITCHKIT_PROBE_GLES_LIBRARY}")
            endif()
            add_executable(pano_probe_rknn_input tools/nn/rknn_probe_input.cpp)
            add_executable(pano_test_rknn_native_input tools/nn/test_rknn_native_input.cpp)
            foreach(target pano_probe_rknn_input pano_test_rknn_native_input)
                target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${PANOSTITCHKIT_RKNN_INCLUDE_DIR}")
                target_link_libraries(${target} PRIVATE PanoStitchKit::panostitchkit "${PANOSTITCHKIT_RKNN_LIBRARY}")
            endforeach()
        endif()
    endif()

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
                PRIVATE PanoStitchKit::panostitchkit PkgConfig::PANOSTITCHKIT_FFMPEG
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
            if(PANOSTITCHKIT_BUILD_TESTS)
                add_executable(panostitchkit_osv_cli_tests tests/test_osv_main10_cli.mm)
                set_target_properties(panostitchkit_osv_cli_tests PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
                target_link_libraries(panostitchkit_osv_cli_tests PRIVATE PanoStitchKit::panostitchkit)
                add_test(NAME panostitchkit_osv_cli_tests COMMAND panostitchkit_osv_cli_tests)
            endif()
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
                    "$<BUILD_INTERFACE:${PANOSTITCHKIT_METAL_FRAMEWORK}>"
            "$<INSTALL_INTERFACE:-framework Metal>"
            )
        endif()
    endif()
endif()

if(PANOSTITCHKIT_BUILD_TESTS)
    if(APPLE)
        add_executable(panostitchkit_compensation_images_tests tests/test_compensation_images.cpp)
        target_link_libraries(panostitchkit_compensation_images_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_compensation_images_tests COMMAND panostitchkit_compensation_images_tests)
    endif()
    add_executable(panostitchkit_edge_compensation_tests tests/test_edge_compensation.cpp)
    target_link_libraries(panostitchkit_edge_compensation_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_edge_compensation_tests COMMAND panostitchkit_edge_compensation_tests)

    add_executable(panostitchkit_edge_frame_input_portable_tests tests/test_edge_frame_input_portable.cpp)
    target_link_libraries(panostitchkit_edge_frame_input_portable_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_edge_frame_input_portable_tests COMMAND panostitchkit_edge_frame_input_portable_tests)
    add_executable(panostitchkit_compensation_frame_tests tests/test_compensation_frame.cpp)
    target_link_libraries(panostitchkit_compensation_frame_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_compensation_frame_tests COMMAND panostitchkit_compensation_frame_tests)
    add_executable(panostitchkit_compensation_postprocess_tests tests/test_compensation_postprocess.cpp)
    target_link_libraries(panostitchkit_compensation_postprocess_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_compensation_postprocess_tests COMMAND panostitchkit_compensation_postprocess_tests)
    add_executable(panostitchkit_compensation_gains_tests tests/test_compensation_gains.cpp)
    target_link_libraries(panostitchkit_compensation_gains_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_compensation_gains_tests COMMAND panostitchkit_compensation_gains_tests)
    add_executable(panostitchkit_compensation_curve_tests tests/test_compensation_curve.cpp)
    target_link_libraries(panostitchkit_compensation_curve_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_compensation_curve_tests COMMAND panostitchkit_compensation_curve_tests)
    add_executable(panostitchkit_compensation_alpha_tests tests/test_compensation_alpha.cpp)
    target_link_libraries(panostitchkit_compensation_alpha_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_compensation_alpha_tests COMMAND panostitchkit_compensation_alpha_tests)
    add_executable(panostitchkit_dynamic_seam_1211_tests tests/test_dynamic_seam_1211.cpp)
    target_link_libraries(panostitchkit_dynamic_seam_1211_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_dynamic_seam_1211_tests COMMAND panostitchkit_dynamic_seam_1211_tests)
    enable_testing()
    add_executable(panostitchkit_tests tests/test_main.cpp)
    target_link_libraries(panostitchkit_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_tests COMMAND panostitchkit_tests)

    add_executable(panostitchkit_ai_layout_tests tests/test_pis_flow_ai_layout.cpp)
    target_link_libraries(panostitchkit_ai_layout_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_ai_layout_tests COMMAND panostitchkit_ai_layout_tests)

    add_executable(panostitchkit_high_precision_temporal_tests tests/test_high_precision_temporal.cpp)
    target_link_libraries(panostitchkit_high_precision_temporal_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_high_precision_temporal_tests COMMAND panostitchkit_high_precision_temporal_tests)

    add_executable(panostitchkit_high_precision_tensor_tests tests/test_high_precision_tensor.cpp)
    target_link_libraries(panostitchkit_high_precision_tensor_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_high_precision_tensor_tests COMMAND panostitchkit_high_precision_tensor_tests)

    add_executable(panostitchkit_serial_worker_tests tests/test_serial_worker.cpp)
    target_link_libraries(panostitchkit_serial_worker_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_serial_worker_tests COMMAND panostitchkit_serial_worker_tests)
    add_executable(panostitchkit_cpu_affinity_tests tests/test_high_capacity_cpu_scope.cpp)
    target_include_directories(panostitchkit_cpu_affinity_tests PRIVATE src)
    target_compile_features(panostitchkit_cpu_affinity_tests PRIVATE cxx_std_17)
    add_test(NAME panostitchkit_cpu_affinity_tests COMMAND panostitchkit_cpu_affinity_tests)
    set_tests_properties(panostitchkit_cpu_affinity_tests PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 10)
    add_executable(panostitchkit_dma_buf_identity_tests tests/test_dma_buf_identity.cpp)
    target_include_directories(panostitchkit_dma_buf_identity_tests PRIVATE include)
    target_compile_features(panostitchkit_dma_buf_identity_tests PRIVATE cxx_std_17)
    add_test(NAME panostitchkit_dma_buf_identity_tests COMMAND panostitchkit_dma_buf_identity_tests)
    add_executable(panostitchkit_bounded_channel_tests tests/test_bounded_channel.cpp)
    target_link_libraries(panostitchkit_bounded_channel_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_bounded_channel_tests COMMAND panostitchkit_bounded_channel_tests)
    set_tests_properties(panostitchkit_bounded_channel_tests PROPERTIES TIMEOUT 15)
    find_package(Threads REQUIRED)
    add_executable(panostitchkit_row_worker_pool_tests tests/test_row_worker_pool.cpp)
    target_include_directories(panostitchkit_row_worker_pool_tests PRIVATE src)
    target_compile_features(panostitchkit_row_worker_pool_tests PRIVATE cxx_std_17)
    target_link_libraries(panostitchkit_row_worker_pool_tests PRIVATE Threads::Threads)
    add_test(NAME panostitchkit_row_worker_pool_tests COMMAND panostitchkit_row_worker_pool_tests)
    set_tests_properties(panostitchkit_row_worker_pool_tests PROPERTIES TIMEOUT 30)
    add_executable(panostitchkit_ordinary_buffer_plan_tests tests/test_ordinary_buffer_plan.cpp)
    target_link_libraries(panostitchkit_ordinary_buffer_plan_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_ordinary_buffer_plan_tests COMMAND panostitchkit_ordinary_buffer_plan_tests)
    add_executable(panostitchkit_nn_fixed16_tests tests/test_nn_fixed16.cpp)
    target_link_libraries(panostitchkit_nn_fixed16_tests PRIVATE PanoStitchKit::panostitchkit)
    target_compile_features(panostitchkit_nn_fixed16_tests PRIVATE cxx_std_17)
    add_test(NAME panostitchkit_nn_fixed16_tests COMMAND panostitchkit_nn_fixed16_tests)
    add_executable(panostitchkit_ordinary_portable_tests tests/test_ordinary_portable_model.cpp)
    # Exercise the non-Apple public implementation on the reference host too.
    if(APPLE)
        target_sources(panostitchkit_ordinary_portable_tests PRIVATE src/pis_flow_ai_coreml_portable.cpp)
    endif()
    target_link_libraries(panostitchkit_ordinary_portable_tests PRIVATE PanoStitchKit::panostitchkit)
    target_compile_definitions(panostitchkit_ordinary_portable_tests PRIVATE
        PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
    add_test(NAME panostitchkit_ordinary_portable_tests COMMAND panostitchkit_ordinary_portable_tests)
    if(APPLE)
        add_executable(pano_ai_threshold_native_probe tools/pano_ai_threshold_probe.cpp)
        target_link_libraries(pano_ai_threshold_native_probe PRIVATE PanoStitchKit::panostitchkit)
    endif()
    add_executable(pano_probe_ai_warp_flow_sampling tools/probe_ai_warp_flow_sampling.cpp)
    target_link_libraries(pano_probe_ai_warp_flow_sampling PRIVATE PanoStitchKit::panostitchkit)
    # Native-derived reference fixtures remain on the local Metal comparison host.
    if(APPLE)
        add_executable(pano_verify_compensated_blend_frames tools/verify_compensated_blend_frames.cpp)
        target_link_libraries(pano_verify_compensated_blend_frames PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_verify_compensated_blend_frames PRIVATE -ffp-contract=off)
        add_executable(pano_verify_compensated_blend_portable tools/verify_compensated_blend_portable.cpp)
        target_link_libraries(pano_verify_compensated_blend_portable PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_verify_compensated_blend_portable PRIVATE -ffp-contract=off)
        add_executable(pano_verify_seam_blend_portable tools/verify_seam_blend_portable.cpp)
        target_link_libraries(pano_verify_seam_blend_portable PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_verify_seam_blend_portable PRIVATE -ffp-contract=off)
        add_executable(pano_verify_compensation_correct_portable tools/verify_compensation_correct_portable.cpp)
        target_link_libraries(pano_verify_compensation_correct_portable PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_verify_compensation_correct_portable PRIVATE -ffp-contract=off)
        add_executable(pano_probe_compensation_correct_portable tools/probe_compensation_correct_portable.cpp tools/compensation_correct_float_reference.mm)
        target_link_libraries(pano_probe_compensation_correct_portable PRIVATE PanoStitchKit::panostitchkit)
        target_compile_options(pano_probe_compensation_correct_portable PRIVATE -ffp-contract=off)
        add_executable(pano_verify_edge_light_portable tools/verify_edge_light_portable.cpp)
        target_link_libraries(pano_verify_edge_light_portable PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_verify_edge_mask_portable tools/verify_edge_mask_portable.cpp)
        target_link_libraries(pano_verify_edge_mask_portable PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_verify_compensation_prepare_portable tools/verify_compensation_prepare_portable.cpp)
        target_link_libraries(pano_verify_compensation_prepare_portable PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_verify_mps_gaussian_images tools/verify_mps_gaussian_images.mm)
        target_link_libraries(pano_verify_mps_gaussian_images PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_verify_compensation_color_portable tools/verify_compensation_color_portable.cpp)
        target_link_libraries(pano_verify_compensation_color_portable PRIVATE PanoStitchKit::panostitchkit)
        add_executable(pano_verify_compensation_histogram_portable tools/verify_compensation_histogram_portable.cpp)
        target_link_libraries(pano_verify_compensation_histogram_portable PRIVATE PanoStitchKit::panostitchkit)
    endif()
    add_executable(pano_probe_compensated_blend_portable tools/probe_compensated_blend_portable.cpp)
    target_link_libraries(pano_probe_compensated_blend_portable PRIVATE PanoStitchKit::panostitchkit)
    target_compile_options(pano_probe_compensated_blend_portable PRIVATE -ffp-contract=off)
    add_executable(pano_probe_seam_blend_portable tools/probe_seam_blend_portable.cpp)
    target_link_libraries(pano_probe_seam_blend_portable PRIVATE PanoStitchKit::panostitchkit)
    target_compile_options(pano_probe_seam_blend_portable PRIVATE -ffp-contract=off)
    add_executable(pano_probe_compensation_correct_images tools/probe_compensation_correct_images.cpp)
    target_link_libraries(pano_probe_compensation_correct_images PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_probe_edge_light_portable tools/probe_edge_light_portable.cpp)
    target_link_libraries(pano_probe_edge_light_portable PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_probe_edge_mask_portable tools/probe_edge_mask_portable.cpp)
    target_link_libraries(pano_probe_edge_mask_portable PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_probe_compensation_prepare_portable tools/probe_compensation_prepare_portable.cpp)
    target_link_libraries(pano_probe_compensation_prepare_portable PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_probe_mps_gaussian_images tools/probe_mps_gaussian_images.cpp)
    target_link_libraries(pano_probe_mps_gaussian_images PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_probe_compensation_histogram_portable tools/probe_compensation_histogram_portable.cpp)
    target_link_libraries(pano_probe_compensation_histogram_portable PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_verify_metal_float_sampler tools/verify_metal_float_sampler.cpp)
    target_link_libraries(pano_verify_metal_float_sampler PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_mpp_encode_sdk_probe tools/pano_mpp_encode_sdk_probe.cpp)
    target_link_libraries(pano_mpp_encode_sdk_probe PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_mpp_encode_nv12 tools/pano_mpp_encode_nv12.cpp)
    target_link_libraries(pano_mpp_encode_nv12 PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_osv_mpp_bgra_stream tools/pano_osv_mpp_bgra_stream.cpp)
    target_link_libraries(pano_osv_mpp_bgra_stream PRIVATE PanoStitchKit::panostitchkit)
    if(UNIX AND NOT APPLE AND PANOSTITCHKIT_ENABLE_GLES_GPU)
        find_path(PANOSTITCHKIT_GLES_TEST_INCLUDE GLES3/gl31.h)
        find_path(PANOSTITCHKIT_EGL_TEST_INCLUDE EGL/egl.h)
        find_library(PANOSTITCHKIT_GLES_TEST_LIBRARY GLESv2)
        find_library(PANOSTITCHKIT_EGL_TEST_LIBRARY EGL)
        if(PANOSTITCHKIT_GLES_TEST_INCLUDE AND PANOSTITCHKIT_EGL_TEST_INCLUDE
           AND PANOSTITCHKIT_GLES_TEST_LIBRARY AND PANOSTITCHKIT_EGL_TEST_LIBRARY)
            add_executable(pano_verify_gles_nn_worker tools/verify_gles_nn_worker.cpp)
            target_include_directories(pano_verify_gles_nn_worker PRIVATE ${PANOSTITCHKIT_EGL_TEST_INCLUDE} ${PANOSTITCHKIT_GLES_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_worker PRIVATE PanoStitchKit::panostitchkit ${CMAKE_DL_LIBS})
            add_executable(pano_verify_gles_nn_estimator tools/verify_gles_nn_estimator.cpp)
            target_link_libraries(pano_verify_gles_nn_estimator PRIVATE PanoStitchKit::panostitchkit)
            # Isolated public-interface candidate: never changes the SDK library's arithmetic.
            add_executable(pano_verify_gles_nn_estimator_binary32
                tools/verify_gles_nn_estimator.cpp src/pis_flow_ai_coreml_portable.cpp
                src/pis_flow_ai_estimator.cpp)
            target_compile_definitions(pano_verify_gles_nn_estimator_binary32 PRIVATE
                PANOSTITCHKIT_HAS_GLES_GPU=1 PANOSTITCHKIT_DIAGNOSTIC_NN_BINARY32=1
                PANOSTITCHKIT_DIAGNOSTIC_ESTIMATOR_TRACE=1)
            target_include_directories(pano_verify_gles_nn_estimator_binary32 PRIVATE
                ${PANOSTITCHKIT_EGL_TEST_INCLUDE} ${PANOSTITCHKIT_GLES_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_estimator_binary32 PRIVATE
                PanoStitchKit::panostitchkit ${CMAKE_DL_LIBS})
            add_executable(pano_verify_gles_nn_coexist tools/verify_gles_nn_coexist.cpp)
            target_include_directories(pano_verify_gles_nn_coexist PRIVATE ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_coexist PRIVATE PanoStitchKit::panostitchkit)
            add_executable(pano_verify_gles_nn_golden tools/verify_gles_nn_golden.cpp)
            target_include_directories(pano_verify_gles_nn_golden PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_golden PRIVATE PanoStitchKit::panostitchkit ${CMAKE_DL_LIBS})
            add_executable(pano_verify_gles_nn_model tools/verify_gles_nn_model.cpp)
            target_include_directories(pano_verify_gles_nn_model PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_model PRIVATE PanoStitchKit::panostitchkit ${CMAKE_DL_LIBS})
            add_executable(pano_verify_gles_nn_graph tools/verify_gles_nn_graph.cpp)
            target_include_directories(pano_verify_gles_nn_graph PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_graph PRIVATE PanoStitchKit::panostitchkit ${CMAKE_DL_LIBS})
            add_executable(pano_verify_gles_nn_upsample tools/verify_gles_nn_upsample.cpp)
            target_include_directories(pano_verify_gles_nn_upsample PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_upsample PRIVATE PanoStitchKit::panostitchkit
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
            add_executable(pano_verify_gles_nn_elementwise tools/verify_gles_nn_elementwise.cpp)
            target_include_directories(pano_verify_gles_nn_elementwise PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_elementwise PRIVATE PanoStitchKit::panostitchkit
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
            add_executable(pano_verify_gles_nn_chain tools/verify_gles_nn_chain.cpp)
            target_include_directories(pano_verify_gles_nn_chain PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_chain PRIVATE PanoStitchKit::panostitchkit
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
            add_executable(pano_verify_gles_nn_conv tools/verify_gles_nn_conv.cpp)
            target_include_directories(pano_verify_gles_nn_conv PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_conv PRIVATE PanoStitchKit::panostitchkit
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
            add_executable(pano_verify_gles_nn_fixed16 tools/verify_gles_nn_fixed16.cpp)
            add_executable(pano_verify_gles_nn_product_exhaustive tools/verify_gles_nn_product_exhaustive.cpp)
            target_compile_features(pano_verify_gles_nn_product_exhaustive PRIVATE cxx_std_17)
            target_include_directories(pano_verify_gles_nn_product_exhaustive PRIVATE include
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_product_exhaustive PRIVATE ${CMAKE_DL_LIBS})
            add_executable(pano_research_gles_global_coordinates tools/research_gles_global_coordinates.cpp)
            target_include_directories(pano_research_gles_global_coordinates PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_research_gles_global_coordinates PRIVATE PanoStitchKit::panostitchkit
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
            target_compile_features(pano_verify_gles_nn_fixed16 PRIVATE cxx_std_17)
            target_include_directories(pano_verify_gles_nn_fixed16 PRIVATE include
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_nn_fixed16 PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
            add_executable(pano_verify_gles_float_sampler tools/verify_gles_float_sampler.cpp)
            target_compile_features(pano_verify_gles_float_sampler PRIVATE cxx_std_17)
            target_include_directories(pano_verify_gles_float_sampler PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_INCLUDE} ${PANOSTITCHKIT_EGL_TEST_INCLUDE})
            target_link_libraries(pano_verify_gles_float_sampler PRIVATE
                ${PANOSTITCHKIT_GLES_TEST_LIBRARY} ${PANOSTITCHKIT_EGL_TEST_LIBRARY})
        endif()
    endif()
    add_executable(pano_ai_warp_probe tools/pano_ai_warp_probe.cpp)
    target_link_libraries(pano_ai_warp_probe PRIVATE PanoStitchKit::panostitchkit)
    add_executable(pano_verify_metal_reciprocal tools/verify_metal_reciprocal.cpp)
    target_link_libraries(pano_verify_metal_reciprocal PRIVATE PanoStitchKit::panostitchkit)
    add_executable(panostitchkit_ai_threshold_portable_tests tools/pano_ai_threshold_probe.cpp)
    if(APPLE)
        target_sources(panostitchkit_ai_threshold_portable_tests PRIVATE src/pis_flow_ai_threshold_portable.cpp)
    endif()
    target_link_libraries(panostitchkit_ai_threshold_portable_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_ai_threshold_portable_tests COMMAND panostitchkit_ai_threshold_portable_tests)
    add_executable(pano_ai_threshold_candidate_probe tools/pano_ai_threshold_probe.cpp tools/ai_threshold_candidate.cpp)
    target_link_libraries(pano_ai_threshold_candidate_probe PRIVATE PanoStitchKit::panostitchkit)
    add_executable(panostitchkit_ai_temporal_portable_tests tests/test_ai_temporal_portable.cpp)
    if(APPLE)
        target_sources(panostitchkit_ai_temporal_portable_tests PRIVATE src/pis_flow_ai_temporal_portable.cpp)
    endif()
    target_link_libraries(panostitchkit_ai_temporal_portable_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_ai_temporal_portable_tests COMMAND panostitchkit_ai_temporal_portable_tests)
    if(NOT APPLE AND PANOSTITCHKIT_HAS_GLES_GPU)
        add_test(NAME panostitchkit_ai_box_gles_tests COMMAND panostitchkit_ai_temporal_portable_tests --gles)
        add_executable(panostitchkit_ai_resample_tests tests/test_pis_flow_ai_resample.cpp)
        target_link_libraries(panostitchkit_ai_resample_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_ai_resample_tests COMMAND panostitchkit_ai_resample_tests)
    endif()
    add_executable(panostitchkit_mpp_p010_tests tests/test_mpp_p010.cpp)
    target_compile_features(panostitchkit_mpp_p010_tests PRIVATE cxx_std_17)
    add_test(NAME panostitchkit_mpp_p010_tests COMMAND panostitchkit_mpp_p010_tests)
    find_package(Threads REQUIRED)
    add_executable(panostitchkit_mpp_p010_pool_tests tests/test_mpp_p010_pool.cpp)
    target_compile_features(panostitchkit_mpp_p010_pool_tests PRIVATE cxx_std_17)
    target_include_directories(panostitchkit_mpp_p010_pool_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(panostitchkit_mpp_p010_pool_tests PRIVATE Threads::Threads)
    add_test(NAME panostitchkit_mpp_p010_pool_tests COMMAND panostitchkit_mpp_p010_pool_tests)
    add_executable(panostitchkit_gpu_p010_tests tests/test_gpu_p010.cpp)
    target_link_libraries(panostitchkit_gpu_p010_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_gpu_p010_tests COMMAND panostitchkit_gpu_p010_tests)
    set_tests_properties(panostitchkit_gpu_p010_tests PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(panostitchkit_model_resource_tests tests/test_dji_model_resource.cpp)
    target_link_libraries(panostitchkit_model_resource_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_model_resource_tests COMMAND panostitchkit_model_resource_tests)
    add_executable(panostitchkit_ai_portable_tests tests/test_pis_flow_ai_portable.cpp)
    target_link_libraries(panostitchkit_ai_portable_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_ai_portable_tests COMMAND panostitchkit_ai_portable_tests)
    if(APPLE)
        add_executable(panostitchkit_ai_warp_tests tests/test_pis_flow_ai_warp.cpp)
        target_link_libraries(panostitchkit_ai_warp_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_ai_warp_tests COMMAND panostitchkit_ai_warp_tests)
        add_executable(panostitchkit_ai_pipeline_tests tests/test_pis_flow_ai_pipeline.cpp)
        target_link_libraries(panostitchkit_ai_pipeline_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_ai_pipeline_tests COMMAND panostitchkit_ai_pipeline_tests)
        add_executable(panostitchkit_ai_resample_tests tests/test_pis_flow_ai_resample.cpp)
        target_link_libraries(panostitchkit_ai_resample_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_ai_resample_tests COMMAND panostitchkit_ai_resample_tests)
        add_executable(panostitchkit_ai_temporal_tests tests/test_pis_flow_ai_temporal.cpp)
        target_link_libraries(panostitchkit_ai_temporal_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_ai_temporal_tests COMMAND panostitchkit_ai_temporal_tests)
        add_executable(panostitchkit_ai_estimator_tests tests/test_pis_flow_ai_estimator.cpp)
        target_link_libraries(panostitchkit_ai_estimator_tests PRIVATE PanoStitchKit::panostitchkit)
        target_compile_definitions(panostitchkit_ai_estimator_tests PRIVATE
            PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        add_test(NAME panostitchkit_ai_estimator_tests COMMAND panostitchkit_ai_estimator_tests)
        add_executable(panostitchkit_high_precision_compensation_parameters_tests tests/test_high_precision_compensation_parameters.cpp)
        target_link_libraries(panostitchkit_high_precision_compensation_parameters_tests PRIVATE PanoStitchKit::panostitchkit)
        add_test(NAME panostitchkit_high_precision_compensation_parameters_tests COMMAND panostitchkit_high_precision_compensation_parameters_tests)
        add_executable(panostitchkit_high_precision_pipeline_tests tests/test_high_precision_pipeline.cpp)
        target_link_libraries(panostitchkit_high_precision_pipeline_tests PRIVATE PanoStitchKit::panostitchkit)
        target_compile_definitions(panostitchkit_high_precision_pipeline_tests PRIVATE
            PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        add_test(NAME panostitchkit_high_precision_pipeline_tests COMMAND panostitchkit_high_precision_pipeline_tests)
        add_executable(panostitchkit_high_precision_post_models_tests tests/test_high_precision_post_models.cpp)
        target_link_libraries(panostitchkit_high_precision_post_models_tests PRIVATE PanoStitchKit::panostitchkit)
        target_compile_definitions(panostitchkit_high_precision_post_models_tests PRIVATE
            PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        add_test(NAME panostitchkit_high_precision_post_models_tests COMMAND panostitchkit_high_precision_post_models_tests)
        add_executable(panostitchkit_high_precision_flow_model_tests tests/test_high_precision_flow_model.cpp)
        target_link_libraries(panostitchkit_high_precision_flow_model_tests PRIVATE PanoStitchKit::panostitchkit)
        target_compile_definitions(panostitchkit_high_precision_flow_model_tests PRIVATE
            PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        add_test(NAME panostitchkit_high_precision_flow_model_tests COMMAND panostitchkit_high_precision_flow_model_tests)
        add_executable(panostitchkit_high_precision_backbone_tests tests/test_high_precision_backbone.cpp)
        target_link_libraries(panostitchkit_high_precision_backbone_tests PRIVATE PanoStitchKit::panostitchkit)
        target_compile_definitions(panostitchkit_high_precision_backbone_tests PRIVATE
            PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        add_test(NAME panostitchkit_high_precision_backbone_tests COMMAND panostitchkit_high_precision_backbone_tests)
        add_executable(panostitchkit_coreml_model_tests tests/test_pis_flow_ai_coreml.cpp)
        target_link_libraries(panostitchkit_coreml_model_tests PRIVATE PanoStitchKit::panostitchkit)
        target_compile_definitions(panostitchkit_coreml_model_tests PRIVATE
            PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT="${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}")
        add_test(NAME panostitchkit_coreml_model_tests COMMAND panostitchkit_coreml_model_tests)
    endif()

    add_executable(panostitchkit_eis_rotation_tests tests/test_eis_rotation.cpp)
    target_link_libraries(panostitchkit_eis_rotation_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_eis_rotation_tests COMMAND panostitchkit_eis_rotation_tests)

    add_executable(panostitchkit_eis_half_angle_math_tests tools/verify_eis_half_angle_math.cpp)
    target_compile_features(panostitchkit_eis_half_angle_math_tests PRIVATE cxx_std_17)
    target_include_directories(panostitchkit_eis_half_angle_math_tests PRIVATE src)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(panostitchkit_eis_half_angle_math_tests PRIVATE -fno-builtin -ffp-contract=off)
    endif()
    add_test(NAME panostitchkit_eis_half_angle_math_tests COMMAND panostitchkit_eis_half_angle_math_tests)

    add_executable(panostitchkit_eis_heading_atan2_tests tools/verify_eis_heading_atan2.cpp)
    target_compile_features(panostitchkit_eis_heading_atan2_tests PRIVATE cxx_std_17)
    target_include_directories(panostitchkit_eis_heading_atan2_tests PRIVATE src)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(panostitchkit_eis_heading_atan2_tests PRIVATE -fno-builtin -ffp-contract=off)
    endif()
    add_test(NAME panostitchkit_eis_heading_atan2_tests COMMAND panostitchkit_eis_heading_atan2_tests)

    add_executable(panostitchkit_metal_sin_first_stage_tests tools/verify_metal_sin_first_stage.cpp)
    target_compile_features(panostitchkit_metal_sin_first_stage_tests PRIVATE cxx_std_17)
    target_include_directories(panostitchkit_metal_sin_first_stage_tests PRIVATE src)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(panostitchkit_metal_sin_first_stage_tests PRIVATE -ffp-contract=off)
    endif()
    add_test(NAME panostitchkit_metal_sin_first_stage_tests COMMAND panostitchkit_metal_sin_first_stage_tests)

    add_executable(panostitchkit_eis_stabilizer_tests tests/test_eis_stabilizer.cpp)
    target_link_libraries(panostitchkit_eis_stabilizer_tests PRIVATE PanoStitchKit::panostitchkit)
    add_test(NAME panostitchkit_eis_stabilizer_tests COMMAND panostitchkit_eis_stabilizer_tests)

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
        if(PANOSTITCHKIT_TEST_PRIVATE_HOST_1145)
            add_test(NAME panostitchkit_private_host_1145_tests
                COMMAND panostitchkit_pis_flow_ai_sep_metal_tests --private-host-1145)
            set_tests_properties(panostitchkit_private_host_1145_tests
                PROPERTIES LABELS "research;private-runtime;studio-1.1.45")
        endif()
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
    if(PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
        target_link_libraries(panostitchkit_hevc_mp4_muxer_tests PRIVATE PkgConfig::PANOSTITCHKIT_FFMPEG)
        target_compile_definitions(panostitchkit_hevc_mp4_muxer_tests PRIVATE PANOSTITCHKIT_TEST_FFMPEG_MUX=1)
    endif()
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
if(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)
    add_custom_target(verify-dji-resources-1145
        COMMAND ${CMAKE_COMMAND} -E chdir
            "${PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT}"
            ${PANOSTITCHKIT_SHA256_CHECK} SHA256SUMS
        COMMENT "Verifying DJI Studio 1.1.45 algorithm resources"
        VERBATIM
    )
endif()
if(PANOSTITCHKIT_TEST_PRIVATE_HOST_1145 AND NOT PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)
    message(FATAL_ERROR "Private 1.1.45 tests require an explicit external PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT")
endif()
add_custom_target(verify-dji-resources
    COMMAND ${CMAKE_COMMAND} -E chdir
        "${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}"
        ${PANOSTITCHKIT_SHA256_CHECK} SHA256SUMS
    COMMENT "Verifying DJI Studio 1.2.11 source algorithm resources"
    VERBATIM
)
add_custom_target(verify-dji-models)
add_dependencies(verify-dji-models verify-dji-resources)

# Relocatable consumer package; source runtime takes an explicit resource root.
install(TARGETS panostitchkit EXPORT PanoStitchKitTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/panostitchkit DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT PanoStitchKitTargets NAMESPACE PanoStitchKit::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PanoStitchKit)
if(PANOSTITCHKIT_INSTALL_RESOURCES)
    install(DIRECTORY "${PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT}/"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/PanoStitchKit/1.2.11-build28782)
endif()
configure_package_config_file(cmake/PanoStitchKitConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PanoStitchKit
    PATH_VARS CMAKE_INSTALL_DATADIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PanoStitchKitConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PanoStitchKit)
if(TARGET pano_stitch_dji_osv_main10)
    install(TARGETS pano_stitch_dji_osv_main10 RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
