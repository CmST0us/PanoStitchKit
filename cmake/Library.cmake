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
find_package(Threads REQUIRED)
target_link_libraries(panostitchkit PUBLIC ZLIB::ZLIB Threads::Threads)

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
    if(PANOSTITCHKIT_ENABLE_MNN)
        find_path(PANOSTITCHKIT_MNN_INCLUDE_DIR MNN/Interpreter.hpp)
        find_library(PANOSTITCHKIT_MNN_LIBRARY NAMES MNN)
        if(NOT PANOSTITCHKIT_MNN_INCLUDE_DIR OR NOT PANOSTITCHKIT_MNN_LIBRARY)
            message(FATAL_ERROR "MNN requested: install MNN development files or set PANOSTITCHKIT_MNN_INCLUDE_DIR and PANOSTITCHKIT_MNN_LIBRARY")
        endif()
    endif()
    find_path(PANOSTITCHKIT_RKNN_INCLUDE_DIR rknn_api.h)
    find_library(PANOSTITCHKIT_RKNN_LIBRARY NAMES rknnrt)
    if(PANOSTITCHKIT_RKNN_INCLUDE_DIR AND PANOSTITCHKIT_RKNN_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_RKNN=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_RKNN_INCLUDE_DIR}")
        add_library(PanoStitchKit::RKNN SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::RKNN PROPERTIES IMPORTED_LOCATION "${PANOSTITCHKIT_RKNN_LIBRARY}")
        target_link_libraries(panostitchkit PRIVATE PanoStitchKit::RKNN)
        set(PANOSTITCHKIT_HAS_RKNN ON)
    endif()
    if(PANOSTITCHKIT_ENABLE_MNN AND PANOSTITCHKIT_MNN_INCLUDE_DIR AND PANOSTITCHKIT_MNN_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_MNN=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_MNN_INCLUDE_DIR}")
        add_library(PanoStitchKit::MNN SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::MNN PROPERTIES IMPORTED_LOCATION "${PANOSTITCHKIT_MNN_LIBRARY}")
        target_link_libraries(panostitchkit PRIVATE PanoStitchKit::MNN)
        set(PANOSTITCHKIT_HAS_MNN ON)
    endif()
    find_library(PANOSTITCHKIT_RGA_LIBRARY NAMES rga librga.so.2)
    if(PANOSTITCHKIT_RGA_INCLUDE_DIR AND PANOSTITCHKIT_RGA_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_RGA=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_RGA_INCLUDE_DIR}")
        add_library(PanoStitchKit::RGA SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::RGA PROPERTIES IMPORTED_LOCATION "${PANOSTITCHKIT_RGA_LIBRARY}")
        target_link_libraries(panostitchkit PRIVATE PanoStitchKit::RGA)
        set(PANOSTITCHKIT_HAS_RGA ON)
    endif()
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(PANOSTITCHKIT_MPP_INCLUDE_DIR rk_mpi.h PATH_SUFFIXES rockchip)
    find_library(PANOSTITCHKIT_MPP_LIBRARY NAMES rockchip_mpp librockchip_mpp.so.1)
    if(PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY)
        target_compile_definitions(panostitchkit PRIVATE PANOSTITCHKIT_HAS_MPP=1)
        target_include_directories(panostitchkit PRIVATE "${PANOSTITCHKIT_MPP_INCLUDE_DIR}")
        add_library(PanoStitchKit::MPP SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::MPP PROPERTIES IMPORTED_LOCATION "${PANOSTITCHKIT_MPP_LIBRARY}")
        target_link_libraries(panostitchkit PRIVATE PanoStitchKit::MPP)
        set(PANOSTITCHKIT_HAS_MPP ON)
    endif()
endif()

if(APPLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    foreach(tool air-as metallib)
        execute_process(COMMAND xcrun --find ${tool} RESULT_VARIABLE result OUTPUT_QUIET ERROR_QUIET)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "Missing Apple Metal tool ${tool}. Install Xcode and its Metal Toolchain component; see docs/build.md")
        endif()
    endforeach()
    set(PSK_GLOBAL_AIR_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation_metallib.hpp")
    add_custom_command(OUTPUT "${PSK_GLOBAL_AIR_HEADER}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_global_rotation_air.py"
            "${CMAKE_CURRENT_BINARY_DIR}/generated/psk_global_rotation.metallib" --header "${PSK_GLOBAL_AIR_HEADER}"
        DEPENDS scripts/build_global_rotation_air.py src/metal/global_rotation_vertex.air.ll src/metal/global_rotation_fragment.air.ll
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
