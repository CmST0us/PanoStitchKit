# MP4 封装（HEVC 视频 + 可选 AAC 直通）。
#
# 与 OSV 解复用同一套模式：有 FFmpeg 就编真实实现，没有就编"诚实报告不可用"
# 的那一份，两者产出同一个 target。
#
# 只调用 libavformat 的 mux API 与 AVPacket / codec parameters 的基础 ABI；
# **绝不**查找、打开或调用任何 encoder/decoder。

if(TARGET PkgConfig::PANOSTITCHKIT_FFMPEG AND PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
    set(PANO_MP4_SOURCE src/hevc_muxer_ffmpeg.cpp)
    set(PANO_MP4_HAS_FFMPEG TRUE)
else()
    set(PANO_MP4_SOURCE src/hevc_muxer_unavailable.cpp)
    set(PANO_MP4_HAS_FFMPEG FALSE)
endif()

add_library(pano_container_mp4 STATIC ${PANO_MP4_SOURCE})
add_library(Pano::ContainerMp4 ALIAS pano_container_mp4)

target_include_directories(pano_container_mp4
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_container_mp4
    PUBLIC Pano::Core Pano::Contracts Pano::ContainerHevc Pano::ContainerOsv)
if(PANO_MP4_HAS_FFMPEG)
    target_link_libraries(pano_container_mp4 PRIVATE PkgConfig::PANOSTITCHKIT_FFMPEG)
endif()
target_compile_features(pano_container_mp4 PUBLIC cxx_std_20)
set_target_properties(pano_container_mp4 PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_container_mp4 tests/test_hevc_muxer.cpp)
    target_link_libraries(pano_test_container_mp4 PRIVATE Pano::ContainerMp4)
    set_target_properties(pano_test_container_mp4 PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME container.mp4.hevc_muxer COMMAND pano_test_container_mp4)
    set_tests_properties(container.mp4.hevc_muxer PROPERTIES
        TIMEOUT 60 SKIP_RETURN_CODE 77 LABELS "modules;containers")
endif()
