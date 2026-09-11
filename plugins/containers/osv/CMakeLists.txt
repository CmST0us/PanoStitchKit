# OSV 容器解复用。
#
# 有 FFmpeg 时用 libavformat 的 demux API；没有时用 demuxer_unavailable.cpp，
# `available()` 返回 false、`open()` 返回明确的 unsupported。两者都编译得出
# 同一个 target，所以上层不需要按构建配置改代码。
#
# 只调用 libavformat 的 demux API 与 AVPacket / codec parameters 的基础 ABI；
# **绝不**查找、打开或调用任何 decoder。

if(TARGET PkgConfig::PANOSTITCHKIT_FFMPEG AND PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX)
    set(PANO_OSV_SOURCE src/demuxer_ffmpeg.cpp)
    set(PANO_OSV_HAS_FFMPEG TRUE)
else()
    set(PANO_OSV_SOURCE src/demuxer_unavailable.cpp)
    set(PANO_OSV_HAS_FFMPEG FALSE)
endif()

add_library(pano_container_osv STATIC ${PANO_OSV_SOURCE})
add_library(Pano::ContainerOsv ALIAS pano_container_osv)

target_include_directories(pano_container_osv
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(pano_container_osv
    PUBLIC Pano::Core Pano::Contracts Pano::ContainerHevc)
if(PANO_OSV_HAS_FFMPEG)
    target_link_libraries(pano_container_osv PRIVATE PkgConfig::PANOSTITCHKIT_FFMPEG)
endif()
target_compile_features(pano_container_osv PUBLIC cxx_std_20)
set_target_properties(pano_container_osv PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

if(PANOSTITCHKIT_BUILD_TESTS)
    add_executable(pano_test_container_osv tests/test_demuxer.cpp)
    target_link_libraries(pano_test_container_osv PRIVATE Pano::ContainerOsv)
    set_target_properties(pano_test_container_osv PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/modules")
    add_test(NAME container.osv.demuxer COMMAND pano_test_container_osv)
    # 没有 FFmpeg 时用例返回 77 记为跳过——"这个构建没有这项能力"是合法结果。
    set_tests_properties(container.osv.demuxer PROPERTIES
        TIMEOUT 60 SKIP_RETURN_CODE 77 LABELS "modules;containers")
    # 有素材时连素材相关的检查一起跑；没有也照样跑打开失败的那些路径。
    if(PANOSTITCHKIT_OSV_TEST_MATERIAL)
        set_tests_properties(container.osv.demuxer PROPERTIES ENVIRONMENT
            "PANOSTITCHKIT_OSV_TEST_MATERIAL=${PANOSTITCHKIT_OSV_TEST_MATERIAL}")
    endif()
endif()
