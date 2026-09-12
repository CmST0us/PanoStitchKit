cmake_minimum_required(VERSION 3.20)
project(PanoStitchKit VERSION 0.1.0 LANGUAGES CXX)

if(NOT APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Supported SDK hosts: macOS and Linux. See docs/build.md")
endif()
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
if(APPLE)
    set(_platform macos)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_platform rk3588)
else()
    set(_platform portable)
endif()
set(PANOSTITCHKIT_PLATFORM "${_platform}" CACHE STRING "Target: macos, rk3588, portable (SDK only)")
set_property(CACHE PANOSTITCHKIT_PLATFORM PROPERTY STRINGS macos rk3588 portable)
if(NOT PANOSTITCHKIT_PLATFORM MATCHES "^(macos|rk3588|portable)$")
    message(FATAL_ERROR "Invalid PANOSTITCHKIT_PLATFORM")
endif()
set(_cli_default ON)
if(PANOSTITCHKIT_PLATFORM STREQUAL "portable" OR NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_cli_default OFF)
endif()
option(PANOSTITCHKIT_BUILD_CLI "Build the production OSV stitching command" ${_cli_default})
option(PANOSTITCHKIT_BUILD_TESTS "Build SDK regression tests" OFF)
# 研究对照 Host 在运行期依赖 DJI Studio 的真实二进制，默认不构建、不安装。
option(PANOSTITCHKIT_BUILD_DJI_HOST_HARNESS "Build the DJI Studio oracle hosts (research only)" OFF)
option(PANOSTITCHKIT_TEST_APPLE_REFERENCE "Also run Apple bit-exact reference comparisons on non-Apple hosts" OFF)
option(PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX "Enable FFmpeg OSV demuxing" ON)
# 指向一个真实的 .OSV 素材时，OSV 的契约测试与等价性对照会跑素材相关的检查。
# 不设置也不影响构建：那两个用例各自降级为"只跑不需要素材的部分"或跳过。
set(PANOSTITCHKIT_OSV_TEST_MATERIAL "" CACHE FILEPATH
    "Path to a real .OSV clip for the OSV container tests")
# RKNN 契约测试用的模型。默认就是仓库里那份提取出来的权重（普通 blob，不走
# LFS），所以板子上 checkout 之后它就在；指向别的 .rknn 可以拿同一套契约去验
# 另一个模型。**不存在时用例不会静默通过**——有 NPU 却没有模型是一次失败。
set(PANOSTITCHKIT_RKNN_TEST_MODEL
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/models/ordinary-fp16.rknn"
    CACHE FILEPATH "Path to the .rknn model used by the RKNN contract test")
option(PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX "Enable FFmpeg MP4 muxing" ON)
option(PANOSTITCHKIT_ENABLE_GLES_GPU "Enable EGL/OpenGL ES GPU backend" ON)
option(PANOSTITCHKIT_ENABLE_CUDA_GPU "Enable CUDA driver backend when headers are available" OFF)
option(PANOSTITCHKIT_ENABLE_MNN "Enable optional system MNN inference" OFF)
option(PANOSTITCHKIT_INSTALL_RESOURCES "Install runtime models, masks and calibration" ON)
set(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/resources/dji-studio/1.2.11-build28782" CACHE PATH "Algorithm resource directory")
set(PANOSTITCHKIT_MODEL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/resources/models" CACHE PATH "Converted Linux model directory")
set(_bundled_default OFF)
if(PANOSTITCHKIT_PLATFORM STREQUAL "rk3588")
    set(_bundled_default ON)
endif()
option(PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP "Use the included Linux ARM64 MPP/RGA/RKNN userspace runtime" ${_bundled_default})

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# 新架构的模块层。MODULES_ONLY 只构建它们，用来证明中立模块不需要任何
# GPU / DMA / codec / NPU SDK 就能编译——这是 P1 的出口门。
option(PANOSTITCHKIT_MODULES_ONLY "Build only the platform-neutral modules" OFF)
if(PANOSTITCHKIT_BUILD_TESTS)
    enable_testing()
endif()
# FFmpeg 的探测必须在插件之前：容器插件按探测结果选源码。
include(cmake/Ffmpeg.cmake)
# Rockchip 同理，而且必须在 platforms 之前：RGA provider 按探测结果选源码。
include(cmake/Rockchip.cmake)
# Objective-C++ 也必须在这里启用。apple-video provider 有 .mm 源码，而
# enable_language() 只对**之后**添加的目录生效——放在 cmake/Library.cmake 里
# （那是 add_subdirectory(platforms) 之后）会让配置直接失败，报一句
# "CMAKE_OBJCXX_COMPILE_OBJECT 未设置"，与真正的原因毫无关联。
if(APPLE)
    enable_language(OBJCXX)
endif()
# Metal 的离线工具同理：provider 在构建期要用它们，而它们的探测原先写在
# platforms 之后才 include 的 cmake/MacOS.cmake 里。
include(cmake/MetalTools.cmake)

add_subdirectory(modules)
add_subdirectory(platforms)
add_subdirectory(plugins)
# 组合根。**必须在 platforms 与 plugins 之后**：它是唯一同时依赖两者的目标，
# 也是唯一能把一条链真的装起来的地方。
add_subdirectory(assembly)
if(PANOSTITCHKIT_MODULES_ONLY)
    message(STATUS "PanoStitchKit: modules-only build (no legacy library, no CLI)")
    return()
endif()
include(cmake/Resources.cmake)
include(cmake/Library.cmake)
add_dependencies(panostitchkit verify-resources)
set_target_properties(panostitchkit PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
if(PANOSTITCHKIT_BUILD_CLI)
    add_subdirectory(apps/cli)
endif()
if(PANOSTITCHKIT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
# 迁移桥依赖旧库，因此必须在旧 target 之后配置。
add_subdirectory(bridge)
if(PANOSTITCHKIT_BUILD_DJI_HOST_HARNESS)
    if(PANOSTITCHKIT_BUILD_TESTS)
        enable_testing()
    endif()
    add_subdirectory(research/harness/dji-hosts)
endif()
include(cmake/Install.cmake)
message(STATUS "PanoStitchKit: platform=${PANOSTITCHKIT_PLATFORM}, CLI=${PANOSTITCHKIT_BUILD_CLI}, tests=${PANOSTITCHKIT_BUILD_TESTS}")
message(STATUS "Backends: FFmpeg=${PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX}, GLES=${PANOSTITCHKIT_HAS_GLES_GPU}, MPP=${PANOSTITCHKIT_HAS_MPP}, RGA=${PANOSTITCHKIT_HAS_RGA}, RKNN=${PANOSTITCHKIT_HAS_RKNN}")
