# Rockchip 用户态运行时（MPP / RGA / RKNN）的探测。
#
# **必须在 add_subdirectory(platforms) 之前 include。** Rockchip provider 按探测
# 结果选择编译真实实现还是"诚实报告不可用"的那一份；探测跑在后面时 provider
# 会永远选到后者，**而且不报错**——FFmpeg 的容器插件正是这样静默地失效过一次，
# 所以这里把顺序写成注释而不是靠记。
#
# 探测只设变量与 IMPORTED target，不动任何 target 的编译选项：谁要用谁自己链。

if(PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        message(FATAL_ERROR "Bundled Rockchip runtime requires Linux ARM64; select -DPANOSTITCHKIT_PLATFORM=portable for SDK-only builds")
    endif()
    set(_rockchip "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rockchip")
    foreach(name MPP RGA RKNN)
        string(TOLOWER "${name}" lower)
        set(PANOSTITCHKIT_${name}_INCLUDE_DIR "${_rockchip}/include/${lower}" CACHE PATH "${name} headers")
    endforeach()
    set(PANOSTITCHKIT_MPP_LIBRARY "${_rockchip}/linux-aarch64/librockchip_mpp.so.1" CACHE FILEPATH "MPP runtime")
    set(PANOSTITCHKIT_RGA_LIBRARY "${_rockchip}/linux-aarch64/librga.so.2" CACHE FILEPATH "RGA runtime")
    set(PANOSTITCHKIT_RKNN_LIBRARY "${_rockchip}/linux-aarch64/librknnrt.so" CACHE FILEPATH "RKNN runtime")
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(PANOSTITCHKIT_RGA_INCLUDE_DIR im2d.h PATH_SUFFIXES rga)
    find_library(PANOSTITCHKIT_RGA_LIBRARY NAMES rga librga.so.2)
    if(PANOSTITCHKIT_RGA_INCLUDE_DIR AND PANOSTITCHKIT_RGA_LIBRARY)
        add_library(PanoStitchKit::RGA SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::RGA PROPERTIES
            IMPORTED_LOCATION "${PANOSTITCHKIT_RGA_LIBRARY}")
        set(PANOSTITCHKIT_HAS_RGA ON)
    endif()

    find_path(PANOSTITCHKIT_MPP_INCLUDE_DIR rk_mpi.h PATH_SUFFIXES rockchip)
    find_library(PANOSTITCHKIT_MPP_LIBRARY NAMES rockchip_mpp librockchip_mpp.so.1)
    if(PANOSTITCHKIT_MPP_INCLUDE_DIR AND PANOSTITCHKIT_MPP_LIBRARY)
        add_library(PanoStitchKit::MPP SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::MPP PROPERTIES
            IMPORTED_LOCATION "${PANOSTITCHKIT_MPP_LIBRARY}")
        set(PANOSTITCHKIT_HAS_MPP ON)
    endif()

    find_path(PANOSTITCHKIT_RKNN_INCLUDE_DIR rknn_api.h)
    find_library(PANOSTITCHKIT_RKNN_LIBRARY NAMES rknnrt)
    if(PANOSTITCHKIT_RKNN_INCLUDE_DIR AND PANOSTITCHKIT_RKNN_LIBRARY)
        add_library(PanoStitchKit::RKNN SHARED IMPORTED GLOBAL)
        set_target_properties(PanoStitchKit::RKNN PROPERTIES
            IMPORTED_LOCATION "${PANOSTITCHKIT_RKNN_LIBRARY}")
        set(PANOSTITCHKIT_HAS_RKNN ON)
    endif()
endif()
