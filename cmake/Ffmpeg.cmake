# FFmpeg 的探测，单独一个文件并且**在 add_subdirectory(plugins) 之前** include。
#
# 顺序有原因：容器插件（`plugins/containers/osv`、`plugins/containers/mp4`）要
# 按探测结果在"真实实现"与"诚实报告不可用"两份源码之间选一份。探测留在
# `cmake/Library.cmake` 里就来不及了——那个文件在插件之后才被处理，插件只会
# 看到未定义的变量，于是永远选中不可用的那一份，而且**不报错**。
#
# 只探测 libavformat / libavcodec / libavutil 三个库。用到 libavcodec 仅为
# AVPacket 与 codec parameters 的基础 ABI；本项目从不查找、打开或调用 FFmpeg
# 的 encoder/decoder。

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
                set(PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX ON)
            endif()
            if(PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX)
                set(PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX ON)
            endif()
        endif()
    endif()
endif()
