if(NOT PANOSTITCHKIT_HAS_FFMPEG_OSV_DEMUX OR NOT PANOSTITCHKIT_HAS_FFMPEG_HEVC_MP4_MUX)
    message(FATAL_ERROR "The stitching CLI requires FFmpeg development packages (libavformat/libavcodec/libavutil) and pkg-config. See docs/build.md. For SDK-only builds set PANOSTITCHKIT_BUILD_CLI=OFF.")
endif()
# 平台的依赖仍然在这里拦住：`pano-export` 在 RK3588 上要 MPP / RGA / RKNN / GLES，
# 缺一个的后果是计划编译时说"没有 provider 提供所需能力"——那句话指不出缺的是哪个
# 系统包。**旧实现的 `pano-stitch` 已经退场**（见 README），这里只剩新链的三个命令。
if(PANOSTITCHKIT_PLATFORM STREQUAL "rk3588" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(dependency MPP RGA RKNN GLES_GPU)
        if(NOT PANOSTITCHKIT_HAS_${dependency})
            message(FATAL_ERROR "RK3588 stitching requires ${dependency}. See docs/build.md; use PANOSTITCHKIT_BUILD_CLI=OFF for an SDK-only build.")
        endif()
    endforeach()
elseif(NOT (PANOSTITCHKIT_PLATFORM STREQUAL "macos" AND APPLE))
    message(FATAL_ERROR "No full stitching CLI for ${PANOSTITCHKIT_PLATFORM}; macos and rk3588 are supported")
endif()
file(RELATIVE_PATH PSK_INSTALL_RESOURCE_REL "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/PanoStitchKit/1.2.11-build28782")
file(RELATIVE_PATH PSK_INSTALL_MODEL_REL "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/PanoStitchKit/models")
file(RELATIVE_PATH PSK_INSTALL_RUNTIME_REL "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}/PanoStitchKit")
configure_file(runtime_config.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/runtime_config.hpp" @ONLY)
# 新架构的导出命令。**只链新目标**：它不认识 `panostitchkit`（旧库），这一条
# 本身就是"新链能不能独立跑完一条片段"的证据。
add_executable(pano-export export.cpp)
find_package(Threads REQUIRED)
target_link_libraries(pano-export PRIVATE Pano::Assembly Threads::Threads)
set_target_properties(pano-export PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(pano-export PROPERTIES
        INSTALL_RPATH "$ORIGIN/${PSK_INSTALL_RUNTIME_REL}")
endif()

# 元数据工具。**只链相机插件**：它不认识旧库了，而同一批字节此前有两份解析。
add_executable(pano-inspect inspect.cpp)
target_link_libraries(pano-inspect PRIVATE Pano::CameraDji)
set_target_properties(pano-inspect PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(pano-inspect PROPERTIES INSTALL_RPATH "$ORIGIN/${PSK_INSTALL_RUNTIME_REL}")
endif()
install(TARGETS pano-export pano-inspect RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
