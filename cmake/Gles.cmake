# EGL / GLES 头文件的探测。
#
# **它探的不是链接依赖**：GLES provider 里 EGL 与 GLES 的每一个入口都走 dlopen，
# 公开头文件也不引入任何 Khronos 头（那条由 `no-vendor-headers` 边界检查守着）。
# 头文件在不在，是"这台机器上装了 GPU 栈"的代理判据，用来决定 RK3588 上的
# `pano-export` 能不能构建（那条链的每一步都要 GLES）。
#
# 这个文件必须在 `add_subdirectory(platforms)` **之前** include：与 Ffmpeg 和
# Rockchip 同一条规矩。它原先住在 `cmake/Library.cmake` 里（旧实现的那个文件），
# 而那个文件在 platforms 之后才 include——旧实现退场时它跟着走，于是板子上
# `PANOSTITCHKIT_HAS_GLES_GPU` 变成了 OFF，报出来是"RK3588 stitching requires
# GLES_GPU"，一句指不出真正原因的话。
set(PANOSTITCHKIT_HAS_GLES_GPU OFF)
if(PANOSTITCHKIT_ENABLE_GLES_GPU AND NOT APPLE)
    find_path(PANOSTITCHKIT_EGL_INCLUDE_DIR EGL/egl.h)
    find_path(PANOSTITCHKIT_GLES_INCLUDE_DIR GLES3/gl31.h)
    if(PANOSTITCHKIT_EGL_INCLUDE_DIR AND PANOSTITCHKIT_GLES_INCLUDE_DIR)
        set(PANOSTITCHKIT_HAS_GLES_GPU ON)
    endif()
endif()
