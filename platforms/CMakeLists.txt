# 平台 provider。原生依赖只属于各自的 target，不外溢到中立模块。
add_subdirectory(providers/host)
# Metal provider 在所有平台都能编译（运行期垫片走 dlopen），只在 Apple
# 上真正可用——这样"没有 Metal"是一个可返回的结果，而不是链接期失败。
add_subdirectory(providers/metal)
# OpenGL ES provider 同理：dlopen 打开 libEGL/libGLESv2，公开头不引入 Khronos
# 头，因此在 macOS 上也能编译——只是 load() 直接返回 unsupported。
add_subdirectory(providers/gles)
# DMA-BUF / EGL 互操作。它只描述布局与所有权，所以不链接 EGL，也能在任何平台
# 编译——"这台机器不支持 DMA-BUF"是 provider 的 adapter 回答的问题，不是这里的。
add_subdirectory(interop/dmabuf-egl)
# Rockchip RGA：DMA-BUF 之间的 2D 转换。它链接 interop，所以放在其后；没有
# librga 时编"诚实报告不可用"的那一份，因此在 macOS 上也能编译。
add_subdirectory(providers/rockchip-rga)
