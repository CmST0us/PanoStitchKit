# 平台 provider。原生依赖只属于各自的 target，不外溢到中立模块。
add_subdirectory(providers/host)
# Metal provider 在所有平台都能编译（运行期垫片走 dlopen），只在 Apple
# 上真正可用——这样"没有 Metal"是一个可返回的结果，而不是链接期失败。
add_subdirectory(providers/metal)
# OpenGL ES provider 同理：dlopen 打开 libEGL/libGLESv2，公开头不引入 Khronos
# 头，因此在 macOS 上也能编译——只是 load() 直接返回 unsupported。
add_subdirectory(providers/gles)
# 跨资源域连接的协商方。它不认识任何域的名字，所以不链接任何 provider——
# 各域的 adapter 由各自的 provider 提供，由组合层登记。
add_subdirectory(interop/negotiator)
# DMA-BUF / EGL 互操作。它只描述布局与所有权，所以不链接 EGL，也能在任何平台
# 编译——"这台机器不支持 DMA-BUF"是 provider 的 adapter 回答的问题，不是这里的。
#
# **必须在 video 之前**：解码输出队列收的帧可以是一块原生 DMA-BUF，而 DMA-BUF
# 不属于某一家硬件，它属于总线（V4L2 / VAAPI 出来的帧是同一形状）。
add_subdirectory(interop/dmabuf-egl)
# 编解码协议里与硬件无关的那一部分（解码输出队列）。MPP 与 VideoToolbox 的
# 适配都建在它上面——同一套时序语义写两遍会慢慢分叉，而分叉处正好最难测。
add_subdirectory(video)
# Rockchip RGA：DMA-BUF 之间的 2D 转换。它链接 interop，所以放在其后；没有
# librga 时编"诚实报告不可用"的那一份，因此在 macOS 上也能编译。
add_subdirectory(providers/rockchip-rga)
# Rockchip MPP：目前是 MPP 紧凑 10 bit 排布的解包，纯函数、不链接 librockchip_mpp，
# 因此任何机器上都编译、都测试；aarch64 上同时覆盖 NEON 与标量两条路径。
add_subdirectory(providers/rockchip-mpp)
# Rockchip RKNN：NPU 上的两进两出光流推理。它只用 host provider 里的 constexpr
# 通道换算，不链接 interop；没有 librknnrt 时编"诚实报告不可用"的那一份。
add_subdirectory(providers/rockchip-rknn)
# Core ML：模型执行，不认识任何厂商的资源格式（解码器由调用方注入）。
# 非 Apple 上编"诚实报告不可用"的那一份，因此在 Linux 上也编译、也被测到。
add_subdirectory(providers/apple-coreml)
# Apple VideoToolbox：解码器只在 Apple 上编真实实现，配置校验到处都编。
add_subdirectory(providers/apple-video)
