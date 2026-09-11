#pragma once

// RGA：Rockchip 的 2D 加速器。把一块 DMA-BUF 转成另一块，零拷贝。
//
// 它不是 compute provider——没有 shader，没有 kernel。能做的是格式转换、缩放与
// 色彩空间转换，全程在 DMA-BUF 之间直接进行，CPU 不碰像素。
//
// ## 三件填错了不会报错的事
//
//   跨度的单位   RGBA8 传的是**像素**跨度（`strideBytes / 4`），YUV 传的是
//                **字节**跨度——包括 MPP 那个 256 字节对齐的怪值（3840 宽时是
//                4864）。两者混用不报错，只是把图错位。
//   色彩空间     YUV↔RGB 必须显式指定 BT.709 limited，而且这个字段属于**目的**
//                通道——写在源通道上会被静默忽略，转换按 RGA 的默认（BT.601）
//                进行，一切正常返回。legacy 的 RGB→YUV 放对了，YUV→RGB 放错
//                了；本实现逐字保留这个不对称（见 src/rga_im2d.cpp 里的实测
//                数据与 ROADMAP 的 D-6）。
//   AFBC         RGA 不接受 AFBC 的源或目的。必须明确拒绝——压缩面只能走 GLES
//                直接导入（见 `pano/platforms/gles/dmabuf_import.hpp`）。
//
// ## 尺寸会改变结果，不只是性能
//
// RGA 有多个核，能力不同；调度器按尺寸、格式与缓冲地址挑核。**小图可能挑不到
// 支持某项功能的核**，于是同一段代码在 3840×2160 上成功、在 50×34 上报
// "no core match" 或 MMU 地址错误。因此契约测试用的是接近生产的尺寸，不是几十
// 像素的玩具图——后者测出来的拒绝路径是调度器的，不是这一层的。
//
// ## 定序
//
// `convert()` 是同步的（`IM_SYNC`）：返回时目的缓冲在设备端已完成。源缓冲必须
// 在调用前就设备端完成——这一点 RGA 不会替调用方检查。

#include <string>

#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"

namespace pano::platforms::rockchip {

struct RgaSupport {
    bool available = false;
    // librga 自报的版本串，只用于诊断。取不到时为空。
    std::string version;
};

RgaSupport queryRgaSupport();

// 同步的格式转换 / 缩放。源与目的必须是**两块不同的**分配——RGA 对同一块
// 缓冲原地转换的行为未定义，所以这里直接拒绝。
Status convertDmaBuf(const interop::dmabuf::Image& source,
                     const interop::dmabuf::Image& destination);

}  // namespace pano::platforms::rockchip
