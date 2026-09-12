#include "pano/platforms/rockchip/rga.hpp"

#include <cstring>
#include <string>

#include <im2d.h>
#include <rga.h>

namespace pano::platforms::rockchip {
namespace {

using interop::dmabuf::Image;
using interop::dmabuf::PixelFormat;

int rgaFormat(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::rgba8: return RK_FORMAT_RGBA_8888;
        case PixelFormat::nv12: return RK_FORMAT_YCbCr_420_SP;
        case PixelFormat::nv15: return RK_FORMAT_YCbCr_420_SP_10B;
        case PixelFormat::afbcYuv420_10bit: return RK_FORMAT_UNKNOWN;
    }
    return RK_FORMAT_UNKNOWN;
}

// RGBA8 的跨度按**像素**算，YUV 的按**字节**算。这不是笔误：im2d 的 wstride
// 对 RGB 系格式是像素数，对 YUV 半平面格式是亮度平面的字节跨度——RK_FORMAT_
// YCbCr_420_SP_10B 也一样按字节，不做 10 bit 的像素换算。
rga_buffer_t wrap(const Image& image) {
    unsigned stride = image.strideBytes;
    if (image.format == PixelFormat::rgba8) stride /= 4U;
    return wrapbuffer_fd(image.fd, int(image.width), int(image.height),
                         rgaFormat(image.format), int(stride),
                         int(image.storageHeight));
}

}  // namespace

RgaSupport queryRgaSupport() {
    RgaSupport support;
    support.available = true;
    if (const char* version = querystring(RGA_VERSION); version != nullptr) {
        support.version = version;
    }
    return support;
}

Status convertDmaBuf(const Image& source, const Image& destination) {
    if (Status valid = source.validate(); !valid) return valid;
    if (Status valid = destination.validate(); !valid) return valid;
    if (source.fd == destination.fd) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "RGA 的源与目的必须是两块不同的分配");
    }
    if (source.format == PixelFormat::afbcYuv420_10bit ||
        destination.format == PixelFormat::afbcYuv420_10bit) {
        // 不是"暂未实现"——RGA 本身不接受 AFBC 面。压缩面只能走 GLES 直接导入。
        return makeError(domain::platform, ErrorCode::unsupported,
                         "RGA 不接受 AFBC 面；压缩面必须走 GLES 直接导入");
    }

    rga_buffer_t from = wrap(source);
    rga_buffer_t to = wrap(destination);

    // 色彩空间。**这个字段属于目的通道**，两个方向都写在 `to` 上。
    //
    // RK3588 / librga 1.9.3 上用固定的 YUV(128, 64, 192) 与其等价的 RGB 量过：
    //
    //   YUV→RGB  写在 src 上  → 被忽略，输出 (232, 103, 1) 即 BT.601
    //            写在 dst 上  → 生效，输出 (245, 109, 0) 即 BT.709
    //   RGB→YUV  写在 dst 上  → 生效，Y=127 U=66 V=192 即 BT.709
    //            写在 src 上  → 被忽略，Y=133 即 BT.601
    //
    // legacy 把 RGB→YUV 放对了、把 YUV→RGB 放在了 src 上——注释写着 BT.709，
    // 实际出来的是 BT.601，而且一切正常返回。**2026-09-12 改正**（D-6）：
    // 它在 Linux 导出路径上作用于每一帧输入，所以这是一次有意的数值变更，
    // 端到端摘要随之改变，新基线记在 behavior-baseline §2.2。
    // `src/rga_video.cpp` 里那一处同时改，两条路必须一致。
    if (source.format != PixelFormat::rgba8 &&
        destination.format == PixelFormat::rgba8) {
        to.color_space_mode = IM_YUV_TO_RGB_BT709_LIMIT;
    }
    if (source.format == PixelFormat::rgba8 &&
        destination.format != PixelFormat::rgba8) {
        to.color_space_mode = IM_RGB_TO_YUV_BT709_LIMIT;
    }
    // YUV→YUV 两边都不设：那是同一色彩空间内的重排，设了反而会多做一次转换。

    const IM_STATUS status = improcess(from, to, {}, {}, {}, {}, IM_SYNC);
    if (status != IM_STATUS_SUCCESS) {
        return makeError(domain::platform, ErrorCode::ioError,
                         std::string("RGA 转换失败：") + imStrError(status));
    }
    return success();
}

}  // namespace pano::platforms::rockchip
