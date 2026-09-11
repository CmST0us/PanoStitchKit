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

    // 色彩空间。**两个方向的写法不对称，而且其中一个是无效的**——这里逐字保留
    // legacy 的写法，因为改掉会改变每一帧的输出。实测见下。
    //
    // RK3588 / librga 1.9.3 上用固定的 YUV(128, 64, 192) 与其等价的 RGB 量过：
    //
    //   YUV→RGB  色彩空间值写在 src 上  → 被忽略，输出 (232, 103, 1) 即 BT.601
    //            写在 dst 上            → 生效，输出 (245, 109, 0) 即 BT.709
    //   RGB→YUV  写在 dst 上（legacy）  → 生效，Y=127 U=66 V=192 即 BT.709
    //            写在 src 上            → 被忽略，Y=133 即 BT.601
    //
    // 也就是说这个字段属于**目的**通道。legacy 的 RGB→YUV 放对了，YUV→RGB 放错
    // 了——后者的注释写着 BT.709，实际出来的是 BT.601，而且一切正常返回。
    //
    // 这条**不在**本次迁移里改：YUV→RGB 是 Linux 导出路径上每一帧输入都要走的
    // 一步，改了会改变全部输出。它记在 ROADMAP 的 D-6 里等决定。
    if (source.format != PixelFormat::rgba8 &&
        destination.format == PixelFormat::rgba8) {
        // 放在 src 上——与 legacy 逐字一致，因而同样无效。
        from.color_space_mode = IM_YUV_TO_RGB_BT709_LIMIT;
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
