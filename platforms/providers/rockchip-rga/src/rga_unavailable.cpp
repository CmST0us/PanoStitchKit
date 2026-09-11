#include "pano/platforms/rockchip/rga.hpp"

// 构建时没有 librga 的那一份。
//
// 它仍然做**与设备无关**的那部分校验，再报告不可用。这不是多余：调用方的描述
// 错在哪儿，在有 RGA 的机器和没有的机器上应该给出同一个答案，否则"在 Mac 上
// 能过、到板子上才炸"。

namespace pano::platforms::rockchip {

using interop::dmabuf::Image;
using interop::dmabuf::PixelFormat;

RgaSupport queryRgaSupport() { return {}; }

Status convertDmaBuf(const Image& source, const Image& destination) {
    if (Status valid = source.validate(); !valid) return valid;
    if (Status valid = destination.validate(); !valid) return valid;
    if (source.fd == destination.fd) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "RGA 的源与目的必须是两块不同的分配");
    }
    if (source.format == PixelFormat::afbcYuv420_10bit ||
        destination.format == PixelFormat::afbcYuv420_10bit) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "RGA 不接受 AFBC 面；压缩面必须走 GLES 直接导入");
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "构建时没有 RGA");
}

}  // namespace pano::platforms::rockchip
