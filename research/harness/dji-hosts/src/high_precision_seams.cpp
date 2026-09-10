// 由 src/stitcher.cpp 迁出：两个直接调用 HighPrecision Host 的 seam 入口。
#include "panostitchkit/harness/high_precision_seams.hpp"

#include <utility>

#include "panostitchkit/image.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

Result<Image> stitchDjiHighPrecisionSeams(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionHost& host) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.format != PixelFormat::bgra8 ||
        lower.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision seam 只接受物理字节顺序为 BGRA8 的两张输入");
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 两张 seam 输入的尺寸必须完全相同");
    }
    if (host.state() != DjiHighPrecisionState::ready ||
        host.seamWidth() != upper.width ||
        host.seamHeight() != upper.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision Host 未就绪，或其初始化尺寸与 seam 输入不一致");
    }

    auto stitched = host.stitch(
        {upper.data, upper.width, upper.height, upper.row_stride},
        {lower.data, lower.width, lower.height, lower.row_stride});
    if (!stitched) {
        return stitched.status();
    }
    DjiHighPrecisionBgraImage product = std::move(stitched).value();
    Image output;
    output.width = product.width;
    output.height = product.height;
    output.row_stride = product.row_stride;
    output.format = PixelFormat::bgra8;
    output.pixels = std::move(product.pixels);
    return output;
}

Result<DjiHighPrecisionCompensationResult>
stitchDjiHighPrecisionSeamsWithCompensation(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionCompensationHost& host,
    bool compensate,
    bool use_lsc) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.format != PixelFormat::bgra8 ||
        lower.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision 补偿 seam 只接受物理字节顺序为 BGRA8 的两张输入");
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿的两张 seam 输入尺寸必须完全相同");
    }
    if (host.state() != DjiHighPrecisionCompensationState::ready ||
        host.seamWidth() != upper.width ||
        host.seamHeight() != upper.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿 Host 未就绪，或其初始化尺寸与 seam 输入不一致");
    }
    return host.stitch(
        {upper.data, upper.width, upper.height, upper.row_stride},
        {lower.data, lower.width, lower.height, lower.row_stride},
        compensate,
        use_lsc);
}

}  // panostitchkit 命名空间
