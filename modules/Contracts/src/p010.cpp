#include "pano/contracts/p010.hpp"

#include <string>

namespace pano {
namespace {

Error dimensionError(const char* what) {
    return makeError(domain::contracts, ErrorCode::invalidArgument, what);
}

// 检查 rowCount 行、每行 bytesPerRow 字节是否落在 span 内。
Status validatePlaneExtent(std::size_t sizeBytes, std::size_t rowStrideBytes,
                           std::size_t bytesPerRow, std::size_t rowCount,
                           const char* what) {
    if (rowCount == 0) return dimensionError("plane 行数为零");
    if (rowStrideBytes < bytesPerRow) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "row stride 小于一行的有效字节数")
            .with("plane", what);
    }
    // 最后一行只需要 bytesPerRow，不必占满一个 stride。
    const std::size_t required = rowStrideBytes * (rowCount - 1) + bytesPerRow;
    if (sizeBytes < required) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "plane 范围不足以容纳全部行")
            .with("plane", what)
            .with("requiredBytes", std::to_string(required))
            .with("actualBytes", std::to_string(sizeBytes));
    }
    return success();
}

Status validateDimensions(std::uint32_t width, std::uint32_t height) {
    // 4:2:0 要求宽高均为非零偶数，否则 2×2 block 不完整。
    if (width == 0 || height == 0) return dimensionError("宽高必须非零");
    if ((width % 2) != 0 || (height % 2) != 0) {
        return dimensionError("P010 4:2:0 要求宽高均为偶数");
    }
    return success();
}

}  // namespace

Status ConstP010Image::validate() const {
    Status dimensions = validateDimensions(width, height);
    if (!dimensions) return dimensions;
    Status lumaExtent = validatePlaneExtent(
        luma.data.size_bytes(), luma.rowStrideBytes,
        static_cast<std::size_t>(width) * sizeof(std::uint16_t), height, "luma");
    if (!lumaExtent) return lumaExtent;
    return validatePlaneExtent(
        chroma.data.size_bytes(), chroma.rowStrideBytes,
        static_cast<std::size_t>(width) * sizeof(std::uint16_t), height / 2,
        "chroma");
}

Status P010Image::validate() const {
    return ConstP010Image{width, height,
                          ConstPlaneView{luma.data, luma.rowStrideBytes},
                          ConstPlaneView{chroma.data, chroma.rowStrideBytes}}
        .validate();
}

}  // namespace pano
