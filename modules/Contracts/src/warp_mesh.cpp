#include "pano/contracts/warp_mesh.hpp"

#include <limits>
#include <string>

namespace pano {
namespace {

Status meshError(std::string what) {
    return makeError(domain::contracts, ErrorCode::invalidArgument,
                     std::move(what));
}

}  // namespace

Status WarpMeshView::validate() const {
    // 至少 2×2 才能构成一个四边形；1 行或 1 列的网格光栅不出任何像素。
    if (width < 2 || height < 2) {
        return meshError("重映射网格的宽高都必须至少为 2");
    }
    if (width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "重映射网格的顶点数溢出");
    }
    const std::size_t vertices = width * height;
    if (positions.size() != vertices * 4U) {
        return meshError("顶点位置长度不等于 width*height*4");
    }
    if (masterUv.size() != vertices * 2U) {
        return meshError("master UV 长度不等于 width*height*2");
    }
    if (slaveUv.size() != vertices * 2U) {
        return meshError("slave UV 长度不等于 width*height*2");
    }
    if (indices.empty()) return meshError("重映射网格没有索引");
    // 索引越界会让驱动读到别的顶点，表现为几何错乱而不是错误码。
    for (const std::uint32_t index : indices) {
        if (static_cast<std::size_t>(index) >= vertices) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "重映射网格的索引超出顶点数");
        }
    }
    const auto rowsOk = [&](std::size_t begin, std::size_t end) {
        return begin <= end && end <= height;
    };
    if (!rowsOk(masterRowBegin, masterRowEnd) ||
        !rowsOk(slaveRowBegin, slaveRowEnd)) {
        return meshError("重映射网格的行区间不合法或超出网格高度");
    }
    return success();
}

Status CoverageMaskView::validate() const {
    if (width == 0 || height == 0) return meshError("覆盖遮罩的尺寸为空");
    if (width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "覆盖遮罩的样本数溢出");
    }
    if (samples.size() != width * height) {
        return meshError("覆盖遮罩的样本数不等于 width*height");
    }
    return success();
}

Status WarpMaskPair::validate() const {
    if (Status ok = master.validate(); !ok) return ok;
    return slave.validate();
}

}  // namespace pano
