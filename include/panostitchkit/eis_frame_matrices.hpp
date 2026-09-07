#pragma once

#include <array>
#include <cstddef>

namespace panostitchkit {

// 历史 Runtime 类型名保留以兼容 ABI；这些纯数据类型不依赖私有运行时。
// DJI Studio 1.1.45 私有 EIS 返回的 double 3×3。原生数组按 row-major
// 排列；该类型刻意不复用列主序 Mat3，避免调用方无意中转置 D 或 E。
struct DjiEisRuntimeMatrix3 {
    std::array<double, 9> row_major{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};

    double operator()(int row, int column) const noexcept {
        return row_major[static_cast<std::size_t>(row * 3 + column)];
    }
};

struct DjiEisRuntimeFrameMatrices {
    std::size_t frame_index = 0U;
    // 当前方向模式的正式输出 D。字段名为兼容既有调用方保留：默认值来自
    // EisGetMatrixForDirection(frame0)，仅 direction_lock_enabled=true 时来自
    // EisGetMatrixForDirectionLock(当前帧)。
    DjiEisRuntimeMatrix3 direction_lock;
    // EisGetMatrixForEisAndHorizontal 的正式输出 E。
    DjiEisRuntimeMatrix3 eis_and_horizontal;
    // Studio cylinder/sphere 交给 Metal M*d 的数学矩阵：
    // (C^T*(D*E)*C)^T，C=[[0,0,1],[0,-1,0],[1,0,0]]。末尾
    // 转置来自 wrapper row-major 连续值被原样解释为 GLK/Metal 列。
    DjiEisRuntimeMatrix3 studio_view;
};

}  // namespace panostitchkit
