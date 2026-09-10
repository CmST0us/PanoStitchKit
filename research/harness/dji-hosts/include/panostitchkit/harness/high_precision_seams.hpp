#pragma once

// 把两张产品 seam 纹理直接交给 DJI Studio 1.1.45 的 HighPrecision Host。
// 产品库不再提供这两个入口：它们只在对照 oracle 中有意义。

#include "panostitchkit/image.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/harness/high_precision.hpp"
#include "panostitchkit/harness/high_precision_compensation.hpp"

namespace panostitchkit {

// 该 ABI 严格要求物理 BGRA8 与初始化时完全相同的尺寸；当前只对应已验证的
// isCompensate=false 路径，调用方不得把普通 CPU 拼接当作失败回退。
Result<Image> stitchDjiHighPrecisionSeams(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionHost& host);

// 完整产品 runtime 的 HighPrecision 四参数底层 selector。保留 use_lsc 以便
// 验证 framework 私有行为；DJI Studio 1.1.45 应用分发只调用固定
// useLSC=false 的三参数重载。
Result<DjiHighPrecisionCompensationResult>
stitchDjiHighPrecisionSeamsWithCompensation(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionCompensationHost& host,
    bool compensate,
    bool use_lsc = false);

}  // namespace panostitchkit
