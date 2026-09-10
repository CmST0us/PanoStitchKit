#pragma once

// 逐路光度补偿的 CPU 基线。
//
// 它和 blendCompensatedSeam 不是同一个核，尽管色彩链看着一样：这里不做
// 接缝混合，两路各自独立输出；而且三处关键算术**确实不同**——
//
//   - 边缘作用高度：这里是 h*0.5f + float(unsigned(w*0.019f))，先把水平项
//     截成整数再相加；混合核用的是 fma(w, 0.019f, h*0.5f)。
//   - 第二路的边缘权重：这里按 uint32 的回绕差值计算，行落在作用区之外时
//     得到一个巨大的正数，clamp 之后是 0；混合核显式判负。
//   - alpha 抑制阈值：这里是 0.990234375（253.5/256），且**两种采样策略
//     都抑制**；混合核是 0.99，且只有 device 1 抑制。
//
// 把它们"统一"会让其中一条路径与对应的着色器分叉，而分叉只在成片上显现。
//
// device 在这条路径上不改变结果，但仍然保留并校验。原因不是"没实现"：
// 对应的 fragment shader 写的是 `ca.a < 0.990234375f && (device_type == 1
// || device_type == 2)`，而调用方只接受 1 和 2——这个合取项恒为真。参数
// 留在签名里是为了保持与参考实现相同的入参校验；哪天配方换了非退化的
// 判据，钩子就在这里。

#include <array>
#include <cstdint>

#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/photometric.hpp"

namespace pano::platforms::host {

// 对两路各自施加补偿，不混合。输入必须同尺寸、同格式、带 alpha。
//
// alpha 低于抑制阈值的样本整像素跳过：输出保持初始的全零，包括 alpha。
// 这是参考实现的行为——被跳过的样本在下游按"无效"处理，若在这里补一个
// 不透明默认值，遮罩边界就丢了。
Result<std::array<ImageBuffer, 2>> correctCompensation(
    ImageSpan first, ImageSpan second, const AiCompensation& compensation,
    CompensationDevice device);

}  // namespace pano::platforms::host
