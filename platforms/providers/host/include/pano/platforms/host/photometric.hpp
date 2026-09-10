#pragma once

// 光度补偿的参数与色彩链。
//
// 补偿在 YCbCr 域进行：增益作用在亮度和两个色度分量上，限幅之后才转回
// RGB。顺序不能调换——先转回 RGB 再限幅会让高光处的色相偏移。
//
// 这里的矩阵系数是着色器里烘焙的常量，不是标准 BT.601 的教科书值：
// 正变换用 0.299/0.587/0.114 与 0.713/0.564，反变换用 1.7730495929718018
// 与 1.4025245904922485，绿色分量还要再乘 1.7035775184631348。照抄，
// 不要"换成更标准的一组"。

#include <cstdint>
#include <vector>

namespace pano::platforms::host {

// 两路各自一份补偿参数。
struct AiCompensation {
    // 垂直方向的混合权重，长度 = height，取值在 [0,1]。
    std::vector<float> verticalAlpha[2];
    // 水平方向的增益，长度 = width * 4；每列 4 个，只用前 3 个。
    std::vector<float> horizontalFactors[2];
    // 边缘增益，长度 = width * 3。
    std::vector<float> edgeGains[2];
};

// 补偿的采样策略。两个取值来自参考实现，不是可调开关。
enum class CompensationDevice : std::int32_t {
    // alpha < 0.99 的样本不参与，保留另一路的颜色。
    suppressTranslucent = 1,
    // 无论 alpha 如何都参与。
    keepTranslucent = 2,
};

}  // namespace pano::platforms::host
