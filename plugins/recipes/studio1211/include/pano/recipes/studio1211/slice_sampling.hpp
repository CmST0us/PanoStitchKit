#pragma once

// 卷帘快门的逐切片姿态采样。
//
// 传感器不是一瞬间曝光完的：每一行的读出时刻都不同，因此每一行看到的
// 世界姿态也不同。这里为输出图像的每一条切片求出它对应的那一刻姿态。
//
// 时间轴的原点与刻度由四个量决定：行读出时长（LRO × 传感器高度）、
// ITD 偏置、曝光时长的一半、以及 vsync 相位。四者的**减加顺序**和中间
// 量的精度都是契约——参考实现刻意让一部分运算停在 float 上，只在特定
// 位置转 double。改成全 double 会得到"更准"但与原版不同的姿态。
//
// 输入是纯数值：ITD/LRO/vsync 从哪个字段来是相机插件的事，这里不关心。

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

// 逐切片的输出几何。切片索引从 0 开始，减去 sliceStart 后除以 sliceExtent
// 得到归一化的行位置。
struct SliceTiming {
    std::size_t sliceCount = 0;
    std::int32_t sliceStart = 0;
    // 必须为正。
    std::int32_t sliceExtent = 0;
    // 1 选择居中读出公式；此时 videoMode==2 还要再减去半个曝光时长。
    std::int32_t calculationMode = 0;
    std::int32_t videoMode = 0;
};

// 采样需要的时序量。
struct SliceSamplingInputs {
    // 1..1000000 Hz。
    std::uint32_t imuSamplingRate = 0;
    // 已经过产品修正的 ITD（部分机型的 wire 值符号与实际相反）。
    std::int32_t itdValue = 0;
    std::uint32_t lroValue = 0;
    std::uint32_t sensorHeight = 0;
    // 只有 specialProduct 为真时才需要，且必须是正的有限值。
    std::optional<float> sensorFrameRate;
    // 产品名 "53.0.0" 的特殊时序分支。
    bool specialProduct = false;
    // 0..7 的相位。
    std::uint32_t vsyncPosition = 0;
    // 曝光时长的有理数表示，分母不得为零。
    std::int64_t exposureNumerator = 0;
    std::int64_t exposureDenominator = 0;
};

// 三组姿态缓冲。previous 可以为空；next 为空表示调用方不保留后续姿态。
struct AttitudeBuffers {
    std::span<const Quaternion> previous;
    std::span<const Quaternion> current;
    std::span<const Quaternion> next;
};

// Studio 1.1.45 build 26798 的 Pano 卷帘固定布局。
//
// 2400 张旋转表 = 上下各 240 张保护切片 + 中间 1920 张对应实际全景高度。
// 保护切片存在的理由是采样位置会落到可见区之外：直接按 1920 张采样，
// 边缘那几行会夹取到端点，成片顶底出现一圈不随运动变化的死区。
inline constexpr std::size_t kPanoRollingSliceCount = 2400U;
inline constexpr std::int32_t kPanoRollingSliceStart = 240;
inline constexpr std::int32_t kPanoRollingSliceExtent = 1920;
// 中心参考项：240 + (1920 - 1) / 2。
inline constexpr std::size_t kPanoRollingReferenceIndex = 1199U;

struct RollingSliceProfile {
    SliceTiming timing;
    // 是否把后一帧的姿态也接进采样缓冲。只有 videoMode 3 与 4 需要。
    bool includeNextAttitudes = false;
};

// 完整的 2400 张表。
RollingSliceProfile panoRollingSliceProfile(std::int32_t calculationMode = 0,
                                            std::int32_t videoMode = 0) noexcept;

// 完整表中 [240, 2160) 的等价活动区：输出 1920 张，第 y 张与完整表第
// 240+y 张严格使用同一个公式。最终的等经纬回退路径用它，避免把上下的
// 保护切片拉伸进可见画面。
RollingSliceProfile panoRollingActiveSliceProfile(
    std::int32_t calculationMode = 0, std::int32_t videoMode = 0) noexcept;

// 逐位复刻的四元数球面插值。
//
// 点积与最终的加权和都用**指定顺序**的 fma，中间量停在 float：
// y 积 → x → z → w。依赖编译器自行选择乘加融合会得到不同的低位。
Quaternion quaternionSlerp(const Quaternion& first, const Quaternion& second,
                           double interpolation) noexcept;

// 把三组姿态拼成一条连续的采样缓冲。
//
// 前缀长度固定为 33 毫秒对应的采样数——参考实现假定 previous 至少这么长，
// 不够时它会越界读。这里改为向左延展最早的可用姿态：既不越界，又保持
// 后续索引的对齐关系不变。
Result<std::vector<Quaternion>> combineAttitudeBuffers(
    const AttitudeBuffers& buffers, std::uint32_t imuSamplingRate);

// 为每一条切片求出对应时刻的姿态。
Result<std::vector<Quaternion>> sampleSliceAttitudes(
    const SliceSamplingInputs& inputs, const SliceTiming& timing,
    std::span<const Quaternion> combined);

}  // namespace pano::recipes::studio1211
