#include "pano/recipes/studio1211/multiband_weights.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pano::recipes::studio1211 {
namespace {

float clampFloat(float value, float low, float high) noexcept {
    return std::fmin(std::fmax(value, low), high);
}

float rightWeight(float y, float begin, float end) noexcept {
    if (y < begin) return 0.0F;
    if (y > end) return 1.0F;
    return (clampFloat(y, begin, end) - begin) / (end - begin);
}

// 非 seam 路径的区间修复：参考 shader 的 select 不夹取修复后的端点，
// 因此这里也不夹取。
void repairOptInterval(float& begin, float& end) noexcept {
    if (!(end > begin)) end = begin + 1.0F;
}

// seam 路径的双分支修复。两条分支的差别只在最后一行附近才显现，
// 但那正是全景图上下极点的位置。
void repairSeamInterval(float lastRow, float& begin, float& end) noexcept {
    if (end > begin) return;
    const float advanced = std::fmin(begin + 1.0F, lastRow);
    if (advanced > begin) {
        end = advanced;
        return;
    }
    begin = std::fmax(advanced - 1.0F, 0.0F);
    end = advanced;
}

// 极点附近抬高高频权重：全景投影在极点处横向被极度拉伸。
float highFrequencyScale(float y, float height) noexcept {
    const float center = height * 0.5F;
    const float poleWeight = y < center ? y / center : (height - y) / center;
    return 1.0F + poleWeight * 0.5F;
}

bool unusableHeight(std::size_t panoramaHeight) noexcept {
    return panoramaHeight == 0 ||
        panoramaHeight > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max());
}

}  // namespace

MultiBandWeights multiBandLowHighWeights(std::int32_t imageLLastValidRow,
                                         std::int32_t imageRFirstValidRow,
                                         std::size_t panoramaHeight,
                                         std::size_t row,
                                         std::int32_t bandStep) noexcept {
    MultiBandWeights output;
    if (unusableHeight(panoramaHeight)) return output;

    const float height = static_cast<float>(panoramaHeight);
    const float lastRow = static_cast<float>(panoramaHeight - 1);
    const float y = static_cast<float>(std::min(row, panoramaHeight - 1));
    const float imageL = static_cast<float>(imageLLastValidRow);
    const float imageR = static_cast<float>(imageRFirstValidRow);
    const float delta = imageL - imageR;
    const float halfFloor = std::floor(delta * 0.5F);

    const float lowCap = std::fmin(halfFloor, 110.0F);
    const float lowMargin = (delta - lowCap) * 0.5F;
    float lowBegin = clampFloat(imageR + lowMargin, 0.0F, lastRow);
    float lowEnd = clampFloat(imageL - lowMargin, 0.0F, lastRow);
    repairOptInterval(lowBegin, lowEnd);

    const float highCap = std::fmin(halfFloor, static_cast<float>(bandStep));
    const float highMargin = (delta - highCap) * 0.5F;
    float highBegin = clampFloat(imageR + highMargin, 0.0F, lastRow);
    float highEnd = clampFloat(imageL - highMargin, 0.0F, lastRow);
    repairOptInterval(highBegin, highEnd);

    output.lowImageR = rightWeight(y, lowBegin, lowEnd);
    output.highImageR = rightWeight(y, highBegin, highEnd);
    output.highFrequencyScale = highFrequencyScale(y, height);
    return output;
}

MultiBandWeights multiBandSeamLowHighWeights(std::int32_t imageLLastValidRow,
                                             std::int32_t imageRFirstValidRow,
                                             std::int32_t seamY,
                                             std::size_t panoramaHeight,
                                             std::size_t row,
                                             std::int32_t bandStep) noexcept {
    MultiBandWeights output;
    if (unusableHeight(panoramaHeight)) return output;

    const float height = static_cast<float>(panoramaHeight);
    const float lastRow = static_cast<float>(panoramaHeight - 1);
    const float y = static_cast<float>(std::min(row, panoramaHeight - 1));
    const float imageL = static_cast<float>(imageLLastValidRow);
    const float imageR = static_cast<float>(imageRFirstValidRow);
    const float seam = static_cast<float>(seamY);
    const float delta = imageL - imageR;

    // 参考实现的字面值 0.05：先把两段过渡夹到有效重叠的内部 90%，
    // 再围绕 seam 居中。
    const float innerBegin = clampFloat(imageR + delta * 0.05F, 0.0F, lastRow);
    const float innerEnd = clampFloat(imageL - delta * 0.05F, 0.0F, lastRow);

    const float requestedLowEnd = std::fmin(seam + 55.0F, innerEnd);
    float lowBegin = std::fmax(requestedLowEnd - 110.0F, innerBegin);
    float lowEnd = std::fmin(lowBegin + 110.0F, innerEnd);
    lowBegin = clampFloat(lowBegin, 0.0F, lastRow);
    lowEnd = clampFloat(lowEnd, 0.0F, lastRow);
    repairSeamInterval(lastRow, lowBegin, lowEnd);

    const float highWidth = static_cast<float>(bandStep);
    const float requestedHighEnd = std::fmin(seam + highWidth * 0.5F, innerEnd);
    float highBegin = std::fmax(requestedHighEnd - highWidth, innerBegin);
    float highEnd = std::fmin(highBegin + highWidth, innerEnd);
    highBegin = clampFloat(highBegin, 0.0F, lastRow);
    highEnd = clampFloat(highEnd, 0.0F, lastRow);
    repairSeamInterval(lastRow, highBegin, highEnd);

    // 区间退化时用最小宽度兜底，避免除零产生 inf/NaN 传播到成片。
    constexpr float kMinimumWidth = 1.0e-6F;
    const float lowWidth = std::fmax(lowEnd - lowBegin, kMinimumWidth);
    const float highInterval = std::fmax(highEnd - highBegin, kMinimumWidth);
    output.lowImageR = y < lowBegin
        ? 0.0F
        : (y > lowEnd ? 1.0F
                      : (clampFloat(y, lowBegin, lowEnd) - lowBegin) /
                          lowWidth);
    output.highImageR = y < highBegin
        ? 0.0F
        : (y > highEnd ? 1.0F
                       : (clampFloat(y, highBegin, highEnd) - highBegin) /
                           highInterval);
    output.highFrequencyScale = highFrequencyScale(y, height);
    return output;
}


// 线性融合的主图权重。两种构造在参考实现里同属融合权重，因此和多频段的
// 权重放在一起，而不是留在编排层。
//
// 非 seam 路径的四分之一位移用 float 截断算出来——参考实现的整数转换向零
// 截断，改成四舍五入会让过渡带整体挪半行。

float novelLinearMasterWeight(
    std::int32_t imageLLastValidRow,
    std::int32_t imageRFirstValidRow,
    std::size_t panoramaHeight,
    std::size_t row) noexcept {
    if (panoramaHeight == 0 ||
        panoramaHeight > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }

    const std::int32_t height = static_cast<std::int32_t>(panoramaHeight);
    const std::int32_t lastRow = height - 1;
    const std::int32_t delta =
        imageLLastValidRow - imageRFirstValidRow;
    // AIR 的 air.convert.s.i32.f.f32 按向零方向截断。
    const std::int32_t half = static_cast<std::int32_t>(
        static_cast<float>(delta) * 0.5F);
    const std::int32_t quarter = (delta - half) / 2;
    std::int32_t begin = std::clamp(
        imageRFirstValidRow + quarter, std::int32_t{0}, lastRow);
    std::int32_t end = std::clamp(
        imageLLastValidRow - quarter, std::int32_t{0}, lastRow);

    if (end <= begin) {
        if (begin < lastRow) {
            end = begin + 1;
        } else if (end > 0) {
            begin = end - 1;
        }
    }

    const std::int32_t y = std::clamp(
        row > static_cast<std::size_t>(lastRow)
            ? lastRow
            : static_cast<std::int32_t>(row),
        begin, end);
    return static_cast<float>(y - begin) /
           static_cast<float>(end - begin);
}

float seamLinearMasterWeight(
    std::int32_t imageLLastValidRow,
    std::int32_t imageRFirstValidRow,
    std::int32_t seamY,
    std::size_t panoramaHeight,
    std::size_t row) noexcept {
    if (panoramaHeight == 0 ||
        panoramaHeight > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }

    const std::int32_t height = static_cast<std::int32_t>(panoramaHeight);
    const std::int32_t lastRow = height - 1;
    const float delta = static_cast<float>(
        imageLLastValidRow - imageRFirstValidRow);
    const float innerBegin =
        static_cast<float>(imageRFirstValidRow) + delta * 0.05F;
    const float innerEnd =
        static_cast<float>(imageLLastValidRow) - delta * 0.05F;
    const float requestedEnd = std::min(
        static_cast<float>(seamY + 55), innerEnd);
    const float beginValue = std::max(requestedEnd - 110.0F, innerBegin);
    const std::int32_t begin = std::clamp(
        static_cast<std::int32_t>(beginValue), std::int32_t{0}, lastRow);
    std::int32_t end = std::clamp(
        static_cast<std::int32_t>(std::min(beginValue + 110.0F, innerEnd)),
        std::int32_t{0}, lastRow);
    if (end <= begin) {
        // AIR 内核刻意不夹取这个修复值，因此 begin 位于末行时会得到
        // end == height。
        end = begin + 1;
    }

    const std::int32_t y = row > static_cast<std::size_t>(lastRow)
        ? lastRow
        : static_cast<std::int32_t>(row);
    if (y < begin) {
        return 0.0F;
    }
    if (y > end) {
        return 1.0F;
    }
    return static_cast<float>(y - begin) /
           static_cast<float>(end - begin);
}

float novelLinearShrinkMasterWeight(
    std::int32_t imageLLastValidRow,
    std::int32_t imageRFirstValidRow,
    std::size_t panoramaHeight,
    std::size_t row) noexcept {
    if (panoramaHeight < 2 ||
        panoramaHeight > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }

    const std::int32_t height = static_cast<std::int32_t>(panoramaHeight);
    const std::int32_t lastRow = height - 1;
    const std::int32_t delta =
        imageLLastValidRow - imageRFirstValidRow;
    const std::int32_t half = static_cast<std::int32_t>(
        static_cast<float>(delta) * 0.5F);
    const std::int32_t quarter = (delta - half) / 2;
    std::int32_t begin = std::clamp(
        imageRFirstValidRow + quarter, std::int32_t{0}, lastRow);
    std::int32_t end = std::clamp(
        imageLLastValidRow - quarter, std::int32_t{0}, lastRow);
    if (end <= begin) {
        if (begin < lastRow) {
            end = begin + 1;
        } else if (end > 0) {
            begin = end - 1;
        }
    }

    const std::int32_t lowerLimit = static_cast<std::int32_t>(
        static_cast<float>(height) * 0.35F);
    const std::int32_t upperLimit = static_cast<std::int32_t>(
        static_cast<float>(height) * 0.65F);
    const std::int32_t narrowedBegin = std::max(
        begin, std::min(lowerLimit, end - 1));
    const std::int32_t narrowedEnd = std::min(
        end, std::max(upperLimit, narrowedBegin + 1));
    const std::int32_t y = std::clamp(
        row > static_cast<std::size_t>(lastRow)
            ? lastRow
            : static_cast<std::int32_t>(row),
        narrowedBegin, narrowedEnd);
    return static_cast<float>(y - narrowedBegin) /
           static_cast<float>(narrowedEnd - narrowedBegin);
}

}  // namespace pano::recipes::studio1211
