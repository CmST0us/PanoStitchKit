// HighPrecision 光流输入状态的**逐位对照**。
//
// 这一块没有浮点运算，全是形状与搬运——所以对照要盯的是**搬运的方向**：
// 滑窗推错方向、上下文没清零、is_first_frame 反了，都不会报错，只会让模型看到
// 一份看起来正常但时间错乱的输入。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/recipes/highprecision/temporal.hpp"
#include "panostitchkit/high_precision_temporal.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

namespace recipe = pano::recipes::highprecision;

constexpr std::size_t kSizes[] = {
    2U * 192U * 6U * 48U, 2U * 192U * 6U * 48U,
    2U * 192U * 12U * 96U, 2U * 192U * 12U * 96U};
constexpr std::size_t kFlowSize = 2U * 96U * 768U;

// 每个尺度、每一帧都给一个**可区分的**填充值。滑窗推错方向时，末位上的值
// 会是另一帧的——常数填充的话那完全看不出来。
std::vector<float> makeFeature(std::size_t size, float seed) {
    std::vector<float> data(size);
    for (std::size_t i = 0; i < size; ++i) {
        data[i] = seed + static_cast<float>(i % 97U) * 0.25F;
    }
    return data;
}

recipe::Features makeFeatures(float seed) {
    recipe::Features features;
    for (unsigned f = 0; f < 4U; ++f) {
        features[f] = makeFeature(kSizes[f], seed + static_cast<float>(f));
    }
    return features;
}

panostitchkit::DjiHighPrecisionFeatures toLegacy(
    const recipe::Features& features) {
    panostitchkit::DjiHighPrecisionFeatures legacy;
    for (unsigned f = 0; f < 4U; ++f) legacy[f] = features[f];
    return legacy;
}

bool sameVector(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
        (a.empty() ||
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool sameInputs(const recipe::FlowInputs& fresh,
                const panostitchkit::DjiHighPrecisionFlowInputs& legacy) {
    for (unsigned f = 0; f < 4U; ++f) {
        for (unsigned t = 0; t < 3U; ++t) {
            if (!sameVector(fresh.features[f][t], legacy.features[f][t])) {
                return false;
            }
        }
    }
    for (unsigned i = 0; i < 2U; ++i) {
        if (!sameVector(fresh.previousFlow[i], legacy.previous_flow[i])) {
            return false;
        }
        if (!sameVector(fresh.iterationContext[i], legacy.iteration_context[i])) {
            return false;
        }
    }
    return fresh.isFirstFrame == legacy.is_first_frame;
}

}  // namespace

int main() {
    std::printf("HighPrecision 光流输入状态的迁移对照\n");

    const recipe::Features first = makeFeatures(1.0F);
    const recipe::Features second = makeFeatures(100.0F);
    const recipe::Features third = makeFeatures(200.0F);

    // 第一帧：没有历史。
    auto freshFirst = recipe::prepareFlowInputs(first);
    auto legacyFirst =
        panostitchkit::prepareDjiHighPrecisionFlowInputs(toLegacy(first));
    check(freshFirst.hasValue() && legacyFirst.operator bool(), "第一帧两侧都成功");
    if (!freshFirst || !legacyFirst) return 1;
    check(sameInputs(freshFirst.value(), legacyFirst.value()),
          "第一帧：逐位相同");
    check(freshFirst.value().isFirstFrame == 1.0F, "第一帧标志是 1");
    // 非空转守卫：第一帧的三个槽位都是当前帧，所以它们必须彼此相同**而且
    // 不是空的**——否则"相同"可以由"两边都是空 vector"满足。
    check(!freshFirst.value().features[0][0].empty(), "特征不是空的");

    // **模型写过迭代上下文之后，下一帧必须把它清零。**
    //
    // 不这么造夹具的话这一条验不出来：`prepareFlowInputs` 产出的上下文本来就
    // 是全零，"沿用上一帧"与"清零"结果相同。真实流程里模型会往里写，所以这里
    // 照着填非零值。
    for (std::vector<float>& context : freshFirst.value().iterationContext) {
        for (std::size_t i = 0; i < context.size(); ++i) {
            context[i] = 1.0F + static_cast<float>(i % 13U);
        }
    }
    for (unsigned i = 0; i < 2U; ++i) {
        legacyFirst.value().iteration_context[i] =
            freshFirst.value().iterationContext[i];
    }

    // 第二帧：有历史。滑窗必须把当前帧放在**末位**。
    auto freshFlows = recipe::Flows{std::vector<float>(kFlowSize, 0.5F),
                                    std::vector<float>(kFlowSize, -0.25F)};
    panostitchkit::DjiHighPrecisionFlows legacyFlows{freshFlows[0],
                                                     freshFlows[1]};
    auto freshSecond =
        recipe::prepareFlowInputs(second, &freshFirst.value(), &freshFlows);
    auto legacySecond = panostitchkit::prepareDjiHighPrecisionFlowInputs(
        toLegacy(second), &legacyFirst.value(), &legacyFlows);
    check(freshSecond.hasValue() && legacySecond.operator bool(), "第二帧两侧都成功");
    if (!freshSecond || !legacySecond) return 1;
    check(sameInputs(freshSecond.value(), legacySecond.value()),
          "第二帧：逐位相同");
    check(freshSecond.value().isFirstFrame == 0.0F, "第二帧标志是 0");
    // 上一帧的上下文被模型写满了非零值，这一帧必须是全零。
    {
        bool allZero = true;
        for (const std::vector<float>& context :
             freshSecond.value().iterationContext) {
            if (context.empty()) { allZero = false; break; }
            for (float value : context) {
                if (value != 0.0F) { allZero = false; break; }
            }
            if (!allZero) break;
        }
        check(allZero, "迭代上下文每帧清零（不沿用上一帧模型写的内容）");
    }
    // **方向判据。** 末位必须是当前帧；前两位来自上一帧的第 1、2 位。
    check(sameVector(freshSecond.value().features[0][2], second[0]),
          "当前帧落在末位（滑窗方向没写反）");

    // 第三帧：滑窗真的滚起来之后，最旧的那一帧应当掉出去。
    auto freshThird =
        recipe::prepareFlowInputs(third, &freshSecond.value(), &freshFlows);
    auto legacyThird = panostitchkit::prepareDjiHighPrecisionFlowInputs(
        toLegacy(third), &legacySecond.value(), &legacyFlows);
    check(freshThird.hasValue() && legacyThird.operator bool(), "第三帧两侧都成功");
    if (freshThird && legacyThird) {
        check(sameInputs(freshThird.value(), legacyThird.value()),
              "第三帧：逐位相同");
        check(sameVector(freshThird.value().features[0][2], third[0]),
              "第三帧的末位是第三帧");
        check(sameVector(freshThird.value().features[0][1], second[0]),
              "中间那位是第二帧（最旧的掉出去了）");
    }

    // 只给一半历史：两侧都要拒绝。
    check(!recipe::prepareFlowInputs(second, &freshFirst.value(), nullptr) &&
              !panostitchkit::prepareDjiHighPrecisionFlowInputs(
                  toLegacy(second), &legacyFirst.value(), nullptr),
          "只给上一帧输入、不给结果：两侧都拒绝");

    // 形状不符：两侧都要拒绝。
    {
        recipe::Features wrong = first;
        wrong[2].resize(kSizes[2] - 1U);
        check(!recipe::prepareFlowInputs(wrong) &&
                  !panostitchkit::prepareDjiHighPrecisionFlowInputs(
                      toLegacy(wrong)),
              "特征形状不符：两侧都拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
