// 把 AI 光流拆成三步之后，它还是同一条路吗。
//
// `estimateAiFlow` 是一次函数调用里的三件事：降采样 → 推理 → 后处理。拆开是
// 为了让中间那一步能落到 NPU 上，而**拆分只有在逐位相同的时候才是拆分**——差
// 一点就是换了一条数值链，而那不会报错，只会让成片和以前不一样。
//
// 所以这里不比"接近"，比每一个 float 的位型。会变的东西一共三处，每一处都
// 单独钉：裁到产品网格、放大回 seam 尺寸、逐列阈值读哪张图。
//
// 时序那一路单独跑一遍：它是唯一要 motion 图的地方，也是唯一有跨帧状态的地方。
// 不跑它的话 motion 这一路的形参接没接对根本观察不到。
//
// ## 一个已证明的等价变异
//
// 把便捷入口里的两张 motion 图接反，这个用例不会红——而那**不是漏测**。时序
// 滤波对两张 motion 图的唯一用法是 `max(d(first), d(second))`，`max` 可交换；
// 状态里存的也是同一对（同样被换了序），所以之后每一帧仍然成对。没有任何输入
// 能区分两者。这是证明，不是"试了几个输入没发现"。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pano/recipes/studio1211/ai_flow.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::studio1211;
using pano::platforms::host::ImageBuffer;
using pano::platforms::host::ImageSpan;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

// seam 的比例要让产品网格**小于**模型网格，否则"裁到网格"那一步什么也不做，
// 它的变异就是惰性的。10:1 的 seam 给出 480×48（正是模型网格本身），所以这里
// 取 5:1：960×192 → 240×48。这一条下面还有一条断言在守着。
constexpr std::uint32_t kSeamWidth = 960;
constexpr std::uint32_t kSeamHeight = 192;

ImageBuffer makeSeam(std::uint32_t shift, bool holeAtBottom) {
    ImageDescriptor descriptor;
    descriptor.width = kSeamWidth;
    descriptor.height = kSeamHeight;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, kSeamWidth, kSeamHeight};
    auto allocated = ImageBuffer::allocate(descriptor);
    ImageBuffer image = std::move(allocated).value();
    for (std::uint32_t y = 0; y < kSeamHeight; ++y) {
        std::uint8_t* row = image.pixels.data() +
            static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            const std::uint32_t u = x + shift;
            const std::uint8_t base = static_cast<std::uint8_t>(
                (u * 7U + y * 13U + (u / 29U) * 31U) % 251U);
            row[x * 4U + 0U] = base;
            row[x * 4U + 1U] = static_cast<std::uint8_t>(255U - base);
            row[x * 4U + 2U] = static_cast<std::uint8_t>((base * 3U) % 256U);
            // **两张图的无效区在相反的一端。** 逐列阈值正是从一端找无效像素
            // 算出来的；两张都处处有效时那一步恒等，它的变异就成了惰性的。
            const bool invalid = holeAtBottom
                ? (y + 8U >= kSeamHeight && (x / 64U) % 3U == 0U)
                : (y < 8U && (x / 64U) % 3U == 0U);
            row[x * 4U + 3U] = invalid ? 0U : 255U;
        }
    }
    return image;
}

bool sameFlow(const platforms::host::FlowBuffer& a,
              const platforms::host::FlowBuffer& b) {
    if (a.width != b.width || a.height != b.height ||
        a.rowStride != b.rowStride || a.values.size() != b.values.size()) {
        return false;
    }
    return std::memcmp(a.values.data(), b.values.data(),
                       a.values.size() * sizeof(float)) == 0;
}

bool anyNonZero(const platforms::host::FlowBuffer& flow) {
    for (float value : flow.values) {
        if (value != 0.0F) return true;
    }
    return false;
}

void compare(const AiFlowResult& reference, const AiFlowResult& split,
             const std::string& label) {
    // **非空性守卫。** 两条全零的流场"逐位相同"，而那什么都没证明。
    check(anyNonZero(reference.alignmentGrid),
          label + "：参考的对齐流场不是全零");
    check(sameFlow(reference.modelOutput.firstToSecond,
                   split.modelOutput.firstToSecond) &&
              sameFlow(reference.modelOutput.secondToFirst,
                       split.modelOutput.secondToFirst),
          label + "：模型输出逐位相同");
    check(sameFlow(reference.firstToSecondGrid, split.firstToSecondGrid) &&
              sameFlow(reference.secondToFirstGrid, split.secondToFirstGrid),
          label + "：裁到产品网格的方向流逐位相同");
    check(sameFlow(reference.alignmentGrid, split.alignmentGrid),
          label + "：网格上的对齐流场逐位相同");
    check(sameFlow(reference.firstToSecond, split.firstToSecond) &&
              sameFlow(reference.secondToFirst, split.secondToFirst),
          label + "：放大回 seam 尺寸的方向流逐位相同");
    check(sameFlow(reference.alignment, split.alignment),
          label + "：放大回 seam 尺寸的对齐流场逐位相同");
    check(reference.computationWidth == split.computationWidth &&
              reference.computationHeight == split.computationHeight,
          label + "：产品网格尺寸相同");
    check(reference.flowScaleW == split.flowScaleW &&
              reference.flowScaleH == split.flowScaleH,
          label + "：位移缩放相同");
    // 逐列阈值读的是整张 seam，不是 motion 图——compose 那一侧不经过 prepare，
    // 所以它必须自己把 seam 规范化一遍。这一条钉的就是那一步。
    check(reference.flowThresholds == split.flowThresholds,
          label + "：逐列阈值逐位相同");
    bool thresholdVaries = false;
    for (std::size_t at = 1; at < reference.flowThresholds.size(); ++at) {
        if (reference.flowThresholds[at] != reference.flowThresholds[0]) {
            thresholdVaries = true;
            break;
        }
    }
    check(thresholdVaries, label + "：逐列阈值确实逐列不同（非空性守卫）");
}

}  // namespace

int main() {
    std::printf("AI 光流拆成三步之后的等价性\n");

    const ImageBuffer first = makeSeam(0U, false);
    const ImageBuffer second = makeSeam(6U, true);
    const ImageSpan firstSpan = first.span();
    const ImageSpan secondSpan = second.span();

    auto size = aiFlowComputationSize(kSeamWidth, kSeamHeight);
    if (!size) {
        std::printf("  [FAIL] 算不出产品网格尺寸\n");
        return 1;
    }
    const std::size_t motionWidth = size.value().first;
    const std::size_t motionHeight = size.value().second;
    std::printf("  产品网格 %zux%zu\n", motionWidth, motionHeight);
    // 这个尺寸必须**不等于**模型网格，否则"裁到网格"那一步什么也不做，
    // 它的变异就是惰性的。
    check(motionWidth < kAiFlowOutputWidth,
          "产品网格比模型网格窄（裁剪与放大两步真的有事做）");

    // ---- 四步与三步给出同一批中间产物 ----
    //
    // prepare 再拆成 "model 图" 与 "motion 图" 两步，是因为它们尺寸不同、
    // 属于两个 stage。拆开之后**必须**与 `prepareAiFlowInputs` 逐位相同，
    // 否则 stage 图上跑出来的就不是这条链。
    {
        auto together = prepareAiFlowInputs(firstSpan, secondSpan, motionWidth,
                                            motionHeight, false);
        auto modelOnly = prepareAiFlowModelInputs(firstSpan, secondSpan, false);
        if (!together || !modelOnly) {
            std::printf("  [FAIL] 降采样失败\n");
            return 1;
        }
        const auto sameImage = [](const ImageBuffer& a, const ImageBuffer& b) {
            if (a.descriptor.width != b.descriptor.width ||
                a.descriptor.height != b.descriptor.height ||
                a.rowStride != b.rowStride ||
                a.pixels.size() != b.pixels.size()) {
                return false;
            }
            return std::memcmp(a.pixels.data(), b.pixels.data(),
                               a.pixels.size()) == 0;
        };
        check(sameImage(together.value().firstModel, modelOnly.value().firstModel) &&
                  sameImage(together.value().secondModel,
                            modelOnly.value().secondModel),
              "只要 model 图的那一步与合在一起时逐位相同");
        auto firstMotion = resampleAiFlowMotion(
            modelOnly.value().firstModel.span(), motionWidth, motionHeight);
        auto secondMotion = resampleAiFlowMotion(
            modelOnly.value().secondModel.span(), motionWidth, motionHeight);
        if (!firstMotion || !secondMotion) {
            std::printf("  [FAIL] motion 重采样失败\n");
            return 1;
        }
        check(sameImage(together.value().firstMotion, firstMotion.value()) &&
                  sameImage(together.value().secondMotion, secondMotion.value()),
              "单独算的 motion 图与合在一起时逐位相同");
        // **非空性守卫**：两张全黑的图也"逐位相同"。
        bool varies = false;
        for (std::uint8_t byte : firstMotion.value().pixels) {
            if (byte != firstMotion.value().pixels[0]) { varies = true; break; }
        }
        check(varies, "motion 图不是一片常数");
        check(modelOnly.value().firstModel.descriptor.width == kAiFlowInputWidth &&
                  modelOnly.value().firstModel.descriptor.height ==
                      kAiFlowInputHeight,
              "model 图是模型的固定尺寸");
        check(firstMotion.value().descriptor.width == motionWidth &&
                  firstMotion.value().descriptor.height == motionHeight,
              "motion 图在产品网格上");
    }

    // ---- 不带时序 ----
    {
        auto reference = estimateAiFlow(firstSpan, secondSpan, {}, nullptr);
        if (!reference) {
            std::printf("  [FAIL] 参考路径失败：%s\n",
                        reference.error().message().c_str());
            return 1;
        }
        auto prepared = prepareAiFlowInputs(firstSpan, secondSpan, motionWidth,
                                            motionHeight, false);
        if (!prepared) {
            std::printf("  [FAIL] 降采样失败：%s\n",
                        prepared.error().message().c_str());
            return 1;
        }
        auto model = runAiFlowModel(prepared.value().firstModel.span(),
                                    prepared.value().secondModel.span());
        if (!model) {
            std::printf("  [FAIL] 推理失败：%s\n",
                        model.error().message().c_str());
            return 1;
        }
        auto split = composeAiFlow(firstSpan, secondSpan,
                                   prepared.value().firstMotion.span(),
                                   prepared.value().secondMotion.span(),
                                   model.value(), {}, nullptr);
        if (!split) {
            std::printf("  [FAIL] 后处理失败：%s\n",
                        split.error().message().c_str());
            return 1;
        }
        compare(reference.value(), split.value(), "无时序");
        AiFlowOptions compactOptions;
        compactOptions.materializeDiagnosticFlows = false;
        auto compact = composeAiFlow(firstSpan, secondSpan,
            prepared.value().firstMotion.span(), prepared.value().secondMotion.span(),
            model.value(), compactOptions, nullptr);
        check(bool(compact), "compact flow succeeds");
        if (!compact) return 1;
        check(compact.value().alignment.values.empty() &&
              compact.value().firstToSecond.values.empty() &&
              compact.value().secondToFirst.values.empty(), "no diagnostic full-size allocations");
        check(compact.value().sourceWidth == kSeamWidth &&
              compact.value().sourceHeight == kSeamHeight, "compact source geometry retained");
        check(sameFlow(compact.value().alignmentGrid, split.value().alignmentGrid) &&
              compact.value().flowThresholds == split.value().flowThresholds,
              "compact render inputs are exact");
        auto a = warpAiFlowAlignedPair(firstSpan, secondSpan, split.value());
        auto b = warpAiFlowAlignedPair(firstSpan, secondSpan, compact.value());
        check(a && b && a.value().upper.pixels == b.value().upper.pixels &&
              a.value().lower.pixels == b.value().lower.pixels,
              "compact and diagnostic flows render identical pixels");

    }

    // ---- 带时序：两帧 ----
    //
    // 时序状态是**跨帧**的，所以两条路必须各自有一个状态、各跑两帧。只跑一帧
    // 的话首帧只是缓存，时序项一次都没被应用，这一半就是空跑。
    {
        AiTemporalState referenceState;
        AiTemporalState splitState;
        AiTemporalState geometryState;
        const ImageBuffer moved = makeSeam(11U, true);
        const ImageSpan movedSpan = moved.span();
        const ImageSpan* frames[2] = {&secondSpan, &movedSpan};

        AiFlowResult reference;
        AiFlowResult split;
        for (int frame = 0; frame < 2; ++frame) {
            auto referenceFrame = estimateAiFlow(firstSpan, *frames[frame], {},
                                                 &referenceState);
            if (!referenceFrame) {
                std::printf("  [FAIL] 带时序的参考路径第 %d 帧失败\n", frame);
                return 1;
            }
            reference = std::move(referenceFrame).value();

            auto prepared = prepareAiFlowInputs(firstSpan, *frames[frame],
                                                motionWidth, motionHeight, false);
            if (!prepared) return 1;
            auto model = runAiFlowModel(prepared.value().firstModel.span(),
                                        prepared.value().secondModel.span());
            if (!model) return 1;
            auto splitFrame = composeAiFlow(
                firstSpan, *frames[frame], prepared.value().firstMotion.span(),
                prepared.value().secondMotion.span(), model.value(), {},
                &splitState);
            if (!splitFrame) {
                std::printf("  [FAIL] 带时序的拆分路径第 %d 帧失败：%s\n", frame,
                            splitFrame.error().message().c_str());
                return 1;
            }
            auto geometryFrame = composeAiFlowWithThresholds(firstSpan.descriptor.width,
                firstSpan.descriptor.height, prepared.value().firstMotion.span(),
                prepared.value().secondMotion.span(), model.value(), reference.flowThresholds,
                {}, &geometryState);
            if (!geometryFrame) return 1;
            compare(reference, geometryFrame.value(), "GPU geometry-only flow composition");
            auto invalid = composeAiFlowWithThresholds(firstSpan.descriptor.width,
                firstSpan.descriptor.height, {}, {}, model.value(), {}, {}, nullptr);
            if (invalid) {std::puts("empty thresholds accepted"); return 1;}
            split = std::move(splitFrame).value();
        }
        compare(reference, split, "带时序第二帧");
    }

    // ---- motion 几何对不上时如实拒绝 ----
    //
    // 这条只在有时序状态时才走得到：没有状态时 motion 根本不被读。拦住它的是
    // `applyAiTemporalFilterFromViews`——motion 必须与融合流同尺寸，而融合流就
    // 在产品网格上。`composeAiFlow` 里一度另加了一条一模一样的前置检查，变异
    // 测试当场指出它是惰性的，已经删掉。
    {
        auto prepared = prepareAiFlowInputs(firstSpan, secondSpan, motionWidth,
                                            motionHeight, false);
        if (!prepared) return 1;
        auto model = runAiFlowModel(prepared.value().firstModel.span(),
                                    prepared.value().secondModel.span());
        if (!model) return 1;
        AiTemporalState state;
        // 拿模型输入（960×96）冒充 motion 图：尺寸不对。
        auto refused = composeAiFlow(firstSpan, secondSpan,
                                     prepared.value().firstModel.span(),
                                     prepared.value().secondModel.span(),
                                     model.value(), {}, &state);
        check(!refused, "motion 图不在产品网格上时被拒绝");

        // 没有时序状态时同一对输入是合法的——证明上面那条拒绝确实来自
        // motion 的几何校验，而不是别的什么把它拦下了。
        auto accepted = composeAiFlow(firstSpan, secondSpan,
                                      prepared.value().firstModel.span(),
                                      prepared.value().secondModel.span(),
                                      model.value(), {}, nullptr);
        check(accepted.hasValue(),
              "没有时序状态时同一对输入被接受（拒绝确实来自 motion 校验）");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
