// **host 与旧实现 GLES 之间还剩多少差，逐步量出来。**
//
// 板子上新链与旧实现的残差（十帧 `mse_y ≈ 16.7`，亮度 35.9 dB）降采样 4× 只掉
// 1.6 倍——**是低频的**，所以它不是编码器的量化噪声，也不是舍入。这条用例把
// AI 合成那一步里两个最大的子步各量一次，把"差多少、什么性质"钉成可证伪的断言：
//
//   * **warp**：host 与旧实现 GPU 只差**一个最低位**（5%–7% 的字节，最大步数 1）。
//     所以把 warp 搬到 GLES 上是**性能项**，不是对拍项——这一条挡住"为了对拍去
//     搬 warp"的判断。
//   * **补偿统计量的模糊**：两边是**不同的滤波器**，不是同一个滤波器的不同舍入。
//     host 那份逐位对齐 **MPS**（四抽头线性采样近似十一抽头核，中间落在
//     RGBA16Float 上），旧实现 GLES 那条是 **5×5 的显式核**。实测 40% 的字节不同、
//     最大步数 94。而这张模糊图是逐列增益求解的输入，增益是按列平滑的——**低频
//     残差的来源就是它**。
//
// 缩放那一步（crop）两边**逐位相同**，所以差异被定位在模糊上，不在重采样规则上。
//
// ## 这条用例断言"不同"，而那不是反模式
//
// 它守的是一个**判断**：谁要是把两个模糊"统一"掉，就会静默改掉其中一个平台的成片
// （与 P010/NV12 那一对同一条理由）。断言不同 + 记下量级，让那次统一必须先来改这里。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/gpu_compute.hpp"
// aiWarp / aiPrepareCompensation 只在后端的内部接口上。
#include "gpu_compute_backend.hpp"

#include "pano/platforms/host/compensation_prepare.hpp"
#include "pano/platforms/host/flow_resample.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/photometric.hpp"
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/recipes/studio1211/stitch.hpp"
#include "pano/recipes/studio1211/gles_compensation_statistics.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"

#include "gles_flip_parity.hpp"

namespace {

using namespace pano;
using pano::platforms::gles::GlesContext;
namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

constexpr std::uint32_t kSeamWidth = 3840;
constexpr std::uint32_t kSeamHeight = 384;
constexpr std::uint32_t kDspWidth = 480;
constexpr std::uint32_t kDspHeight = 48;

ImageDescriptor seamDescriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

// 高频细节 + 不全不透明的 alpha：平滑图或全不透明的 alpha 会让差异被平均掉，
// "差一个最低位"这句话因此变得平凡。
std::vector<std::uint8_t> makeSeam(std::uint32_t width, std::uint32_t height,
                                   std::mt19937& rng, unsigned bias) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 4U);
    std::uniform_int_distribution<unsigned> noise(0, 255);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t at =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            const unsigned checker = ((x / 3U + y / 2U) % 2U) == 0U ? 226U : 24U;
            pixels[at + 0U] = static_cast<std::uint8_t>((checker + bias) % 256U);
            pixels[at + 1U] = static_cast<std::uint8_t>(noise(rng));
            pixels[at + 2U] = static_cast<std::uint8_t>((x * 7U + y * 11U) % 256U);
            pixels[at + 3U] = static_cast<std::uint8_t>(x % 97U == 0U ? 0U : 255U);
        }
    }
    return pixels;
}

}  // namespace

int main() {
    std::printf("host 与旧实现 GLES 之间的残差，逐步量\n");

    auto backend = panostitchkit::internal::createGlesComputeBackend();
    if (!backend) {
        std::printf("这台机器上没有可用的 GLES 后端：%s\n",
                    backend.status().message.c_str());
        return 77;
    }
    panostitchkit::internal::GpuComputeBackendImpl& legacy = *backend.value();
    std::printf("设备：%s\n", legacy.deviceInfo().device_name.c_str());

    std::mt19937 rng(0x44495647u);  // "DIVG"
    const std::vector<std::uint8_t> first =
        makeSeam(kSeamWidth, kSeamHeight, rng, 3U);
    const std::vector<std::uint8_t> second =
        makeSeam(kSeamWidth, kSeamHeight, rng, 51U);
    const std::size_t seamRow = static_cast<std::size_t>(kSeamWidth) * 4U;
    const platforms::host::ImageSpan firstSpan{
        first.data(), seamRow, seamDescriptor(kSeamWidth, kSeamHeight)};
    const platforms::host::ImageSpan secondSpan{
        second.data(), seamRow, seamDescriptor(kSeamWidth, kSeamHeight)};
    const panostitchkit::ConstImageView firstView{
        first.data(), kSeamWidth, kSeamHeight, seamRow,
        panostitchkit::PixelFormat::bgra8};
    const panostitchkit::ConstImageView secondView{
        second.data(), kSeamWidth, kSeamHeight, seamRow,
        panostitchkit::PixelFormat::bgra8};

    // ---- 一、整个合成那一步：host 对旧实现 GPU ----
    //
    // **它排在最前面**：旧实现那一侧的 GL 错误状态是粘性的，而它那几个入口不是
    // 每一个都在结尾查一次 checkGl。先跑别的会让这一条报出上一条留下的错误，
    // 而那句话指向的是这里的上传，不是真正的出错处。
    //
    // **这是把剩下的问题一次问清楚的那条对拍。** 前三条量的是子步；这一条量的是
    // warp + 覆盖扫描 + 一次补偿分析 + 补偿融合**合起来**，两侧各走自己的后端
    // （旧实现在 GLES 上，我们在主机上）。板子上与旧实现的残差（亮度 35.9 dB）在
    // 排掉八条之后就剩这一步里的东西，而"把它搬到 GPU 上"是一次大重构——**先量，
    // 再决定**：今天已经有两条被这样推翻了（补偿统计的模糊、输入的 YUV→RGB）。
    //
    // 接缝由调用方给，两侧同一个：动态接缝的求解不在这条对拍的范围里。
    {
        constexpr std::uint32_t kFlowWidth = 480;
        constexpr std::uint32_t kFlowHeight = 48;
        std::vector<float> flowValues(
            static_cast<std::size_t>(kFlowWidth) * kFlowHeight * 2U);
        for (std::uint32_t y = 0; y < kFlowHeight; ++y) {
            for (std::uint32_t x = 0; x < kFlowWidth; ++x) {
                const std::size_t at =
                    (static_cast<std::size_t>(y) * kFlowWidth + x) * 2U;
                flowValues[at + 0U] =
                    2.75F * std::sin(0.013F * static_cast<float>(x));
                flowValues[at + 1U] =
                    1.75F * std::cos(0.009F * static_cast<float>(y));
            }
        }
        // 接缝：中间附近逐列缓变。常数一条会让"接缝位置参与了吗"无法观测。
        std::vector<std::int32_t> seam(kSeamWidth);
        for (std::uint32_t x = 0; x < kSeamWidth; ++x) {
            seam[x] = static_cast<std::int32_t>(
                kSeamHeight / 2U +
                static_cast<std::uint32_t>(8.0F *
                                          std::sin(0.002F *
                                                   static_cast<float>(x))));
        }
        const float scaleX =
            static_cast<float>(kSeamWidth) / static_cast<float>(kFlowWidth);
        const float scaleY =
            static_cast<float>(kSeamHeight) / static_cast<float>(kFlowHeight);

        // ---- 我们这一侧 ----
        auto thresholds =
            platforms::host::calculateWarpThresholds(firstSpan, secondSpan);
        platforms::host::FlowSpan alignment;
        alignment.values = flowValues.data();
        alignment.width = kFlowWidth;
        alignment.height = kFlowHeight;
        alignment.rowStride = static_cast<std::size_t>(kFlowWidth) * 2U;
        recipe::FlowWarpOptions warpOptions;
        warpOptions.scaleFactorW = scaleX;
        warpOptions.scaleFactorH = scaleY;
        check(thresholds.hasValue(), "合成：逐列阈值算出来了");
        if (thresholds) {
        auto warped = recipe::warpAiFlowAlignedPair(
            firstSpan, secondSpan, alignment, thresholds.value(), warpOptions);
        check(warped.hasValue(), "合成：host 的 warp 跑通");
        if (warped) {
            auto bounds = recipe::updateWarpedMaskBoundaries(
                warped.value().upper.span(), warped.value().lower.span(), 0.99F);
            check(bounds.hasValue(), "合成：host 的覆盖扫描跑通");
            recipe::AiCompensationSession session;
            auto analyzed = session.analyze(warped.value().upper.span(),
                                            warped.value().lower.span());
            check(analyzed.hasValue(), "合成：host 的补偿分析跑通");
            if (!bounds || !analyzed) return failures == 0 ? 0 : 1;
            auto blended = platforms::host::blendCompensatedSeam(
                warped.value().upper.span(), warped.value().lower.span(),
                bounds.value(), seam, analyzed.value().parameters,
                // 参考实现的 device_type：OQ101 传 2。
                platforms::host::CompensationDevice::keepTranslucent,
                platforms::host::studio1211CompensatedSeamBlend());
            check(blended.hasValue(), "合成：host 的补偿融合跑通");

            // ---- 旧实现那一侧（GPU） ----
            panostitchkit::FlowField legacyFlow;
            legacyFlow.width = kFlowWidth;
            legacyFlow.height = kFlowHeight;
            legacyFlow.row_stride = static_cast<std::size_t>(kFlowWidth) * 2U;
            legacyFlow.values = flowValues;
            panostitchkit::DjiAiCompensationAnalyzer analyzer;
            check(analyzer.initialize(kSeamWidth, kSeamHeight, 0).operator bool(),
                  "合成：旧实现的分析器初始化");
            auto legacyOverlap = legacy.aiOverlap(
                firstView, secondView, legacyFlow, seam, scaleX, scaleY,
                analyzer, /*device_type=*/2, /*use_lsc=*/false);
            check(legacyOverlap.operator bool(),
                  std::string{"合成：旧实现 GPU 那条跑通"} +
                      (legacyOverlap ? std::string{}
                                     : " " + legacyOverlap.status().message));
            if (blended && legacyOverlap) {
                const panostitchkit::Image& want =
                    legacyOverlap.value().blended.image;
                const platforms::host::ImageBuffer& got = blended.value();
                check(want.width == kSeamWidth && want.height == kSeamHeight,
                      "合成：旧实现交回来的尺寸符合请求");
                if (want.width == kSeamWidth && want.height == kSeamHeight) {
                    const psk_test::FlipParity parity =
                        psk_test::compareRowsBytes(
                            want.pixels.data(), want.row_stride,
                            got.pixels.data(), got.rowStride, kSeamHeight,
                            seamRow);
                    psk_test::printParity("合成整步", parity);
                    // **这一条只记录量级，不断言相等。** 两侧的后端不同（融合在
                    // GLES 上对在主机上），跨后端不保证逐位相同——但"差多少"决定
                    // 要不要为它做那次重构，所以它必须被量着。上限定得宽：真正的
                    // 结构错误（接缝接反、补偿没应用、两眼换位）会差得远超它。
                    check(parity.fraction() < 0.90,
                          "合成整步：不同的比例不到 90%（结构没错）");
                }
            }
        }
        }
    }

    // ---- 二、warp：只差一个最低位 ----
    {
        constexpr std::uint32_t kFlowWidth = 480;
        constexpr std::uint32_t kFlowHeight = 48;
        std::vector<float> flowValues(
            static_cast<std::size_t>(kFlowWidth) * kFlowHeight * 2U);
        for (std::uint32_t y = 0; y < kFlowHeight; ++y) {
            for (std::uint32_t x = 0; x < kFlowWidth; ++x) {
                const std::size_t at =
                    (static_cast<std::size_t>(y) * kFlowWidth + x) * 2U;
                flowValues[at + 0U] =
                    3.5F * std::sin(0.017F * static_cast<float>(x)) +
                    0.25F * static_cast<float>(y % 7U);
                flowValues[at + 1U] =
                    2.25F * std::cos(0.011F * static_cast<float>(y)) -
                    0.05F * static_cast<float>(x % 5U);
            }
        }
        auto thresholds =
            platforms::host::calculateWarpThresholds(firstSpan, secondSpan);
        check(thresholds.hasValue(), "warp：逐列阈值算出来了");
        if (thresholds) {
            platforms::host::FlowSpan alignment;
            alignment.values = flowValues.data();
            alignment.width = kFlowWidth;
            alignment.height = kFlowHeight;
            alignment.rowStride = static_cast<std::size_t>(kFlowWidth) * 2U;
            recipe::FlowWarpOptions options;
            options.scaleFactorW =
                static_cast<float>(kSeamWidth) / static_cast<float>(kFlowWidth);
            options.scaleFactorH =
                static_cast<float>(kSeamHeight) / static_cast<float>(kFlowHeight);
            auto hostWarped = recipe::warpAiFlowAlignedPair(
                firstSpan, secondSpan, alignment, thresholds.value(), options);
            check(hostWarped.hasValue(), "warp：host 那条跑通");

            panostitchkit::FlowField legacyFlow;
            legacyFlow.width = kFlowWidth;
            legacyFlow.height = kFlowHeight;
            legacyFlow.row_stride = static_cast<std::size_t>(kFlowWidth) * 2U;
            legacyFlow.values = flowValues;
            // **`manual_flow=false` 是产品那条路**：流场由驱动采样，不是精确的
            // Metal 双线性仿真。传 true 量的就不是产品在做的事。
            auto legacyWarped = legacy.aiWarp(
                firstView, secondView, legacyFlow, thresholds.value(),
                kSeamWidth, kSeamHeight, options.scaleFactorW,
                options.scaleFactorH, /*manual_flow=*/false);
            check(legacyWarped.operator bool(), "warp：旧实现 GPU 那条跑通");
            if (hostWarped && legacyWarped) {
                for (unsigned eye = 0; eye < 2U; ++eye) {
                    const platforms::host::ImageBuffer& got =
                        eye == 0U ? hostWarped.value().upper
                                  : hostWarped.value().lower;
                    const psk_test::FlipParity parity =
                        psk_test::compareRowsBytes(
                            legacyWarped.value()[eye].pixels.data(),
                            legacyWarped.value()[eye].row_stride,
                            got.pixels.data(), got.rowStride, kSeamHeight,
                            seamRow);
                    psk_test::printParity(
                        (std::string{"warp eye "} + std::to_string(eye)).c_str(),
                        parity);
                    // **每一处不同都只差一步。** 这一条承重：它说明把 warp 搬到
                    // GLES 上是性能项而不是对拍项。真的结构差异（采样规则不同、
                    // 阈值接反、流场缩放错）都会差得远不止一步。
                    check(parity.beyondOneStep == 0U,
                          std::string{"warp eye "} + std::to_string(eye) +
                              "：每一处不同都只差一个最低位");
                    check(parity.fraction() < 0.15,
                          std::string{"warp eye "} + std::to_string(eye) +
                              "：不同的比例不到 15%");
                    // 非空性：真的有不同，否则上面两条由"完全相同"平凡满足，
                    // 而那会让"搬到 GLES 上没有收益"变成一句没有依据的话。
                    check(parity.differing != 0U,
                          std::string{"warp eye "} + std::to_string(eye) +
                              "：确实有不同（否则两条断言是平凡的）");
                }
            }
        }
    }

    // ---- 三、补偿统计量：缩放相同，模糊是**两个不同的滤波器** ----
    {
        auto hostPrepared = platforms::host::prepareCompensationImages(
            firstSpan, secondSpan, 0U, kSeamHeight, kDspWidth, kDspHeight);
        check(hostPrepared.hasValue(), "补偿前置：host 那条跑通");
        auto legacyPrepared = legacy.aiPrepareCompensation(
            firstView, secondView, kDspWidth, kDspHeight, true);
        check(legacyPrepared.operator bool(), "补偿前置：旧实现 GPU 那条跑通");
        if (hostPrepared && legacyPrepared) {
            const std::size_t dspRow = static_cast<std::size_t>(kDspWidth) * 4U;
            for (unsigned eye = 0; eye < 2U; ++eye) {
                const psk_test::FlipParity cropped = psk_test::compareRowsBytes(
                    legacyPrepared.value().cropped[eye].pixels.data(),
                    legacyPrepared.value().cropped[eye].row_stride,
                    hostPrepared.value().cropped[eye].pixels.data(),
                    hostPrepared.value().cropped[eye].rowStride, kDspHeight,
                    dspRow);
                psk_test::printParity(
                    (std::string{"补偿前置 crop eye "} + std::to_string(eye))
                        .c_str(),
                    cropped);
                // 缩放规则两边**相同**。这一条把差异定位在模糊上——没有它，
                // "模糊不同"可以由"缩放就已经不同了"解释。
                check(cropped.identical(),
                      std::string{"补偿前置 crop eye "} + std::to_string(eye) +
                          "：缩放那一步逐字节相同");

                const psk_test::FlipParity blurred = psk_test::compareRowsBytes(
                    legacyPrepared.value().statistics[eye].pixels.data(),
                    legacyPrepared.value().statistics[eye].row_stride,
                    hostPrepared.value().statistics[eye].pixels.data(),
                    hostPrepared.value().statistics[eye].rowStride, kDspHeight,
                    dspRow);
                psk_test::printParity(
                    (std::string{"补偿前置 blur eye "} + std::to_string(eye))
                        .c_str(),
                    blurred);
                // **两个不同的滤波器，不是同一个的不同舍入。** 谁要是把它们
                // "统一"掉，就会静默改掉其中一个平台的成片。
                check(blurred.maxStep > 8,
                      std::string{"补偿前置 blur eye "} + std::to_string(eye) +
                          "：差得远不止舍入（最大步数 > 8）");
                check(blurred.fraction() > 0.1,
                      std::string{"补偿前置 blur eye "} + std::to_string(eye) +
                          "：不同的比例超过 10%");
            }
        }
    }

    // ---- 四、GLES 那一份前置与旧实现 GPU 逐字节相同 ----
    //
    // 上面第二条说的是"host 与旧实现 GLES 是两个滤波器"。那件事的修法是给补偿
    // 统计量的前置立一个口，并在有 GLES 的机器上注入 GLES 那一份
    // （`gles_compensation_statistics.hpp`）。这一条钉住那一份。
    //
    // **不裁剪那一支**：`aiPrepareCompensation` 是唯一可比的公开入口，而它不收
    // ROI。带 ROI 的那一支没有可比的旧实现入口（产品那条要驻留的 warp 纹理），
    // 所以行序约定只能推导 + 端到端验证——行序反了会让统计图上下颠倒，成片上的
    // 残差会**变大**而不是变小，那就是它的检验。
    {
        GlesContext context;
        if (Status ready = context.initialize(); !ready) {
            std::printf("新 provider 无法建立 GLES 上下文：%s\n",
                        std::move(ready).error().message().c_str());
            return 1;
        }
        auto statistics = recipe::makeGlesCompensationStatistics(context);
        check(statistics != nullptr, "GLES 前置：口建起来了");
        auto glesPrepared = statistics->prepare(firstSpan, secondSpan, 0U,
                                               kSeamHeight, kDspWidth,
                                               kDspHeight);
        check(glesPrepared.hasValue(), "GLES 前置：跑通");
        // 旧实现那一侧要**在它自己的上下文里**再跑一次：上面第二条跑完之后当前
        // 上下文是新 provider 的，而旧实现的每个入口自己会 makeCurrent。
        auto legacyPrepared = legacy.aiPrepareCompensation(
            firstView, secondView, kDspWidth, kDspHeight, true);
        check(legacyPrepared.operator bool(), "GLES 前置：旧实现那条再跑一次");
        if (glesPrepared && legacyPrepared) {
            const std::size_t dspRow = static_cast<std::size_t>(kDspWidth) * 4U;
            for (unsigned eye = 0; eye < 2U; ++eye) {
                const psk_test::FlipParity cropped = psk_test::compareRowsBytes(
                    legacyPrepared.value().cropped[eye].pixels.data(),
                    legacyPrepared.value().cropped[eye].row_stride,
                    glesPrepared.value().cropped[eye].pixels.data(),
                    glesPrepared.value().cropped[eye].rowStride, kDspHeight,
                    dspRow);
                psk_test::printParity(
                    (std::string{"GLES 前置 crop eye "} + std::to_string(eye))
                        .c_str(),
                    cropped);
                check(cropped.identical(),
                      std::string{"GLES 前置 crop eye "} + std::to_string(eye) +
                          "：与旧实现逐字节相同");
                const psk_test::FlipParity blurred = psk_test::compareRowsBytes(
                    legacyPrepared.value().statistics[eye].pixels.data(),
                    legacyPrepared.value().statistics[eye].row_stride,
                    glesPrepared.value().statistics[eye].pixels.data(),
                    glesPrepared.value().statistics[eye].rowStride, kDspHeight,
                    dspRow);
                psk_test::printParity(
                    (std::string{"GLES 前置 blur eye "} + std::to_string(eye))
                        .c_str(),
                    blurred);
                // **这一条是这次修法的全部依据**：GLES 那一份的模糊与旧实现
                // GPU 那条逐字节相同，而 host 那份（第二条）差 40% 的字节。
                check(blurred.identical(),
                      std::string{"GLES 前置 blur eye "} + std::to_string(eye) +
                          "：与旧实现逐字节相同");
            }
        }
    }

    std::printf("\n%s\n", failures == 0 ? "全部符合预期" : "有不符合预期的");
    return failures == 0 ? 0 : 1;
}
