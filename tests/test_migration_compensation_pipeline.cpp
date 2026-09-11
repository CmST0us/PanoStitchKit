// 迁移等价性对照：传统补偿一帧的编排。
//
// 这一层只有顺序与两处类型转接，算法都在别处、也都各自逐位对照过。所以这里
// 钉的是：串起来之后**整帧的输出**与旧实现逐位相同，且跨帧状态按同样的方式
// 换出去（时域滤波第二帧才生效，只跑一帧等于没测那一段）。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/pis_flow_ai_warp.hpp"

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/compensation_pipeline.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

bool sameFloat(float a, float b) {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

bool sameFloats(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameFloat(a[index], b[index])) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::printf("传统补偿一帧编排的迁移对照\n");

    // ---- 构造：几何与滤波系数 ----
    struct Geometry {
        std::size_t width;
        std::size_t height;
        std::size_t extentHeight;
    };
    // **必须是又宽又扁的条带。** extent = (width×0.038 / height) × 4 要大于 1，
    // 也就是 height < width × 0.152——这条几何约束本身就说明了输入是 DSP 统计
    // 条带，不是整幅全景。第一版拿 1920×960 这类全景尺寸来扫，八组里七组直接被
    // 拒，整个构造对照只剩拒绝路径。
    const Geometry geometries[] = {
        {1920, 240, 0},   {1920, 240, 120}, {3840, 480, 0},
        {7680, 960, 0},   {960, 120, 0},    {1280, 160, 80},
        {1920, 288, 0},   {2560, 384, 192},
        // **要有除不尽的宽高比。** 上面那几组 height×1920/width 全是整数
        // （240 或 288），向上取整与四舍五入得到同一个数，那条 ceil 测不出来。
        // 1100×160 → 279.27，两种取整分别给出 280 与 279。
        {1100, 160, 0},   {1500, 210, 0},   {900, 130, 0},
    };
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    for (const Geometry& geometry : geometries) {
        auto want = panostitchkit::initializeDjiCompensation(
            geometry.width, geometry.height, geometry.extentHeight);
        auto got = recipe::initializeCompensation(
            geometry.width, geometry.height, geometry.extentHeight);
        const std::string label = "构造 " + std::to_string(geometry.width) + "x" +
                                  std::to_string(geometry.height) + "/" +
                                  std::to_string(geometry.extentHeight);
        check(want.ok() == got.operator bool(), label + "：成败判断一致");
        if (!want.ok() || !got) {
            ++rejected;
            continue;
        }
        ++accepted;
        check(want.value().dsp_width == got.value().dspWidth &&
                  want.value().dsp_height == got.value().dspHeight,
              label + "：DSP 几何一致");
        check(want.value().options.block_width == got.value().options.blockWidth &&
                  want.value().options.render_width ==
                      got.value().options.renderWidth &&
                  sameFloat(want.value().options.masked_threshold,
                            got.value().options.maskedThreshold) &&
                  sameFloat(want.value().options.valid_threshold,
                            got.value().options.validThreshold) &&
                  sameFloat(want.value().options.curve_alpha,
                            got.value().options.curveAlpha) &&
                  sameFloat(want.value().options.extent,
                            got.value().options.extent) &&
                  want.value().options.include_dsp ==
                      got.value().options.includeDsp,
              label + "：选项逐位一致");
        check(want.value().state.centers == got.value().state.centers,
              label + "：块中心一致");
    }
    check(accepted >= 6U, "构造有足够多的组合走通");
    // 拒绝路径：extent 不大于 1、尺寸为零、尺寸超限。
    {
        const Geometry bad[] = {{0, 960, 0}, {1920, 0, 0}, {20000, 960, 0},
                                {1920, 960, 20000}, {64, 4096, 0}};
        for (const Geometry& geometry : bad) {
            auto want = panostitchkit::initializeDjiCompensation(
                geometry.width, geometry.height, geometry.extentHeight);
            auto got = recipe::initializeCompensation(
                geometry.width, geometry.height, geometry.extentHeight);
            check(want.ok() == got.operator bool(), "非法几何：成败判断一致");
            check(!got, "非法几何被拒绝");
            ++rejected;
        }
    }
    check(rejected >= 5U, "拒绝路径也被覆盖到");

    // ---- 分析：连跑两帧，时域滤波才会生效 ----
    constexpr std::size_t kWidth = 512;
    constexpr std::size_t kHeight = 64;
    auto init = recipe::initializeCompensation(kWidth, kHeight);
    auto legacyInit = panostitchkit::initializeDjiCompensation(kWidth, kHeight);
    check(init.operator bool() && legacyInit.ok(), "分析夹具：构造成功");
    if (!init || !legacyInit.ok()) {
        std::printf("\n%d 处不一致\n", failures);
        return 1;
    }
    recipe::CompensationImageState state = init.value().state;
    panostitchkit::DjiCompensationImageState legacyState = legacyInit.value().state;
    recipe::CompensationImageOptions options = init.value().options;
    panostitchkit::DjiCompensationImageOptions legacyOptions =
        legacyInit.value().options;
    // 分析图的宽度就是 DSP 宽度；夹具用小图，于是块宽也要跟着缩。
    options.blockWidth = kWidth / 64U;
    legacyOptions.block_width = kWidth / 64U;
    for (unsigned index = 0; index < 64U; ++index) {
        const auto centre = static_cast<std::int32_t>(
            index * options.blockWidth + options.blockWidth / 2U);
        state.centers[index] = centre;
        legacyState.centers[index] = centre;
    }

    pano::ImageDescriptor descriptor;
    descriptor.width = kWidth;
    descriptor.height = kHeight;
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::rgba;
    // `hasAlpha` 是**独立字段**，`channels == rgba` 不蕴含它——rgba 加
    // hasAlpha=false 表示第四通道是填充。直方图采集读的是这个字段。
    descriptor.hasAlpha = true;

    bool sawNonUnitGain = false;
    for (unsigned frame = 0; frame < 2U; ++frame) {
        auto firstAllocated = host::ImageBuffer::allocate(descriptor);
        auto secondAllocated = host::ImageBuffer::allocate(descriptor);
        auto legacyFirstAllocated = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        auto legacySecondAllocated = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        check(firstAllocated && secondAllocated && legacyFirstAllocated.ok() &&
                  legacySecondAllocated.ok(),
              "分析夹具：四块缓冲分配成功");
        if (!firstAllocated || !secondAllocated || !legacyFirstAllocated.ok() ||
            !legacySecondAllocated.ok()) {
            break;
        }
        host::ImageBuffer first = std::move(firstAllocated).value();
        host::ImageBuffer second = std::move(secondAllocated).value();
        panostitchkit::Image legacyFirst = std::move(legacyFirstAllocated).value();
        panostitchkit::Image legacySecond = std::move(legacySecondAllocated).value();

        for (std::size_t y = 0; y < kHeight; ++y) {
            std::uint8_t* firstRow = first.row(y);
            std::uint8_t* secondRow = second.row(y);
            std::uint8_t* legacyFirstRow =
                legacyFirst.pixels.data() + y * legacyFirst.row_stride;
            std::uint8_t* legacySecondRow =
                legacySecond.pixels.data() + y * legacySecond.row_stride;
            for (std::size_t x = 0; x < kWidth; ++x) {
                const double longitude = 2.0 * 3.14159265358979 *
                                         static_cast<double>(x) /
                                         static_cast<double>(kWidth);
                // **要有一段两路结构性不一致的列。** 其余列上两眼看同一处景物、
                // 只差曝光，块相似度全都 ≥0.99，于是 64 个块**全部可信**，
                // 把可信度恒置为真跑对照是 0 处失败。这一段让那几个块掉出信任区，
                // 颜色统计的掩码否决分支才走得到。
                const bool disagreeing = x >= kWidth / 8U && x < kWidth / 4U;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    // 两路看同一处景物，只差约 9% 曝光——补偿要解出来的正是这个。
                    // 帧间再加一点漂移，让时域滤波有东西可滤。
                    const double base = std::clamp(
                        118.0 +
                            54.0 * std::sin(2.0 * longitude +
                                            0.03 * static_cast<double>(y) +
                                            0.4 * frame) +
                            12.0 * static_cast<double>(channel),
                        0.0, 255.0);
                    const double secondBase =
                        disagreeing
                            ? std::clamp(240.0 -
                                             base * 0.6 +
                                             30.0 * std::cos(5.0 * longitude),
                                         0.0, 255.0)
                            : std::clamp(base * 0.91, 0.0, 255.0);
                    const auto firstValue =
                        static_cast<std::uint8_t>(std::lround(base));
                    const auto secondValue =
                        static_cast<std::uint8_t>(std::lround(secondBase));
                    firstRow[x * 4U + channel] = firstValue;
                    secondRow[x * 4U + channel] = secondValue;
                    legacyFirstRow[x * 4U + channel] = firstValue;
                    legacySecondRow[x * 4U + channel] = secondValue;
                }
                // alpha 是覆盖掩码。**重叠率要超过 95%**：颜色统计里
                // `acceptWithoutMask = blockTrusted && overlap > 0.95`，重叠不够
                // 时后半个条件恒假，块可信度那一路完全走不到——第一版留了上下各
                // 22% 的无效带，重叠只有 0.56，于是把可信度恒置为真跑对照是
                // 0 处失败。DSP 统计条带本来就取在两眼都看得到的接缝区。
                const double row = static_cast<double>(y);
                const double firstCoverage = std::clamp(
                    (static_cast<double>(kHeight) * 0.99 - row) / 1.0, 0.0, 1.0);
                const double secondCoverage = std::clamp(
                    (row - static_cast<double>(kHeight) * 0.01) / 1.0, 0.0, 1.0);
                const auto firstAlpha =
                    static_cast<std::uint8_t>(std::lround(firstCoverage * 255.0));
                const auto secondAlpha = static_cast<std::uint8_t>(
                    std::lround(secondCoverage * 255.0));
                firstRow[x * 4U + 3U] = firstAlpha;
                secondRow[x * 4U + 3U] = secondAlpha;
                legacyFirstRow[x * 4U + 3U] = firstAlpha;
                legacySecondRow[x * 4U + 3U] = secondAlpha;
            }
        }

        auto want = panostitchkit::analyzeDjiCompensationImages(
            legacyFirst.view(), legacySecond.view(), legacyState, legacyOptions);
        auto got = recipe::analyzeCompensationImages(first.span(), second.span(),
                                                     state, options);
        const std::string label = "第 " + std::to_string(frame + 1U) + " 帧";
        check(want.ok() == got.operator bool(), label + "：成败判断一致");
        if (!want.ok() || !got) break;

        check(want.value().state.centers == got.value().state.centers,
              label + "：块中心一致");
        for (unsigned eye = 0; eye < 2U; ++eye) {
            check(sameFloats(want.value().state.current_means[eye],
                             got.value().state.currentMeans[eye]),
                  label + "：当帧块均值逐位一致");
            check(sameFloats(want.value().state.history.means[eye],
                             got.value().state.history.means[eye]),
                  label + "：历史块均值逐位一致");
            check(sameFloats(want.value().state.history.normalized_histogram[eye],
                             got.value().state.history.normalizedHistogram[eye]),
                  label + "：历史归一化直方图逐位一致");
        }
        for (unsigned plane = 0; plane < 6U; ++plane) {
            check(sameFloats(want.value().state.history.gains.values[plane],
                             got.value().state.history.gains.values[plane]),
                  label + "：历史增益平面 " + std::to_string(plane) + " 逐位一致");
            check(sameFloats(want.value().frame.output.gains.values[plane],
                             got.value().frame.output.gains.values[plane]),
                  label + "：输出增益平面 " + std::to_string(plane) + " 逐位一致");
            for (float value : got.value().frame.output.gains.values[plane]) {
                if (value != 1.0F && value != 0.0F) sawNonUnitGain = true;
            }
        }
        check(want.value().state.history.gains.classes ==
                  got.value().state.history.gains.classes,
              label + "：历史块分类一致");
        check(sameFloats(want.value().state.history.similarity,
                         got.value().state.history.similarity),
              label + "：历史相似度逐位一致");
        check(want.value().state.first_frame == got.value().state.firstFrame,
              label + "：首帧标记一致");
        check(want.value().boundary.blocks.centers ==
                  got.value().boundary.blocks.centers,
              label + "：边界块中心一致");
        check(want.value().boundary.blocks.column_blocks ==
                  got.value().boundary.blocks.columnBlocks,
              label + "：逐列块归属一致");

        state = got.value().state;
        legacyState = want.value().state;
    }
    // 非空性：增益全是 1（或 0）的话整条求解链等于没测。
    check(sawNonUnitGain, "至少解出了一个非单位增益");
    check(!state.firstFrame, "两帧都跑到了（首帧标记已翻转）");

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
