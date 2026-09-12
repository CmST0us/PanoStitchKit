// 迁移等价性对照：AI 重叠那一帧的补偿分析。
//
// 这是 CPST 这条链上**最后一段没有被对照过的**：此前
// `sdk.migration_compensation_pipeline` 比的是常规分析本身（喂已经准备好的 DSP
// 统计条带），`sdk.migration_column_compensation` 比的是求解结果 → 七张表的映射，
// `sdk.migration_edge_compensation` 比的是边缘那条。中间"从两张渲染尺寸的 warp
// 图出发，裁重叠窗口、缩到 DSP 网格、两条分析各跑一次、再组装成融合参数与七张表"
// 这一整段谁都没比过——而它正是产品每帧真的走的那一段
// （`DjiAiOverlapStitcher::process` → `processAndBlend` → `processForRender`）。
//
// **两个产物都要比。** 只比七张表会漏掉融合参数（逐行 alpha、交错列增益、边缘
// 增益），而那三组缓冲决定的是接缝上的颜色；只比融合参数会漏掉七张表，而那七张
// 决定的是柱面全幅的颜色。它们来自同一次分析，所以这里一次跑完、两边都比。
//
// ## 反向验证
//
// 八处变异，七处被抓住：重叠窗口不居中、边缘增益两只眼接反、交错列增益两只眼
// 接反、用裁剪图而不是模糊图喂分析、ROI 不取偶、逐行 alpha 取 secondary 曲线、
// 常规那一侧传整幅高度而不是重叠窗口（这一条原本漏掉，补上 DSP 网格核对之后
// 被抓住）。
//
// 漏掉的一处是 `includeDsp` 翻成 false，**可证等价**：它只决定要不要填与滤
// `columns.dsp`，而本文件比的两个产物都不读那四个缓冲。理由写在
// `compensation_pipeline.hpp` 里 `create()` 的抬头。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/edge_compensation.hpp"
#include "panostitchkit/image.hpp"

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
namespace host = pano::platforms::host;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 24) std::printf("  [FAIL] %s\n", what.c_str());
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

// 逐位比较，并数出第一处不同的下标——"差了多少"对这条链没有意义，
// "第几个元素开始差"才指向是哪一段。
bool sameFloats(const std::vector<float>& a, const std::vector<float>& b,
                std::size_t* firstDifference = nullptr) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (!sameFloat(a[index], b[index])) {
            if (firstDifference != nullptr) *firstDifference = index;
            return false;
        }
    }
    return true;
}

bool varies(const std::vector<float>& values) {
    if (values.empty()) return false;
    for (const float value : values) {
        if (!sameFloat(value, values[0])) return true;
    }
    return false;
}

// **扁条带。** extent 要大于 1（height < width × 0.152），这里的 height 是渲染
// 高度，而重叠窗口只有它的 0.38。1920×240 → 重叠 90 行、extent ≈ 1.216。
// 拿全景尺寸来跑会在构造那一步就被拒，整个对照只剩拒绝路径。
constexpr std::size_t kWidth = 1920U;
constexpr std::size_t kHeight = 240U;

void paint(std::uint8_t* firstRow, std::uint8_t* secondRow, std::size_t x,
           std::size_t y, unsigned frame) {
    const double longitude =
        2.0 * 3.14159265358979 * static_cast<double>(x) /
        static_cast<double>(kWidth);
    // 一段两路结构性不一致的列：否则 64 个块全部可信，颜色统计的掩码否决分支
    // 走不到，解出来的增益处处相同，"接错了"就不可观测。
    const bool disagreeing = x >= kWidth / 8U && x < kWidth / 4U;
    for (std::size_t channel = 0; channel < 3U; ++channel) {
        const double base = std::clamp(
            118.0 +
                54.0 * std::sin(2.0 * longitude +
                                0.03 * static_cast<double>(y) + 0.4 * frame) +
                12.0 * static_cast<double>(channel),
            0.0, 255.0);
        const double secondBase =
            disagreeing
                ? std::clamp(240.0 - base * 0.6 +
                                 30.0 * std::cos(5.0 * longitude),
                             0.0, 255.0)
                : std::clamp(base * 0.91, 0.0, 255.0);
        firstRow[x * 4U + channel] =
            static_cast<std::uint8_t>(std::lround(base));
        secondRow[x * 4U + channel] =
            static_cast<std::uint8_t>(std::lround(secondBase));
    }
    // alpha 是覆盖掩码：上路从上往下渐隐、下路从下往上渐隐，重叠率超过 0.95。
    const double row = static_cast<double>(y);
    const double firstCoverage =
        std::clamp(static_cast<double>(kHeight) * 0.99 - row, 0.0, 1.0);
    const double secondCoverage =
        std::clamp(row - static_cast<double>(kHeight) * 0.01, 0.0, 1.0);
    firstRow[x * 4U + 3U] =
        static_cast<std::uint8_t>(std::lround(firstCoverage * 255.0));
    secondRow[x * 4U + 3U] =
        static_cast<std::uint8_t>(std::lround(secondCoverage * 255.0));
}

host::ImageSpan spanOf(const panostitchkit::Image& image) {
    pano::ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(image.width);
    descriptor.height = static_cast<std::uint32_t>(image.height);
    descriptor.sample = pano::SampleType::unorm8;
    descriptor.channels = pano::ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion =
        pano::Rect{0, 0, descriptor.width, descriptor.height};
    return host::ImageSpan{image.pixels.data(), image.row_stride, descriptor};
}

}  // namespace

int main() {
    std::printf("AI 重叠补偿分析的迁移对照\n");

    panostitchkit::DjiAiCompensationAnalyzer analyzer;
    const panostitchkit::Status ready = analyzer.initialize(kWidth, kHeight);
    check(ready.ok(), std::string("旧分析器构造：") + ready.message);
    if (!ready.ok()) return 1;

    auto created = recipe::AiCompensationDriver::create(kWidth, kHeight);
    check(created.hasValue(),
          "新驱动构造" +
              (created ? std::string() : "：" + created.error().message()));
    if (!created) return 1;
    recipe::AiCompensationDriver driver = std::move(created).value();

    // 几何先对上：重叠窗口与统计网格错一行，后面每一条都会差，而"差在哪"
    // 就不可读了。
    check(driver.roiHeight() == analyzer.roiHeight(),
          "重叠窗口高度一致（" + std::to_string(driver.roiHeight()) + " vs " +
              std::to_string(analyzer.roiHeight()) + "）");
    check(driver.statisticsWidth() == analyzer.statisticsWidth() &&
              driver.statisticsHeight() == analyzer.statisticsHeight(),
          "统计网格一致（" + std::to_string(driver.statisticsWidth()) + "x" +
              std::to_string(driver.statisticsHeight()) + " vs " +
              std::to_string(analyzer.statisticsWidth()) + "x" +
              std::to_string(analyzer.statisticsHeight()) + "）");

    std::vector<float> previousFactors;
    bool sawVarying = false;
    bool sawEyeDifference = false;
    bool sawFrameDifference = false;
    unsigned compared = 0;
    // 跑三帧：时域滤波第二帧才生效，只跑一帧等于只测了首帧那条分支。
    for (unsigned frame = 0; frame < 3U; ++frame) {
        auto firstAllocated = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        auto secondAllocated = panostitchkit::Image::allocate(
            kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
        check(firstAllocated.ok() && secondAllocated.ok(), "夹具分配");
        if (!firstAllocated.ok() || !secondAllocated.ok()) break;
        panostitchkit::Image first = std::move(firstAllocated).value();
        panostitchkit::Image second = std::move(secondAllocated).value();
        for (std::size_t y = 0; y < kHeight; ++y) {
            std::uint8_t* firstRow = first.pixels.data() + y * first.row_stride;
            std::uint8_t* secondRow =
                second.pixels.data() + y * second.row_stride;
            for (std::size_t x = 0; x < kWidth; ++x) {
                paint(firstRow, secondRow, x, y, frame);
            }
        }

        const std::string label = "第 " + std::to_string(frame + 1U) + " 帧";
        auto rendered = analyzer.processForRender(first.view(), second.view());
        check(rendered.ok(),
              label + "：旧实现出帧" +
                  (rendered.ok() ? std::string()
                                 : "：" + rendered.status().message));
        auto got = driver.analyze(spanOf(first), spanOf(second));
        check(got.hasValue(),
              label + "：新驱动出帧" +
                  (got ? std::string() : "：" + got.error().message()));
        if (!rendered.ok() || !got) break;
        ++compared;

        const auto& want = rendered.value().parameters;
        const auto& wantCpst = rendered.value().cylinder_cpst;
        const auto& parameters = got.value().parameters;
        const recipe::ColumnCompensationStorage& tables = got.value().tables;

        // ---- 融合参数 ----
        for (unsigned eye = 0; eye < 2U; ++eye) {
            const std::string side = eye == 0 ? "左" : "右";
            std::size_t where = 0;
            check(sameFloats(want.vertical_alpha[eye],
                             parameters.verticalAlpha[eye], &where),
                  label + "：" + side + "路逐行 alpha 逐位相同");
            where = 0;
            check(sameFloats(want.horizontal_factors[eye],
                             parameters.horizontalFactors[eye], &where),
                  label + "：" + side + "路交错列增益逐位相同（首处不同 " +
                      std::to_string(where) + "）");
            where = 0;
            check(sameFloats(want.edge_gains[eye], parameters.edgeGains[eye],
                             &where),
                  label + "：" + side + "路边缘增益逐位相同（首处不同 " +
                      std::to_string(where) + "）");
        }

        // ---- 七张表那一半 ----
        check(tables.factorWidth == wantCpst.factor_width,
              label + "：因子宽度一致");
        check(tables.extAlphaHeight == wantCpst.ext_alpha_h,
              label + "：alpha 帽高度一致");
        const std::vector<float>* wantPlanes[6] = {
            &wantCpst.y00, &wantCpst.cr00, &wantCpst.cb00,
            &wantCpst.y01, &wantCpst.cr01, &wantCpst.cb01};
        const char* planeNames[6] = {"左 Y", "左 Cr", "左 Cb",
                                     "右 Y", "右 Cr", "右 Cb"};
        for (unsigned plane = 0; plane < 6U; ++plane) {
            std::size_t where = 0;
            check(sameFloats(*wantPlanes[plane], tables.factors[plane], &where),
                  label + "：" + planeNames[plane] + " 平面逐位相同（首处不同 " +
                      std::to_string(where) + "）");
        }
        check(sameFloats(wantCpst.mean_gray00, tables.gray[0]) &&
                  sameFloats(wantCpst.mean_gray01, tables.gray[1]),
              label + "：两路逐列灰度逐位相同");
        check(sameFloats(wantCpst.alpha00, tables.alphas[0]) &&
                  sameFloats(wantCpst.alpha01, tables.alphas[1]),
              label + "：两路 alpha 帽逐位相同");

        // ---- 非空性守卫 ----
        //
        // 上面每一条都能由"两边都是空的/都是常量"意外满足。
        if (varies(parameters.horizontalFactors[0]) &&
            varies(parameters.edgeGains[0]) && varies(tables.factors[0])) {
            sawVarying = true;
        }
        if (!sameFloats(parameters.horizontalFactors[0],
                        parameters.horizontalFactors[1])) {
            sawEyeDifference = true;
        }
        if (!previousFactors.empty() &&
            !sameFloats(previousFactors, parameters.horizontalFactors[0])) {
            sawFrameDifference = true;
        }
        previousFactors = parameters.horizontalFactors[0];
    }

    check(compared == 3U, "三帧都比过了");
    check(sawVarying, "列增益、边缘增益与因子平面都逐元素变化（断言不是空的）");
    check(sawEyeDifference, "两只眼的列增益不同（不是同一份复制了两遍）");
    check(sawFrameDifference, "帧与帧的结果不同（跨帧状态真的参与）");

    // ---- 几何变了要如实拒绝 ----
    {
        auto smaller = panostitchkit::Image::allocate(
            kWidth / 2U, kHeight, panostitchkit::PixelFormat::rgba8);
        check(smaller.ok(), "小图分配");
        if (smaller.ok()) {
            panostitchkit::Image small = std::move(smaller).value();
            auto refused = driver.analyze(spanOf(small), spanOf(small));
            check(!refused, "尺寸变了被拒绝");
            check(driver.frameCount() == 3U, "被拒的一帧不推进");
        }
    }

    if (failures == 0) {
        std::printf("  三帧的融合参数与七张表都与旧实现逐位相同\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
