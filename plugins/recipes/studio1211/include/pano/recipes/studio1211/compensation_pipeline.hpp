#pragma once
#include "pano/recipes/studio1211/compensation_statistics.hpp"

// 传统补偿（CPST）的一帧编排。
//
// **这里只有顺序，没有算法。** 直方图采集、颜色统计两个像素核在 host provider；
// 归约、边界搜索、灰度统计、块可信度、求解与后处理都在本配方的其他文件里，
// 每一个都已逐位对照过。这个文件负责把它们按参考实现的顺序串起来，并在两处
// 做**类型转接**——那两处不是自由发挥，而是新旧分层不同的必然结果：
//
//   1. `collectHistogramStatistics()` 连比较图一起返回；归约只吃向量部分。
//      比较图接着要交给颜色统计当掩码用，所以它单独留着，不进 `CompensationHistogram`。
//   2. 颜色统计的像素核不认识"块可信度"——那是分析，由 `trustedColorBlocks()`
//      从灰度统计的 metadata 推出，再连同逐列几何一起传进去。
//
// ## 跨帧状态必须整份换出去
//
// `analyzeCompensationImages()` 不改调用方的 state，而是在结果里给出**新的**一份。
// 失败时调用方手里那份原封不动——半更新的历史比没更新更难查。

#include <array>
#include <cstddef>
#include <vector>

#include "pano/contracts/column_compensation.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/compensation_alpha.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"
#include "pano/recipes/studio1211/compensation_histogram.hpp"
#include "pano/recipes/studio1211/compensation_postprocess.hpp"

namespace pano::recipes::studio1211 {

struct CompensationImageState {
    std::vector<std::int32_t> centers;
    // 与 history.means 不同：这是**未经滤波**的当帧块均值，参考实现里它们
    // 存在两个不同的缓冲区里。混用会让时域滤波少一帧延迟。
    std::array<std::vector<float>, 2> currentMeans;
    CompensationHistory history;
    bool firstFrame = true;
};

struct CompensationImageOptions {
    std::size_t blockWidth = 0;
    std::size_t renderWidth = 0;
    float maskedThreshold = 0.18F;
    float validThreshold = 0.22F;
    float curveAlpha = 0.0F;
    float extent = 0.0F;
    // 构造时为 false；AI 分析那条路要置 true。
    bool includeDsp = false;
};

struct CompensationInitialization {
    CompensationImageState state;
    CompensationImageOptions options;
    std::size_t dspWidth = 1920;
    std::size_t dspHeight = 0;
};

// 参考实现构造器里那套 CPU 状态与分析配置。
//
// `extentHeight` 为 0 时用 `renderHeight` 参与 extent 的计算；给了非零值只改
// extent，**不改 DSP 几何**。extent 必须大于 1——参考实现会把非正的 cap 长度
// 当成分配尺寸，然后通过未检查的指针写进去；这里直接拒绝那种几何，而不是提供
// 一个构造不安全的入口。
Result<CompensationInitialization> initializeCompensation(
    std::size_t renderWidth, std::size_t renderHeight,
    std::size_t extentHeight = 0);

struct CompensationAnalyzedImages {
    CompensationImageState state;
    CompensationBoundary boundary;
    CompensationSolvedFrame frame;
};

// 输入是**已经准备好的 DSP 统计图**，不是原始鱼眼。
Result<CompensationAnalyzedImages> analyzeCompensationImages(
    const platforms::host::ImageSpan &first, const platforms::host::ImageSpan &second,
    const CompensationImageState &state, const CompensationImageOptions &options,
    CompensationPixelStatistics *statistics = nullptr,
    const CompensationCollectedStatistics* collected = nullptr);

// —— 一帧补偿的最后一步：摆成 `ColumnCompensationView` 的形状 ——
//
// 这一步只有映射，没有运算。但映射正是这条链上最容易错的一环：求解结果的六个
// 平面是「左 Y/Cr/Cb，右 Y/Cr/Cb」，而边缘补偿那条路的六个平面是「左 Y、右 Y、
// 左 Cr、右 Cr、左 Cb、右 Cb」——两种顺序都存在，接错不报错。
//
// ## 这条路**没有**边缘表，那不是还没做
//
// 旧实现在 `src/compensation_images.cpp` 里写明了原因：
// `ai_compensateWarpedSeams 0x4ed98..0x4ed9c` 把 load 出来的 s0 当 d0 存，
// 高 32 位清掉了 Stitcher +0x14c，于是那个 getter **省略全部 edge key**。
// `tests/test_compensation_images.cpp` 与
// `tests/test_high_precision_compensation_parameters.cpp` 把这件事钉成了断言。
// 所以 `edgeExtAlphaHeight` 恒为 0，边缘那三张表是 1 宽占位。哪天有证据说
// 某条路要带边缘表，那是给这里加一个入口，不是改这一个。

// `ColumnCompensationView` 全是 span，底下的数组要有人持有。
struct ColumnCompensationStorage {
    std::size_t factorWidth = 0;
    std::int32_t extAlphaHeight = 0;
    // **左 Y/Cr/Cb，然后右 Y/Cr/Cb**，与 `CompensationSmoothedColumns::gains`
    // 同序。
    std::array<std::vector<float>, 6> factors;
    // 两路的逐列灰度。柱面着色器不读它，但它占一张表的编号。
    std::array<std::vector<float>, 2> gray;
    // 两路的 alpha 帽。长度即 `extAlphaHeight`。
    std::array<std::vector<float>, 2> alphas;

    ColumnCompensationView view() const noexcept;
};

// `columns` 来自 `CompensationSolvedFrame::output.columns`；`alpha` 来自
// `createCompensationAlphaLayout()`。
//
// `extAlphaHeight` 由 `ceil(max(0, (extentScale - 1) * alphaSourceHeight))`
// 算出，并与 `alpha.caps` 的实际长度**对照**。旧实现特意让这两条算式分开走
// （getter 用减法再乘，initMask 用融合的 cap 尺寸），长度不一致时拒绝而不是
// 取其中一个——两个来源分叉时，取哪一个都会让 alpha 在接缝一侧错位一整段。
Result<ColumnCompensationStorage> buildColumnCompensation(
    const CompensationSmoothedColumns& columns,
    const CompensationAlphaLayout& alpha, std::size_t factorWidth,
    std::size_t alphaSourceHeight, float extentScale);

// —— 一条片段的逐帧补偿 ——
//
// 把"构造 → 分析 → 摆成 view"三步串成一条有状态的驱动，理由与
// `Oq101GeometryDriver` 逐字相同：这一层只有顺序与**跨帧状态**（块均值的历史、
// 归一化直方图、上一帧的增益、首帧标志），而算法都在别处、也都各自逐位对照过。
//
// 三件不报错就发现不了的事：
//
//   1. **状态整份换出去，失败时原封不动。** `analyzeCompensationImages` 本来就不改
//      调用方的 state（它在结果里给出新的一份）；这里守住"摆 view 也成功了才换"。
//   2. **首帧标志跟着那一份状态一起换。** 它由 `analyzeCompensationImages` 在返回的
//      状态里落下，驱动只负责"整帧成功了才把那一份换进来"——半帧成功换进去会让第二帧
//      拿一份没有历史的滤波结果，而时域滤波第二帧才生效。
//   3. **alpha 布局是片段级的**，只建一次。每帧重建不会报错，只是白算——而它里面
//      有 `pow` 与双向指数平滑。
// 一帧推进的**两个**产物。
//
// 它们来自**同一次求解**，不是两条路各算一遍：CPST 那七张表用的是平面导出
// （`storage.factors`，左 Y/Cr/Cb 然后右 Y/Cr/Cb），而 AI 融合那一路用的是交错
// 的逐列增益（每列 Y/Cr/Cb/灰度）。参考实现里这两份都取自
// `CompensationSolvedFrame::output.columns`，各自喂不同的消费者——分两次分析会
// 让两份增益来自两份历史，而那不会报错，只会让接缝与柱面的补偿量差一帧。
struct CompensationAdvancedFrame {
    ColumnCompensationStorage storage;
    // 交错的逐列增益，左、右各一份，长度 `renderWidth * 4`。
    // 对应 `CompensationColumnGains::render[0..1]`，也就是
    // `platforms::host::AiCompensation::horizontalFactors`。
    std::array<std::vector<float>, 2> renderFactors;
};

class CompensationFrameDriver {
public:
    // `renderWidth` / `renderHeight` 与 `extentHeight` 的含义见
    // `initializeCompensation`。它们决定 DSP 几何与 extent，而 extent 必须大于 1。
    //
    // `includeDsp` 对应参考实现里 AI 那条路显式置上的 `include_dsp`
    // （`DjiAiCompensationAnalyzer::initialize`：`options.include_dsp=true`）。
    //
    // **它现在改不了任何被消费的东西，这一条是量出来的。** `extendGains` 与
    // `smoothColumnGains` 里它只决定要不要填、要不要滤 `columns.dsp` 那四个
    // 缓冲，而 `out.gains`、`out.gray` 与 `columns.render` 都不读它们；本配方
    // 里也还没有谁读 DSP 宽度的那份列增益。所以把它翻成 false 之后
    // `sdk.migration_ai_compensation` 三帧仍然逐位相同——那次变异是**可证等价**
    // 的，不是覆盖漏洞。仍然照参考实现置上：哪天有人要用 DSP 那份列增益，它得
    // 是算过的，而不是空的。默认 false 与 `initializeCompensation` 一致。
    static Result<CompensationFrameDriver> create(std::size_t renderWidth,
                                                 std::size_t renderHeight,
                                                 std::size_t extentHeight = 0,
                                                 bool includeDsp = false);

    // 输入是**已经准备好的 DSP 统计图**，不是原始鱼眼——与
    // `analyzeCompensationImages` 同一条要求。
    //
    // 返回的 storage 自己持有底下的数组；`view()` 出来的 span 指向它。
    Result<CompensationAdvancedFrame> advance(const platforms::host::ImageSpan &first,
                                              const platforms::host::ImageSpan &second,
                                              CompensationPixelStatistics *statistics = nullptr,
    const CompensationCollectedStatistics* collected = nullptr);

    // 等价于重建一个分析器：清掉历史与首帧标志。
    void reset();

    std::size_t frameCount() const noexcept { return frames_; }
    // 这台驱动的输入**必须**是这个网格上的统计条带。暴露出来是为了让"两条分析
    // 看的是同一张网格"这件事可以被核对——见 `AiCompensationDriver::create`。
    std::size_t dspWidth() const noexcept { return dspWidth_; }
    std::size_t dspHeight() const noexcept { return dspHeight_; }
    const CompensationImageOptions& options() const noexcept { return options_; }
    // 片段级的 alpha 布局。诊断与对照用。
    const CompensationAlphaLayout& alpha() const noexcept { return alpha_; }

private:
    CompensationFrameDriver(CompensationInitialization initialization,
                            CompensationAlphaLayout alpha,
                            std::size_t renderWidth, std::size_t alphaHeight);

    std::size_t dspWidth_ = 0;
    std::size_t dspHeight_ = 0;

    CompensationImageState state_;
    CompensationImageOptions options_;
    CompensationAlphaLayout alpha_;
    CompensationImageState initialState_;
    std::size_t renderWidth_ = 0;
    std::size_t alphaHeight_ = 0;
    std::size_t frames_ = 0;
};

}  // namespace pano::recipes::studio1211
