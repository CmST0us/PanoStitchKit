#pragma once

// 曝光补偿的块级增益场。
//
// 这条链与 compensation_* 那条**不是**同一条：那条是 AI 路径的光度补偿，
// 这条是传统曝光路径。两者的块划分、平滑核与阈值都不同。
//
// 颜色转换、求解权重、通道增益与亮度边界在 exposure.hpp。

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/exposure.hpp"

namespace pano::recipes::studio1211 {

// 单通道有效性掩码。它不是图像：只有一个字节的有效/无效标记，没有
// 像素格式与颜色学，因此用不上 ImageSpan。
struct MaskView {
    const std::uint8_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t rowStride = 0;

    Status validate() const {
        if (data == nullptr || width == 0 || height == 0 ||
            rowStride < width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "有效性掩码为空或布局不自洽");
        }
        return success();
    }
};


struct ExposureGain {
    float y_gain = 1.0F;
    float cr_gain = 1.0F;
    float cb_gain = 1.0F;
    // 存在于 Studio HOR_FACTORS ABI 中。已恢复的补偿内核不读取它，但保留该字段
    // 可使独立表示与观察到的缓冲区布局兼容。
    float mean_gray = 0.0F;
};

// StatisticsYCrCbInfoShader 输出的四条统计 lane：
//   0：全部有效的 upper/imageL 像素
//   1：内部重叠区的 upper/imageL 像素
//   2：内部重叠区的 lower/imageR 像素
//   3：全部有效的 lower/imageR 像素
struct ExposureColumnStatistics {
    std::array<std::int32_t, 4> sample_count{};
    std::array<float, 4> sum_y{};
    std::array<float, 4> sum_cr{};
    std::array<float, 4> sum_cb{};
};

struct ExposureHistogramBlockInfo {
    float cosine_similarity = 0.0F;
    float peak = 0.0F;
    float mean_upper = 0.0F;
    float mean_lower = 0.0F;
    std::int32_t valid = 0;
};

struct ExposureHistogramAnalysis {
    float cosine_similarity = 0.0F;
    float peak_mass = 0.0F;
    float spread_mass = 0.0F;
    std::int32_t upper_peak_bin = 0;
    std::int32_t lower_peak_bin = 0;
};

struct ExposureHistogramColumnStatistics {
    std::int32_t upper_valid_height = 0;
    std::int32_t lower_valid_height = 0;
    std::int32_t valid_pair_count = 0;
    // 依次为 sum_upper_luma、upper_sample_count、sum_lower_luma、
    // lower_sample_count，与 StatisticsHistPreShader 的 float 缓冲区一致。
    std::array<float, 4> gray_info{};
    std::array<std::int32_t, 24> upper_histogram{};
    std::array<std::int32_t, 24> lower_histogram{};
};

struct ExposureHistogramPrepassOptions {
    float valid_difference_threshold = 0.22F;
    float masked_difference_threshold = 0.18F;
};

struct ExposureHistogramPrepass {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t mask_row_stride = 0;
    std::vector<std::uint8_t> comparison_mask;
    std::vector<ExposureHistogramColumnStatistics> columns;

    MaskView maskView() const noexcept {
        return MaskView{comparison_mask.data(), width, height, mask_row_stride};
    }
};

struct ExposureBlockStatistics {
    std::array<float, 4> sample_count{};
    std::array<float, 4> mean_y{};
    std::array<float, 4> mean_cr{};
    std::array<float, 4> mean_cb{};
};

struct ExposureBlockGains {
    ExposureGain upper;
    ExposureGain lower;
};

struct ExposureSolvedBlock {
    ExposureBlockGains gains;
    // calcGains 可把块提升到状态 3/4，或拒绝并退回状态 0。
    std::int32_t state = 0;
};

// Compensator::updateIdxEndBuf 产生的块拓扑。Studio 把 1920 列分析图分成 64 个
// 标称块；CPU 翻译已参数化，可在其他分辨率测试或复用。block_end_columns 是
// 累积且不含末端的索引。
struct ExposureBlockLayout {
    std::int32_t nominal_block_width = 0;
    std::vector<std::int32_t> block_end_columns;
    std::vector<std::int32_t> block_center_columns;
    std::vector<std::int32_t> boundary_segment;
    std::vector<std::int32_t> column_to_block;
};

struct ExposureAnalyzedBlock {
    std::array<std::int32_t, 24> upper_histogram{};
    std::array<std::int32_t, 24> lower_histogram{};
    ExposureHistogramAnalysis histogram;
    float mean_upper = 0.0F;
    float mean_lower = 0.0F;
    float invalid_pair_fraction = 0.0F;
    float mean_overlap_ratio = 0.0F;
    // Studio +0x3B8 处的向量。1 表示本块超过 45% 的列至少有 70% 垂直重叠。
    std::int32_t strong_overlap = 0;
    // statGrayInfo 已观察到的状态：0/1 是基础无效/有效状态；2、3、4 是后续
    // 增益求解器和统计 shader 使用的直方图/重叠覆盖状态。
    std::int32_t state = 0;
};

struct ExposureBlockAnalysisOptions {
    std::size_t block_count = 64;
    // 负值选择 Studio 随分辨率变化的系数：
    // exp(log(0.05) / max(width * 50 / 7680, 5))。
    float curve_filter_alpha = -1.0F;
    float boundary_difference_threshold = 0.7F;
    // 0 选择标称块宽度，与 Studio 一致。
    std::int32_t boundary_suppression_radius = 0;
};

struct ExposureBlockAnalysis {
    std::vector<float> filtered_upper_curve;
    std::vector<float> filtered_lower_curve;
    std::vector<std::int32_t> boundary_columns;
    ExposureBlockLayout layout;
    std::vector<std::int32_t> secondary_valid;
    std::vector<ExposureAnalyzedBlock> blocks;
};

// Studio Compensator 持有的跨帧缓冲区。直方图记录是归一化 24-bin 块；每帧完成后
// 以 Studio 的 0.75 历史系数刷新。开始新视频流时重置为 {}。
struct ExposureTemporalState {
    bool initialized = false;
    std::vector<ExposureBlockGains> previous_gains;
    std::vector<std::array<float, 24>> filtered_upper_histograms;
    std::vector<std::array<float, 24>> filtered_lower_histograms;
    std::vector<std::int32_t> previous_block_states;
};

struct ExposureStatisticsOptions {
    // 每列 alpha 有效行数。Studio 统计 shader 把上图解释为
    // [0, upper_valid_height)，下图解释为 [height-lower_valid_height, height)。
    std::vector<std::int32_t> upper_valid_height;
    std::vector<std::int32_t> lower_valid_height;

    // 每列一个块索引，最多 64 条直方图记录。二者都为空时禁用直方图覆盖门控。
    std::vector<std::int32_t> column_to_block;
    std::vector<ExposureHistogramBlockInfo> histogram_blocks;
};

struct ExposureGainField {
    // 每个图像列一条水平因子记录。
    std::vector<ExposureGain> upper;
    std::vector<ExposureGain> lower;
    // 每个图像行一个混合量；为空表示恒定为 1。
    std::vector<float> upper_vertical_alpha;
    std::vector<float> lower_vertical_alpha;
    // 仅该值为 1 时，CompensateSeamsShader 才清除 alpha 约小于 0.9 的像素；
    // 其他值保留 Studio 普通分支。
    std::int32_t device_type = 0;
};

struct CompensatedPair {
    platforms::host::ImageBuffer upper;
    platforms::host::ImageBuffer lower;
};

// 已恢复 StatisticsYCrCbInfoShader 和 CompensateSeamsShader 使用的精确
// 归一化 RGB <-> Studio Y/Cr/Cb 转换。Y、Cr、Cb 范围为 0..100，中性色度为 50。



// Compensator::adjustGainFactors 对有限输入的精确 CPU 翻译。直方图状态为 2、
// 峰值不足或分散过大时，选择 Studio 的保守回退权重。


// 为单个通道求解 Studio 2×2 正则化重叠匹配系统，位于后续亮度/色度边界和
// 时空后处理之前。sample_count lane 顺序与逐列统计的 0..3 相同；
// upper_overlap_mean/lower_overlap_mean 使用 Studio 0..100 范围。


// calcGains 根据块归一化平均灰度建立的自适应亮度边界。它是 Studio CIE-L*
// 偏移规则，包含 0.0001 分母偏置和最终 [0.5,1] / [1,2] 夹取。


// statGrayInfo 比较两张归一化 24-bin 亮度直方图的 CPU 翻译。除余弦相似度外，
// 峰值集中且 bin 位置接近时 Studio 会提高分数。
ExposureHistogramAnalysis analyzeExposureHistograms(
    const std::array<std::int32_t, 24>& upper,
    const std::array<std::int32_t, 24>& lower) noexcept;

// StatisticsHistPreShader 的精确 CPU 形式：寻找逐列 alpha 范围、建立成对比较
// 掩码并输出 Rec.709 直方图和灰度累加器。RGB 通道先像 Metal 一样收窄到 binary16。
Result<ExposureHistogramPrepass> computeExposureHistogramPrepass(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const ExposureHistogramPrepassOptions& options = {});

// 传给 Compensator::filterCurve、随分辨率变化的 alpha。默认 1920 列分析图得到
// exp(log(0.05) / 12.5)。
float exposureCurveFilterAlpha(std::size_t width) noexcept;

// statHistInfo、searchBoundary、updateIdxEndBuf/searchValidArea 和
// statGrayInfo 的精确 CPU 翻译。它把直方图预处理转成 adjustGainFactors 与
// Y/Cr/Cb 统计 shader 使用的逐块场景状态。默认复现 Studio 1920×N/64 块路径。
Result<ExposureBlockAnalysis> computeExposureBlockAnalysis(
    const ExposureHistogramPrepass& prepass,
    const ExposureBlockAnalysisOptions& options = {});

// 按累积、不含末端的块边界聚合四条逐列统计 lane，与 calcGains 建立正规方程前一致。
Result<std::vector<ExposureBlockStatistics>>
aggregateExposureBlockStatistics(
    const std::vector<ExposureColumnStatistics>& columns,
    const std::vector<std::int32_t>& block_end_columns);

// calcGains 的初始逐块求解：正则化 Y/Cr/Cb 系统，随后应用自适应 CIE-L* 亮度
// 边界和已观察的 [0.92,1.08] 色度边界。后续状态启发式和时空滤波另行处理。
ExposureBlockGains solveInitialExposureBlockGains(
    const ExposureBlockStatistics& statistics,
    const SolveWeights& weights,
    float normalized_upper_mean_gray,
    float normalized_lower_mean_gray) noexcept;

// Compensator::calcGains 单块有限输入的完整 CPU 翻译，包括直方图驱动对称化、
// 状态专属启发式、场景拒绝和强重叠/内部增益夹取。状态 4 会混合前一帧增益场的 Y，
// 因而该场是显式输入；默认值表示 Studio 以单位增益初始化的首帧。
ExposureSolvedBlock solveExposureBlockGains(
    const ExposureBlockStatistics& statistics,
    const SolveWeights& weights,
    const ExposureAnalyzedBlock& analysis,
    const ExposureBlockGains& previous = {}) noexcept;

// postProcessGains 起始阶段使用的环形无效块修复。secondary_valid!=0 的状态 1
// 块作为 anchor。Studio 比较每个无效块和最近 anchor 的归一化 24-bin 直方图，
// 把 anchor 向单位增益衰减且只更新 Y。无效配对比例超过 0.8 时还更新保存的平均
// 灰度，包括已观察到的 lower-mean/upper-anchor 特例。gains 与 analysis 保持同步，
// 供后续平滑和扩展使用。
Status interpolateInvalidExposureGains(
    std::vector<ExposureBlockGains>& gains,
    ExposureBlockAnalysis& analysis);

// deleteOutliers 的环形局部标准差拒绝。状态 0 块不变；强重叠块使用四邻居半径和
// 0.9 校正量，其他块使用六邻居和 0.98。统计始终从快照读取，因此本次调用内的
// 校正不会影响其他块边界。
Status deleteExposureGainOutliers(
    std::vector<ExposureBlockGains>& gains,
    const ExposureBlockAnalysis& analysis);

// smoothTemporalYchannel 的跨帧块匹配。每个当前块按上下直方图兼容性在前一帧
// 偏移 -1/0 搜索。首帧（未初始化状态）刻意不处理。必须等后续块 Y 平滑完成后
// 再调用 refreshExposureTemporalState，以匹配 Compensator::calc 顺序。
Status smoothExposureTemporalGains(
    std::vector<ExposureBlockGains>& gains,
    const ExposureBlockAnalysis& analysis,
    const ExposureTemporalState& temporal_state);

// 为下一次时域处理保存已完成帧。后续帧以
// current + 0.75 * (prior - current) 更新旧直方图，并使用 Studio 的
// binary32 减法/double FMA 顺序；同时记录下一帧无效 anchor 门控使用的块状态。
Status refreshExposureTemporalState(
    ExposureTemporalState& temporal_state,
    const std::vector<ExposureBlockGains>& gains,
    const ExposureBlockAnalysis& analysis);

// smoothBlockYchannel 使用的环形正向/反向 Y/均值处理。除 Studio 强制首尾块为 1
// 外，色度保持不变。
Status smoothExposureBlockYChannel(
    std::vector<ExposureBlockGains>& gains,
    const std::vector<std::int32_t>& boundary_segment);

// 把块增益扩展为 Studio 水平 HOR_FACTORS 记录。过滤曲线是 0..255 的
// statHistInfo 曲线；其第四分量按 extendGains 精确边缘/内部系数混入每条记录。
Result<ExposureGainField> extendExposureBlockGains(
    const std::vector<ExposureBlockGains>& gains,
    const std::vector<std::int32_t>& block_end_columns,
    const std::vector<float>& filtered_upper_curve,
    const std::vector<float>& filtered_lower_curve,
    std::size_t output_width);

// smoothExtendedGains 的双向递归边界平滑。analysis 提供块状态、重叠类别、
// 分段和端点；gains 必须已扩展到最终水平宽度。
Status smoothExposureExtendedGains(
    ExposureGainField& gains,
    const ExposureBlockAnalysis& analysis);

// 完整 Compensator::postProcessGains 顺序：
// interpolateInvalidGains -> deleteOutliers -> smoothTemporalYchannel ->
// smoothBlockYchannel -> extendGains -> smoothExtendedGains。传入时域状态还会
// 在首阶段前恢复上一帧 anchor 有效性向量，并只在末阶段后刷新全部历史；空状态
// 选择 Studio 静态图/首帧行为。
Result<ExposureGainField> postProcessExposureGains(
    std::vector<ExposureBlockGains>& gains,
    ExposureBlockAnalysis& analysis,
    std::size_t output_width,
    ExposureTemporalState* temporal_state = nullptr);

// 复现 StatisticsYCrCbInfoShader 的逐列原始统计缓冲区，包括 shader 的
// binary16 累加。upper/lower 必须是同尺寸 RGB8/RGBA8；valid_mask 表示
// Studio 比较掩码 texture 的红通道。
Result<std::vector<ExposureColumnStatistics>>
computeExposureColumnStatistics(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const MaskView& valid_mask,
    const ExposureStatisticsOptions& options);

// Optional image-pass accelerator. Results are owning host buffers so the
// established block analysis and temporal gain solver remain unchanged.
class ExposureStatisticsComputing {
public:
    virtual ~ExposureStatisticsComputing() = default;
    virtual Result<ExposureHistogramPrepass> histogram(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const ExposureHistogramPrepassOptions& options) = 0;
    virtual Result<std::vector<ExposureColumnStatistics>> columns(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        const MaskView& mask, const ExposureStatisticsOptions& options) = 0;
};

// 整条增益场链的编排选项。
struct ExposurePipelineOptions {
    ExposureHistogramPrepassOptions histogram_prepass;
    ExposureBlockAnalysisOptions block_analysis;
    // 视频跨帧复用；静态图保持为空即使用单位增益首帧状态。
    ExposureTemporalState* temporal_state = nullptr;
    // 原样写入最终增益场，供补偿内核的设备专属 alpha 分支使用。
    std::int32_t device_type = 0;
    // Borrowed only during computeExposureGainField; null keeps the CPU path.
    ExposureStatisticsComputing* statisticsComputer = nullptr;
};

// 把上面那些步骤按 Compensator::calc 的顺序串起来：
// 直方图前置 → 块分析 → 逐列统计 → 块聚合 → 逐块求解 → postProcess。
//
// 这里**只有编排，没有算法**。每一步的算法都在上面各自的入口里，已经逐位
// 对照过；把它们缝进一个函数只是为了让调用方不必重抄这段顺序——而顺序本身
// 是契约：时域平滑必须在块平滑之前、刷新历史必须在最后，换一个次序不会报错，
// 只会让跨帧增益慢慢漂移。
//
// `block_analysis.block_count` 会被夹到图像宽度：块数多于列数时块划分退化，
// 而那在窄图上（测试夹具、缩略图）会真的发生。
Result<ExposureGainField> computeExposureGainField(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const ExposurePipelineOptions& options = {});

// CompensateSeamsShader 的 CPU 实现。在 Studio Y/Cr/Cb 域应用逐列增益，
// 按逐行 alpha 曲线混合，普通分支保留源 alpha，并输出两张同格式 8 位图。
Result<CompensatedPair> applyExposureCompensation(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const ExposureGainField& gains);

}  // namespace pano::recipes::studio1211
