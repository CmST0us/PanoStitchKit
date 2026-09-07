#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "panostitchkit/dng_metadata.hpp"
#include "panostitchkit/exposure.hpp"
#include "panostitchkit/flow.hpp"
#include "panostitchkit/high_precision.hpp"
#include "panostitchkit/high_precision_pipeline.hpp"
#include "panostitchkit/high_precision_compensation.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/math.hpp"
#include "panostitchkit/pis_flow_ab_sun_glare.hpp"
#include "panostitchkit/pis_flow_ab_sep.hpp"
#include "panostitchkit/pis_flow_ai_ab.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/traditional_compensation.hpp"
#include "panostitchkit/video_metadata.hpp"

namespace panostitchkit {

enum class ViewHoldSampleLayout {
    // 普通 DNG/视频 IMU 序列：首尾样本分别对应画面归一化坐标 0 和 1。
    normalized_endpoints,
    // 滚动快门切片序列：第 i 个样本对应第 i 个等分切片的中心。
    // 当样本数等于输出高度时，第 y 行会精确使用第 y 个样本，不再二次插值。
    slice_centers,
};

struct ViewHoldOptions {
    bool enabled = false;
    Quaternion reference_imu_to_world;
    std::vector<Quaternion> current_imu_to_world;
    Quaternion panorama_to_imu;
    // DNG 扫描方向决定按时间排列的 IMU 样本是从底到顶还是从顶到底映射。
    bool reverse_scan = false;
    // 明确姿态样本在画面垂直方向上的位置语义，避免切片结果被再次按端点插值。
    ViewHoldSampleLayout sample_layout =
        ViewHoldSampleLayout::normalized_endpoints;
};

struct RemapOptions {
    std::size_t output_width = 0;
    std::size_t output_height = 0;
    // 从 Studio CPU 网格分割恢复的值：slave 0..65%，master 35..100%；
    // 中间像素同时携带两个相机坐标。
    double master_overlap_begin = 0.35;
    double master_overlap_end = 0.65;
};

struct RemapPoint {
    float master_x = 0.0F;
    float master_y = 0.0F;
    float slave_x = 0.0F;
    float slave_y = 0.0F;
    float master_weight = 0.0F;
    // bit 0：master 坐标有效；bit 1：slave 坐标有效。
    std::uint8_t valid = 0;
};

struct PanoramaRemap {
    std::size_t output_width = 0;
    std::size_t output_height = 0;
    std::size_t master_width = 0;
    std::size_t master_height = 0;
    std::size_t slave_width = 0;
    std::size_t slave_height = 0;
    std::vector<RemapPoint> points;
    // 从 Studio 自拍杆掩码阶段恢复的逐列边界。slave 是上方/imageL seam，
    // master 是下方/imageR seam：imageL_last_valid_row 从底向顶搜索，
    // imageR_first_valid_row 从顶向底搜索。
    std::vector<std::int32_t> imageL_last_valid_row;
    std::vector<std::int32_t> imageR_first_valid_row;
};

// 在经纬全景域执行 ViewHold 的共享坐标表。每项是源全景的浮点像素坐标；
// 水平方向在采样时循环，垂直方向夹取。坐标生成与 8/16 位采样分离，调用方
// 可为同一帧只计算一次姿态 warp，再复用于不同位深。
struct EquirectangularSourceCoordinate {
    float x = 0.0F;
    float y = 0.0F;
};

struct EquirectangularViewHoldMap {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<EquirectangularSourceCoordinate> source_coordinates;
};

// 把 makeVideoViewHold 的固定参考姿态和逐行/逐切片当前姿态转换为全景域
// 反向采样表。坐标系就是传入全景当前所处的方向：若 panorama_to_imu 针对
// DJI remap 原始方向，应在最终 pitch=-90 归一化之前调用；若在归一化之后
// 调用，调用方必须同步旋转 panorama_to_imu。
Result<EquirectangularViewHoldMap> buildEquirectangularViewHoldMap(
    std::size_t width,
    std::size_t height,
    const ViewHoldOptions& view_hold);

Result<Image> applyEquirectangularViewHoldMap(
    const ConstImageView& source,
    const EquirectangularViewHoldMap& map);

Result<Rgba16Image> applyEquirectangularViewHoldMapRgba16(
    const ConstRgba16ImageView& source,
    const EquirectangularViewHoldMap& map);

enum class BlendMode {
    // Studio stitchType=1：FlowBlender::NovelLinearBlend。
    novel_linear = 0,
    // NNColorSeamProcessor::runAndBlendNovelLinear 路径。
    novel_linear_ai_color = 1,
    // Studio SeamBlendShader，以逐列 seam 曲线为中心。
    seam_linear = 2,
    // NNColorSeamProcessor::runAndBlend 融合式 apply_gain_and_blend 路径。
    seam_linear_ai_color = 3,
    // Studio stitchType=2，在两张 warp 视图都有效的区域等权。
    equal_weights = 4,
    // FlowBlender::MultiBandBlendLowHighFrequOpt：固定 5×5 高斯以及 Studio
    // 的宽低频/窄高频双带过渡。
    multiband_low_high = 5,
    // FlowBlender::MultiBandBlendSeamLowHighFrequOpt，以 seam_y 为中心。
    multiband_seam_low_high = 6,
    // NNColorSeamProcessor::runAndBlendMultiBand：固定 768×29 学习型加法
    // 颜色残差，随后执行 multibandBlendGainOptShader。
    multiband_ai_color = 7,
    // Studio stitchType=4：每路 RGB 先乘各自 alpha，再等权；输出 alpha
    // 为两路 alpha 的乘积。该规则来自 1.1.45 metallib 数值探针。
    // 追加在末尾以保持既有 BlendMode 数值 ABI 不变。
    equal_weights_with_mask = 8,
    // PISFlowAiAB 的 NovelLinearBlendShrink：先按普通 NovelLinear 求区间，
    // 再把过渡限制到 seam 高度的 35%～65%。
    novel_linear_shrink = 9,
};

struct BlendOptions {
    BlendMode mode = BlendMode::novel_linear;
    double master_gain = 1.0;
    double slave_gain = 1.0;
    // seam_linear 必需；每个输出列对应一个全景行坐标。
    std::vector<std::int32_t> seam_y;
    // Studio 对两个已恢复的 multiband shader 都传 2。
    std::int32_t multiband_step = 2;
};

// 从两张已重映射/warp 的 RGBA8 seam 纹理计算 Compensator 水平增益场时使用的
// 完整普通路径配置。默认值复现 Studio 的 64 块静态图行为；较窄的测试或预览图
// 会安全地把块数收窄到图像宽度。
struct DjiExposurePipelineOptions {
    DjiExposureHistogramPrepassOptions histogram_prepass;
    DjiExposureBlockAnalysisOptions block_analysis;
    // 视频跨帧复用；静态图保持为空即使用单位增益首帧状态。
    DjiExposureTemporalState* temporal_state = nullptr;
    // 原样写入最终 gain field，供 CompensateSeamsShader 的设备专属 alpha 分支使用。
    std::int32_t device_type = 0;
};

struct DjiSimpleStitchOptions {
    BlendOptions blend;
    // true 对应 simpleStitchSeams 的宿主前导；equal/equal-mask selector 必须
    // 设为 false，因为产品根本不进入 calcSunGlare 或 low 构造。
    bool run_sun_glare_host = true;
    // simpleStitchSeams 会先走传统 PISFlowAB::calcSunGlare。gamma 为 nullptr
    // 时只刷新产品 low，不执行防眩光 render；关闭开关但提供 gamma 时原样返回。
    // device_type 只保留高层路由语义。
    bool enable_sun_glare = false;
    const ConstImageView* sun_glare_gamma = nullptr;
    std::int32_t sun_glare_device_type = 2;
    // 为 true 且 exposure_gains 为空时，内部运行完整 Compensator 分析/求解链。
    bool compensate = false;
    // 调用方提供的已完成增益场优先；保留该入口便于复用或替换分析阶段。
    const DjiExposureGainField* exposure_gains = nullptr;
    DjiExposurePipelineOptions exposure;
};

struct DjiSimpleStitchResult {
    Image panorama;
    DjiWarpedMaskBoundaries boundaries;
    // 未启用补偿时为空；内部计算时返回实际使用的增益场。调用方提供增益时不复制。
    DjiExposureGainField computed_exposure_gains;
    bool compensated = false;
    std::optional<Image> sun_glare_gamma;
};

struct DjiFlowStitchOptions {
    DjiPisFlowOptions flow;

    // calcBidirection 先生成 low，再可选修改 full U/D，光流继续复用修改前 low。
    // 该顺序由 seam 入口内部保证；gamma 为 nullptr 时跳过实际防眩光 render，
    // 关闭开关但提供 gamma 时原样返回。
    bool enable_sun_glare = false;
    const ConstImageView* sun_glare_gamma = nullptr;
    // 仅 dynamic 的 initWithStitcherInfo: 读取该档位；simple 的惰性构造
    // 硬编码正常档，dispatcher 会按产品忽略顶层同名开关。
    bool sun_glare_low_level = false;
    std::int32_t sun_glare_device_type = 2;

    // 仅供整幅双鱼眼便捷入口选择近似 seam 高度；产品默认属性为 0.038。
    // 已提取 seam 的严格入口不会再次使用该值。
    float seam_overlap_ratio = 0.038F;

    // 视频可选的持久 PIS 状态。单帧保持为空；跨调用传同一状态可复现 Studio
    // 的时域运动自适应 EMA。
    DjiPisTemporalState* temporal_state = nullptr;

    // lowLevelColorBlend 为 false 时 FlowStitchWarpFusion 默认 MultiBand；
    // 这也是 Stitcher 零初始化后的产品默认值。
    BlendOptions blend{
        BlendMode::multiband_low_high, 1.0, 1.0, {}, 2};

    // 对应 FlowStitchWarpFusion 的 isDynamic。为 false 时继续使用建立重映射时
    // 产生的静态掩码边界。
    bool update_dynamic_boundaries = true;

    // 独立 Compensator 链的可选结果。提供时在光流 warp 后应用补偿，并选择
    // 产品的 0.99 边界阈值；否则阈值为 0.5。
    const DjiExposureGainField* exposure_gains = nullptr;

    // exposure_gains 为空时可直接要求高层入口运行完整 Compensator 普通路径。
    bool compensate = false;
    DjiExposurePipelineOptions exposure;

    // NNColorSeamProcessor 路由仍把 isCompensate 视为已补偿，并以 0.99 重扫
    // warp 边界，但它会跳过普通 Compensator。仅供产品 dispatcher 表达这一
    // 已恢复分支；底层调用方通常保持 false。
    bool compensated_coverage_without_exposure_gains = false;
};

struct DjiFlowStitchResult {
    Image panorama;
    DjiBidirectionalFlow flow;
    DjiWarpedMaskBoundaries boundaries;
    // 整幅双鱼眼便捷入口送入 seam 内核的近似中央全景行范围；该范围不是
    // Studio PanoRectPass 的 CSV/EIS mesh 提取结果。
    std::size_t seam_crop_y = 0;
    std::size_t seam_crop_height = 0;
    std::optional<Image> sun_glare_gamma;
};

struct DjiAiFlowStitchOptions {
    DjiPisFlowAiOptions flow;

    // top/bottom 同时参与两层不同精度的产品逻辑：整幅便捷入口先用它们和
    // inner_ratio 近似提取 Hwide；严格 seam 入口再按原始 float 比例计算 core。
    // 比例不等时，普通 aiStitchSeams 固定融合 upper 尾部与 lower 头部，并把
    // upper 头部/lower 尾部 cap 回填成高度 2*Hwide-core 的输出。两者均须 >=1。
    float seam_crop_ratio_top = 1.0F;
    float seam_crop_ratio_bottom = 1.0F;
    float seam_inner_ratio = 0.1F;

    // 视频跨帧复用；为空时保持静态图/单帧行为。该状态由 PISFlowAi 的
    // prepareMotionAiShader 与 EMAMotionFilterFusedShader 链更新。
    DjiPisFlowAiTemporalState* temporal_state = nullptr;

    // 视频可复用同一个 finder，以保留 Studio 动态 seam 的帧间约束；
    // 为空时单帧调用会创建无历史状态的 finder。
    DjiDynamicSeamFinder* seam_finder = nullptr;

    // 普通 aiStitchSeams 默认进入 NovelLinearBlendWithSeam；DEVICE_TYPE 4、
    // isCompensate=true 且低级颜色调整开启时，dispatcher 会改成
    // NNColorSeamProcessor::runAndBlend 对应的 seam_linear_ai_color。
    BlendOptions blend{
        BlendMode::seam_linear, 1.0, 1.0, {}, 2};

    // 可选的 Compensator 增益场；提供后在 warp 与融合之间应用曝光补偿。
    const DjiExposureGainField* exposure_gains = nullptr;

    // exposure_gains 为空时可直接要求高层入口运行完整 Compensator 普通路径。
    bool compensate = false;
    DjiExposurePipelineOptions exposure;

    // DEVICE_TYPE 4 的 NNColor seam 路由跳过普通 Compensator，但仍按
    // isCompensate=true 使用 0.99 边界阈值。仅供产品 dispatcher 设置。
    bool compensated_coverage_without_exposure_gains = false;
};

struct DjiAiFlowStitchResult {
    Image panorama;
    DjiPisFlowAiResult flow;
    DjiWarpedMaskBoundaries boundaries;
    // 已换算到完整全景图坐标系的逐列 seam。
    std::vector<std::int32_t> seam_y;
    std::size_t seam_crop_y = 0;
    std::size_t seam_crop_height = 0;
};

// 下列三个结果对应 DualStitcher 的原生 seam 纹理层。它们与整幅双鱼眼
// 便捷结果分开，避免把应用上游的重映射/裁剪和下游的全景回填误算进产品内核。
struct DjiSimpleSeamStitchResult {
    Image seam;
    DjiWarpedMaskBoundaries boundaries;
    DjiExposureGainField computed_exposure_gains;
    bool compensated = false;
    std::optional<Image> sun_glare_gamma;
};

struct DjiFlowSeamStitchResult {
    Image seam;
    DjiBidirectionalFlow flow;
    DjiWarpedMaskBoundaries boundaries;
    std::optional<Image> sun_glare_gamma;
};

struct DjiAiFlowSeamStitchResult {
    Image seam;
    // flow/alignment 和下面的边界、路径来自 core 域；边界与路径已平移到
    // 最终 seam 坐标。比例不等时 seam.height=2*输入 Hwide-core 高度。
    DjiPisFlowAiResult flow;
    DjiWarpedMaskBoundaries boundaries;
    // seam 纹理自身坐标系中的逐列路径。
    std::vector<std::int32_t> seam_y;
};

enum class DjiStudioStitchType : std::int32_t {
    dynamic_flow = 0,
    simple = 1,
    equal_weights = 2,
    ai_flow = 3,
    equal_weights_with_mask = 4,
    // 正式整图应用会为 type 5 初始化四 seam 的 RawStitcher；同步两 seam
    // selector 若被直接传入 5 则按其 default 分支走 simple。
    raw = 5,
};

// Stitcher::initWithStitcherInfo: 对产品字符串的精确映射。该值与应用层
// stitch_type 无关；尤其 stitch_type=3 并不必然表示 DEVICE_TYPE 3。
enum class DjiStudioDeviceType : std::int32_t {
    type_2 = 2,
    type_3 = 3,
    type_4 = 4,
};

// MLTSeamExtractingNode 与 StitcherSharedContext 的尺寸参数。half_size 对应
// PanoContext+0x98，允许保留产品中的 double 计算；输出宽为 trunc(2*S)。
struct DjiStudioSeamGeometryOptions {
    double half_size = 0.0;
    std::int32_t stitch_type = 0;
    bool high_precision = false;
    float seam_overlap_ratio = 0.038F;
    float high_precision_ratio = 0.2F;
    float ai_crop_ratio_top = 1.0F;
    float ai_crop_ratio_bottom = 1.0F;
    float ai_inner_ratio = 0.1F;
};

struct DjiStudioSeamGeometry {
    std::size_t width = 0;
    // PanoRectPass 输出的 H；AI 时这是 Hwide。
    std::size_t extracted_height = 0;
    // 普通 AI 内部可进一步裁出的 H；非 AI/HighPrecision 与 extracted_height 相同。
    std::size_t core_height = 0;
    bool uses_ai_wide_height = false;
};

// MLTStitcherNode 的应用层分发配置。类型的 fallback 具有调用路径语义：同步
// 两 seam selector 对未知值（包括直接传入 5）走 simple；正式整图渲染对未知
// 值走 dynamic，而 5 属于独立四 seam raw ABI。版本锁定的产品 Host
// 不可用时会明确报错，绝不以普通
// PISFlowAi 或其他近似后端静默替代。
struct DjiStudioStitchOptions {
    std::int32_t stitch_type = 0;
    // 1.1.45 的已知映射：10.1.0→2、10.2.0→4、53.0.0→3，其他→2。
    std::string product_version = "53.0.0";
    bool high_precision = false;
    bool enable_sun_glare = false;

    // 原始双鱼眼便捷入口尚未复现产品的 PanoRectPass/PanoSpherePass。默认
    // fail-closed，避免把中央裁剪近似误当作 Studio 整图 1:1；只有调用方明确
    // 接受该便携近似时才设为 true。已提取 seam 的严格接口不读取此开关。
    bool allow_approximate_pano_passes = false;

    // 并行拼接由 AVFRuntimeConfig 的独立总开关和 8 位 mask 共同控制。配置
    // 缺失时的代码 fallback 为 false/0xff；本次审查机器上 1.1.45 的
    // PerformanceSettings 则显式把总开关设为 true。mask bit 0 对应 dynamic，
    // bit 1 对应 AI。只有 10.1.0、10.2.0、00.1.0 在非 HighPrecision 模式
    // 下进入 Sep 后端。此结构默认采用本次已审计环境的有效 profile；需要复现配置
    // 缺失的底层 fallback 时显式传 false，不能只根据 mask 推断已启用。
    bool enable_parallel_stitching = true;
    std::uint8_t parallel_stitching_mask = 0xffU;

    // simple/dynamic 的传统 PISFlowAB 使用 RGBA8/BGRA8 gamma；为 nullptr
    // 等价于 Objective-C nil，即使 enable_sun_glare=true 也跳过实际 render。
    // 指针不转移所有权，dispatcher 会在返回结果中给出被覆写后的紧密副本。
    const ConstImageView* sun_glare_gamma = nullptr;
    // 影响传统 dynamic 以及普通并行 Sep 初始化；simple 固定正常档，
    // DEVICE_TYPE 3 则由 DjiPisFlowAiAbOptions::sun_glare_low_level 单独确定。
    bool sun_glare_low_level = false;

    // DEVICE_TYPE 3 的 AI 路径使用独立 PISFlowAiAB Host。Host 与 gamma 均由
    // 调用方持有；只有 enable=true 且 gamma 非空时运行 SG，并要求固定
    // 789×394 RGBA16Float。其余三种组合均按产品跳过，非空 gamma 原样返回。
    DjiPisFlowAiAbHost* ai_ab_host = nullptr;
    const DjiPisFlowAiAbGammaView* ai_ab_gamma = nullptr;

    // 三个并行白名单产品的 AI 路径使用 PISFlowAi_Sep。其 gamma 是独立的
    // 789×394 RGBA16Float 契约，不能复用传统路径的 8 位 gamma。Host 的
    // 产品、wide/core 几何、crop ratio、格式及 low-level 初始化属性必须
    // 与本次分发一致。
    DjiPisFlowAiSepHost* pis_flow_ai_sep_host = nullptr;
    const DjiPisFlowAiSepGammaView* pis_flow_ai_sep_gamma = nullptr;
    // true 是 Studio 正式 dInfer 优先路由；false 仅用于显式 MNN 研究入口。
    // dispatcher 会与 Host 初始化值严格匹配，禁止悄悄切换后端。
    bool ai_sep_use_dinfer = true;

    // dynamicStitchSeam 的三个独立运行时开关。主编辑路径三者均为 false；
    // proxy/transcode 会打开后两个 low-level 开关。dynamic 中 color-adjust
    // 在 DEVICE_TYPE 2/3 也会改变普通 Compensator 的 apply 阶段；在
    // DEVICE_TYPE 4 且 compensate=true 时则改走 NNColor 并旁路 Compensator/
    // useLSC。普通 AI 只有后一种 DEVICE_TYPE 4 NNColor 行为。
    bool use_lsc = false;
    bool low_level_color_adjust = false;
    bool low_level_color_blend = false;

    // high_precision=true 时提供下方源码管线或两种旧 Host 之一。完整 Host 支持产品的
    // StepA→可选 AI 补偿→StepB；旧 Host 只支持不补偿的 ml_fis 内核。DJI
    // Studio 1.1.45 的三参数入口固定 useLSC=false，因此这里的 use_lsc 在
    // HighPrecision 分支会按产品忽略。两个 Host 不得同时提供。
    // 指针不转移所有权；Host 的跨帧状态由调用方持有。
    // 1.2.11 source-only StepA/StepB pipeline. Owns no private runtime;
    // caller owns its models and temporal state. Mutually exclusive with both
    // legacy Hosts. Compensation is not yet implemented by this route.
    DjiHighPrecisionPipeline* high_precision_pipeline = nullptr;
    DjiHighPrecisionHost* high_precision_host = nullptr;
    DjiHighPrecisionCompensationHost* high_precision_compensation_host = nullptr;

    // 三个白名单产品的并行 dynamic 都使用 PISFlowAB_Sep。Host 的产品、
    // 尺寸、格式和 low-level 初始化属性必须与本次分发完全一致。并行 AI 的
    // PISFlowAi_Sep 使用不同后端，不得混用。
    DjiPisFlowAbSepHost* pis_flow_ab_sep_host = nullptr;

    // 非并行 dynamic 与 DEVICE_TYPE 2/4 ordinary AI 的完整产品 selector Host。
    // 提供后由它接管整条 selector；严格 seam 分派的非并行 ordinary AI
    // 无条件要求此 Host，因为 portable MNN 只有数值误差级 oracle。dynamic 在
    // compensate=true 时也必须提供，因为 useLSC=false 仍会执行产品
    // Compensator/专用 blend；type 4 NNColor 同样不能由 portable 实现冒充。
    // 指针不转移所有权，初始化属性必须与本配置逐项一致。
    DjiTraditionalCompensationHost* traditional_compensation_host = nullptr;

    // simple、dynamic 和普通 DEVICE_TYPE 2/4 AI 的统一补偿配置。equal
    // selector 不接收它；DEVICE_TYPE 3 的应用层固定向 PISFlowAiAB 传 false。
    bool compensate = false;
    const DjiExposureGainField* exposure_gains = nullptr;
    DjiExposurePipelineOptions exposure;

    // 简单/等权路径使用该项的增益参数；dispatcher 会按 stitch_type 覆盖 mode。
    BlendOptions simple_blend;
    // Studio dispatcher 会按 product_version 把 flow.flow.coarsest_scale
    // 强制为 DEVICE_TYPE 2/4→1、DEVICE_TYPE 3→2；底层直接 API 才读取调用值。
    DjiFlowStitchOptions flow;
    DjiAiFlowStitchOptions ai_flow;
};

struct DjiStudioStitchResult {
    Image panorama;
    DjiStudioStitchType resolved_type = DjiStudioStitchType::dynamic_flow;
    std::optional<Image> sun_glare_gamma;
    bool used_nn_color_adjustment = false;
};

// MLTStitcherNode 已经收到 up/down seam 之后的严格分发结果。原始鱼眼提取和
// 最终球面回填属于 PanoRectPass/PanoSpherePass，不混入该结果。
struct DjiStudioSeamStitchResult {
    Image seam;
    DjiStudioStitchType resolved_type = DjiStudioStitchType::dynamic_flow;
    DjiStudioDeviceType device_type = DjiStudioDeviceType::type_2;
    bool used_high_precision = false;
    bool high_precision_compensated = false;
    std::uint64_t high_precision_stitch_status = 0;
    bool used_parallel_stitching = false;
    std::uint64_t parallel_stitch_status = 0;
    bool used_traditional_product_host = false;
    bool used_product_compensator = false;
    std::uint64_t traditional_stitch_status = 0;
    bool used_nn_color_adjustment = false;
    std::optional<Image> sun_glare_gamma;
    DjiPisFlowAiAbGammaImage ai_ab_gamma;
    bool has_ai_ab_gamma = false;
    // DEVICE_TYPE 3 产品 Host 内部真实 MNN 最终对齐场与逐列阈值。该几何位于
    // PISFlowAiAB 的 180° 翻转/上下换序坐标系；高位深调用方必须遵循
    // DjiPisFlowAiAbResult 的同一方向契约，不能直接用于原始 seam。
    DjiPisFlowAiResult ai_ab_internal_flow;
    bool has_ai_ab_internal_flow = false;
    std::uint64_t ai_ab_stitch_status = 0;
    DjiPisFlowAiSepGammaImage ai_sep_gamma;
    bool has_ai_sep_gamma = false;
    // 普通并行 AI 的私有最终 flow 与 NovelLinearBlendWithSeam 三个逐列
    // 缓冲。只有 has_ai_sep_replay_geometry=true 时，调用方才能把它们用于
    // 未补偿 DEVICE_TYPE 2 的高位深重放。
    DjiPisFlowAiResult ai_sep_internal_flow;
    DjiWarpedMaskBoundaries ai_sep_warped_boundaries;
    std::vector<std::int32_t> ai_sep_blend_seam_y;
    bool has_ai_sep_replay_geometry = false;
    DjiPisFlowAiSepCompensationReplay ai_sep_compensation_replay;
    bool has_ai_sep_compensated_replay = false;
    // 与本次普通并行 AI seam 同帧生成的 Cylinder CPST color-adjust 数据。
    // false 时数据为空，调用方不得复用上一帧或静默关闭颜色补偿。
    DjiPisFlowAiSepCpstPayload ai_sep_cylinder_cpst;
    bool has_ai_sep_cylinder_cpst = false;
};

// build 26798 的 AiCompensateAndSeamBlendShader CPU/RGBA16 重放。
// 两张输入必须是同一次私有 flow 生成的 warped imageL/imageR；payload、
// boundary 与 seam_y 必须来自同一次 compensate=true selector。
Result<Rgba16Image> blendDjiPisFlowAiSepCompensatedRgba16(
    const ConstRgba16ImageView& image_l,
    const ConstRgba16ImageView& image_r,
    const DjiWarpedMaskBoundaries& boundaries,
    const std::vector<std::int32_t>& seam_y,
    const DjiPisFlowAiSepCompensationReplay& compensation,
    std::int32_t device_type = 2);

// Studio NovelLinearBlendShader 为 imageR（下方/master seam）输出的精确权重。
// shader 只融合重叠区中间一半，float 转整数向零截断；两个端点重合时强制一像素区间。
float djiNovelLinearMasterWeight(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::size_t panorama_height,
    std::size_t row) noexcept;

// PISFlowAiAB 的 NovelLinearBlendShrinkShader 为 imageR（下方/master seam）
// 输出的精确权重；普通 NovelLinear 区间会进一步收窄到高度的 35%～65%。
float djiNovelLinearShrinkMasterWeight(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::size_t panorama_height,
    std::size_t row) noexcept;

// Studio SeamBlendShader 输出的精确 imageR/master 权重。内核以 seam_y 为中心
// 放置 110 行过渡并裁到有效重叠的内部 90%；整数转换向零截断。
float djiSeamLinearMasterWeight(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::int32_t seam_y,
    std::size_t panorama_height,
    std::size_t row) noexcept;

// 建立与 Studio f-theta CPU 网格相同的静态相机域基础：Studio 方向球面射线、
// DNG ExtrinsicType=0 矩阵、f-theta 投影和 35%/65% master/slave 重叠。
// 动态光流 seam 精修属于后续层，本 API 不隐含该步骤。
Result<PanoramaRemap> buildPanoramaRemap(
    const PanoramaCalibration& calibration,
    std::size_t master_width,
    std::size_t master_height,
    std::size_t slave_width,
    std::size_t slave_height,
    const RemapOptions& options,
    const ViewHoldOptions& view_hold = {});

Result<Image> applyPanoramaRemap(const ConstImageView& master,
                                const ConstImageView& slave,
                                const PanoramaRemap& remap,
                                const BlendOptions& blend = {});

// 真正的高位深便携路径：输入、双线性采样、增益、融合和输出始终使用
// uint16/double，不经过 Image/UNORM8。当前支持 NovelLinear、
// NovelLinearShrink、SeamLinear、EqualWeights 与 EqualWeightsWithMask；依赖
// 8 位产品 shader/MNN 的 multiband 和 AI-color 模式会明确返回 unsupported。
Result<Rgba16Image> applyPanoramaRemapRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const PanoramaRemap& remap,
    const BlendOptions& blend = {});

Result<Rgba16WarpedPair> renderPanoramaRemapViewsRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const PanoramaRemap& remap);

// 对调用方已经 warp 的 RGBA16 全景执行相同的线性融合权重。alpha 是
// 0..65535 UNORM；非 mask 模式沿用产品语义，把输出 alpha 写为 65535。
Result<Rgba16Image> blendDjiWarpedPanoramaRgba16(
    const ConstRgba16ImageView& image_l,
    const ConstRgba16ImageView& image_r,
    const DjiWarpedMaskBoundaries& boundaries,
    const BlendOptions& blend = {});

// 渲染 Studio 命名为 imageL/imageR 的两张全景尺寸 texture。imageL/upper
// 来自 slave 相机，imageR/lower 来自 master；无效几何为透明黑，不应用融合或标量增益。
Result<DjiFlowWarpedPair> renderPanoramaRemapViews(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaRemap& remap);

// 在两张已 warp 的全景视图上运行恢复出的 Studio 融合内核。这是
// FlowStitchWarpFusion 的融合半段，也可用于调用方自行管理曝光补偿之后。
Result<Image> blendDjiWarpedPanorama(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const DjiWarpedMaskBoundaries& boundaries,
    const BlendOptions& blend = {});

// 把已恢复的 Compensator 普通子阶段按产品顺序组合为最终逐列增益场：
// histogram prepass -> block analysis -> Y/Cr/Cb statistics -> calcGains ->
// postProcessGains。该 API 也供三套高层拼接入口的 compensate 开关复用。
Result<DjiExposureGainField> computeDjiExposureGainField(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiExposurePipelineOptions& options = {});

// 直接复现 simpleStitchSeams 的 seam 纹理层：可选补偿、0.5/0.99 alpha
// 边界扫描以及所选融合。Studio 应用分发会把融合固定为 novel_linear。
Result<DjiSimpleSeamStitchResult> stitchDjiSimpleSeams(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiSimpleStitchOptions& options = {});

// 直接把两张产品 seam 纹理交给 DJI Studio 1.1.45 的 HighPrecision Host。
// 该 ABI 严格要求物理 BGRA8 与初始化时完全相同的尺寸；当前只对应已验证的
// isCompensate=false 路径，调用方不得把普通 CPU 拼接当作失败回退。
Result<Image> stitchDjiHighPrecisionSeams(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionHost& host);

// 直接调用完整产品 runtime 的 HighPrecision 四参数底层 selector。该入口
// 保留 use_lsc 以便验证 framework 私有行为；DJI Studio 1.1.45 应用分发只
// 调用固定 useLSC=false 的三参数重载，因此上层 dispatcher 不会透传 true。
Result<DjiHighPrecisionCompensationResult>
stitchDjiHighPrecisionSeamsWithCompensation(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionCompensationHost& host,
    bool compensate,
    bool use_lsc = false);

// 直接复现 FlowStitchSeams 的 seam 纹理层。默认 isDynamic=true，因此 warp
// 后会重扫边界；关闭时调用方须在 blend.seam_y 之外自行采用底层 API 管理
// 静态边界，整幅便捷入口会使用重映射阶段的边界。
Result<DjiFlowSeamStitchResult> stitchDjiSeamsWithDjiPisFlow(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiFlowStitchOptions& options = {},
    const DjiWarpedMaskBoundaries* static_boundaries = nullptr);

// 直接复现 aiStitchSeams 的普通 PISFlowAi seam 层：按原始 float crop ratio
// 截取 core、执行网格推理/动态 seam/AI warp/可选补偿/融合，再按产品固定
// 方向回填上下 cap。比例相等时 core 与输出均保持输入 Hwide。
Result<DjiAiFlowSeamStitchResult> stitchDjiSeamsWithDjiPisFlowAi(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiAiFlowStitchOptions& options = {});

// Studio simpleStitchSeams 高层入口：先渲染两张 RGBA8 seam texture，可选曝光
// 补偿，再以 0.5（补偿后 0.99）扫描真实 alpha 边界，最后执行指定融合。
Result<DjiSimpleStitchResult> stitchDualFisheyeSimpleDji(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold = {},
    const DjiSimpleStitchOptions& options = {});

Result<Image> stitchDualFisheye(const ConstImageView& master,
                               const ConstImageView& slave,
                               const PanoramaCalibration& calibration,
                               const RemapOptions& remap_options,
                               const ViewHoldOptions& view_hold = {},
                               const BlendOptions& blend = {});

// 16 位整图便捷组合。几何边界与 8 位 stitchDualFisheye 相同，但像素通路
// 独立，不会把 10-bit/12-bit 解码结果降为 8 位后再升位。
Result<Rgba16Image> stitchDualFisheyeRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold = {},
    const BlendOptions& blend = {});

// 整幅双鱼眼便捷组合：先建立本库的 f-theta/方向锁定全景视图，再按产品默认
// 0.038 高宽比选取中央近似 seam。Studio 实际使用 CSV/EIS mesh 的 PanoRectPass
// 与 PanoSpherePass；需要逐像素对齐时应调用上面的 extracted-seam API。
Result<DjiFlowStitchResult> stitchDualFisheyeWithDjiPisFlow(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold = {},
    const DjiFlowStitchOptions& options = {});

// 整幅双鱼眼便捷组合：静态 f-theta/view-hold 重映射、按普通 AI 默认 0.1
// 高宽比选择的中央近似 seam，以及 seam 级 PISFlowAi。模型/warp 核心保留，
// 但本入口不代替产品 PanoRectPass/PanoSpherePass 的 mesh 提取与球面回填；
// 因而非对称 top/bottom（会产生扩展 cap 输出）会明确拒绝，不做错误坐标回填。
Result<DjiAiFlowStitchResult> stitchDualFisheyeWithDjiPisFlowAi(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold = {},
    const DjiAiFlowStitchOptions& options = {});

// 保留的同步两 seam resolver：0..4 使用对应 selector，5 与其他未知值均走
// simple。它不能用于正式整图 render 或 seam 几何决策。
DjiStudioStitchType resolveDjiStudioStitchType(
    std::int32_t stitch_type) noexcept;

// 正式整图 plane/cylinder render 的 resolver：5 返回 raw，其他未知值回退
// dynamic。当前双鱼眼便捷 API 缺少 raw 的四张 seam，因此会明确拒绝 raw。
DjiStudioStitchType resolveDjiStudioWholeImageStitchType(
    std::int32_t stitch_type) noexcept;

DjiStudioDeviceType resolveDjiStudioDeviceType(
    std::string_view product_version) noexcept;

// 精确复现 -[DualStitcher isParallelStitchingEnabled] 的纯路由判断。这里读取
// 原始 stitch_type：只有恰好为 0 或 3 才检查 mask，未知值不会沿用最终
// dispatcher 的 dynamic 回退；simple/equal/equal-mask、HighPrecision、非
// allowlist 产品始终返回 false。
bool isDjiStudioParallelStitchingEnabled(
    std::int32_t stitch_type,
    std::string_view product_version,
    bool high_precision,
    bool enable_parallel_stitching,
    std::uint8_t parallel_stitching_mask) noexcept;

// 按产品的 double/float 收窄点以及 fcvtas/fcvtms/最近偶数舍入顺序计算 seam
// 尺寸；该函数只恢复几何，不生成 CSV/EIS mesh 或像素。
Result<DjiStudioSeamGeometry> calculateDjiStudioSeamGeometry(
    const DjiStudioSeamGeometryOptions& options);

// 复现 MLTStitcherNode 对两张“已由产品 extractor 生成”的 seam 的分发。
// HighPrecision 先于 stitch_type；该同步两 seam selector 对 type 5 和其他
// 未知类型都走 simple。53.0.0 的 PISFlowAiAB 必须显式提供版本锁定 Host，
// 不能落到普通 AI 近似路径。
Result<DjiStudioSeamStitchResult>
stitchExtractedDjiSeamsWithDjiStudioDispatch(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiStudioStitchOptions& options = {},
    const DjiWarpedMaskBoundaries* static_boundaries = nullptr);

// 原始双鱼眼便捷组合。它用本库的 f-theta PanoramaRemap 生成全景视图，无法
// 代替 Studio 的 CSV/EIS/mask PanoRectPass 与 PanoSpherePass；默认明确拒绝。
// 只有 allow_approximate_pano_passes=true 时才运行中央裁剪近似，且只保证其中
// 被调用的 seam 算法语义，不把完整投影/回填标记为 Studio 逐像素 1:1。
Result<DjiStudioStitchResult> stitchDualFisheyeWithDjiStudioDispatch(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold = {},
    const DjiStudioStitchOptions& options = {});

// 直接从已解析 DNG 元数据构造方向锁定请求。参考姿态由调用方持有，通常取首帧。
Result<ViewHoldOptions> makeDngViewHold(
    const DngMetadata& current_frame,
    const Quaternion& reference_imu_to_world);

// 建立与 DNG 路径相同的全景到 IMU 标定，但逐帧姿态来自已解码的
// djmd/xtmd ProductMeta 样本。
Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const PanoramaCalibration& calibration,
    const Quaternion& reference_imu_to_world);

// 从视频 ProductMeta 内嵌的 master Innate 标定恢复全景到 IMU 外参。
// oq101 不得使用单位四元数占位；缺少静态标定时返回错误，交由调用方明确选择
// 无增稳 fallback。
Result<Quaternion> djiVideoPanoramaToImu(
    const DjiVideoMetadata& metadata);

// 直接使用 DjiVideoMetadata::calibration 的便捷重载，适合 OSV/MP4 流式工具。
Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& reference_imu_to_world);

// 用于滚动快门校正方向锁定的切片时序重载。相邻帧可选，因为 OQB101/WAB530
// 可在当前帧中直接嵌入前一/当前/后一姿态组。
Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const PanoramaCalibration& calibration,
    const Quaternion& reference_imu_to_world,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

// 与上方切片时序重载相同，但标定直接取自视频内嵌 PanoDewarpParams。
Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& reference_imu_to_world,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

// 静态 DJI remap 已经包含镜头投影时，可由调用方直接提供该 remap 方向下的
// panorama_to_imu，而不必为了 ViewHold 再构造一份 f-theta 标定。
Result<ViewHoldOptions> makeVideoViewHoldFromPanoramaToImu(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& reference_imu_to_world,
    const Quaternion& panorama_to_imu,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame = nullptr,
    const VideoImuFrame* next_frame = nullptr);

}  // namespace panostitchkit
