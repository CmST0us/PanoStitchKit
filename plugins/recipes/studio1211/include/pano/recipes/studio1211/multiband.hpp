#pragma once

// 多频段与线性融合，以及 NN 颜色增益。
//
// 融合决定两路在重叠区怎么合成一路：多频段按频率分层混合，线性融合按
// 位置直接插值。哪一种由配方选，不由画面内容自适应——自适应会让相邻帧
// 用不同的融合方式，接缝随之跳变。
//
// 权重构造在 multiband_weights.hpp，那部分先迁的；这里是融合本体与
// NN 颜色增益。

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/multiband_weights.hpp"

namespace pano::recipes::studio1211 {

// DJI Studio multibandBlendOptShader 系列输出的逐像素权重。image_l 是
// 上方/slave warp 视图，image_r 是下方/master 视图。

// FlowBlender::MultiBandBlendLowHighFrequOpt 使用的精确非 seam 权重构造；
struct MultiBandOptions {
    // 产品宿主对两条已恢复的低/高频路径都写入整数常量 2。为 shader oracle
    // 测试和兼容调用方保留可配置性。
    std::int32_t band_step = 2;
    // 为空选择 multibandBlendOptShader；每列提供一个全景行时选择
    // multibandBlendOptSeamShader。
    std::vector<std::int32_t> seam_y;
};

// multibandBlendGainOptShader 使用的浮点增益堆叠 texture。数值采用 Metal
// shader 的归一化 0..1 颜色域，但校正图夹取前增益乘数可大于 1。
struct GainTexture {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<std::array<float, 4>> pixels;

    Status validate() const;
};

// 从 AIR 元数据恢复的精确 28 字节 DiffuseGainParams 布局。top/bottom 是学习型
// seam 条带以外的扩散宽度；combinedHeight 是完整输出坐标域，刻意不依赖二者之和。
struct DiffuseGainParams {
    std::int32_t seamHeight = 0;
    std::int32_t topRows = 0;
    std::int32_t bottomRows = 0;
    std::int32_t combinedHeight = 0;
    float fraction_at_end = 0.0F;
    float chroma_ratio = 1.0F;
    std::int32_t gain_mode = 0;
};

struct MultiBandGainMaps {
    GainTexture upper;
    GainTexture lower;
    // 仅在 gain_mode==2 时读取。此模式下 Studio 把 upper/lower 当作乘法图，
    // 把这两张当作加法图。
    GainTexture upper_add;
    GainTexture lower_add;
};

// Studio 嵌入 nn_color 模型的原始输出。模型接收两张固定训练形状 768×29 的
// 归一化 RGB seam 条带，内部做水平环形 padding，并为每张视图输出 192×29
// 残差条带。RGB 是 tanh 后的 [-1,1]，alpha 置 1。调用方自行复现
// NNColorSeamProcessor 周边裁剪/缩放和增益堆叠时可使用该底层入口。
struct NnColorModelOutput {
    GainTexture upper_residual;
    GainTexture lower_residual;
};

Result<NnColorModelOutput> runNnColorModel(
    const GainTexture& upper_seam,
    const GainTexture& lower_seam);

// 从 NNColorSeamProcessorInitConfig 读取并与嵌入模型张量核对的固定尺寸。
inline constexpr std::size_t kDjiNnColorInputWidth = 768;
inline constexpr std::size_t kDjiNnColorInputHeight = 29;
inline constexpr std::size_t kDjiNnColorOutputWidth = 192;
inline constexpr std::size_t kDjiNnColorOutputHeight = 29;

// Stitcher 方法 4 用精确 binary32 字面值（位模式 0x3ec2aaab）确定颜色补偿
// 条带尺寸，随后截断并清除最低位。73/192 表示目标比例，但边界尺寸的整数结果
// 由该 float 字面值决定，因此这里保留原值。
inline constexpr float kDjiNnColorCompensationHeightRatio =
    0x1.855556p-2F;

enum class NnColorBlendPath {
    // NNColorSeamProcessor::runAndBlend：中心裁剪补偿条带。
    seamLinear,
    // 两条 FlowBlender 融合路径预处理完整 warp 帧。
    novelLinear,
    multiband,
};

// Studio 把 Metal texture 转为 CHW float 前使用的宿主裁剪。crop_height==0
// 选择完整源图。默认值描述 NNColorSeamProcessor 全帧设置；Studio 方法 4
// AI 路径使用下方 makeNnColorBlendOptions()。
struct NnColorOptions {
    std::int32_t crop_y = 0;
    std::int32_t crop_height = 0;
    DiffuseGainParams diffuse = {
        29, 0, 0, 29, 1.0F, 0.5F, 0,
    };
};

// 复现 Studio 方法 4 的 NNColorSeamProcessor 初始化。三个融合路径共享返回的
// 扩散布局，但裁剪不同：seam_linear 使用居中补偿条带，NovelLinear/MultiBand
// 使用完整全景。
Result<std::int32_t> nnColorCompensationHeight(
    std::size_t panorama_height);

Result<NnColorOptions> makeNnColorBlendOptions(
    std::size_t panorama_height,
    NnColorBlendPath path);

// NNColorSeamProcessor 返回的完整学习图和两张 192×1 边缘堆叠。Studio 把上方
// 结果第 0 行和下方结果第 28 行复制到持久堆叠。
struct NnColorProcessorOutput {
    MultiBandGainMaps gain_maps;
    GainTexture upper_edge;
    GainTexture lower_edge;
    DiffuseGainParams diffuse;
};

// crop_and_resize_bilinear 后接 BGRA8 TextureToCHWFloat 的精确 CPU 等价实现：
// 归一化半像素双线性采样、UNorm8 量化、RGB 通道顺序及 alpha>=129 有效性门控。
Result<GainTexture> makeNnColorModelInput(
    const platforms::host::ImageSpan& source, std::int32_t cropY = 0,
    std::int32_t cropHeight = 0);

Result<NnColorProcessorOutput> prepareNnColorGains(
    const platforms::host::ImageSpan& upper_warped,
    const platforms::host::ImageSpan& lower_warped,
    const NnColorOptions& options = {});

struct NnColorBlendResult {
    platforms::host::ImageBuffer image;
    NnColorProcessorOutput color;
};

// 产品 MultiBand 路径：全帧裁剪/缩放、嵌入 NN 推理、加法增益扩散以及与
// multibandBlendGainOptShader 兼容的融合。
Result<NnColorBlendResult> blendNnColorMultiBand(
    const platforms::host::ImageSpan& upper_warped,
    const platforms::host::ImageSpan& lower_warped,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const NnColorOptions& options = {},
    std::int32_t band_step = 2);

Result<NnColorBlendResult> blendNnColorNovelLinear(
    const platforms::host::ImageSpan& upper_warped,
    const platforms::host::ImageSpan& lower_warped,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const NnColorOptions& options = {});

Result<NnColorBlendResult> blendNnColorSeamLinear(
    const platforms::host::ImageSpan& upper_warped,
    const platforms::host::ImageSpan& lower_warped,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>& seam_y,
    const NnColorOptions& options = {});

// gain AIR 中 apply_diffuse_for_mul_tex 的精确辅助实现。gain_mode==2 把乘数
// 向 1 扩散，其他模式把加法值向 0 扩散。
std::array<float, 4> applyDiffuseGain(
    const std::array<float, 4>& gain,
    float amount,
    float chroma_ratio,
    std::int32_t gain_mode) noexcept;

// 使用 Studio 固定 5×5 高斯低通和已恢复的双带 fragment shader 融合两张已
// warp 的全景尺寸图。warp 输入的无效区域必须像 Studio Metal texture 一样填零。
Result<platforms::host::ImageBuffer> blendMultiBandLowHigh(
    const platforms::host::ImageSpan& image_l,
    const platforms::host::ImageSpan& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandOptions& options = {});

// NNColorSeamProcessor 使用的 AI 颜色 seam 变体。它采样环绕的上下增益堆叠，
// 应用 DJI 余弦亮度/色度扩散，校正源和高斯 texture，再执行相同双带融合。
Result<platforms::host::ImageBuffer> blendMultiBandWithGain(
    const platforms::host::ImageSpan& image_l,
    const platforms::host::ImageSpan& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse,
    std::int32_t band_step = 2);

// 从 NovelLinearBlendWithGainShader 和 apply_gain_and_blend 恢复的增益感知
// 线性变体。校正和融合保持 float，直到最终一次 RGBA8 写入，与融合式 Metal
// 内核一致。
Result<platforms::host::ImageBuffer> blendNovelLinearWithGain(
    const platforms::host::ImageSpan& image_l,
    const platforms::host::ImageSpan& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse);

Result<platforms::host::ImageBuffer> blendSeamLinearWithGain(
    const platforms::host::ImageSpan& image_l,
    const platforms::host::ImageSpan& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>& seam_y,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse);

}  // namespace pano::recipes::studio1211
