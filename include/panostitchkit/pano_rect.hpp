#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/flow.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct DjiPisFlowAiSepCpstPayload;

// DJI Studio 1.1.45 build 26798 的 Osmo 360（10.1.0）正式 CPU PanoRect
// 网格。getInnateMeta(240) 把宽写成 240、高写成 240/2；这里的高度不是
// InnateMetadata 默认字段中尚未进入该调用链的 240。
constexpr std::size_t kDjiStudio101PanoRectGridWidth1145 = 240U;
constexpr std::size_t kDjiStudio101PanoRectGridHeight1145 = 120U;

// MTKTextureLoader 以 options=nil 加载 10.1 默认 mask 时得到
// BGRA8Unorm_sRGB。三色通道在原文件中逐像素相等，因此只保存 shader 读取的
// R 码值；采样时必须先执行 sRGB EOTF，再在线性域滤波。
struct DjiPanoRectSrgbMask {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::vector<std::uint8_t> encoded_red;
    // False for the 1.2.11 PNG fallback: sample code values without EOTF.
    bool srgb_sampling = true;
};

struct DjiPanoRectMaskPair {
    // PanoContext mask00/inward；CPU PanoRect shader 的 texture 2，与
    // camera 0 / master 使用同一组插值 UV。
    DjiPanoRectSrgbMask camera_0_master;
    // PanoContext mask01/outward；shader texture 3，对应 camera 1 / slave。
    DjiPanoRectSrgbMask camera_1_slave;
};

// 读取由 MTKTextureLoader options=nil 解码后导出的单通道 sRGB 码值 gzip。
// 解压尺寸必须精确等于 width*height，不接受截断或尾随解压数据。
Result<DjiPanoRectSrgbMask> loadDjiPanoRectSrgbMaskGzip(
    const std::string& path,
    std::size_t width,
    std::size_t height);

// 从版本锁定资源包读取 10.1 默认
// 101_mask_fisheye_91_8_l/r。派生资源保存的是 MTKTextureLoader 实际上传到
// BGRA8Unorm_sRGB 的 R 码值，避免不同 JPEG 解码器造成码值漂移。
Result<DjiPanoRectMaskPair> loadDjiStudio101PanoRectMasks1145(
    const std::string& resource_root = {});

// 1.2.11 FisheyeToCylinderEisPipeline default PNG mask contract: outward
// binds to master, inward to slave; both sample UNORM without sRGB EOTF.
// Uses the packaged decoded red-channel data; does not load Studio code.
Result<DjiPanoRectMaskPair> loadDjiStudio101PanoRectMasks1211(
    const std::string& resource_root);

// OQ102 host binding swaps product paths: 00 for master, 01 for slave.
Result<DjiPanoRectMaskPair> loadDjiStudio102PanoRectMasks1211(
    const std::string& resource_root);

struct DjiPanoRectCpuRemapPoint {
    float master_u = 0.0F;
    float master_v = 0.0F;
    float slave_u = 0.0F;
    float slave_v = 0.0F;
    // 对应 rectEisCpuMaskSamplingShader 的 MRT alpha，即 mask.r。值已经
    // 完成逐 texel sRGB EOTF、normalized-linear 采样和 binary16 收窄。
    float master_alpha = 0.0F;
    float slave_alpha = 0.0F;
    // bit 0：master UV 在闭区间 [0,1]^2；bit 1：slave UV 有效。
    // mask 为 0 不会清除有效位，因为产品仍输出未预乘的 raw RGB。
    std::uint8_t valid = 0U;
};

struct DjiPanoRectCpuRemap {
    std::size_t output_width = 0U;
    std::size_t output_height = 0U;
    std::size_t mesh_width = 0U;
    std::size_t mesh_height = 0U;
    std::vector<DjiPanoRectCpuRemapPoint> points;
};

// 把 buildDjiEisDualCameraCpuMesh/refineDjiEisPanoRollingCpuMesh 的 W×H
// float2 顶点属性按产品 rect triangle strip 栅格化到任意输出尺寸。每个格子
// 沿 bottom-left ↔ top-right 对角分成两片；目标采样位置是像素中心。函数使用
// buildDjiPanoRectCpuGrid 产生的实际 binary32 顶点位置，不把网格误写成双线性。
Result<DjiPanoRectCpuRemap> rasterizeDjiPanoRectCpuMesh(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height);

// 10.1.0 版本锁定便捷入口。只固定产品 mesh 为 240×120；最终 render 尺寸由
// 调用方指定，因此同一正式网格可输出 3840×1920 或 7680×3840。
Result<DjiPanoRectCpuRemap> rasterizeDjiStudio101PanoRectCpuMesh1145(
    const DjiEisDualCameraCpuMesh& mesh,
    std::size_t output_width,
    std::size_t output_height,
    const std::string& resource_root = {});

// ordinary Main10 PanoRect 的两个 BGRA8Unorm MRT。upper 对应
// camera 1/slave，lower 对应 camera 0/master；物理字节顺序都明确为 BGRA。
struct DjiPanoRectBgra8Pair {
    Image upper;
    Image lower;
};

// 复现 ordinary `rectEisCpuMaskSamplingShader` 的正式格式链：两眼输入为
// RGBA16Float/half，normalized-linear 采样后以 float fragment 写入两张
// BGRA8Unorm MRT。mask alpha 取代原图 alpha，RGB 不预乘；越界 UV 写透明黑。
// 这里不会先把 half 位型解释成 RGBA16Uint，也不会经过 `/257` 代理量化。
Result<DjiPanoRectBgra8Pair> renderDjiPanoRectCpuRemapBgra8(
    const ConstRgba16FloatImageView& master,
    const ConstRgba16FloatImageView& slave,
    const DjiPanoRectCpuRemap& remap);

// 与上面相同的 ordinary Main10 格式语义，但直接在 mesh 热循环内完成栅格、
// mask 和 half 原图采样，不分配逐像素 remap。
Result<DjiPanoRectBgra8Pair> renderDjiPanoRectCpuMeshBgra8(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    const ConstRgba16FloatImageView& master,
    const ConstRgba16FloatImageView& slave);

// 与 renderDjiPanoRectCpuMeshBgra8 使用完全相同的全幅 raster 坐标和采样
// 语义，但只分配并渲染 [first_row, first_row + row_count) 行。返回图像高度为
// row_count，局部第 0 行仍对应全幅 first_row。该入口用于产品只消费中央 seam
// 的路径，避免先生成两张完整 8K MRT 再建立裁剪视图；它不是改变投影或 seam
// 坐标的近似优化。row_count 必须非零且所选区间不得超过 output_height。
Result<DjiPanoRectBgra8Pair> renderDjiPanoRectCpuMeshBgra8Rows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    const ConstRgba16FloatImageView& master,
    const ConstRgba16FloatImageView& slave);

// 条件 16UI 实验路径：复现 CPU mask fragment 的两张 uint16 MRT。
// camera 0/master 写 lower，camera 1/slave 写 upper；RGB 用同一插值 UV
// 采原始 ushort，alpha 单独取默认 mask.r，绝不预乘 RGB。该 API
// 不代表 ordinary Main10 默认的 half→BGRA8 数值链。
Result<Rgba16WarpedPair> renderDjiPanoRectCpuRemapRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const DjiPanoRectCpuRemap& remap);

// 面向 8K 条件 16UI 实验链的融合入口：每个输出像素只遍历一次，在同一热循环内完成
// triangle-strip UV 插值、两张 sRGB mask 采样和两眼 RGBA16 采样。它不分配
// 每像素 remap（8K 时约 0.8 GiB），且按互不重叠的输出行并行写入；同一输入
// 在不同 worker 调度下仍得到逐像素确定的结果。masks 应由调用方在视频开始时
// 加载一次并跨帧复用。
Result<Rgba16WarpedPair> renderDjiPanoRectCpuMeshRgba16(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave);

// rectEisCpuCylinderSamplingShader/16UI 的 EffectControl ABI。Studio 把
// colorTexture0.height 与 paddingDict[height] 写入 buffer(0)；原图分支会按
// scale=1-2*padding/texture_height，把两眼 UV 变换为
// (uv-0.5)/scale+0.5。该变换只作用于外围原图，中央 seam 不再套 padding。
// `{0,0}` 保留为无 padding 的便捷值；padding>0 时 texture_height 必须严格
// 大于 2*padding。
struct DjiEisCpuCylinderEffectControl {
    std::int32_t texture_height = 0;
    std::int32_t padding = 0;
};

struct DjiEisCpuCylinderOptions {
    // 对应 PanoRectPass::getOverlapRatio() 写入 fragment buffer(1) 的值。
    // Osmo 360 10.1.0 普通 AI 路径在 7680x3840 输出上是 768/3840=0.2。
    float stitch_width = 0.2F;
    DjiEisCpuCylinderEffectControl effect_control;

    // intraFrameStabilize 不在 cylinder shader 内再次作用；它决定上游
    // fetchTexcoordBuffer 是否取 rolling-shutter Camera00/01 mesh。传入本函数
    // 的 mesh 必须已经是该帧最终 mesh，避免把增稳重复应用两次。
    bool mesh_contains_intra_frame_stabilization = true;
};

// 条件 16UI 实验路径：复现 eisCylinderPass 的 ushort 采样。cylinder framebuffer
// 顶部使用 colorTexture0/texCoord01（slave/Camera01），底部使用
// colorTexture1/texCoord00（master/Camera00），中央区域把 modelPosition.y 按
// stitch_width 归一化后采样 stitched_seam。texCoord02/顶点方向、严格
// </> 分支、越界黑色不透明、normalized bilinear 与 uint16 向零转换均按
// rectEisCpuCylinder16UISamplingShader 保留。
//
// 本入口对应 colorAdjust=0、enable_gamma=0 的基础 fragment。产品的
// cpst/sgGamma 可选颜色校正需要额外浮点纹理，不能静默用近似值代替。
Result<Rgba16Image> renderDjiEisCpuCylinderRgba16(
    const DjiEisDualCameraCpuMesh& mesh,
    const ConstRgba16ImageView& color_texture_0_slave,
    const ConstRgba16ImageView& color_texture_1_master,
    const ConstRgba16ImageView& stitched_seam,
    std::size_t output_width,
    std::size_t output_height,
    const DjiEisCpuCylinderOptions& options = {});

// ordinary Main10 的基础 cylinder：两眼原图是 RGBA16Float，中央 AI seam
// 是 DualStitcher 输出的 BGRA8Unorm；fragment 以 float32 计算并写回
// RGBA16Float。几何、纹理顺序、分支边界与上面的 16UI oracle 共用，但不会
// 将 half 位型当作 ushort 归一化，也不会把 BGRA8 seam 人工升位成 RGBA16。
// 本入口只覆盖 colorAdjust=0 且不绑定 sgGamma 的基础分支。
Result<Rgba16FloatImage> renderDjiEisCpuCylinderRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    const ConstRgba16FloatImageView& color_texture_0_slave,
    const ConstRgba16FloatImageView& color_texture_1_master,
    const ConstImageView& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const DjiEisCpuCylinderOptions& options = {});

// ordinary Main10 的 colorAdjust=1 重载。cpst 是同一帧 PISFlowAi_Sep
// getCpstFactorsResult 的完整读回；函数按正式 7 张 float 纹理布局复现
// rectEisCpuCylinderSamplingShader：
//
//   0/1 factor YCrCb，2 alpha 双通道，3 mean-gray 双通道，
//   4/5 edge factor YCrCb，6 edge-alpha 双通道。
//
// modelPosition.x 先归一为横向 posx。按 framebuffer v=0 在顶、v=1 在底：
// 顶侧 `lower-ext<v<lower` 使用 factor00(y00/cr00/cb00)、alpha01/G 与
// edge factor00/edge-alpha01/G；底侧 `upper<v<upper+ext` 使用
// factor01(y01/cr01/cb01)、alpha00/R 与 edge factor01/edge-alpha00/R。
// 这里刻意使用 CPST key/slot 名，不把它再解释为物理 Camera00/01，避免与
// 顶部原图 slave/Camera01 的纹理顺序混淆。mean-gray 虽未被该 fragment
// 读取，仍作为正式纹理 3 严格校验，防止残缺 payload 被误认为可用。
// 该重载不启用可选 sgGamma；gamma 是另一条独立开关。
Result<Rgba16FloatImage> renderDjiEisCpuCylinderRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    const ConstRgba16FloatImageView& color_texture_0_slave,
    const ConstRgba16FloatImageView& color_texture_1_master,
    const ConstImageView& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options = {});

}  // namespace panostitchkit
