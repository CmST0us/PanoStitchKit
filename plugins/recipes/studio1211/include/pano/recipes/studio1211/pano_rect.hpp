#pragma once

// 全景矩形投影：遮罩、网格光栅化与渲染。
//
// 光栅化把 EIS 生成的稀疏网格展开成逐像素的采样表；渲染按这张表把两路
// 鱼眼采样到全景坐标。8 bit 与 16 bit 两条渲染路径**不是同一条**：8 bit
// 代理只负责产生几何，Main10 主链必须用 16 bit 路径直接采样原始像素，
// 不能把 8 bit 结果升位冒充高位深输出。
//
// 遮罩文件的解析在这里；**从哪个目录找这些文件**属于组合层——那需要知道
// 安装布局与版本锁定的资源包，配方不该知道。

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::recipes::studio1211 {

// AI Sep 路径导出的逐列补偿因子。柱面渲染按它逐列调整颜色；结构由上游的
// 补偿求解产生，这里只消费。
struct AiSepCpstPayload {
    std::size_t factor_width = 0;
    std::int32_t ext_alpha_h = 0;
    std::int32_t edge_ext_alpha_h = 0;

    std::vector<float> y00;
    std::vector<float> cr00;
    std::vector<float> cb00;
    std::vector<float> y01;
    std::vector<float> cr01;
    std::vector<float> cb01;
    std::vector<float> alpha00;
    std::vector<float> alpha01;
    std::vector<float> mean_gray00;
    std::vector<float> mean_gray01;

    std::vector<float> edge_y_00;
    std::vector<float> edge_cr_00;
    std::vector<float> edge_cb_00;
    std::vector<float> edge_y_01;
    std::vector<float> edge_cr_01;
    std::vector<float> edge_cb_01;
    std::vector<float> edge_alpha_00;
    std::vector<float> edge_alpha_01;

    bool valid = false;

    // 复核公开 payload 的内部尺寸与数值域；调用方仍须另外确认
    // factor_width 和两个高度标量匹配本次 Cylinder 输入几何。
    Status validate() const;
};

// 两个 CPST alpha 高度是否落在 Cylinder 源图范围内。
//
// 与 `AiSepCpstPayload::validate()` 是**两件事**，分开是有意的：那个只管 payload
// 自身的长度与数值有限性，这个要对着**本次**的 Cylinder 输入几何看。同一份
// payload 换一个输入尺寸就可能不再合法，所以不能把它塞进 validate()。
//
// 它明确**不读** core seam 高度或 wide 高度——参考实现比的就是 CPST 源图高度。
Status validateCpstAlphaHeights(std::int32_t extAlphaHeight,
                                std::int32_t edgeExtAlphaHeight,
                                std::size_t cpstSourceHeight);




// DJI Studio 1.1.45 build 26798 的 Osmo 360（10.1.0）正式 CPU PanoRect
// 网格。getInnateMeta(240) 把宽写成 240、高写成 240/2；这里的高度不是
// InnateMetadata 默认字段中尚未进入该调用链的 240。
constexpr std::size_t kDjiStudio101PanoRectGridWidth1145 = 240U;
constexpr std::size_t kDjiStudio101PanoRectGridHeight1145 = 120U;

// MTKTextureLoader 以 options=nil 加载 10.1 默认 mask 时得到
// BGRA8Unorm_sRGB。三色通道在原文件中逐像素相等，因此只保存 shader 读取的
// R 码值；采样时必须先执行 sRGB EOTF，再在线性域滤波。
struct PanoRectSrgbMask {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::vector<std::uint8_t> encoded_red;
    // False for the 1.2.11 PNG fallback: sample code values without EOTF.
    bool srgb_sampling = true;
};

struct PanoRectMaskPair {
    // PanoContext mask00/inward；CPU PanoRect shader 的 texture 2，与
    // camera 0 / master 使用同一组插值 UV。
    PanoRectSrgbMask camera_0_master;
    // PanoContext mask01/outward；shader texture 3，对应 camera 1 / slave。
    PanoRectSrgbMask camera_1_slave;
};

// 读取由 MTKTextureLoader options=nil 解码后导出的单通道 sRGB 码值 gzip。
// 解压尺寸必须精确等于 width*height，不接受截断或尾随解压数据。
Result<PanoRectSrgbMask> loadPanoRectSrgbMaskGzip(
    const std::string& path,
    std::size_t width,
    std::size_t height);

// 从版本锁定资源包读取 10.1 默认
// 101_mask_fisheye_91_8_l/r。派生资源保存的是 MTKTextureLoader 实际上传到
// BGRA8Unorm_sRGB 的 R 码值，避免不同 JPEG 解码器造成码值漂移。


// 1.2.11 FisheyeToCylinderEisPipeline default PNG mask contract: outward
// binds to master, inward to slave; both sample UNORM without sRGB EOTF.
// Uses the packaged decoded red-channel data; does not load Studio code.


// OQ102 host binding swaps product paths: 00 for master, 01 for slave.


struct PanoRectCpuRemapPoint {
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

struct PanoRectCpuRemap {
    std::size_t output_width = 0U;
    std::size_t output_height = 0U;
    std::size_t mesh_width = 0U;
    std::size_t mesh_height = 0U;
    std::vector<PanoRectCpuRemapPoint> points;
};

// 把 buildDjiEisDualCameraCpuMesh/refineDjiEisPanoRollingCpuMesh 的 W×H
// float2 顶点属性按产品 rect triangle strip 栅格化到任意输出尺寸。每个格子
// 沿 bottom-left ↔ top-right 对角分成两片；目标采样位置是像素中心。函数使用
// buildDjiPanoRectCpuGrid 产生的实际 binary32 顶点位置，不把网格误写成双线性。
Result<PanoRectCpuRemap> rasterizePanoRectCpuMesh(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height);

// rasterizeOq101PanoRectCpuMesh1145 与三个"按版本从资源目录找遮罩"的入口
// 都留给组合层：它们要先知道安装布局与版本锁定的资源包在哪。

// ordinary Main10 PanoRect 的两个 BGRA8Unorm MRT。upper 对应
// camera 1/slave，lower 对应 camera 0/master；物理字节顺序都明确为 BGRA。
struct PanoRectBgra8Pair {
    platforms::host::ImageBuffer upper;
    platforms::host::ImageBuffer lower;
};

// 复现 ordinary `rectEisCpuMaskSamplingShader` 的正式格式链：两眼输入为
// RGBA16Float/half，normalized-linear 采样后以 float fragment 写入两张
// BGRA8Unorm MRT。mask alpha 取代原图 alpha，RGB 不预乘；越界 UV 写透明黑。
// 这里不会先把 half 位型解释成 RGBA16Uint，也不会经过 `/257` 代理量化。
Result<PanoRectBgra8Pair> renderPanoRectCpuRemapBgra8(
    const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave,
    const PanoRectCpuRemap& remap);

// 与上面相同的 ordinary Main10 格式语义，但直接在 mesh 热循环内完成栅格、
// mask 和 half 原图采样，不分配逐像素 remap。
Result<PanoRectBgra8Pair> renderPanoRectCpuMeshBgra8(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave);

// 与 renderPanoRectCpuMeshBgra8 使用完全相同的全幅 raster 坐标和采样
// 语义，但只分配并渲染 [first_row, first_row + row_count) 行。返回图像高度为
// row_count，局部第 0 行仍对应全幅 first_row。该入口用于产品只消费中央 seam
// 的路径，避免先生成两张完整 8K MRT 再建立裁剪视图；它不是改变投影或 seam
// 坐标的近似优化。row_count 必须非零且所选区间不得超过 output_height。
Result<PanoRectBgra8Pair> renderPanoRectCpuMeshBgra8Rows(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave);

// 条件 16UI 实验路径：复现 CPU mask fragment 的两张 uint16 MRT。
// camera 0/master 写 lower，camera 1/slave 写 upper；RGB 用同一插值 UV
// 采原始 ushort，alpha 单独取默认 mask.r，绝不预乘 RGB。该 API
// 不代表 ordinary Main10 默认的 half→BGRA8 数值链。
Result<platforms::host::Rgba16WarpedPair> renderPanoRectCpuRemapRgba16(
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave,
    const PanoRectCpuRemap& remap);

// 面向 8K 条件 16UI 实验链的融合入口：每个输出像素只遍历一次，在同一热循环内完成
// triangle-strip UV 插值、两张 sRGB mask 采样和两眼 RGBA16 采样。它不分配
// 每像素 remap（8K 时约 0.8 GiB），且按互不重叠的输出行并行写入；同一输入
// 在不同 worker 调度下仍得到逐像素确定的结果。masks 应由调用方在视频开始时
// 加载一次并跨帧复用。
Result<platforms::host::Rgba16WarpedPair> renderPanoRectCpuMeshRgba16(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave);

// rectEisCpuCylinderSamplingShader/16UI 的 EffectControl ABI。Studio 把
// colorTexture0.height 与 paddingDict[height] 写入 buffer(0)；原图分支会按
// scale=1-2*padding/texture_height，把两眼 UV 变换为
// (uv-0.5)/scale+0.5。该变换只作用于外围原图，中央 seam 不再套 padding。
// `{0,0}` 保留为无 padding 的便捷值；padding>0 时 texture_height 必须严格
// 大于 2*padding。
struct EisCpuCylinderEffectControl {
    std::int32_t texture_height = 0;
    std::int32_t padding = 0;
};

struct EisCpuCylinderOptions {
    // 对应 PanoRectPass::getOverlapRatio() 写入 fragment buffer(1) 的值。
    // Osmo 360 10.1.0 普通 AI 路径在 7680x3840 输出上是 768/3840=0.2。
    float stitch_width = 0.2F;
    EisCpuCylinderEffectControl effect_control;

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
Result<platforms::host::Rgba16Buffer> renderEisCpuCylinderRgba16(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16Span& color_texture_0_slave,
    const platforms::host::Rgba16Span& color_texture_1_master,
    const platforms::host::Rgba16Span& stitched_seam,
    std::size_t output_width,
    std::size_t output_height,
    const EisCpuCylinderOptions& options = {});

// ordinary Main10 的基础 cylinder：两眼原图是 RGBA16Float，中央 AI seam
// 是 DualStitcher 输出的 BGRA8Unorm；fragment 以 float32 计算并写回
// RGBA16Float。几何、纹理顺序、分支边界与上面的 16UI oracle 共用，但不会
// 将 half 位型当作 ushort 归一化，也不会把 BGRA8 seam 人工升位成 RGBA16。
// 本入口只覆盖 colorAdjust=0 且不绑定 sgGamma 的基础分支。
Result<platforms::host::Rgba16FloatBuffer> renderEisCpuCylinderRgba16Float(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16FloatSpan& color_texture_0_slave,
    const platforms::host::Rgba16FloatSpan& color_texture_1_master,
    const platforms::host::ImageSpan& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const EisCpuCylinderOptions& options = {});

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
Result<platforms::host::Rgba16FloatBuffer> renderEisCpuCylinderRgba16Float(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16FloatSpan& color_texture_0_slave,
    const platforms::host::Rgba16FloatSpan& color_texture_1_master,
    const platforms::host::ImageSpan& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const AiSepCpstPayload& cpst,
    const EisCpuCylinderOptions& options = {});

}  // namespace pano::recipes::studio1211
