#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_bgra8_frame.hpp"
#include "panostitchkit/metal_rgba16f_frame.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// SDK 公共 Metal 会话的状态。会话持有可跨帧复用的 MTLDevice、
// MTLCommandQueue、运行期编译 library、按 kernel 名称缓存的 pipeline 与按
// stage 槽位缓存的纹理；后续 PanoRect、Cylinder 和 remap GPU stage 可继续
// 挂到同一会话，而不必逐帧重建设备对象或同尺寸纹理。
enum class MetalGpuSessionState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

// Metal 主链各 CPU 边界的累计计数。调用方可在一帧开始前
// resetTransferCounters()，据此分别确认双眼原图、PanoRect BGRA、Cylinder seam
// 与最终 panorama 都没有跨越 CPU。PanoRect 的两张 MRT 各计一次读回。
struct MetalGpuTransferCounters {
    std::size_t original_rgba16float_upload_count = 0U;
    std::size_t final_rgba16float_readback_count = 0U;
    std::size_t pano_bgra8_readback_count = 0U;
    std::size_t cylinder_seam_bgra8_upload_count = 0U;
};

// GPU-native PanoRect 的两张 MRT。upper 对应 camera 1/slave，lower 对应
// camera 0/master；两张纹理均由 MetalGpuSession 的有界 BGRA8Unorm 池租出。
struct DjiPanoRectMetalBgra8Pair {
    MetalBgra8UnormFrame upper;
    MetalBgra8UnormFrame lower;
};

// PanoStitchKit 自有 Metal 后端会话。当前在 Apple arm64 上通过系统 Metal
// runtime 工作，不依赖 Xcode 的离线 metal/metallib 工具；MSL 在 initialize()
// 中只编译一次，后续渲染复用 library、command queue 与 pipeline cache。
//
// 所有公开操作都由会话内部串行化，同一个实例可以安全地由多个调用线程使用。
// GPU 初始化或执行失败会原样返回错误，绝不会静默调用 CPU 实现；如需回退，
// 调用方必须显式调用 renderDjiOsmo360GlobalRotationRgba16Float()。
class MetalGpuSession {
public:
    MetalGpuSession();
    ~MetalGpuSession();

    MetalGpuSession(const MetalGpuSession&) = delete;
    MetalGpuSession& operator=(const MetalGpuSession&) = delete;
    MetalGpuSession(MetalGpuSession&&) noexcept;
    MetalGpuSession& operator=(MetalGpuSession&&) noexcept;

    // 建立 Metal 设备、命令队列并编译 SDK kernel library。已经 ready 时为
    // 幂等操作，不会重新编译；失败后可先 reset() 再重试。
    Status initialize();

    // Configure before initialize (or after reset). Default 3; 4 permits two
    // concurrent PanoRect pairs. Capacity stays bounded; live slots never expand.
    Status setNativeBgraPoolCapacity(std::size_t capacity);
    void reset() noexcept;

    // 只释放空闲的跨帧纹理，保留 device、queue、library 和 pipeline cache；
    // 调用方仍持有 lease 的 GPU frame 会继续有效，待释放后再次 trim 才回收。
    // 分辨率切换或进入后台时可主动调用，以降低 GPU 常驻内存。
    void trimTextureCache() noexcept;

    // 只释放跨帧复用的 mesh/index 等 MTLBuffer，保留纹理和 pipeline。
    void trimBufferCache() noexcept;

    MetalGpuSessionState state() const noexcept;
    std::string deviceName() const;
    std::size_t cachedPipelineCount() const noexcept;
    std::size_t cachedTextureCount() const noexcept;
    std::size_t cachedBufferCount() const noexcept;
    MetalGpuTransferCounters transferCounters() const noexcept;
    void resetTransferCounters() noexcept;

    // ordinary PanoRect 中央行 GPU MRT。master 对应 camera 0/lower，slave
    // 对应 camera 1/upper；两张 mask 按 BGRA8Unorm_sRGB 上传并由 Metal
    // sampler 在线性域滤波。返回图像高度为 row_count，但 viewport 仍使用完整
    // output_height，因此局部第 0 行严格对应全幅 first_row。
    //
    // 只为请求行分配、光栅化和读回两张 BGRA8Unorm attachment；不会先生成
    // 完整 8K MRT，也不会在失败时调用 CPU 入口。
    Result<DjiPanoRectBgra8Pair> renderDjiPanoRectBgra8Rows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave);

    // 与上面的 PanoRectRows 数值语义完全相同，但直接采样两张 GPU-native
    // RGBA16Float 纹理。frame 必须来自同一物理 MTLDevice、带 ShaderRead usage，
    // 且底层纹理的格式、尺寸和 usage 必须与公开元数据一致；否则失败闭合。
    // 本入口不会发生双眼原图 CPU→GPU 上传，仍只读回 AI 所需的 BGRA8 seam 行。
    Result<DjiPanoRectBgra8Pair> renderDjiPanoRectBgra8Rows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        const MetalRgba16FloatFrame& master,
        const MetalRgba16FloatFrame& slave);

    // GPU-native PanoRect MRT。两眼直接采样 GPU RGBA16Float，upper/lower
    // 以带 lease 的 BGRA8Unorm GPU frame 返回，不做 seam 行 CPU 读回。
    // BGRA 池默认三个槽，可在初始化前配置为四槽；槽满时
    // 失败闭合，不覆盖仍在使用的纹理，也不临时扩容。masks_are_immutable=true
    // 仅用于 initialize 后绝不再修改的资源，可跳过逐帧全量内容比较；普通调用
    // 保持 false，以继续检测同一 vector 的原地修改。
    Result<DjiPanoRectMetalBgra8Pair>
    renderDjiPanoRectMetalBgra8Rows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        const MetalRgba16FloatFrame& master,
        const MetalRgba16FloatFrame& slave,
        bool masks_are_immutable = false);

    // 从与本会话相同的 device 和有界 BGRA 池取得一张未初始化的
    // ShaderRead|ShaderWrite|RenderTarget 纹理。主要作为 PISFlowAi-Sep
    // stitchMetal() 的 output；调用方必须等 GPU producer 写完后再消费。
    Result<MetalBgra8UnormFrame> acquireMetalBgra8UnormFrame(
        std::size_t width,
        std::size_t height);

    // Explicit source-NN bridge for BGRA8 textures via shared staging. The producer must
    // have completed before readback. Counts each read/upload in transferCounters.
    Result<Image> readbackMetalBgra8UnormFrame(const MetalBgra8UnormFrame& frame);
    Result<MetalBgra8UnormFrame> uploadMetalBgra8UnormFrame(ConstImageView image);

    // ordinary Main10 的 colorAdjust=1 Cylinder GPU stage。两眼原图为
    // RGBA16Float，中央 seam 为物理 BGRA8Unorm，输出为 RGBA16Float。
    // cpst 必须是同一帧完整 7 组 payload；valid=false、任一组残缺或尺寸与
    // 本帧不符都会失败闭合，绝不静默降级到 colorAdjust=0。
    // 输出尺寸可独立于 seam 尺寸；CPST factor_width 必须匹配 seam 宽度。
    Result<Rgba16FloatImage> renderDjiEisCpstCylinderRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView color_texture_0_slave,
        ConstRgba16FloatImageView color_texture_1_master,
        ConstImageView stitched_seam_bgra8,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options = {});

    // GPU-native Cylinder-only 路径。两眼与中央 AI seam 都直接采样同一 device
    // 上的 Metal 纹理，结果保留为带 lease 的 RGBA16Float frame；不上传原图、
    // 不读回/重传 seam，也不把 Cylinder 结果物化到 CPU。输出复用与 fused
    // Cylinder→Global 相同的两个有界槽，槽满时失败闭合且不会覆盖仍在用的纹理。
    Result<MetalRgba16FloatFrame>
    renderDjiEisCpstCylinderRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        const MetalRgba16FloatFrame& color_texture_0_slave,
        const MetalRgba16FloatFrame& color_texture_1_master,
        const MetalBgra8UnormFrame& stitched_seam_bgra8,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options = {});

    // fused ordinary Main10 后段：先执行上面的 colorAdjust=1 Cylinder，再在
    // 同一 MTLCommandBuffer 内直接让全局旋转采样 RGBA16Float 中间 attachment。
    // 中间纹理仍保留 Studio 的 half 写入/采样边界，但不会创建 CPU 中间图、
    // 不会读回后再上传；本接口只在最终旋转结果上发生一次 GPU→CPU 读回。
    // rotated_output_width/height 为 0 时沿用 Cylinder 输出尺寸。
    //
    // mesh、BGRA seam、完整 7 组同帧 CPST、EffectControl、旋转矩阵、两个
    // pipeline 与会话状态会在输出分配和编码前全部校验；任一失败均闭合，且
    // 不会偷偷执行独立 CPU/GPU 两段或 colorAdjust=0。
    Result<Rgba16FloatImage>
    renderDjiEisCpstCylinderGlobalRotationRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView color_texture_0_slave,
        ConstRgba16FloatImageView color_texture_1_master,
        ConstImageView stitched_seam_bgra8,
        std::size_t cylinder_output_width,
        std::size_t cylinder_output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisGlobalRotation3& row_major_rotation,
        const DjiEisCpuCylinderOptions& options = {},
        std::size_t rotated_output_width = 0U,
        std::size_t rotated_output_height = 0U);

    // GPU-native fused ordinary Main10 后段。两眼原图直接使用同 device 的
    // RGBA16Float ShaderRead 纹理，Cylinder 与 Global 仍在同一 command buffer
    // 中编码；结果由带真实 lease 的 move-only GPU frame 持有，不做最终 CPU
    // readback。会话内部维护最多两个全景输出槽；两个槽都仍被调用方持有时会失败
    // 闭合，不会覆盖在用纹理，也不会逐帧分配新的 8K 全景纹理。
    Result<MetalRgba16FloatFrame>
    renderDjiEisCpstCylinderGlobalRotationRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        const MetalRgba16FloatFrame& color_texture_0_slave,
        const MetalRgba16FloatFrame& color_texture_1_master,
        ConstImageView stitched_seam_bgra8,
        std::size_t cylinder_output_width,
        std::size_t cylinder_output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisGlobalRotation3& row_major_rotation,
        const DjiEisCpuCylinderOptions& options = {},
        std::size_t rotated_output_width = 0U,
        std::size_t rotated_output_height = 0U);

    // 与上面的 GPU-native fused 接口相同，但中央 AI seam 也直接使用同 device
    // 的 BGRA8Unorm usage7 texture；其高度是 AI 拼接输出的 coreH，与
    // CPST ext_alpha_h/edge_ext_alpha_h 是彼此独立的维度；
    // 不会把 seam 读回 CPU 后再上传。
    Result<MetalRgba16FloatFrame>
    renderDjiEisCpstCylinderGlobalRotationRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        const MetalRgba16FloatFrame& color_texture_0_slave,
        const MetalRgba16FloatFrame& color_texture_1_master,
        const MetalBgra8UnormFrame& stitched_seam_bgra8,
        std::size_t cylinder_output_width,
        std::size_t cylinder_output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisGlobalRotation3& row_major_rotation,
        const DjiEisCpuCylinderOptions& options = {},
        std::size_t rotated_output_width = 0U,
        std::size_t rotated_output_height = 0U);

    // ordinary Main10 的首个正式 GPU stage：在 RGBA16Float 球面全景上执行
    // DJI Studio 后置全局旋转。输入上传、Metal dispatch 与结果读回都包含在
    // 本接口内；output_width/output_height 为 0 时沿用输入尺寸。
    //
    // 本方法不做隐式 CPU 回退。会话未初始化、平台不支持 Metal、pipeline
    // 失败或 command buffer 执行失败时均返回失败 Result。
    Result<Rgba16FloatImage> renderDjiOsmo360GlobalRotationRgba16Float(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& row_major_rotation,
        std::size_t output_width = 0U,
        std::size_t output_height = 0U);

    // 同一源码 AIR 光栅路径；输入/输出保持 GPU 驻留，不上传或读回像素。
    Result<MetalRgba16FloatFrame> renderDjiOsmo360GlobalRotationRgba16Float(
        const MetalRgba16FloatFrame& input,
        const DjiEisGlobalRotation3& row_major_rotation,
        std::size_t output_width = 0U,
        std::size_t output_height = 0U);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
