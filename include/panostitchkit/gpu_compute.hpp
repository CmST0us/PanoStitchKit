#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 跨平台 GPU 计算后端。MetalGpuSession 仍是 Apple arm64 上的正式零拷贝链路，
// 保留 GPU-native 纹理租约与 MRT 语义；本接口只覆盖 CPU 边界上的三个数值
// stage，让 Linux/Android 等平台也能把同一段几何与颜色数学放到 GPU 执行。
//
// 三个 stage 的数值契约与 CPU 参考实现完全一致：
//   - renderGlobalRotationRgba16Float  ↔ renderDjiOsmo360GlobalRotationRgba16Float
//   - renderCpstCylinderRgba16Float    ↔ renderDjiEisCpuCylinderRgba16Float
//   - renderPanoRectBgra8Rows          ↔ renderDjiPanoRectCpuMeshBgra8Rows
// GPU 的采样器插值与 half 收窄由驱动实现，因此结果与 CPU 参考在数值上等价、
// 但不保证逐位相等；调用方若需要位级可复现，必须继续使用 CPU 入口。
//
// 本接口不做隐式 CPU 回退：后端不可用、着色器编译失败或执行失败都原样返回
// 错误，需要回退时由调用方显式调用对应的 CPU 函数。

enum class GpuComputeBackend : int {
    // 由 create() 按当前平台的可用性挑选：Apple 上优先 metal，其余平台
    // 优先 opengl_es，再尝试 cuda。
    automatic = 0,
    opengl_es = 1,
    cuda = 2,
};

enum class GpuComputeSessionState : int {
    uninitialized = -1,
    ready = 0,
    initialization_failed = 1,
    execution_failed = 2,
};

struct GpuComputeDeviceInfo {
    GpuComputeBackend backend = GpuComputeBackend::automatic;
    // 后端报告的设备/渲染器名称，例如 "llvmpipe (LLVM 20.1.2, 256 bits)"
    // 或 "NVIDIA GeForce RTX 4090"。
    std::string device_name;
    // 后端 API 版本串，例如 "OpenGL ES 3.2 Mesa 25.2.8" 或 "CUDA 12.4"。
    std::string api_version;
    // 该后端是否由软件光栅化/仿真实现。llvmpipe、swiftshader 等会置 true，
    // 调用方可据此拒绝把它当作硬件加速链路使用。
    bool software_rasterizer = false;
    std::size_t max_texture_size = 0U;
};

// 枚举当前进程可用的 GPU 计算后端。不会创建长期资源：每个候选后端只做一次
// 设备探测后立即释放。没有任何可用后端时返回空 vector 而不是错误。
Result<std::vector<GpuComputeDeviceInfo>> queryGpuComputeBackends();

// PanoRect 的两张 BGRA8 输出，与 DjiPanoRectBgra8Pair 语义一致：
// upper 对应 camera 1/slave，lower 对应 camera 0/master。

class GpuComputeSession {
public:
    GpuComputeSession();
    ~GpuComputeSession();

    GpuComputeSession(const GpuComputeSession&) = delete;
    GpuComputeSession& operator=(const GpuComputeSession&) = delete;
    GpuComputeSession(GpuComputeSession&&) noexcept;
    GpuComputeSession& operator=(GpuComputeSession&&) noexcept;

    // 建立后端上下文并编译三个 stage 的着色器/kernel。已经 ready 时是幂等
    // 操作；失败后可先 reset() 再重试或换一个显式 backend。
    Status initialize(GpuComputeBackend backend = GpuComputeBackend::automatic);
    void reset() noexcept;

    GpuComputeSessionState state() const noexcept;
    // 未初始化时 backend 为 automatic、名称为空。
    GpuComputeDeviceInfo deviceInfo() const;

    // 后置全局旋转。输入输出都是 RGBA16Float；output_width/height 为 0 时
    // 沿用输入尺寸。矩阵必须是有限且非退化的行主序 3x3。
    Result<Rgba16FloatImage> renderGlobalRotationRgba16Float(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& row_major_rotation,
        std::size_t output_width = 0U,
        std::size_t output_height = 0U);

    // colorAdjust=1 的 Cylinder stage。两眼原图为 RGBA16Float，中央 seam 为
    // 物理 BGRA8，输出为 RGBA16Float。cpst 必须是同一帧完整 payload；
    // valid=false 或任一组残缺都会失败闭合，绝不静默降级到 colorAdjust=0。
    Result<Rgba16FloatImage> renderCpstCylinderRgba16Float(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView color_texture_0_slave,
        ConstRgba16FloatImageView color_texture_1_master,
        ConstImageView stitched_seam_bgra8,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options = {});

    // ordinary PanoRect 中央行 MRT。只为请求行分配和光栅化，但 viewport 仍
    // 使用完整 output_height，因此局部第 0 行严格对应全幅 first_row。
    Result<DjiPanoRectBgra8Pair> renderPanoRectBgra8Rows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
