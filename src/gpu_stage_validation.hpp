#ifndef PANOSTITCHKIT_SRC_GPU_STAGE_VALIDATION_HPP
#define PANOSTITCHKIT_SRC_GPU_STAGE_VALIDATION_HPP

#include <cstddef>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/status.hpp"

// 跨后端 GPU stage 的参数校验。三个 stage 的可接受输入完全由产品语义决定，
// 与具体图形 API 无关，因此 OpenGL ES 与 CUDA 后端共用同一组判定，保证同一
// 组非法输入在任何后端上都得到同一个 ErrorCode。
//
// MetalGpuSession 有一套语义等价、但消息里带 "Metal" 字样并额外覆盖
// GPU-native 纹理租约的私有校验（见 src/metal_gpu.cpp）。那条链路还要检查
// MTLTexture 的 usage/device 归属，不适合直接共用；两边的数值边界（uint32
// 上限、stitch_width 区间、CPST 宽度一致性、padding 缩放公式）必须保持一致。

namespace panostitchkit {
namespace internal {

// 行主序 3x3 必须有限且行列式非退化，否则反算方向无意义。
bool isFiniteNonDegenerateRotation(
    const DjiEisGlobalRotation3& rotation) noexcept;

// output_width/height 为 0 时就地改写为输入尺寸。
Status validateGpuGlobalRotationDimensions(
    const char* backend_label,
    std::size_t input_width,
    std::size_t input_height,
    const DjiEisGlobalRotation3& rotation,
    std::size_t& output_width,
    std::size_t& output_height);

Status validateGpuMesh(const char* backend_label,
                       const DjiEisDualCameraCpuMesh& mesh,
                       std::size_t output_width,
                       std::size_t output_height);

Status validateGpuMask(const char* backend_label,
                       const DjiPanoRectSrgbMask& mask,
                       const char* mask_label);

// padding==0 时 texture_scale 为 1；否则要求 texture_height > 2*padding，
// 并按 1 - 2*padding/texture_height 计算缩放。
Status validateGpuCylinderEffectControl(
    const char* backend_label,
    const DjiEisCpuCylinderEffectControl& control,
    float& texture_scale);

Status validateGpuCpstCylinderArguments(
    const char* backend_label,
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView slave,
    ConstRgba16FloatImageView master,
    ConstImageView seam,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,
    float& texture_scale);

Status validateGpuPanoRectGeometry(
    const char* backend_label, const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks, std::size_t output_width,
    std::size_t output_height, std::size_t first_row, std::size_t row_count);

Status validateGpuPanoRectRowsArguments(
    const char* backend_label,
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    ConstRgba16FloatImageView master,
    ConstRgba16FloatImageView slave);

}  // namespace internal
}  // namespace panostitchkit

#endif  // PANOSTITCHKIT_SRC_GPU_STAGE_VALIDATION_HPP
