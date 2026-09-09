#include "gpu_stage_validation.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace panostitchkit {
namespace internal {
namespace {

std::string prefix(const char* backend_label) {
    return std::string(backend_label) + " ";
}

constexpr std::size_t kMaximumDimension =
    static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());

}  // namespace

bool isFiniteNonDegenerateRotation(
    const DjiEisGlobalRotation3& rotation) noexcept {
    for (float value : rotation.values) {
        if (!std::isfinite(value)) return false;
    }
    const auto& m = rotation.values;
    const float determinant =
        m[0] * (m[4] * m[8] - m[5] * m[7]) -
        m[1] * (m[3] * m[8] - m[5] * m[6]) +
        m[2] * (m[3] * m[7] - m[4] * m[6]);
    return std::isfinite(determinant) &&
           std::abs(determinant) > 1.0e-8F;
}

Status validateGpuGlobalRotationDimensions(
    const char* backend_label,
    std::size_t input_width,
    std::size_t input_height,
    const DjiEisGlobalRotation3& rotation,
    std::size_t& output_width,
    std::size_t& output_height) {
    if (!isFiniteNonDegenerateRotation(rotation)) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) + "全局旋转矩阵包含非有限值或已经退化");
    }
    if (output_width == 0U) output_width = input_width;
    if (output_height == 0U) output_height = input_height;
    if (input_width == 0U || input_height == 0U ||
        input_width > kMaximumDimension ||
        input_height > kMaximumDimension ||
        output_width > kMaximumDimension ||
        output_height > kMaximumDimension) {
        return Status::error(
            ErrorCode::out_of_bounds,
            prefix(backend_label) + "全局旋转尺寸超过 kernel 的 uint32 表示范围");
    }
    return Status::success();
}

Status validateGpuMesh(const char* backend_label,
                       const DjiEisDualCameraCpuMesh& mesh,
                       std::size_t output_width,
                       std::size_t output_height) {
    if (mesh.width < 2U || mesh.height < 2U ||
        mesh.width > std::numeric_limits<std::size_t>::max() / mesh.height ||
        mesh.master.size() != mesh.width * mesh.height ||
        mesh.slave.size() != mesh.width * mesh.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) + "mesh 的尺寸或两眼 UV 数量不一致");
    }
    if (output_width == 0U || output_height == 0U ||
        output_width > kMaximumDimension ||
        output_height > kMaximumDimension ||
        output_width >
            std::numeric_limits<std::size_t>::max() / output_height) {
        return Status::error(
            ErrorCode::out_of_bounds,
            prefix(backend_label) + "mesh 输出尺寸为空、溢出或超过 uint32 范围");
    }
    return Status::success();
}

Status validateGpuMask(const char* backend_label,
                       const DjiPanoRectSrgbMask& mask,
                       const char* mask_label) {
    if (mask.width == 0U || mask.height == 0U ||
        mask.width > std::numeric_limits<std::size_t>::max() / mask.height ||
        mask.encoded_red.size() != mask.width * mask.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) + mask_label + " 的尺寸或 sRGB 码值数量不一致");
    }
    return Status::success();
}

Status validateGpuCylinderEffectControl(
    const char* backend_label,
    const DjiEisCpuCylinderEffectControl& control,
    float& texture_scale) {
    if (control.texture_height < 0 || control.padding < 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) + "Cylinder EffectControl 不接受负高度或 padding");
    }
    if (control.padding == 0) {
        texture_scale = 1.0F;
        return Status::success();
    }
    if (control.texture_height <= 0 ||
        static_cast<std::int64_t>(control.padding) * 2LL >=
            static_cast<std::int64_t>(control.texture_height)) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) +
                "Cylinder padding 必须满足 texture_height > 2*padding");
    }
    texture_scale = 1.0F -
        static_cast<float>(control.padding) * 2.0F /
            static_cast<float>(control.texture_height);
    if (!std::isfinite(texture_scale) || !(texture_scale > 0.0F)) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) + "Cylinder padding 缩放无效");
    }
    return Status::success();
}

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
    float& texture_scale) {
    const Status slave_status = slave.validate();
    if (!slave_status) return slave_status;
    const Status master_status = master.validate();
    if (!master_status) return master_status;
    const Status seam_status = seam.validate();
    if (!seam_status) return seam_status;
    if (seam.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) + "ordinary Cylinder 的 AI seam 必须是 BGRA8Unorm");
    }
    const Status mesh_status = validateGpuMesh(
        backend_label, mesh, output_width, output_height);
    if (!mesh_status) return mesh_status;
    if (!std::isfinite(options.stitch_width) ||
        !(options.stitch_width > 0.0F) || options.stitch_width > 1.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) +
                "ordinary Cylinder 的 stitch_width 必须位于 (0,1]");
    }
    // Seam sampling uses normalized UVs. The 1.2.11 source pipeline projects
    // a 7680-wide seam into a fixed cylinder of a different width.
    const Status effect_status = validateGpuCylinderEffectControl(
        backend_label, options.effect_control, texture_scale);
    if (!effect_status) return effect_status;

    // colorAdjust=1 是公开 CPST 入口的唯一语义。完整 payload 未通过校验时，
    // 调用方必须在触及任何 GPU 资源和输出分配前失败。
    const Status cpst_status = cpst.validate();
    if (!cpst_status) return cpst_status;
    if (cpst.factor_width != seam.width) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) +
                "ordinary Cylinder 的 CPST factor 宽度必须等于 seam 宽度");
    }
    if (slave.height == 0U || slave.height != master.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) +
                "ordinary Cylinder 的 CPST 要求两眼原图高度一致");
    }
    if (static_cast<std::size_t>(cpst.ext_alpha_h) > slave.height ||
        static_cast<std::size_t>(cpst.edge_ext_alpha_h) > slave.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            prefix(backend_label) +
                "ordinary Cylinder 的 CPST alpha 高度超过原图高度");
    }
    return Status::success();
}

Status validateGpuPanoRectRowsArguments(
    const char* backend_label,
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    ConstRgba16FloatImageView master,
    ConstRgba16FloatImageView slave) {
    const Status master_status = master.validate();
    if (!master_status) return master_status;
    const Status slave_status = slave.validate();
    if (!slave_status) return slave_status;
    return validateGpuPanoRectGeometry(backend_label,mesh,masks,output_width,output_height,first_row,row_count);
}

Status validateGpuPanoRectGeometry(
    const char* backend_label, const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks, std::size_t output_width,
    std::size_t output_height, std::size_t first_row, std::size_t row_count) {
    const Status mesh_status = validateGpuMesh(
        backend_label, mesh, output_width, output_height);
    if (!mesh_status) return mesh_status;
    const Status master_mask_status = validateGpuMask(
        backend_label, masks.camera_0_master, "master mask");
    if (!master_mask_status) return master_mask_status;
    const Status slave_mask_status = validateGpuMask(
        backend_label, masks.camera_1_slave, "slave mask");
    if (!slave_mask_status) return slave_mask_status;
    if (row_count == 0U || first_row >= output_height ||
        row_count > output_height - first_row) {
        return Status::error(
            ErrorCode::out_of_bounds,
            prefix(backend_label) +
                "PanoRect 请求的行区间必须非空且落在输出高度内");
    }
    return Status::success();
}

}  // namespace internal
}  // namespace panostitchkit
