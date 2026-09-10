#include "panostitchkit/pis_flow_ai_sep.hpp"

#include "panostitchkit/dji_studio_resources.hpp"
#include "configuration_generation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(__APPLE__) && defined(__aarch64__)
#include <dlfcn.h>

#include <filesystem>
#endif

#include "internal/apple_objc_runtime.hpp"

namespace panostitchkit {


Status validateDjiPisFlowAiSepCpstAlphaHeights(
    std::int32_t ext_alpha_h,
    std::int32_t edge_ext_alpha_h,
    std::size_t cpst_source_height) {
    if (cpst_source_height == 0U) {
        return Status::error(ErrorCode::invalid_argument,
                             "CPST 源图高度不能为零");
    }
    if (ext_alpha_h < 0 || edge_ext_alpha_h < 0 ||
        static_cast<std::size_t>(ext_alpha_h) > cpst_source_height ||
        static_cast<std::size_t>(edge_ext_alpha_h) > cpst_source_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "CPST alpha 高度超出 CPST 源图高度");
    }
    return Status::success();
}

Status DjiPisFlowAiSepCpstPayload::validate() const {
    if (!valid) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep CPST payload 未标记为有效");
    }
    if (factor_width == 0U || ext_alpha_h < 0 || edge_ext_alpha_h < 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep CPST factor 宽度为空或 alpha 宽度为负");
    }

    const std::array<const std::vector<float>*, 8U> base_factors{{
        &y00,
        &cr00,
        &cb00,
        &y01,
        &cr01,
        &cb01,
        &mean_gray00,
        &mean_gray01,
    }};
    if (!std::all_of(base_factors.begin(),
                     base_factors.end(),
                     [this](const std::vector<float>* values) {
                         return values->size() == factor_width;
                     })) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep CPST 普通 factor/mean 宽度不一致");
    }
    const std::size_t alpha_width =
        static_cast<std::size_t>(ext_alpha_h);
    if (alpha00.size() != alpha_width || alpha01.size() != alpha_width) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep CPST alpha 宽度不一致");
    }

    const std::array<const std::vector<float>*, 8U> edge_values{{
        &edge_y_00,
        &edge_cr_00,
        &edge_cb_00,
        &edge_y_01,
        &edge_cr_01,
        &edge_cb_01,
        &edge_alpha_00,
        &edge_alpha_01,
    }};
    const std::size_t edge_alpha_width =
        static_cast<std::size_t>(edge_ext_alpha_h);
    if (edge_alpha_width == 0U) {
        if (!std::all_of(edge_values.begin(),
                         edge_values.end(),
                         [](const std::vector<float>* values) {
                             return values->empty();
                         })) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PISFlowAi_Sep CPST edge 高度为零但 edge 数据非空");
        }
    } else {
        const std::array<const std::vector<float>*, 6U> edge_factors{{
            &edge_y_00,
            &edge_cr_00,
            &edge_cb_00,
            &edge_y_01,
            &edge_cr_01,
            &edge_cb_01,
        }};
        if (!std::all_of(edge_factors.begin(),
                         edge_factors.end(),
                         [this](const std::vector<float>* values) {
                             return values->size() == factor_width;
                         }) ||
            edge_alpha_00.size() != edge_alpha_width ||
            edge_alpha_01.size() != edge_alpha_width) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep CPST edge 宽度不一致");
        }
    }

    const std::array<const std::vector<float>*, 18U> all_values{{
        &y00,
        &cr00,
        &cb00,
        &y01,
        &cr01,
        &cb01,
        &alpha00,
        &alpha01,
        &mean_gray00,
        &mean_gray01,
        &edge_y_00,
        &edge_cr_00,
        &edge_cb_00,
        &edge_y_01,
        &edge_cr_01,
        &edge_cb_01,
        &edge_alpha_00,
        &edge_alpha_01,
    }};
    for (const std::vector<float>* values : all_values) {
        if (!std::all_of(values->begin(), values->end(), [](float value) {
                return std::isfinite(value);
            })) {
            return Status::error(ErrorCode::invalid_argument,
                                 "PISFlowAi_Sep CPST 包含非有限值");
        }
    }
    const auto alpha_valid = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float value) {
            return value >= 0.0F && value <= 1.0F;
        });
    };
    if (!alpha_valid(alpha00) || !alpha_valid(alpha01) ||
        !alpha_valid(edge_alpha_00) || !alpha_valid(edge_alpha_01)) {
        return Status::error(ErrorCode::invalid_argument,
                             "PISFlowAi_Sep CPST alpha 超出 [0,1]");
    }
    return Status::success();
}

Status DjiPisFlowAiSepGammaView::validate() const {
    constexpr std::size_t kBytesPerPixel = 8U;
    if (data == nullptr || width == 0U || height == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep gamma 视图缺少数据或尺寸为空");
    }
    if (width > std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
        return Status::error(ErrorCode::out_of_bounds,
                             "PISFlowAi_Sep gamma 紧密行宽计算溢出");
    }
    const std::size_t tight_row = width * kBytesPerPixel;
    if (row_stride < tight_row ||
        (row_stride % alignof(std::uint16_t)) != 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PISFlowAi_Sep gamma 行跨度必须容纳 RGBA16Float 且按 16 位对齐");
    }
    if (height > 1U &&
        row_stride >
            (std::numeric_limits<std::size_t>::max() - tight_row) /
                (height - 1U)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "PISFlowAi_Sep gamma 末行地址计算溢出");
    }
    return Status::success();
}

struct MetalBgra8UnormFrame::Impl {
    ~Impl() {
#if defined(__APPLE__) && defined(__aarch64__)
        if (texture != nullptr) {
            runtime.send<void>(texture, "release");
            texture = nullptr;
        }
#endif
    }

#if defined(__APPLE__) && defined(__aarch64__)
    ObjcRuntime runtime;
    void* texture = nullptr;
#endif
    std::shared_ptr<void> owner_lease;
    std::size_t width = 0U;
    std::size_t height = 0U;
    MetalBgra8UnormTextureUsage usage =
        MetalBgra8UnormTextureUsage::none;
    std::uint64_t device_identity = 0U;
};

MetalBgra8UnormFrame::MetalBgra8UnormFrame() noexcept = default;
MetalBgra8UnormFrame::~MetalBgra8UnormFrame() = default;
MetalBgra8UnormFrame::MetalBgra8UnormFrame(
    MetalBgra8UnormFrame&&) noexcept = default;
MetalBgra8UnormFrame& MetalBgra8UnormFrame::operator=(
    MetalBgra8UnormFrame&&) noexcept = default;

MetalBgra8UnormFrame::MetalBgra8UnormFrame(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

bool MetalBgra8UnormFrame::valid() const noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return impl_ != nullptr && impl_->texture != nullptr &&
        impl_->width != 0U && impl_->height != 0U &&
        impl_->usage != MetalBgra8UnormTextureUsage::none &&
        impl_->device_identity != 0U && impl_->owner_lease != nullptr;
#else
    return false;
#endif
}

std::size_t MetalBgra8UnormFrame::width() const noexcept {
    return valid() ? impl_->width : 0U;
}

std::size_t MetalBgra8UnormFrame::height() const noexcept {
    return valid() ? impl_->height : 0U;
}

MetalBgra8UnormPixelFormat
MetalBgra8UnormFrame::pixelFormat() const noexcept {
    return MetalBgra8UnormPixelFormat::bgra8_unorm;
}

MetalBgra8UnormTextureUsage
MetalBgra8UnormFrame::usage() const noexcept {
    return valid() ? impl_->usage : MetalBgra8UnormTextureUsage::none;
}

std::uint64_t MetalBgra8UnormFrame::deviceIdentity() const noexcept {
    return valid() ? impl_->device_identity : 0U;
}

Result<MetalBgra8UnormFrame>
MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
    void* native_mtl_texture,
    std::shared_ptr<void> owner_lease) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (native_mtl_texture == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "原生 BGRA8 MTLTexture 指针为空");
    }
    if (owner_lease == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            "GPU BGRA8 frame 必须携带非空资源池 lease");
    }

    ObjcRuntime runtime;
    Status resolved = runtime.resolveObjectiveC();
    if (!resolved) return resolved;
    AutoreleasePool pool(runtime);
    void* texture_protocol = runtime.objectProtocol("MTLTexture");
    using Bool = signed char;
    if (texture_protocol == nullptr ||
        runtime.send<Bool>(native_mtl_texture,
                           "conformsToProtocol:",
                           texture_protocol) == 0) {
        return Status::error(ErrorCode::invalid_format,
                             "原生对象不符合 MTLTexture 协议");
    }

    void* device = runtime.send<void*>(native_mtl_texture, "device");
    const std::size_t texture_type =
        runtime.send<std::size_t>(native_mtl_texture, "textureType");
    const std::uint64_t pixel_format =
        runtime.send<std::uint64_t>(native_mtl_texture, "pixelFormat");
    const std::size_t width =
        runtime.send<std::size_t>(native_mtl_texture, "width");
    const std::size_t height =
        runtime.send<std::size_t>(native_mtl_texture, "height");
    const std::size_t depth =
        runtime.send<std::size_t>(native_mtl_texture, "depth");
    const std::size_t array_length =
        runtime.send<std::size_t>(native_mtl_texture, "arrayLength");
    const std::size_t sample_count =
        runtime.send<std::size_t>(native_mtl_texture, "sampleCount");
    const std::size_t mipmap_levels =
        runtime.send<std::size_t>(native_mtl_texture, "mipmapLevelCount");
    if (texture_type != 2U || pixel_format != kPixelFormatBgra8Unorm ||
        width == 0U || height == 0U || depth != 1U || array_length != 1U ||
        sample_count != 1U || mipmap_levels != 1U || device == nullptr) {
        return Status::error(
            ErrorCode::invalid_format,
            "GPU BGRA8 frame 只接受非空单层单采样 2D BGRA8Unorm 纹理");
    }

    const std::uint64_t native_usage =
        runtime.send<std::uint64_t>(native_mtl_texture, "usage");
    MetalBgra8UnormTextureUsage usage =
        MetalBgra8UnormTextureUsage::none;
    if ((native_usage & UINT64_C(1)) != 0U) {
        usage = usage | MetalBgra8UnormTextureUsage::shader_read;
    }
    if ((native_usage & UINT64_C(2)) != 0U) {
        usage = usage | MetalBgra8UnormTextureUsage::shader_write;
    }
    if ((native_usage & UINT64_C(4)) != 0U) {
        usage = usage | MetalBgra8UnormTextureUsage::render_target;
    }
    const std::uint64_t device_identity =
        runtime.send<std::uint64_t>(device, "registryID");
    if (usage == MetalBgra8UnormTextureUsage::none ||
        device_identity == 0U) {
        return Status::error(
            ErrorCode::invalid_format,
            "GPU BGRA8 纹理缺少受支持 usage 或 device identity");
    }

    std::unique_ptr<MetalBgra8UnormFrame::Impl> impl(
        new (std::nothrow) MetalBgra8UnormFrame::Impl);
    if (impl == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法分配 GPU BGRA8 frame 状态");
    }
    impl->runtime = runtime;
    impl->texture = runtime.send<void*>(native_mtl_texture, "retain");
    if (impl->texture == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法 retain GPU BGRA8 texture");
    }
    impl->owner_lease = std::move(owner_lease);
    impl->width = width;
    impl->height = height;
    impl->usage = usage;
    impl->device_identity = device_identity;
    return MetalBgra8UnormFrame(std::move(impl));
#else
    (void)native_mtl_texture;
    (void)owner_lease;
    return Status::error(
        ErrorCode::unsupported,
        "GPU BGRA8 Apple bridge 只支持 macOS arm64 Metal 平台");
#endif
}

void* MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(
    const MetalBgra8UnormFrame& frame) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return frame.valid() ? frame.impl_->texture : nullptr;
#else
    (void)frame;
    return nullptr;
#endif
}

void* MetalBgra8UnormFrameAppleBridge::borrowedAppleDevice(
    const MetalBgra8UnormFrame& frame) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    return frame.valid()
        ? frame.impl_->runtime.send<void*>(frame.impl_->texture, "device")
        : nullptr;
#else
    (void)frame;
    return nullptr;
#endif
}

}  // panostitchkit 命名空间
