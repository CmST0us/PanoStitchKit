#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

template <typename T>
T take(panostitchkit::Result<T> result, const std::string& label) {
    if (!result) {
        require(false, label + ": " + result.status().message);
    }
    return std::move(result).value();
}

std::uint16_t half(float value) {
    return panostitchkit::encodeIeee754Binary16(value);
}

panostitchkit::Rgba16FloatImage makeGeometryFixture() {
    auto allocated =
        panostitchkit::Rgba16FloatImage::allocate(4U, 2U);
    require(allocated.ok(), "无法分配 Metal 几何 fixture");
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < image.height; ++y) {
        for (std::size_t x = 0U; x < image.width; ++x) {
            const float red =
                static_cast<float>(1U + y * image.width + x);
            std::uint16_t* pixel = image.half_bits.data() +
                (y * image.width + x) * 4U;
            pixel[0] = half(red);
            pixel[1] = half(red + 8.0F);
            pixel[2] = half(red + 16.0F);
            pixel[3] = half(1.0F);
        }
    }
    return image;
}

panostitchkit::DjiEisDualCameraCpuMesh makeIdentityMesh() {
    panostitchkit::DjiEisDualCameraCpuMesh mesh;
    mesh.width = 2U;
    mesh.height = 2U;
    mesh.master = {{0.0F, 0.0F}, {1.0F, 0.0F},
                   {0.0F, 1.0F}, {1.0F, 1.0F}};
    mesh.slave = mesh.master;
    return mesh;
}

panostitchkit::DjiPanoRectMaskPair makeMaskFixture() {
    panostitchkit::DjiPanoRectMaskPair masks;
    masks.camera_0_master.width = 1U;
    masks.camera_0_master.height = 1U;
    masks.camera_0_master.encoded_red = {255U};
    masks.camera_1_slave.width = 1U;
    masks.camera_1_slave.height = 1U;
    masks.camera_1_slave.encoded_red = {128U};
    return masks;
}

panostitchkit::DjiPisFlowAiSepCpstPayload makeZeroHeightCpstFixture(
    std::size_t width) {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    cpst.factor_width = width;
    cpst.ext_alpha_h = 0;
    cpst.edge_ext_alpha_h = 0;
    cpst.y00.assign(width, 1.0F);
    cpst.cr00.assign(width, 1.0F);
    cpst.cb00.assign(width, 1.0F);
    cpst.y01.assign(width, 1.0F);
    cpst.cr01.assign(width, 1.0F);
    cpst.cb01.assign(width, 1.0F);
    cpst.mean_gray00.assign(width, 0.5F);
    cpst.mean_gray01.assign(width, 0.5F);
    cpst.valid = true;
    return cpst;
}

// 以下 fixture 只被 Apple arm64 分支消费；放在闸门外会在其他平台留下
// 一串未使用的静态函数警告。
#if defined(__APPLE__) && defined(__aarch64__)

std::unique_ptr<panostitchkit::VideoToolboxHevcEncoder> makeP010Encoder(
    std::size_t width,
    std::size_t height) {
    panostitchkit::VideoToolboxEncoderConfig config;
    config.width = static_cast<std::uint32_t>(width);
    config.height = static_cast<std::uint32_t>(height);
    config.average_bitrate = 4'000'000U;
    config.keyframe_interval = 30U;
    config.require_hardware = false;
    return take(
        panostitchkit::VideoToolboxHevcEncoder::create(config),
        "创建 Metal GPU-native 测试 encoder");
}

panostitchkit::Rgba16FloatImage makeAdversarialFixture() {
    auto allocated =
        panostitchkit::Rgba16FloatImage::allocate(4U, 2U);
    require(allocated.ok(), "无法分配 Metal 对抗 fixture");
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < image.height; ++y) {
        for (std::size_t x = 0U; x < image.width; ++x) {
            const auto code = static_cast<std::uint16_t>(
                (123U + y * 30011U + x * 9973U) & 0x7bffU);
            std::uint16_t* pixel = image.half_bits.data() +
                (y * image.width + x) * 4U;
            pixel[0] = code;
            pixel[1] = half(0.25F);
            pixel[2] = half(0.5F);
            pixel[3] = half(1.0F);
        }
    }
    return image;
}

panostitchkit::Rgba16FloatImage makeUniformHalfImage(
    std::size_t width,
    std::size_t height,
    const std::array<std::uint16_t, 4U>& rgba) {
    auto allocated = panostitchkit::Rgba16FloatImage::allocate(width, height);
    require(allocated.ok(), "无法分配 Metal half fixture");
    auto image = std::move(allocated).value();
    for (std::size_t pixel = 0U; pixel < width * height; ++pixel) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            image.half_bits[pixel * 4U + channel] = rgba[channel];
        }
    }
    return image;
}

panostitchkit::Image makeSeam(std::size_t width,
                              std::size_t height) {
    auto allocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::bgra8);
    require(allocated.ok(), "无法分配 Metal CPST seam fixture");
    auto seam = std::move(allocated).value();
    for (std::size_t pixel = 0U; pixel < width * height; ++pixel) {
        seam.pixels[pixel * 4U] = 153U;
        seam.pixels[pixel * 4U + 1U] = 102U;
        seam.pixels[pixel * 4U + 2U] = 51U;
        seam.pixels[pixel * 4U + 3U] = 255U;
    }
    return seam;
}

panostitchkit::DjiPisFlowAiSepCpstPayload makeCpstFixture(
    std::size_t width) {
    panostitchkit::DjiPisFlowAiSepCpstPayload cpst;
    cpst.factor_width = width;
    cpst.ext_alpha_h = 4;
    cpst.edge_ext_alpha_h = 2;
    const auto resize_factor = [width](std::vector<float>& values) {
        values.resize(width);
    };
    resize_factor(cpst.y00);
    resize_factor(cpst.cr00);
    resize_factor(cpst.cb00);
    resize_factor(cpst.y01);
    resize_factor(cpst.cr01);
    resize_factor(cpst.cb01);
    resize_factor(cpst.mean_gray00);
    resize_factor(cpst.mean_gray01);
    resize_factor(cpst.edge_y_00);
    resize_factor(cpst.edge_cr_00);
    resize_factor(cpst.edge_cb_00);
    resize_factor(cpst.edge_y_01);
    resize_factor(cpst.edge_cr_01);
    resize_factor(cpst.edge_cb_01);
    for (std::size_t x = 0U; x < width; ++x) {
        const float fx = static_cast<float>(x);
        cpst.y00[x] = 0.8F + 0.05F * fx;
        cpst.cr00[x] = 0.9F;
        cpst.cb00[x] = 1.1F;
        cpst.y01[x] = 1.2F - 0.03F * fx;
        cpst.cr01[x] = 1.05F;
        cpst.cb01[x] = 0.85F;
        cpst.mean_gray00[x] = 0.4F + 0.01F * fx;
        cpst.mean_gray01[x] = 0.6F - 0.01F * fx;
        cpst.edge_y_00[x] = 0.02F + 0.002F * fx;
        cpst.edge_cr_00[x] = -0.01F;
        cpst.edge_cb_00[x] = 0.03F;
        cpst.edge_y_01[x] = -0.015F;
        cpst.edge_cr_01[x] = 0.025F - 0.001F * fx;
        cpst.edge_cb_01[x] = -0.02F;
    }
    cpst.alpha00 = {0.1F, 0.3F, 0.7F, 0.9F};
    cpst.alpha01 = {0.2F, 0.4F, 0.6F, 0.8F};
    cpst.edge_alpha_00 = {0.25F, 0.8F};
    cpst.edge_alpha_01 = {0.75F, 0.35F};
    cpst.valid = true;
    return cpst;
}

#endif  // defined(__APPLE__) && defined(__aarch64__)

void testGpuNativeTextureChain() {
    static_assert(
        !std::is_copy_constructible<
            panostitchkit::MetalRgba16FloatFrame>::value,
        "Metal GPU-native frame 必须是 move-only");
    static_assert(
        std::is_nothrow_move_constructible<
            panostitchkit::MetalRgba16FloatFrame>::value,
        "Metal GPU-native frame 必须支持 noexcept move");

#if defined(__APPLE__) && defined(__aarch64__)
    constexpr std::size_t width = 8U;
    constexpr std::size_t height = 16U;
    constexpr std::array<std::uint16_t, 4U> slave_raw{
        0x3266U, 0x3666U, 0x38cdU, 0x3c00U};
    constexpr std::array<std::uint16_t, 4U> master_raw{
        0x34cdU, 0x3800U, 0x3a66U, 0x3c00U};
    const auto slave_source =
        makeUniformHalfImage(width, height, slave_raw);
    const auto master_source =
        makeUniformHalfImage(width, height, master_raw);

    panostitchkit::MetalP010Session p010_session;
    require(p010_session.initialize().ok(),
            "初始化 GPU-native P010 会话失败");
    auto source_encoder = makeP010Encoder(width, height);
    auto slave_p010 = take(
        p010_session.convertRgba16FloatToEncoderP010(
            slave_source.view(), *source_encoder),
        "构造 slave P010 GPU 表面");
    auto master_p010 = take(
        p010_session.convertRgba16FloatToEncoderP010(
            master_source.view(), *source_encoder),
        "构造 master P010 GPU 表面");
    auto gpu_slave = take(
        p010_session.convertP010Bt709LimitedToGpuRgba16Float(slave_p010),
        "P010→GPU slave");
    auto gpu_master = take(
        p010_session.convertP010Bt709LimitedToGpuRgba16Float(master_p010),
        "P010→GPU master");
    require(gpu_slave.deviceIdentity() == gpu_master.deviceIdentity() &&
                gpu_slave.width() == width &&
                gpu_slave.height() == height,
            "GPU 双眼 frame 的 device 或尺寸不一致");
    const auto cpu_slave = take(gpu_slave.copyToCpu(),
                                "GPU slave oracle readback");
    const auto cpu_master = take(gpu_master.copyToCpu(),
                                 "GPU master oracle readback");

    panostitchkit::MetalGpuSession session;
    require(session.initialize().ok(),
            "初始化 GPU-native 拼接会话失败");
    const auto mesh = makeIdentityMesh();
    const auto masks = makeMaskFixture();
    const std::size_t cache_before_invalid_native =
        session.cachedTextureCount();
    const panostitchkit::MetalRgba16FloatFrame invalid_native;
    const auto rejected_invalid_native =
        session.renderDjiPanoRectBgra8Rows(
            mesh,
            masks,
            width,
            height,
            4U,
            8U,
            invalid_native,
            gpu_slave);
    require(!rejected_invalid_native &&
                rejected_invalid_native.status().code ==
                    panostitchkit::ErrorCode::invalid_argument &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() == cache_before_invalid_native,
            "无效 GPU frame 没有在资源分配前失败闭合");
    const auto cpu_pano = session.renderDjiPanoRectBgra8Rows(
        mesh,
        masks,
        width,
        height,
        4U,
        8U,
        cpu_master.view(),
        cpu_slave.view());
    require(cpu_pano.ok(), "CPU-input PanoRect oracle 失败");
    auto counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 2U &&
                counters.final_rgba16float_readback_count == 0U &&
                counters.pano_bgra8_readback_count == 2U &&
                counters.cylinder_seam_bgra8_upload_count == 0U,
            "CPU-input PanoRect 原图上传计数错误");

    session.resetTransferCounters();
    const auto native_pano = session.renderDjiPanoRectBgra8Rows(
        mesh,
        masks,
        width,
        height,
        4U,
        8U,
        gpu_master,
        gpu_slave);
    require(native_pano.ok(),
            "GPU-native PanoRect 失败: " + native_pano.status().message);
    require(native_pano.value().upper.pixels ==
                cpu_pano.value().upper.pixels &&
                native_pano.value().lower.pixels ==
                    cpu_pano.value().lower.pixels,
            "GPU-native PanoRect 没有逐 bit 对齐 CPU-input 接口");
    counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 0U &&
                counters.final_rgba16float_readback_count == 0U &&
                counters.pano_bgra8_readback_count == 2U &&
                counters.cylinder_seam_bgra8_upload_count == 0U,
            "GPU 输入/CPU seam PanoRect 的传输计数错误");

    const auto seam = makeSeam(width, 4U);
    auto cpst = makeCpstFixture(width);
    cpst.ext_alpha_h = 8;
    cpst.alpha00.resize(8U, 0.5F);
    cpst.alpha01.resize(8U, 0.5F);
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.25F;
    options.effect_control = {static_cast<std::int32_t>(height), 0};
    panostitchkit::DjiEisGlobalRotation3 rotation;
    rotation.values = {
         0.995196784359F, -0.057576006599F,  0.079172999604F,
         0.063764090487F,  0.994912907697F, -0.077990043358F,
        -0.074279883996F,  0.082663834673F,  0.993805408151F,
    };

    // 用 PanoRect 的 upper attachment 同时作为 CPU/GPU Cylinder seam，
    // 在不依赖私有 AI 模型数值的前提下锁死整条 seam 零读回/零上传路径。
    // coreH 刻意取 5、CPST ext_alpha_h 取 8、Cylinder 源图高度取 16，
    // 锁定 coreH < ext_alpha_h <= 源图高度仍是合法的独立语义。
    const auto cpu_core_pano = session.renderDjiPanoRectBgra8Rows(
        mesh,
        masks,
        width,
        height,
        6U,
        5U,
        cpu_master.view(),
        cpu_slave.view());
    require(cpu_core_pano.ok(), "CPU core PanoRect oracle 失败");
    const auto cpu_core_cylinder =
        session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            cpu_slave.view(),
            cpu_master.view(),
            cpu_core_pano.value().upper.view(),
            width,
            height,
            cpst,
            options);
    require(cpu_core_cylinder.ok(), "CPU core seam Cylinder oracle 失败");
    const auto cpu_core_fused =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            cpu_slave.view(),
            cpu_master.view(),
            cpu_core_pano.value().upper.view(),
            width,
            height,
            cpst,
            rotation,
            options);
    require(cpu_core_fused.ok(), "CPU core seam fused oracle 失败");

    session.resetTransferCounters();
    session.trimTextureCache();
    auto gpu_core_pano = take(
        session.renderDjiPanoRectMetalBgra8Rows(
            mesh,
            masks,
            width,
            height,
            6U,
            5U,
            gpu_master,
            gpu_slave),
        "GPU-output PanoRect");
    constexpr auto required_bgra_usage =
        panostitchkit::MetalBgra8UnormTextureUsage::shader_read |
        panostitchkit::MetalBgra8UnormTextureUsage::shader_write |
        panostitchkit::MetalBgra8UnormTextureUsage::render_target;
    require(gpu_core_pano.upper.width() == width &&
                gpu_core_pano.upper.height() == 5U &&
                gpu_core_pano.lower.width() == width &&
                gpu_core_pano.lower.height() == 5U &&
                gpu_core_pano.upper.deviceIdentity() ==
                    gpu_core_pano.lower.deviceIdentity() &&
                panostitchkit::hasMetalBgra8UnormTextureUsage(
                    gpu_core_pano.upper.usage(), required_bgra_usage) &&
                panostitchkit::hasMetalBgra8UnormTextureUsage(
                    gpu_core_pano.lower.usage(), required_bgra_usage),
            "GPU PanoRect pair 的尺寸/device/usage 错误");
    void* upper_bgra_texture =
        panostitchkit::MetalBgra8UnormFrameAppleBridge::
            borrowedAppleTexture(gpu_core_pano.upper);
    void* lower_bgra_texture =
        panostitchkit::MetalBgra8UnormFrameAppleBridge::
            borrowedAppleTexture(gpu_core_pano.lower);
    require(upper_bgra_texture != nullptr && lower_bgra_texture != nullptr &&
                upper_bgra_texture != lower_bgra_texture,
            "GPU PanoRect upper/lower 错误复用了同一 lease 槽");

    const std::size_t texture_count_after_bgra_pair =
        session.cachedTextureCount();
    const auto rejected_second_pair =
        session.renderDjiPanoRectMetalBgra8Rows(
            mesh,
            masks,
            width,
            height,
            6U,
            5U,
            gpu_master,
            gpu_slave);
    require(!rejected_second_pair &&
                rejected_second_pair.status().code ==
                    panostitchkit::ErrorCode::out_of_bounds &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() ==
                    texture_count_after_bgra_pair,
            "只剩一个 BGRA 槽时第二个 pair 没有原子失败闭合");

    auto ai_output = take(
        session.acquireMetalBgra8UnormFrame(width, 4U),
        "取得 AiSep GPU output 槽");
    void* ai_output_texture =
        panostitchkit::MetalBgra8UnormFrameAppleBridge::
            borrowedAppleTexture(ai_output);
    require(ai_output_texture != nullptr &&
                ai_output_texture != upper_bgra_texture &&
                ai_output_texture != lower_bgra_texture &&
                panostitchkit::hasMetalBgra8UnormTextureUsage(
                    ai_output.usage(), required_bgra_usage),
            "AiSep output 没有取得第三张独立 usage7 BGRA 纹理");
    const std::size_t full_bgra_pool_texture_count =
        session.cachedTextureCount();
    const auto rejected_fourth_bgra =
        session.acquireMetalBgra8UnormFrame(width, 4U);
    require(!rejected_fourth_bgra &&
                rejected_fourth_bgra.status().code ==
                    panostitchkit::ErrorCode::out_of_bounds &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() ==
                    full_bgra_pool_texture_count,
            "BGRA 三槽全部占用时第四张没有有界失败闭合");
    ai_output = {};
    auto reused_ai_output = take(
        session.acquireMetalBgra8UnormFrame(width, 4U),
        "复用 AiSep GPU output 槽");
    require(
        panostitchkit::MetalBgra8UnormFrameAppleBridge::
            borrowedAppleTexture(reused_ai_output) == ai_output_texture &&
            session.cachedTextureCount() == full_bgra_pool_texture_count,
        "BGRA output lease 释放后没有原槽复用，或发生额外分配");
    reused_ai_output = {};
    require(!session.setNativeBgraPoolCapacity(4U), "已初始化 BGRA 池允许变更容量");
    panostitchkit::MetalGpuSession lookahead_session;
    require(!lookahead_session.setNativeBgraPoolCapacity(5U), "非法 BGRA 容量没有拒绝");
    require(lookahead_session.setNativeBgraPoolCapacity(4U).ok() && lookahead_session.initialize().ok(), "初始化四槽 BGRA 池失败");
    std::vector<panostitchkit::MetalBgra8UnormFrame> held_bgra;
    for (std::size_t i = 0; i < 4U; ++i)
        held_bgra.push_back(take(lookahead_session.acquireMetalBgra8UnormFrame(width, 4U), "取得四槽 BGRA 帧"));
    require(!lookahead_session.acquireMetalBgra8UnormFrame(width, 4U), "第五张 BGRA 没有有界失败");
    lookahead_session.reset();
    for (const auto& frame : held_bgra) require(frame.valid(), "四槽 BGRA reset 破坏 lease");

    session.resetTransferCounters();
    auto native_cylinder_first = take(
        session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            gpu_core_pano.upper,
            width,
            height,
            cpst,
            options),
        "GPU-native Cylinder-only 首槽");
    const auto native_cylinder_cpu = take(
        native_cylinder_first.copyToCpu(),
        "GPU-native Cylinder-only oracle readback");
    require(native_cylinder_cpu.half_bits ==
                cpu_core_cylinder.value().half_bits,
            "GPU-native Cylinder-only 没有逐 half-bit 对齐 CPU 输入接口");
    constexpr auto required_rgba_usage =
        panostitchkit::MetalRgba16FloatTextureUsage::shader_read |
        panostitchkit::MetalRgba16FloatTextureUsage::shader_write |
        panostitchkit::MetalRgba16FloatTextureUsage::render_target;
    require(panostitchkit::hasMetalRgba16FloatTextureUsage(
                native_cylinder_first.usage(), required_rgba_usage),
            "GPU-native Cylinder-only 输出缺少 read/write/render-target usage");
    void* native_cylinder_first_texture =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(native_cylinder_first);
    auto native_cylinder_second = take(
        session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            gpu_core_pano.upper,
            width,
            height,
            cpst,
            options),
        "GPU-native Cylinder-only 第二槽");
    require(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
                borrowedAppleTexture(native_cylinder_second) !=
            native_cylinder_first_texture,
        "GPU-native Cylinder-only 两个存活 lease 错误共用同一纹理");
    const std::size_t cylinder_pool_texture_count =
        session.cachedTextureCount();
    const auto rejected_third_cylinder =
        session.renderDjiEisCpstCylinderRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            gpu_core_pano.upper,
            width,
            height,
            cpst,
            options);
    require(!rejected_third_cylinder &&
                rejected_third_cylinder.status().code ==
                    panostitchkit::ErrorCode::out_of_bounds &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() == cylinder_pool_texture_count,
            "GPU-native Cylinder-only 两槽满时没有有界失败闭合");
    counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 0U &&
                counters.final_rgba16float_readback_count == 0U &&
                counters.pano_bgra8_readback_count == 0U &&
                counters.cylinder_seam_bgra8_upload_count == 0U,
            "GPU-native Cylinder-only 发生了原图/seam 上传或最终读回");
    native_cylinder_first = {};
    native_cylinder_second = {};

    require(gpu_core_pano.upper.height() !=
                static_cast<std::size_t>(cpst.ext_alpha_h),
            "coreH/ext_alpha_h 独立维度回归夹具构造错误");
    auto all_gpu_fused = take(
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            gpu_core_pano.upper,
            width,
            height,
            cpst,
            rotation,
            options),
        "全 GPU PanoRect seam→Cylinder→Global");
    counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 0U &&
                counters.final_rgba16float_readback_count == 0U &&
                counters.pano_bgra8_readback_count == 0U &&
                counters.cylinder_seam_bgra8_upload_count == 0U,
            "全 GPU seam 链发生了 CPU 原图/seam 传输");
    const auto all_gpu_cpu = take(
        all_gpu_fused.copyToCpu(), "全 GPU seam panorama oracle readback");
    require(all_gpu_cpu.half_bits == cpu_core_fused.value().half_bits,
            "全 GPU seam fused 没有逐 half-bit 对齐 CPU seam 接口");
    all_gpu_fused = {};
    gpu_core_pano.upper = {};
    gpu_core_pano.lower = {};
    session.trimTextureCache();

    session.resetTransferCounters();
    const auto cpu_fused =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            cpu_slave.view(),
            cpu_master.view(),
            seam.view(),
            width,
            height,
            cpst,
            rotation,
            options);
    require(cpu_fused.ok(), "CPU-input fused oracle 失败");
    counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 2U &&
                counters.final_rgba16float_readback_count == 1U &&
                counters.pano_bgra8_readback_count == 0U &&
                counters.cylinder_seam_bgra8_upload_count == 1U,
            "CPU-input fused 的上传/最终读回计数错误");

    session.resetTransferCounters();
    session.trimTextureCache();
    auto first = take(
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            seam.view(),
            width,
            height,
            cpst,
            rotation,
            options),
        "GPU-native fused 首帧");
    require(panostitchkit::hasMetalRgba16FloatTextureUsage(
                first.usage(),
                panostitchkit::MetalRgba16FloatTextureUsage::shader_read |
                    panostitchkit::MetalRgba16FloatTextureUsage::shader_write |
                    panostitchkit::MetalRgba16FloatTextureUsage::render_target),
            "GPU-native panorama 缺少 read/write/render-target usage");
    counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 0U &&
                counters.final_rgba16float_readback_count == 0U &&
                counters.pano_bgra8_readback_count == 0U &&
                counters.cylinder_seam_bgra8_upload_count == 1U,
            "GPU-native fused 首帧发生了原图上传或最终读回");
    const auto p010_before_panorama_encode =
        p010_session.gpuInteropInfo();
    const auto encoded_panorama =
        p010_session.convertGpuRgba16FloatToEncoderP010(
            first, *source_encoder);
    require(encoded_panorama.ok(),
            "GPU-native panorama 无法直接进入 P010 encoder pool: " +
                encoded_panorama.status().message);
    const auto p010_after_panorama_encode =
        p010_session.gpuInteropInfo();
    require(p010_after_panorama_encode.gpu_encode_count ==
                    p010_before_panorama_encode.gpu_encode_count + 1U &&
                p010_after_panorama_encode.cpu_upload_count ==
                    p010_before_panorama_encode.cpu_upload_count &&
                p010_after_panorama_encode.cpu_readback_count ==
                    p010_before_panorama_encode.cpu_readback_count,
            "MetalGpuSession→P010 encoder 跨会话链发生了 CPU copy");
    const auto native_cpu = take(first.copyToCpu(),
                                 "GPU-native panorama oracle readback");
    require(native_cpu.half_bits == cpu_fused.value().half_bits,
            "GPU-native fused 输出没有逐 half-bit 对齐 CPU-input 接口");

    void* first_texture =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(first);
    const std::size_t texture_count_after_first =
        session.cachedTextureCount();
    auto second = take(
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            seam.view(),
            width,
            height,
            cpst,
            rotation,
            options),
        "GPU-native fused 第二槽");
    require(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(second) != first_texture &&
            session.cachedTextureCount() == texture_count_after_first + 1U,
        "GPU-native panorama 双槽没有使用两张独立纹理");

    const std::size_t full_pool_texture_count =
        session.cachedTextureCount();
    const auto rejected =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            seam.view(),
            width,
            height,
            cpst,
            rotation,
            options);
    require(!rejected &&
                rejected.status().code ==
                    panostitchkit::ErrorCode::out_of_bounds &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() == full_pool_texture_count,
            "GPU-native panorama 双槽满时没有有界失败闭合");

    first = {};
    auto reused = take(
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            mesh,
            gpu_slave,
            gpu_master,
            seam.view(),
            width,
            height,
            cpst,
            rotation,
            options),
        "GPU-native panorama 槽复用");
    require(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(reused) == first_texture &&
            session.cachedTextureCount() == full_pool_texture_count,
        "释放 panorama lease 后没有复用原槽，或发生额外分配");

    session.trimTextureCache();
    require(session.cachedTextureCount() == 2U,
            "trimTextureCache 错误释放了仍在 lease 的 panorama");
    second = {};
    session.trimTextureCache();
    require(session.cachedTextureCount() == 1U,
            "单个 panorama lease 释放后没有只 trim 空闲槽");
    counters = session.transferCounters();
    require(counters.original_rgba16float_upload_count == 0U &&
                counters.final_rgba16float_readback_count == 0U &&
                counters.pano_bgra8_readback_count == 0U &&
                counters.cylinder_seam_bgra8_upload_count > 0U,
            "GPU-native 多帧链的零上传/零最终读回计数被破坏");
    session.reset();
    require(session.cachedTextureCount() == 0U &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::uninitialized,
            "reset 没有释放会话持有的 panorama pool");
    const auto survivor = take(
        reused.copyToCpu(), "MetalGpuSession reset 后 panorama readback");
    require(survivor.half_bits == cpu_fused.value().half_bits,
            "MetalGpuSession reset 破坏了调用方仍持有的 panorama lease");
    reused = {};

    panostitchkit::MetalRgba16FloatFrame scope_survivor;
    {
        panostitchkit::MetalGpuSession scoped_session;
        require(scoped_session.initialize().ok(),
                "初始化生命周期测试 MetalGpuSession 失败");
        scope_survivor = take(
            scoped_session
                .renderDjiEisCpstCylinderGlobalRotationRgba16Float(
                    mesh, gpu_slave, gpu_master, seam.view(), width, height,
                    cpst, rotation, options),
            "构造跨 MetalGpuSession 析构 panorama");
    }
    const auto scope_survivor_cpu = take(
        scope_survivor.copyToCpu(),
        "MetalGpuSession 析构后 panorama readback");
    require(scope_survivor_cpu.half_bits == cpu_fused.value().half_bits,
            "MetalGpuSession 析构破坏了 panorama texture/lease 生命周期");
#endif
}

void testMetalSessionAndGlobalRotation() {
    panostitchkit::MetalGpuSession session;
    require(session.state() ==
                panostitchkit::MetalGpuSessionState::uninitialized,
            "新 Metal Session 状态不是 uninitialized");

    const auto geometry = makeGeometryFixture();
    const auto before_initialize =
        session.renderDjiOsmo360GlobalRotationRgba16Float(
            geometry.view(), panostitchkit::DjiEisGlobalRotation3{});
    require(!before_initialize.ok(),
            "Metal Session 在 initialize 前错误地执行或回退了 CPU");
    // 只给一个可对齐的虚拟首像素，尺寸故意放大到约 8 GiB 输出。未初始化
    // 必须在任何输出/纹理分配与数据解引用之前失败，且缓存不得增长。
    alignas(std::uint16_t) std::array<std::uint16_t, 4U> virtual_pixel{};
    constexpr std::size_t huge_dimension = 32768U;
    const panostitchkit::ConstRgba16FloatImageView huge_virtual_view{
        virtual_pixel.data(),
        huge_dimension,
        huge_dimension,
        huge_dimension * 4U * sizeof(std::uint16_t),
    };
    const auto huge_before_initialize =
        session.renderDjiOsmo360GlobalRotationRgba16Float(
            huge_virtual_view, panostitchkit::DjiEisGlobalRotation3{});
    const auto huge_pano_before_initialize =
        session.renderDjiPanoRectBgra8Rows(
            makeIdentityMesh(),
            makeMaskFixture(),
            huge_dimension,
            huge_dimension,
            0U,
            huge_dimension,
            geometry.view(),
            geometry.view());
    alignas(std::uint8_t) std::array<std::uint8_t, 4U>
        virtual_seam_pixel{};
    const panostitchkit::ConstImageView huge_virtual_seam{
        virtual_seam_pixel.data(),
        huge_dimension,
        1U,
        huge_dimension * 4U,
        panostitchkit::PixelFormat::bgra8,
    };
    const auto huge_cpst = makeZeroHeightCpstFixture(huge_dimension);
    const auto huge_cylinder_before_initialize =
        session.renderDjiEisCpstCylinderRgba16Float(
            makeIdentityMesh(),
            geometry.view(),
            geometry.view(),
            huge_virtual_seam,
            huge_dimension,
            huge_dimension,
            huge_cpst);
    const auto huge_fused_before_initialize =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            makeIdentityMesh(),
            geometry.view(),
            geometry.view(),
            huge_virtual_seam,
            huge_dimension,
            huge_dimension,
            huge_cpst,
            panostitchkit::DjiEisGlobalRotation3{});
    require(!huge_before_initialize.ok() &&
                !huge_pano_before_initialize.ok() &&
                !huge_cylinder_before_initialize.ok() &&
                !huge_fused_before_initialize.ok() &&
                session.cachedTextureCount() == 0U &&
                session.cachedBufferCount() == 0U,
            "未初始化的 Metal API 在失败前分配了巨大输出或缓存资源");

    const panostitchkit::Status initialized = session.initialize();
#if defined(__APPLE__) && defined(__aarch64__)
    require(initialized.ok(),
            "Apple arm64 Metal Session 初始化失败: " +
                initialized.message);
    require(session.state() ==
                panostitchkit::MetalGpuSessionState::ready,
            "Metal Session 初始化后状态不是 ready");
    require(!session.deviceName().empty(), "Metal deviceName 为空");
    require(session.cachedPipelineCount() == 3U,
            "global/PanoRect/Cylinder pipeline 没有完整进入缓存");
    require(session.initialize().ok() &&
                session.cachedPipelineCount() == 3U,
            "重复 initialize 重新编译或破坏了 pipeline cache");

    const auto identity =
        session.renderDjiOsmo360GlobalRotationRgba16Float(
            geometry.view(), panostitchkit::DjiEisGlobalRotation3{});
    require(identity.ok(), "Metal identity global 渲染失败");
    require(session.cachedTextureCount() == 2U,
            "Metal global 没有缓存跨帧输入/输出纹理");
    constexpr std::array<float, 8> expected_red{
        6.0F, 5.0F, 8.0F, 7.0F,
        2.0F, 1.0F, 4.0F, 3.0F,
    };
    for (std::size_t index = 0U; index < expected_red.size(); ++index) {
        require(identity.value().half_bits[index * 4U] ==
                    half(expected_red[index]),
                "Metal identity 没有保持 DJI 球面坐标/V 方向");
    }

    const auto adversarial = makeAdversarialFixture();
    panostitchkit::DjiEisGlobalRotation3 rotation;
    rotation.values = {
         0.995196784359F, -0.057576006599F,  0.079172999604F,
         0.063764090487F,  0.994912907697F, -0.077990043358F,
        -0.074279883996F,  0.082663834673F,  0.993805408151F,
    };
    const auto gpu =
        session.renderDjiOsmo360GlobalRotationRgba16Float(
            adversarial.view(), rotation);
    require(gpu.ok(), "Metal 对抗渲染失败");
    // Pinned 1.2.11 pano.metallib, 240x120 initCylinderRotate grid.
    // research_global_half_1211_oracle --osv-frame0 4 240 --adversarial.
    // CPU analytic sampling does not reproduce raster interpolation rounding.
    constexpr std::array<std::uint16_t, 32> expected_oracle{
        12624U, 13312U, 14336U, 15360U,
        29110U, 13312U, 14336U, 15360U,
        27552U, 13312U, 14336U, 15360U,
        23989U, 13312U, 14336U, 15360U,
        14093U, 13312U, 14336U, 15360U,
        21782U, 13312U, 14336U, 15360U,
        29018U, 13312U, 14336U, 15360U,
        18988U, 13312U, 14336U, 15360U,
    };
    require(std::equal(expected_oracle.begin(), expected_oracle.end(),
                       gpu.value().half_bits.begin(), gpu.value().half_bits.end()),
            "Metal global 未逐 bit 命中 1.2.11 光栅 half oracle");
    require(session.cachedTextureCount() == 2U,
            "同尺寸第二帧错误地扩张了 Metal 纹理缓存");

    const auto masks = makeMaskFixture();
    auto constant_mesh = makeIdentityMesh();
    constant_mesh.master.assign(4U, {0.5F, 0.5F});
    constant_mesh.slave.assign(4U, {0.5F, 0.5F});
    const auto pano_master = makeUniformHalfImage(
        2U, 2U, {half(0.25F), half(0.5F), half(0.75F), half(0.125F)});
    const auto pano_slave = makeUniformHalfImage(
        2U, 2U, {half(1.0F), half(0.125F), half(0.0F), half(0.875F)});
    const auto pano = session.renderDjiPanoRectBgra8Rows(
        constant_mesh,
        masks,
        2U,
        2U,
        0U,
        2U,
        pano_master.view(),
        pano_slave.view());
    require(pano.ok(), "Metal PanoRect 双 MRT 渲染失败: " +
                           pano.status().message);
    constexpr std::array<std::uint8_t, 4U> expected_master{
        191U, 128U, 64U, 255U};
    constexpr std::array<std::uint8_t, 4U> expected_slave{
        0U, 32U, 255U, 55U};
    for (std::size_t pixel = 0U; pixel < 4U; ++pixel) {
        for (std::size_t channel = 0U; channel < 4U; ++channel) {
            require(pano.value().lower.pixels[pixel * 4U + channel] ==
                        expected_master[channel],
                    "Metal PanoRect master/lower 的 BGRA attachment 语义错误");
            require(pano.value().upper.pixels[pixel * 4U + channel] ==
                        expected_slave[channel],
                    "Metal PanoRect slave/upper 的 sRGB mask 或 BGRA 语义错误");
        }
    }

    // Native zero-padding coordinates round (-1e-9 - .5) + .5 to zero.
    // Testing the raw UV before this round trip incorrectly discards the sample.
    auto boundary_mesh = constant_mesh;
    boundary_mesh.master.assign(4U, {-1.0e-9F, 0.5F});
    boundary_mesh.slave.assign(4U, {-1.0e-9F, 0.5F});
    const auto boundary_pano = session.renderDjiPanoRectBgra8Rows(
        boundary_mesh, masks, 2U, 2U, 0U, 2U,
        pano_master.view(), pano_slave.view());
    require(boundary_pano.ok(), "PanoRect padding round-trip boundary failed");
    require(boundary_pano.value().upper.pixels == pano.value().upper.pixels &&
                boundary_pano.value().lower.pixels == pano.value().lower.pixels,
            "PanoRect discarded a UV made valid by native padding rounding");

    auto gradient_allocated =
        panostitchkit::Rgba16FloatImage::allocate(4U, 4U);
    require(gradient_allocated.ok(), "无法分配 Metal PanoRect 行裁剪 fixture");
    auto gradient = std::move(gradient_allocated).value();
    for (std::size_t y = 0U; y < 4U; ++y) {
        for (std::size_t x = 0U; x < 4U; ++x) {
            const std::size_t offset = (y * 4U + x) * 4U;
            gradient.half_bits[offset] = half(static_cast<float>(x) / 4.0F);
            gradient.half_bits[offset + 1U] =
                half(static_cast<float>(y) / 4.0F);
            gradient.half_bits[offset + 2U] =
                half(static_cast<float>(x + y) / 8.0F);
            gradient.half_bits[offset + 3U] = half(1.0F);
        }
    }
    const auto cpu_rows =
        panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
            makeIdentityMesh(),
            masks,
            5U,
            6U,
            2U,
            3U,
            gradient.view(),
            gradient.view());
    const auto gpu_rows = session.renderDjiPanoRectBgra8Rows(
        makeIdentityMesh(),
        masks,
        5U,
        6U,
        2U,
        3U,
        gradient.view(),
        gradient.view());
    require(cpu_rows.ok() && gpu_rows.ok(),
            "Metal PanoRect 中央 rows 对抗 fixture 渲染失败" +
                (gpu_rows.ok() ? std::string{} :
                                 ": " + gpu_rows.status().message));
    require(gpu_rows.value().upper.pixels ==
                cpu_rows.value().upper.pixels &&
                gpu_rows.value().lower.pixels ==
                    cpu_rows.value().lower.pixels,
            "Metal PanoRect 中央 rows 没有保持完整输出坐标或 sampler 语义");

    constexpr std::size_t cpst_width = 8U;
    constexpr std::size_t cpst_height = 16U;
    constexpr std::array<std::uint16_t, 4U> raw{
        0x3266U, 0x3666U, 0x38cdU, 0x3c00U};
    const auto cylinder_slave =
        makeUniformHalfImage(cpst_width, cpst_height, raw);
    const auto cylinder_master =
        makeUniformHalfImage(cpst_width, cpst_height, raw);
    const auto seam = makeSeam(cpst_width, 4U);
    const auto cpst = makeCpstFixture(cpst_width);
    panostitchkit::DjiEisCpuCylinderOptions cylinder_options;
    cylinder_options.stitch_width = 0.25F;
    cylinder_options.effect_control = {
        static_cast<std::int32_t>(cpst_height), 0};
    const auto cpu_cylinder =
        panostitchkit::renderDjiEisCpuCylinderRgba16Float(
            makeIdentityMesh(),
            cylinder_slave.view(),
            cylinder_master.view(),
            seam.view(),
            cpst_width,
            cpst_height,
            cpst,
            cylinder_options);
    const auto gpu_cylinder =
        session.renderDjiEisCpstCylinderRgba16Float(
            makeIdentityMesh(),
            cylinder_slave.view(),
            cylinder_master.view(),
            seam.view(),
            cpst_width,
            cpst_height,
            cpst,
            cylinder_options);
    require(cpu_cylinder.ok() && gpu_cylinder.ok(),
            "Metal CPST Cylinder 对抗 fixture 渲染失败" +
                (gpu_cylinder.ok() ? std::string{} :
                                     ": " + gpu_cylinder.status().message));
    require(gpu_cylinder.value().half_bits ==
                cpu_cylinder.value().half_bits,
            "Metal CPST Cylinder 未逐 half-bit 对齐 Studio metallib fixture");

    struct CpstOraclePixel {
        std::size_t x;
        std::size_t y;
        std::array<std::uint16_t, 3U> rgb;
    };
    constexpr std::array<CpstOraclePixel, 8U> direct_oracle{{
        {0U, 2U, {11859U, 13706U, 14606U}},
        {7U, 2U, {12906U, 14122U, 14814U}},
        {0U, 5U, {12731U, 13922U, 14669U}},
        {7U, 5U, {13025U, 14069U, 14743U}},
        {0U, 10U, {13539U, 14178U, 14226U}},
        {7U, 10U, {13140U, 13914U, 13945U}},
        {0U, 13U, {12983U, 13963U, 14521U}},
        {7U, 13U, {12921U, 13932U, 14505U}},
    }};
    for (const auto& expected : direct_oracle) {
        const std::uint16_t* pixel =
            gpu_cylinder.value().half_bits.data() +
            (expected.y * cpst_width + expected.x) * 4U;
        require(pixel[0] == expected.rgb[0] &&
                    pixel[1] == expected.rgb[1] &&
                    pixel[2] == expected.rgb[2],
                "Metal CPST Cylinder 未命中直接 Studio metallib oracle");
    }

    const auto independent_global =
        session.renderDjiOsmo360GlobalRotationRgba16Float(
            gpu_cylinder.value().view(), rotation);
    const auto fused =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            makeIdentityMesh(),
            cylinder_slave.view(),
            cylinder_master.view(),
            seam.view(),
            cpst_width,
            cpst_height,
            cpst,
            rotation,
            cylinder_options);
    require(independent_global.ok() && fused.ok(),
            "Metal fused Cylinder→Global fixture 渲染失败" +
                (fused.ok() ? std::string{} :
                              ": " + fused.status().message));
    require(fused.value().half_bits ==
                independent_global.value().half_bits,
            "fused Cylinder→Global 未逐 half-bit 对齐独立两段结果");
    require(session.cachedPipelineCount() == 3U,
            "fused API 错误编译了额外 pipeline");

    const std::size_t fused_texture_count =
        session.cachedTextureCount();
    const std::size_t fused_buffer_count = session.cachedBufferCount();
    const auto fused_second_frame =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            makeIdentityMesh(),
            cylinder_slave.view(),
            cylinder_master.view(),
            seam.view(),
            cpst_width,
            cpst_height,
            cpst,
            rotation,
            cylinder_options);
    require(fused_second_frame.ok() &&
                session.cachedTextureCount() == fused_texture_count &&
                session.cachedBufferCount() == fused_buffer_count,
            "fused 同尺寸第二帧没有复用纹理/mesh/CPST buffer");

    auto invalid_fused_rotation = rotation;
    invalid_fused_rotation.values[4] =
        std::numeric_limits<float>::quiet_NaN();
    constexpr std::size_t huge_fused_dimension = 32768U;
    const auto rejected_fused =
        session.renderDjiEisCpstCylinderGlobalRotationRgba16Float(
            makeIdentityMesh(),
            cylinder_slave.view(),
            cylinder_master.view(),
            seam.view(),
            cpst_width,
            cpst_height,
            cpst,
            invalid_fused_rotation,
            cylinder_options,
            huge_fused_dimension,
            huge_fused_dimension);
    require(!rejected_fused.ok() &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() == fused_texture_count &&
                session.cachedBufferCount() == fused_buffer_count,
            "fused 参数失败没有保持会话/缓存原子性，或提前分配巨大输出");

    const std::size_t texture_count_before_invalid =
        session.cachedTextureCount();
    const std::size_t buffer_count_before_invalid =
        session.cachedBufferCount();
    auto invalid_cpst = cpst;
    invalid_cpst.valid = false;
    const auto rejected_cpst =
        session.renderDjiEisCpstCylinderRgba16Float(
            makeIdentityMesh(),
            cylinder_slave.view(),
            cylinder_master.view(),
            seam.view(),
            cpst_width,
            cpst_height,
            invalid_cpst,
            cylinder_options);
    require(!rejected_cpst.ok() &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready &&
                session.cachedTextureCount() ==
                    texture_count_before_invalid &&
                session.cachedBufferCount() ==
                    buffer_count_before_invalid,
            "残缺 CPST 没有在资源分配前失败闭合");
    require(session.cachedBufferCount() > 0U,
            "PanoRect/Cylinder mesh 与 CPST staging buffer 未进入缓存");

    auto invalid_rotation = rotation;
    invalid_rotation.values[0] =
        std::numeric_limits<float>::quiet_NaN();
    const auto rejected =
        session.renderDjiOsmo360GlobalRotationRgba16Float(
            adversarial.view(), invalid_rotation);
    require(!rejected.ok(), "Metal global 没有拒绝 NaN 矩阵");
    require(session.state() ==
                panostitchkit::MetalGpuSessionState::ready,
            "参数校验失败错误地毒化了 Metal Session");

    session.trimTextureCache();
    require(session.cachedTextureCount() == 0U &&
                session.cachedPipelineCount() == 3U &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready,
            "trimTextureCache 错误地释放 pipeline 或改变会话状态");
    session.trimBufferCache();
    require(session.cachedBufferCount() == 0U &&
                session.cachedPipelineCount() == 3U &&
                session.state() ==
                    panostitchkit::MetalGpuSessionState::ready,
            "trimBufferCache 错误地释放 pipeline 或改变会话状态");

    session.reset();
    require(session.state() ==
                panostitchkit::MetalGpuSessionState::uninitialized &&
                session.cachedPipelineCount() == 0U,
            "Metal Session reset 没有释放 pipeline cache");
#else
    require(!initialized.ok(), "非 Apple arm64 平台错误地初始化 Metal");
    require(initialized.code == panostitchkit::ErrorCode::unsupported,
            "非 Apple arm64 Metal 初始化错误码不是 unsupported");
    require(session.state() ==
                panostitchkit::MetalGpuSessionState::initialization_failed,
            "不支持平台的 Metal Session 状态错误");
#endif
}

}  // namespace

void testSourceBgraBridge(){using namespace panostitchkit;
 MetalGpuSession session;require(session.initialize().ok(),"Bridge session initialization failed");
 Image input;input.width=17;input.height=5;input.row_stride=17*4+8;input.format=PixelFormat::bgra8;input.pixels.assign(input.row_stride*5,0xad);
 for(unsigned y=0;y<5;++y)for(unsigned x=0;x<17*4;++x)input.pixels[y*input.row_stride+x]=(x*13+y*37)%256;
 auto frame=take(session.uploadMetalBgra8UnormFrame(input.view()),"Upload source seam");auto image=take(session.readbackMetalBgra8UnormFrame(frame),"Read source seam");
 for(unsigned y=0;y<5;++y)require(std::equal(image.pixels.begin()+y*image.row_stride,image.pixels.begin()+(y+1)*image.row_stride,input.pixels.begin()+y*input.row_stride),"BGRA bridge changed padded pixels");
 require(!session.readbackMetalBgra8UnormFrame({})&&!session.uploadMetalBgra8UnormFrame({}),"Invalid bridge inputs accepted");
 auto counts=session.transferCounters();require(counts.pano_bgra8_readback_count==1&&counts.cylinder_seam_bgra8_upload_count==1&&counts.original_rgba16float_upload_count==0&&counts.final_rgba16float_readback_count==0,"Bridge counters differ");
}

int main() {
    testSourceBgraBridge();
    testMetalSessionAndGlobalRotation();
    testGpuNativeTextureChain();
    std::cout << "metal gpu tests passed\n";
    return 0;
}
