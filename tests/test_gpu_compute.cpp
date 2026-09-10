#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <future>
#include <stdexcept>
#include "../src/internal/pano_mask_snapshot.hpp"

#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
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

panostitchkit::Rgba16FloatImage makeGradient(std::size_t width,
                                              std::size_t height,
                                              float bias) {
    auto allocated =
        panostitchkit::Rgba16FloatImage::allocate(width, height);
    require(allocated.ok(), "无法分配 GPU 计算 fixture");
    auto image = std::move(allocated).value();
    for (std::size_t y = 0U; y < height; ++y) {
        for (std::size_t x = 0U; x < width; ++x) {
            std::uint16_t* pixel =
                image.half_bits.data() + (y * width + x) * 4U;
            pixel[0] = panostitchkit::encodeIeee754Binary16(
                0.2F + 0.5F * static_cast<float>(x) /
                           static_cast<float>(width) + bias);
            pixel[1] = panostitchkit::encodeIeee754Binary16(
                0.3F + 0.4F * static_cast<float>(y) /
                           static_cast<float>(height));
            pixel[2] = panostitchkit::encodeIeee754Binary16(
                0.6F - 0.2F * static_cast<float>(x) /
                           static_cast<float>(width));
            pixel[3] = panostitchkit::encodeIeee754Binary16(1.0F);
        }
    }
    return image;
}

panostitchkit::Image makeSeam(std::size_t width, std::size_t height) {
    auto allocated = panostitchkit::Image::allocate(
        width, height, panostitchkit::PixelFormat::bgra8);
    require(allocated.ok(), "无法分配 GPU 计算 seam fixture");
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
    const auto resize = [width](std::vector<float>* values) {
        values->resize(width);
    };
    resize(&cpst.y00);
    resize(&cpst.cr00);
    resize(&cpst.cb00);
    resize(&cpst.y01);
    resize(&cpst.cr01);
    resize(&cpst.cb01);
    resize(&cpst.mean_gray00);
    resize(&cpst.mean_gray01);
    resize(&cpst.edge_y_00);
    resize(&cpst.edge_cr_00);
    resize(&cpst.edge_cb_00);
    resize(&cpst.edge_y_01);
    resize(&cpst.edge_cr_01);
    resize(&cpst.edge_cb_01);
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

panostitchkit::DjiPanoRectSrgbMask makeMask(std::size_t width,
                                             std::size_t height,
                                             std::uint8_t base) {
    panostitchkit::DjiPanoRectSrgbMask mask;
    mask.width = width;
    mask.height = height;
    mask.encoded_red.resize(width * height);
    for (std::size_t index = 0U; index < width * height; ++index) {
        mask.encoded_red[index] =
            static_cast<std::uint8_t>((base + index * 7U) & 0xffU);
    }
    return mask;
}

// GPU 与 CPU 的差异只应来自采样器/收窄精度：CPU 参考实现锁定的是 Metal 的
// half 采样，GL/CUDA 用 float32 过滤后再 RNE 收窄。允许两个 half ULP。
constexpr double kHalfTolerance = 1.0 / 1024.0;
// BGRA8 通道允许 1 个码值的差异，来自 sRGB EOTF 与 float 舍入路径不同。
constexpr int kBgra8Tolerance = 1;

// 未初始化的会话必须在所有平台上给出同一诊断，不依赖是否存在 GPU。
void testUninitializedContract() {
    panostitchkit::GpuComputeSession session;
    require(session.state() ==
                panostitchkit::GpuComputeSessionState::uninitialized,
            "新建 GPU 计算会话应处于 uninitialized");
    auto image = panostitchkit::Rgba16FloatImage::allocate(4U, 4U);
    require(image.ok(), "无法分配契约测试图像");
    panostitchkit::DjiEisGlobalRotation3 rotation;
    auto rotated = session.renderGlobalRotationRgba16Float(
        image.value().view(), rotation);
    require(!rotated.ok(), "未初始化会话不应成功渲染");
    require(rotated.status().code ==
                panostitchkit::ErrorCode::invalid_argument,
            "未初始化会话必须返回 invalid_argument");
    require(session.deviceInfo().device_name.empty(),
            "未初始化会话不应报告设备名");
}

void testGlobalRotation(panostitchkit::GpuComputeSession& session) {
    const std::size_t width = 64U;
    const std::size_t height = 32U;
    const auto input = makeGradient(width, height, 0.0F);
    panostitchkit::DjiEisGlobalRotation3 rotation;
    auto gpu = session.renderGlobalRotationRgba16Float(
        input.view(), rotation);
    require(gpu.ok(), "GPU 全局旋转失败: " + gpu.status().message);
    auto cpu = panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
        input.view(), rotation);
    require(cpu.ok(), "CPU 全局旋转失败");
    require(gpu.value().half_bits.size() == cpu.value().half_bits.size(),
            "全局旋转输出尺寸不一致");
    double worst = 0.0;
    for (std::size_t index = 0U; index < cpu.value().half_bits.size();
         ++index) {
        const double a = panostitchkit::decodeIeee754Binary16(
            gpu.value().half_bits[index]);
        const double b = panostitchkit::decodeIeee754Binary16(
            cpu.value().half_bits[index]);
        worst = std::max(worst, std::abs(a - b));
    }
    require(worst <= kHalfTolerance,
            "GPU 全局旋转与 CPU 参考偏差超过容差: " + std::to_string(worst));
    std::cout << "  global_rotation max|diff| = " << worst << '\n';
}

// 后端跨帧缓存纹理与顶点缓冲；同尺寸重复调用（槽位复用）与变尺寸调用
// （槽位重建）都必须继续对齐 CPU 参考，不能读到上一帧的残留内容。
void testSlotCacheCoherence(panostitchkit::GpuComputeSession& session) {
    panostitchkit::DjiEisGlobalRotation3 rotation;
    for (const std::size_t width : {64U, 64U, 96U, 64U}) {
        const std::size_t height = width / 2U;
        const auto input = makeGradient(width, height,
                                        0.01F * static_cast<float>(width));
        auto gpu = session.renderGlobalRotationRgba16Float(
            input.view(), rotation);
        require(gpu.ok(), "缓存复用/重建路径渲染失败: " + gpu.status().message);
        auto cpu = panostitchkit::renderDjiOsmo360GlobalRotationRgba16Float(
            input.view(), rotation);
        require(cpu.ok(), "CPU 参考失败");
        double worst = 0.0;
        for (std::size_t index = 0U; index < cpu.value().half_bits.size();
             ++index) {
            const double a = panostitchkit::decodeIeee754Binary16(
                gpu.value().half_bits[index]);
            const double b = panostitchkit::decodeIeee754Binary16(
                cpu.value().half_bits[index]);
            worst = std::max(worst, std::abs(a - b));
        }
        require(worst <= kHalfTolerance,
                "缓存路径下 GPU 结果偏离 CPU 参考: " + std::to_string(worst));
    }
    std::cout << "  slot-cache coherence ok (reuse + resize)\n";
}

void testCpstCylinder(panostitchkit::GpuComputeSession& session) {
    const std::size_t width = 8U;
    const std::size_t height = 16U;
    const auto slave = makeGradient(width, height, 0.0F);
    const auto master = makeGradient(width, height, 0.1F);
    const auto seam = makeSeam(width, 4U);
    const auto cpst = makeCpstFixture(width);
    panostitchkit::DjiEisCpuCylinderOptions options;
    options.stitch_width = 0.25F;
    options.effect_control = {static_cast<std::int32_t>(height), 0};

    auto gpu = session.renderCpstCylinderRgba16Float(
        makeIdentityMesh(), slave.view(), master.view(), seam.view(),
        width, height, cpst, options);
    require(gpu.ok(), "GPU CPST Cylinder 失败: " + gpu.status().message);
    auto cpu = panostitchkit::renderDjiEisCpuCylinderRgba16Float(
        makeIdentityMesh(), slave.view(), master.view(), seam.view(),
        width, height, cpst, options);
    require(cpu.ok(), "CPU CPST Cylinder 失败");
    double worst = 0.0;
    for (std::size_t index = 0U; index < cpu.value().half_bits.size();
         ++index) {
        const double a = panostitchkit::decodeIeee754Binary16(
            gpu.value().half_bits[index]);
        const double b = panostitchkit::decodeIeee754Binary16(
            cpu.value().half_bits[index]);
        worst = std::max(worst, std::abs(a - b));
    }
    require(worst <= kHalfTolerance,
            "GPU CPST Cylinder 与 CPU 参考偏差超过容差: " +
                std::to_string(worst));
    std::cout << "  cpst_cylinder  max|diff| = " << worst << '\n';

    // Source 1.2.11 keeps the AI overlap width independent of the fixed
    // cylinder target. The shader uses normalized seam/factor coordinates.
    auto independent = session.renderCpstCylinderRgba16Float(
        makeIdentityMesh(), slave.view(), master.view(), seam.view(),
        width * 2U, height, cpst, options);
    require(independent.ok() && independent.value().width == width * 2U &&
            independent.value().height == height,
            "Cylinder must accept a seam width independent of target width");

    // colorAdjust=1 是唯一语义：残缺 payload 必须在触及 GPU 资源前失败。
    auto invalid_cpst = cpst;
    invalid_cpst.valid = false;
    auto rejected = session.renderCpstCylinderRgba16Float(
        makeIdentityMesh(), slave.view(), master.view(), seam.view(),
        width, height, invalid_cpst, options);
    require(!rejected.ok(), "valid=false 的 CPST payload 必须被拒绝");
}

void testPanoRectRows(panostitchkit::GpuComputeSession& session) {
    const std::size_t output_width = 16U;
    const std::size_t output_height = 32U;
    const std::size_t first_row = 8U;
    const std::size_t row_count = 8U;
    const auto master = makeGradient(12U, 10U, 0.0F);
    const auto slave = makeGradient(12U, 10U, 0.2F);
    const panostitchkit::DjiPanoRectMaskPair masks{
        makeMask(4U, 4U, 30U), makeMask(4U, 4U, 200U)};

    auto gpu = session.renderPanoRectBgra8Rows(
        makeIdentityMesh(), masks, output_width, output_height, first_row,
        row_count, master.view(), slave.view());
    require(gpu.ok(), "GPU PanoRect 行渲染失败: " + gpu.status().message);
    auto cpu = panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(
        makeIdentityMesh(), masks, output_width, output_height, first_row,
        row_count, master.view(), slave.view());
    require(cpu.ok(), "CPU PanoRect 行渲染失败");

    for (int which = 0; which < 2; ++which) {
        const panostitchkit::Image& gpu_image =
            which == 0 ? gpu.value().upper : gpu.value().lower;
        const panostitchkit::Image& cpu_image =
            which == 0 ? cpu.value().upper : cpu.value().lower;
        require(gpu_image.width == cpu_image.width &&
                    gpu_image.height == cpu_image.height,
                "PanoRect MRT 尺寸不一致");
        require(gpu_image.height == row_count,
                "PanoRect 只应返回请求的行数");
        int worst = 0;
        for (std::size_t y = 0U; y < cpu_image.height; ++y) {
            for (std::size_t x = 0U; x < cpu_image.width * 4U; ++x) {
                const int a = gpu_image.pixels[y * gpu_image.row_stride + x];
                const int b = cpu_image.pixels[y * cpu_image.row_stride + x];
                worst = std::max(worst, std::abs(a - b));
            }
        }
        require(worst <= kBgra8Tolerance,
                std::string("GPU PanoRect ") +
                    (which == 0 ? "upper" : "lower") +
                    " 与 CPU 参考偏差超过容差: " + std::to_string(worst));
        std::cout << "  pano_rect " << (which == 0 ? "upper" : "lower")
                  << "  max|diff| = " << worst << " (码值)\n";
    }

    // 行区间越界必须在分配任何 GPU 资源前失败。
    auto rejected = session.renderPanoRectBgra8Rows(
        makeIdentityMesh(), masks, output_width, output_height,
        output_height - 2U, 8U, master.view(), slave.view());
    require(!rejected.ok(), "越界行区间必须被拒绝");
    require(rejected.status().code ==
                panostitchkit::ErrorCode::out_of_bounds,
            "越界行区间必须返回 out_of_bounds");
}

void testMutableMaskCache(panostitchkit::GpuComputeSession& session) {
    constexpr std::size_t width = 16, height = 32;
    const auto master = makeGradient(12, 10, 0.0F);
    const auto slave = makeGradient(12, 10, 0.2F);
    panostitchkit::DjiPanoRectMaskPair masks{makeMask(4,4,30), makeMask(4,4,200)};
    const auto render = [&] {
        auto gpu = session.renderPanoRectBgra8Rows(makeIdentityMesh(), masks, width, height,
                                                   0, height, master.view(), slave.view());
        require(gpu.ok(), "Mutable-mask GPU rendering failed: " + gpu.status().message);
        auto cpu = panostitchkit::renderDjiPanoRectCpuMeshBgra8Rows(makeIdentityMesh(), masks,
            width, height, 0, height, master.view(), slave.view());
        require(cpu.ok(), "Mutable-mask CPU rendering failed");
        for (int eye = 0; eye < 2; ++eye) {
            const auto& actual = eye == 0 ? gpu.value().upper : gpu.value().lower;
            const auto& expected = eye == 0 ? cpu.value().upper : cpu.value().lower;
            require(actual.width == expected.width && actual.height == expected.height,
                    "Mutable-mask output dimensions differ");
            for (std::size_t y = 0; y < height; ++y)
                for (std::size_t x = 0; x < width*4; ++x)
                    require(std::abs(int(actual.pixels[y*actual.row_stride+x]) -
                                     int(expected.pixels[y*expected.row_stride+x])) <= kBgra8Tolerance,
                            "Mask cache returned stale or incorrectly sized content");
        }
        return std::move(gpu).value();
    };
    const auto same = [](const auto& a, const auto& b) {
        return a.upper.pixels == b.upper.pixels && a.lower.pixels == b.lower.pixels;
    };
    const auto first = render();
    require(same(first, render()), "Unchanged masks must repeat the same output");
    const auto* masterStorage = masks.camera_0_master.encoded_red.data();
    masks.camera_0_master.encoded_red[5] = 255;
    require(masterStorage == masks.camera_0_master.encoded_red.data(), "Mutation test unexpectedly reallocated the mask");
    const auto masterChanged = render();
    require(first.lower.pixels != masterChanged.lower.pixels &&
            first.upper.pixels == masterChanged.upper.pixels,
            "In-place master mask mutation must update only its output eye");
    require(same(masterChanged, render()), "Changed mask snapshot must remain coherent on reuse");

    masks.camera_1_slave.encoded_red[10] = 0;
    const auto bothChanged = render();
    require(masterChanged.upper.pixels != bothChanged.upper.pixels &&
            masterChanged.lower.pixels == bothChanged.lower.pixels,
            "In-place slave mask mutation must update only its output eye");

    // Preserve both byte contents and area while changing their 2-D layout.
    // A content-only cache would incorrectly reuse the old 4x4 interpretation.
    masks.camera_0_master.width = 8;
    masks.camera_0_master.height = 2;
    const auto resized = render();
    require(resized.lower.pixels != bothChanged.lower.pixels,
            "Same-area mask resize must change the sampled alpha layout");
    require(same(resized, render()), "Resized mask must remain coherent on reuse");
    masks.camera_0_master.width = masks.camera_0_master.height = 4;
    require(same(bothChanged, render()), "Restoring dimensions must restore the original mask sampling");
    std::cout << "  mask-content cache ok (repeat + in-place mutations + same-area resize)\n";
}

void testMaskSnapshots(panostitchkit::GpuComputeSession& session) {
    using namespace panostitchkit;
    using Scope=internal::PanoMaskSnapshotScope;
    const auto backend=session.deviceInfo().backend;
    GpuComputeSession reference;
    require(reference.initialize(backend).ok(),"Cannot initialize mask reference session");
    const auto master=makeGradient(12,10,0.f),slave=makeGradient(12,10,.2f);
    DjiPanoRectMaskPair a{makeMask(4,4,30),makeMask(4,4,200)};
    auto b=a;
    int identityAddress=0;
    auto newIdentity=[&](){return std::shared_ptr<const void>(&identityAddress,[](const void*){});};
    auto owner=newIdentity();auto other=std::make_shared<int>(0);
    unsigned cases=0;
    auto draw=[&](GpuComputeSession& s,const DjiPanoRectMaskPair& mask){
        return s.renderPanoRectBgra8Rows(makeIdentityMesh(),mask,16,32,0,32,master.view(),slave.view());
    };
    auto verify=[&](const DjiPanoRectMaskPair& mask){
        auto expected=[&](){Scope ordinary(mask,{});return draw(reference,mask);}();
        auto actual=draw(session,mask);
        require(expected.ok() && actual.ok(),"Mask snapshot render failed");
        require(expected.value().upper.pixels==actual.value().upper.pixels &&
            expected.value().lower.pixels==actual.value().lower.pixels,"Mask snapshot reused stale texture data");
        ++cases;
    };
    verify(a);
    {
        Scope frozen(a,owner);verify(a);verify(a);
        // An ordinary mask with identical bytes must revoke the old fast tag.
        // Its later in-place mutation cannot make the immutable A sample B.
        verify(b);b.camera_0_master.encoded_red[5]=255;verify(b);verify(a);
        require(!Scope::identityFor(b.camera_0_master),"Snapshot scope accepted another pair");
        {
            Scope nested(b,other);verify(b);
            require(!Scope::identityFor(a.camera_0_master),"Nested scope leaked its predecessor");
        }
        verify(a);
        try {Scope nested(b,other);verify(b);throw std::runtime_error("scope unwind");}
        catch(const std::runtime_error&){}
        require(Scope::identityFor(a.camera_0_master)==owner,"Exception did not restore outer mask scope");
        verify(a);
        require(std::async(std::launch::async,[&]{return !Scope::identityFor(a.camera_0_master);}).get(),
            "Immutable mask scope leaked to another thread");
        auto invalid=a;invalid.camera_0_master.width=0;
        {Scope rejected(invalid,other);auto result=draw(session,invalid);require(!result,"Invalid scoped mask was accepted");}
        verify(a);
    }
    require(!Scope::identityFor(a.camera_0_master),"Mask scope escaped its lifetime");
    std::weak_ptr<const void> expired=owner;owner.reset();
    require(expired.expired(),"GPU mask cache retained a strong snapshot owner");
    // Reuse the very same pair/vector/raw identity addresses with a new owner.
    // owner_before must distinguish the control blocks even though get matches.
    const auto* storage=a.camera_0_master.encoded_red.data();
    a.camera_0_master.encoded_red[5]=0;owner=newIdentity();
    require(storage==a.camera_0_master.encoded_red.data(),"Snapshot replacement unexpectedly changed storage");
    {Scope frozen(a,owner);verify(a);verify(a);}
    owner.reset();a.camera_0_master.width=8;a.camera_0_master.height=2;owner=newIdentity();
    {Scope frozen(a,owner);verify(a);}
    owner.reset();a.camera_0_master.width=a.camera_0_master.height=4;owner=newIdentity();
    {Scope frozen(a,owner);verify(a);session.reset();require(session.initialize(backend).ok(),"Mask reset failed");verify(a);}
    owner.reset();b.camera_1_slave.encoded_red[10]=0;verify(b);verify(a);
    std::cout<<"  mask snapshots ok: "<<cases<<" exact renders, scoped identity, mutation, nesting, thread isolation, resize and reset\n";
}

// 显式指定后端时必须要么成功、要么给出 unsupported，并把会话置为
// initialization_failed；不允许静默回退到另一个后端。
void testExplicitBackendSelection(
    const std::vector<panostitchkit::GpuComputeDeviceInfo>& available) {
    const panostitchkit::GpuComputeBackend candidates[] = {
        panostitchkit::GpuComputeBackend::opengl_es,
        panostitchkit::GpuComputeBackend::cuda,
    };
    for (const auto candidate : candidates) {
        bool expected_available = false;
        for (const auto& info : available) {
            if (info.backend == candidate) expected_available = true;
        }
        panostitchkit::GpuComputeSession session;
        const panostitchkit::Status status = session.initialize(candidate);
        if (expected_available) {
            require(status.ok(),
                    "已枚举到的后端必须能被显式初始化: " + status.message);
            require(session.deviceInfo().backend == candidate,
                    "显式初始化后不应回退到其他后端");
        } else {
            require(!status.ok(), "不可用的后端不应初始化成功");
            require(status.code == panostitchkit::ErrorCode::unsupported,
                    "不可用的后端必须返回 unsupported");
            require(session.state() ==
                        panostitchkit::GpuComputeSessionState::
                            initialization_failed,
                    "初始化失败后会话应为 initialization_failed");
        }
    }
}

}  // namespace

int main() {
    testUninitializedContract();

    auto backends = panostitchkit::queryGpuComputeBackends();
    require(backends.ok(), "枚举 GPU 计算后端失败");
    testExplicitBackendSelection(backends.value());
    if (backends.value().empty()) {
        // 没有 GPU 栈的构建机上仍要跑完契约测试，再以 skip 退出。
        std::cout << "gpu_compute tests skipped: 当前环境没有可用 GPU 后端\n";
        return 77;
    }
    for (const auto& info : backends.value()) {
        std::cout << "backend: " << info.device_name << " | "
                  << info.api_version
                  << (info.software_rasterizer ? " | software" : " | hardware")
                  << " | max_texture=" << info.max_texture_size << '\n';
    }

    panostitchkit::GpuComputeSession session;
    const panostitchkit::Status initialized = session.initialize();
    require(initialized.ok(),
            "GPU 计算会话初始化失败: " + initialized.message);
    require(session.state() == panostitchkit::GpuComputeSessionState::ready,
            "初始化后会话应为 ready");

    testGlobalRotation(session);
    testSlotCacheCoherence(session);
    testCpstCylinder(session);
    testPanoRectRows(session);
    testMutableMaskCache(session);
    testMaskSnapshots(session);

    std::cout << "gpu_compute tests passed\n";
    return 0;
}
