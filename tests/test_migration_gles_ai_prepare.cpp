// AI 那四步的前两步在 GLES 上：与旧实现的产品级联逐位对照。
//
// 板子上这条链唯一还掉回 CPU 的就是 AI 那四步。前两步（降采样、motion 图）只是
// 同一个重采样 kernel 的几次调用，而那个 kernel 早就在平台层（`ai_resample.cpp`）
// 并且与旧实现的**单发**入口逐位对照过（`sdk.migration_gles_ai_resample`）。
// 这一条对照的是**级联**：旧实现 `aiPrepare` 那一整段（二分降采样 → 5×5 高斯 →
// motion）与新链上两个 stage 的派发。
//
// ## 为什么这不只是省一次回读
//
// host 那份降采样用 float 双线性加 half 舍入；GLES 这条用驱动的 `texture()`
// 采样（旧实现的产品级联每一次都传 `native=true`）。两者**不是同一个数值契约**，
// 所以模型的输入不同，流场、融合与成片跟着不同。这是一条对拍上的差异，不是
// 性能项——板子上与旧实现的残差（亮度 RMS 约 1.9%）里有它的份。
//
// ## 行序
//
// 级联中间那几张按旧实现的约定**倒置存**，下一次调用用 `sourceFlipped` 抵消；
// 自上而下只在最后一次写回时出现（stage 交出去的面在 GLES 域上自上而下，D-8）。
// 于是每一次采样的纹素下标都与旧实现一字不差，只有最后那次的写入行号不同——
// 纯粹的行置换。而"行序其实还是反的"会让这一条整段红，所以这里也直接守一条：
// 与**上下倒置的**参照比必须差得多得多。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/gpu_compute.hpp"
// aiPrepare 只在后端的内部接口上，不在公开的 GpuComputeSession 上。
#include "gpu_compute_backend.hpp"

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/kernels/ai_resample.hpp"
#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/platforms/gles/transfer.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/recipes/studio1211/gles_compute.hpp"

#include "gles_flip_parity.hpp"

namespace {

using namespace pano;
using pano::platforms::gles::GlesContext;
using pano::platforms::gles::GlesResourceAccess;
using pano::platforms::gles::GlesResourcePool;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::recipes::studio1211::Studio1211GlesCompute;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

ImageDescriptor seamDescriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    // **与产品那份 seam 描述符（`makeBgra8`）逐字相同。**
    //
    // `transfer` 不是装饰：GLES 池按它选内部格式——`sRgb` 会分到
    // `GL_SRGB8_ALPHA8`，而 sRGB 纹理的采样对 **RGB 应用 EOTF、对 alpha 不应用**。
    // 夹具最初错写成 sRgb，表现正是"每像素四个字节里差三个"（alpha 那一个对得上）
    // ——那个比例本身就是线索。产品声明的是 bt709，池因此分 `GL_RGBA8`。
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

ImageDescriptor rgba8Descriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

// 内容必须有高频细节：平滑图在任何重采样下都差不多，逐位相同会平凡成立。
std::vector<std::uint8_t> makeSeam(std::uint32_t width, std::uint32_t height,
                                   std::mt19937& rng, unsigned bias) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 4U);
    std::uniform_int_distribution<unsigned> noise(0, 255);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t at =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            const unsigned checker = ((x / 3U + y / 2U) % 2U) == 0U ? 226U : 24U;
            pixels[at + 0U] = static_cast<std::uint8_t>((checker + bias) % 256U);
            pixels[at + 1U] = static_cast<std::uint8_t>(noise(rng));
            pixels[at + 2U] = static_cast<std::uint8_t>((x * 7U + y * 11U) % 256U);
            // alpha 是有效性掩码。**不要全 255**：降采样会把它当权重读，全不透明
            // 的夹具让"alpha 接错通道"无法观测。
            pixels[at + 3U] = static_cast<std::uint8_t>(x % 97U == 0U ? 0U : 255U);
        }
    }
    return pixels;
}

Result<ImageSurface> uploadSeam(HostResourcePool& hostPool,
                                HostResourceAccess& hostAccess,
                                GlesResourcePool& glesPool,
                                GlesResourceAccess& glesAccess,
                                const ImageDescriptor& descriptor,
                                const std::vector<std::uint8_t>& pixels) {
    auto hostLease = hostPool.acquireImage(descriptor);
    if (!hostLease) return std::move(hostLease).error();
    {
        auto view = hostAccess.mapOutput(hostLease.value(), descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) * 4U;
        for (std::uint32_t y = 0; y < descriptor.height; ++y) {
            std::memcpy(plane.value().data + y * plane.value().rowStride,
                        pixels.data() + static_cast<std::size_t>(y) * rowBytes,
                        rowBytes);
        }
    }
    auto published = std::move(hostLease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    const ImageSurface hostSurface{descriptor, std::move(published).value()};

    auto deviceLease = glesPool.acquireImage(descriptor);
    if (!deviceLease) return std::move(deviceLease).error();
    if (Status ok = glesAccess.uploadFromHost(hostSurface, deviceLease.value(),
                                              descriptor);
        !ok) {
        return std::move(ok).error();
    }
    auto devicePublished = std::move(deviceLease).value().publish(Completion{});
    if (!devicePublished) return std::move(devicePublished).error();
    return ImageSurface{descriptor, std::move(devicePublished).value()};
}

// 把 GLES 域的一张面显式回读成紧密排列的字节。
Result<std::vector<std::uint8_t>> readBack(HostResourcePool& hostPool,
                                           HostResourceAccess& hostAccess,
                                           GlesResourceAccess& glesAccess,
                                           const ImageSurface& surface) {
    const ImageDescriptor& descriptor = surface.descriptor();
    auto landing = hostPool.acquireImage(descriptor);
    if (!landing) return std::move(landing).error();
    auto landed = glesAccess.copyToHost(surface, descriptor,
                                        std::move(landing).value());
    if (!landed) return std::move(landed).error();
    const ImageSurface onHost{descriptor, std::move(landed).value()};
    auto view = hostAccess.mapRead(onHost);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) * 4U;
    std::vector<std::uint8_t> bytes(rowBytes * descriptor.height);
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
        std::memcpy(bytes.data() + static_cast<std::size_t>(y) * rowBytes,
                    plane.value().data + y * plane.value().rowStride, rowBytes);
    }
    return bytes;
}

// **两边的通道序不同，而那是有意的。**
//
// 旧实现的 GPU 级联在上传时把 BGRA 换成 RGBA、在回读时换回去，所以它交回来的
// `Image` 是 **BGRA** 字节序。新架构里模型输入的描述符明写着 `rgba`
// （`isModelInput`），host 那条路也真的做了 BGRA→RGBA 转换——**模型看到的顺序
// 因此在两个 provider 上一致**，这正是描述符存在的理由。GLES 这条：seam 是 BGRA
// 描述符，`GlesResourceAccess` 上传时换 R/B（`needsRedBlueSwap`），于是纹理里是
// 真 RGB；输出面是 RGBA 描述符，回读不换。
//
// 所以对照时要把参照的 R 与 B 换过来。**不换的话差的正好是一半字节**——那个比例
// 本身就是"通道接反了"的指纹，第一次跑出来就是 49.99%。
std::vector<std::uint8_t> swapRedBlue(const panostitchkit::Image& image,
                                      std::uint32_t width,
                                      std::uint32_t height) {
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 4U;
    std::vector<std::uint8_t> bytes(rowBytes * height);
    for (std::uint32_t y = 0; y < height; ++y) {
        const std::uint8_t* source = image.pixels.data() + y * image.row_stride;
        std::uint8_t* target = bytes.data() + static_cast<std::size_t>(y) * rowBytes;
        for (std::uint32_t x = 0; x < width; ++x) {
            target[x * 4U + 0U] = source[x * 4U + 2U];
            target[x * 4U + 1U] = source[x * 4U + 1U];
            target[x * 4U + 2U] = source[x * 4U + 0U];
            target[x * 4U + 3U] = source[x * 4U + 3U];
        }
    }
    return bytes;
}

void compareAgainstLegacy(const char* label, const panostitchkit::Image& want,
                          const std::vector<std::uint8_t>& got,
                          std::uint32_t width, std::uint32_t height,
                          unsigned& guards) {
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 4U;
    if (want.width != width || want.height != height) {
        check(false, std::string{label} + "：旧实现的尺寸不符");
        return;
    }
    const std::vector<std::uint8_t> reference = swapRedBlue(want, width, height);
    const psk_test::FlipParity parity = psk_test::compareRowsBytes(
        reference.data(), rowBytes, got.data(), rowBytes, height, rowBytes);
    psk_test::printParity(label, parity);
    check(parity.identical(),
          std::string{label} + "：与旧实现逐字节相同（R/B 换序之后）");
    // 通道守卫：**不换 R/B 时必须差得多**。否则"换了序才相同"可以由夹具里
    // R 与 B 恰好相等平凡满足。
    const psk_test::FlipParity unswapped = psk_test::compareRowsBytes(
        want.pixels.data(), want.row_stride, got.data(), rowBytes, height,
        rowBytes);
    check(unswapped.fraction() > 0.1,
          std::string{label} + "：不换 R/B 时差得多（通道守卫）");

    // 行序守卫：与上下倒置的参照比必须差得多得多。
    const std::vector<std::uint8_t> inverted = psk_test::invertRowsBytes(
        reference.data(), rowBytes, height, rowBytes);
    const psk_test::FlipParity symmetry = psk_test::compareRowsBytes(
        reference.data(), rowBytes, inverted.data(), rowBytes, height, rowBytes);
    if (symmetry.fraction() <= 0.05) {
        std::printf("      %s：参照上下对称，这一格不含行序信息，守卫跳过\n",
                    label);
        return;
    }
    const psk_test::FlipParity against = psk_test::compareRowsBytes(
        inverted.data(), rowBytes, got.data(), rowBytes, height, rowBytes);
    check(against.fraction() > 0.05,
          std::string{label} + "：与上下倒置的参照差得多得多（行序守卫）");
    ++guards;
}

}  // namespace

int main() {
    namespace recipe = pano::recipes::studio1211;
    std::printf("AI 降采样与 motion 图在 GLES 上\n");

    auto backend = panostitchkit::internal::createGlesComputeBackend();
    if (!backend) {
        std::printf("这台机器上没有可用的 GLES 后端：%s\n",
                    backend.status().message.c_str());
        return 77;
    }
    panostitchkit::internal::GpuComputeBackendImpl& legacy = *backend.value();

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("新 provider 无法建立 GLES 上下文：%s\n",
                    std::move(ready).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceInfo().renderer.c_str());

    auto glesPool = GlesResourcePool::create(context.api());
    check(glesPool.hasValue(), "建 GLES 资源池");
    if (!glesPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess glesAccess{glesPool.value(), hostAccess};
    Studio1211GlesCompute gles{context, glesPool.value()};
    // 对照那两段自己的缓存：与适配层内部那一份分开，免得两条路撞同一批槽位。
    pano::platforms::gles::GlesResourceCache cache(context.api());

    std::mt19937 rng(0x41495052u);  // "AIPR"

    struct Case {
        const char* name;
        std::uint32_t seamWidth, seamHeight;
        std::uint32_t motionWidth, motionHeight;
    };
    const Case cases[] = {
        // 产品形状：seam 7680×768 → 级联两级（3840×384、1920×192）→ 模型
        // 960×96 → motion 480×48。每一级都是整数倍缩放。
        {"产品形状 7680x768", 7680, 768, 480, 48},
        // 不触发级联的那一支：`h > 96*4` 为假，高斯直接从 seam 采。
        {"不级联 3840x384", 3840, 384, 480, 48},
    };

    unsigned compared = 0;
    unsigned guards = 0;
    for (const Case& item : cases) {
        const ImageDescriptor seam = seamDescriptor(item.seamWidth,
                                                   item.seamHeight);
        const std::vector<std::uint8_t> upperBytes =
            makeSeam(item.seamWidth, item.seamHeight, rng, 0U);
        const std::vector<std::uint8_t> lowerBytes =
            makeSeam(item.seamWidth, item.seamHeight, rng, 37U);

        const panostitchkit::ConstImageView upperView{
            upperBytes.data(), item.seamWidth, item.seamHeight,
            static_cast<std::size_t>(item.seamWidth) * 4U,
            panostitchkit::PixelFormat::bgra8};
        const panostitchkit::ConstImageView lowerView{
            lowerBytes.data(), item.seamWidth, item.seamHeight,
            static_cast<std::size_t>(item.seamWidth) * 4U,
            panostitchkit::PixelFormat::bgra8};
        auto expected = legacy.aiPrepare(upperView, lowerView, item.motionWidth,
                                         item.motionHeight);
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
                             expected.status().message);
            continue;
        }

        // **旧实现有它自己的 GL 上下文。** 它的每个入口都先 `makeCurrent()`，
        // 所以上面那一行之后当前上下文是**旧实现那个**；而 `GlesResourcePool` 只
        // 持有 `GlApi`，`glGenTextures` / `glTexStorage2D` 会落在当时当前的那个
        // 上下文里。不切回来的话池分出来的纹理名在我们这个上下文里不存在，
        // `glBindImageTexture` 报 GL_INVALID_VALUE——而那句话指向的是绑定，不是
        // 上下文。产品里只有一个 GL 上下文，这是**对照用例特有的**约束。
        if (Status ok = context.makeCurrent(); !ok) {
            check(false, std::string(item.name) + "：切回新 provider 的上下文");
            continue;
        }

        auto upper = uploadSeam(*hostPool, *hostAccess, *glesPool.value(),
                                glesAccess, seam, upperBytes);
        auto lower = uploadSeam(*hostPool, *hostAccess, *glesPool.value(),
                                glesAccess, seam, lowerBytes);
        check(upper.hasValue() && lower.hasValue(),
              std::string(item.name) + "：两张 seam 上传到 GLES");
        if (!upper || !lower) continue;

        // ---- ai.prepare ----
        const ImageDescriptor model =
            rgba8Descriptor(recipe::kAiFlowInputWidth, recipe::kAiFlowInputHeight);
        ComputeRequest prepare;
        prepare.kernel = recipe::kAiPrepareKernel;
        prepare.imageInputCount = 2;
        prepare.bufferInputCount = 0;
        prepare.outputCount = 2;
        prepare.parameterBytes = sizeof(recipe::AiPrepareKernelParameters);
        prepare.output = model;
        check(gles.supports(prepare),
              std::string(item.name) + "：GLES 认这次降采样请求");
        const recipe::AiPrepareKernelParameters prepareParams{};
        const auto prepareBytes = std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(&prepareParams),
            sizeof(prepareParams)};
        std::vector<WritableLease> modelTargets;
        for (unsigned eye = 0; eye < 2U; ++eye) {
            auto target = glesPool.value()->acquireImage(model);
            if (target) modelTargets.push_back(std::move(target).value());
        }
        check(modelTargets.size() == 2U,
              std::string(item.name) + "：申请两张模型输入纹理");
        if (modelTargets.size() != 2U) continue;
        const std::vector<ImageSurface> seams{upper.value(), lower.value()};
        auto prepared = gles.submit(prepare, seams, {}, prepareBytes,
                                    std::span<WritableLease>{modelTargets});
        if (!prepared) {
            check(false, std::string(item.name) + "：降采样派发失败 " +
                             std::move(prepared).error().message());
            continue;
        }
        std::vector<ImageSurface> modelSurfaces;
        for (ResourceLease& lease : prepared.value()) {
            modelSurfaces.emplace_back(model, std::move(lease));
        }
        check(modelSurfaces.size() == 2U,
              std::string(item.name) + "：拿回两张模型输入");
        if (modelSurfaces.size() != 2U) continue;
        for (unsigned eye = 0; eye < 2U; ++eye) {
            auto bytes = readBack(*hostPool, *hostAccess, glesAccess,
                                  modelSurfaces[eye]);
            if (!bytes) {
                check(false, std::string(item.name) + "：模型输入回读失败");
                continue;
            }
            compareAgainstLegacy(
                (std::string(item.name) + "：model[" + std::to_string(eye) + "]")
                    .c_str(),
                expected.value().model[eye], bytes.value(),
                recipe::kAiFlowInputWidth, recipe::kAiFlowInputHeight, guards);
        }

        // ---- 二、kernel 层把同一条级联单独走一遍 ----
        //
        // 便利入口每一步都"上传 → 重采样 → 读回"，中间量落到主机字节上。**那与
        // 在 GPU 上串起来数值相同**（每一级的输出本来就是 8 位，读回是精确的），
        // 所以这条能把"kernel 与旧实现不同"和"适配层接错"分开——两者的修法完全
        // 不同，而只看最终结果分不出来。
        {
            std::vector<std::uint8_t> stage = upperBytes;
            std::uint32_t w = item.seamWidth;
            std::uint32_t h = item.seamHeight;
            bool ok = true;
            if (h > recipe::kAiFlowInputHeight * 4U) {
                do {
                    w /= 2U;
                    h /= 2U;
                    pano::platforms::gles::kernels::ResampleOptions options;
                    options.filter =
                        pano::platforms::gles::kernels::ResampleFilter::linearHalf;
                    options.sampling =
                        pano::platforms::gles::kernels::ResampleSampling::native;
                    std::vector<std::uint8_t> next(
                        static_cast<std::size_t>(w) * h * 4U);
                    if (Status status = pano::platforms::gles::kernels::aiResample(
                            context, cache, stage, w * 2U, h * 2U,
                            static_cast<std::size_t>(w) * 2U * 4U, w, h, options,
                            next, static_cast<std::size_t>(w) * 4U);
                        !status) {
                        check(false, std::string(item.name) +
                                         "：kernel 级级联失败 " +
                                         std::move(status).error().message());
                        ok = false;
                        break;
                    }
                    stage = std::move(next);
                } while (h >= recipe::kAiFlowInputHeight * 4U);
            }
            if (ok) {
                pano::platforms::gles::kernels::ResampleOptions options;
                options.filter = pano::platforms::gles::kernels::ResampleFilter::
                    gaussianSigma15;
                options.sampling =
                    pano::platforms::gles::kernels::ResampleSampling::native;
                const std::size_t modelRow =
                    static_cast<std::size_t>(recipe::kAiFlowInputWidth) * 4U;
                std::vector<std::uint8_t> model(
                    modelRow * recipe::kAiFlowInputHeight);
                if (Status status = pano::platforms::gles::kernels::aiResample(
                        context, cache, stage, w, h,
                        static_cast<std::size_t>(w) * 4U,
                        recipe::kAiFlowInputWidth, recipe::kAiFlowInputHeight,
                        options, model, modelRow);
                    !status) {
                    check(false, std::string(item.name) + "：kernel 级高斯失败 " +
                                     std::move(status).error().message());
                } else {
                    const psk_test::FlipParity parity = psk_test::compareRowsBytes(
                        expected.value().model[0].pixels.data(),
                        expected.value().model[0].row_stride, model.data(),
                        modelRow, recipe::kAiFlowInputHeight, modelRow);
                    psk_test::printParity(
                        (std::string(item.name) + "：kernel 级级联").c_str(),
                        parity);
                    check(parity.identical(),
                          std::string(item.name) +
                              "：kernel 级把同一条级联走一遍也逐字节相同");
                }
            }
        }

        // ---- 一、上传到 GLES 再读回来，必须逐字节相同 ----
        //
        // **这一条是为一个真缺陷立的。** 板子上 `uploadFromHost` 与 `copyToHost`
        // 原来都是逐行调 `glTexSubImage2D` / `glReadPixels`（"源的行跨度可能带
        // padding"），而那条路在**宽面**上是错的：7680×768 的面上传再读回，从
        // x≈2059 起出现越来越密的像素重复，每行同一列开始，44%–49% 的字节不同；
        // 3840×384 的面两种写法都对。产品的 seam 正是 7680×768，而板子上 AI 那
        // 四步在主机上——**模型每帧看到的那张图一直是错的**，而它不报错，只让
        // 成片上接缝一带多一点噪声。改成一次传/读整幅之后逐字节相同。
        {
            auto roundTrip = readBack(*hostPool, *hostAccess, glesAccess,
                                      upper.value());
            check(roundTrip.hasValue(),
                  std::string(item.name) + "：seam 回读成功");
            if (roundTrip) {
                const std::size_t rowBytes =
                    static_cast<std::size_t>(item.seamWidth) * 4U;
                const psk_test::FlipParity parity = psk_test::compareRowsBytes(
                    upperBytes.data(), rowBytes, roundTrip.value().data(),
                    rowBytes, item.seamHeight, rowBytes);
                psk_test::printParity(
                    (std::string(item.name) + "：seam 上传再读回").c_str(), parity);
                check(parity.identical(),
                      std::string(item.name) + "：seam 上传再读回逐字节相同");
            }
        }

        // ---- 三、在 GPU 上串起来（中间量不落回主机） ----
        //
        // 与上一条只差"中间量落不落回主机"。两者都要对——**只对一条的时候，错的
        // 那一条指向的地方完全不同**：一条错说明算法或约定错，另一条错说明 GPU
        // 驻留的链接错。上面那个宽面缺陷第一次显形就是"经主机的链对、GPU 驻留的
        // 链不对"。
        {
            auto seamTexture =
                glesPool.value()->textureFor(upper.value().lease().descriptor());
            if (seamTexture) {
                pano::platforms::gles::GlUint texture = seamTexture.value();
                std::size_t w = item.seamWidth;
                std::size_t h = item.seamHeight;
                bool ok = true;
                if (h > recipe::kAiFlowInputHeight * 4U) {
                    unsigned level = 0;
                    do {
                        w /= 2U;
                        h /= 2U;
                        pano::platforms::gles::kernels::ResampleOptions options;
                        options.filter = pano::platforms::gles::kernels::
                            ResampleFilter::linearHalf;
                        options.sampling = pano::platforms::gles::kernels::
                            ResampleSampling::native;
                        auto next = pano::platforms::gles::kernels::encodeAiResample(
                            context, cache, texture, w, h, options,
                            "diag.gpu.cascade." + std::to_string(level++));
                        if (!next) {
                            check(false, std::string(item.name) +
                                             "：GPU 串联的级联失败");
                            ok = false;
                            break;
                        }
                        texture = next.value();
                        options.sourceFlipped = true;
                    } while (h >= recipe::kAiFlowInputHeight * 4U);
                }
                if (ok) {
                    pano::platforms::gles::kernels::ResampleOptions options;
                    options.filter = pano::platforms::gles::kernels::
                        ResampleFilter::gaussianSigma15;
                    options.sampling = pano::platforms::gles::kernels::
                        ResampleSampling::native;
                    auto modelTexture =
                        pano::platforms::gles::kernels::encodeAiResample(
                            context, cache, texture, recipe::kAiFlowInputWidth,
                            recipe::kAiFlowInputHeight, options,
                            "diag.gpu.model");
                    auto framebuffer = cache.framebuffer("diag.gpu.readback");
                    if (modelTexture && framebuffer) {
                        const std::size_t modelRow =
                            static_cast<std::size_t>(recipe::kAiFlowInputWidth) * 4U;
                        std::vector<std::uint8_t> bytes(
                            modelRow * recipe::kAiFlowInputHeight);
                        if (Status status =
                                pano::platforms::gles::readBackBgra8(
                                    context.api(), framebuffer.value(),
                                    modelTexture.value(),
                                    recipe::kAiFlowInputWidth,
                                    recipe::kAiFlowInputHeight, true, bytes,
                                    modelRow);
                            !status) {
                            check(false, std::string(item.name) +
                                             "：GPU 串联的回读失败");
                        } else {
                            const psk_test::FlipParity parity =
                                psk_test::compareRowsBytes(
                                    expected.value().model[0].pixels.data(),
                                    expected.value().model[0].row_stride,
                                    bytes.data(), modelRow,
                                    recipe::kAiFlowInputHeight, modelRow);
                            psk_test::printParity(
                                (std::string(item.name) + "：GPU 串联").c_str(),
                                parity);
                            check(parity.identical(),
                                  std::string(item.name) +
                                      "：GPU 驻留地串起来也逐字节相同");
                        }
                    }
                }
            }
        }

        // ---- ai.motion ----
        const ImageDescriptor motion =
            rgba8Descriptor(item.motionWidth, item.motionHeight);
        ComputeRequest motionRequest;
        motionRequest.kernel = recipe::kAiMotionKernel;
        motionRequest.imageInputCount = 2;
        motionRequest.bufferInputCount = 0;
        motionRequest.outputCount = 2;
        motionRequest.parameterBytes = 0;
        motionRequest.output = motion;
        check(gles.supports(motionRequest),
              std::string(item.name) + "：GLES 认这次 motion 请求");
        std::vector<WritableLease> motionTargets;
        for (unsigned eye = 0; eye < 2U; ++eye) {
            auto target = glesPool.value()->acquireImage(motion);
            if (target) motionTargets.push_back(std::move(target).value());
        }
        check(motionTargets.size() == 2U,
              std::string(item.name) + "：申请两张 motion 纹理");
        if (motionTargets.size() != 2U) continue;
        auto motions = gles.submit(motionRequest, modelSurfaces, {}, {},
                                   std::span<WritableLease>{motionTargets});
        if (!motions) {
            check(false, std::string(item.name) + "：motion 派发失败 " +
                             std::move(motions).error().message());
            continue;
        }
        for (unsigned eye = 0; eye < 2U && eye < motions.value().size(); ++eye) {
            const ImageSurface surface{motion, std::move(motions.value()[eye])};
            auto bytes = readBack(*hostPool, *hostAccess, glesAccess, surface);
            if (!bytes) {
                check(false, std::string(item.name) + "：motion 回读失败");
                continue;
            }
            compareAgainstLegacy(
                (std::string(item.name) + "：motion[" + std::to_string(eye) + "]")
                    .c_str(),
                expected.value().motion[eye], bytes.value(), item.motionWidth,
                item.motionHeight, guards);
        }
        ++compared;
    }

    check(compared == sizeof(cases) / sizeof(cases[0]),
          "两组几何都比过了（级联与不级联各一支）");
    std::printf("  行序守卫真的跑过 %u 格\n", guards);
    check(guards >= 4U, "行序守卫至少在四格上真的跑过");

    // ---- 拒绝路径 ----
    {
        ComputeRequest prepare;
        prepare.kernel = recipe::kAiPrepareKernel;
        prepare.imageInputCount = 2;
        prepare.bufferInputCount = 0;
        prepare.outputCount = 2;
        prepare.parameterBytes = sizeof(recipe::AiPrepareKernelParameters);
        prepare.output =
            rgba8Descriptor(recipe::kAiFlowInputWidth, recipe::kAiFlowInputHeight);
        ComputeRequest wrongOutput = prepare;
        wrongOutput.output = rgba8Descriptor(640, 64);
        check(!gles.supports(wrongOutput), "模型尺寸不对的降采样请求被拒绝");
        // **`ai_compose` 不在这里，而那是有意的。**
        ComputeRequest compose = prepare;
        compose.kernel = recipe::kAiComposeKernel;
        compose.imageInputCount = 6;
        compose.outputCount = 1;
        compose.parameterBytes = sizeof(recipe::AiComposeKernelParameters);
        compose.output = seamDescriptor(960, 96);
        check(!gles.supports(compose),
              "ai_compose 如实拒绝（GLES 侧还没有那一步的实现）");
    }

    std::printf("\n%s\n", failures == 0 ? "全部一致" : "有不一致");
    return failures == 0 ? 0 : 1;
}
