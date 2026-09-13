// AI 那两步在 **GLES 域**与**主机域**上算出来的差多少。
//
// ## 为什么这条用例存在
//
// 旧实现退场之前，GLES 的这两个 kernel 有一条对照：与旧实现的 GPU 级联**逐位相同**
// （`sdk.migration_gles_ai_prepare`）。那条对照随预言器一起退场了，于是板子上这两步
// 的数值**没有任何跨域的关系被钉着**——`recipe.studio1211.gles_compute` 验的是契约
// （形状、拒绝、派发），不验"它与主机那条算出来的东西还是那个关系"。
//
// ## 两侧不是同一个数值契约，而实测的差**全部是一个最低位**
//
// 主机那份降采样是 float 双线性加 half 舍入；GLES 这条用驱动的 `texture()` 采样
// （产品级联每一次都传 `native=true`）。两条算术不同，所以不能要求逐位相同。但第一次
// 量下来它们比预期近得多——板子实测（合成夹具，棋盘加噪声）：
//
//   | | 模型输入 960×96 | motion 480×48 |
//   | 产品形状 7680×768 | 0.0005% / 0.0003% | 0% / 0.0011% |
//   | 不级联 3840×384 | 0.0003% / 0% | 1.0428%（两眼相同） |
//
// **每一处都正好差一步**（unorm8 差 1）。所以断言用强形式而不是一个含糊的容差：
// "正好一步 + 比例在门槛内"。门槛按实测定并留一个量级的余量，它一变就是一次需要
// 解释的变化。
//
// 顺带更正一条此前的说法：那条逐位对照的用例抬头写着这两条路"数值契约不同，所以模型
// 的输入不同，流场、融合与成片跟着不同"——**方向对，量级夸大了**。板子上与旧实现的
// 残差主要来自补偿统计的那次模糊（MPS 对 GLSL 5×5，40% 的字节、最大步数 94），
// 不是这一步。
//
// 三条断言（`gles_flip_parity.hpp` 的抬头解释了为什么是这三条）：
//
//   * 两侧都不是平的（非空断言）：全黑的两张也"差得很少"。
//   * 不同的样本比例在门槛之内，而且**没有一处差得离谱**——真正的缺陷（行错位、
//     UV 接反、通道接反）会差在几乎所有样本上。
//   * **把参照上下倒置再比必须差得多得多**（行序守卫），且只在参照本身不上下对称
//     时才要求——理由见那个头。
//
// 没有 GLES 的机器上返回 77（ctest 记为 Skipped）。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_access.hpp"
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
namespace recipe = pano::recipes::studio1211;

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
    // **与产品那份 seam 描述符（`makeBgra8`）逐字相同。** `transfer` 不是装饰：
    // GLES 池按它选内部格式，`sRgb` 会分到 `GL_SRGB8_ALPHA8`，而 sRGB 纹理的采样
    // 对 RGB 应用 EOTF、对 alpha 不应用——那会让每像素四个字节里差三个。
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

// 内容必须有高频细节：平滑图在任何重采样下都差不多，"差得少"会平凡成立。
std::vector<std::uint8_t> makeSeam(std::uint32_t width, std::uint32_t height,
                                   std::mt19937& rng, unsigned bias) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 4U);
    std::uniform_int_distribution<unsigned> noise(0, 255);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t at = (static_cast<std::size_t>(y) * width + x) * 4U;
            const unsigned checker = ((x / 3U + y / 2U) % 2U) == 0U ? 226U : 24U;
            pixels[at + 0U] = static_cast<std::uint8_t>((checker + bias) % 256U);
            pixels[at + 1U] = static_cast<std::uint8_t>(noise(rng));
            pixels[at + 2U] = static_cast<std::uint8_t>((x * 7U + y * 11U) % 256U);
            // alpha 是有效性掩码。**不要全 255**：降采样把它当权重读，全不透明的
            // 夹具让"alpha 接错通道"无法观测。
            pixels[at + 3U] = static_cast<std::uint8_t>(x % 97U == 0U ? 0U : 255U);
        }
    }
    return pixels;
}

Result<ImageSurface> uploadHost(HostResourcePool& pool, HostResourceAccess& access,
                                const ImageDescriptor& descriptor,
                                const std::vector<std::uint8_t>& pixels) {
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), descriptor);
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
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<ImageSurface> uploadGles(const ImageSurface& onHost, GlesResourcePool& pool,
                                GlesResourceAccess& access) {
    const ImageDescriptor& descriptor = onHost.descriptor();
    auto lease = pool.acquireImage(descriptor);
    if (!lease) return std::move(lease).error();
    if (Status ok = access.uploadFromHost(onHost, lease.value(), descriptor); !ok) {
        return std::move(ok).error();
    }
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

// 把任一域上的一张面读成紧密排列的字节。
Result<std::vector<std::uint8_t>> readTight(HostResourcePool& hostPool,
                                            HostResourceAccess& hostAccess,
                                            ResourceAccess& access,
                                            const ImageSurface& surface) {
    const ImageDescriptor& descriptor = surface.descriptor();
    ImageSurface onHost = surface;
    if (surface.domain() != domains::host) {
        auto landing = hostPool.acquireImage(descriptor);
        if (!landing) return std::move(landing).error();
        auto landed = access.copyToHost(surface, descriptor,
                                        std::move(landing).value());
        if (!landed) return std::move(landed).error();
        onHost = ImageSurface{descriptor, std::move(landed).value()};
    }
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

bool flat(const std::vector<std::uint8_t>& bytes) {
    for (std::size_t at = 1; at < bytes.size(); ++at) {
        if (bytes[at] != bytes[0]) return false;
    }
    return true;
}

// 一格对照：两侧都不平、差在门槛内、没有一处差得离谱、行序守卫。
void compare(const char* label, const std::vector<std::uint8_t>& host,
             const std::vector<std::uint8_t>& gles, std::uint32_t width,
             std::uint32_t height, double maxFraction, unsigned& guards) {
    const std::size_t rowBytes = static_cast<std::size_t>(width) * 4U;
    check(!flat(host) && !flat(gles),
          std::string{label} + "：两侧都不是平的（非空断言）");
    const psk_test::FlipParity parity = psk_test::compareRowsBytes(
        host.data(), rowBytes, gles.data(), rowBytes, height, rowBytes);
    psk_test::printParity(label, parity);
    // **"正好差一步"是承重的那条**，比例只是次要的。第一次量下来两侧的差全部是
    // 一个最低位（见抬头那张表），所以这里断言的是那个强形式：真正的缺陷（行错位、
    // UV 接反、通道接反）会差得远不止一步，而且会差在几乎所有样本上。
    check(parity.withinRoundingNoise(maxFraction),
          std::string{label} + "：每一处都正好差一步，且比例在门槛内");

    const std::vector<std::uint8_t> inverted =
        psk_test::invertRowsBytes(host.data(), rowBytes, height, rowBytes);
    const psk_test::FlipParity symmetry = psk_test::compareRowsBytes(
        host.data(), rowBytes, inverted.data(), rowBytes, height, rowBytes);
    if (symmetry.fraction() <= 0.05) {
        std::printf("      %s：参照上下对称，这一格不含行序信息，守卫跳过\n", label);
        return;
    }
    const psk_test::FlipParity against = psk_test::compareRowsBytes(
        inverted.data(), rowBytes, gles.data(), rowBytes, height, rowBytes);
    check(against.fraction() > parity.fraction() * 4.0 + 0.05,
          std::string{label} + "：与上下倒置的参照差得多得多（行序守卫）");
    ++guards;
}

}  // namespace

int main() {
    std::printf("AI 降采样与 motion 图：GLES 域对主机域\n");

    GlesContext context;
    if (Status ready = context.initialize(); !ready) {
        std::printf("这台机器上没有可用的 GLES：%s\n",
                    std::move(ready).error().message().c_str());
        return 77;
    }
    std::printf("设备：%s\n", context.deviceInfo().renderer.c_str());

    auto glesPool = GlesResourcePool::create(context.api());
    check(glesPool.hasValue(), "建 GLES 资源池");
    if (!glesPool) return 1;
    auto hostPool = HostResourcePool::create();
    auto hostAccess = std::make_shared<HostResourceAccess>(hostPool);
    GlesResourceAccess glesAccess{glesPool.value(), hostAccess};
    recipe::Studio1211GlesCompute gles{context, glesPool.value()};
    recipe::Studio1211AiCompute host{hostAccess, domains::host};

    std::mt19937 rng(0x47484F53u);  // "GHOS"

    struct Case {
        const char* name;
        std::uint32_t seamWidth, seamHeight;
        std::uint32_t motionWidth, motionHeight;
        // 门槛按**板子实测**定，各留一个量级的余量；见抬头。
        double prepareFraction, motionFraction;
    };
    const Case cases[] = {
        // 产品形状：seam 7680×768 → 级联两级 → 模型 960×96 → motion 480×48。
        // 实测 model 0.0005%/0.0003%、motion 0%/0.0011%。
        {"产品形状 7680x768", 7680, 768, 480, 48, 0.001, 0.001},
        // 不触发级联的那一支：高斯直接从 seam 采。
        // 实测 model 0.0003%/0%、motion 1.0428%（两眼相同）。
        {"不级联 3840x384", 3840, 384, 480, 48, 0.001, 0.02},
    };

    unsigned guards = 0;
    for (const Case& item : cases) {
        const ImageDescriptor seam = seamDescriptor(item.seamWidth, item.seamHeight);
        const std::vector<std::uint8_t> upperBytes =
            makeSeam(item.seamWidth, item.seamHeight, rng, 0U);
        const std::vector<std::uint8_t> lowerBytes =
            makeSeam(item.seamWidth, item.seamHeight, rng, 37U);
        auto upperHost = uploadHost(*hostPool, *hostAccess, seam, upperBytes);
        auto lowerHost = uploadHost(*hostPool, *hostAccess, seam, lowerBytes);
        if (!upperHost || !lowerHost) {
            check(false, std::string(item.name) + "：两张 seam 进主机域");
            continue;
        }
        auto upperGles = uploadGles(upperHost.value(), *glesPool.value(), glesAccess);
        auto lowerGles = uploadGles(lowerHost.value(), *glesPool.value(), glesAccess);
        if (!upperGles || !lowerGles) {
            check(false, std::string(item.name) + "：两张 seam 进 GLES 域");
            continue;
        }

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
        check(gles.supports(prepare) && host.supports(prepare),
              std::string(item.name) + "：两侧都认这次降采样请求");
        const recipe::AiPrepareKernelParameters prepareParams{};
        const auto prepareBytes = std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(&prepareParams), sizeof(prepareParams)};

        std::vector<std::vector<std::uint8_t>> hostModels, glesModels;
        {
            std::vector<WritableLease> targets;
            for (unsigned eye = 0; eye < 2U; ++eye) {
                auto target = hostPool->acquireImage(model);
                if (target) targets.push_back(std::move(target).value());
            }
            const std::vector<ImageSurface> seams{upperHost.value(), lowerHost.value()};
            auto produced = host.submit(prepare, seams, {}, prepareBytes,
                                        std::span<WritableLease>{targets});
            if (!produced) {
                check(false, std::string(item.name) + "：主机域降采样失败 " +
                                 std::move(produced).error().message());
                continue;
            }
            for (ResourceLease& lease : produced.value()) {
                const ImageSurface surface{model, std::move(lease)};
                auto bytes = readTight(*hostPool, *hostAccess, *hostAccess, surface);
                if (bytes) hostModels.push_back(std::move(bytes).value());
            }
        }
        {
            std::vector<WritableLease> targets;
            for (unsigned eye = 0; eye < 2U; ++eye) {
                auto target = glesPool.value()->acquireImage(model);
                if (target) targets.push_back(std::move(target).value());
            }
            const std::vector<ImageSurface> seams{upperGles.value(), lowerGles.value()};
            auto produced = gles.submit(prepare, seams, {}, prepareBytes,
                                        std::span<WritableLease>{targets});
            if (!produced) {
                check(false, std::string(item.name) + "：GLES 降采样失败 " +
                                 std::move(produced).error().message());
                continue;
            }
            for (ResourceLease& lease : produced.value()) {
                const ImageSurface surface{model, std::move(lease)};
                auto bytes = readTight(*hostPool, *hostAccess, glesAccess, surface);
                if (bytes) glesModels.push_back(std::move(bytes).value());
            }
        }
        check(hostModels.size() == 2U && glesModels.size() == 2U,
              std::string(item.name) + "：两侧各拿回两张模型输入");
        if (hostModels.size() != 2U || glesModels.size() != 2U) continue;
        for (unsigned eye = 0; eye < 2U; ++eye) {
            compare((std::string(item.name) + "：model[" + std::to_string(eye) + "]")
                        .c_str(),
                    hostModels[eye], glesModels[eye], recipe::kAiFlowInputWidth,
                    recipe::kAiFlowInputHeight, item.prepareFraction, guards);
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
        check(gles.supports(motionRequest) && host.supports(motionRequest),
              std::string(item.name) + "：两侧都认这次 motion 请求");
        // motion 接的是降采样的输出，所以两侧各喂自己那两张——**不要交叉喂**：
        // 那会把两步的差混成一步的，而这条用例要分开量。
        std::vector<std::vector<std::uint8_t>> hostMotion, glesMotion;
        for (int side = 0; side < 2; ++side) {
            const bool onGles = side == 1;
            std::vector<ImageSurface> inputs;
            std::vector<WritableLease> targets;
            bool ok = true;
            for (unsigned eye = 0; eye < 2U; ++eye) {
                const std::vector<std::uint8_t>& source =
                    onGles ? glesModels[eye] : hostModels[eye];
                auto uploaded = uploadHost(*hostPool, *hostAccess, model, source);
                if (!uploaded) { ok = false; break; }
                if (onGles) {
                    auto device = uploadGles(uploaded.value(), *glesPool.value(),
                                             glesAccess);
                    if (!device) { ok = false; break; }
                    inputs.push_back(device.value());
                } else {
                    inputs.push_back(uploaded.value());
                }
                auto target = onGles ? glesPool.value()->acquireImage(motion)
                                     : hostPool->acquireImage(motion);
                if (!target) { ok = false; break; }
                targets.push_back(std::move(target).value());
            }
            if (!ok || inputs.size() != 2U || targets.size() != 2U) {
                check(false, std::string(item.name) + "：motion 的输入没备齐");
                break;
            }
            ComputeProviding& provider = onGles
                ? static_cast<ComputeProviding&>(gles)
                : static_cast<ComputeProviding&>(host);
            auto produced = provider.submit(motionRequest, inputs, {}, {},
                                            std::span<WritableLease>{targets});
            if (!produced) {
                check(false, std::string(item.name) + "：motion 派发失败 " +
                                 std::move(produced).error().message());
                break;
            }
            for (ResourceLease& lease : produced.value()) {
                const ImageSurface surface{motion, std::move(lease)};
                auto bytes = readTight(*hostPool, *hostAccess,
                                       onGles ? static_cast<ResourceAccess&>(glesAccess)
                                              : static_cast<ResourceAccess&>(*hostAccess),
                                       surface);
                if (!bytes) continue;
                (onGles ? glesMotion : hostMotion).push_back(std::move(bytes).value());
            }
        }
        if (hostMotion.size() == 2U && glesMotion.size() == 2U) {
            for (unsigned eye = 0; eye < 2U; ++eye) {
                compare((std::string(item.name) + "：motion[" + std::to_string(eye) +
                         "]").c_str(),
                        hostMotion[eye], glesMotion[eye], item.motionWidth,
                        item.motionHeight, item.motionFraction, guards);
            }
        } else {
            check(false, std::string(item.name) + "：两侧各拿回两张 motion");
        }
    }

    // **守卫真的跑过多少格要统计。** 全被跳过的话"行序守卫"本身就是个空洞。
    std::printf("行序守卫生效的格数：%u\n", guards);
    check(guards >= 2U, "至少两格的参照不上下对称，行序守卫真的跑过");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
