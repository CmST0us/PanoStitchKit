// HighPrecision 的 warp 与 blend 跑一遍真模型，并把结果钉住。
//
// ## 为什么它存在
//
// 旧实现退场时带走了这条路上**唯一的数值用例**（那条对照的预言器是旧实现的
// `DjiHighPrecisionPipeline`）。而 `pano-export --high-precision` 现在是产品入口，
// 于是这条链的数值一时间没有任何东西钉着——`recipe.highprecision.compute` 与
// `.tensor` 验的是预处理与打包，不碰模型。
//
// ## 预言器是什么
//
// **正确性由别处建立**：`scripts/models/mil_numpy.py` 那份 NumPy 参照逐算子复现了
// 同一批权重（384×3840 那一套几何，对着系统的 Core ML 量到 warp 最大差 2.0–5.3e-6、
// blend 1.0e-7），过程中还纠正了两条被读错的语义（resample 的填充是 border /
// reflection 而不是零填充；最近邻按声明尺寸算而不按给的 scale）。
//
// 这条用例是**回归守卫**：它钉住"今天这条链在这份确定性输入上算出来的东西"。统计量
// 而不是整幅字节——整幅是 4.4 M 个像素，而 Core ML 在不同机器/系统上有 fp16 的最后
// 一位自由度。所以门槛按量级给（均值与峰值 1e-2，采样点 3/255），够抓住"接错一路眼"
// "遮罩没参与""blend 反了"这一类真错，又不会因为换一台 Mac 就红。
//
// 非 Apple 机器与缺模型包的机器上返回 77（ctest 记为 Skipped）。

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/highprecision/inference.hpp"

namespace {

using namespace pano;
using namespace pano::recipes::highprecision;
using pano::platforms::host::HostResourceAccess;
using pano::platforms::host::HostResourcePool;
using pano::platforms::host::ImageBuffer;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 最小的那一套 PostProcesser 包。三套几何都是模型包本身，不能缩放。
constexpr std::uint32_t kWidth = 3840;
constexpr std::uint32_t kHeight = 384;

ImageDescriptor chainDescriptor() {
    ImageDescriptor descriptor;
    descriptor.width = kWidth;
    descriptor.height = kHeight;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, kWidth, kHeight};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

// 非周期纹理，整体横移。**带一片无效区**：遮罩就是从 alpha 算出来的，处处有效时
// 那一路恒等，它的变异全是惰性的。与退场前那条用例同一个夹具，所以两次的数字可比。
ImageBuffer makeEye(std::uint32_t shift, bool holeAtBottom) {
    ImageBuffer image = ImageBuffer::allocate(chainDescriptor()).value();
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        std::uint8_t* row =
            image.pixels.data() + static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::uint32_t u = x + shift;
            const std::uint32_t base =
                (u * 13U + y * 29U + (u / 137U) * 71U) % 251U;
            row[x * 4U + 0U] = static_cast<std::uint8_t>(255U - base);
            row[x * 4U + 1U] = static_cast<std::uint8_t>((base * 5U) % 256U);
            row[x * 4U + 2U] = static_cast<std::uint8_t>(base);
            const bool invalid = holeAtBottom
                ? (y + 24U >= kHeight && (x / 256U) % 3U == 0U)
                : (y < 24U && (x / 256U) % 3U == 0U);
            row[x * 4U + 3U] = invalid ? 0U : 255U;
        }
    }
    return image;
}

Result<ImageSurface> upload(HostResourcePool& pool, HostResourceAccess& access,
                            const ImageBuffer& source) {
    auto lease = pool.acquireImage(source.descriptor);
    if (!lease) return std::move(lease).error();
    {
        auto view = access.mapOutput(lease.value(), source.descriptor);
        if (!view) return std::move(view).error();
        auto plane = view.value()->plane(0U);
        if (!plane) return std::move(plane).error();
        for (std::uint32_t y = 0; y < source.descriptor.height; ++y) {
            std::memcpy(plane.value().data + y * plane.value().rowStride,
                        source.pixels.data() +
                            static_cast<std::size_t>(y) * source.rowStride,
                        static_cast<std::size_t>(source.descriptor.width) * 4U);
        }
    }
    auto published = std::move(lease).value().publish(immediateCompletion());
    if (!published) return std::move(published).error();
    return ImageSurface{source.descriptor, std::move(published).value()};
}

Result<ImageBuffer> download(HostResourceAccess& access,
                             const ImageSurface& surface) {
    auto view = access.mapRead(surface);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    auto allocated = ImageBuffer::allocate(surface.descriptor());
    if (!allocated) return std::move(allocated).error();
    ImageBuffer image = std::move(allocated).value();
    for (std::uint32_t y = 0; y < surface.descriptor().height; ++y) {
        std::memcpy(image.pixels.data() +
                        static_cast<std::size_t>(y) * image.rowStride,
                    plane.value().data + y * plane.value().rowStride,
                    static_cast<std::size_t>(surface.descriptor().width) * 4U);
    }
    return image;
}

Result<std::vector<ImageBuffer>> runStep(HighPrecisionInference& inference,
                                         HostResourcePool& pool,
                                         HostResourceAccess& access,
                                         const char* model, unsigned outputCount,
                                         const ImageSurface& first,
                                         const ImageSurface& second, bool prefetch = false) {
    InferenceRequest request;
    request.model = model;
    request.input = chainDescriptor();
    request.inputCount = 2;
    request.output = chainDescriptor();
    request.outputCount = outputCount;

    std::vector<WritableLease> targets;
    targets.reserve(outputCount);
    for (unsigned slot = 0; slot < outputCount; ++slot) {
        auto acquired = pool.acquireImage(request.output);
        if (!acquired) return std::move(acquired).error();
        targets.push_back(std::move(acquired).value());
    }
    const ImageSurface sources[2] = {first, second};
    std::unique_ptr<InferencePreparation> prepared;
    if (prefetch) {
        auto result=inference.prepare(request,sources);
        if (!result) return result.error(); prepared=std::move(result).value();
    }
    auto leases = inference.submitPrepared(request, std::span{sources, 2},
                                   std::span<WritableLease>{targets},std::move(prepared));
    if (!leases) return std::move(leases).error();
    std::vector<ImageBuffer> results;
    for (ResourceLease& lease : leases.value()) {
        const ImageSurface surface{request.output, lease};
        auto image = download(access, surface);
        if (!image) return std::move(image).error();
        results.push_back(std::move(image).value());
    }
    return results;
}

std::size_t differingBytes(const ImageBuffer& a, const ImageBuffer& b) {
    std::size_t count = 0;
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        const std::uint8_t* left =
            a.pixels.data() + static_cast<std::size_t>(y) * a.rowStride;
        const std::uint8_t* right =
            b.pixels.data() + static_cast<std::size_t>(y) * b.rowStride;
        for (std::uint32_t at = 0; at < kWidth * 4U; ++at) {
            if (left[at] != right[at]) ++count;
        }
    }
    return count;
}

struct Statistics {
    double mean = 0.0;
    unsigned peak = 0;
    // 四个固定位置的字节。位置写死在下面：换一组就不是同一个守卫了。
    unsigned samples[4] = {0, 0, 0, 0};
};

Statistics summarize(const ImageBuffer& image) {
    Statistics result;
    double total = 0.0;
    std::size_t count = 0;
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        const std::uint8_t* row =
            image.pixels.data() + static_cast<std::size_t>(y) * image.rowStride;
        for (std::uint32_t at = 0; at < kWidth * 4U; ++at) {
            total += row[at];
            ++count;
            if (row[at] > result.peak) result.peak = row[at];
        }
    }
    result.mean = total / static_cast<double>(count);
    const std::uint32_t rows[4] = {0, kHeight / 3U, kHeight / 2U, kHeight - 1U};
    const std::uint32_t columns[4] = {7U, kWidth / 4U, kWidth / 2U, kWidth - 3U};
    for (unsigned index = 0; index < 4U; ++index) {
        const std::uint8_t* row = image.pixels.data() +
            static_cast<std::size_t>(rows[index]) * image.rowStride;
        result.samples[index] = row[columns[index] * 4U + index % 3U];
    }
    return result;
}

void expect(const char* label, const Statistics& got, double mean, unsigned peak,
            const unsigned (&samples)[4]) {
    std::printf("      %s：均值 %.4f 峰值 %u 采样 %u/%u/%u/%u\n", label, got.mean,
                got.peak, got.samples[0], got.samples[1], got.samples[2],
                got.samples[3]);
    check(std::abs(got.mean - mean) <= 1e-2,
          std::string{label} + "：均值与记录一致");
    check(got.peak == peak, std::string{label} + "：峰值与记录一致");
    bool sampled = true;
    for (unsigned index = 0; index < 4U; ++index) {
        // Core ML 在不同机器上有 fp16 的最后一位自由度，所以采样点给 3/255 的余量。
        if (std::abs(static_cast<int>(got.samples[index]) -
                     static_cast<int>(samples[index])) > 3) {
            sampled = false;
        }
    }
    check(sampled, std::string{label} + "：四个采样点与记录一致（±3）");
}

}  // namespace

int main() {
    std::printf("HighPrecision 的 warp 与 blend 跑真模型\n");

    const std::filesystem::path modelRoot =
        std::filesystem::path{PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT} /
        "ml_fis.framework" / "Resources" / "model";
    if (!std::filesystem::is_directory(modelRoot)) {
        std::printf("  没有 HighPrecision 的模型包，跳过\n");
        return 77;
    }

    auto pool = HostResourcePool::create();
    HostResourceAccess access{pool};
    auto sharedAccess = std::make_shared<HostResourceAccess>(pool);

    auto inference = HighPrecisionInference::create(
        modelRoot.string(), kWidth, kHeight, CoreMlComputeUnits::all,
        CoreMlComputeUnits::cpuAndGpu, sharedAccess, domains::host);
    if (!inference) {
        // 非 Apple 上 Core ML 的那一份如实报不可用——**那是契约，不是失败**。
        std::printf("  这台机器上装不起 HighPrecision 的 Core ML 模型：%s\n",
                    inference.error().message().c_str());
        return 77;
    }
    HighPrecisionInference& models = *inference.value();

    const ImageBuffer eyes[2] = {makeEye(0U, false), makeEye(9U, true)};
    auto first = upload(*pool, access, eyes[0]);
    auto second = upload(*pool, access, eyes[1]);
    if (!first || !second) {
        std::printf("  [FAIL] 夹具上传失败\n");
        return 1;
    }

    auto warped = runStep(models, *pool, access, kWarpModel, 2, first.value(),
                          second.value());
    if (!warped) {
        std::printf("  [FAIL] warp 失败：%s\n", warped.error().message().c_str());
        return 1;
    }
    check(warped.value().size() == 2U, "warp 出两张");
    check(models.pending(), "warp 之后有一个待定帧");
    if (warped.value().size() != 2U) return 1;

    // **非空与非恒等**：两张全黑也"统计量一致"，而那什么都没证明。
    const Statistics warpedFirst = summarize(warped.value()[0]);
    const Statistics warpedSecond = summarize(warped.value()[1]);
    check(warpedFirst.peak > 8U && warpedSecond.peak > 8U, "两张 warp 都有内容");
    // **不要用均值判"两张不同"**：两张 warp 是同一片纹理的两次对齐，均值只差
    // 0.0006——我第一版就是这么写的，于是这条断言在两张确实不同的图上红了。按逐字节
    // 计数才问得对。
    check(differingBytes(warped.value()[0], warped.value()[1]) >
              static_cast<std::size_t>(kWidth) * kHeight,
          "两张 warp 彼此不同（不是同一块面交了两次）");
    const Statistics inputFirst = summarize(eyes[0]);
    check(std::abs(warpedFirst.mean - inputFirst.mean) > 1e-3,
          "warp 真的改变了输入（不是原样透传）");

    auto blendInputFirst = upload(*pool, access, warped.value()[0]);
    auto blendInputSecond = upload(*pool, access, warped.value()[1]);
    if (!blendInputFirst || !blendInputSecond) {
        std::printf("  [FAIL] warp 的结果上传失败\n");
        return 1;
    }
    auto stitched = runStep(models, *pool, access, kBlendModel, 1,
                            blendInputFirst.value(), blendInputSecond.value());
    if (!stitched) {
        std::printf("  [FAIL] blend 失败：%s\n",
                    stitched.error().message().c_str());
        return 1;
    }
    check(stitched.value().size() == 1U, "blend 出一张");
    check(!models.pending(), "blend 之后没有待定帧");
    check(models.frameCount() == 1U, "提交成功的帧数是一");
    if (stitched.value().size() != 1U) return 1;

    // ---- 记录下来的统计量 ----
    // 2026-09-13 在 M1 Max / macOS 25.5 上量的。三张的峰值都是 255：夹具里有饱和
    // 的纹理，所以峰值这一条主要挡"整幅暗掉"那一类。
    const unsigned warpedFirstSamples[4] = {163, 164, 107, 147};
    const unsigned warpedSecondSamples[4] = {24, 128, 55, 163};
    const unsigned stitchedSamples[4] = {24, 164, 82, 163};
    expect("warp[0]", warpedFirst, 158.4353, 255U, warpedFirstSamples);
    expect("warp[1]", warpedSecond, 158.4347, 255U, warpedSecondSamples);
    expect("blend", summarize(stitched.value()[0]), 158.3454, 255U,
           stitchedSamples);

    models.resetHistory();
    auto preparedWarp=runStep(models,*pool,access,kWarpModel,2,first.value(),second.value(),true);
    check(bool(preparedWarp),"prepared Warp succeeds");
    if (preparedWarp) for(unsigned i=0;i<2;++i)
        check(differingBytes(preparedWarp.value()[i],warped.value()[i])==0,"prepared Warp is byte identical");
    check(models.frameCount()==0 && models.pending(),"preparation does not commit history");
    InferenceRequest prepareRequest;
    prepareRequest.model=kWarpModel; prepareRequest.input=chainDescriptor();
    prepareRequest.output=chainDescriptor();prepareRequest.inputCount=2;prepareRequest.outputCount=2;
    const ImageSurface prepSources[]={first.value(),second.value()};
    auto discarded=models.prepare(prepareRequest,prepSources);
    check(bool(discarded),"next preparation can run before current Blend");
    if (discarded) discarded.value().reset();
    check(models.frameCount()==0 && models.pending(),"discarded preparation leaves temporal state intact");
    auto preparedBlend=runStep(models,*pool,access,kBlendModel,1,blendInputFirst.value(),blendInputSecond.value());
    check(bool(preparedBlend),"Blend after discarding speculative work");
    if(preparedBlend)check(differingBytes(preparedBlend.value()[0],stitched.value()[0])==0,"prepared sequence is byte identical");

    // The fused model is opt-in and must never silently skip compensation when
    // its assembly callback is missing. Failure must discard the pending flow.
    auto native = HighPrecisionInference::create(modelRoot.string(), kWidth, kHeight,
        CoreMlComputeUnits::all, CoreMlComputeUnits::cpuAndGpu, sharedAccess,
        domains::host, true, true, std::nullopt, true, true);
    check(bool(native), "native provider for fused model lifecycle");
    if (native) {
        auto& provider = *native.value();
        auto w = runStep(provider,*pool,access,kWarpModel,2,first.value(),second.value());
        check(bool(w), "native warp before unattached fused blend");
        auto missing = runStep(provider,*pool,access,kCompensatedBlendModel,1,
                               first.value(),second.value());
        check(!missing && !provider.pending() && provider.frameCount()==0,
              "missing fused callback fails without committing history");
        bool failNext = true;
        auto callback = [&](MetalPost& post, const auto& images, const auto& masks,
                             auto output, auto stride) -> Status {
            if (failNext) return makeError(domain::platform,ErrorCode::internalError,
                                           "injected fused consumer failure");
            return post.blend(images,masks,output,stride);
        };
        check(bool(provider.setCompensatedBlend(callback)), "attach native callback before first commit");
        check(!provider.setCompensatedBlend(callback), "reject duplicate callback attachment");
        w = runStep(provider,*pool,access,kWarpModel,2,first.value(),second.value());
        auto failed = runStep(provider,*pool,access,kCompensatedBlendModel,1,
                              first.value(),second.value());
        check(bool(w) && !failed && !provider.pending() && provider.frameCount()==0,
              "fused callback failure rolls back pending flow");
        failNext = false;
        w = runStep(provider,*pool,access,kWarpModel,2,first.value(),second.value());
        auto ok = runStep(provider,*pool,access,kCompensatedBlendModel,1,
                          first.value(),second.value());
        check(bool(w) && bool(ok) && !provider.pending() && provider.frameCount()==1,
              "fused retry commits history once after successful publication");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
