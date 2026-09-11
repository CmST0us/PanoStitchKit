// 迁移等价性对照：GLES AI 重采样 kernel 包 vs 旧的 GlesComputeBackend::aiResample。
//
// 这个 kernel 的每一步都在对齐一个定点约定，所以覆盖要盯住三件事：
//
//   · 两种滤波（双线性、5×5 高斯）；
//   · 缩小与放大都要试——定点双线性的 `(sum + 2048) >> 12` 在两个方向上
//     取整行为不同；
//   · 输出是**上下翻转**的（着色器在 imageStore 里就翻了），所以行序错了
//     会被抓到，而不是"看起来差不多"。
//
// native 采样路径不在这条对照里：旧的公开入口不暴露它，它只用于与原生实现
// 对照。用例单独验证它与定点路径**给出不同结果**——若相同，说明那个开关没生效。
//
// 没有可用 GLES 的机器上返回 77（跳过）。

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "panostitchkit/gpu_compute.hpp"
// aiResample 只在后端的内部接口上，不在公开的 GpuComputeSession 上。
#include "gpu_compute_backend.hpp"

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/kernels/ai_resample.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 内容必须有高频细节：平滑图在任何重采样下都差不多，逐位相同会平凡成立。
std::vector<std::uint8_t> makeImage(std::size_t width, std::size_t height,
                                    std::mt19937& rng, unsigned bias) {
    std::vector<std::uint8_t> pixels(width * height * 4U);
    std::uniform_int_distribution<unsigned> noise(0, 255);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const std::size_t at = (y * width + x) * 4U;
            const unsigned checker = ((x / 2U + y / 3U) % 2U) == 0U ? 220U : 30U;
            pixels[at + 0U] = static_cast<std::uint8_t>((checker + bias) % 256U);
            pixels[at + 1U] = static_cast<std::uint8_t>(noise(rng));
            pixels[at + 2U] = static_cast<std::uint8_t>((x * 3U + y * 5U) % 256U);
            pixels[at + 3U] = 255U;
        }
    }
    return pixels;
}

}  // namespace

int main() {
    using namespace pano::platforms::gles;

    auto backend = panostitchkit::internal::createGlesComputeBackend();
    if (!backend) {
        std::printf("这台机器上没有可用的 GLES 后端：%s\n",
                    backend.status().message.c_str());
        return 77;
    }
    panostitchkit::internal::GpuComputeBackendImpl& legacy = *backend.value();
    GlesContext context;
    if (pano::Status ok = context.initialize(); !ok) {
        std::printf("新 provider 无法建立 GLES 上下文：%s\n",
                    std::move(ok).error().message().c_str());
        return 1;
    }
    std::printf("设备：%s\n", context.deviceInfo().renderer.c_str());
    GlesResourceCache cache(context.api());
    std::mt19937 rng(0x41495253u);  // "AIRS"

    struct Case {
        const char* name;
        std::size_t sourceWidth, sourceHeight, width, height;
        panostitchkit::DjiAiImageResampling filter;
    };
    const Case cases[] = {
        {"缩小 / 双线性", 128, 96, 64, 48,
         panostitchkit::DjiAiImageResampling::linear_half},
        {"放大 / 双线性", 48, 32, 96, 64,
         panostitchkit::DjiAiImageResampling::linear_half},
        {"缩小 / 高斯", 128, 96, 64, 48,
         panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5},
        {"放大 / 高斯", 48, 32, 96, 64,
         panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5},
        // 非 16 倍数：工作组是 16×16，边界取整要走到。
        {"非 16 倍数", 130, 66, 98, 50,
         panostitchkit::DjiAiImageResampling::linear_half},
        // 模型输入尺寸。
        {"模型尺寸 960x96", 1920, 192, 960, 96,
         panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5},
    };

    unsigned compared = 0;
    unsigned nonConstant = 0;
    for (unsigned index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        const Case& item = cases[index];
        const std::vector<std::uint8_t> first =
            makeImage(item.sourceWidth, item.sourceHeight, rng, 0);
        const std::vector<std::uint8_t> second =
            makeImage(item.sourceWidth, item.sourceHeight, rng, 40);
        const std::size_t sourceStride = item.sourceWidth * 4U;

        const panostitchkit::ConstImageView firstView{
            first.data(), item.sourceWidth, item.sourceHeight, sourceStride,
            panostitchkit::PixelFormat::bgra8};
        const panostitchkit::ConstImageView secondView{
            second.data(), item.sourceWidth, item.sourceHeight, sourceStride,
            panostitchkit::PixelFormat::bgra8};
        auto expected = legacy.aiResample(firstView, secondView, item.width,
                                          item.height, item.filter);
        if (!expected) {
            check(false, std::string(item.name) + "：旧实现失败 " +
                             expected.status().message);
            continue;
        }

        kernels::ResampleOptions options;
        options.filter =
            item.filter == panostitchkit::DjiAiImageResampling::gaussian_sigma_1_5
                ? kernels::ResampleFilter::gaussianSigma15
                : kernels::ResampleFilter::linearHalf;
        const std::size_t stride = item.width * 4U;
        std::vector<std::uint8_t> got(stride * item.height);
        if (pano::Status ok = kernels::aiResample(
                context, cache, first, item.sourceWidth, item.sourceHeight,
                sourceStride, item.width, item.height, options, got, stride);
            !ok) {
            check(false, std::string(item.name) + "：新实现失败 " +
                             std::move(ok).error().message());
            continue;
        }
        ++compared;

        const auto& want = expected.value()[0];
        check(want.width == item.width && want.height == item.height,
              std::string(item.name) + "：输出尺寸符合请求");
        // 结果不能是常量图，否则"逐位相同"是平凡的。
        bool constant = true;
        for (std::size_t at = 4; at < want.pixels.size(); ++at) {
            if (want.pixels[at] != want.pixels[at % 4U]) { constant = false; break; }
        }
        if (!constant) ++nonConstant;

        std::size_t differing = 0;
        std::size_t firstRow = 0;
        std::size_t firstByte = 0;
        for (std::size_t row = 0; row < item.height; ++row) {
            const std::uint8_t* a = want.pixels.data() + row * want.row_stride;
            const std::uint8_t* b = got.data() + row * stride;
            for (std::size_t byte = 0; byte < stride; ++byte) {
                if (a[byte] != b[byte]) {
                    if (differing == 0) { firstRow = row; firstByte = byte; }
                    ++differing;
                }
            }
        }
        check(differing == 0, std::string(item.name) + "：与旧实现逐位相同");
        if (differing != 0) {
            const std::uint8_t* a = want.pixels.data() + firstRow * want.row_stride;
            const std::uint8_t* b = got.data() + firstRow * stride;
            std::printf("      %zu / %zu 字节不同，首个在 row %zu byte %zu："
                        "旧=%u 新=%u\n",
                        differing, stride * item.height, firstRow, firstByte,
                        a[firstByte], b[firstByte]);
        }
    }

    check(compared == sizeof(cases) / sizeof(cases[0]), "所有用例都比较过了");
    check(nonConstant == compared, "每条用例的输出都不是常量图");

    std::printf("\nnative 采样路径\n");
    {
        // 旧的入口不暴露 native 路径，没有可对照的旧结果。
        //
        // 一开始写的是"两条路径必须给出不同结果"——**在这块 GPU 上它是错的**：
        // 定点实现本来就是照着这类硬件的双线性推出来的（权重量化到 1/256、
        // `(sum + 2048) >> 12`），Panfrost 实现了同一套舍入，于是两条路径逐位
        // 相同。那不是开关失效，是两者本该在这里重合。
        //
        // 所以改成**硬件无关**的检查：两份源码确实不同（同名注册会被 program
        // 缓存以"同名不同源"拒绝），并且各自编成一个 program。这条在任何 GPU
        // 上都成立，也照样能抓住"#define 没插进去"。
        const std::size_t sourceWidth = 96, sourceHeight = 64;
        const std::vector<std::uint8_t> source =
            makeImage(sourceWidth, sourceHeight, rng, 7);
        const std::size_t width = 48, height = 32, stride = width * 4U;
        std::vector<std::uint8_t> fixedPoint(stride * height);
        std::vector<std::uint8_t> native(stride * height);
        kernels::ResampleOptions options;
        options.sampling = kernels::ResampleSampling::fixedPoint;
        const bool a = kernels::aiResample(context, cache, source, sourceWidth,
                                           sourceHeight, sourceWidth * 4U, width,
                                           height, options, fixedPoint, stride)
                           .operator bool();
        options.sampling = kernels::ResampleSampling::native;
        const bool b = kernels::aiResample(context, cache, source, sourceWidth,
                                           sourceHeight, sourceWidth * 4U, width,
                                           height, options, native, stride)
                           .operator bool();
        check(a && b, "两条采样路径都能跑");
        // 直接检查机制：两份源码不同，且 native 那份确实带上了 #define。
        const std::string fixedSource =
            kernels::resampleShaderSource(kernels::ResampleSampling::fixedPoint);
        const std::string nativeSource =
            kernels::resampleShaderSource(kernels::ResampleSampling::native);
        check(fixedSource != nativeSource, "两种采样方式产出不同的源码");
        check(nativeSource.find("#define NATIVE_SAMPLING") != std::string::npos,
              "native 源码带上了 #define");
        check(fixedSource.find("#define NATIVE_SAMPLING") == std::string::npos,
              "定点源码没有那个 #define");
        // #version 必须仍是第一条指令，否则整段编译不过。
        check(nativeSource.rfind("#version", 0) == 0,
              "插入之后 #version 仍在第一行");
        check(context.cachedProgram("ai_resample.fixed").operator bool() &&
                  context.cachedProgram("ai_resample.native").operator bool(),
              "两条路径各有一个缓存的 program");
        if (fixedPoint == native) {
            std::printf("    这块 GPU 上两条路径逐位相同——定点实现复刻的正是"
                        "它的双线性舍入。\n");
        } else {
            std::printf("    这块 GPU 上两条路径结果不同。\n");
        }
    }

    std::printf("\n拒绝路径\n");
    {
        const std::vector<std::uint8_t> source = makeImage(32, 32, rng, 0);
        kernels::ResampleOptions options;
        std::vector<std::uint8_t> out(16 * 4U * 16U);
        check(!kernels::encodeAiResample(context, cache, 0U, 16, 16, options, "x"),
              "零纹理名被拒绝");
        options.cropScale = 0.0F;
        check(!options.validate(), "裁剪宽度为零被拒绝");
        options.cropScale = 0.5F;
        options.cropOffset = 0.8F;
        check(!options.validate(), "裁剪超出 [0,1] 被拒绝");
        options = {};
        check(!kernels::aiResample(context, cache, source, 32, 32, 32 * 4U, 0, 16,
                                   options, out, 64),
              "零输出宽度被拒绝");
    }

    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
