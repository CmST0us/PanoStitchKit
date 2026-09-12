// RGA 的 `ImageProcessing` 契约。
//
// `ImageProcessing` 的抬头写着「全景投影、任意光流 warp 和融合不属于固定功能
// 2D 硬件，实现方应当如实拒绝」——RGA 正是那句话描述的硬件，所以这里最要紧的
// 断言是**它拒绝什么**：
//
//   * resize / crop / rotate 这一版不接；
//   * 非 DMA-BUF 域的面不接（这个 adapter 不做跨域搬运）；
//   * **源与目的是同一块分配时拒绝**——RGA 原地转换的行为未定义，后果是输出
//     一半新一半旧，而那不会报错。
//
// 这些拒绝在没有 RGA 的机器上也成立（supports() 会因为"没有 RGA"先说不），
// 所以真正的转换那一段要板子；拒绝那一段到处都跑。

#include <cstdio>
#include <string>
#include <vector>

#include "pano/interop/dmabuf/resource_access.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/rockchip/image_processing.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/rockchip/rga.hpp"

namespace {

using namespace pano;
using namespace pano::platforms::rockchip;
using pano::interop::dmabuf::DmaBufResourceAccess;
using pano::interop::dmabuf::DmaBufResourcePool;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

ImageDescriptor rgba8(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

ImageDescriptor nv12(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 8;
    descriptor.validRegion = Rect{0, 0, width, height};
    return descriptor;
}

// **接近生产的尺寸。** RGA 按尺寸挑核，小图可能挑不到支持某项功能的核——
// 那时报的是调度器的 "no core match"，不是这一层的拒绝。rga.hpp 的抬头
// 专门写了这一条。
constexpr std::uint32_t kWidth = 1920;
constexpr std::uint32_t kHeight = 1080;

ImageOperationRequest convertRequest() {
    ImageOperationRequest request;
    request.operation = ImageOperation::convert;
    request.source = nv12(kWidth, kHeight);
    request.destination = rgba8(kWidth, kHeight);
    return request;
}

}  // namespace

int main() {
    std::printf("RGA 的固定功能 2D 契约\n");

    const bool available = queryRgaSupport().available;
    RgaImageProcessing processing{nullptr};

    // ---- 拒绝：不管有没有 RGA 都该成立的那些 ----
    {
        // 全景投影、任意 warp、融合都不是固定功能 2D 的操作。这一版连
        // resize / crop / rotate 也不接——缩放要先确定 RGA 的滤波与 portable
        // 路径是否逐位一致。
        for (const auto& item :
             {std::pair{ImageOperation::resize, "resize"},
              std::pair{ImageOperation::crop, "crop"},
              std::pair{ImageOperation::rotate, "rotate"}}) {
            ImageOperationRequest request = convertRequest();
            request.operation = item.first;
            check(!processing.supports(request),
                  std::string{item.second} + " 这一版不接");
        }

        // copy 不改格式也不改尺寸。
        ImageOperationRequest badCopy = convertRequest();
        badCopy.operation = ImageOperation::copy;
        check(!processing.supports(badCopy),
              "copy 却要改格式：被拒绝（那不是 copy）");

        // convert 这一版不改尺寸。
        ImageOperationRequest scaled = convertRequest();
        scaled.destination = rgba8(kWidth / 2U, kHeight / 2U);
        check(!processing.supports(scaled), "convert 却要改尺寸：被拒绝");

        // 不在支持表里的格式。
        ImageOperationRequest exotic = convertRequest();
        exotic.destination.sample = SampleType::float16;
        exotic.destination.bitsPerSample = 16;
        check(!processing.supports(exotic), "float16 不在支持表里");
    }

    // ---- D-6：声明的 YCbCr 矩阵必须与 RGA 实际会用的那个相符 ----
    //
    // 这一段与设备无关（`rgaActualMatrix` / `rgaMatrixAgrees` 是请求的纯函数），
    // 所以在**没有 RGA 的机器上也跑**。
    //
    // **2026-09-12 起钉的是改正之后的行为**：色彩空间字段挪到目的通道上，两个方向
    // 都真的是 BT.709。改正之前 YUV→RGB 回落到 BT.601（字段写在源通道上被静默
    // 忽略），那是 D-6 记录的缺陷；这条断言从"钉住缺陷"变成"钉住改正"，而它的
    // 作用不变：声明与实际一旦分叉，它立刻红。
    {
        ImageOperationRequest yuvToRgb = convertRequest();
        check(rgaActualMatrix(yuvToRgb) == ColorSpec::Matrix::bt709,
              "YUV→RGB 实际用的是 BT.709（D-6 已改正）");
        ImageOperationRequest rgbToYuv;
        rgbToYuv.operation = ImageOperation::convert;
        rgbToYuv.source = rgba8(kWidth, kHeight);
        rgbToYuv.destination = nv12(kWidth, kHeight);
        check(rgaActualMatrix(rgbToYuv) == ColorSpec::Matrix::bt709,
              "RGB→YUV 实际用的是 BT.709");

        // 没提要求时相符。
        check(rgaMatrixAgrees(yuvToRgb), "destination 没声明矩阵时视为相符");
        // 如实声明 bt709 时相符。
        ImageOperationRequest honest = yuvToRgb;
        honest.destination.color.matrix = ColorSpec::Matrix::bt709;
        check(rgaMatrixAgrees(honest), "声明 bt709 的 YUV→RGB 相符");
        // **声明 bt601 现在必须被拒绝。** 改正之前恰好相反——这条断言的方向翻转
        // 本身就是 D-6 落地的标志。少了它，"永远说相符"也能让上面通过。
        ImageOperationRequest lying = yuvToRgb;
        lying.destination.color.matrix = ColorSpec::Matrix::bt601;
        check(!rgaMatrixAgrees(lying), "声明 bt601 的 YUV→RGB 不相符");
        // **这一条只在板子上有效。** 没有 RGA 时 `supports()` 先因为"没有硬件"
        // 就说不，所以把矩阵检查从 `supports()` 里删掉，macOS 上这条照样通过
        // （变异实测如此）。上面那几条纯函数断言是到处都管用的那一半。
        check(!processing.supports(lying),
              "声明 bt601 的 YUV→RGB 被 supports 拒绝");

        // 反方向：声明 bt709 相符，声明 bt601 不相符——它一直是对的，没有变。
        ImageOperationRequest encodeHonest = rgbToYuv;
        encodeHonest.destination.color.matrix = ColorSpec::Matrix::bt709;
        check(rgaMatrixAgrees(encodeHonest), "RGB→YUV 声明 bt709 相符");
        ImageOperationRequest encodeLying = rgbToYuv;
        encodeLying.destination.color.matrix = ColorSpec::Matrix::bt601;
        check(!rgaMatrixAgrees(encodeLying), "RGB→YUV 声明 bt601 不相符");
    }

    if (!available) {
        // 没有 RGA 时 supports() 必须对**合法请求**也说不——返回 true 然后在
        // 第一帧失败，正是 supports() 存在要避免的事。
        check(!processing.supports(convertRequest()),
              "没有 RGA 时对合法请求也如实说不");
        std::printf("\n这台机器上没有 RGA：转换那一段跳过。\n");
        std::printf("拒绝路径已经验过——那一半与设备无关。\n");
        return failures == 0 ? 77 : 1;
    }

    check(processing.supports(convertRequest()),
          "有 RGA 时接受合法请求（非空性守卫）");
    {
        // 有 RGA 时，如实声明 bt709 的那份也必须被接受——否则上面那条"声明
        // bt601 被拒"可能只是在证明矩阵检查把所有请求都挡了。
        ImageOperationRequest honest = convertRequest();
        honest.destination.color.matrix = ColorSpec::Matrix::bt709;
        check(processing.supports(honest), "有 RGA 时接受如实声明 bt709 的请求");
    }

    auto pool = DmaBufResourcePool::create();
    check(pool.hasValue(), "建 DMA-BUF 池");
    if (!pool) return 1;
    RgaImageProcessing rga{pool.value()};

    auto sourceLease = pool.value()->acquireImage(nv12(kWidth, kHeight));
    auto targetLease = pool.value()->acquireImage(rgba8(kWidth, kHeight));
    check(sourceLease.hasValue() && targetLease.hasValue(), "两块 DMA-BUF");
    if (!sourceLease || !targetLease) return 1;
    auto publishedSource =
        std::move(sourceLease).value().publish(pano::Completion{});
    if (!publishedSource) return 1;
    const ImageSurface source{nv12(kWidth, kHeight),
                              std::move(publishedSource).value()};

    // ---- 真转换 ----
    {
        auto target = pool.value()->acquireImage(rgba8(kWidth, kHeight));
        check(target.hasValue(), "申请目的面");
        if (target) {
            auto done = rga.submit(convertRequest(), source,
                                   std::move(target).value());
            check(done.hasValue(), "NV12 → RGBA8 转换成功");
            if (!done) {
                std::printf("  [调试] %s\n", done.error().message().c_str());
            } else {
                check(rga.operationCount() == 1U, "操作计了一次");
                // 发布出来的租约必须是只读的。
                check(!contains(done.value().access(), Access::deviceWrite),
                      "发布后 deviceWrite 被剥掉了");
            }
        }
    }

    // ---- 非 DMA-BUF 域的源：理由要说清是跨域 ----
    {
        auto hostPool = pano::platforms::host::HostResourcePool::create();
        auto hostLease = hostPool->acquireImage(nv12(kWidth, kHeight));
        if (hostLease) {
            auto published =
                std::move(hostLease).value().publish(pano::Completion{});
            if (published) {
                const ImageSurface onHost{nv12(kWidth, kHeight),
                                          std::move(published).value()};
                auto target = pool.value()->acquireImage(rgba8(kWidth, kHeight));
                if (target) {
                    auto refused = rga.submit(convertRequest(), onHost,
                                              std::move(target).value());
                    check(!refused, "主机域的源被拒绝");
                    if (!refused) {
                        // 资源池查表时也会拒绝别的域的描述符，但它报的是
                        // invalidArgument（"池里没有这块分配"）——那对跨域
                        // 错误是误导，会让人去查生命周期。
                        check(refused.error().code() ==
                                  ErrorCode::incompatibleSurface,
                              "理由是面不兼容（跨域），不是查不到");
                    }
                }
            }
        }
    }

    // ---- 提交的描述与请求不一致 ----
    {
        auto target = pool.value()->acquireImage(rgba8(kWidth, kHeight));
        if (target) {
            ImageOperationRequest mismatched = convertRequest();
            mismatched.source = rgba8(kWidth, kHeight);  // 与 source 实际不符
            check(!rga.submit(mismatched, source, std::move(target).value()),
                  "提交的源描述与请求不一致被拒绝");
        }
    }

    // ---- 源与目的同一块：必须在发起之前就拒 ----
    //
    // **这是这条检查唯一能拦住的输入**：两端指向同一个 allocation。RGA 原地
    // 转换的行为未定义，后果是输出一半新一半旧，而那不会报错。
    //
    // 直接用源那块的描述符造一个写租约——这正是调用方把同一块当两端用时会
    // 发生的事。
    //
    // **这一段必须放在最后。** 那个别名租约析构时会调 `onLeaseReleased`，
    // 把源那块标回空闲——而 `source` 还持有它。同一块内存上出现两个持有者的
    // 危害在这里直接演示了一遍：后面任何一次 `imageFor(source)` 都会说
    // "池里没有这块分配"。测试里演示一次是有意的，产品里那是 use-after-free。
    {
        ImageOperationRequest aliased = convertRequest();
        aliased.destination = nv12(kWidth, kHeight);
        WritableLease alias{source.lease().descriptor(), pool.value()};
        check(alias.valid(), "别名写租约本身是有效的（夹具有效）");
        // **用顺序来区分。**
        //
        // `convertDmaBuf` 也会拒绝同一块分配，而且报的是同一个错误码——
        // 只断言"失败了"或者只比码，都证明不了这条前置检查承重。
        // 区别在**顺序**：这条拦在 `source.ready().wait()` 之前。给源一个
        // 失败的 Completion——先查参数才会报 invalidArgument，先等设备会报
        // deviceLost。参数本来就错的调用不该先去等设备。
        auto failing = std::make_shared<CompletionSource>();
        failing->signalFailed(makeError(domain::platform, ErrorCode::deviceLost,
                                        "模拟：源上的设备工作失败了"));
        auto pendingLease = pool.value()->acquireImage(nv12(kWidth, kHeight));
        if (pendingLease) {
            auto publishedPending =
                std::move(pendingLease).value().publish(pano::Completion{failing});
            if (publishedPending) {
                const ImageSurface unreadable{nv12(kWidth, kHeight),
                                              std::move(publishedPending).value()};
                WritableLease selfAlias{unreadable.lease().descriptor(),
                                        pool.value()};
                auto refusedAlias =
                    rga.submit(aliased, unreadable, std::move(selfAlias));
                check(!refusedAlias, "源与目的是同一块分配时被拒绝");
                if (!refusedAlias) {
                    check(refusedAlias.error().code() ==
                              ErrorCode::invalidArgument,
                          "先查参数再等设备：理由是参数不对，不是设备丢失");
                }
            }
        }
        auto refused = rga.submit(aliased, source, std::move(alias));
        check(!refused, "另一块的别名同样被拒绝");
    }


    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
