// 四个**真实**域 adapter 的回答。
//
// `test_negotiator.cpp` 用替身钉住协商的逻辑与顺序；这个用例钉住的是另一件事：
// 真实 adapter 说的是不是真话。两者不能合并——替身的回答是写死的，而这里每一条
// 都依赖这台机器（有没有 EGL 的 DMA-BUF 导入扩展、有没有 Metal）。
//
// 于是它在两个平台上验的东西不同，而**两边都有断言**：
//
//   macOS   Metal 可用、GLES 不可用。所以 Metal 参与的每条跨域边都是主机搬运，
//           而 dmabuf→gles 因为 GLES 没就绪而不成立。
//   RK3588  GLES 就绪且有 `EGL_EXT_image_dma_buf_import`，于是 dmabuf→gles 是
//           **真的零拷贝**。那条边是板子上产品路径的核心。
//
// 库本身**不链接任何 provider**（协商方不认识域名）；只有这个用例链接它们。

#include <cstdio>
#include <memory>
#include <string>

#include "pano/interop/dmabuf/domain_interop.hpp"
#include "pano/interop/negotiator.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/domain_interop.hpp"
#include "pano/platforms/host/domain_interop.hpp"
#include "pano/platforms/metal/domain_interop.hpp"

namespace {

using namespace pano;
using namespace pano::interop;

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

InteropRequest request(ResourceDomainID from, ResourceDomainID to,
                       bool allowHost) {
    InteropRequest value;
    value.source = from;
    value.target = to;
    value.image = rgba8(1920, 1088);
    value.intendedUse = Access::deviceRead;
    value.allowHostTransfer = allowHost;
    return value;
}

const char* name(InteropKind kind) { return describe(kind).data(); }

}  // namespace

int main() {
    std::printf("四个真实域 adapter 的回答\n");

    platforms::gles::GlesContext gles;
    const Status glesReady = gles.initialize();
    const bool glesUsable = glesReady.hasValue();
    std::printf("  GLES：%s\n", glesUsable ? "就绪" : "不可用");

    Negotiator negotiator;
    check(negotiator.add(std::make_shared<platforms::host::HostDomainInterop>())
              .hasValue(),
          "登记主机域");
    check(negotiator
              .add(std::make_shared<dmabuf::DmaBufDomainInterop>())
              .hasValue(),
          "登记 DMA-BUF 域");
    check(negotiator
              .add(std::make_shared<platforms::gles::GlesDomainInterop>(gles))
              .hasValue(),
          "登记 GLES 域");
    check(negotiator
              .add(std::make_shared<platforms::metal::MetalDomainInterop>())
              .hasValue(),
          "登记 Metal 域");
    check(negotiator.domains().size() == 4U, "四个域都登记了");

    const ResourceDomainID host = domains::host;
    const ResourceDomainID dma = dmabuf::kDmaBufDomain;
    const ResourceDomainID gl = platforms::gles::kGlesDomain;
    const ResourceDomainID metal = platforms::metal::kMetalDomain;

    std::size_t hostTransfers = 0;
    std::size_t nativeShares = 0;

    // ---- 同域恒为零拷贝 ----
    for (ResourceDomainID id : {host, dma, gl, metal}) {
        auto edge = negotiator.negotiate(request(id, id, false));
        check(edge.hasValue() && edge.value().kind == InteropKind::nativeShare,
              std::string{id.name()} + " 域内是原生共享");
        if (edge && edge.value().kind == InteropKind::nativeShare) {
            ++nativeShares;
            check(edge.value().estimatedBytes == 0U,
                  std::string{id.name()} + " 域内零字节");
        }
    }

    // ---- 主机域与别人之间只有主机搬运 ----
    //
    // 主机内存不能原生共享给任何域（别人要读它得先导入，而"导入主机内存"是那
    // 一端的能力），所以这几条必须是 hostTransfer——**而且在策略禁止时必须失败**。
    for (ResourceDomainID other : {dma, metal}) {
        auto denied = negotiator.negotiate(request(host, other, false));
        check(denied.hasValue() &&
                  denied.value().kind == InteropKind::unsupported,
              std::string{"host→"} + std::string{other.name()} +
                  " 在禁止主机搬运时失败");
        auto allowed = negotiator.negotiate(request(host, other, true));
        check(allowed.hasValue() &&
                  allowed.value().kind == InteropKind::hostTransfer,
              std::string{"host→"} + std::string{other.name()} + " 是主机搬运");
        if (allowed && allowed.value().kind == InteropKind::hostTransfer) {
            ++hostTransfers;
            // 读一遍、写一遍。
            check(allowed.value().estimatedBytes == 2ULL * 1920 * 1088 * 4,
                  "字节数算两遍");
        }
    }

    // ---- Metal 两端都不原生共享，而那是真话 ----
    //
    // 把 `MTLTexture` 与别人共享要走 IOSurface，新树里没有那条路；Apple 上也
    // 没有 DMA-BUF。写成 nativeShare 会让最贵的一条边在预算里变成零。
    {
        auto edge = negotiator.negotiate(request(dma, metal, false));
        check(edge.hasValue() && edge.value().kind == InteropKind::unsupported,
              "dmabuf→metal 没有原生共享的路");
        auto reverse = negotiator.negotiate(request(metal, dma, false));
        check(reverse.hasValue() &&
                  reverse.value().kind == InteropKind::unsupported,
              "metal→dmabuf 同样没有");
    }

    // ---- DMA-BUF → GLES：这条边依赖这台机器 ----
    {
        auto edge = negotiator.negotiate(request(dma, gl, false));
        check(edge.hasValue(), "dmabuf→gles 协商成功");
        if (edge) {
            std::printf("  dmabuf→gles：%s\n", name(edge.value().kind));
            if (glesUsable) {
                const platforms::gles::DmaBufImportSupport support =
                    platforms::gles::queryDmaBufImportSupport(gles);
                if (support.basicImport) {
                    // 板子上的产品路径：解码器/分配器的缓冲直接变成可采样纹理。
                    check(edge.value().kind == InteropKind::nativeShare,
                          "有导入扩展时是真的零拷贝");
                    check(edge.value().estimatedBytes == 0U, "零字节");
                    if (edge.value().kind == InteropKind::nativeShare) {
                        ++nativeShares;
                    }
                } else {
                    // **没有扩展时不能假装。** 那会得到一张错位的图，而不是
                    // 一条错误。
                    check(edge.value().kind == InteropKind::unsupported,
                          "没有导入扩展时如实拒绝");
                }
            } else {
                check(edge.value().kind == InteropKind::unsupported,
                      "GLES 不可用时如实拒绝");
            }
        }
    }

    // ---- 导入的面只能被采样 ----
    //
    // 把导入的外部纹理当 FBO 附件在 GLES 上是未定义的。**这一条只在机器真的
    // 支持导入时才有内容**，否则它与上一条的拒绝分不开。
    if (glesUsable &&
        platforms::gles::queryDmaBufImportSupport(gles).basicImport) {
        InteropRequest asTarget = request(dma, gl, false);
        asTarget.intendedUse = Access::deviceWrite;
        auto edge = negotiator.negotiate(asTarget);
        check(edge.hasValue() &&
                  edge.value().kind == InteropKind::unsupported,
              "打算写入时不给原生共享：导入的纹理只能采样");
    }

    // ---- 反方向：GLES 导不出去 ----
    {
        auto edge = negotiator.negotiate(request(gl, dma, false));
        check(edge.hasValue() && edge.value().kind == InteropKind::unsupported,
              "gles→dmabuf 没有原生共享的路（没走 image_dma_buf_export）");
    }

    // ---- 装不下的格式要如实拒绝，而不是退到主机搬运 ----
    //
    // 主机搬运也搬不动一种这个域装不下的面。分不开这两件事的话，一次格式错误
    // 会表现成"慢了十倍"而不是"这条边不成立"。
    {
        InteropRequest odd = request(host, dma, true);
        // 半平面而高度是奇数：4:2:0 的色度是半高，没有唯一的取整方式。
        odd.image.channels = ChannelOrder::yuv420SemiPlanar;
        odd.image.sample = SampleType::unorm8;
        odd.image.bitsPerSample = 8;
        odd.image.hasAlpha = false;
        odd.image.height = 1087;
        odd.image.validRegion = Rect{0, 0, odd.image.width, odd.image.height};
        auto edge = negotiator.negotiate(odd);
        check(edge.hasValue() && edge.value().kind == InteropKind::unsupported,
              "奇数高的半平面在两端都装不下，如实拒绝");
    }

    // ---- 非空性守卫 ----
    //
    // 少了这两条，一个"所有边都 unsupported"的实现会让上面大半条断言通过。
    check(nativeShares >= 4U, "这台机器上至少有四条原生共享（域内）");
    check(hostTransfers >= 2U, "这台机器上至少有两条主机搬运");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
