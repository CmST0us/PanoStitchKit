// DMA-BUF 互操作的契约测试。
//
// 这一层不碰 GPU，所以能验证的就是**布局校验与身份判定**——而那正是它全部的
// 职责。两件事各自会以静默的方式出错：
//
//   · 布局校验放松一点，导入时就会读到分配之外的内存；
//   · 身份判定少比一项，缓存就会交出一张装着别人内容的纹理。
//
// 两者都不会报错，所以这里逐条钉住。

#include <cstdio>
#include <memory>
#include <string>

#include "pano/interop/dmabuf/image.hpp"

namespace {

using namespace pano::interop::dmabuf;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::shared_ptr<void> makeLease() {
    return std::shared_ptr<void>(new int(1), [](void* p) { delete static_cast<int*>(p); });
}

Image makeLinear(PixelFormat format, std::uint32_t width, std::uint32_t height) {
    Image image;
    image.fd = 3;
    image.width = width;
    image.height = height;
    image.storageHeight = height;
    image.format = format;
    image.lease = makeLease();
    std::size_t row = 0;
    std::size_t rows = height;
    switch (format) {
        case PixelFormat::rgba8: row = std::size_t(width) * 4U; break;
        case PixelFormat::nv12: row = width; rows += height / 2U; break;
        case PixelFormat::nv15:
            row = (std::size_t(width) * 10U + 7U) / 8U;
            rows += height / 2U;
            break;
        default: break;
    }
    image.strideBytes = static_cast<std::uint32_t>(row);
    image.sizeBytes = row * rows;
    return image;
}

Image makeAfbc(std::uint32_t width, std::uint32_t height, std::uint32_t storageWidth,
               std::uint32_t storageHeight) {
    Image image;
    image.fd = 4;
    image.width = width;
    image.height = height;
    image.storageWidth = storageWidth;
    image.storageHeight = storageHeight;
    image.format = PixelFormat::afbcYuv420_10bit;
    image.lease = makeLease();
    image.strideBytes = static_cast<std::uint32_t>(std::size_t(storageWidth) * 10U / 8U);
    const auto blocks = std::size_t(storageWidth / 16U) * (storageHeight / 16U);
    image.sizeBytes = ((blocks * 16U + 63U) & ~std::size_t(63U)) + blocks * 512U;
    return image;
}

void testLinear() {
    std::printf("线性布局\n");
    for (const auto format : {PixelFormat::rgba8, PixelFormat::nv12,
                              PixelFormat::nv15}) {
        Image image = makeLinear(format, 64, 32);
        check(image.validate().operator bool(), "合法的线性布局通过");

        Image truncated = image;
        truncated.sizeBytes -= 1;
        check(!truncated.validate(), "截断一个字节被拒绝");

        Image thin = image;
        thin.strideBytes -= 1;
        check(!thin.validate(), "行跨度不足被拒绝");

        // 线性格式不能带 AFBC 的裁剪元数据——带了说明调用方把两种布局搞混了。
        Image cropped = image;
        cropped.cropLeft = 2;
        check(!cropped.validate(), "线性布局带 AFBC 裁剪字段被拒绝");

        Image noLease = image;
        noLease.lease.reset();
        check(!noLease.validate(), "没有 lease 被拒绝");

        Image badFd = image;
        badFd.fd = -1;
        check(!badFd.validate(), "无效 fd 被拒绝");
    }
    // YUV420 要求偶数尺寸，否则 2×2 的色度块不完整。
    for (const auto format : {PixelFormat::nv12, PixelFormat::nv15}) {
        Image odd = makeLinear(format, 65, 32);
        odd.width = 65;
        check(!odd.validate(), "YUV420 的奇数宽被拒绝");
    }
}

void testAfbc() {
    std::printf("稀疏 AFBC 布局\n");
    Image image = makeAfbc(64, 32, 64, 32);
    check(image.validate().operator bool(), "合法的 AFBC 布局通过");

    Image misaligned = image;
    misaligned.storageWidth = 72;  // 不是 16 的倍数
    check(!misaligned.validate(), "存储宽不是 16 的倍数被拒绝");

    Image wrongStride = image;
    wrongStride.strideBytes += 1;
    check(!wrongStride.validate(), "跨度不等于 storageWidth*10/8 被拒绝");

    Image truncated = image;
    truncated.sizeBytes -= 1;
    check(!truncated.validate(), "AFBC 存储被截断后拒绝");

    Image outOfCrop = image;
    outOfCrop.cropLeft = 16;  // width 64 + crop 16 > storageWidth 64
    check(!outOfCrop.validate(), "裁剪原点越界被拒绝");

    Image oddCrop = image;
    oddCrop.cropLeft = 1;
    check(!oddCrop.validate(), "奇数裁剪原点被拒绝");
}

void testIdentity() {
    std::printf("身份判定\n");
    Image a = makeLinear(PixelFormat::rgba8, 64, 32);
    Image b = a;  // 同一个 lease
    check(sameIdentity(a, b), "同一块分配被认成同一块");

    // fd 的数值会被回收：同一个 fd、不同的 lease，必须认成两块。
    Image recycled = makeLinear(PixelFormat::rgba8, 64, 32);
    recycled.fd = a.fd;
    check(!sameIdentity(a, recycled),
          "fd 相同但 lease 不同被认成两块（fd 会被回收）");

    // 每一个参与导入的描述字段都要比。少比一项，缓存就会交出装着别人内容的纹理。
    const struct {
        const char* name;
        void (*mutate)(Image&);
    } mutations[] = {
        {"width", [](Image& x) { x.width -= 1; }},
        {"height", [](Image& x) { x.height -= 1; }},
        {"strideBytes", [](Image& x) { x.strideBytes += 4; }},
        {"storageHeight", [](Image& x) { x.storageHeight += 1; }},
        {"sizeBytes", [](Image& x) { x.sizeBytes += 1; }},
        {"format", [](Image& x) { x.format = PixelFormat::nv12; }},
        {"storageWidth", [](Image& x) { x.storageWidth += 16; }},
        {"cropLeft", [](Image& x) { x.cropLeft += 2; }},
        {"cropTop", [](Image& x) { x.cropTop += 2; }},
        {"fd", [](Image& x) { x.fd += 1; }},
    };
    for (const auto& mutation : mutations) {
        Image changed = a;
        mutation.mutate(changed);
        check(!sameIdentity(a, changed),
              std::string("改动 ") + mutation.name + " 之后不再是同一块");
    }

    Image noLease = a;
    noLease.lease.reset();
    check(!sameIdentity(a, noLease), "没有 lease 的不与任何块相同");
    check(!sameIdentity(noLease, noLease), "两个都没有 lease 时也不相同");
}

}  // namespace

int main() {
    testLinear();
    testAfbc();
    testIdentity();
    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
