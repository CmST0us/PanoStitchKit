// 图像契约：位深与容器分开、有效区域受约束、颜色学显式、格式不因宽高
// 相同就可互换。

#include <iostream>

#include "pano/contracts/image.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

ImageDescriptor rgba16Float(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::float16;
    descriptor.channels = ChannelOrder::rgba;
    descriptor.bitsPerSample = 16;
    descriptor.hasAlpha = true;
    return descriptor;
}

void testSampleDepthVersusContainer() {
    // P010：10 bit 样本装在 16 位容器里，合法。
    ImageDescriptor p010;
    p010.width = 3840;
    p010.height = 1920;
    p010.sample = SampleType::unorm16;
    p010.channels = ChannelOrder::yuv420SemiPlanar;
    p010.bitsPerSample = 10;
    CHECK(p010.valid());

    // 有效位深不能超过容器。
    ImageDescriptor impossible = p010;
    impossible.bitsPerSample = 18;
    CHECK(!impossible.valid());

    // 位深为零不是"默认"，是缺失。
    ImageDescriptor missing = p010;
    missing.bitsPerSample = 0;
    CHECK(!missing.valid());
}

void testP010AndNv15AreNotInterchangeable() {
    // 两者宽高相同、位深相同、都是 4:2:0，但存储完全不同：P010 用 16 位
    // 容器承载一个样本，NV15 把 4 个 10 bit 分量打包进 5 字节。描述符必须
    // 能把它们区分开，否则"能直连"的判断就没有依据。
    ImageDescriptor p010;
    p010.width = 3840;
    p010.height = 1920;
    p010.sample = SampleType::unorm16;
    p010.channels = ChannelOrder::yuv420SemiPlanar;
    p010.bitsPerSample = 10;

    ImageDescriptor nv15 = p010;
    // NV15 的打包属于原生布局，不属于逻辑图像描述——它由 layout token
    // 承载。因此逻辑描述相同的两幅图，仍可能因布局不同而无法直连。
    CHECK(p010 == nv15);

    const NativeLayoutToken p010_layout{"test.codec", 0x1010};
    const NativeLayoutToken nv15_layout{"test.codec", 0x1015};
    CHECK(p010_layout != nv15_layout);
    // 不同 producer 的 token 即使 payload 相同也不视为同一布局。
    CHECK(NativeLayoutToken("a", 1) != NativeLayoutToken("b", 1));
    CHECK(NativeLayoutToken{}.linear());
    CHECK(!p010_layout.linear());
}

void testValidRegion() {
    ImageDescriptor descriptor = rgba16Float(3840, 1920);
    CHECK(descriptor.valid());

    // 解码器给出的对齐尺寸大于有效区域是常见情况。
    descriptor.validRegion = Rect{0, 0, 3840, 1080};
    CHECK(descriptor.valid());

    // 有效区域越界必须被拒绝，而不是在采样时静默读到别的行。
    descriptor.validRegion = Rect{0, 0, 3840, 2000};
    CHECK(!descriptor.valid());
    descriptor.validRegion = Rect{3839, 0, 2, 10};
    CHECK(!descriptor.valid());
}

void testColorIsExplicit() {
    ImageDescriptor linear = rgba16Float(64, 64);
    linear.color.transfer = ColorSpec::Transfer::linear;
    linear.color.primaries = ColorSpec::Primaries::bt709;

    ImageDescriptor encoded = rgba16Float(64, 64);
    encoded.color.transfer = ColorSpec::Transfer::bt709;
    encoded.color.primaries = ColorSpec::Primaries::bt709;

    // 同样是 RGBA16Float、同样的 primaries，是否处在线性光域必须能区分：
    // 在错误的域里做混合会得到系统性偏色。
    CHECK(!(linear == encoded));
    CHECK(linear.describe().find("linear-light") != std::string::npos);
    CHECK(encoded.describe().find("linear-light") == std::string::npos);

    // 未指定不是某个默认值，它就是未指定。
    CHECK(ImageDescriptor{}.color.transfer == ColorSpec::Transfer::unspecified);
}

void testSurfaceRequiresBothDescriptorAndLease() {
    ImageSurface empty;
    CHECK(!empty.valid());
    // 描述符合法但没有租约时，surface 仍然无效：没有存储的图像不是图像。
    ImageSurface without_lease{rgba16Float(64, 64), ResourceLease{}};
    CHECK(!without_lease.valid());
    // 默认 Completion 表示"无需等待"，用于纯 CPU 的同步结果。
    CHECK(empty.ready().ready());
}

}  // namespace

int main() {
    testSampleDepthVersusContainer();
    testP010AndNv15AreNotInterchangeable();
    testValidRegion();
    testColorIsExplicit();
    testSurfaceRequiresBothDescriptorAndLease();

    if (failures != 0) {
        std::cerr << failures << " image assertion(s) failed\n";
        return 1;
    }
    std::cout << "image contracts passed\n";
    return 0;
}
