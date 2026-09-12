#pragma once

// 图像语义与原生存储分开描述。
//
// 逻辑尺寸、像素类型、颜色学属于图像；tiling、stride、原生格式属于存储。
// 把两者混在一个结构里，会得到"宽高位深都一样所以能直连"这种错误结论——
// P010 与 NV15 就是反例：同样是 10 bit、同样的宽高，前者用 16 位容器承载
// 一个样本，后者把 4 个 10 bit 分量打包进 5 字节，两者不能互换。

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "pano/contracts/resource.hpp"

namespace pano {

// 单个分量的数值类型。位深单列，因为 10 bit 样本可以放在 16 位容器里。
enum class SampleType : std::uint8_t {
    unorm8,
    unorm16,
    float16,
    float32,
};

// 分量排列。名字按内存中的字节顺序，不按某个平台的习惯叫法。
enum class ChannelOrder : std::uint8_t {
    r,
    rg,
    rgb,
    rgba,
    bgra,
    // 亮度 + 交错色度，色度平面独立。
    yuv420SemiPlanar,
};

// 颜色学。四项分别声明，不用一个"色彩空间"枚举打包——BT.709 的 primaries
// 配 linear transfer 是合法组合，把它们绑死会让线性光工作域无法表达。
struct ColorSpec {
    enum class Primaries : std::uint8_t { unspecified, bt709, bt2020, p3 };
    enum class Transfer : std::uint8_t {
        unspecified,
        // 线性光。混合与补偿是否在线性域进行必须显式标注。
        linear,
        bt709,
        pq,
        hlg,
        sRgb,
    };
    // YCbCr→RGB 的矩阵。
    //
    // `bt601` 在这里**不是**为了支持 SD 素材：它是因为有硬件真的按它转，而契约
    // 表达不了那件事。RK3588 的 RGA 在 YUV→RGB 方向上把色彩空间字段写在了源通道
    // 上（那个字段属于目的通道），于是被静默忽略，转换回落到 BT.601——见 ROADMAP
    // 的 D-6。枚举里没有这一项的时候，那个 provider 只能接受一份写着 bt709 的
    // 请求然后交出 BT.601 的像素，**而且无法如实拒绝**。
    enum class Matrix : std::uint8_t {
        unspecified,
        identity,
        bt601,
        bt709,
        bt2020Ncl,
    };
    enum class Range : std::uint8_t { unspecified, limited, full };

    Primaries primaries = Primaries::unspecified;
    Transfer transfer = Transfer::unspecified;
    Matrix matrix = Matrix::unspecified;
    Range range = Range::unspecified;

    friend bool operator==(const ColorSpec&, const ColorSpec&) noexcept
        = default;
};

// 像素矩形。原点在左上，像素中心为 n + 0.5。
struct Rect {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;

    constexpr bool empty() const noexcept { return width == 0 || height == 0; }
    friend bool operator==(const Rect&, const Rect&) noexcept = default;
};

// 图像的逻辑描述。这里没有地址、没有 stride、没有原生格式枚举。
struct ImageDescriptor {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    SampleType sample = SampleType::unorm8;
    ChannelOrder channels = ChannelOrder::rgba;
    // 有效样本位深。unorm16 容器里的 10 bit 样本记 10，不是 16。
    std::uint8_t bitsPerSample = 8;
    bool hasAlpha = false;
    // 有效区域。解码器给出的对齐尺寸大于有效区域时，二者不同。
    Rect validRegion;
    ColorSpec color;

    bool valid() const noexcept;
    // 有效区域是否落在图像内。
    bool validRegionInBounds() const noexcept;
    std::string describe() const;

    friend bool operator==(const ImageDescriptor&,
                           const ImageDescriptor&) noexcept = default;
};

// 一帧图像的存储。句柄是不透明的：它持有租约，不暴露原生对象。
// 纹理不必可字节寻址，Buffer 不必能作为 render target，因此两者是不同类型
// 而不是同一个"内存块"加几个标志位。
class ImageSurface {
public:
    ImageSurface() noexcept = default;
    ImageSurface(ImageDescriptor descriptor, ResourceLease lease) noexcept
        : descriptor_(std::move(descriptor)), lease_(std::move(lease)) {}

    bool valid() const noexcept {
        return descriptor_.valid() && lease_.valid();
    }
    const ImageDescriptor& descriptor() const noexcept { return descriptor_; }
    const ResourceLease& lease() const noexcept { return lease_; }
    ResourceDomainID domain() const noexcept { return lease_.domain(); }
    // 像素何时可读。持有句柄不等于可以读。
    const Completion& ready() const noexcept { return lease_.ready(); }

private:
    ImageDescriptor descriptor_;
    ResourceLease lease_;
};

// 一次有效的 host 映射所产生的线性视图。它的生存期就是映射的作用域：
// 析构即 unmap。缓存一致性由 adapter 负责，与设备任务是否完成无关。
class MappedImageView {
public:
    struct Plane {
        std::uint8_t* data = nullptr;
        std::size_t rowStride = 0;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
    };

    virtual ~MappedImageView() = default;

    virtual std::size_t planeCount() const noexcept = 0;
    virtual Result<Plane> plane(std::size_t index) const = 0;
    virtual const ImageDescriptor& descriptor() const noexcept = 0;
};


// 每像素字节数。**只对交错排列的格式有意义**，平面格式返回 0。
//
// 它在 Contracts 里而不是在某个 provider 里：主机、Metal、GLES 三个域的分配器
// 都要按描述算字节（预算是按字节比的），而这件事完全由描述符决定，与域无关。
// 各自抄一份的那天，三份会各自漂移——而"字节算错了"表现出来的是行错位，
// 不是一条错误。
constexpr std::size_t bytesPerPixel(SampleType sample,
                                    ChannelOrder order) noexcept {
    std::size_t channels = 0;
    switch (order) {
        case ChannelOrder::r: channels = 1; break;
        case ChannelOrder::rg: channels = 2; break;
        case ChannelOrder::rgb: channels = 3; break;
        case ChannelOrder::rgba:
        case ChannelOrder::bgra: channels = 4; break;
        // 平面格式没有单一的"每像素字节数"。
        case ChannelOrder::yuv420SemiPlanar: return 0;
    }
    switch (sample) {
        case SampleType::unorm8: return channels;
        case SampleType::unorm16:
        case SampleType::float16: return channels * 2;
        case SampleType::float32: return channels * 4;
    }
    return 0;
}

// 一张面**紧密排列**时的字节数。平面格式按各平面之和算。
//
// 它和 `bytesPerPixel` 一样在 Contracts 里，理由更强一层：算这个数的地方有**四
// 处**——主机池、Metal 池、Metal 的分配器，以及计划编译器的预算——而这件事完全由
// 描述符决定。四份各写一遍的那天，四份会各自漂移；而"字节算错了"表现出来的不是
// 一条说得清的错误，是行错位，或者一条不该出现的拒绝（半平面曾经因此被 Metal 的
// 分配器拒掉，而池明明装得下）。
//
// **返回 0 表示这个描述符没有紧密排列的字节数**：不认识的格式，或者 4:2:0
// 半平面的高度是奇数——色度是半高，奇数没有唯一的取整方式，而各处取整不一致的
// 后果是最后一行错位。调用方据此如实拒绝，不要拿 0 继续算。
constexpr std::uint64_t imageByteSize(const ImageDescriptor& descriptor) noexcept {
    if (descriptor.channels == ChannelOrder::yuv420SemiPlanar) {
        // 容器宽度由 `sample` 说，`bitsPerSample` 说的是有效位深：P010 是
        // unorm16 里的 10 bit，NV12 是 unorm8 里的 8 bit。
        std::uint64_t sampleBytes = 0;
        switch (descriptor.sample) {
            case SampleType::unorm8: sampleBytes = 1; break;
            case SampleType::unorm16: sampleBytes = 2; break;
            case SampleType::float16:
            case SampleType::float32: return 0;
        }
        if (descriptor.height % 2U != 0U) return 0;
        // 色度一行是 W/2 个样本对，字节数与亮度一行相同。
        const std::uint64_t lumaRow =
            static_cast<std::uint64_t>(descriptor.width) * sampleBytes;
        return lumaRow * descriptor.height + lumaRow * (descriptor.height / 2U);
    }
    const std::uint64_t perPixel =
        bytesPerPixel(descriptor.sample, descriptor.channels);
    if (perPixel == 0) return 0;
    return static_cast<std::uint64_t>(descriptor.width) * descriptor.height *
        perPixel;
}

}  // namespace pano
