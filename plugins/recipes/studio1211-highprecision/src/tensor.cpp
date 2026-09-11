#include "pano/recipes/highprecision/tensor.hpp"

#include <cmath>
#include <limits>

namespace pano::recipes::highprecision {
namespace {

bool isFourChannel8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        (descriptor.channels == ChannelOrder::bgra ||
         descriptor.channels == ChannelOrder::rgba);
}

}  // namespace

Result<std::vector<float>> packTensor(const platforms::host::ImageSpan& image,
                                      bool alphaMask) {
    if (Status ok = image.validate(); !ok) return std::move(ok).error();
    if (!isFourChannel8(image.descriptor)) {
        return makeError(domain::core, ErrorCode::unsupported,
                         "HighPrecision 的张量打包只接 BGRA8 或 RGBA8");
    }
    const std::size_t width = image.descriptor.width;
    const std::size_t height = image.descriptor.height;
    if (width > std::numeric_limits<std::size_t>::max() / height / 3U /
                    sizeof(float)) {
        return makeError(domain::core, ErrorCode::outOfBounds,
                         "HighPrecision 的张量尺寸溢出");
    }
    const std::size_t plane = width * height;
    std::vector<float> output(plane * 3U);

    // **系数先窄成 float 再参与运算。**
    //
    // 原生把 `2/255` 这个 double 交给 OpenCV 的 8u→32f 转换，那一步先把它窄成
    // float。用 double 一路算到底再转 float，末位会不同——而那不会报错。
    const float scale = alphaMask ? static_cast<float>(1.0 / 255.0)
                                  : static_cast<float>(2.0 / 255.0);
    for (std::size_t y = 0; y < height; ++y) {
        const std::uint8_t* row = image.row(y);
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < 3U; ++c) {
                const std::size_t component =
                    alphaMask ? 3U
                              : platforms::host::channelIndex(
                                    image.descriptor.channels, c);
                const auto value = static_cast<float>(row[x * 4U + component]);
                // **≥ 8 个像素走 fma，更小走分开的乘加。**
                //
                // 原生的 out-of-place SIMD 循环会把最后八个值重算一遍，所以
                // 没有标量余数分支；fma 不做中间舍入，与"先乘后加"差一个 ulp。
                // `volatile` 是为了挡住编译器把那两步合成 fma。
                if (!alphaMask && plane >= 8U) {
                    output[c * plane + y * width + x] =
                        std::fma(value, scale, -1.0F);
                } else {
                    volatile float scaled = value * scale;
                    output[c * plane + y * width + x] =
                        alphaMask ? scaled : scaled - 1.0F;
                }
            }
        }
    }
    return output;
}

Result<platforms::host::ImageBuffer> unpackTensor(
    const std::vector<float>& tensor, std::size_t width, std::size_t height,
    ChannelOrder order) {
    if (order != ChannelOrder::bgra && order != ChannelOrder::rgba) {
        return makeError(domain::core, ErrorCode::unsupported,
                         "HighPrecision 的输出只支持 BGRA8 或 RGBA8");
    }
    if (width == 0U || height == 0U) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "HighPrecision 的输出尺寸不能为零");
    }
    if (width > std::numeric_limits<std::size_t>::max() / height / 3U /
                    sizeof(float)) {
        return makeError(domain::core, ErrorCode::outOfBounds,
                         "HighPrecision 的输出张量尺寸溢出");
    }
    const std::size_t plane = width * height;
    // 原生的 SIMD 核没有有界的余数处理。不满 8 个的输入在产品里不会出现——
    // 如实拒绝比补一个产品没有的余数分支诚实。
    if (plane % 8U != 0U) {
        return makeError(domain::core, ErrorCode::unsupported,
                         "HighPrecision 的原生输出要求像素数是 8 的倍数");
    }
    if (tensor.size() != plane * 3U) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "HighPrecision 的输出张量形状不符");
    }

    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = order;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    auto image = platforms::host::ImageBuffer::allocate(descriptor);
    if (!image) return std::move(image).error();

    for (std::size_t index = 0; index < plane; ++index) {
        const std::size_t y = index / width;
        const std::size_t x = index % width;
        std::uint8_t* row = image.value().row(y);
        for (std::size_t c = 0; c < 3U; ++c) {
            // **截断 + uint32 饱和 + 取低字节，不是 clamp 到 [0,255]。**
            //
            // 原生是 FMUL / FADD / FRINTZ / FCVTZU / XTN / XTN：越界的值按
            // uint32 饱和之后取低字节，于是 300 不会变成 255。写成 clamp 会
            // 在过曝的像素上给出不同的结果，而那不会报错。
            volatile float product = tensor[c * plane + index] * 127.5F;
            const float value = product + 127.5F;
            const std::uint32_t integer = !(value > 0.0F) ? 0U
                : value >= 4294967296.0F
                    ? std::numeric_limits<std::uint32_t>::max()
                    : static_cast<std::uint32_t>(value);
            row[x * 4U + platforms::host::channelIndex(order, c)] =
                static_cast<std::uint8_t>(integer);
        }
        row[x * 4U + 3U] = 255U;
    }
    return image;
}

}  // namespace pano::recipes::highprecision
