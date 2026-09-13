#include "pano/core/profile.hpp"
#include "pano/recipes/highprecision/prepare.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <climits>
#include <cmath>

#include "pano/recipes/highprecision/tensor.hpp"

namespace pano::recipes::highprecision {
namespace {

bool isFourChannel8(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        (descriptor.channels == ChannelOrder::bgra ||
         descriptor.channels == ChannelOrder::rgba);
}

ImageDescriptor resized(const ImageDescriptor& source, std::size_t width,
                        std::size_t height) {
    ImageDescriptor descriptor = source;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    return descriptor;
}

// BORDER_REFLECT_101：**不重复边缘像素**。坐标 -1 映射到 1，不是 0。
//
// 写成无符号的形式是有意的：尺寸可能很大，先转有符号再算会在 8K 之外溢出，
// 而溢出的下标不会报错，只会读到别的行。
std::size_t reflect101(std::size_t center, int offset, std::size_t size) {
    if (offset < 0) {
        const auto distance = static_cast<std::size_t>(-offset);
        return center >= distance ? center - distance
                                  : (distance - center) % (2U * (size - 1U));
    }
    const auto distance = static_cast<std::size_t>(offset);
    return distance < size - center
               ? center + distance
               : size - 2U - (distance - (size - center));
}

struct AreaTerm {
    std::size_t source = 0;
    float weight = 0.0F;
};
using AreaTable = std::vector<std::vector<AreaTerm>>;

// INTER_AREA 的权重表。逐字复刻 OpenCV 的构造顺序——1e-3 这个阈值、
// `cell` 取 min(scale, source-begin) 这一步都会改变边缘那一列的权重。
AreaTable areaTable(std::size_t source, std::size_t target) {
    const double scale = 1.0 / (static_cast<double>(target) /
                                static_cast<double>(source));
    AreaTable table(target);
    for (std::size_t d = 0; d < target; ++d) {
        // `volatile` 挡住编译器把乘法折进后面的加法——原生这一步是独立的。
        volatile double beginProduct = static_cast<double>(d) * scale;
        const double begin = beginProduct;
        const double end = begin + scale;
        // **这个 min 在本文件的输入域里恒等于 scale。**
        //
        // `resizeArea` 强制 target ≤ source，于是 begin 最大是
        // (T-1)·S/T = S − scale，`source − begin` 恒等于 scale。扫遍
        // 2 ≤ S < 400 的所有非整数比，零处有别。把它换成 `scale` 是一个
        // **等价变异**，没有输入能区分——不是测试漏了。
        //
        // 仍然保留，是因为它是 OpenCV 那份表的构造条件之一：哪天 target ≤
        // source 这条前提放松了（比如给放大也建表），它就开始承重。
        const double cell = std::min(scale, static_cast<double>(source) - begin);
        const auto last =
            std::min(static_cast<std::size_t>(std::floor(end)), source - 1U);
        const auto first =
            std::min(static_cast<std::size_t>(std::ceil(begin)), last);
        // **这条阈值同样区分不出来。**
        //
        // 它只在 `first − begin` 落在 (0, 1e-3] 时与 `> 0` 有别，而那种情形下
        // 差值是 ~1.8e-15（浮点乘法的末位），补出来的那一项权重约 1e-15/cell，
        // 加进去改变不了任何一个字节。扫到的边界尺寸（26→10、33→27 等）已经
        // 进了逐位对照，实测确认两种写法逐字节相同。
        //
        // 保留是因为它是 OpenCV 的判据：没有它，任何一个由浮点误差造出来的
        // 伪边界都会多出一项权重为 0 的读取。
        if (static_cast<double>(first) - begin > 1e-3) {
            table[d].push_back(
                {first - 1U,
                 static_cast<float>((static_cast<double>(first) - begin) / cell)});
        }
        for (std::size_t s = first; s < last; ++s) {
            table[d].push_back({s, static_cast<float>(1.0 / cell)});
        }
        if (end - static_cast<double>(last) > 1e-3) {
            table[d].push_back(
                {last, static_cast<float>(
                           std::min(std::min(end - static_cast<double>(last), 1.0),
                                    cell) /
                           cell)});
        }
    }
    return table;
}

// **banker's rounding**：.5 向偶数，不是 `+0.5` 截断。
//
// OpenCV 的 `cvRound` 就是这样。写成"看起来更合理"的 `+0.5` 会在恰好半数的
// 边界上差 1——那不会报错，只会让整幅图的某些像素偏一档。
std::uint8_t areaRound(float value) {
    if (value <= 0.0F) return 0U;
    if (value >= 255.0F) return 255U;
    const float low = std::floor(value);
    const float fraction = value - low;
    const auto integer = static_cast<unsigned>(low);
    return static_cast<std::uint8_t>(
        integer + (fraction > 0.5F || (fraction == 0.5F && (integer & 1U))));
}

}  // namespace

Result<platforms::host::ImageBuffer> downsamplePyramid(
    const platforms::host::ImageSpan& image) {
    ProfileScope profile("hp.downsamplePyramid");
    if (Status ok = image.validate(); !ok) return std::move(ok).error();
    if (!isFourChannel8(image.descriptor)) {
        return makeError(domain::core, ErrorCode::unsupported,
                         "HighPrecision 的金字塔下采样只接 BGRA8 或 RGBA8");
    }
    const std::size_t width = image.descriptor.width;
    const std::size_t height = image.descriptor.height;
    if (width < 2U || height < 2U) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "HighPrecision 的金字塔下采样要求两个维度都 ≥ 2");
    }
    auto output = platforms::host::ImageBuffer::allocate(
        resized(image.descriptor, width / 2U, height / 2U));
    if (!output) return output;

    // Separable integer [1,4,6,4,1] filter. Horizontal sums fit uint16;
    // retain all bits and round only after the vertical sum, as before.
    const std::size_t outWidth = width / 2U;
    const std::size_t rowElements = outWidth * 4U;
    std::vector<std::array<std::size_t, 5>> columns(outWidth);
    for (std::size_t x = 0; x < outWidth; ++x) {
        for (int k = -2; k <= 2; ++k) columns[x][k + 2] = reflect101(2U * x, k, width) * 4U;
    }
    std::array<std::vector<std::uint16_t>, 5> horizontal;
    std::array<std::size_t, 5> cached;
    cached.fill(std::numeric_limits<std::size_t>::max());
    for (auto& row : horizontal) row.resize(rowElements);
    for (std::size_t y = 0; y < output.value().descriptor.height; ++y) {
        std::array<const std::uint16_t*, 5> rows;
        for (int k = -2; k <= 2; ++k) {
            const auto sy = reflect101(2U * y, k, height);
            const auto slot = sy % 5U;
            if (cached[slot] != sy) {
                const auto* source = image.row(sy);
                auto* target = horizontal[slot].data();
                for (std::size_t x = 0; x < outWidth; ++x) {
                    const auto& col = columns[x];
                    for (std::size_t c = 0; c < 4U; ++c) {
                        target[x * 4U + c] = source[col[0] + c] + 4U * source[col[1] + c] +
                            6U * source[col[2] + c] + 4U * source[col[3] + c] + source[col[4] + c];
                    }
                }
                cached[slot] = sy;
            }
            rows[k + 2] = horizontal[slot].data();
        }
        auto* target = output.value().row(y);
        for (std::size_t i = 0; i < rowElements; ++i) {
            const unsigned sum = rows[0][i] + 4U * rows[1][i] + 6U * rows[2][i] +
                                 4U * rows[3][i] + rows[4][i];
            target[i] = static_cast<std::uint8_t>((sum + 128U) >> 8U);
        }
    }
    return output;
}

Result<platforms::host::ImageBuffer> resizeArea(
    const platforms::host::ImageSpan& image, std::size_t width,
    std::size_t height) {
    ProfileScope profile("hp.resizeArea");
    if (Status ok = image.validate(); !ok) return std::move(ok).error();
    if (!isFourChannel8(image.descriptor)) {
        return makeError(domain::core, ErrorCode::unsupported,
                         "HighPrecision 的 INTER_AREA 缩放需要四个字节通道");
    }
    const std::size_t sourceWidth = image.descriptor.width;
    const std::size_t sourceHeight = image.descriptor.height;
    if (width == 0U || height == 0U || width > sourceWidth ||
        height > sourceHeight) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "HighPrecision 的 INTER_AREA 只做非零的缩小");
    }
    if (sourceWidth > static_cast<std::size_t>(INT_MAX) / 4U ||
        sourceHeight > static_cast<std::size_t>(INT_MAX)) {
        return makeError(domain::core, ErrorCode::outOfBounds,
                         "HighPrecision 的 INTER_AREA 超出原生尺寸");
    }
    auto result = platforms::host::ImageBuffer::allocate(
        resized(image.descriptor, width, height));
    if (!result) return result;

    // **两条路，舍入不同。** 缩放比是整数时走整数累加；2×2 时还是
    // `(sum+2)>>2` 的定点写法。把它们合成一条浮点路径会在整数比上差一档。
    if (sourceWidth % width == 0U && sourceHeight % height == 0U) {
        const std::size_t sx = sourceWidth / width;
        const std::size_t sy = sourceHeight / height;
        if (sx > static_cast<std::size_t>(INT_MAX) / 255U / sy) {
            return makeError(domain::core, ErrorCode::outOfBounds,
                             "HighPrecision 的 INTER_AREA 整数累加溢出");
        }
        const float scale = 1.0F / static_cast<float>(sx * sy);
        for (std::size_t y = 0; y < height; ++y) {
            std::uint8_t* row = result.value().row(y);
            for (std::size_t x = 0; x < width; ++x) {
                for (unsigned c = 0; c < 4U; ++c) {
                    unsigned sum = 0U;
                    for (std::size_t iy = 0; iy < sy; ++iy) {
                        for (std::size_t ix = 0; ix < sx; ++ix) {
                            sum += image.row(y * sy + iy)[(x * sx + ix) * 4U + c];
                        }
                    }
                    row[x * 4U + c] = (sx == 2U && sy == 2U)
                        ? static_cast<std::uint8_t>((sum + 2U) >> 2U)
                        : areaRound(static_cast<float>(sum) * scale);
                }
            }
        }
        return result;
    }

    const AreaTable xt = areaTable(sourceWidth, width);
    const AreaTable yt = areaTable(sourceHeight, height);
    for (std::size_t y = 0; y < height; ++y) {
        std::uint8_t* row = result.value().row(y);
        for (std::size_t x = 0; x < width; ++x) {
            for (unsigned c = 0; c < 4U; ++c) {
                float sum = 0.0F;
                for (const AreaTerm& ay : yt[y]) {
                    float horizontal = 0.0F;
                    for (const AreaTerm& ax : xt[x]) {
                        // 每一次乘法都单独落一次——原生就是这个顺序，
                        // 让编译器把它们重组成 fma 会差末位。
                        volatile float product =
                            static_cast<float>(
                                image.row(ay.source)[ax.source * 4U + c]) *
                            ax.weight;
                        horizontal = horizontal + product;
                    }
                    volatile float product = horizontal * ay.weight;
                    sum = sum + product;
                }
                row[x * 4U + c] = areaRound(sum);
            }
        }
    }
    return result;
}

Result<PreparedImage> prepareImage(const platforms::host::ImageSpan& image) {
    ProfileScope profile("hp.prepareImage");
    if (Status ok = image.validate(); !ok) return std::move(ok).error();
    // 两级下采样撑不起来时如实拒绝——补一个产品没有的单级路径会让输出
    // 与产品不同，而那不会报错。
    if (image.descriptor.width < 1536U || image.descriptor.height < 192U) {
        return makeError(domain::core, ErrorCode::unsupported,
                         "HighPrecision 的输入小于它两级下采样的契约尺寸");
    }
    auto pyramid = downsamplePyramid(image);
    if (!pyramid) return std::move(pyramid).error();
    auto small = resizeArea(pyramid.value().span());
    if (!small) return std::move(small).error();
    auto color = packTensor(small.value().span());
    if (!color) return std::move(color).error();
    auto mask = packTensor(small.value().span(), /*alphaMask=*/true);
    if (!mask) return std::move(mask).error();
    return PreparedImage{std::move(small).value(), std::move(color).value(),
                         std::move(mask).value()};
}

}  // namespace pano::recipes::highprecision
