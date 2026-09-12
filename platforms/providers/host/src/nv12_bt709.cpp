#include "pano/platforms/host/nv12_bt709.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include "pano/core/half.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(message));
}

// half 位型 → [0,1] 的查表。NaN 记 0。
//
// 查表而不是逐点算：旧实现就是查表，而**查表本身是契约的一部分**——它把 NaN
// 与超范围值的处理钉在一个地方，逐点算很容易在某一路漏掉一个 clamp。
const std::array<float, 65536>& sampleTable() {
    static const std::array<float, 65536> table = [] {
        std::array<float, 65536> values{};
        for (std::size_t index = 0; index < values.size(); ++index) {
            const float value =
                decodeBinary16(static_cast<std::uint16_t>(index));
            values[index] = std::isnan(value) ? 0.0F : std::clamp(value, 0.0F, 1.0F);
        }
        return values;
    }();
    return table;
}

// 正数的 half-up 量化再 clamp，逐字取自旧实现的 `code()`。
std::uint8_t code(float value, int low, int high) noexcept {
    return static_cast<std::uint8_t>(
        std::clamp(static_cast<int>(std::floor(value + 0.5F)), low, high));
}

}  // namespace

Status Nv12Image::validate() const {
    if (width == 0U || height == 0U) {
        return invalid("NV12 图像的尺寸为空");
    }
    if (width % 2U != 0U || height % 2U != 0U) {
        return invalid("NV12 的宽高必须是偶数（4:2:0）");
    }
    if (lumaRowStride < width || chromaRowStride < width) {
        return invalid("NV12 的行跨度小于一行的字节数");
    }
    const std::size_t lumaNeeded =
        lumaRowStride * (static_cast<std::size_t>(height) - 1U) + width;
    const std::size_t chromaNeeded =
        chromaRowStride * (static_cast<std::size_t>(height) / 2U - 1U) + width;
    if (luma.size() < lumaNeeded || chroma.size() < chromaNeeded) {
        return invalid("NV12 的平面字节数不够一整帧");
    }
    return success();
}

Status convertRgba16FloatToNv12(const ConstRgba16FloatImage& input,
                                const Nv12Image& output) {
    if (Status ok = input.validate(); !ok) return ok;
    if (Status ok = output.validate(); !ok) return ok;
    if (input.width != output.width || input.height != output.height) {
        return invalid("NV12 转换的输入与输出尺寸不一致");
    }
    if (input.width % 2U != 0U || input.height % 2U != 0U) {
        return invalid("NV12 转换的宽高必须是偶数（4:2:0）");
    }

    const std::array<float, 65536>& table = sampleTable();
    const std::size_t inputStrideWords = input.rowStrideBytes / sizeof(std::uint16_t);
    // 逐 2×2 块。行并行按**块行**切，否则两条线程会写同一个色度对。
    parallelForRows(output.height / 2U, [&](std::size_t begin, std::size_t end) {
        for (std::size_t block = begin; block < end; ++block) {
            const std::size_t y = block * 2U;
            for (std::size_t x = 0; x < output.width; x += 2U) {
                float cb = 0.0F;
                float cr = 0.0F;
                for (unsigned dy = 0; dy < 2U; ++dy) {
                    for (unsigned dx = 0; dx < 2U; ++dx) {
                        const std::uint16_t* pixel = input.data.data() +
                            (y + dy) * inputStrideWords + (x + dx) * 4U;
                        const float red = table[pixel[0]];
                        const float green = table[pixel[1]];
                        const float blue = table[pixel[2]];
                        const float luma = 0.2126F * red + 0.7152F * green +
                            0.0722F * blue;
                        output.luma[(y + dy) * output.lumaRowStride + x + dx] =
                            code(16.0F + 219.0F * luma, 16, 235);
                        cb += (blue - luma) * (1.0F / 1.8556F);
                        cr += (red - luma) * (1.0F / 1.5748F);
                    }
                }
                std::uint8_t* pair = output.chroma.data() +
                    block * output.chromaRowStride + x;
                pair[0] = code(128.0F + 56.0F * cb, 16, 240);
                pair[1] = code(128.0F + 56.0F * cr, 16, 240);
            }
        }
    });
    return success();
}

}  // namespace pano::platforms::host
