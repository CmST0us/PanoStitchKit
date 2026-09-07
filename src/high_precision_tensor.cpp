#include "panostitchkit/high_precision_tensor.hpp"
#include <cmath>
#include <limits>
namespace panostitchkit {
Result<std::vector<float>> packDjiHighPrecisionTensor(ConstImageView image, bool alpha_mask) {
    auto status = image.validate();
    if (!status) return status;
    if (image.format != PixelFormat::bgra8 && image.format != PixelFormat::rgba8)
        return Status::error(ErrorCode::unsupported, "HighPrecision tensor packing requires BGRA8 or RGBA8");
    if (image.width > std::numeric_limits<std::size_t>::max() / image.height / 3 / sizeof(float))
        return Status::error(ErrorCode::out_of_bounds, "HighPrecision tensor size overflow");
    const auto plane = image.width * image.height;
    std::vector<float> output(plane * 3);
    // Native passes double 2/255 and 1/255 to OpenCV, whose 8u->32f
    // conversion narrows the scale to float before arithmetic.
    // cv::split produces contiguous planes. For >=8 values the native
    // out-of-place SIMD loop also reprocesses the last eight values, so there
    // is no scalar remainder. Smaller planes use separate multiply/add.
    const float scale = alpha_mask ? float(1.0 / 255.0) : float(2.0 / 255.0);
    for (std::size_t y = 0; y < image.height; ++y) {
        const auto* row = image.data + y * image.row_stride;
        for (std::size_t x = 0; x < image.width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto value = float(row[x * 4 + (alpha_mask ? 3 : logicalChannelIndex(image.format, c))]);
                if (!alpha_mask && plane >= 8) {
                    output[c * plane + y * image.width + x] = std::fma(value, scale, -1.0f);
                } else {
                    volatile float scaled = value * scale;
                    output[c * plane + y * image.width + x] = alpha_mask ? scaled : scaled - 1.0f;
                }
            }
    }
    return output;
}
Result<Image> unpackDjiHighPrecisionTensor(const std::vector<float>& tensor,
    std::size_t width, std::size_t height, PixelFormat format) {
    if (format != PixelFormat::bgra8 && format != PixelFormat::rgba8)
        return Status::error(ErrorCode::unsupported, "HighPrecision output requires BGRA8 or RGBA8");
    if (width == 0 || height == 0)
        return Status::error(ErrorCode::invalid_argument, "HighPrecision output size must be nonzero");
    if (width > std::numeric_limits<std::size_t>::max() / height / 3 / sizeof(float))
        return Status::error(ErrorCode::out_of_bounds, "HighPrecision output tensor size overflow");
    const auto plane = width * height;
    if (plane % 8 != 0)
        return Status::error(ErrorCode::unsupported, "HighPrecision native output requires a multiple of eight pixels");
    if (tensor.size() != plane * 3)
        return Status::error(ErrorCode::invalid_argument, "HighPrecision output tensor shape mismatch");
    auto image = Image::allocate(width, height, format);
    if (!image) return image.status();
    for (std::size_t i = 0; i < plane; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            // Native FMUL then FADD, FRINTZ, FCVTZU, XTN, XTN.
            volatile float product = tensor[c * plane + i] * 127.5f;
            const float value = product + 127.5f;
            const std::uint32_t integer = !(value > 0.0f) ? 0U :
                value >= 4294967296.0f ? UINT32_MAX : static_cast<std::uint32_t>(value);
            image.value().pixels[i * 4 + logicalChannelIndex(format, c)] =
                static_cast<std::uint8_t>(integer);
        }
        image.value().pixels[i * 4 + 3] = 255;
    }
    return image;
}
}
