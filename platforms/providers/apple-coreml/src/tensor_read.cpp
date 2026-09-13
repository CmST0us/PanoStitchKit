#include "tensor_read.hpp"

#include "pano/platforms/apple/coreml.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "pano/core/half.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pano::platforms::apple::detail {
namespace {

bool readRun(const void* source, bool half, std::size_t offset,
             std::span<float> output) {
    if (!half) {
        std::memcpy(output.data(), static_cast<const float*>(source) + offset,
                    output.size_bytes());
    } else {
        const auto* input = static_cast<const std::uint16_t*>(source) + offset;
        std::size_t i = 0;
#if defined(__aarch64__)
        // Exact widening, including signed zero and subnormals. Four half words
        // are read at a time; the tail never reads padding or the next run.
        for (; i + 4 <= output.size(); i += 4) {
            vst1q_f32(output.data() + i,
                      vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(input + i))));
        }
#endif
        for (; i < output.size(); ++i) output[i] = decodeBinary16(input[i]);
    }
    return allFinite(output);
}

}  // namespace

bool allFinite(std::span<const float> values) {
    std::uint32_t nonFinite = 0;
    for (float value : values) {
        nonFinite |= (std::bit_cast<std::uint32_t>(value) & 0x7f800000U) == 0x7f800000U;
    }
    return nonFinite == 0;
}

bool readTensor(const void* source, bool half,
                std::span<const std::size_t> shape,
                std::span<const std::size_t> strides, std::span<float> output) {
    // Coalesce only the physically contiguous suffix. Singleton axes impose no
    // stride constraint. Padded rows become separate runs; transposed or fully
    // strided tensors retain the one-element fallback.
    std::size_t run = 1;
    std::size_t prefix = shape.size();
    while (prefix > 0) {
        const auto axis = prefix - 1;
        if (shape[axis] != 1 && strides[axis] != run) break;
        run *= shape[axis];
        --prefix;
    }
    std::vector<std::size_t> cursor(prefix, 0);
    for (std::size_t flat = 0; flat < output.size(); flat += run) {
        std::size_t offset = 0;
        for (std::size_t axis = 0; axis < prefix; ++axis) {
            offset += cursor[axis] * strides[axis];
        }
        if (!readRun(source, half, offset, output.subspan(flat, run))) return false;
        for (std::size_t axis = prefix; axis-- > 0;) {
            if (++cursor[axis] < shape[axis]) break;
            cursor[axis] = 0;
        }
    }
    return true;
}

}  // namespace pano::platforms::apple::detail

namespace pano::platforms::apple {
Result<std::vector<float>> CoreMlOutputView::copy() const {
    if (!data || !tensor || tensor->shape.empty() || strides.size() != tensor->shape.size())
        return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid tensor view");
    std::size_t count = 1, extent = 1;
    const std::size_t maximum = std::numeric_limits<std::size_t>::max() / sizeof(float);
    for (std::size_t i = 0; i < strides.size(); ++i) {
        if (!strides[i] || !tensor->shape[i])
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid tensor stride/shape");
        if (tensor->shape[i] > maximum / count ||
            (tensor->shape[i] - 1) > (maximum - extent) / strides[i])
            return makeError(domain::platform, ErrorCode::outOfBounds, "Tensor extent overflow");
        count *= tensor->shape[i];
        extent += (tensor->shape[i] - 1) * strides[i];
    }
    std::vector<float> values(count);
    if (!detail::readTensor(data, tensor->type == CoreMlDataType::float16, tensor->shape, strides,
                            values))
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "Non-finite model output: " + tensor->name);
    return values;
}
} // namespace pano::platforms::apple
