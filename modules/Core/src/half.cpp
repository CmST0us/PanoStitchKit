#include "pano/core/half.hpp"

#include <cmath>

namespace pano {
namespace {

Status validateSpans(std::span<const std::uint16_t> input,
                     std::span<std::uint16_t> output) {
    if (input.size() != output.size()) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "输入与输出样本数必须相同")
            .with("inputSamples", std::to_string(input.size()))
            .with("outputSamples", std::to_string(output.size()));
    }
    if (input.empty()) return success();
    if (input.data() == nullptr || output.data() == nullptr) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "非空转换需要有效指针");
    }
    // 完全相同是合法的原地转换；部分重叠不是。
    const std::uint16_t* inputBegin = input.data();
    const std::uint16_t* inputEnd = input.data() + input.size();
    const std::uint16_t* outputBegin = output.data();
    const std::uint16_t* outputEnd = output.data() + output.size();
    const bool identical = inputBegin == outputBegin;
    const bool overlapping = inputBegin < outputEnd && outputBegin < inputEnd;
    if (overlapping && !identical) {
        return makeError(domain::core, ErrorCode::invalidArgument,
                         "输入与输出部分重叠；只允许完全相同的原地转换");
    }
    return success();
}

}  // namespace

Status convertUnorm16ToBinary16(std::span<const std::uint16_t> input,
                                std::span<std::uint16_t> output) {
    Status valid = validateSpans(input, output);
    if (!valid) return valid;
    constexpr float kScale = 1.0F / 65535.0F;
    for (std::size_t index = 0; index < input.size(); ++index) {
        output[index] =
            encodeBinary16(static_cast<float>(input[index]) * kScale);
    }
    return success();
}

Status convertBinary16ToUnorm16(std::span<const std::uint16_t> input,
                                std::span<std::uint16_t> output) {
    Status valid = validateSpans(input, output);
    if (!valid) return valid;
    for (std::size_t index = 0; index < input.size(); ++index) {
        const float value = decodeBinary16(input[index]);
        // NaN 的所有比较都为假，因此这个顺序把 NaN 归到 0，与契约一致。
        if (!(value > 0.0F)) {
            output[index] = 0U;
        } else if (value >= 1.0F) {
            output[index] = 65535U;
        } else {
            output[index] = static_cast<std::uint16_t>(
                std::floor(value * 65535.0F + 0.5F));
        }
    }
    return success();
}

}  // namespace pano
