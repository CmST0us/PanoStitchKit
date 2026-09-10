#pragma once
#include <cstdint>
#include <vector>
namespace ordinary_coreml_fixture {
inline std::vector<float> input(unsigned eye, unsigned trial) {
    std::vector<float> values(3 * 96 * 960);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>((i * (17 + eye * 6) + eye * 29 + trial * 71) % 256);
    return values;
}
inline std::uint64_t hash(const std::vector<std::uint16_t>& values) {
    std::uint64_t h = UINT64_C(14695981039346656037);
    for (auto v : values) {
        h = (h ^ (v & 255U)) * UINT64_C(1099511628211);
        h = (h ^ (v >> 8U)) * UINT64_C(1099511628211);
    }
    return h;
}
}  // namespace ordinary_coreml_fixture
