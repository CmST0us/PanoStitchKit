#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "panostitchkit/seam.hpp"

// 与 research_dynamic_seam_oracle.cpp 共用同一夹具，用来快速
// 比较无依赖实现和 DJI framework 的逐位输出。
namespace {

std::uint64_t fnv1a64(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ULL;
    }
    return hash;
}

void fillFixture(std::vector<float>* upper,
                 std::vector<float>* lower,
                 std::vector<std::uint8_t>* upper_mask,
                 std::vector<std::uint8_t>* lower_mask,
                 int width,
                 int height,
                 int fixture) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t pixel =
                static_cast<std::size_t>(y * width + x);
            const float wave = fixture == 2
                ? std::sin(static_cast<float>(x) * 0.061F + 0.4F) +
                      std::cos(static_cast<float>(y) * 0.21F - 0.6F)
                : std::sin(static_cast<float>(x) * 0.037F) +
                      std::cos(static_cast<float>(y) * 0.29F);
            (*upper)[pixel * 2] = fixture == 0
                ? 0.0F
                : wave * (fixture == 2 ? 1.1F : 0.75F) +
                      static_cast<float>(y - 24) * 0.07F;
            (*upper)[pixel * 2 + 1] = fixture == 0
                ? 0.0F
                : std::sin(static_cast<float>(
                      x + (fixture == 2 ? 3 * y : y)) * 0.051F) * 2.5F;
            (*lower)[pixel * 2] = fixture == 0
                ? 0.0F
                : -wave * (fixture == 2 ? 0.9F : 0.55F) +
                      static_cast<float>(24 - y) * 0.03F;
            (*lower)[pixel * 2 + 1] = fixture == 0
                ? 0.0F
                : -std::cos(static_cast<float>(
                      x - (fixture == 2 ? 2 * y : y)) * 0.043F) * 1.75F;

            std::uint8_t first_valid = 255;
            std::uint8_t second_valid = 255;
            if (fixture != 0) {
                const int first_edge = (fixture == 2 ? 10 : 8) +
                    (x / (fixture == 2 ? 29 : 37)) % 7;
                const int second_edge = (fixture == 2 ? 37 : 39) -
                    (x / (fixture == 2 ? 41 : 53)) % 6;
                first_valid = y < second_edge ? 255 : 0;
                second_valid = y >= first_edge ? 255 : 0;
                if ((x % 97) < 5 && y >= 20 && y <= 25) {
                    first_valid = 0;
                }
            }
            (*upper_mask)[pixel] = first_valid;
            (*lower_mask)[pixel] = second_valid;
        }
    }
}

void run(int fixture, panostitchkit::DjiDynamicSeamFinder* finder) {
    constexpr int width = 480;
    constexpr int height = 48;
    std::vector<float> upper(static_cast<std::size_t>(width * height * 2));
    std::vector<float> lower(upper.size());
    std::vector<std::uint8_t> upper_mask(
        static_cast<std::size_t>(width * height));
    std::vector<std::uint8_t> lower_mask(upper_mask.size());
    fillFixture(&upper, &lower, &upper_mask, &lower_mask,
                width, height, fixture);
    const panostitchkit::FlowFieldView upper_view{
        upper.data(), width, height, width * 2};
    const panostitchkit::FlowFieldView lower_view{
        lower.data(), width, height, width * 2};
    const panostitchkit::MaskView upper_mask_view{
        upper_mask.data(), width, height, width};
    const panostitchkit::MaskView lower_mask_view{
        lower_mask.data(), width, height, width};
    auto result = finder->compute(
        upper_view, lower_view, upper_mask_view, lower_mask_view);
    if (!result) {
        std::cerr << result.status().message << '\n';
        return;
    }
    const auto& value = result.value();
    std::cout << "fixture=" << fixture
              << " seam_hash=0x" << std::hex
              << fnv1a64(value.seam_y.data(),
                         value.seam_y.size() * sizeof(std::int32_t))
              << " cost_hash=0x"
              << fnv1a64(value.cost.data(),
                         value.cost.size() * sizeof(float))
              << std::dec << '\n';
    std::cout << "seam=";
    for (std::size_t index = 0;
         index < std::min<std::size_t>(value.seam_y.size(), 40); ++index) {
        std::cout << (index == 0 ? "" : ",") << value.seam_y[index];
    }
    std::cout << '\n';
    const auto minmax = std::minmax_element(
        value.cost.begin(), value.cost.end());
    const double sum = std::accumulate(
        value.cost.begin(), value.cost.end(), 0.0);
    std::cout << std::setprecision(10)
              << "cost_min=" << *minmax.first
              << " cost_max=" << *minmax.second
              << " cost_sum=" << sum << '\n';
    for (const std::size_t column : {
             std::size_t{0}, value.cost_width / 2,
             value.cost_width - 1}) {
        std::cout << "cost_column_" << column << '=';
        for (std::size_t row = 0; row < value.cost_height; ++row) {
            std::cout << (row == 0 ? "" : ",")
                      << value.cost[row * value.cost_width + column];
        }
        std::cout << '\n';
    }
}

}  // namespace

int main() {
    panostitchkit::DjiDynamicSeamFinder finder;
    run(0, &finder);
    finder.resetTemporalState();
    run(1, &finder);
    run(1, &finder);
    panostitchkit::DjiDynamicSeamFinder changed_frame;
    run(1, &changed_frame);
    run(2, &changed_frame);
    return 0;
}
