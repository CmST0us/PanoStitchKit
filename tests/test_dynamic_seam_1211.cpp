#include "panostitchkit/seam.hpp"
#include "fixtures/dynamic_seam_fixture.hpp"
#include "fixtures/dynamic_seam_1211_golden.hpp"
#include "fixtures/ai_seam_upscale_fixture.hpp"
#include "fixtures/ai_seam_upscale_golden.hpp"
#include <iostream>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <string>
#endif

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
template<class T> std::uint64_t hash(const std::vector<T>& values) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(values.data());
    std::uint64_t result = 1469598103934665603ULL;
    for (std::size_t i = 0; i < values.size() * sizeof(T); ++i) {
        result ^= bytes[i];
        result *= 1099511628211ULL;
    }
    return result;
}
void run(panostitchkit::DjiDynamicSeamFinder& finder, int fixture, unsigned index) {
    constexpr unsigned width = 480, height = 48;
    std::vector<float> upper(width * height * 2), lower(upper.size());
    std::vector<std::uint8_t> upper_mask(width * height), lower_mask(upper_mask.size());
    dynamic_seam_fixture::fillFixture(&upper, &lower, &upper_mask, &lower_mask,
                                    width, height, fixture);
    const auto old_upper = upper, old_lower = lower;
    const auto old_upper_mask = upper_mask, old_lower_mask = lower_mask;
    auto result = finder.compute(
        {upper.data(), width, height, width * 2},
        {lower.data(), width, height, width * 2},
        {upper_mask.data(), width, height, width},
        {lower_mask.data(), width, height, width});
    require(result.ok(), "Computation failed");
    require(result.value().cost_width == 120 && result.value().cost_height == 36 &&
            result.value().cost.size() == 4320 && result.value().seam_y.size() == 120,
            "Shape mismatch");
    require(hash(result.value().seam_y) == dynamic_seam_fixture::hashes[index][0],
            "Native seam golden mismatch");
    require(hash(result.value().cost) == dynamic_seam_fixture::hashes[index][1],
            "Native cost golden mismatch");
    require(upper == old_upper && lower == old_lower && upper_mask == old_upper_mask &&
            lower_mask == old_lower_mask, "Input mutated");
}
}
int main() try {
    panostitchkit::DjiDynamicSeamFinder finder;
    run(finder, 0, 0);
    finder.resetTemporalState();
    require(finder.previousSmallSeam().empty(), "Reset failed");
    run(finder, 1, 1);
    run(finder, 1, 2);
    panostitchkit::DynamicSeamOptions options;
    options.bad_flow_penalty = 0;
    panostitchkit::DjiDynamicSeamFinder no_penalty(options), changed;
    run(no_penalty, 1, 3);
    run(changed, 1, 4);
    run(changed, 2, 5);
    for (unsigned trial = 0; trial < 8; ++trial) {
        for (unsigned shape = 0; shape < 8; ++shape) {
            const auto input = ai_seam_upscale_fixture::seam(trial);
            auto scaled = panostitchkit::upscaleDjiAiSeamToBuffer(input,
                ai_seam_upscale_fixture::widths[shape], ai_seam_upscale_fixture::heights[shape]);
            require(scaled.ok(), "Seam buffer upscale failed");
            require(ai_seam_upscale_fixture::hash(scaled.value()) ==
                ai_seam_upscale_fixture::hashes[trial][shape], "Native seam buffer changed");
        }
    }
    require(!panostitchkit::upscaleDjiAiSeamToBuffer({}, 0, 48), "Zero width accepted");
    require(!panostitchkit::upscaleDjiAiSeamToBuffer({}, 120, 0), "Zero height accepted");
    require(!panostitchkit::upscaleDjiAiSeamToBuffer(std::vector<std::int32_t>(120, 48), 960, 96),
            "Out-of-range seam accepted");
#ifdef __APPLE__
    for (std::uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const std::string path = _dyld_get_image_name(i);
        require(path.find("DJI Studio.app") == std::string::npos &&
                path.find("DualStitcher.framework") == std::string::npos &&
                path.find("openmcv2.framework") == std::string::npos,
                "Private runtime loaded");
    }
#endif
    std::cout << "6 native seam/cost maps and 64 seam buffer goldens passed without DJI runtime\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
