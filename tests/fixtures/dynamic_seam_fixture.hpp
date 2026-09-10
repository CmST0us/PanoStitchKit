#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
namespace dynamic_seam_fixture {
inline void fillFixture(std::vector<float>* upper,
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

}
