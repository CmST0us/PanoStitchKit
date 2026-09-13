#include <cstdio>
#include <random>
#include <vector>
#include "pano/recipes/highprecision/prepare.hpp"

// Independent direct 5x5 integer oracle, including odd sizes and padded rows.
int reflect(int coordinate, int size) {
    while (coordinate < 0 || coordinate >= size) {
        if (coordinate < 0) coordinate = -coordinate;
        if (coordinate >= size) coordinate = 2 * size - 2 - coordinate;
    }
    return coordinate;
}

int main() {
    using namespace pano;
    std::mt19937 random(1211);
    constexpr unsigned weight[] = {1, 4, 6, 4, 1};
    for (int height = 2; height <= 25; ++height) for (int width = 2; width <= 35; ++width) {
        for (auto order : {ChannelOrder::bgra, ChannelOrder::rgba}) {
            ImageDescriptor descriptor;
            descriptor.width = width;
            descriptor.height = height;
            descriptor.channels = order;
            descriptor.sample = SampleType::unorm8;
            descriptor.bitsPerSample = 8;
            descriptor.hasAlpha = true;
            descriptor.validRegion = Rect{0, 0, static_cast<unsigned>(width), static_cast<unsigned>(height)};
            const std::size_t stride = width * 4U + 11U;
            std::vector<std::uint8_t> pixels(stride * height);
            for (auto& byte : pixels) byte = static_cast<std::uint8_t>(random());
            auto result = recipes::highprecision::downsamplePyramid({pixels.data(), stride, descriptor});
            if (!result) return 1;
            for (int y = 0; y < height / 2; ++y) for (int x = 0; x < width / 2; ++x) {
                for (int c = 0; c < 4; ++c) {
                    unsigned sum = 0;
                    for (int ky = -2; ky <= 2; ++ky) for (int kx = -2; kx <= 2; ++kx) {
                        sum += weight[ky + 2] * weight[kx + 2] *
                            pixels[reflect(y * 2 + ky, height) * stride + reflect(x * 2 + kx, width) * 4 + c];
                    }
                    if (result.value().row(y)[x * 4 + c] != ((sum + 128) >> 8)) {
                        std::printf("pyramid mismatch %dx%d (%d,%d,%d)\n", width, height, x, y, c);
                        return 1;
                    }
                }
            }
        }
    }
    std::puts("pyramid direct-convolution oracle passed");
}
