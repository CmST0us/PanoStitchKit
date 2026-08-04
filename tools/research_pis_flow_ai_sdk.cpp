// PISFlowAi 无依赖实现与 DJI MNN 运行时的研究对照工具。
// 本文件不加入正式构建系统。

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "panostitchkit/flow.hpp"

namespace {

void writeNchw(const panostitchkit::FlowField& flow,
               const std::string& path) {
    std::vector<float> output(flow.width * flow.height * 2);
    const std::size_t plane = flow.width * flow.height;
    for (std::size_t y = 0; y < flow.height; ++y) {
        for (std::size_t x = 0; x < flow.width; ++x) {
            const std::size_t source = y * flow.row_stride + x * 2;
            const std::size_t destination = y * flow.width + x;
            output[destination] = flow.values[source];
            output[plane + destination] = flow.values[source + 1];
        }
    }
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(output.data()),
               static_cast<std::streamsize>(output.size() * sizeof(float)));
}

void printStats(const panostitchkit::FlowField& flow) {
    float minimum = std::numeric_limits<float>::infinity();
    float maximum = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (float value : flow.values) {
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        sum += value;
    }
    std::cout << "min=" << minimum << " max=" << maximum
              << " mean=" << sum / static_cast<double>(flow.values.size())
              << '\n';
}

void compareNchw(const panostitchkit::FlowField& flow,
                 const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::vector<float> reference(flow.width * flow.height * 2);
    file.read(reinterpret_cast<char*>(reference.data()),
              static_cast<std::streamsize>(reference.size() * sizeof(float)));
    if (!file) {
        std::cerr << "无法读取参考输出 " << path << '\n';
        return;
    }
    double absolute_sum = 0.0;
    double square_sum = 0.0;
    float maximum = 0.0F;
    const std::size_t plane = flow.width * flow.height;
    for (std::size_t channel = 0; channel < 2; ++channel) {
        for (std::size_t y = 0; y < flow.height; ++y) {
            for (std::size_t x = 0; x < flow.width; ++x) {
                const float value = flow.values[
                    y * flow.row_stride + x * 2 + channel];
                const float difference = std::abs(
                    value - reference[channel * plane + y * flow.width + x]);
                maximum = std::max(maximum, difference);
                absolute_sum += difference;
                square_sum += static_cast<double>(difference) * difference;
            }
        }
    }
    std::cout << "max_abs=" << maximum
              << " mean_abs=" << absolute_sum / reference.size()
              << " rms=" << std::sqrt(square_sum / reference.size()) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const std::string prefix = argc > 1 ? argv[1] : "/private/tmp/flow_sdk";
    constexpr std::size_t width = panostitchkit::kDjiPisFlowAiInputWidth;
    constexpr std::size_t height = panostitchkit::kDjiPisFlowAiInputHeight;
    std::vector<std::uint8_t> first(width * height * 3, 0);
    std::vector<std::uint8_t> second(width * height * 3, 0);
    if (argc > 3 && std::string(argv[3]) == "byte") {
        const std::size_t plane = width * height;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = 0; x < width; ++x) {
                    const std::size_t nchw = channel * plane + y * width + x;
                    const std::size_t hwc = (y * width + x) * 3 + channel;
                    first[hwc] = static_cast<std::uint8_t>((nchw * 37) % 256);
                    second[hwc] = static_cast<std::uint8_t>(
                        (nchw * 37 + 53) % 256);
                }
            }
        }
    }
    const panostitchkit::ConstImageView first_view{
        first.data(), width, height, width * 3,
        panostitchkit::PixelFormat::rgb8};
    const panostitchkit::ConstImageView second_view{
        second.data(), width, height, width * 3,
        panostitchkit::PixelFormat::rgb8};
    auto result = panostitchkit::runDjiPisFlowAiModel(first_view, second_view);
    if (!result) {
        std::cerr << result.status().message << '\n';
        return 2;
    }
    printStats(result.value().first_to_second);
    printStats(result.value().second_to_first);
    writeNchw(result.value().first_to_second, prefix + "_first.bin");
    writeNchw(result.value().second_to_first, prefix + "_second.bin");
    if (argc > 2) {
        const std::string reference = argv[2];
        compareNchw(result.value().first_to_second,
                    reference + "_first.bin");
        compareNchw(result.value().second_to_first,
                    reference + "_second.bin");
    }
    return 0;
}
