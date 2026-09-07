#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <CommonCrypto/CommonDigest.h>
#include "panostitchkit/seam.hpp"
#include "../tests/dynamic_seam_fixture.hpp"

// 研究专用：直接调用 DJI Studio 1.2.11 的 FastHorizontalSeamFinder，
// 生成可提交到测试中的动态接缝 golden。本文件不参与发布库构建。
namespace mcv {

class Mat {
public:
    Mat();
    Mat(int rows, int columns, int type, void* data, std::size_t step);
    ~Mat();

private:
    alignas(8) std::uint8_t storage_[96];
};

}  // namespace mcv

class FastHorizontalSeamFinder {
public:
    FastHorizontalSeamFinder(int crop_y0,
                             int crop_y1,
                             int seam_width,
                             int seam_height);

    void computeCroppedResizedSeam(
        const mcv::Mat& upper_to_lower,
        const mcv::Mat& lower_to_upper,
        const mcv::Mat& upper_mask,
        const mcv::Mat& lower_mask,
        std::vector<int>& seam,
        mcv::Mat& cost,
        float first_weight,
        float center_weight,
        float bad_flow_penalty,
        float temporal_weight,
        int temporal_radius,
        int bad_mask_dilation,
        float step_penalty,
        float invalid_cost,
        int temporal_step_limit,
        float first_percent,
        float second_percent,
        int mode);

    void resetTemporalState();

private:
    // arm64 构造函数访问到 this+0x248；研究对象只需保留 ABI 空间。
    alignas(8) std::uint8_t storage_[0x250];
};

namespace {

struct MatLayout {
    std::int32_t flags;
    std::int32_t dims;
    std::int32_t rows;
    std::int32_t columns;
    std::uint8_t* data;
    const std::uint8_t* data_start;
    const std::uint8_t* data_end;
    const std::uint8_t* data_limit;
    void* allocator;
    void* allocation;
    const std::int32_t* size;
    const std::size_t* step;
    std::size_t step_buffer[2];
};

static_assert(sizeof(MatLayout) == 96, "mcv::Mat ABI 尺寸不匹配");

std::uint64_t fnv1a64(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ULL;
    }
    return hash;
}

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void verify(const std::string& path, const char* expected) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "Reference binary missing");
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    unsigned char digest[32];
    CC_SHA256(bytes.data(), static_cast<CC_LONG>(bytes.size()), digest);
    std::ostringstream sha;
    for (auto byte : digest)
        sha << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
    require(sha.str() == expected, "Reference SHA256 mismatch");
}
using dynamic_seam_fixture::fillFixture;

void printRun(int fixture,
              float bad_flow_penalty,
              FastHorizontalSeamFinder* finder,
              panostitchkit::DjiDynamicSeamFinder* local, std::ostream& golden) {
    constexpr int width = 480;
    constexpr int height = 48;
    std::vector<float> upper(static_cast<std::size_t>(width * height * 2));
    std::vector<float> lower(upper.size());
    std::vector<std::uint8_t> upper_mask(
        static_cast<std::size_t>(width * height));
    std::vector<std::uint8_t> lower_mask(upper_mask.size());
    fillFixture(&upper, &lower, &upper_mask, &lower_mask,
                width, height, fixture);

    mcv::Mat upper_mat(height, width, 13, upper.data(),
                       static_cast<std::size_t>(width * 2 * sizeof(float)));
    mcv::Mat lower_mat(height, width, 13, lower.data(),
                       static_cast<std::size_t>(width * 2 * sizeof(float)));
    mcv::Mat upper_mask_mat(height, width, 0, upper_mask.data(), width);
    mcv::Mat lower_mask_mat(height, width, 0, lower_mask.data(), width);
    std::vector<int> seam;
    mcv::Mat cost;
    finder->computeCroppedResizedSeam(
        upper_mat, lower_mat, upper_mask_mat, lower_mask_mat, seam, cost,
        0.5F, 0.15F, bad_flow_penalty, 5.0F, 1, 2,
        0.1F, 1000000.0F,
        5, 85.0F, 85.0F, 1);

    const auto& layout = reinterpret_cast<const MatLayout&>(cost);
    std::vector<float> packed_cost;
    if (layout.data != nullptr && layout.rows > 0 && layout.columns > 0 &&
        layout.step != nullptr) {
        packed_cost.resize(static_cast<std::size_t>(
            layout.rows * layout.columns));
        for (int y = 0; y < layout.rows; ++y) {
            const auto* row = reinterpret_cast<const float*>(
                layout.data + static_cast<std::size_t>(y) * layout.step[0]);
            std::copy_n(row, layout.columns,
                        packed_cost.data() +
                            static_cast<std::size_t>(y * layout.columns));
        }
    }

    auto result = local->compute(
        {upper.data(), width, height, width * 2},
        {lower.data(), width, height, width * 2},
        {upper_mask.data(), width, height, width},
        {lower_mask.data(), width, height, width});
    require(result.ok(), "Local seam computation failed");
    require(layout.rows == 36 && layout.columns == 120 &&
            result.value().cost.size() == packed_cost.size(), "Cost shape mismatch");
    require(result.value().seam_y == seam, "Seam mismatch");
    require(std::memcmp(result.value().cost.data(), packed_cost.data(),
                        packed_cost.size() * sizeof(float)) == 0,
            "Cost bit mismatch");
    golden << "{UINT64_C(0x" << std::hex
           << fnv1a64(seam.data(), seam.size() * sizeof(int))
           << "), UINT64_C(0x"
           << fnv1a64(packed_cost.data(), packed_cost.size() * sizeof(float))
           << ")},\n";
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc == 2, "Output golden header required");
    const std::string root = "/Applications/DJI Studio.app/Contents/Frameworks/";
    verify(root + "DualStitcher.framework/Versions/A/DualStitcher",
           "b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");
    verify(root + "openmcv2.framework/openmcv2",
           "0818142f4e161afb316638b638504a56dc4ee5606a3b6b2eb65d0f4801bf0ce2");
    std::ostringstream golden;
    golden << "// DJI Studio 1.2.11 build 28782, arm64 native cost and seam.\n"
              "#pragma once\n#include <cstdint>\nnamespace dynamic_seam_fixture {\n"
              "inline constexpr std::uint64_t hashes[][2] = {\n";
    FastHorizontalSeamFinder finder(6, 42, 120, 36);
    panostitchkit::DjiDynamicSeamFinder local;
    printRun(0, 6, &finder, &local, golden);
    finder.resetTemporalState();
    local.resetTemporalState();
    printRun(1, 6, &finder, &local, golden);
    printRun(1, 6, &finder, &local, golden);
    FastHorizontalSeamFinder no_bad_penalty(6, 42, 120, 36);
    panostitchkit::DynamicSeamOptions options;
    options.bad_flow_penalty = 0;
    panostitchkit::DjiDynamicSeamFinder local_no_bad_penalty(options);
    printRun(1, 0, &no_bad_penalty, &local_no_bad_penalty, golden);
    FastHorizontalSeamFinder changed_frame(6, 42, 120, 36);
    panostitchkit::DjiDynamicSeamFinder local_changed_frame;
    printRun(1, 6, &changed_frame, &local_changed_frame, golden);
    printRun(2, 6, &changed_frame, &local_changed_frame, golden);
    golden << "};\n}\n";
    std::ofstream out(argv[1]);
    out << golden.str();
    out.close();
    require(bool(out), "Golden write failed");
    std::cout << "frames=6 compared_cost_floats=25920 compared_seam_integers=720 bit_mismatches=0\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
