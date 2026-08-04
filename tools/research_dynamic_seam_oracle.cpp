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

// 研究专用：直接调用 DJI Studio 1.1.45 的 FastHorizontalSeamFinder，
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

void printRun(int fixture,
              float bad_flow_penalty,
              FastHorizontalSeamFinder* finder) {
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

    const auto seam_minmax = seam.empty()
        ? std::pair<int, int>{0, 0}
        : std::pair<int, int>{
              *std::min_element(seam.begin(), seam.end()),
              *std::max_element(seam.begin(), seam.end())};
    std::cout << "fixture=" << fixture
              << " bad_penalty=" << bad_flow_penalty
              << " seam_size=" << seam.size()
              << " seam_min=" << seam_minmax.first
              << " seam_max=" << seam_minmax.second
              << " seam_hash=0x" << std::hex
              << fnv1a64(seam.data(), seam.size() * sizeof(int))
              << std::dec << '\n';
    std::cout << "cost_rows=" << layout.rows
              << " cost_columns=" << layout.columns
              << " cost_type=" << (layout.flags & 0xfff)
              << " cost_hash=0x" << std::hex
              << fnv1a64(packed_cost.data(),
                         packed_cost.size() * sizeof(float))
              << std::dec << '\n';
    std::cout << "seam=";
    for (std::size_t index = 0;
         index < std::min<std::size_t>(seam.size(), 40); ++index) {
        std::cout << (index == 0 ? "" : ",") << seam[index];
    }
    std::cout << '\n';
    if (!packed_cost.empty()) {
        const auto minmax = std::minmax_element(
            packed_cost.begin(), packed_cost.end());
        const double sum = std::accumulate(
            packed_cost.begin(), packed_cost.end(), 0.0);
        std::cout << std::setprecision(10)
                  << "cost_min=" << *minmax.first
                  << " cost_max=" << *minmax.second
                  << " cost_sum=" << sum << '\n';
        for (const int column : {0, layout.columns / 2,
                                 layout.columns - 1}) {
            std::cout << "cost_column_" << column << '=';
            for (int row = 0; row < layout.rows; ++row) {
                std::cout << (row == 0 ? "" : ",")
                          << packed_cost[static_cast<std::size_t>(
                                 row * layout.columns + column)];
            }
            std::cout << '\n';
        }
    }
}

}  // namespace

int main() {
    FastHorizontalSeamFinder finder(6, 42, 120, 36);
    printRun(0, 6.0F, &finder);
    finder.resetTemporalState();
    printRun(1, 6.0F, &finder);
    // 不重置再跑一帧，同时捕获时序状态语义。
    printRun(1, 6.0F, &finder);
    FastHorizontalSeamFinder no_bad_penalty(6, 42, 120, 36);
    printRun(1, 0.0F, &no_bad_penalty);
    FastHorizontalSeamFinder changed_frame(6, 42, 120, 36);
    printRun(1, 6.0F, &changed_frame);
    printRun(2, 6.0F, &changed_frame);
    return 0;
}
