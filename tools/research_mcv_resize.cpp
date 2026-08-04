#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// 仅用于调用 DJI Studio 随附的 openmcv2，核对 CV_8UC1/INTER_LINEAR
// 的逐字节舍入语义。这里按公开 ABI 只声明本探针需要的最小类型。
namespace mcv {

template <typename T>
struct Size_ {
    T width;
    T height;
};

using Size = Size_<int>;

class Mat {
public:
    Mat();
    Mat(int rows, int cols, int type, void* data, std::size_t step);
    ~Mat();

private:
    alignas(8) std::uint8_t storage_[96];
};

struct _InputArray {
    int flags = 0x01010000;
    int padding = 0;
    const void* object = nullptr;
    Size size{-1, -1};
};

struct _OutputArray {
    int flags = 0x02010000;
    int padding = 0;
    void* object = nullptr;
    Size size{-1, -1};
};

void resize(const _InputArray& source,
            const _OutputArray& destination,
            Size destination_size,
            double scale_x,
            double scale_y,
            int interpolation);

}  // namespace mcv

int main() {
    constexpr int source_width = 7;
    constexpr int source_height = 3;
    constexpr int destination_width = 11;
    constexpr int destination_height = 5;
    std::vector<std::uint8_t> source{
        0, 1, 2, 126, 127, 128, 255,
        3, 17, 63, 129, 191, 251, 254,
        255, 200, 130, 128, 127, 64, 0,
    };
    std::vector<std::uint8_t> destination(
        destination_width * destination_height, 0xa5);
    mcv::Mat source_mat(source_height, source_width, 0, source.data(),
                        source_width);
    mcv::Mat destination_mat(destination_height, destination_width, 0,
                             destination.data(), destination_width);
    const mcv::_InputArray input{0x01010000, 0, &source_mat, {-1, -1}};
    const mcv::_OutputArray output{
        0x02010000, 0, &destination_mat, {-1, -1}};
    mcv::resize(input, output,
                {destination_width, destination_height}, 0.0, 0.0, 1);
    int float_mismatches = 0;
    int fixed_mismatches = 0;
    int neon_mismatches = 0;
    for (int y = 0; y < destination_height; ++y) {
        const double raw_y = (static_cast<double>(y) + 0.5) *
                                 source_height / destination_height -
                             0.5;
        const double source_y = std::clamp(
            raw_y, 0.0, static_cast<double>(source_height - 1));
        const int y0 = static_cast<int>(std::floor(source_y));
        const int y1 = std::min(y0 + 1, source_height - 1);
        const double ty = source_y - y0;
        for (int x = 0; x < destination_width; ++x) {
            const double raw_x = (static_cast<double>(x) + 0.5) *
                                     source_width / destination_width -
                                 0.5;
            const double source_x = std::clamp(
                raw_x, 0.0, static_cast<double>(source_width - 1));
            const int x0 = static_cast<int>(std::floor(source_x));
            const int x1 = std::min(x0 + 1, source_width - 1);
            const double tx = source_x - x0;
            const double top = source[y0 * source_width + x0] * (1.0 - tx) +
                               source[y0 * source_width + x1] * tx;
            const double bottom =
                source[y1 * source_width + x0] * (1.0 - tx) +
                source[y1 * source_width + x1] * tx;
            const auto rounded = static_cast<std::uint8_t>(std::clamp(
                std::lrint(top * (1.0 - ty) + bottom * ty), 0L, 255L));
            if (rounded != destination[y * destination_width + x]) {
                ++float_mismatches;
                std::printf("float[%d,%d]=%u product=%u\n", y, x,
                            static_cast<unsigned>(rounded),
                            static_cast<unsigned>(
                                destination[y * destination_width + x]));
            }

            constexpr int coefficient_scale = 1 << 11;
            const float txf = static_cast<float>(tx);
            const float tyf = static_cast<float>(ty);
            const long alpha1 = std::lrintf(txf * coefficient_scale);
            const long alpha0 = std::lrintf((1.0F - txf) * coefficient_scale);
            const long beta1 = std::lrintf(tyf * coefficient_scale);
            const long beta0 = std::lrintf((1.0F - tyf) * coefficient_scale);
            const std::int64_t horizontal0 =
                source[y0 * source_width + x0] * alpha0 +
                source[y0 * source_width + x1] * alpha1;
            const std::int64_t horizontal1 =
                source[y1 * source_width + x0] * alpha0 +
                source[y1 * source_width + x1] * alpha1;
            const auto fixed = static_cast<std::uint8_t>(std::clamp(
                (horizontal0 * beta0 + horizontal1 * beta1 +
                 (std::int64_t{1} << 21)) >>
                    22,
                std::int64_t{0}, std::int64_t{255}));
            if (fixed != destination[y * destination_width + x]) {
                ++fixed_mismatches;
                std::printf("fixed[%d,%d]=%u product=%u tx=%.9f ty=%.9f\n",
                            y, x, static_cast<unsigned>(fixed),
                            static_cast<unsigned>(
                                destination[y * destination_width + x]),
                            tx, ty);
            }
            const std::int64_t neon0 =
                ((horizontal0 >> 4) * beta0) >> 16;
            const std::int64_t neon1 =
                ((horizontal1 >> 4) * beta1) >> 16;
            const auto neon = static_cast<std::uint8_t>(std::clamp(
                (neon0 + neon1 + 2) >> 2,
                std::int64_t{0}, std::int64_t{255}));
            if (neon != destination[y * destination_width + x] && x < 8) {
                ++neon_mismatches;
                std::printf("neon[%d,%d]=%u product=%u\n", y, x,
                            static_cast<unsigned>(neon),
                            static_cast<unsigned>(
                                destination[y * destination_width + x]));
            }
        }
    }
    std::printf("float_mismatches=%d fixed_mismatches=%d "
                "neon_mismatches=%d\n",
                float_mismatches, fixed_mismatches, neon_mismatches);
    for (int y = 0; y < destination_height; ++y) {
        for (int x = 0; x < destination_width; ++x) {
            std::printf("%s%u", x == 0 ? "" : ",",
                        static_cast<unsigned>(
                            destination[y * destination_width + x]));
        }
        std::putchar('\n');
    }
    return 0;
}
