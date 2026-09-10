#include "pano/recipes/studio1211/seam.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

// 浮点收缩在**源文件级别**关闭，与旧实现一致。
//
// 这条不能只靠 CMake 的 COMPILE_OPTIONS：pragma 跟着源文件走，文件被挪到
// 别的 target 里也仍然有效。迁移时漏掉它，代价场会与参考实现差一个 ulp
// ——接缝随之在等代价的区域里选到相邻的一行。
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace pano::recipes::studio1211 {
namespace {

constexpr std::size_t kMaxInt32 =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

bool productOverflows(std::size_t a, std::size_t b) noexcept {
    return a != 0 && b > std::numeric_limits<std::size_t>::max() / a;
}

Error invalidArgument(const char* what) {
    return makeError(domain::contracts, ErrorCode::invalidArgument, what);
}

}  // namespace

Result<std::vector<std::int32_t>> findHorizontalSeam(
    const std::vector<float>& cost, std::size_t width, std::size_t height,
    float stepPenalty) {
    if (width == 0 || height == 0 || productOverflows(width, height) ||
        cost.size() != width * height || !std::isfinite(stepPenalty) ||
        stepPenalty < 0.0F || height > kMaxInt32) {
        return invalidArgument("水平接缝的代价矩阵或步进惩罚非法");
    }
    for (float value : cost) {
        if (!std::isfinite(value)) {
            return invalidArgument("代价矩阵含非有限值");
        }
    }

    std::vector<float> previous(height);
    std::vector<float> current(height);
    std::vector<std::int8_t> direction(width * height, 0);
    for (std::size_t y = 0; y < height; ++y) previous[y] = cost[y * width];

    for (std::size_t x = 1; x < width; ++x) {
        for (std::size_t y = 0; y < height; ++y) {
            float best = previous[y];
            std::int8_t move = 0;
            if (y == 0) {
                // 顶边：只有向下一个前驱，平局保持当前行。
                if (height > 1 && previous[1] + stepPenalty < best) {
                    best = previous[1] + stepPenalty;
                    move = 1;
                }
            } else if (y + 1 == height) {
                // 底边：这里用 `<=`，平局时改选上方。这与其余分支不同，
                // 是参考实现的行为，不是笔误。
                const float candidate = previous[y - 1] + stepPenalty;
                if (candidate <= best) {
                    best = candidate;
                    move = -1;
                }
            } else {
                const float up = previous[y - 1] + stepPenalty;
                if (up < best) {
                    best = up;
                    move = -1;
                }
                const float down = previous[y + 1] + stepPenalty;
                if (down < best) {
                    best = down;
                    move = 1;
                }
            }
            current[y] = cost[y * width + x] + best;
            direction[x * height + y] = move;
        }
        previous.swap(current);
    }

    std::size_t bestRow = 0;
    for (std::size_t y = 1; y < height; ++y) {
        if (previous[y] < previous[bestRow]) bestRow = y;
    }
    std::vector<std::int32_t> seam(width, 0);
    seam[width - 1] = static_cast<std::int32_t>(bestRow);
    for (std::size_t x = width - 1; x > 0; --x) {
        const std::int8_t move = direction[x * height + bestRow];
        bestRow = static_cast<std::size_t>(
            static_cast<std::ptrdiff_t>(bestRow) + move);
        seam[x - 1] = static_cast<std::int32_t>(bestRow);
    }
    return seam;
}

Result<std::vector<std::int32_t>> upscaleSeamPrecise(
    const std::vector<std::int32_t>& seam, std::size_t sourceWidth,
    std::size_t sourceHeight, std::size_t destinationWidth,
    std::size_t destinationHeight) {
    if (sourceWidth == 0 || sourceHeight == 0 || destinationWidth == 0 ||
        destinationHeight == 0 || seam.size() != sourceWidth ||
        sourceWidth > kMaxInt32 || sourceHeight > kMaxInt32 ||
        destinationWidth > kMaxInt32 || destinationHeight > kMaxInt32) {
        return invalidArgument("接缝放大的尺寸非法");
    }
    for (std::int32_t row : seam) {
        if (row < 0 || static_cast<std::size_t>(row) >= sourceHeight) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "源接缝的行号超出其网格");
        }
    }

    const float horizontalScale = static_cast<float>(destinationWidth) /
        static_cast<float>(sourceWidth);
    const float verticalScale = static_cast<float>(destinationHeight) /
        static_cast<float>(sourceHeight);
    const float finalSourceX = static_cast<float>(sourceWidth - 1);
    const auto finalDestinationY =
        static_cast<std::int32_t>(destinationHeight - 1);

    std::vector<std::int32_t> output(destinationWidth, 0);
    for (std::size_t x = 0; x < destinationWidth; ++x) {
        // 半像素偏移来自像素中心约定；省掉它接缝会整体偏移半像素。
        const float sourceX = std::clamp(
            (static_cast<float>(x) + 0.5F) / horizontalScale - 0.5F, 0.0F,
            finalSourceX);
        const auto first = static_cast<std::int32_t>(std::floor(sourceX));
        const std::int32_t second =
            std::min(first + 1, static_cast<std::int32_t>(sourceWidth - 1));
        const float fraction = sourceX - static_cast<float>(first);
        const float interpolated = std::fma(
            1.0F - fraction,
            static_cast<float>(seam[static_cast<std::size_t>(first)]),
            fraction * static_cast<float>(seam[static_cast<std::size_t>(second)]));
        const float destinationY =
            std::fma(interpolated + 0.5F, verticalScale, -0.5F);
        output[x] = std::clamp(
            static_cast<std::int32_t>(std::round(destinationY)),
            std::int32_t{0}, finalDestinationY);
    }
    return output;
}

Result<std::vector<std::int32_t>> upscaleAiSeamToBuffer(
    const std::vector<std::int32_t>& seam, std::size_t destinationWidth,
    std::size_t destinationHeight) {
    if (destinationWidth == 0 || destinationHeight == 0 ||
        destinationWidth > kMaxInt32 || destinationHeight > kMaxInt32) {
        return invalidArgument("AI 接缝缓冲尺寸非法");
    }
    // 参考实现：缺失或长度不为 120 的接缝退化为中心行的直线接缝，
    // 而不是让整帧失败——AI 推理可能没有产出接缝。
    if (seam.size() != 120) {
        return std::vector<std::int32_t>(
            destinationWidth,
            static_cast<std::int32_t>(destinationHeight / 2));
    }
    return upscaleSeamPrecise(seam, 120, 48, destinationWidth,
                              destinationHeight);
}

}  // namespace pano::recipes::studio1211
