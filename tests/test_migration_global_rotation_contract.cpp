// 迁移等价性对照：全局旋转的合法性判据与尺寸补全。
//
// 这条判据在旧实现里是 `gpu_stage_validation` 的共享函数；新树里一度被三个
// provider 各抄了一遍（行列式两份、结构体四份，默认值还不一致——host 默认单位
// 阵，Metal/GLES 默认全零，而全零是退化的）。现在收进 contracts，三个后端共用。
//
// 对照扫的是**判据本身**：什么样的矩阵被接受、尺寸为 0 时补成什么。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string>

#include "gpu_stage_validation.hpp"

#include "pano/contracts/global_rotation.hpp"

namespace {

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

}  // namespace

int main() {
    std::printf("全局旋转判据的迁移对照\n");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct Case {
        const char* name;
        std::array<float, 9> values;
    };
    const Case matrices[] = {
        {"单位阵", {1, 0, 0, 0, 1, 0, 0, 0, 1}},
        {"全零（退化）", {0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {"一行为零（退化）", {1, 0, 0, 0, 1, 0, 0, 0, 0}},
        {"两行相同（退化）", {1, 0, 0, 1, 0, 0, 0, 0, 1}},
        {"绕 Z 转 90°", {0, -1, 0, 1, 0, 0, 0, 0, 1}},
        {"带缩放（合法：不查正交性）", {2, 0, 0, 0, 0.5F, 0, 0, 0, 3}},
        {"行列式刚好在阈值之下", {1e-3F, 0, 0, 0, 1e-3F, 0, 0, 0, 1e-3F}},
        {"行列式刚好在阈值之上", {1e-2F, 0, 0, 0, 1e-2F, 0, 0, 0, 1e-2F}},
        {"含 NaN", {1, 0, 0, 0, nan, 0, 0, 0, 1}},
        {"含 Inf", {1, 0, 0, 0, inf, 0, 0, 0, 1}},
        {"元素有限但行列式溢出", {1e20F, 0, 0, 0, 1e20F, 0, 0, 0, 1e20F}},
    };
    struct Size {
        std::size_t inputWidth;
        std::size_t inputHeight;
        std::size_t outputWidth;
        std::size_t outputHeight;
    };
    const Size sizes[] = {
        {1920, 960, 0, 0},
        {1920, 960, 3840, 1920},
        {1920, 960, 0, 1920},
        {0, 960, 0, 0},
        {1920, 0, 0, 0},
        {1920, 960, std::size_t{1} << 33, 0},
        {std::size_t{1} << 33, 960, 0, 0},
    };

    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::set<std::size_t> filledWidths;
    for (const Case& matrix : matrices) {
        for (const Size& size : sizes) {
            panostitchkit::DjiEisGlobalRotation3 legacyRotation;
            legacyRotation.values = matrix.values;
            pano::GlobalRotation3 rotation;
            rotation.values = matrix.values;

            std::size_t legacyWidth = size.outputWidth;
            std::size_t legacyHeight = size.outputHeight;
            std::size_t width = size.outputWidth;
            std::size_t height = size.outputHeight;
            const bool want =
                panostitchkit::internal::validateGpuGlobalRotationDimensions(
                    "test", size.inputWidth, size.inputHeight, legacyRotation,
                    legacyWidth, legacyHeight)
                    .ok();
            const bool got = static_cast<bool>(pano::validateGlobalRotation(
                rotation, size.inputWidth, size.inputHeight, width, height));
            const std::string label =
                std::string(matrix.name) + " / " +
                std::to_string(size.inputWidth) + "x" +
                std::to_string(size.inputHeight) + "→" +
                std::to_string(size.outputWidth) + "x" +
                std::to_string(size.outputHeight);
            check(want == got, label + "：接受/拒绝一致");
            // **尺寸是就地补全的，失败时也要比。** 旧实现在拒绝之前就把 0 填成
            // 输入尺寸了，新实现必须在同一时机做同样的事，否则调用方在错误路径
            // 上拿到的尺寸不同。
            check(legacyWidth == width && legacyHeight == height,
                  label + "：补全后的输出尺寸一致");
            if (got) {
                ++accepted;
                filledWidths.insert(width);
            } else {
                ++rejected;
            }
        }
    }
    std::printf("    接受 %zu 组、拒绝 %zu 组\n", accepted, rejected);
    // 非空性：两边都拒绝也算"一致"，所以必须证明真的有走通的组合，
    // 而且补全确实产生过不止一种宽度。
    check(accepted >= 8U, "有足够多的组合被接受");
    check(rejected >= 8U, "也有足够多的组合被拒绝");
    check(filledWidths.size() >= 2U, "补全后的宽度出现过不止一种");

    // 默认构造必须是**合法的单位阵**：Metal/GLES 此前默认全零，那是退化的。
    {
        pano::GlobalRotation3 identity;
        std::size_t width = 0;
        std::size_t height = 0;
        check(static_cast<bool>(
                  pano::validateGlobalRotation(identity, 1920, 960, width, height)),
              "默认构造的旋转是合法的");
        check(width == 1920U && height == 960U, "默认构造下尺寸补成输入尺寸");
        check(pano::finiteNonDegenerateRotation(identity.values),
              "默认构造的旋转非退化");
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
