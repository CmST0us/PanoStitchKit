// 迁移等价性对照：从已合成的 Studio 视图矩阵到正式渲染器要的那个 float 矩阵。
//
// 这一步只有收窄与两次乘法，但它是**逐帧驱动走的那条**：`composeGlobalRotation`
// 从 D 与 E 开始、自己算 `D*E` 与基变换；驱动那边 `composeStudioViewMatrix` 已经
// 算过一次了，`D*E` 的收窄顺序是契约（先窄到 float 再用 FMA 相乘），让它在两处各算
// 一遍就是留两份可以分叉的事实。所以新链需要这个入口，而它必须与旧的
// `makeDjiOsmo360GlobalRotation` 逐位相同。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "panostitchkit/eis_frame_matrices.hpp"
#include "panostitchkit/eis_global_render.hpp"

#include "pano/recipes/studio1211/global_rotation.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

bool sameFloat(float a, float b) {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

// 逐项不同、非对称、行列式非零的矩阵。对称或近奇异的矩阵会让"某一处转置了"
// 或"两次乘法接反了"都不可观测。
std::array<double, 9> makeStudio(double seed) {
    return {{0.8 + seed, -0.31 + 0.1 * seed, 0.52,
             0.27, 0.91 - seed, -0.18 + 0.05 * seed,
             -0.43 + 0.02 * seed, 0.16, 0.88 + 0.3 * seed}};
}

}  // namespace

int main() {
    std::printf("Osmo 360 全局旋转矩阵的迁移对照\n");

    std::size_t compared = 0;
    for (const double seed : {0.0, 0.17, -0.23, 1.4}) {
        panostitchkit::DjiEisRuntimeFrameMatrices runtime;
        runtime.studio_view.row_major = makeStudio(seed);
        recipe::EisRuntimeMatrix3 studio;
        studio.rowMajor = runtime.studio_view.row_major;

        // 用户旋转也扫两种：默认单位，以及一个真的旋转——它在**最左边**，
        // 接到右边去不会报错，画面会绕着另一个点转。
        for (unsigned which = 0; which < 2U; ++which) {
            panostitchkit::DjiEisGlobalRotation3 legacyUser;
            recipe::GlobalRotation3 user;
            if (which == 1U) {
                const std::array<float, 9> values{{0.0F, -1.0F, 0.0F,
                                                   1.0F, 0.0F, 0.0F,
                                                   0.0F, 0.0F, 1.0F}};
                legacyUser.values = values;
                user.values = values;
            }
            auto want = panostitchkit::makeDjiOsmo360GlobalRotation(runtime,
                                                                    legacyUser);
            auto got = recipe::makeOsmo360GlobalRotation(studio, user);
            const std::string label =
                "seed " + std::to_string(seed) + " user " +
                std::to_string(which);
            check(want.ok() == got.operator bool(), label + "：成败判断一致");
            if (!want.ok() || !got) continue;
            bool same = true;
            for (std::size_t index = 0; index < 9U; ++index) {
                if (!sameFloat(want.value().values[index],
                               got.value().values[index])) {
                    same = false;
                }
            }
            check(same, label + "：九个元素逐位一致");
            ++compared;
            // 非空性：结果不是单位矩阵，也不是输入本身——否则上面那条在
            // "两边都什么都没做"时也成立。
            const std::array<float, 9> identity{{1.0F, 0.0F, 0.0F,
                                                 0.0F, 1.0F, 0.0F,
                                                 0.0F, 0.0F, 1.0F}};
            check(got.value().values != identity, label + "：结果不是单位矩阵");
        }
    }
    check(compared == 8U, "四组 seed × 两种用户旋转全部比过");

    // 用户旋转确实在最左边：换一个用户旋转，结果必须变。
    {
        recipe::EisRuntimeMatrix3 studio;
        studio.rowMajor = makeStudio(0.31);
        recipe::GlobalRotation3 flipped;
        flipped.values = {{-1.0F, 0.0F, 0.0F,
                           0.0F, -1.0F, 0.0F,
                           0.0F, 0.0F, 1.0F}};
        auto plain = recipe::makeOsmo360GlobalRotation(studio);
        auto turned = recipe::makeOsmo360GlobalRotation(studio, flipped);
        check(plain.hasValue() && turned.hasValue(), "两种都算得出");
        if (plain && turned) {
            check(plain.value().values != turned.value().values,
                  "换用户旋转之后结果不同");
        }
    }

    // ---- 拒绝：与旧实现在同一处拒绝 ----
    {
        const auto bothRefuse = [&](std::array<double, 9> values,
                                    const std::string& what) {
            panostitchkit::DjiEisRuntimeFrameMatrices runtime;
            runtime.studio_view.row_major = values;
            recipe::EisRuntimeMatrix3 studio;
            studio.rowMajor = values;
            const bool legacy =
                panostitchkit::makeDjiOsmo360GlobalRotation(runtime).ok();
            const bool current =
                recipe::makeOsmo360GlobalRotation(studio).operator bool();
            check(!legacy && !current, what);
        };
        auto nan = makeStudio(0.0);
        nan[4] = std::numeric_limits<double>::quiet_NaN();
        bothRefuse(nan, "含 NaN 的两边都拒绝");
        auto huge = makeStudio(0.0);
        // **超出 float 范围但仍是有限的 double。** 这一档是收窄检查唯一能独立拦住
        // 的：`isFiniteNonDegenerate` 看的是收窄之后的值，而饱和成 inf 之后它也会
        // 拒——但那时报出来的理由是"已经退化"，而不是"收窄不了"。
        huge[0] = 1.0e300;
        bothRefuse(huge, "超出 float 范围的两边都拒绝");
        bothRefuse({}, "全零（退化）的两边都拒绝");
        // 正向对照：正常的那一份两边都接受。
        panostitchkit::DjiEisRuntimeFrameMatrices runtime;
        runtime.studio_view.row_major = makeStudio(0.0);
        recipe::EisRuntimeMatrix3 studio;
        studio.rowMajor = runtime.studio_view.row_major;
        check(panostitchkit::makeDjiOsmo360GlobalRotation(runtime).ok() &&
                  recipe::makeOsmo360GlobalRotation(studio).operator bool(),
              "正常的那一份两边都接受");
    }

    if (failures == 0) {
        std::printf("  与旧实现逐位一致\n");
    }
    return failures == 0 ? 0 : 1;
}
