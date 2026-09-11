// 迁移等价性对照：EIS 运行时的视图矩阵与姿态采样。
//
// 两处数值顺序是契约：合成视图矩阵时 D·E 先收窄到 float 再 FMA、外面两次基变换
// 却是 double 从 +0 逐项累加；采样位置里行时间在 float 上连乘三次、周期与相位是
// 整数除法。混一种精度不会报错，只会落到另一对姿态之间、或让含零元素的那几项
// 翻符号。
//
// ## 能对照什么，不能对照什么
//
// `sampleDjiOq101EisAttitude` 是公开入口，直接逐位对照。
// `studioView` 在旧实现里是文件私有的，只能经由 `DjiOq101EisStabilizer::matrices()`
// 间接触及——而那要先让整个 stabilizer 初始化成功（完整标定 + 方向锚）。
// **这是一个写明的缺口**：视图矩阵的合成目前只由它自己的注释与这里的性质断言
// 约束（基变换是对合、零元素的符号保留），不是逐位对照。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/eis_stabilizer.hpp"
#include "panostitchkit/eis_frame_matrices.hpp"
#include "panostitchkit/video_metadata.hpp"

#include "pano/recipes/studio1211/eis_runtime.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

bool sameBits(double a, double b) {
    std::uint64_t x = 0;
    std::uint64_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

// 确定性伪随机，故意不是单位阵也不是正交阵——判据里不查正交性。
double noise(unsigned seed, unsigned salt) {
    unsigned h = seed * 2654435761U + salt * 40503U;
    h = (h ^ (h >> 15)) * 2246822519U;
    return double(h % 20001U) / 10000.0 - 1.0;
}

pano::Quaternion makeQuaternion(unsigned seed) {
    return pano::Quaternion{noise(seed, 1), noise(seed, 2), noise(seed, 3),
                            noise(seed, 4) + 1.4};
}

}  // namespace

int main() {
    std::printf("EIS 运行时的迁移对照\n");

    // ---- 视图矩阵：性质断言（见文件头，逐位对照够不到）----
    {
        // 基变换 C 是对合：`C·C = I`。用单位阵喂进去，出来的必须还是单位阵——
        // 这一条能挡住基变换写错或末尾转置漏掉。
        recipe::EisRotation3d identity;
        identity.values = {{1, 0, 0, 0, 1, 0, 0, 0, 1}};
        const auto composed = recipe::composeStudioViewMatrix(identity, identity);
        bool isIdentity = true;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                const double expected = row == column ? 1.0 : 0.0;
                if (composed(row, column) != expected) isIdentity = false;
            }
        }
        check(isIdentity, "单位阵经基变换往返后仍是单位阵");

        // D 与 E 的位置不能互换。**两个操作数都要非单位**——其中一个是单位阵时
        // `D·I = I·D = D`，两边本来就相等，这条断言第一版就是这么写错的。
        recipe::EisRotation3d upper;
        upper.values = {{1, 2, 3, 0, 1, 4, 0, 0, 1}};
        recipe::EisRotation3d lower;
        lower.values = {{1, 0, 0, 5, 1, 0, 6, 7, 1}};
        const auto a = recipe::composeStudioViewMatrix(upper, lower);
        const auto b = recipe::composeStudioViewMatrix(lower, upper);
        bool differs = false;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                if (a(row, column) != b(row, column)) differs = true;
            }
        }
        check(differs, "D 与 E 的位置不可交换（矩阵乘法不对易）");
    }

    // ---- 姿态采样：逐位对照 ----
    {
        std::size_t compared = 0;
        std::size_t distinctResults = 0;
        pano::Quaternion lastResult{};
        for (unsigned seed = 0; seed < 240U; ++seed) {
            // 时序参数扫到会改变落点的那几档：采样率决定前缀长度与周期，
            // 相位走整数除法，曝光影响位置。
            const std::uint32_t rates[] = {1000U, 2000U, 4000U, 8000U};
            const std::uint32_t rate = rates[seed % 4U];
            const std::int32_t itd = static_cast<std::int32_t>(seed % 17U) - 8;
            const std::uint32_t lro = 20U + seed % 40U;
            const std::uint32_t phase = seed % 8U;
            const std::int32_t numerator = static_cast<std::int32_t>(seed % 5U);
            const std::int32_t denominator = 1000 + static_cast<std::int32_t>(seed % 7U);

            std::vector<pano::Quaternion> current;
            std::vector<pano::Quaternion> previous;
            for (unsigned index = 0; index < 40U + seed % 20U; ++index) {
                current.push_back(makeQuaternion(seed * 97U + index));
            }
            // 每隔几组把 previous 留空，走"复制当前组"那条。
            if (seed % 3U != 0U) {
                for (unsigned index = 0; index < 30U + seed % 10U; ++index) {
                    previous.push_back(makeQuaternion(seed * 131U + index));
                }
            }

            panostitchkit::DjiVideoMetadata metadata;
            metadata.product_schema = "oq101";
            metadata.product_name = "Osmo 360";
            metadata.sensor_width = 3840U;
            metadata.sensor_height = 3840U;
            metadata.imu_sampling_rate = rate;
            metadata.eis_itd_value = itd;
            metadata.lro_value = lro;
            panostitchkit::VideoImuFrame frame;
            panostitchkit::TimedVideoAttitude timed;
            for (const pano::Quaternion& value : current) {
                timed.imu_to_world.push_back({value.x, value.y, value.z, value.w});
            }
            frame.attitude_after_fusion = timed;
            if (!previous.empty()) {
                panostitchkit::TimedVideoAttitude earlier;
                for (const pano::Quaternion& value : previous) {
                    earlier.imu_to_world.push_back(
                        {value.x, value.y, value.z, value.w});
                }
                frame.multi_previous = earlier;
            }
            frame.exposure_time = {numerator, denominator};
            frame.vsync_position = phase;

            recipe::EisSamplingFacts facts;
            facts.imuSamplingRate = rate;
            facts.itdValue = itd;
            facts.lroValue = lro;
            facts.sensorHeight = 3840U;
            facts.exposureNumerator = numerator;
            facts.exposureDenominator = denominator;
            facts.vsyncPosition = phase;

            auto want = panostitchkit::sampleDjiOq101EisAttitude(metadata, frame);
            auto got = recipe::sampleOq101EisAttitude(facts, current, previous);
            ++compared;
            check(want.ok() == got.operator bool(),
                  "采样成败一致 seed=" + std::to_string(seed));
            if (!want.ok() || !got) continue;
            check(sameBits(want.value().x, got.value().x) &&
                      sameBits(want.value().y, got.value().y) &&
                      sameBits(want.value().z, got.value().z) &&
                      sameBits(want.value().w, got.value().w),
                  "采样结果逐位相同 seed=" + std::to_string(seed));
            if (seed == 0U || !sameBits(lastResult.x, got.value().x)) {
                ++distinctResults;
            }
            lastResult = got.value();
        }
        check(compared == 240U, "采样扫了 240 组");
        // 非空性：每次都返回同一个四元数的话，逐位对照证明不了什么。
        check(distinctResults >= 100U, "采样结果确实随参数变化");
    }

    // ---- 时序前置 ----
    {
        recipe::EisSamplingFacts facts;
        facts.imuSamplingRate = 1000U;
        facts.itdValue = 1;
        facts.lroValue = 30U;
        facts.sensorHeight = 3840U;
        facts.exposureNumerator = 1;
        facts.exposureDenominator = 1000;
        check(static_cast<bool>(recipe::validateEisSamplingFacts(facts, 3840U, 3840U)),
              "合法时序被接受");
        // 传感器尺寸是**硬要求**：行时间的算式写死了 959/1920。
        check(!recipe::validateEisSamplingFacts(facts, 1920U, 1920U),
              "非 3840 的传感器被拒绝");
        check(!recipe::validateEisSamplingFacts(facts, 3840U, 2160U),
              "非方形传感器被拒绝");
        recipe::EisSamplingFacts zeroRate = facts;
        zeroRate.imuSamplingRate = 0U;
        check(!recipe::validateEisSamplingFacts(zeroRate, 3840U, 3840U),
              "采样率为零被拒绝");
        recipe::EisSamplingFacts hugeRate = facts;
        hugeRate.imuSamplingRate = 2000000U;
        check(!recipe::validateEisSamplingFacts(hugeRate, 3840U, 3840U),
              "采样率超上限被拒绝");
        recipe::EisSamplingFacts hugeItd = facts;
        hugeItd.itdValue = 20000000;
        check(!recipe::validateEisSamplingFacts(hugeItd, 3840U, 3840U),
              "ITD×125 溢出被拒绝");
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
