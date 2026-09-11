// 迁移等价性对照：经纬全景域的 ViewHold 采样表，以及它依赖的 DJI 版 slerp。
//
// 两件事都要逐位比：
//
//   slerp   DJI 那个版本的角度、正弦与权重全在 **float** 上算（插值参数却是
//           double 传进来的），阈值是 0.999999 而不是教科书常用的 0.9995。
//           改成 double 或换阈值都不会报错，只会让姿态插值差最后一两位。
//   采样表  逐行姿态、四元数合成顺序、以及"切片中心不再二次插值"那条捷径。
//           最后一条错了，整幅画面纵向偏移半行——看起来只是"稍微糊一点"。
//
// 用例覆盖三种样本布局组合：单样本、样本数等于高度的切片中心（走捷径）、
// 样本数不等于高度的切片中心（走通用插值），以及归一化端点。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/math.hpp"
#include "panostitchkit/stitcher.hpp"

#include "pano/recipes/studio1211/quaternion_slerp.hpp"
#include "pano/recipes/studio1211/view_hold.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"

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

bool sameDouble(double a, double b) {
    std::uint64_t x = 0;
    std::uint64_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

bool sameFloat(float a, float b) {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

bool sameQuaternion(const panostitchkit::Quaternion& a, const pano::Quaternion& b) {
    return sameDouble(a.x, b.x) && sameDouble(a.y, b.y) && sameDouble(a.z, b.z) &&
           sameDouble(a.w, b.w);
}

// 确定性伪随机四元数。归一化前故意不等长——slerp 里那两次归一化必须被走到。
pano::Quaternion makeQuaternion(unsigned seed) {
    const auto noise = [&](unsigned salt) {
        unsigned h = seed * 374761393U + salt * 668265263U;
        h = (h ^ (h >> 13)) * 1274126177U;
        return double(h % 20001U) / 10000.0 - 1.0;  // [-1, 1]
    };
    return pano::Quaternion{noise(1U), noise(2U), noise(3U), noise(4U) + 1.5};
}

panostitchkit::Quaternion toLegacy(const pano::Quaternion& value) {
    return panostitchkit::Quaternion{value.x, value.y, value.z, value.w};
}

}  // namespace

int main() {
    std::printf("ViewHold 采样表的迁移对照\n");

    // ---- DJI 版的向量旋转 ----
    //
    // 它与 Core 的 `Quaternion::rotate()` **不是**一回事：那条不归一化、对角线
    // 的结合也不同。ViewHold 的下游把结果换成 float 源坐标，实测把那点差异整个
    // 吃掉了——所以只靠采样表的对照**分辨不出**这两条实现（换回 Core 那条，整套
    // 165 个测试照样全过）。这里因此直接对照旋转结果本身。
    {
        std::size_t compared = 0;
        std::size_t nonTrivial = 0;
        for (unsigned seed = 0; seed < 500U; ++seed) {
            const pano::Quaternion q = makeQuaternion(seed * 3U + 1U);
            const pano::Vector3 v{
                double((seed * 7919U) % 2001U) / 1000.0 - 1.0,
                double((seed * 6271U) % 2001U) / 1000.0 - 1.0,
                double((seed * 5147U) % 2001U) / 1000.0 - 1.0};
            const auto want = panostitchkit::rotate(
                toLegacy(q), panostitchkit::Vec3{v.x, v.y, v.z});
            const auto got = recipe::rotateDjiCompatible(q, v);
            ++compared;
            check(sameDouble(want.x, got.x) && sameDouble(want.y, got.y) &&
                      sameDouble(want.z, got.z),
                  "DJI 版旋转逐位相同 seed=" + std::to_string(seed));
            // 非空性：Core 的那条必须真的给出不同的结果，否则这组对照证明不了
            // "选对了实现"。
            const auto core = q.rotate(v);
            if (!sameDouble(core.x, got.x) || !sameDouble(core.y, got.y) ||
                !sameDouble(core.z, got.z)) {
                ++nonTrivial;
            }
        }
        check(compared == 500U, "旋转扫了五百组");
        check(nonTrivial * 2U > compared,
              "过半的组里 Core 的 rotate() 给出不同结果（两条实现确实不同）");
        // 矩阵本身也对一遍：旋转只用到它的九个元素。
        for (unsigned seed = 0; seed < 64U; ++seed) {
            const pano::Quaternion q = makeQuaternion(seed * 5U + 3U);
            const auto want = panostitchkit::rotationMatrixColumnMajor(toLegacy(q));
            const auto got = recipe::rotationMatrixDjiCompatible(q);
            bool same = true;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    // 旧的是列主序 values[row + 3*column]，operator() 已经换算过。
                    if (!sameDouble(want(row, column), got.rows[row][column])) {
                        same = false;
                    }
                }
            }
            check(same, "DJI 版旋转矩阵逐位相同 seed=" + std::to_string(seed));
        }
    }

    // ---- slerp ----
    std::size_t slerpCompared = 0;
    std::size_t nearAligned = 0;
    std::size_t negativeDot = 0;
    for (unsigned seed = 0; seed < 400U; ++seed) {
        const pano::Quaternion a = makeQuaternion(seed * 2U + 1U);
        const pano::Quaternion b = makeQuaternion(seed * 2U + 2U);
        for (const double t : {0.0, 0.001, 0.25, 0.5, 0.75, 0.999, 1.0}) {
            const auto want =
                panostitchkit::slerpDjiCompatible(toLegacy(a), toLegacy(b), t);
            const auto got = recipe::slerpDjiCompatible(a, b, t);
            check(sameQuaternion(want, got), "slerp 逐位相同");
            ++slerpCompared;
        }
        // 点积**扫过** 0.9995 与 0.999999 两侧：只测"极近"与"随机"的话，两个
        // 阈值之间那条带子一次都走不到，换阈值的变异就抓不住。
        for (const double delta : {1e-1, 3e-2, 1e-2, 6e-3, 3e-3, 1e-3, 1e-4, 1e-6}) {
            const pano::Quaternion perturbed{a.x + delta, a.y - delta * 0.5,
                                             a.z + delta * 0.25, a.w};
            const auto wantBand = panostitchkit::slerpDjiCompatible(
                toLegacy(a), toLegacy(perturbed), 0.37);
            const auto gotBand = recipe::slerpDjiCompatible(a, perturbed, 0.37);
            check(sameQuaternion(wantBand, gotBand), "阈值带上的 slerp 逐位相同");
            ++slerpCompared;
        }
        // 近乎同向的一对：走 0.999999 那条退化分支。
        const pano::Quaternion nearly{a.x + 1e-9, a.y, a.z, a.w};
        const auto wantNear =
            panostitchkit::slerpDjiCompatible(toLegacy(a), toLegacy(nearly), 0.4);
        const auto gotNear = recipe::slerpDjiCompatible(a, nearly, 0.4);
        check(sameQuaternion(wantNear, gotNear), "近乎同向时的退化分支逐位相同");
        ++nearAligned;
        // 反向的一对：走点积取负那条分支。
        const pano::Quaternion opposite{-a.x, -a.y, -a.z, -a.w};
        const auto wantOpposite =
            panostitchkit::slerpDjiCompatible(toLegacy(a), toLegacy(opposite), 0.3);
        const auto gotOpposite = recipe::slerpDjiCompatible(a, opposite, 0.3);
        check(sameQuaternion(wantOpposite, gotOpposite), "反向时的取负分支逐位相同");
        ++negativeDot;
    }
    check(slerpCompared > 2000U, "slerp 比较覆盖了足够多的组合");
    check(nearAligned > 0U && negativeDot > 0U, "退化分支与取负分支都走到了");

    // ---- 采样表 ----
    struct Case {
        const char* name;
        std::size_t width;
        std::size_t height;
        std::size_t sampleCount;   // 0 表示不启用
        bool sliceCenters;
        bool reverseScan;
    };
    const Case cases[] = {
        {"不启用", 64, 32, 0, false, false},
        {"单样本", 64, 32, 1, false, false},
        {"归一化端点", 64, 32, 5, false, false},
        {"归一化端点 + 反向扫描", 64, 32, 5, false, true},
        // 样本数等于高度：走"不再二次插值"那条捷径。
        {"切片中心（样本数 == 高度）", 48, 24, 24, true, false},
        {"切片中心 + 反向扫描", 48, 24, 24, true, true},
        // 样本数不等于高度：走通用插值。
        {"切片中心（样本数 != 高度）", 48, 24, 7, true, false},
        // 行数不是 2 的幂：`(row + 0.5) / n * n` 的往返在这里未必精确落回整数，
        // 那正是"不再二次插值"那条捷径要挡住的情形。
        {"切片中心（行数 25）", 50, 25, 25, true, false},
        {"切片中心（行数 30，反向）", 60, 30, 30, true, true},
        // 非方形、宽度不是高度两倍。
        {"非常规长宽比", 100, 30, 9, false, false},
        // 接近生产的尺寸，同时把坐标比较的样本量抬上去。
        {"较大尺寸", 256, 128, 33, false, false},
    };

    std::size_t coordinatesCompared = 0;
    std::size_t movedCoordinates = 0;
    for (const Case& item : cases) {
        panostitchkit::ViewHoldOptions legacyOptions;
        recipe::ViewHoldOptions options;
        legacyOptions.enabled = item.sampleCount != 0U;
        options.enabled = legacyOptions.enabled;
        if (options.enabled) {
            const pano::Quaternion reference = makeQuaternion(7001U);
            const pano::Quaternion panoramaToImu = makeQuaternion(7002U);
            legacyOptions.reference_imu_to_world = toLegacy(reference);
            legacyOptions.panorama_to_imu = toLegacy(panoramaToImu);
            options.referenceImuToWorld = reference;
            options.panoramaToImu = panoramaToImu;
            for (std::size_t index = 0; index < item.sampleCount; ++index) {
                const pano::Quaternion sample =
                    makeQuaternion(9000U + unsigned(index));
                legacyOptions.current_imu_to_world.push_back(toLegacy(sample));
                options.currentImuToWorld.push_back(sample);
            }
            legacyOptions.reverse_scan = item.reverseScan;
            options.reverseScan = item.reverseScan;
            legacyOptions.sample_layout =
                item.sliceCenters
                    ? panostitchkit::ViewHoldSampleLayout::slice_centers
                    : panostitchkit::ViewHoldSampleLayout::normalized_endpoints;
            options.sampleLayout = item.sliceCenters
                                       ? recipe::ViewHoldSampleLayout::sliceCenters
                                       : recipe::ViewHoldSampleLayout::normalizedEndpoints;
        }

        auto want = panostitchkit::buildEquirectangularViewHoldMap(
            item.width, item.height, legacyOptions);
        auto got = recipe::buildViewHoldMap(item.width, item.height, options);
        check(want.ok() == got.operator bool(),
              std::string(item.name) + "：成败判断一致");
        if (!want.ok() || !got) continue;
        check(want.value().width == got.value().width &&
                  want.value().height == got.value().height,
              std::string(item.name) + "：尺寸一致");
        check(want.value().source_coordinates.size() ==
                  got.value().sourceCoordinates.size(),
              std::string(item.name) + "：项目数一致");
        if (want.value().source_coordinates.size() !=
            got.value().sourceCoordinates.size()) {
            continue;
        }
        bool identical = true;
        for (std::size_t index = 0; index < got.value().sourceCoordinates.size();
             ++index) {
            const auto& a = want.value().source_coordinates[index];
            const auto& b = got.value().sourceCoordinates[index];
            if (!sameFloat(a.x, b.x) || !sameFloat(a.y, b.y)) identical = false;
            // 启用时坐标应当真的被姿态挪动过，否则这条用例等于在测恒等表。
            const auto column = static_cast<float>(index % item.width);
            if (options.enabled && !sameFloat(b.x, column - 0.5F)) {
                ++movedCoordinates;
            }
            ++coordinatesCompared;
        }
        check(identical, std::string(item.name) + "：坐标表逐位相同");
    }

    check(coordinatesCompared > 20000U, "坐标比较覆盖了足够多的像素");
    check(movedCoordinates > coordinatesCompared / 10U,
          "启用 ViewHold 的用例里坐标确实被姿态挪动过");

    // ---- 两条重采样入口 ----
    //
    // 采样表已经逐位对上了，所以这里换一张**手工构造**的表：包含负的 x（经度方向
    // 的循环采样）、恰好落在末行的 y、以及带小数的坐标。用上面那张表只会重复验证
    // 已经验过的东西。
    std::size_t pixelsCompared = 0;
    {
        constexpr std::size_t kWidth = 33;
        constexpr std::size_t kHeight = 17;
        recipe::ViewHoldMap map;
        map.width = kWidth;
        map.height = kHeight;
        map.sourceCoordinates.resize(kWidth * kHeight);
        panostitchkit::EquirectangularViewHoldMap legacyMap;
        legacyMap.width = kWidth;
        legacyMap.height = kHeight;
        legacyMap.source_coordinates.resize(kWidth * kHeight);
        for (std::size_t y = 0; y < kHeight; ++y) {
            for (std::size_t x = 0; x < kWidth; ++x) {
                const std::size_t index = y * kWidth + x;
                // x 扫过 [-0.5, width-0.5]，含负值；y 含 0 与末行。
                const float sx = -0.5F + float(x) * 1.031F;
                const float sy = std::min(float(y) * 1.07F,
                                          float(kHeight - 1U));
                map.sourceCoordinates[index] = {sx, sy};
                legacyMap.source_coordinates[index] = {sx, sy};
            }
        }

        // 8 位 RGBA
        pano::platforms::host::ImageBuffer source8;
        {
            pano::ImageDescriptor descriptor;
            descriptor.width = kWidth;
            descriptor.height = kHeight;
            descriptor.sample = pano::SampleType::unorm8;
            descriptor.channels = pano::ChannelOrder::rgba;
            auto allocated = pano::platforms::host::ImageBuffer::allocate(descriptor);
            check(allocated.operator bool(), "分配 8 位源图");
            if (allocated) source8 = std::move(allocated).value();
        }
        for (std::size_t index = 0; index < source8.pixels.size(); ++index) {
            source8.pixels[index] = static_cast<std::uint8_t>((index * 37U + 11U) & 0xFFU);
        }
        panostitchkit::Image legacySource8;
        {
            auto allocated = panostitchkit::Image::allocate(
                kWidth, kHeight, panostitchkit::PixelFormat::rgba8);
            check(allocated.ok(), "分配旧的 8 位源图");
            if (allocated.ok()) {
                legacySource8 = std::move(allocated).value();
                for (std::size_t y = 0; y < kHeight; ++y) {
                    std::memcpy(legacySource8.pixels.data() + y * legacySource8.row_stride,
                                source8.pixels.data() + y * source8.rowStride,
                                kWidth * 4U);
                }
            }
        }
        auto want8 = panostitchkit::applyEquirectangularViewHoldMap(
            legacySource8.view(), legacyMap);
        auto got8 = recipe::applyViewHoldMap(source8.span(), map);
        check(want8.ok() && got8.operator bool(), "两条 8 位重采样都成功");
        if (want8.ok() && got8) {
            bool identical = true;
            for (std::size_t y = 0; y < kHeight; ++y) {
                if (std::memcmp(want8.value().pixels.data() + y * want8.value().row_stride,
                                got8.value().pixels.data() + y * got8.value().rowStride,
                                kWidth * 4U) != 0) {
                    identical = false;
                }
                pixelsCompared += kWidth * 4U;
            }
            check(identical, "8 位重采样逐字节相同");
        }

        // 16 位 RGBA
        auto allocated16 = pano::platforms::host::Rgba16Buffer::allocate(kWidth, kHeight);
        check(allocated16.operator bool(), "分配 16 位源图");
        if (allocated16) {
            auto source16 = std::move(allocated16).value();
            for (std::size_t index = 0; index < source16.pixels.size(); ++index) {
                source16.pixels[index] =
                    static_cast<std::uint16_t>((index * 5701U + 17U) & 0xFFFFU);
            }
            panostitchkit::Rgba16Image legacySource16;
            auto legacyAllocated = panostitchkit::Rgba16Image::allocate(kWidth, kHeight);
            check(legacyAllocated.ok(), "分配旧的 16 位源图");
            if (legacyAllocated.ok()) {
                legacySource16 = std::move(legacyAllocated).value();
                std::memcpy(legacySource16.pixels.data(), source16.pixels.data(),
                            source16.pixels.size() * sizeof(std::uint16_t));
                auto want16 = panostitchkit::applyEquirectangularViewHoldMapRgba16(
                    legacySource16.view(), legacyMap);
                auto got16 = recipe::applyViewHoldMapRgba16(source16.view(), map);
                check(want16.ok() && got16.operator bool(), "两条 16 位重采样都成功");
                if (want16.ok() && got16) {
                    check(want16.value().pixels == got16.value().pixels,
                          "16 位重采样逐位相同");
                    pixelsCompared += got16.value().pixels.size();
                }
            }
        }
    }
    check(pixelsCompared > 4000U, "重采样比较覆盖了足够多的分量");

    if (failures == 0) {
        std::printf("    slerp %zu 组、坐标 %zu 个、重采样 %zu 个分量逐位相同\n\n"
                    "全部一致\n",
                    slerpCompared, coordinatesCompared, pixelsCompared);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
