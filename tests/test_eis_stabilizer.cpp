#include "panostitchkit/eis_stabilizer.hpp"
#include "fixtures/oq101_eis_golden.hpp"
#include "fixtures/oq101_eis_variations.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void same(const double* actual, const double* expected, std::size_t count) {
    require(std::memcmp(actual, expected, count * sizeof(double)) == 0,
            "OQ101 独立增稳与原版黄金位型不同");
}

void testGoldenClipAndState() {
    auto metadata = oq101_eis_fixture::makeMetadata();
    panostitchkit::DjiOq101EisStabilizer stabilizer;
    require(!stabilizer.ready(), "新实例不能 ready");
    require(!stabilizer.matrices(metadata, 0), "未初始化必须拒绝");
    for (int repeat = 0; repeat < 2; ++repeat) {
        require(stabilizer.initialize(metadata).ok(), "独立增稳初始化失败");
        require(stabilizer.ready() && stabilizer.nextFrameIndex() == 0, "初始化状态错误");
        require(!stabilizer.matrices(metadata, 1), "跳帧必须拒绝");
        auto other = metadata;
        require(!stabilizer.matrices(other, 0), "错误 metadata 身份必须拒绝");
        for (std::size_t i = 0; i < metadata.imu_frames.size(); ++i) {
            auto sampled = panostitchkit::sampleDjiOq101EisAttitude(metadata, metadata.imu_frames[i]);
            require(sampled.ok(), "姿态采样失败");
            const auto q = sampled.value();
            const double values[] = {q.x, q.y, q.z, q.w};
            same(values, oq101_eis_fixture::sampled[i], 4);
            auto result = stabilizer.matrices(metadata, i);
            require(result.ok(), "连续帧增稳失败");
            require(result.value().frame_index == i && stabilizer.nextFrameIndex() == i + 1,
                    "成功帧计数错误");
            same(result.value().direction_lock.row_major.data(), oq101_eis_fixture::directions[i], 9);
            same(result.value().eis_and_horizontal.row_major.data(), oq101_eis_fixture::horizontal[i], 9);
            for (double value : result.value().studio_view.row_major)
                require(std::isfinite(value), "Studio view 必须有限");
            require(!stabilizer.matrices(metadata, i), "重复帧必须拒绝");
        }
        require(!stabilizer.matrices(metadata, metadata.imu_frames.size()), "片段末尾必须拒绝越界");
        stabilizer.reset();
        require(!stabilizer.ready() && stabilizer.nextFrameIndex() == 0, "reset 不完整");
    }
}

void testTimingVariations() {
    const auto base = oq101_eis_fixture::makeMetadata();
    for (unsigned i = 0; i < 32; ++i) {
        auto metadata = oq101_eis_fixture::variation(base, i);
        auto sampled = panostitchkit::sampleDjiOq101EisAttitude(metadata, metadata.imu_frames.front());
        require(sampled.ok(), "时序变体采样失败");
        const auto q = sampled.value();
        const double values[] = {q.x, q.y, q.z, q.w};
        same(values, oq101_eis_fixture::variation_samples[i], 4);
        if (i % 8 == 0) {
            metadata.imu_frames.front().vsync_position.reset();
            auto omitted = panostitchkit::sampleDjiOq101EisAttitude(metadata, metadata.imu_frames.front());
            require(omitted.ok(), "proto3 缺省 vsync 失败");
            const auto oq = omitted.value();
            const double omitted_values[] = {oq.x, oq.y, oq.z, oq.w};
            same(omitted_values, values, 4);
        }
    }
}

void testInvalidInputs() {
    for (int variant = 0; variant < 7; ++variant) {
        auto metadata = oq101_eis_fixture::makeMetadata();
        auto& frame = metadata.imu_frames.front();
        if (variant == 0) frame.vsync_position = 8;
        if (variant == 1) frame.exposure_time[1] = 0;
        if (variant == 2) metadata.imu_sampling_rate = 0;
        if (variant == 3) metadata.eis_itd_value = INT32_MAX;
        if (variant == 4) frame.multi_current->imu_to_world.clear();
        if (variant == 5) frame.multi_previous->imu_to_world.front().w =
            std::numeric_limits<double>::infinity();
        if (variant == 6) metadata.product_schema = "wab530";
        require(!panostitchkit::sampleDjiOq101EisAttitude(metadata, frame), "无效输入必须拒绝");
    }
    auto metadata = oq101_eis_fixture::makeMetadata();
    panostitchkit::DjiOq101EisStabilizer stabilizer;
    require(stabilizer.initialize(metadata).ok(), "准备有效实例失败");
    auto invalid = metadata;
    invalid.calibration.reset();
    require(!stabilizer.initialize(invalid), "缺少校准必须拒绝");
    require(!stabilizer.ready(), "重新初始化失败后必须清除旧状态");
}

void testNoPrivateImages() {
#if defined(__APPLE__)
    for (std::uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const char* name = _dyld_get_image_name(i);
        if (!name) continue;
        const std::string path(name);
        for (const auto* forbidden : {"DJI Studio.app", "PanoPreview", "DualStitcher.framework",
              "ml_fis.framework", "libMNN", "libdInfer", "openmcv2.framework"})
            require(path.find(forbidden) == std::string::npos, "独立 EIS 测试加载了 DJI 私有镜像");
    }
#endif
}
}  // namespace

int main() try {
    testNoPrivateImages();
    testGoldenClipAndState();
    testTimingVariations();
    testInvalidInputs();
    testNoPrivateImages();
    std::cout << "OQ101 independent EIS: native golden bits, reset, timing, invalid inputs; no private images\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
