// 显式研究工具：以指纹锁定的 DJI arm64 直接 ABI 验证本地初始化和全片 D/E。
// 用法：<bundle> <OSV> <输出 fixture.hpp>。不进入 SDK 或默认构建。
#include "research_eis_oracle_abi.hpp"
#include "panostitchkit/eis_stabilizer.hpp"
#include "../tests/oq101_eis_variations.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {
using namespace eis_oracle_abi;
using Matrix = std::array<double, 9>;

std::string verifyBundle(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("无法读取 oracle bundle");
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    std::array<char, 65536> buffer{};
    while (file.read(buffer.data(), buffer.size()) || file.gcount() != 0)
        CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(file.gcount()));
    if (!file.eof()) throw std::runtime_error("读取 oracle bundle 失败");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    std::ostringstream hex;
    for (auto byte : digest) hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(byte);
    if (hex.str() == "c9eca0d225137107c8524b90352f6ad742f46d4a546f434d5ff0c630929b0b6e") return "1.1.45 build 26798";
    if (hex.str() == "c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f") return "1.2.11 build 28782";
    throw std::runtime_error("拒绝未知 bundle 指纹");
}

void* initialize(EisInit init, const panostitchkit::DjiVideoMetadata& md,
                 const panostitchkit::PanoramaCalibration& calibration) {
    void* handle = nullptr;
    const int result = init(&handle, "10.1.0", md.proto_file_name, 0, 0,
        *md.sensor_frame_rate, 0, makeIntrinsic(calibration.slave), makeIntrinsic(calibration.master),
        makeExtrinsic(calibration.slave), makeExtrinsic(calibration.master),
        *md.readout_time, *md.imu_sampling_rate, *md.sensor_frame_rate, *md.eis_itd_value,
        *md.lro_value, *md.sensor_width, *md.sensor_height, 240, 120, 3840, 3840, 0, "", 8, 0, 0);
    if (result || !handle) throw std::runtime_error("原版 EisInit 失败");
    return handle;
}

void compare(const double* expected, const double* actual, std::size_t count,
             const std::string& label, std::size_t& comparisons) {
    for (std::size_t i = 0; i < count; ++i) {
        ++comparisons;
        if (std::memcmp(expected + i, actual + i, sizeof(double)) != 0) {
            std::ostringstream message;
            message << label << " cell=" << i << " expected=" << std::hexfloat
                    << expected[i] << " actual=" << actual[i];
            throw std::runtime_error(message.str());
        }
    }
}

void compareInitialization(void* handle, const panostitchkit::PanoramaCalibration& calibration,
                           std::size_t& comparisons) {
    const auto local = panostitchkit::makeDjiOq101EisFineTuning(calibration);
    if (!local) throw std::runtime_error(local.status().message);
    auto rolling = panostitchkit::makeDjiOq101PanoRollingOptions(calibration);
    if (!rolling) throw std::runtime_error(rolling.status().message);
    const auto& r = rolling.value();
    for (const auto& field : {std::pair<int, const panostitchkit::Quaternion*>(0x7f0, &r.slave_post_rotation_0),
         {0x810, &r.master_post_rotation_0}, {0x830, &r.slave_post_rotation_1}, {0x850, &r.master_post_rotation_1}}) {
        double native[4];
        std::memcpy(native, static_cast<char*>(handle) + field.first, sizeof(native));
        const auto& q = *field.second;
        const double source[4]{q.x, q.y, q.z, q.w};
        compare(native, source, 4, "rolling post initialization " + std::to_string(field.first), comparisons);
    }
    const auto& p = local.value();
    const double q0[] = {p.quaternion_0810.x, p.quaternion_0810.y, p.quaternion_0810.z, p.quaternion_0810.w};
    const double q1[] = {p.quaternion_0850.x, p.quaternion_0850.y, p.quaternion_0850.z, p.quaternion_0850.w};
    for (const auto& field : {std::pair<int, const double*>(0x90, p.rotation_0090.values.data()),
         {0x120, p.rotation_0120.values.data()}, {0x760, p.rotation_0760.values.data()},
         {0x7a8, p.rotation_07a8.values.data()}, {0x810, q0}, {0x850, q1}}) {
        std::array<double, 9> native{};
        const std::size_t count = field.first >= 0x810 ? 4 : 9;
        std::memcpy(native.data(), static_cast<char*>(handle) + field.first, count * sizeof(double));
        compare(native.data(), field.second, count, "initialization " + std::to_string(field.first), comparisons);
    }
}

void emitQuaternion(std::ostream& output, const panostitchkit::Quaternion& q) {
    output << '{' << std::hexfloat << q.x << ',' << q.y << ',' << q.z << ',' << q.w << '}';
}

void emitLens(std::ostream& output, const char* name,
               const panostitchkit::FactoryLensCalibration& lens) {
    output << "  { auto& lens = metadata.calibration->" << name << ";\n" << std::hexfloat;
    output << "    lens.fx=" << lens.fx << "; lens.fy=" << lens.fy << ";\n"
           << "    lens.calibration_temperature=" << lens.calibration_temperature << ";\n"
           << "    lens.pitch=" << lens.pitch << "; lens.yaw=" << lens.yaw
           << "; lens.roll=" << lens.roll << ";\n    lens.camera_imu_calibration_enabled="
           << (lens.camera_imu_calibration_enabled ? "true" : "false") << ";\n"
           << "    lens.camera_imu_extrinsic=";
    emitQuaternion(output, lens.camera_imu_extrinsic);
    output << ";\n  }\n";
}

void emitFixture(std::ostream& output, const panostitchkit::DjiVideoMetadata& metadata,
                 const std::vector<Matrix>& directions, const std::vector<Matrix>& horizontal,
                 const std::vector<Quaternion>& sampled, const std::string& version) {
    output << "// DJI Studio " << version << " 直接 ABI 黄金值；只含数据，无二进制依赖。\n"
              "#pragma once\n#include \"panostitchkit/video_metadata.hpp\"\n"
              "namespace oq101_eis_fixture {\n"
              "inline panostitchkit::DjiVideoMetadata makeMetadata() {\n"
              "  panostitchkit::DjiVideoMetadata metadata;\n"
              "  metadata.product_schema=\"oq101\"; metadata.product_name=\"Osmo 360\";\n"
              "  metadata.proto_file_name=\"dvtm_oq101.proto\";\n";
    output << "  metadata.imu_sampling_rate=" << *metadata.imu_sampling_rate << ";\n"
           << "  metadata.sensor_frame_rate=" << std::hexfloat << *metadata.sensor_frame_rate << "F;\n"
           << "  metadata.readout_time=" << *metadata.readout_time << ";\n"
           << "  metadata.eis_itd_value=" << *metadata.eis_itd_value << ";\n"
           << "  metadata.itd_value=" << metadata.itd_value.value_or(0) << ";\n"
           << "  metadata.lro_value=" << *metadata.lro_value << ";\n"
           << "  metadata.sensor_width=" << *metadata.sensor_width << ";\n"
           << "  metadata.sensor_height=" << *metadata.sensor_height << ";\n"
           << "  metadata.calibration.emplace();\n";
    emitLens(output, "master", metadata.calibration->master);
    emitLens(output, "slave", metadata.calibration->slave);
    const std::size_t count = directions.size();
    output << "  metadata.imu_frames.resize(" << count << ");\n";
    for (std::size_t i = 0; i < count; ++i) {
        const auto& frame = metadata.imu_frames[i];
        output << "  { auto& frame=metadata.imu_frames[" << i << "];\n"
               << "    frame.vsync_position=" << frame.vsync_position.value_or(0U) << ";\n"
               << "    frame.exposure_time={" << frame.exposure_time[0] << ',' << frame.exposure_time[1] << "};\n";
        const auto* current = frame.preferredAttitude();
        const auto* previous = frame.multi_previous && !frame.multi_previous->imu_to_world.empty()
            ? &*frame.multi_previous : current;
        for (const auto& group : {std::pair<const char*, const panostitchkit::TimedVideoAttitude*>("multi_current", current),
                                  {"multi_previous", previous}}) {
            output << "    frame." << group.first << ".emplace();\n    frame." << group.first << "->imu_to_world={\n";
            for (const auto& q : group.second->imu_to_world) { output << "      "; emitQuaternion(output, q); output << ",\n"; }
            output << "    };\n";
        }
        output << "  }\n";
    }
    output << "  return metadata;\n}\n";
    for (const auto& pair : {std::pair<const char*, const std::vector<Matrix>*>("directions", &directions),
                             {"horizontal", &horizontal}}) {
        output << "inline constexpr double " << pair.first << '[' << count << "][9]={\n";
        for (const auto& matrix : *pair.second) {
            output << "  {";
            for (double value : matrix) output << std::hexfloat << value << ',';
            output << "},\n";
        }
        output << "};\n";
    }
    output << "inline constexpr double sampled[" << count << "][4]={\n";
    for (const auto& q : sampled) { output << "  "; emitQuaternion(output, {q.x, q.y, q.z, q.w}); output << ",\n"; }
    output << "};\n}  // namespace oq101_eis_fixture\n";
}
}  // namespace

int main(int argc, char** argv) try {
    using namespace eis_oracle_abi;
    if (argc != 4) return 2;
    const auto version = verifyBundle(argv[1]);
    auto parsed = panostitchkit::readDjiVideoMetadata(argv[2]);
    if (!parsed) throw std::runtime_error(parsed.status().message);
    const auto& md = parsed.value();
    panostitchkit::DjiOq101EisStabilizer local;
    const auto status = local.initialize(md);
    if (!status || !md.readout_time || !md.sensor_frame_rate)
        throw std::runtime_error("OSV 字段不完整: " + status.message);
    void* image = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!image) throw std::runtime_error(dlerror());
    auto init = loadFunction<EisInit>(image, kEisInitSymbol);
    auto release = loadFunction<EisRelease>(image, kEisReleaseSymbol);
    auto horizontal = loadFunction<EisGetMatrixForEisAndHorizontal>(image, kEisAndHorizontalSymbol);
    using Sample = Quaternion (*)(void*, int, const FrameMetaOfIMU&, const FrameMetaOfIMU&,
                                    const FrameMetaOfIMU&, long, long, long, int);
    auto sample = loadFunction<Sample>(image,
        "_ZN19DUALFISHEYEVIDEOEIS7EisBase32getQuaternionForEisAndHorizontalEiRKNS_14FrameMetaOfIMUES3_S3_llli");
    using Direction = double* (*)(void*, int, std::vector<Quaternion>&, long, long, long, long, int, double, int);
    auto direction = loadFunction<Direction>(image,
        "_ZN19DUALFISHEYEVIDEOEIS24EisGetMatrixForDirectionEPviRNSt3__16vectorINS_10QuaternionENS1_9allocatorIS3_EEEEllllidi");
    std::size_t comparisons = 0;
    auto seed = md;
    seed.imu_frames.resize(1);
    std::vector<Quaternion> variation_samples;
    // 相机 bool 和温度阈值分别变化，检查 10.1.0 独立温度门控。
    for (unsigned variant = 0; variant < 32; ++variant) {
        auto calibration = *md.calibration;
        calibration.master.camera_imu_calibration_enabled = (variant & 1U) != 0;
        calibration.slave.camera_imu_calibration_enabled = (variant & 2U) != 0;
        calibration.master.calibration_temperature = (variant & 4U) ? 1 : 0;
        calibration.slave.calibration_temperature = (variant & 8U) ? 20 : -1;
        calibration.master.camera_imu_extrinsic = {0.03125 * variant, -0.0625, 0.125, 0.875};
        calibration.master.pitch += variant * 0.0625;
        calibration.master.yaw -= variant * 0.125;
        auto varied = oq101_eis_fixture::variation(seed, variant);
        void* handle = initialize(init, varied, calibration);
        compareInitialization(handle, calibration, comparisons);
        auto frame = makeFrameMeta(varied.imu_frames.front());
        const auto& exposure = varied.imu_frames.front().exposure_time;
        const auto nq = sample(handle, 0, frame, frame, frame, exposure[0], exposure[1], 0, 0);
        auto sq = panostitchkit::sampleDjiOq101EisAttitude(varied, varied.imu_frames.front());
        if (!sq) throw std::runtime_error(sq.status().message);
        const auto lq = sq.value();
        const double actual[] = {lq.x, lq.y, lq.z, lq.w};
        const double expected[] = {nq.x, nq.y, nq.z, nq.w};
        compare(expected, actual, 4, "variation " + std::to_string(variant), comparisons);
        variation_samples.push_back(nq);
        release(handle);
    }
    void* handle = initialize(init, md, *md.calibration);
    compareInitialization(handle, *md.calibration, comparisons);
    std::vector<Matrix> golden_d, golden_e;
    std::vector<Quaternion> golden_q;
    const auto& anchor = md.imu_frames.front();
    auto anchor_meta = makeFrameMeta(anchor);
    for (std::size_t i = 0; i < md.imu_frames.size(); ++i) {
        const auto& frame = md.imu_frames[i];
        auto native = makeFrameMeta(frame);
        const auto q = sample(handle, static_cast<int>(i), native, native, native,
            frame.exposure_time[0], frame.exposure_time[1], frame.frame_timestamp, 0);
        const auto local_q = panostitchkit::sampleDjiOq101EisAttitude(md, frame);
        if (!local_q) throw std::runtime_error(local_q.status().message);
        const double expected_q[] = {q.x, q.y, q.z, q.w};
        const auto lq = local_q.value();
        const double actual_q[] = {lq.x, lq.y, lq.z, lq.w};
        compare(expected_q, actual_q, 4, "sample frame " + std::to_string(i), comparisons);
        Matrix e, d;
        const auto* ep = horizontal(handle, static_cast<int>(i), native, native, native,
            frame.exposure_time[0], frame.exposure_time[1], frame.frame_timestamp, 0);
        if (!ep) throw std::runtime_error("原版 E 返回空指针");
        std::copy_n(ep, 9, e.begin());
        const auto* dp = direction(handle, 0, anchor_meta.current_attitudes,
            anchor_meta.current_timestamp, anchor.exposure_time[0], anchor.exposure_time[1],
            anchor.frame_timestamp, anchor_meta.vsync_position, anchor_meta.current_offset, 0);
        if (!dp) throw std::runtime_error("原版 D 返回空指针");
        std::copy_n(dp, 9, d.begin());
        auto result = local.matrices(md, i);
        if (!result) throw std::runtime_error(result.status().message);
        compare(e.data(), result.value().eis_and_horizontal.row_major.data(), 9, "E frame " + std::to_string(i), comparisons);
        compare(d.data(), result.value().direction_lock.row_major.data(), 9, "D frame " + std::to_string(i), comparisons);
        if (i < 8) { golden_d.push_back(d); golden_e.push_back(e); golden_q.push_back(q); }
    }
    release(handle);
    dlclose(image);
    std::ofstream output(argv[3]);
    if (!output) throw std::runtime_error("无法写入 fixture");
    emitFixture(output, md, golden_d, golden_e, golden_q, version);
    output << "namespace oq101_eis_fixture {\ninline constexpr double variation_samples[32][4]={\n";
    for (const auto& q : variation_samples) {
        output << "  "; emitQuaternion(output, {q.x, q.y, q.z, q.w}); output << ",\n";
    }
    output << "};\n}\n";
    output.close();
    if (!output) throw std::runtime_error("写入 fixture 失败");
    std::cerr << "version=" << version << " frames=" << md.imu_frames.size() << " compared_double_values="
              << comparisons << " bit_mismatches=0\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
