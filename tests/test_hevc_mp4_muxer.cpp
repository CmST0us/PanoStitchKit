#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"

namespace {

using panostitchkit::EncodedVideoSample;
using panostitchkit::ErrorCode;
using panostitchkit::HevcConfigurationNalArray;
using panostitchkit::HevcDecoderConfigurationRecord;
using panostitchkit::HevcMp4Muxer;
using panostitchkit::HevcMp4MuxerConfig;
using panostitchkit::HevcParameterSets;
using panostitchkit::Status;
using panostitchkit::VideoCodecTime;

[[noreturn]] void fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

bool fileExists(const std::string& path) {
    struct stat info {};
    return ::stat(path.c_str(), &info) == 0;
}

bool pathEntryExists(const std::string& path) {
    struct stat info {};
    return ::lstat(path.c_str(), &info) == 0;
}

void writeText(const std::string& path, const std::string& value) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output || !(output << value)) fail("无法写测试哨兵文件");
}

std::string readText(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) fail("无法读测试哨兵文件");
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
}

std::string temporaryPath(const char* suffix) {
    return "/tmp/panostitchkit_hevc_mux_" +
           std::to_string(static_cast<long long>(::getpid())) + "_" + suffix +
           ".mp4";
}

std::vector<std::uint8_t> makeHvcc(std::uint16_t average_frame_rate = 0U, bool main8 = false) {
    HevcDecoderConfigurationRecord record;
    record.profile_idc = main8 ? 1U : 2U;
    record.level_idc = 120U;
    record.chroma_format_idc = 1U;
    record.bit_depth_luma_minus8 = main8 ? 0U : 2U;
    record.bit_depth_chroma_minus8 = main8 ? 0U : 2U;
    record.average_frame_rate = average_frame_rate;
    record.num_temporal_layers = 1U;
    record.temporal_id_nested = true;
    record.nal_length_size = 4U;
    record.arrays = {
        HevcConfigurationNalArray{true, 32U, {{0x40U, 0x01U}}},
        HevcConfigurationNalArray{true, 33U, {{0x42U, 0x01U}}},
        HevcConfigurationNalArray{true, 34U, {{0x44U, 0x01U}}},
    };
    auto built = panostitchkit::buildHevcDecoderConfigurationRecord(record);
    if (!built) fail("无法构造测试 hvcC: " + built.status().message);
    return std::move(built).value();
}

HevcParameterSets parameterSets(const std::vector<std::uint8_t>& hvcc) {
    auto parsed = panostitchkit::parseHevcDecoderConfigurationRecord(hvcc);
    if (!parsed) fail("无法解析测试 hvcC");
    auto sets = panostitchkit::extractHevcParameterSets(parsed.value());
    if (!sets) fail("测试 hvcC 缺少参数集");
    return std::move(sets).value();
}

std::vector<std::uint8_t> accessUnit(std::uint8_t nal_type,
                                     std::uint8_t payload) {
    return {0x00U, 0x00U, 0x00U, 0x03U,
            static_cast<std::uint8_t>(nal_type << 1U), 0x01U, payload};
}

EncodedVideoSample makeSample(std::int64_t ticks,
                              bool keyframe,
                              const std::vector<std::uint8_t>& hvcc) {
    EncodedVideoSample sample;
    sample.data = accessUnit(keyframe ? 19U : 1U,
                             static_cast<std::uint8_t>(ticks));
    sample.pts = VideoCodecTime{ticks, 30000};
    sample.dts = VideoCodecTime{ticks, 30000};
    sample.duration = VideoCodecTime{1001, 30000};
    sample.keyframe = keyframe;
    if (keyframe) {
        sample.parameter_sets = parameterSets(hvcc);
        sample.decoder_configuration_record = hvcc;
    }
    return sample;
}

HevcMp4MuxerConfig makeConfig(const std::string& path) {
    HevcMp4MuxerConfig config;
    config.output_path = path;
    config.width = 640U;
    config.height = 360U;
    return config;
}

std::unique_ptr<HevcMp4Muxer> createMuxer(const std::string& path) {
    std::remove(path.c_str());
    auto result = HevcMp4Muxer::create(makeConfig(path));
    if (!result) fail("创建测试 muxer 失败: " + result.status().message);
    return std::move(result).value();
}

void testExplicitStreamDepth() {
    using panostitchkit::HevcMp4StreamFormat;
    for (bool main8 : {false, true}) for (bool input8 : {false, true}) {
        const auto path = temporaryPath((std::string("depth_") + (main8 ? "8_" : "10_") + (input8 ? "8" : "10")).c_str());
        std::remove(path.c_str());
        auto config = makeConfig(path);
        if (main8) config.stream_format = HevcMp4StreamFormat::main_420_8bit;
        auto result = HevcMp4Muxer::create(config);
        expect(result.ok(), "Explicit stream format creation failed");
        auto muxer = std::move(result).value();
        auto status = muxer->writeSample(makeSample(0, true, makeHvcc(0, input8)));
        if (main8 == input8) {
            expect(status.ok() && muxer->finish().ok(), "Matching bit depth was rejected");
            expect(fileExists(path), "Matching stream was not committed");
        } else {
            expect(!status && status.code == ErrorCode::unsupported, "Mismatched bit depth was accepted");
            expect(!fileExists(path), "Rejected bit depth created output");
        }
        std::remove(path.c_str());
    }
    auto config=makeConfig(temporaryPath("invalid_stream_format"));
    config.stream_format=static_cast<HevcMp4StreamFormat>(99);
    expect(!HevcMp4Muxer::create(config), "Unknown stream format accepted");
}

void testInvalidConfig() {
    HevcMp4MuxerConfig config = makeConfig(temporaryPath("bad_config"));
    config.width = 0U;
    expect(!HevcMp4Muxer::create(config), "零宽度配置没有失败");
    config = makeConfig(temporaryPath("bad_timebase"));
    config.time_base = {2, 60000};
    expect(!HevcMp4Muxer::create(config), "非最简 time_base 没有失败");
    config = makeConfig(temporaryPath("bad_range"));
    config.pixel_format =
        panostitchkit::VideoToolboxPixelFormat::p010_full_range;
    expect(!HevcMp4Muxer::create(config), "full-range 配置没有失败");
}

void testFirstSampleContract() {
    const auto hvcc = makeHvcc();
    const std::string path = temporaryPath("first_contract");
    {
        auto muxer = createMuxer(path);
        auto sample = makeSample(0, false, hvcc);
        expect(!muxer->writeSample(sample), "非同步首样本没有失败");
        expect(!fileExists(path), "失败首样本留下了 MP4");
    }
    {
        auto muxer = createMuxer(path);
        auto sample = makeSample(0, true, hvcc);
        sample.decoder_configuration_record.reset();
        expect(!muxer->writeSample(sample), "缺 hvcC 的首样本没有失败");
        expect(!fileExists(path), "缺 hvcC 失败留下了 MP4");
    }
}

void testSuccessfulMuxAndIdempotentFinish() {
    const auto hvcc = makeHvcc();
    const std::string path = temporaryPath("success");
    auto muxer = createMuxer(path);
    Status status = muxer->writeSample(makeSample(0, true, hvcc));
    expect(status.ok(), "首样本写入失败: " + status.message);
    expect(!pathEntryExists(path),
           "finish 前不应暴露临时 MP4 为最终目标");
    status = muxer->writeSample(makeSample(1001, false, hvcc));
    expect(status.ok(), "第二样本写入失败: " + status.message);
    expect(muxer->sampleCount() == 2U, "sampleCount 错误");
    status = muxer->finish();
    expect(status.ok(), "finish 失败: " + status.message);
    expect(muxer->finished() && fileExists(path), "成功 MP4 不存在");
    status = muxer->finish();
    expect(status.ok(), "重复 finish 不幂等");
    std::remove(path.c_str());
}

void testFailureRemovesPartialOutput() {
    const auto hvcc = makeHvcc();
    const std::string path = temporaryPath("failure_cleanup");

    auto muxer = createMuxer(path);
    Status status = muxer->writeSample(makeSample(0, true, hvcc));
    expect(status.ok() && !pathEntryExists(path),
           "首样本不应提前建立最终 MP4");
    auto missing_dts = makeSample(1001, false, hvcc);
    missing_dts.dts = {};
    expect(!muxer->writeSample(missing_dts), "缺失 DTS 没有失败");
    expect(!fileExists(path), "缺失 DTS 后没有删除不完整 MP4");

    muxer = createMuxer(path);
    status = muxer->writeSample(makeSample(0, true, hvcc));
    expect(status.ok(), "重建 MP4 首帧失败");
    expect(!muxer->writeSample(makeSample(0, false, hvcc)),
           "非单调 DTS 没有失败");
    expect(!fileExists(path), "非单调 DTS 后没有删除不完整 MP4");

    muxer = createMuxer(path);
    status = muxer->writeSample(makeSample(0, true, hvcc));
    expect(status.ok(), "配置变化测试首帧失败");
    auto changed = makeSample(1001, true, makeHvcc(30U));
    expect(!muxer->writeSample(changed), "中途 hvcC 变化没有失败");
    expect(!fileExists(path), "hvcC 变化后没有删除不完整 MP4");

    muxer = createMuxer(path);
    status = muxer->writeSample(makeSample(0, true, hvcc));
    expect(status.ok(), "错误 AU 测试首帧失败");
    auto malformed = makeSample(1001, false, hvcc);
    malformed.data[3] = 0x7fU;
    expect(!muxer->writeSample(malformed), "越界 AU 没有失败");
    expect(!fileExists(path), "错误 AU 后没有删除不完整 MP4");
}

void testDestructorRemovesUnfinishedOutput() {
    const auto hvcc = makeHvcc();
    const std::string path = temporaryPath("destructor_cleanup");
    {
        auto muxer = createMuxer(path);
        const Status status = muxer->writeSample(makeSample(0, true, hvcc));
        expect(status.ok() && !pathEntryExists(path),
               "未完成 MP4 不应暴露最终目标");
    }
    expect(!fileExists(path), "muxer 析构没有删除未 finish 的 MP4");
}

void testAtomicNoReplaceClosesRace() {
    const auto hvcc = makeHvcc();
    const std::string path = temporaryPath("atomic_no_replace");
    std::remove(path.c_str());
    auto result = HevcMp4Muxer::create(makeConfig(path));
    expect(result.ok(), "创建 no-replace muxer 失败");
    auto muxer = std::move(result).value();
    expect(muxer->writeSample(makeSample(0, true, hvcc)).ok(),
           "no-replace 首样本写入失败");

    const std::string sentinel = "race-winner-must-survive";
    writeText(path, sentinel);
    const Status finished = muxer->finish();
    expect(!finished, "finish 没有拒绝初始化后出现的目标文件");
    expect(readText(path) == sentinel,
           "no-replace 竞态覆盖或删除了外部目标文件");
    std::remove(path.c_str());
}

void testExistingTargetRequiresExplicitOverwrite() {
    const std::string path = temporaryPath("existing_target");
    std::remove(path.c_str());
    const std::string sentinel = "existing-target";
    writeText(path, sentinel);
    auto rejected = HevcMp4Muxer::create(makeConfig(path));
    expect(!rejected &&
               rejected.status().code == ErrorCode::invalid_argument,
           "默认配置没有拒绝已有目标");
    expect(readText(path) == sentinel,
           "配置校验改写了已有目标");
    std::remove(path.c_str());
}

void testOverwriteFailurePreservesExistingTarget() {
    const auto hvcc = makeHvcc();
    const std::string path = temporaryPath("overwrite_failure");
    std::remove(path.c_str());
    const std::string sentinel = "old-valid-output";
    writeText(path, sentinel);
    auto config = makeConfig(path);
    config.overwrite_existing = true;
    auto result = HevcMp4Muxer::create(config);
    expect(result.ok(), "显式 overwrite muxer 创建失败");
    auto muxer = std::move(result).value();
    expect(muxer->writeSample(makeSample(0, true, hvcc)).ok(),
           "overwrite 失败场景首样本写入失败");
    auto invalid = makeSample(1001, false, hvcc);
    invalid.dts = {};
    expect(!muxer->writeSample(invalid),
           "overwrite 失败场景没有触发错误");
    expect(readText(path) == sentinel,
           "失败清理破坏了原有有效目标");
    std::remove(path.c_str());
}

void testOverwriteDoesNotFollowAliasEntry() {
    const auto hvcc = makeHvcc();
    const std::string victim = temporaryPath("alias_victim");
    const std::string output = temporaryPath("alias_output");
    std::remove(victim.c_str());
    std::remove(output.c_str());
    const std::string sentinel = "victim-must-survive";
    writeText(victim, sentinel);
    expect(::symlink(victim.c_str(), output.c_str()) == 0,
           "无法创建输出符号链接 fixture");

    auto config = makeConfig(output);
    config.overwrite_existing = true;
    auto result = HevcMp4Muxer::create(config);
    expect(result.ok(), "符号链接覆盖 muxer 创建失败");
    auto muxer = std::move(result).value();
    expect(muxer->writeSample(makeSample(0, true, hvcc)).ok() &&
               muxer->finish().ok(),
           "符号链接覆盖输出失败");
    expect(readText(victim) == sentinel,
           "原子覆盖跟随符号链接破坏了 victim");
    struct stat output_info {};
    expect(::lstat(output.c_str(), &output_info) == 0 &&
               S_ISREG(output_info.st_mode),
           "原子覆盖没有把符号链接目录项替换为普通 MP4");
    std::remove(output.c_str());
    std::remove(victim.c_str());
}

}  // namespace

int main() {
    if (!panostitchkit::ffmpegHevcMp4MuxAvailable()) {
        auto result = HevcMp4Muxer::create(makeConfig("unused.mp4"));
        expect(!result && result.status().code == ErrorCode::unsupported,
               "stub 没有返回 unsupported");
        std::cout << "hevc_mp4_muxer tests skipped: FFmpeg mux unavailable\n";
        return 0;
    }
    testInvalidConfig();
    testExplicitStreamDepth();
    testFirstSampleContract();
    testSuccessfulMuxAndIdempotentFinish();
    testFailureRemovesPartialOutput();
    testDestructorRemovesUnfinishedOutput();
    testAtomicNoReplaceClosesRace();
    testExistingTargetRequiresExplicitOverwrite();
    testOverwriteFailurePreservesExistingTarget();
    testOverwriteDoesNotFollowAliasEntry();
    std::cout << "hevc_mp4_muxer tests passed\n";
    return 0;
}
