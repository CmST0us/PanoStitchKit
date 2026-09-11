// MP4 封装器的契约测试。
//
// 这一层的价值在**拒绝**与**原子提交**：配置不合法要在碰文件之前失败，写入过程
// 中失败不能留下半个文件，也不能动到 outputPath 已经指向的对象。
//
// 没有 FFmpeg 时整体返回 77：那时 available() 为 false、create() 返回
// unsupported，这本身就是契约的一部分。

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "pano/containers/mp4/hevc_muxer.hpp"

namespace {

using namespace pano::containers::mp4;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::filesystem::path scratchDir() {
    return std::filesystem::temp_directory_path() / "pano_mp4_contract";
}

MuxerConfig baseConfig(const std::string& output) {
    MuxerConfig config;
    config.outputPath = output;
    config.width = 640;
    config.height = 320;
    config.timeBase = {1, 30000};
    config.frameRate = {30000, 1001};
    config.color = {pano::ColorSpec::Primaries::bt709,
                    pano::ColorSpec::Transfer::bt709,
                    pano::ColorSpec::Matrix::bt709,
                    pano::ColorSpec::Range::limited};
    return config;
}

void testConfigRejections() {
    std::printf("配置校验\n");
    const std::filesystem::path dir = scratchDir();
    std::filesystem::create_directories(dir);
    const std::string output = (dir / "out.mp4").string();

    check(!HevcMuxer::create(baseConfig("")), "空输出路径被拒绝");
    check(!HevcMuxer::create(baseConfig("https://example.com/a.mp4")),
          "URL 被拒绝");
    {
        MuxerConfig config = baseConfig(output);
        config.width = 0;
        check(!HevcMuxer::create(config), "零宽被拒绝");
        config.width = 641;
        check(!HevcMuxer::create(config), "奇数宽被拒绝");
    }
    {
        MuxerConfig config = baseConfig(output);
        config.timeBase = {0, 30000};
        check(!HevcMuxer::create(config), "非法 time_base 被拒绝");
        // 非最简分数：容器里写非最简时基会让某些播放器算错时长。
        config.timeBase = {2, 60000};
        check(!HevcMuxer::create(config), "非最简 time_base 被拒绝");
    }
    {
        MuxerConfig config = baseConfig(output);
        config.color.primaries = pano::ColorSpec::Primaries::bt2020;
        check(!HevcMuxer::create(config), "非 BT.709 被拒绝");
    }
    {
        MuxerConfig config = baseConfig(output);
        config.pixelRange = pano::containers::osv::PixelRange::fullRange;
        check(!HevcMuxer::create(config), "Main10 要求 limited range");
    }
    // 合法配置：只验证不建文件。
    {
        auto muxer = HevcMuxer::create(baseConfig(output));
        check(muxer.operator bool(), "合法配置创建成功");
        check(!std::filesystem::exists(output),
              "创建时不提前建出目标文件");
        check(muxer && muxer.value()->sampleCount() == 0, "初始样本数为零");
        check(muxer && !muxer.value()->finished(), "初始未 finish");
    }
    // 目标已存在且不允许覆盖。
    {
        const std::string existing = (dir / "existing.mp4").string();
        if (std::FILE* file = std::fopen(existing.c_str(), "wb")) {
            std::fputc('x', file);
            std::fclose(file);
        }
        check(!HevcMuxer::create(baseConfig(existing)),
              "目标已存在且不允许覆盖时被拒绝");
        MuxerConfig config = baseConfig(existing);
        config.overwriteExisting = true;
        check(HevcMuxer::create(config).operator bool(),
              "显式允许覆盖时创建成功");
        std::filesystem::remove(existing);
    }
    std::filesystem::remove_all(dir);
}

void testSampleRejections() {
    std::printf("样本校验\n");
    const std::filesystem::path dir = scratchDir();
    std::filesystem::create_directories(dir);
    const std::string output = (dir / "samples.mp4").string();
    auto created = HevcMuxer::create(baseConfig(output));
    if (!created) {
        check(false, "创建失败");
        return;
    }
    HevcMuxer& muxer = *created.value();

    // 首个样本必须是同步帧并带 hvcC。非同步帧先到就失败闭合——没有参数集的
    // 文件播放器打不开，而那要到播放时才发现。
    VideoSample sample;
    sample.data = {0, 0, 0, 2, 0x26, 0x01};
    sample.presentationTime = pano::MediaTime::makeUnchecked(0, 30000,
                                                             pano::clocks::presentation);
    sample.decodeTime = pano::MediaTime::makeUnchecked(0, 30000, pano::clocks::decode);
    sample.duration = pano::MediaTime::makeUnchecked(1001, 30000,
                                                     pano::clocks::presentation);
    check(!muxer.writeSample(sample), "首个样本不是同步帧被拒绝");

    sample.keyframe = true;
    check(!muxer.writeSample(sample), "同步帧缺 hvcC 被拒绝");

    sample.decoderConfigurationRecord = {1, 2, 3};
    check(!muxer.writeSample(sample), "hvcC 不合法被拒绝");

    check(!muxer.finish(), "一个样本都没写就 finish 被拒绝");
    check(!std::filesystem::exists(output), "失败后没有留下目标文件");
    std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
    if (!available()) {
        std::printf("这个构建没有 FFmpeg，MP4 封装不可用。\n");
        MuxerConfig config;
        config.outputPath = "whatever.mp4";
        const bool rejected = !HevcMuxer::create(config);
        std::printf("  %s create() 返回明确的错误而不是崩溃\n",
                    rejected ? "[ok]  " : "[FAIL]");
        return rejected ? 77 : 1;
    }
    testConfigRejections();
    testSampleRejections();
    std::printf("\n%s\n", failures == 0 ? "全部通过" : "有失败项");
    return failures == 0 ? 0 : 1;
}
