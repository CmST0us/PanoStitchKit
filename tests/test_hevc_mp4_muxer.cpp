#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "panostitchkit/hevc_configuration.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"

#ifdef PANOSTITCHKIT_TEST_FFMPEG_MUX
extern "C" {
#include <libavformat/avformat.h>
}
#endif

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
using panostitchkit::OsvOpaqueStreamInfo;
using panostitchkit::OsvOpaquePacket;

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

OsvOpaqueStreamInfo audioStream(int index = 2) {
    OsvOpaqueStreamInfo s;
    s.stream_index = index;
    s.media_type = panostitchkit::OsvMediaType::audio;
    s.codec_name = "aac";
    s.time_base = {1, 48000};
    s.sample_rate = 48000;
    s.channel_count = 2;
    s.codec_extradata = {0x11, 0x90};
    return s;
}

OsvOpaquePacket audioPacket(std::int64_t dts = 0, int index = 2) {
    OsvOpaquePacket p;
    p.stream_index = index;
    p.original_timing = {{1, 48000}, dts, dts, 1024};
    p.data = {0x21, 0x10, 0x04, static_cast<std::uint8_t>(dts / 1024)};
    p.keyframe = true;
    return p;
}

void testAudioContracts() {
    const auto path = temporaryPath("aac_contracts");
    std::remove(path.c_str());
    for (const auto& change : std::vector<std::function<void(OsvOpaqueStreamInfo&)>>{
             [](auto& s){s.codec_name="mp3";}, [](auto& s){s.codec_extradata={};},
             [](auto& s){s.sample_rate=44100;}, [](auto& s){s.channel_count=6;},
             [](auto& s){s.time_base={};}, [](auto& s){s.stream_index=-1;},
             [](auto& s){s.codec_extradata[1]|=1;}}) {
        auto s=audioStream(); change(s);
        expect(!HevcMp4Muxer::create(makeConfig(path), {s}), "invalid AAC config accepted");
    }
    expect(!HevcMp4Muxer::create(makeConfig(path), {audioStream(),audioStream()}), "duplicate AAC index accepted");
    expect(!HevcMp4Muxer::create(makeConfig(path), std::vector<OsvOpaqueStreamInfo>(9,audioStream())), "9 AAC tracks accepted");
    const auto hvcc=makeHvcc();
    for (bool after_video : {false,true}) {
        for (const auto& change : std::vector<std::function<void(OsvOpaquePacket&)>>{
                 [](auto& p){p.stream_index=9;}, [](auto& p){p.data.clear();},
                 [](auto& p){p.original_timing.pts.reset();}, [](auto& p){p.original_timing.dts.reset();},
                 [](auto& p){p.original_timing.pts=10;}, [](auto& p){p.original_timing.duration=0;},
                 [](auto& p){p.original_timing.time_base={};},
                 [](auto& p){p.original_timing.time_base={1,96001};},
                 [](auto& p){p.original_timing.pts=p.original_timing.dts=0;},
                 [](auto& p){p.original_timing.pts=p.original_timing.dts=std::numeric_limits<std::int64_t>::max();},
                 [](auto& p){p.original_timing.time_base={2147483647,1};
                             p.original_timing.pts=p.original_timing.dts=std::int64_t(1)<<40;},
                 [](auto& p){p.side_data.push_back({-1,{1,2,3}});},
                 [](auto& p){p.data.resize(1024*1024+1);}}) {
            auto config=makeConfig(path); config.overwrite_existing=true;
            writeText(path,"preserved");
            auto muxer=std::move(HevcMp4Muxer::create(config,{audioStream()})).value();
            expect(muxer->writeAudioPacket(audioPacket()).ok(), "AAC prefix rejected");
            if(after_video)expect(muxer->writeSample(makeSample(0,true,hvcc)).ok(), "AAC video header failed");
            auto packet=audioPacket(1024); change(packet);
            expect(!muxer->writeAudioPacket(packet), "invalid AAC packet accepted");
            expect(!muxer->finish() && readText(path)=="preserved", "AAC failure overwrote destination");
            std::remove(path.c_str());
        }
    }
    for (bool byte_limit : {false,true}) {
        auto muxer=std::move(HevcMp4Muxer::create(makeConfig(path),{audioStream()})).value();
        const unsigned limit=byte_limit?8:4096;
        for(unsigned i=0;i<limit;++i) {
            auto p=audioPacket(i*1024); if(byte_limit)p.data.resize(1024*1024);
            expect(muxer->writeAudioPacket(p).ok(), "bounded AAC prefix failed early");
        }
        auto p=audioPacket(limit*1024);
        expect(!muxer->writeAudioPacket(p), "AAC prefix exceeded budget");
        expect(!pathEntryExists(path), "AAC prefix created destination");
    }
    auto muxer=std::move(HevcMp4Muxer::create(makeConfig(path),{audioStream()})).value();
    expect(muxer->writeSample(makeSample(0,true,hvcc)).ok(),"empty audio header failed");
    expect(!muxer->finish() && !pathEntryExists(path),"empty declared AAC track accepted");
}

#ifdef PANOSTITCHKIT_TEST_FFMPEG_MUX
void testAudioPacketRoundTrip() {
    const auto path=temporaryPath("aac_roundtrip");
    std::remove(path.c_str());
    auto mono=audioStream(7); mono.sample_rate=44100; mono.time_base={1,44100};
    mono.channel_count=1; mono.codec_extradata={0x12,0x08};
    auto muxer=std::move(HevcMp4Muxer::create(makeConfig(path),{audioStream(),mono})).value();
    auto priming=audioPacket(-1024);
    priming.side_data={{AV_PKT_DATA_SKIP_SAMPLES,{0,4,0,0,0,0,0,0,0,0}}};
    expect(muxer->writeAudioPacket(priming).ok(),"negative AAC priming packet failed");
    // Alternate original stream indices and differing exact packet time bases.
    for(int i=0;i<3;++i) {
        auto stereo=audioPacket(i*1024);
        if(i==1)stereo.original_timing={{1,96000},2048,2048,2048};
        expect(muxer->writeAudioPacket(stereo).ok(),"stereo packet failed");
        auto packet=audioPacket(i*1024,7); packet.original_timing.time_base={1,44100};
        expect(muxer->writeAudioPacket(packet).ok(),"mono packet failed");
        if(i<2)expect(muxer->writeSample(makeSample(i*1001,i==0,makeHvcc())).ok(),"audio/video interleave failed");
    }
    expect(muxer->audioSampleCount()==7 && muxer->sampleCount()==2,"mixed sample counters failed");
    expect(muxer->finish().ok() && muxer->finish().ok(),"AAC finish failed");
    expect(!muxer->writeAudioPacket(audioPacket(3072)),"AAC write after finish accepted");
    AVFormatContext* input=nullptr;
    expect(avformat_open_input(&input,path.c_str(),nullptr,nullptr)>=0,"AAC MP4 reopen failed");
    expect(input->nb_streams==3,"AAC MP4 stream count failed");
    for(unsigned i=1;i<3;++i) {
        const auto& original=i==1?audioStream():mono;
        const auto* stream=input->streams[i];
        expect(stream->codecpar->codec_id==AV_CODEC_ID_AAC && stream->codecpar->sample_rate==int(original.sample_rate) &&
               stream->codecpar->ch_layout.nb_channels==int(original.channel_count),"AAC metadata changed");
        expect(stream->codecpar->extradata_size==2 &&
               std::vector<std::uint8_t>(stream->codecpar->extradata,stream->codecpar->extradata+2)==original.codec_extradata,
               "AAC AudioSpecificConfig changed");
        expect(stream->time_base.num==1 && stream->time_base.den==int(original.sample_rate),"AAC time base changed");
    }
    AVPacket* packet=av_packet_alloc();
    unsigned count[3]{};
    int status=0;
    while((status=av_read_frame(input,packet))>=0) {
        const auto index=packet->stream_index;
        expect(index>=0 && index<3,"unexpected stream index");
        if(index>0) {
            const auto ticks=(std::int64_t(count[index])-(index==1?1:0))*1024;
            const auto expected=audioPacket(ticks,index==1?2:7);
            expect(packet->pts==ticks && packet->pts==packet->dts && packet->duration==1024,
                   "AAC timestamps/duration changed");
            expect(std::vector<std::uint8_t>(packet->data,packet->data+packet->size)==expected.data,"AAC payload changed");
            if(index==1 && count[index]==0) {
                std::size_t size=0;
                const auto* skip=av_packet_get_side_data(packet,AV_PKT_DATA_SKIP_SAMPLES,&size);
                expect(skip && size==10 && std::vector<std::uint8_t>(skip,skip+size)==priming.side_data[0].data,
                       "AAC priming side data changed");
            }
        }
        ++count[index]; av_packet_unref(packet);
    }
    expect(status==AVERROR_EOF && count[0]==2 && count[1]==4 && count[2]==3,"AAC packet count changed");
    av_packet_free(&packet); avformat_close_input(&input);
    std::remove(path.c_str());
}
#endif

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
    testAudioContracts();
#ifdef PANOSTITCHKIT_TEST_FFMPEG_MUX
    testAudioPacketRoundTrip();
#endif
    std::cout << "hevc_mp4_muxer tests passed\n";
    return 0;
}
