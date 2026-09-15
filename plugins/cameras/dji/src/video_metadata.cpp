#include "pano/cameras/dji/video_metadata.hpp"

#include <fstream>
#include "pano/core/timeline.hpp"

#include "pano/cameras/dji/metadata_schema.hpp"
#include "pano/containers/isobmff/reader.hpp"

namespace pano::cameras::dji {
namespace {

namespace isobmff = pano::containers::isobmff;

// djmd 是主元数据轨，xtmd 是扩展轨。最多取两条——参考实现如此，
// 多出来的是同一份数据的另一种封装。
constexpr std::uint32_t kAcceptedEntryTypes[] = {
    isobmff::fourcc('d', 'j', 'm', 'd'),
    isobmff::fourcc('x', 't', 'm', 'd'),
};
constexpr std::size_t kMaximumMetadataTracks = 2;

Error malformed(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     std::move(message));
}

Result<VideoMetadata> parseSource(const isobmff::RandomAccessSource& source) {
    if (source.size() < 8) {
        return malformed("文件太短，不可能是 ISO BMFF");
    }
    TimelineScope indexPhase{"metadata.index"};
    Result<isobmff::SampleIndex> index =
        isobmff::findSamples(source, kAcceptedEntryTypes,
                             kMaximumMetadataTracks);
    if (!index) return std::move(index).error();
    const isobmff::SampleIndex samples = std::move(index).value();

    indexPhase.finish();
    TimelineScope payloadPhase{"metadata.payloads"};
    VideoMetadata out;
    out.trackCount = samples.trackCount;
    out.sampleCount = samples.samples.size();
    for (const isobmff::SampleReference& reference : samples.samples) {
        if (out.trackIndices.empty() ||
            out.trackIndices.back() != reference.track) {
            out.trackIndices.push_back(reference.track);
        }
    }

    // 第一遍：只认机型。帧的字段号取决于它，所以必须先定下来。
    std::vector<std::vector<std::uint8_t>> payloads;
    payloads.reserve(samples.samples.size());
    for (const isobmff::SampleReference& reference : samples.samples) {
        Result<std::vector<std::uint8_t>> bytes =
            isobmff::readSample(source, reference);
        if (!bytes) return std::move(bytes).error();
        payloads.push_back(std::move(bytes).value());

        Result<std::string> candidate = discoverSchema(payloads.back());
        if (!candidate) return std::move(candidate).error();
        std::string name = std::move(candidate).value();
        if (name.empty()) continue;
        // 两条轨道声明不同机型说明容器被拼接过，整份文件不可信。
        if (!out.productSchema.empty() && out.productSchema != name) {
            return malformed("元数据轨道声明了互相冲突的机型");
        }
        out.productSchema = std::move(name);
    }

    payloadPhase.finish();
    TimelineScope parsePhase{"metadata.parse"};
    // 第二遍：按机型解内容。schema 为 nullptr 时帧解析走结构推断。
    const MetadataSchema* schema = schemaFor(out.productSchema);
    for (std::size_t item = 0; item < payloads.size(); ++item) {
        const std::span<const std::uint8_t> payload(payloads[item]);
        if (!out.calibration.has_value()) {
            Result<std::optional<PanoramaCalibration>> calibration =
                parsePanoramaCalibration(payload, out.productSchema);
            if (!calibration) return std::move(calibration).error();
            if (calibration.value().has_value()) {
                out.calibrationLensModel = calibration.value()->lensModel;
                out.calibration = std::move(calibration).value();
            }
        }

        Result<SampleContents> contents = parseProductSample(
            payload, schema, samples.samples[item].track,
            samples.samples[item].sample);
        if (!contents) return std::move(contents).error();
        SampleContents sample = std::move(contents).value();

        if (Status status = mergeClipMetadata(out.clip, sample.clip); !status) {
            return std::move(status).error();
        }
        out.imuFrames.insert(out.imuFrames.end(),
                             std::make_move_iterator(sample.imuFrames.begin()),
                             std::make_move_iterator(sample.imuFrames.end()));
        out.temperatureFrames.insert(
            out.temperatureFrames.end(),
            std::make_move_iterator(sample.temperatureFrames.begin()),
            std::make_move_iterator(sample.temperatureFrames.end()));
        out.exposureFrames.insert(
            out.exposureFrames.end(),
            std::make_move_iterator(sample.exposureFrames.begin()),
            std::make_move_iterator(sample.exposureFrames.end()));
    }

    // oq101 的 ProductMeta ITD 在 wire 上是负值（实机素材为 -275），但增稳
    // 构造之后按传感器高度写入真正参与采样的正值。原值留在 clip 里审计。
    if ((out.productSchema == "oq101" || out.productSchema == "oq102") &&
        out.clip.sensorHeight.has_value()) {
        if (*out.clip.sensorHeight == 3840U) {
            out.eisItdValue = 275;
        } else if (*out.clip.sensorHeight == 1920U) {
            out.eisItdValue = 267;
        }
    }
    return out;
}

}  // namespace

Result<VideoMetadata> parseVideoMetadata(std::span<const std::uint8_t> data) {
    if (data.data() == nullptr || data.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "元数据输入为空");
    }
    const isobmff::MemorySource source(data);
    return parseSource(source);
}

Result<VideoMetadata> readVideoMetadata(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return makeError(domain::contracts, ErrorCode::ioError,
                         "无法打开视频：" + path);
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff end = stream.tellg();
    if (end < 0) {
        return makeError(domain::contracts, ErrorCode::ioError,
                         "无法确定视频大小：" + path);
    }
    stream.seekg(0, std::ios::beg);
    const isobmff::FileSource source(stream,
                                     static_cast<std::uint64_t>(end));
    return parseSource(source);
}

}  // namespace pano::cameras::dji
