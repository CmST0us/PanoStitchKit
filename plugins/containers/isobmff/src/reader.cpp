#include "pano/containers/isobmff/reader.hpp"

#include <algorithm>
#include <cstring>
#include <istream>
#include <limits>
#include <set>

namespace pano::containers::isobmff {
namespace {

constexpr std::uint32_t kMoov = fourcc('m', 'o', 'o', 'v');
constexpr std::uint32_t kTrak = fourcc('t', 'r', 'a', 'k');
constexpr std::uint32_t kMdia = fourcc('m', 'd', 'i', 'a');
constexpr std::uint32_t kMinf = fourcc('m', 'i', 'n', 'f');
constexpr std::uint32_t kStbl = fourcc('s', 't', 'b', 'l');
constexpr std::uint32_t kStsd = fourcc('s', 't', 's', 'd');
constexpr std::uint32_t kStsz = fourcc('s', 't', 's', 'z');
constexpr std::uint32_t kStz2 = fourcc('s', 't', 'z', '2');
constexpr std::uint32_t kStsc = fourcc('s', 't', 's', 'c');
constexpr std::uint32_t kStco = fourcc('s', 't', 'c', 'o');
constexpr std::uint32_t kCo64 = fourcc('c', 'o', '6', '4');

Error malformed(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     std::move(message));
}
Error outOfBounds(std::string message) {
    return makeError(domain::contracts, ErrorCode::outOfBounds,
                     std::move(message));
}

// offset + length 落在 capacity 内，且加法不溢出。
bool rangeFits(std::uint64_t offset, std::uint64_t length,
               std::uint64_t capacity) noexcept {
    return offset <= capacity && length <= capacity - offset;
}

std::uint32_t be32(const std::uint8_t* data) noexcept {
    return (static_cast<std::uint32_t>(data[0]) << 24U) |
           (static_cast<std::uint32_t>(data[1]) << 16U) |
           (static_cast<std::uint32_t>(data[2]) << 8U) |
           static_cast<std::uint32_t>(data[3]);
}

std::uint64_t be64(const std::uint8_t* data) noexcept {
    return (static_cast<std::uint64_t>(be32(data)) << 32U) | be32(data + 4);
}

struct Box {
    std::uint64_t begin = 0;
    std::uint64_t payload = 0;
    std::uint64_t end = 0;
    std::uint32_t type = 0;
};

Result<Box> readBox(const RandomAccessSource& source, std::uint64_t offset,
                    std::uint64_t parentEnd) {
    std::uint8_t header[16]{};
    if (!rangeFits(offset, 8, parentEnd) || !source.read(offset, header, 8)) {
        return outOfBounds("ISO BMFF 盒子头被截断");
    }

    const std::uint32_t size32 = be32(header);
    const std::uint32_t type = be32(header + 4);
    std::uint64_t headerSize = 8;
    std::uint64_t boxSize = size32;
    if (size32 == 1) {
        // 扩展大小：真正的长度在头之后的 8 个字节里。
        if (!rangeFits(offset, 16, parentEnd) ||
            !source.read(offset + 8, header + 8, 8)) {
            return outOfBounds("扩展的 ISO BMFF 盒子头被截断");
        }
        headerSize = 16;
        boxSize = be64(header + 8);
    } else if (size32 == 0) {
        // 0 表示"一直到父盒子结束"。
        boxSize = parentEnd - offset;
    }
    if (boxSize < headerSize || !rangeFits(offset, boxSize, parentEnd) ||
        !rangeFits(offset, boxSize, source.size())) {
        return malformed("ISO BMFF 盒子长度无效");
    }
    return Box{offset, offset + headerSize, offset + boxSize, type};
}

Result<std::vector<Box>> childBoxes(const RandomAccessSource& source,
                                    std::uint64_t begin, std::uint64_t end) {
    if (begin > end || end > source.size()) {
        return outOfBounds("ISO BMFF 子盒子范围落在源之外");
    }
    std::vector<Box> output;
    std::uint64_t offset = begin;
    while (offset < end) {
        if (end - offset < 8) return malformed("尾部字节不足以构成一个盒子");
        Result<Box> box = readBox(source, offset, end);
        if (!box) return std::move(box).error();
        const Box value = box.value();
        // 长度为零的盒子会让遍历原地打转。
        if (value.end <= offset) return malformed("ISO BMFF 子盒子没有推进");
        output.push_back(value);
        offset = value.end;
    }
    return output;
}

const Box* firstBox(const std::vector<Box>& boxes, std::uint32_t type) {
    const auto found =
        std::find_if(boxes.begin(), boxes.end(),
                     [type](const Box& box) { return box.type == type; });
    return found == boxes.end() ? nullptr : &*found;
}

Result<std::vector<std::uint8_t>> boxPayload(const RandomAccessSource& source,
                                             const Box& box) {
    const std::uint64_t length = box.end - box.payload;
    if (length > std::numeric_limits<std::size_t>::max()) {
        return outOfBounds("ISO BMFF 盒子超出本进程可寻址的大小");
    }
    std::vector<std::uint8_t> output(static_cast<std::size_t>(length));
    if (!output.empty() &&
        !source.read(box.payload, output.data(), output.size())) {
        return makeError(domain::contracts, ErrorCode::ioError,
                         "无法读取 ISO BMFF 盒子内容");
    }
    return output;
}

Result<Box> findSampleTable(const RandomAccessSource& source,
                            const Box& track) {
    // trak → mdia → minf → stbl。缺任何一层都不是可用的轨道。
    struct Level {
        std::uint32_t type;
        const char* missing;
    };
    const Level levels[] = {{kMdia, "轨道没有 mdia 盒子"},
                            {kMinf, "轨道没有 minf 盒子"},
                            {kStbl, "轨道没有 stbl 盒子"}};
    Box current = track;
    for (const Level& level : levels) {
        Result<std::vector<Box>> children =
            childBoxes(source, current.payload, current.end);
        if (!children) return std::move(children).error();
        const Box* found = firstBox(children.value(), level.type);
        if (found == nullptr) return malformed(level.missing);
        current = *found;
    }
    return current;
}

// 返回被接受的样本条目编号（1 起）。
Result<std::set<std::uint32_t>> acceptedDescriptions(
    const RandomAccessSource& source, const Box& stsd,
    std::span<const std::uint32_t> acceptedTypes) {
    Result<std::vector<std::uint8_t>> payloadResult = boxPayload(source, stsd);
    if (!payloadResult) return std::move(payloadResult).error();
    const std::vector<std::uint8_t>& payload = payloadResult.value();
    if (payload.size() < 8) return malformed("stsd 内容被截断");

    const std::uint32_t count = be32(payload.data() + 4);
    std::size_t offset = 8;
    std::set<std::uint32_t> accepted;
    for (std::uint32_t index = 1; index <= count; ++index) {
        if (offset > payload.size() || payload.size() - offset < 8) {
            return malformed("stsd 样本条目被截断");
        }
        const std::uint32_t entrySize = be32(payload.data() + offset);
        const std::uint32_t entryType = be32(payload.data() + offset + 4);
        if (entrySize < 8 || entrySize > payload.size() - offset) {
            return malformed("stsd 样本条目长度无效");
        }
        if (std::find(acceptedTypes.begin(), acceptedTypes.end(), entryType) !=
            acceptedTypes.end()) {
            accepted.insert(index);
        }
        offset += entrySize;
    }
    return accepted;
}

Result<std::vector<std::uint32_t>> sampleSizes(const RandomAccessSource& source,
                                               const Box& box) {
    Result<std::vector<std::uint8_t>> payloadResult = boxPayload(source, box);
    if (!payloadResult) return std::move(payloadResult).error();
    const std::vector<std::uint8_t>& payload = payloadResult.value();

    if (box.type == kStsz) {
        if (payload.size() < 12) return malformed("stsz 内容被截断");
        // 固定长度不为零时数组不存在，所有样本同一大小。
        const std::uint32_t fixedSize = be32(payload.data() + 4);
        const std::uint32_t count = be32(payload.data() + 8);
        if (fixedSize == 0 &&
            static_cast<std::uint64_t>(count) * 4U > payload.size() - 12U) {
            return malformed("stsz 样本长度数组被截断");
        }
        std::vector<std::uint32_t> output(count, fixedSize);
        if (fixedSize == 0) {
            for (std::uint32_t index = 0; index < count; ++index) {
                output[index] = be32(payload.data() + 12U + index * 4U);
            }
        }
        return output;
    }

    if (box.type != kStz2 || payload.size() < 12) {
        return malformed("紧凑样本长度盒子被截断");
    }
    const std::uint8_t fieldSize = payload[7];
    const std::uint32_t count = be32(payload.data() + 8);
    std::uint64_t encodedSize = 0;
    if (fieldSize == 4) {
        encodedSize = (static_cast<std::uint64_t>(count) + 1U) / 2U;
    } else if (fieldSize == 8) {
        encodedSize = count;
    } else if (fieldSize == 16) {
        encodedSize = static_cast<std::uint64_t>(count) * 2U;
    } else {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "stz2 使用了不支持的字段宽度");
    }
    if (encodedSize > payload.size() - 12U) {
        return malformed("stz2 样本长度数组被截断");
    }
    std::vector<std::uint32_t> output(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        if (fieldSize == 4) {
            const std::uint8_t packed = payload[12U + index / 2U];
            output[index] = (index & 1U) == 0 ? packed >> 4U : packed & 0x0FU;
        } else if (fieldSize == 8) {
            output[index] = payload[12U + index];
        } else {
            output[index] = static_cast<std::uint32_t>(
                (payload[12U + index * 2U] << 8U) | payload[13U + index * 2U]);
        }
    }
    return output;
}

struct SampleToChunk {
    std::uint32_t firstChunk = 0;
    std::uint32_t samplesPerChunk = 0;
    std::uint32_t description = 0;
};

Result<std::vector<SampleToChunk>> sampleToChunk(
    const RandomAccessSource& source, const Box& stsc) {
    Result<std::vector<std::uint8_t>> payloadResult = boxPayload(source, stsc);
    if (!payloadResult) return std::move(payloadResult).error();
    const std::vector<std::uint8_t>& payload = payloadResult.value();
    if (payload.size() < 8) return malformed("stsc 内容被截断");

    const std::uint32_t count = be32(payload.data() + 4);
    if (static_cast<std::uint64_t>(count) * 12U > payload.size() - 8U) {
        return malformed("stsc 条目数组被截断");
    }
    std::vector<SampleToChunk> output;
    output.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const std::uint8_t* entry = payload.data() + 8U + index * 12U;
        const SampleToChunk value{be32(entry), be32(entry + 4),
                                  be32(entry + 8)};
        // 条目必须严格递增：不递增的表会让下面的遍历读到错误的分组。
        if (value.firstChunk == 0 || value.samplesPerChunk == 0 ||
            value.description == 0 ||
            (!output.empty() && value.firstChunk <= output.back().firstChunk)) {
            return malformed("stsc 条目无效或未按 chunk 递增");
        }
        output.push_back(value);
    }
    if (output.empty() || output.front().firstChunk != 1) {
        return malformed("stsc 没有描述第一个 chunk");
    }
    return output;
}

Result<std::vector<std::uint64_t>> chunkOffsets(
    const RandomAccessSource& source, const Box& box) {
    Result<std::vector<std::uint8_t>> payloadResult = boxPayload(source, box);
    if (!payloadResult) return std::move(payloadResult).error();
    const std::vector<std::uint8_t>& payload = payloadResult.value();
    if (payload.size() < 8) return malformed("chunk 偏移盒子被截断");

    const std::uint32_t count = be32(payload.data() + 4);
    const std::size_t width = box.type == kCo64 ? 8 : 4;
    if (static_cast<std::uint64_t>(count) * width > payload.size() - 8U) {
        return malformed("chunk 偏移数组被截断");
    }
    std::vector<std::uint64_t> output;
    output.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const std::uint8_t* entry = payload.data() + 8U + index * width;
        output.push_back(width == 8 ? be64(entry) : be32(entry));
    }
    return output;
}

Result<std::vector<SampleReference>> referencesForTrack(
    const RandomAccessSource& source, const Box& stbl, std::size_t trackIndex,
    std::span<const std::uint32_t> acceptedTypes) {
    Result<std::vector<Box>> children =
        childBoxes(source, stbl.payload, stbl.end);
    if (!children) return std::move(children).error();

    const Box* stsd = firstBox(children.value(), kStsd);
    const Box* stsz = firstBox(children.value(), kStsz);
    if (stsz == nullptr) stsz = firstBox(children.value(), kStz2);
    const Box* stsc = firstBox(children.value(), kStsc);
    const Box* offsets = firstBox(children.value(), kStco);
    if (offsets == nullptr) offsets = firstBox(children.value(), kCo64);

    // 没有 stsd 的轨道不是"损坏"，只是不是我们要的轨道。
    if (stsd == nullptr) return std::vector<SampleReference>{};
    Result<std::set<std::uint32_t>> descriptions =
        acceptedDescriptions(source, *stsd, acceptedTypes);
    if (!descriptions) return std::move(descriptions).error();
    if (descriptions.value().empty()) return std::vector<SampleReference>{};

    // 到这里已经确定是要找的轨道，缺表就是真的不支持了。
    if (stsz == nullptr || stsc == nullptr || offsets == nullptr) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "目标轨道没有经典样本表");
    }

    Result<std::vector<std::uint32_t>> sizes = sampleSizes(source, *stsz);
    if (!sizes) return std::move(sizes).error();
    Result<std::vector<SampleToChunk>> mapping = sampleToChunk(source, *stsc);
    if (!mapping) return std::move(mapping).error();
    Result<std::vector<std::uint64_t>> chunks = chunkOffsets(source, *offsets);
    if (!chunks) return std::move(chunks).error();

    std::vector<SampleReference> output;
    std::size_t sampleIndex = 0;
    std::size_t mappingIndex = 0;
    for (std::size_t chunkIndex = 0; chunkIndex < chunks.value().size();
         ++chunkIndex) {
        const auto oneBasedChunk = static_cast<std::uint32_t>(chunkIndex + 1U);
        while (mappingIndex + 1U < mapping.value().size() &&
               mapping.value()[mappingIndex + 1U].firstChunk <= oneBasedChunk) {
            ++mappingIndex;
        }
        const SampleToChunk& entry = mapping.value()[mappingIndex];
        std::uint64_t sampleOffset = chunks.value()[chunkIndex];
        for (std::uint32_t inChunk = 0; inChunk < entry.samplesPerChunk;
             ++inChunk) {
            if (sampleIndex >= sizes.value().size()) {
                return malformed("stsc 描述的样本数多于 stsz");
            }
            const std::uint32_t size = sizes.value()[sampleIndex];
            if (!rangeFits(sampleOffset, size, source.size())) {
                return outOfBounds("样本落在媒体文件之外");
            }
            if (descriptions.value().count(entry.description) != 0) {
                output.push_back({sampleOffset, size, trackIndex, sampleIndex});
            }
            if (sampleOffset >
                std::numeric_limits<std::uint64_t>::max() - size) {
                return outOfBounds("样本偏移溢出");
            }
            sampleOffset += size;
            ++sampleIndex;
        }
    }
    // 少于 stsz 说明表不自洽；这会让后面的样本序号与时间轴错位。
    if (sampleIndex != sizes.value().size()) {
        return malformed("stsc 描述的样本数少于 stsz");
    }
    return output;
}

}  // namespace

bool MemorySource::read(std::uint64_t offset, void* destination,
                        std::size_t count) const {
    if (!rangeFits(offset, count, size_)) return false;
    if (count != 0) {
        std::memcpy(destination, data_ + static_cast<std::size_t>(offset),
                    count);
    }
    return true;
}

bool FileSource::read(std::uint64_t offset, void* destination,
                      std::size_t count) const {
    if (!rangeFits(offset, count, size_) ||
        offset > static_cast<std::uint64_t>(
                     std::numeric_limits<std::streamoff>::max()) ||
        count > static_cast<std::size_t>(
                    std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!stream_) return false;
    stream_.read(static_cast<char*>(destination),
                 static_cast<std::streamsize>(count));
    // 读到文件尾但字节数够，仍然算成功——最后一个样本常常正好贴着尾部。
    return stream_.good() ||
           (stream_.eof() &&
            static_cast<std::size_t>(stream_.gcount()) == count);
}

Result<SampleIndex> findSamples(const RandomAccessSource& source,
                                std::span<const std::uint32_t> acceptedTypes,
                                std::size_t maxTracks) {
    Result<std::vector<Box>> topLevel = childBoxes(source, 0, source.size());
    if (!topLevel) return std::move(topLevel).error();

    SampleIndex index;
    std::size_t sourceTrackIndex = 0;
    for (const Box& top : topLevel.value()) {
        if (top.type != kMoov) continue;
        Result<std::vector<Box>> moovChildren =
            childBoxes(source, top.payload, top.end);
        if (!moovChildren) return std::move(moovChildren).error();
        for (const Box& track : moovChildren.value()) {
            if (track.type != kTrak) continue;
            Result<Box> stbl = findSampleTable(source, track);
            if (!stbl) {
                // 结构不完整的轨道跳过，但序号仍然推进：诊断要能指回
                // 原始文件里的第几条轨道。
                ++sourceTrackIndex;
                continue;
            }
            Result<std::vector<SampleReference>> references =
                referencesForTrack(source, stbl.value(), sourceTrackIndex,
                                   acceptedTypes);
            if (!references) return std::move(references).error();
            if (!references.value().empty() && index.trackCount < maxTracks) {
                ++index.trackCount;
                index.samples.insert(index.samples.end(),
                                     references.value().begin(),
                                     references.value().end());
            }
            ++sourceTrackIndex;
        }
    }
    if (index.trackCount == 0) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "文件里没有目标类型的轨道");
    }
    return index;
}

Result<std::vector<std::uint8_t>> readSample(
    const RandomAccessSource& source, const SampleReference& reference) {
    std::vector<std::uint8_t> bytes(reference.size);
    if (!bytes.empty() &&
        !source.read(reference.offset, bytes.data(), bytes.size())) {
        return makeError(domain::contracts, ErrorCode::ioError,
                         "无法读取样本内容");
    }
    return bytes;
}

}  // namespace pano::containers::isobmff
