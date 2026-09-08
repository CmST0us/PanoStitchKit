#include "panostitchkit/video_metadata.hpp"

#include "panostitchkit/eis.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <utility>

namespace panostitchkit {
namespace {

constexpr std::uint32_t fourcc(char a, char b, char c, char d) noexcept {
    return (static_cast<std::uint32_t>(static_cast<unsigned char>(a)) << 24U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(b)) << 16U) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(c)) << 8U) |
           static_cast<std::uint32_t>(static_cast<unsigned char>(d));
}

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

bool rangeFits(std::uint64_t offset,
               std::uint64_t length,
               std::uint64_t capacity) noexcept {
    return offset <= capacity && length <= capacity - offset;
}

class RandomAccessSource {
public:
    virtual ~RandomAccessSource() = default;
    virtual std::uint64_t size() const noexcept = 0;
    virtual bool read(std::uint64_t offset,
                      void* destination,
                      std::size_t count) const = 0;
};

class MemorySource final : public RandomAccessSource {
public:
    MemorySource(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size) {}

    std::uint64_t size() const noexcept override { return size_; }

    bool read(std::uint64_t offset,
              void* destination,
              std::size_t count) const override {
        if (data_ == nullptr || !rangeFits(offset, count, size_)) {
            return false;
        }
        std::memcpy(destination, data_ + static_cast<std::size_t>(offset), count);
        return true;
    }

private:
    const std::uint8_t* data_;
    std::size_t size_;
};

class FileSource final : public RandomAccessSource {
public:
    FileSource(std::ifstream& stream, std::uint64_t size)
        : stream_(stream), size_(size) {}

    std::uint64_t size() const noexcept override { return size_; }

    bool read(std::uint64_t offset,
              void* destination,
              std::size_t count) const override {
        if (!rangeFits(offset, count, size_) ||
            offset > static_cast<std::uint64_t>(
                         std::numeric_limits<std::streamoff>::max()) ||
            count > static_cast<std::size_t>(
                        std::numeric_limits<std::streamsize>::max())) {
            return false;
        }
        stream_.clear();
        stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!stream_) {
            return false;
        }
        stream_.read(static_cast<char*>(destination),
                     static_cast<std::streamsize>(count));
        return stream_.good() ||
               (stream_.eof() && static_cast<std::size_t>(stream_.gcount()) == count);
    }

private:
    std::ifstream& stream_;
    std::uint64_t size_;
};

std::uint32_t be32(const std::uint8_t* data) noexcept {
    return (static_cast<std::uint32_t>(data[0]) << 24U) |
           (static_cast<std::uint32_t>(data[1]) << 16U) |
           (static_cast<std::uint32_t>(data[2]) << 8U) |
           static_cast<std::uint32_t>(data[3]);
}

std::uint64_t be64(const std::uint8_t* data) noexcept {
    return (static_cast<std::uint64_t>(be32(data)) << 32U) |
           be32(data + 4);
}

struct Box {
    std::uint64_t begin = 0;
    std::uint64_t payload = 0;
    std::uint64_t end = 0;
    std::uint32_t type = 0;
};

Result<Box> readBox(const RandomAccessSource& source,
                    std::uint64_t offset,
                    std::uint64_t parent_end) {
    std::uint8_t header[16]{};
    if (!rangeFits(offset, 8, parent_end) ||
        !source.read(offset, header, 8)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "ISO BMFF box header is truncated");
    }

    const std::uint32_t size32 = be32(header);
    const std::uint32_t type = be32(header + 4);
    std::uint64_t header_size = 8;
    std::uint64_t box_size = size32;
    if (size32 == 1) {
        if (!rangeFits(offset, 16, parent_end) ||
            !source.read(offset + 8, header + 8, 8)) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "extended ISO BMFF box header is truncated");
        }
        header_size = 16;
        box_size = be64(header + 8);
    } else if (size32 == 0) {
        box_size = parent_end - offset;
    }
    if (box_size < header_size || !rangeFits(offset, box_size, parent_end) ||
        !rangeFits(offset, box_size, source.size())) {
        return Status::error(ErrorCode::invalid_format,
                             "ISO BMFF box size is invalid");
    }
    return Box{offset, offset + header_size, offset + box_size, type};
}

Result<std::vector<Box>> childBoxes(const RandomAccessSource& source,
                                    std::uint64_t begin,
                                    std::uint64_t end) {
    if (begin > end || end > source.size()) {
        return Status::error(ErrorCode::out_of_bounds,
                             "ISO BMFF child range is outside the source");
    }
    std::vector<Box> output;
    std::uint64_t offset = begin;
    while (offset < end) {
        if (end - offset < 8) {
            return Status::error(ErrorCode::invalid_format,
                                 "trailing bytes cannot form an ISO BMFF box");
        }
        auto box = readBox(source, offset, end);
        if (!box) {
            return box.status();
        }
        output.push_back(box.value());
        if (box.value().end <= offset) {
            return Status::error(ErrorCode::invalid_format,
                                 "ISO BMFF child box does not advance");
        }
        offset = box.value().end;
    }
    return output;
}

const Box* firstBox(const std::vector<Box>& boxes, std::uint32_t type) {
    const auto found = std::find_if(boxes.begin(), boxes.end(),
                                    [type](const Box& box) {
                                        return box.type == type;
                                    });
    return found == boxes.end() ? nullptr : &*found;
}

Result<std::vector<std::uint8_t>> boxPayload(
    const RandomAccessSource& source,
    const Box& box) {
    const std::uint64_t length64 = box.end - box.payload;
    if (length64 > std::numeric_limits<std::size_t>::max()) {
        return Status::error(ErrorCode::out_of_bounds,
                             "ISO BMFF box is too large for this process");
    }
    std::vector<std::uint8_t> output(static_cast<std::size_t>(length64));
    if (!output.empty() &&
        !source.read(box.payload, output.data(), output.size())) {
        return Status::error(ErrorCode::io_error,
                             "could not read ISO BMFF box payload");
    }
    return output;
}

Result<Box> findSampleTable(const RandomAccessSource& source,
                            const Box& track) {
    auto track_children = childBoxes(source, track.payload, track.end);
    if (!track_children) {
        return track_children.status();
    }
    const Box* mdia = firstBox(track_children.value(), kMdia);
    if (mdia == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             "track has no mdia box");
    }
    auto mdia_children = childBoxes(source, mdia->payload, mdia->end);
    if (!mdia_children) {
        return mdia_children.status();
    }
    const Box* minf = firstBox(mdia_children.value(), kMinf);
    if (minf == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             "track has no minf box");
    }
    auto minf_children = childBoxes(source, minf->payload, minf->end);
    if (!minf_children) {
        return minf_children.status();
    }
    const Box* stbl = firstBox(minf_children.value(), kStbl);
    if (stbl == nullptr) {
        return Status::error(ErrorCode::invalid_format,
                             "track has no stbl box");
    }
    return *stbl;
}

Result<std::set<std::uint32_t>> metadataDescriptions(
    const RandomAccessSource& source,
    const Box& stsd) {
    auto payload_result = boxPayload(source, stsd);
    if (!payload_result) {
        return payload_result.status();
    }
    const auto& payload = payload_result.value();
    if (payload.size() < 8) {
        return Status::error(ErrorCode::invalid_format,
                             "stsd payload is truncated");
    }
    const std::uint32_t count = be32(payload.data() + 4);
    std::size_t offset = 8;
    std::set<std::uint32_t> accepted;
    for (std::uint32_t index = 1; index <= count; ++index) {
        if (offset > payload.size() || payload.size() - offset < 8) {
            return Status::error(ErrorCode::invalid_format,
                                 "stsd sample entry is truncated");
        }
        const std::uint32_t entry_size = be32(payload.data() + offset);
        const std::uint32_t entry_type = be32(payload.data() + offset + 4);
        if (entry_size < 8 || entry_size > payload.size() - offset) {
            return Status::error(ErrorCode::invalid_format,
                                 "stsd sample entry has an invalid size");
        }
        if (entry_type == kDjiMetadataFourCC ||
            entry_type == kDjiExtendedMetadataFourCC) {
            accepted.insert(index);
        }
        offset += entry_size;
    }
    return accepted;
}

Result<std::vector<std::uint32_t>> sampleSizes(
    const RandomAccessSource& source,
    const Box& box) {
    auto payload_result = boxPayload(source, box);
    if (!payload_result) {
        return payload_result.status();
    }
    const auto& payload = payload_result.value();
    if (box.type == kStsz) {
        if (payload.size() < 12) {
            return Status::error(ErrorCode::invalid_format,
                                 "stsz payload is truncated");
        }
        const std::uint32_t fixed_size = be32(payload.data() + 4);
        const std::uint32_t count = be32(payload.data() + 8);
        if (fixed_size == 0 &&
            static_cast<std::uint64_t>(count) * 4U > payload.size() - 12U) {
            return Status::error(ErrorCode::invalid_format,
                                 "stsz sample-size array is truncated");
        }
        std::vector<std::uint32_t> output(count, fixed_size);
        if (fixed_size == 0) {
            for (std::uint32_t index = 0; index < count; ++index) {
                output[index] = be32(payload.data() + 12U + index * 4U);
            }
        }
        return output;
    }

    if (box.type != kStz2 || payload.size() < 12) {
        return Status::error(ErrorCode::invalid_format,
                             "compact sample-size box is truncated");
    }
    const std::uint8_t field_size = payload[7];
    const std::uint32_t count = be32(payload.data() + 8);
    std::uint64_t encoded_size = 0;
    if (field_size == 4) {
        encoded_size = (static_cast<std::uint64_t>(count) + 1U) / 2U;
    } else if (field_size == 8) {
        encoded_size = count;
    } else if (field_size == 16) {
        encoded_size = static_cast<std::uint64_t>(count) * 2U;
    } else {
        return Status::error(ErrorCode::unsupported,
                             "stz2 uses an unsupported field width");
    }
    if (encoded_size > payload.size() - 12U) {
        return Status::error(ErrorCode::invalid_format,
                             "stz2 sample-size array is truncated");
    }
    std::vector<std::uint32_t> output(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        if (field_size == 4) {
            const std::uint8_t packed = payload[12U + index / 2U];
            output[index] = (index & 1U) == 0 ? packed >> 4U : packed & 0x0FU;
        } else if (field_size == 8) {
            output[index] = payload[12U + index];
        } else {
            output[index] = static_cast<std::uint32_t>(
                (payload[12U + index * 2U] << 8U) |
                payload[13U + index * 2U]);
        }
    }
    return output;
}

struct SampleToChunk {
    std::uint32_t first_chunk = 0;
    std::uint32_t samples_per_chunk = 0;
    std::uint32_t description = 0;
};

Result<std::vector<SampleToChunk>> sampleToChunk(
    const RandomAccessSource& source,
    const Box& stsc) {
    auto payload_result = boxPayload(source, stsc);
    if (!payload_result) {
        return payload_result.status();
    }
    const auto& payload = payload_result.value();
    if (payload.size() < 8) {
        return Status::error(ErrorCode::invalid_format,
                             "stsc payload is truncated");
    }
    const std::uint32_t count = be32(payload.data() + 4);
    if (static_cast<std::uint64_t>(count) * 12U > payload.size() - 8U) {
        return Status::error(ErrorCode::invalid_format,
                             "stsc entry array is truncated");
    }
    std::vector<SampleToChunk> output;
    output.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const std::uint8_t* entry = payload.data() + 8U + index * 12U;
        SampleToChunk value{be32(entry), be32(entry + 4), be32(entry + 8)};
        if (value.first_chunk == 0 || value.samples_per_chunk == 0 ||
            value.description == 0 ||
            (!output.empty() &&
             value.first_chunk <= output.back().first_chunk)) {
            return Status::error(ErrorCode::invalid_format,
                                 "stsc entries are invalid or unsorted");
        }
        output.push_back(value);
    }
    if (output.empty() || output.front().first_chunk != 1) {
        return Status::error(ErrorCode::invalid_format,
                             "stsc does not describe the first chunk");
    }
    return output;
}

Result<std::vector<std::uint64_t>> chunkOffsets(
    const RandomAccessSource& source,
    const Box& box) {
    auto payload_result = boxPayload(source, box);
    if (!payload_result) {
        return payload_result.status();
    }
    const auto& payload = payload_result.value();
    if (payload.size() < 8) {
        return Status::error(ErrorCode::invalid_format,
                             "chunk-offset box is truncated");
    }
    const std::uint32_t count = be32(payload.data() + 4);
    const std::size_t width = box.type == kCo64 ? 8 : 4;
    if (static_cast<std::uint64_t>(count) * width > payload.size() - 8U) {
        return Status::error(ErrorCode::invalid_format,
                             "chunk-offset array is truncated");
    }
    std::vector<std::uint64_t> output;
    output.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const std::uint8_t* entry = payload.data() + 8U + index * width;
        output.push_back(width == 8 ? be64(entry) : be32(entry));
    }
    return output;
}

struct SampleReference {
    std::uint64_t offset = 0;
    std::uint32_t size = 0;
    std::size_t track = 0;
    std::size_t sample = 0;
};

Result<std::vector<SampleReference>> referencesForTrack(
    const RandomAccessSource& source,
    const Box& stbl,
    std::size_t track_index) {
    auto children = childBoxes(source, stbl.payload, stbl.end);
    if (!children) {
        return children.status();
    }
    const Box* stsd = firstBox(children.value(), kStsd);
    const Box* stsz = firstBox(children.value(), kStsz);
    if (stsz == nullptr) {
        stsz = firstBox(children.value(), kStz2);
    }
    const Box* stsc = firstBox(children.value(), kStsc);
    const Box* offsets = firstBox(children.value(), kStco);
    if (offsets == nullptr) {
        offsets = firstBox(children.value(), kCo64);
    }
    if (stsd == nullptr) {
        return std::vector<SampleReference>{};
    }
    auto descriptions = metadataDescriptions(source, *stsd);
    if (!descriptions) {
        return descriptions.status();
    }
    if (descriptions.value().empty()) {
        return std::vector<SampleReference>{};
    }
    if (stsz == nullptr || stsc == nullptr || offsets == nullptr) {
        return Status::error(ErrorCode::unsupported,
                             "DJI metadata track has no classic sample table");
    }

    auto sizes = sampleSizes(source, *stsz);
    auto mapping = sampleToChunk(source, *stsc);
    auto chunks = chunkOffsets(source, *offsets);
    if (!sizes) {
        return sizes.status();
    }
    if (!mapping) {
        return mapping.status();
    }
    if (!chunks) {
        return chunks.status();
    }

    std::vector<SampleReference> output;
    std::size_t sample_index = 0;
    std::size_t mapping_index = 0;
    for (std::size_t chunk_index = 0;
         chunk_index < chunks.value().size(); ++chunk_index) {
        const std::uint32_t one_based_chunk =
            static_cast<std::uint32_t>(chunk_index + 1U);
        while (mapping_index + 1U < mapping.value().size() &&
               mapping.value()[mapping_index + 1U].first_chunk <=
                   one_based_chunk) {
            ++mapping_index;
        }
        const SampleToChunk& entry = mapping.value()[mapping_index];
        std::uint64_t sample_offset = chunks.value()[chunk_index];
        for (std::uint32_t in_chunk = 0;
             in_chunk < entry.samples_per_chunk; ++in_chunk) {
            if (sample_index >= sizes.value().size()) {
                return Status::error(ErrorCode::invalid_format,
                                     "stsc describes more samples than stsz");
            }
            const std::uint32_t size = sizes.value()[sample_index];
            if (!rangeFits(sample_offset, size, source.size())) {
                return Status::error(ErrorCode::out_of_bounds,
                                     "metadata sample lies outside the media file");
            }
            if (descriptions.value().count(entry.description) != 0) {
                output.push_back(
                    {sample_offset, size, track_index, sample_index});
            }
            if (sample_offset >
                std::numeric_limits<std::uint64_t>::max() - size) {
                return Status::error(ErrorCode::out_of_bounds,
                                     "metadata sample offset overflows");
            }
            sample_offset += size;
            ++sample_index;
        }
    }
    if (sample_index != sizes.value().size()) {
        return Status::error(ErrorCode::invalid_format,
                             "stsc describes fewer samples than stsz");
    }
    return output;
}

Result<std::vector<SampleReference>> metadataSampleReferences(
    const RandomAccessSource& source,
    std::size_t& track_count) {
    auto top_level = childBoxes(source, 0, source.size());
    if (!top_level) {
        return top_level.status();
    }
    std::vector<SampleReference> output;
    track_count = 0;
    std::size_t source_track_index = 0;
    for (const Box& top : top_level.value()) {
        if (top.type != kMoov) {
            continue;
        }
        auto moov_children = childBoxes(source, top.payload, top.end);
        if (!moov_children) {
            return moov_children.status();
        }
        for (const Box& track : moov_children.value()) {
            if (track.type != kTrak) {
                continue;
            }
            auto stbl = findSampleTable(source, track);
            if (!stbl) {
                ++source_track_index;
                continue;
            }
            auto references = referencesForTrack(source, stbl.value(),
                                                 source_track_index);
            if (!references) {
                return references.status();
            }
            if (!references.value().empty() && track_count < 2) {
                ++track_count;
                output.insert(output.end(), references.value().begin(),
                              references.value().end());
            }
            ++source_track_index;
        }
    }
    if (track_count == 0) {
        return Status::error(ErrorCode::unsupported,
                             "no djmd or xtmd metadata track was found");
    }
    return output;
}

struct ProtoField {
    std::uint32_t number = 0;
    std::uint8_t wire = 0;
    std::uint64_t scalar = 0;
    const std::uint8_t* bytes = nullptr;
    std::size_t size = 0;
};

bool readVarint(const std::uint8_t* data,
                std::size_t size,
                std::size_t& offset,
                std::uint64_t& value) {
    value = 0;
    for (unsigned shift = 0; shift < 70; shift += 7) {
        if (offset >= size) {
            return false;
        }
        const std::uint8_t byte = data[offset++];
        if (shift == 63 && (byte & 0xFEU) != 0) {
            return false;
        }
        value |= static_cast<std::uint64_t>(byte & 0x7FU) << shift;
        if ((byte & 0x80U) == 0) {
            return true;
        }
    }
    return false;
}

Status protoFields(const std::uint8_t* data,
                   std::size_t size,
                   std::vector<ProtoField>& output) {
    output.clear();
    if (data == nullptr && size != 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "protobuf input pointer is null");
    }
    std::size_t offset = 0;
    while (offset < size) {
        std::uint64_t key = 0;
        if (!readVarint(data, size, offset, key) || key >> 3U == 0 ||
            key >> 3U > 0x1FFFFFFFU) {
            return Status::error(ErrorCode::invalid_format,
                                 "protobuf field key is invalid");
        }
        ProtoField field;
        field.number = static_cast<std::uint32_t>(key >> 3U);
        field.wire = static_cast<std::uint8_t>(key & 7U);
        if (field.wire == 0) {
            if (!readVarint(data, size, offset, field.scalar)) {
                return Status::error(ErrorCode::invalid_format,
                                     "protobuf varint is truncated");
            }
        } else if (field.wire == 1) {
            if (size - offset < 8) {
                return Status::error(ErrorCode::invalid_format,
                                     "protobuf fixed64 is truncated");
            }
            field.bytes = data + offset;
            field.size = 8;
            offset += 8;
        } else if (field.wire == 2) {
            std::uint64_t length = 0;
            if (!readVarint(data, size, offset, length) ||
                length > size - offset) {
                return Status::error(ErrorCode::invalid_format,
                                     "protobuf length-delimited field is truncated");
            }
            field.bytes = data + offset;
            field.size = static_cast<std::size_t>(length);
            offset += field.size;
        } else if (field.wire == 5) {
            if (size - offset < 4) {
                return Status::error(ErrorCode::invalid_format,
                                     "protobuf fixed32 is truncated");
            }
            field.bytes = data + offset;
            field.size = 4;
            offset += 4;
        } else {
            return Status::error(ErrorCode::unsupported,
                                 "protobuf groups are not supported");
        }
        output.push_back(field);
    }
    return Status::success();
}

const ProtoField* firstField(const std::vector<ProtoField>& fields,
                             std::uint32_t number,
                             int wire = -1) {
    const auto found = std::find_if(
        fields.begin(), fields.end(),
        [number, wire](const ProtoField& field) {
            return field.number == number &&
                   (wire < 0 || field.wire == static_cast<std::uint8_t>(wire));
        });
    return found == fields.end() ? nullptr : &*found;
}

float littleFloat(const std::uint8_t* bytes) noexcept {
    const std::uint32_t raw = static_cast<std::uint32_t>(bytes[0]) |
                              (static_cast<std::uint32_t>(bytes[1]) << 8U) |
                              (static_cast<std::uint32_t>(bytes[2]) << 16U) |
                              (static_cast<std::uint32_t>(bytes[3]) << 24U);
    float value = 0.0F;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

Status packedFloats(const ProtoField* field,
                    std::vector<float>& output,
                    const char* label) {
    output.clear();
    if (field == nullptr) {
        return Status::success();
    }
    if (field->wire != 2 || field->size % sizeof(float) != 0U) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("OQ101 内置标定的 ") + label + " 长度无效");
    }
    output.reserve(field->size / sizeof(float));
    for (std::size_t offset = 0U; offset < field->size;
         offset += sizeof(float)) {
        const float value = littleFloat(field->bytes + offset);
        if (!std::isfinite(value)) {
            return Status::error(
                ErrorCode::invalid_format,
                std::string("OQ101 内置标定的 ") + label + " 含非有限值");
        }
        output.push_back(value);
    }
    return Status::success();
}

bool fixedFloat(const std::vector<ProtoField>& fields,
                std::uint32_t number,
                float& value) noexcept {
    const ProtoField* field = firstField(fields, number, 5);
    if (field == nullptr) {
        return false;
    }
    value = littleFloat(field->bytes);
    return std::isfinite(value);
}

// proto3 的隐式 presence 标量不会序列化默认零值。调用方已经通过外层
// message/schema 确认字段存在时，wire 中找不到 fixed32 必须按生成代码的
// getter 语义读成 0，而不能误判为标定缺项。
bool proto3FixedFloat(const std::vector<ProtoField>& fields,
                      std::uint32_t number,
                      float& value) noexcept {
    const ProtoField* field = firstField(fields, number, 5);
    if (field == nullptr) {
        value = 0.0F;
        return true;
    }
    value = littleFloat(field->bytes);
    return std::isfinite(value);
}

Status calibrationQuaternion(const ProtoField* field,
                             Quaternion& output,
                             bool& found,
                             const char* label) {
    found = false;
    if (field == nullptr) {
        return Status::success();
    }
    std::vector<ProtoField> fields;
    Status status = protoFields(field->bytes, field->size, fields);
    if (!status.ok()) {
        return status;
    }
    float wire[4]{};
    for (std::uint32_t number = 1U; number <= 4U; ++number) {
        if (!proto3FixedFloat(fields, number, wire[number - 1U])) {
            return Status::error(
                ErrorCode::invalid_format,
                std::string("OQ101 内置标定的 ") + label +
                    " wxyz 四元数包含非有限值");
        }
    }
    // dvtm_library.proto 的 Quaternion 与 DeviceAttitude 一样按 wxyz
    // 编号；SDK 对外统一为 xyzw。真实 OQ101 中 cam_extri_q 与旧 q 数组相同。
    output = Quaternion{wire[1], wire[2], wire[3], wire[0]};
    if (norm(output) <= 1.0e-12) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("OQ101 内置标定的 ") + label + " 为零四元数");
    }
    output = normalized(output);
    found = true;
    return Status::success();
}

Status assignImageDimension(float value,
                            std::uint16_t& output,
                            const char* label) {
    const double rounded = std::round(static_cast<double>(value));
    if (!std::isfinite(value) || rounded <= 0.0 ||
        rounded > static_cast<double>(
                      std::numeric_limits<std::uint16_t>::max()) ||
        std::abs(static_cast<double>(value) - rounded) > 1.0e-3) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("OQ101 内置标定的 ") + label + " 无效");
    }
    output = static_cast<std::uint16_t>(rounded);
    return Status::success();
}

Status parseOq101Dewarp(const std::uint8_t* data,
                        std::size_t size,
                        FactoryLensCalibration& output) {
    std::vector<ProtoField> fields;
    Status status = protoFields(data, size, fields);
    if (!status.ok()) {
        return status;
    }

    float value = 0.0F;
    double* const required[] = {
        &output.fx, &output.fy, &output.cx, &output.cy,
    };
    for (std::uint32_t number = 1U; number <= 4U; ++number) {
        if (!proto3FixedFloat(fields, number, value)) {
            return Status::error(
                ErrorCode::invalid_format,
                "OQ101 内置标定的 fx/fy/cx/cy 包含非有限值");
        }
        *required[number - 1U] = static_cast<double>(value);
    }
    if (output.fx <= 0.0 || output.fy <= 0.0) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的焦距必须为正数");
    }

    // DewarpParams 的 k1..k4 位于 5..8，k5..k9 位于 15..19。
    // 允许中间项缺省为零，但 radial_count 必须覆盖最后一个实际出现的项。
    constexpr std::uint32_t radial_fields[] = {
        5U, 6U, 7U, 8U, 15U, 16U, 17U, 18U, 19U,
    };
    for (std::size_t index = 0U; index < std::size(radial_fields); ++index) {
        if (fixedFloat(fields, radial_fields[index], value)) {
            output.radial[index] = static_cast<double>(value);
            output.radial_count = static_cast<std::uint8_t>(index + 1U);
        }
    }
    if (fixedFloat(fields, 9U, value)) {
        output.xi = static_cast<double>(value);
    }

    float width = 0.0F;
    float height = 0.0F;
    if (!proto3FixedFloat(fields, 10U, width) ||
        !proto3FixedFloat(fields, 11U, height)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的传感器宽高包含非有限值");
    }
    status = assignImageDimension(width, output.image_width, "width");
    if (!status.ok()) {
        return status;
    }
    status = assignImageDimension(height, output.image_height, "height");
    if (!status.ok()) {
        return status;
    }

    if (!proto3FixedFloat(fields, 12U, value)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的 yaw 非有限");
    }
    output.yaw = static_cast<double>(value);
    if (!proto3FixedFloat(fields, 13U, value)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的 pitch 非有限");
    }
    output.pitch = static_cast<double>(value);
    if (!proto3FixedFloat(fields, 14U, value)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的 roll 非有限");
    }
    output.roll = static_cast<double>(value);

    std::vector<float> packed;
    const ProtoField* tangent = firstField(fields, 27U, 2);
    if (tangent == nullptr) {
        tangent = firstField(fields, 20U, 2);  // 旧版 p 数组。
    }
    status = packedFloats(tangent, packed, "tangent_coeff/p");
    if (!status.ok()) {
        return status;
    }
    if (packed.size() > output.tangential.size()) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的切向系数超过两个");
    }
    for (std::size_t index = 0U; index < packed.size(); ++index) {
        output.tangential[index] = static_cast<double>(packed[index]);
    }
    output.tangential_count = static_cast<std::uint8_t>(packed.size());

    status = packedFloats(firstField(fields, 22U, 2), packed,
                          "occlusion_pt_x");
    if (!status.ok()) {
        return status;
    }
    if (packed.size() > output.coefficients_168.size()) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的 occlusion_pt_x 过长");
    }
    for (std::size_t index = 0U; index < packed.size(); ++index) {
        output.coefficients_168[index] = static_cast<double>(packed[index]);
    }
    status = packedFloats(firstField(fields, 23U, 2), packed,
                          "occlusion_pt_y");
    if (!status.ok()) {
        return status;
    }
    if (packed.size() > output.coefficients_1d8.size()) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 内置标定的 occlusion_pt_y 过长");
    }
    for (std::size_t index = 0U; index < packed.size(); ++index) {
        output.coefficients_1d8[index] = static_cast<double>(packed[index]);
    }

    // q 是旧版 packed wxyz 相机外参；新 schema 的 cam_extri_q（字段 28）
    // 优先级更高。cam_imu_extri_q 是独立字段 26，实测 OQ101 未写入时保持单位阵。
    status = packedFloats(firstField(fields, 21U, 2), packed, "q");
    if (!status.ok()) {
        return status;
    }
    if (!packed.empty()) {
        if (packed.size() != 4U) {
            return Status::error(ErrorCode::invalid_format,
                                 "OQ101 内置标定的 q 不是四元数");
        }
        output.camera_extrinsic = normalized(Quaternion{
            packed[1], packed[2], packed[3], packed[0]});
    }
    bool found = false;
    Quaternion quaternion;
    status = calibrationQuaternion(firstField(fields, 28U, 2), quaternion,
                                   found, "cam_extri_q");
    if (!status.ok()) {
        return status;
    }
    if (found) {
        output.camera_extrinsic = quaternion;
    }
    status = calibrationQuaternion(firstField(fields, 26U, 2), quaternion,
                                   found, "cam_imu_extri_q");
    if (!status.ok()) {
        return status;
    }
    if (found) {
        output.camera_imu_extrinsic = quaternion;
    }
    if (const ProtoField* enabled = firstField(fields, 29U, 0)) {
        output.camera_imu_calibration_enabled = enabled->scalar != 0U;
    }
    if (const ProtoField* enabled = firstField(fields, 30U, 0)) {
        output.temperature_compensation_enabled = enabled->scalar != 0U;
    }
    if (fixedFloat(fields, 31U, value)) {
        output.temperature_compensation_k = static_cast<double>(value);
    }
    if (fixedFloat(fields, 25U, value)) {
        const double rounded = std::round(static_cast<double>(value));
        if (rounded >= static_cast<double>(
                           std::numeric_limits<std::int16_t>::min()) &&
            rounded <= static_cast<double>(
                           std::numeric_limits<std::int16_t>::max())) {
            output.calibration_temperature =
                static_cast<std::int16_t>(rounded);
        }
    }
    return Status::success();
}

Status parseOq101Calibration(const std::vector<ProtoField>& product,
                             const std::string& schema,
                             DjiVideoMetadata& output) {
    if (output.calibration ||
        (schema != "oq101" && schema != "oqb101" && schema != "oq102")) {
        return Status::success();
    }
    const ProtoField* stream = firstField(product, 2U, 2);
    if (stream == nullptr) {
        return Status::success();
    }
    std::vector<ProtoField> stream_fields;
    Status status = protoFields(stream->bytes, stream->size, stream_fields);
    if (!status.ok()) {
        return status;
    }
    // oq101 2.0.x 把 pano_dewarp_params 放在 StreamMeta 字段 6；旧 oqb101
    // descriptor 使用字段 5。先按当前 schema 读取，再兼容旧字段。
    const std::uint32_t preferred = schema == "oq101" ? 6U : 5U;
    const ProtoField* pano = firstField(stream_fields, preferred, 2);
    if (pano == nullptr) {
        pano = firstField(stream_fields, preferred == 6U ? 5U : 6U, 2);
    }
    if (pano == nullptr) {
        return Status::success();
    }
    std::vector<ProtoField> pano_fields;
    status = protoFields(pano->bytes, pano->size, pano_fields);
    if (!status.ok()) {
        return status;
    }
    const ProtoField* slave = firstField(pano_fields, 1U, 2);
    const ProtoField* master = firstField(pano_fields, 2U, 2);
    if (slave == nullptr || master == nullptr) {
        return Status::error(
            ErrorCode::invalid_format,
            "OQ101 PanoDewarpParams 缺少 native_refine master/slave 标定");
    }
    PanoramaCalibration calibration;
    status = parseOq101Dewarp(master->bytes, master->size,
                              calibration.master);
    if (!status.ok()) {
        return status;
    }
    status = parseOq101Dewarp(slave->bytes, slave->size,
                              calibration.slave);
    if (!status.ok()) {
        return status;
    }
    std::vector<ProtoField> master_fields;
    status = protoFields(master->bytes, master->size, master_fields);
    if (!status.ok()) return status;
    float lens_model = 0.0F;
    if (!proto3FixedFloat(master_fields, 24U, lens_model)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 lens model contains a nonfinite value");
    }
    output.calibration_lens_model = lens_model;
    output.calibration = std::move(calibration);
    return Status::success();
}

std::int32_t lowSigned32(std::uint64_t value) noexcept {
    const std::uint32_t low = static_cast<std::uint32_t>(value);
    std::int32_t output = 0;
    std::memcpy(&output, &low, sizeof(output));
    return output;
}

std::string schemaFromFilename(const std::string& filename) {
    static const char* const names[] = {
        "acb202", "acb203", "acb204", "hgb212", "oq101", "oqb101", "oq102",
        "wab140", "wab234", "wab341", "wab520", "wab521", "wab530",
        "wmb261", "assemble",
    };
    std::string normalized = filename;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(), [](unsigned char c) {
        return c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : char(c);
    });
    for (const char* name : names) {
        if (normalized.find(name) != std::string::npos) {
            return name;
        }
    }
    return {};
}

Status discoverSchema(const std::uint8_t* data,
                      std::size_t size,
                      std::string& schema) {
    std::vector<ProtoField> product;
    Status status = protoFields(data, size, product);
    if (!status.ok()) {
        return status;
    }
    for (const ProtoField& clip_field : product) {
        if (clip_field.number != 1 || clip_field.wire != 2) {
            continue;
        }
        std::vector<ProtoField> clip;
        status = protoFields(clip_field.bytes, clip_field.size, clip);
        if (!status.ok()) {
            return status;
        }
        const ProtoField* header_field = firstField(clip, 1, 2);
        if (header_field == nullptr) {
            continue;
        }
        std::vector<ProtoField> header;
        status = protoFields(header_field->bytes, header_field->size, header);
        if (!status.ok()) {
            return status;
        }
        const ProtoField* filename = firstField(header, 1, 2);
        if (filename == nullptr) {
            continue;
        }
        const std::string candidate = schemaFromFilename(std::string(
            reinterpret_cast<const char*>(filename->bytes), filename->size));
        if (!candidate.empty()) {
            schema = candidate;
            return Status::success();
        }
    }
    return Status::success();
}

enum class AttitudeKind {
    none,
    single,
    multi,
};

struct SchemaProfile {
    const char* name;
    std::uint32_t imu_frame_field;
    std::uint32_t primary_attitude_field;
    AttitudeKind primary_kind;
    std::uint32_t single_attitude_field;
    std::uint32_t vsync_field;
    std::uint32_t camera_exposure_field;
    std::uint32_t clip_sampling_field;
    std::uint32_t clip_sensor_fps_field;
    std::uint32_t clip_itd_field;
    std::uint32_t clip_lro_field;
    std::uint32_t clip_sensor_res_field;
};

constexpr SchemaProfile kProfiles[] = {
    {"acb203", 3, 2, AttitudeKind::single, 0, 0, 4, 10, 11, 0, 0, 0},
    {"acb204", 3, 2, AttitudeKind::single, 0, 3, 4, 10, 11, 12, 13, 0},
    // Osmo 360 的 2.0.x ProductMeta 把文件名从 dvtm_oqb101.proto 改为
    // dvtm_oq101.proto，但 clip/frame 的 wire 字段仍与 OQB101 相同。该布局
    // 已用 DJI Studio 1.1.45 所读的真实双 djmd 轨素材逐字段核对。
    {"oq101", 3, 2, AttitudeKind::multi, 0, 3, 4, 10, 11, 12, 13, 14},
    {"oqb101", 3, 2, AttitudeKind::multi, 0, 3, 4, 10, 11, 12, 13, 14},
    // OQ102 2.1.6: clip timing fields shift to 8..12; per-frame IMU/exposure
    // retain the ordinary dual-fisheye layout. Stream calibration is field 5.
    {"oq102", 3, 2, AttitudeKind::multi, 0, 3, 4, 8, 9, 10, 11, 12},
    {"wab341", 5, 2, AttitudeKind::single, 0, 3, 10, 0, 0, 0, 0, 0},
    {"wab520", 3, 2, AttitudeKind::single, 0, 0, 4, 10, 11, 12, 13, 0},
    {"wab521", 3, 2, AttitudeKind::single, 0, 0, 4, 10, 11, 12, 13, 0},
    {"wab530", 3, 2, AttitudeKind::multi, 4, 3, 4, 8, 9, 10, 11, 12},
    {"assemble", 5, 2, AttitudeKind::single, 0, 3, 4, 10, 11, 12, 13, 15},
};

const SchemaProfile* profileFor(const std::string& name) {
    const auto found = std::find_if(
        std::begin(kProfiles), std::end(kProfiles),
        [&name](const SchemaProfile& profile) { return name == profile.name; });
    return found == std::end(kProfiles) ? nullptr : &*found;
}

Status nestedVarint(const std::vector<ProtoField>& parent,
                    std::uint32_t parent_number,
                    std::uint64_t& value,
                    bool& found) {
    // 外层 message 仍有 presence；只有它存在时才说明该元数据项有效。
    // 内层 proto3 数值标量采用隐式 presence，默认零值不会写入 wire，
    // 此时生成代码 getter 的语义是 0，而不是“该元数据项缺失”。
    value = 0U;
    found = false;
    const ProtoField* nested = firstField(parent, parent_number, 2);
    if (nested == nullptr) {
        return Status::success();
    }
    found = true;
    std::vector<ProtoField> fields;
    Status status = protoFields(nested->bytes, nested->size, fields);
    if (!status.ok()) {
        return status;
    }
    const ProtoField* scalar = firstField(fields, 1, 0);
    if (scalar != nullptr) {
        value = scalar->scalar;
    }
    return Status::success();
}

// clip 常量会在两个 djmd 轨及各帧 ProductMeta 中重复。空 wrapper 表示
// proto3 getter 的候选默认值 0，但不能覆盖同一片段已经观察到的非零常量；
// 反过来，后续非零值应替换较早的占位 0。两个不同非零值说明容器冲突。
template <typename Value>
Status mergeClipScalar(std::optional<Value>& destination,
                       Value candidate,
                       const char* label) {
    if (!destination || *destination == Value{}) {
        destination = candidate;
        return Status::success();
    }
    if (candidate == Value{} || candidate == *destination) {
        return Status::success();
    }
    return Status::error(
        ErrorCode::invalid_format,
        std::string("DJI metadata samples declare conflicting ") + label);
}

Status nestedFloat(const std::vector<ProtoField>& parent,
                   std::uint32_t parent_number,
                   float& value,
                   bool& found) {
    found = false;
    const ProtoField* nested = firstField(parent, parent_number, 2);
    if (nested == nullptr) {
        return Status::success();
    }
    std::vector<ProtoField> fields;
    Status status = protoFields(nested->bytes, nested->size, fields);
    if (!status.ok()) {
        return status;
    }
    const ProtoField* scalar = firstField(fields, 1, 5);
    if (scalar != nullptr) {
        value = littleFloat(scalar->bytes);
        found = std::isfinite(value);
    }
    return Status::success();
}

Status assignClipString(const std::vector<ProtoField>& header,
                        std::uint32_t field_number,
                        const char* label,
                        std::string& destination) {
    const ProtoField* field = firstField(header, field_number, 2);
    if (field == nullptr) {
        return Status::success();
    }
    const std::string value(reinterpret_cast<const char*>(field->bytes),
                            field->size);
    if (!destination.empty() && destination != value) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string("DJI metadata samples declare conflicting ") + label);
    }
    destination = value;
    return Status::success();
}

Status parseClipMetadata(const std::uint8_t* data,
                         std::size_t size,
                         const SchemaProfile* profile,
                         DjiVideoMetadata& output) {
    std::vector<ProtoField> clip;
    Status status = protoFields(data, size, clip);
    if (!status.ok()) {
        return status;
    }
    if (const ProtoField* header_field = firstField(clip, 1, 2)) {
        std::vector<ProtoField> header;
        status = protoFields(header_field->bytes, header_field->size, header);
        if (!status.ok()) {
            return status;
        }
        status = assignClipString(header, 1, "proto filenames",
                                  output.proto_file_name);
        if (!status.ok()) {
            return status;
        }
        status = assignClipString(header, 2, "library proto versions",
                                  output.library_proto_version);
        if (!status.ok()) {
            return status;
        }
        status = assignClipString(header, 3, "product proto versions",
                                  output.product_proto_version);
        if (!status.ok()) {
            return status;
        }
        status = assignClipString(header, 10, "product names",
                                  output.product_name);
        if (!status.ok()) {
            return status;
        }
    }
    if (profile == nullptr) {
        return Status::success();
    }
    std::uint64_t value = 0;
    bool found = false;
    status = nestedVarint(clip, 4, value, found);
    if (!status.ok()) {
        return status;
    }
    if (found) {
        status = mergeClipScalar(output.readout_time, value, "readout times");
        if (!status.ok()) {
            return status;
        }
    }
    status = nestedVarint(clip, 5, value, found);
    if (!status.ok()) {
        return status;
    }
    if (found) {
        status = mergeClipScalar(output.sensor_direction, lowSigned32(value),
                                 "sensor directions");
        if (!status.ok()) {
            return status;
        }
    }
    if (profile->clip_sampling_field != 0) {
        status = nestedVarint(clip, profile->clip_sampling_field, value, found);
        if (!status.ok()) {
            return status;
        }
        if (found) {
            status = mergeClipScalar(
                output.imu_sampling_rate,
                static_cast<std::uint32_t>(value),
                "IMU sampling rates");
            if (!status.ok()) {
                return status;
            }
        }
    }
    if (profile->clip_sensor_fps_field != 0) {
        float sensor_fps = 0.0F;
        status = nestedFloat(clip, profile->clip_sensor_fps_field,
                             sensor_fps, found);
        if (!status.ok()) {
            return status;
        }
        if (found && sensor_fps > 0.0F) {
            output.sensor_frame_rate = sensor_fps;
        }
    }
    if (profile->clip_itd_field != 0) {
        status = nestedVarint(clip, profile->clip_itd_field, value, found);
        if (!status.ok()) {
            return status;
        }
        if (found) {
            status = mergeClipScalar(output.itd_value, lowSigned32(value),
                                     "ITD values");
            if (!status.ok()) {
                return status;
            }
        }
    }
    if (profile->clip_lro_field != 0) {
        status = nestedVarint(clip, profile->clip_lro_field, value, found);
        if (!status.ok()) {
            return status;
        }
        if (found) {
            status = mergeClipScalar(
                output.lro_value,
                static_cast<std::uint32_t>(value),
                "LRO values");
            if (!status.ok()) {
                return status;
            }
        }
    }
    if (profile->clip_sensor_res_field != 0) {
        const ProtoField* sensor = firstField(
            clip, profile->clip_sensor_res_field, 2);
        if (sensor != nullptr) {
            std::vector<ProtoField> fields;
            status = protoFields(sensor->bytes, sensor->size, fields);
            if (!status.ok()) {
                return status;
            }
            const ProtoField* width = firstField(fields, 1, 0);
            const ProtoField* height = firstField(fields, 2, 0);
            if (width != nullptr) {
                output.sensor_width = static_cast<std::uint32_t>(width->scalar);
            }
            if (height != nullptr) {
                output.sensor_height = static_cast<std::uint32_t>(height->scalar);
            }
        }
    }
    return Status::success();
}

Status parseQuaternion(const std::uint8_t* data,
                       std::size_t size,
                       std::optional<Quaternion>& output) {
    std::vector<ProtoField> fields;
    Status status = protoFields(data, size, fields);
    if (!status.ok()) {
        return status;
    }
    float values[4]{};
    bool any = false;
    for (std::uint32_t number = 1; number <= 4; ++number) {
        const ProtoField* field = firstField(fields, number, 5);
        if (field != nullptr) {
            values[number - 1U] = littleFloat(field->bytes);
            any = true;
        }
    }
    if (!any) {
        return Status::success();
    }
    Quaternion quaternion{values[1], values[2], values[3], values[0]};
    if (!std::isfinite(quaternion.x) || !std::isfinite(quaternion.y) ||
        !std::isfinite(quaternion.z) || !std::isfinite(quaternion.w) ||
        norm(quaternion) <= 1.0e-12) {
        return Status::success();
    }
    output = quaternion;
    return Status::success();
}

Status parseDeviceAttitude(const std::uint8_t* data,
                           std::size_t size,
                           std::optional<TimedVideoAttitude>& output) {
    std::vector<ProtoField> fields;
    Status status = protoFields(data, size, fields);
    if (!status.ok()) {
        return status;
    }
    TimedVideoAttitude candidate;
    if (const ProtoField* timestamp = firstField(fields, 1, 0)) {
        candidate.timestamp = static_cast<std::uint32_t>(timestamp->scalar);
    }
    if (const ProtoField* vsync = firstField(fields, 2, 0)) {
        candidate.vsync = static_cast<std::uint32_t>(vsync->scalar);
    }
    if (const ProtoField* offset = firstField(fields, 4, 5)) {
        candidate.offset = littleFloat(offset->bytes);
        if (!std::isfinite(candidate.offset)) {
            return Status::success();
        }
    }
    for (const ProtoField& field : fields) {
        if (field.number != 3 || field.wire != 2) {
            continue;
        }
        std::optional<Quaternion> quaternion;
        status = parseQuaternion(field.bytes, field.size, quaternion);
        if (!status.ok()) {
            return status;
        }
        if (quaternion) {
            candidate.imu_to_world.push_back(*quaternion);
        }
    }
    if (!candidate.imu_to_world.empty()) {
        output = std::move(candidate);
    }
    return Status::success();
}

Status parseMultiAttitude(const std::uint8_t* data,
                          std::size_t size,
                          VideoImuFrame& output) {
    std::vector<ProtoField> fields;
    Status status = protoFields(data, size, fields);
    if (!status.ok()) {
        return status;
    }
    std::optional<TimedVideoAttitude>* destinations[] = {
        &output.multi_current,
        &output.multi_previous,
        &output.multi_next,
    };
    for (std::uint32_t number = 1; number <= 3; ++number) {
        const ProtoField* field = firstField(fields, number, 2);
        if (field == nullptr) {
            continue;
        }
        status = parseDeviceAttitude(field->bytes, field->size,
                                     *destinations[number - 1U]);
        if (!status.ok()) {
            return status;
        }
    }
    return Status::success();
}

Status parseFrameHeader(const std::vector<ProtoField>& frame,
                        VideoImuFrame& output) {
    const ProtoField* field = firstField(frame, 1, 2);
    if (field == nullptr) {
        return Status::success();
    }
    output.frame_header_present = true;
    std::vector<ProtoField> header;
    Status status = protoFields(field->bytes, field->size, header);
    if (!status.ok()) {
        return status;
    }
    if (const ProtoField* sequence = firstField(header, 1, 0)) {
        output.frame_sequence = sequence->scalar;
    }
    if (const ProtoField* timestamp = firstField(header, 2, 0)) {
        output.frame_timestamp = timestamp->scalar;
    }
    if (const ProtoField* stream = firstField(header, 3, 0)) {
        output.stream_id = static_cast<std::uint32_t>(stream->scalar);
    }
    return Status::success();
}

Status appendExposureValue(std::uint64_t value,
                           std::vector<std::int32_t>& output) {
    constexpr std::size_t kMaximumExposureElements = 64;
    if (output.size() >= kMaximumExposureElements) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI exposure-time vector is unreasonably large");
    }
    output.push_back(lowSigned32(value));
    return Status::success();
}

Status parseExposureTime(const std::uint8_t* data,
                         std::size_t size,
                         std::vector<std::int32_t>& output) {
    std::vector<ProtoField> fields;
    Status status = protoFields(data, size, fields);
    if (!status.ok()) {
        return status;
    }
    for (const ProtoField& field : fields) {
        if (field.number != 1) {
            continue;
        }
        if (field.wire == 0) {
            status = appendExposureValue(field.scalar, output);
            if (!status.ok()) {
                return status;
            }
        } else if (field.wire == 2) {
            std::size_t offset = 0;
            while (offset < field.size) {
                std::uint64_t value = 0;
                if (!readVarint(field.bytes, field.size, offset, value)) {
                    return Status::error(
                        ErrorCode::invalid_format,
                        "packed DJI exposure-time vector is truncated");
                }
                status = appendExposureValue(value, output);
                if (!status.ok()) {
                    return status;
                }
            }
        }
    }
    return Status::success();
}

Status parseFrameExposure(const std::vector<ProtoField>& frame,
                          std::uint32_t exposure_field_number,
                          bool oq_sensor_temperature,
                          VideoImuFrame& output) {
    if (exposure_field_number == 0) {
        return Status::success();
    }
    const ProtoField* camera = firstField(frame, 2, 2);
    if (camera == nullptr) {
        return Status::success();
    }
    std::vector<ProtoField> camera_fields;
    Status status = protoFields(camera->bytes, camera->size, camera_fields);
    if (!status.ok()) {
        return status;
    }
    if (oq_sensor_temperature) {
        if (const ProtoField* temperature = firstField(camera_fields, 16, 2)) {
            std::vector<ProtoField> nested;
            status = protoFields(temperature->bytes, temperature->size, nested);
            if (!status.ok()) return status;
            const ProtoField* value = firstField(nested, 1, 5);
            output.sensor_temperature = value ? littleFloat(value->bytes) : 0.0F;
        }
    }
    const ProtoField* exposure = firstField(
        camera_fields, exposure_field_number, 2);
    if (exposure == nullptr) {
        return Status::success();
    }
    output.exposure_time.clear();
    output.exposure_time_present = true;
    return parseExposureTime(exposure->bytes, exposure->size,
                             output.exposure_time);
}

Status parseImuMessage(const std::uint8_t* data,
                       std::size_t size,
                       std::uint32_t primary_field,
                       AttitudeKind primary_kind,
                       std::uint32_t single_field,
                       std::uint32_t vsync_field,
                       VideoImuFrame& output) {
    std::vector<ProtoField> fields;
    Status status = protoFields(data, size, fields);
    if (!status.ok()) {
        return status;
    }
    if (const ProtoField* device = firstField(fields, 1, 2)) {
        std::vector<ProtoField> header;
        status = protoFields(device->bytes, device->size, header);
        if (!status.ok()) {
            return status;
        }
        if (const ProtoField* frequency = firstField(header, 5, 5)) {
            const float value = littleFloat(frequency->bytes);
            if (std::isfinite(value)) {
                output.device_frequency = value;
            }
        }
        if (const ProtoField* timestamp = firstField(header, 6, 0)) {
            output.device_timestamp = timestamp->scalar;
        }
    }

    if (primary_kind != AttitudeKind::none) {
        if (const ProtoField* primary = firstField(fields, primary_field, 2)) {
            if (primary_kind == AttitudeKind::single) {
                status = parseDeviceAttitude(primary->bytes, primary->size,
                                             output.attitude_after_fusion);
            } else {
                status = parseMultiAttitude(primary->bytes, primary->size,
                                            output);
            }
            if (!status.ok()) {
                return status;
            }
        }
    }
    if (single_field != 0) {
        if (const ProtoField* single = firstField(fields, single_field, 2)) {
            status = parseDeviceAttitude(single->bytes, single->size,
                                         output.attitude_after_fusion);
            if (!status.ok()) {
                return status;
            }
        }
    }
    if (vsync_field != 0) {
        if (const ProtoField* vsync = firstField(fields, vsync_field, 2)) {
            // 外层 ImuVsyncPos 保留 presence；其内部 vsync_pos 是 proto3
            // 隐式 uint32，相位 0 不写入 wire，但 message 存在时语义仍是 0。
            output.vsync_position = 0U;
            std::vector<ProtoField> nested;
            status = protoFields(vsync->bytes, vsync->size, nested);
            if (!status.ok()) {
                return status;
            }
            if (const ProtoField* position = firstField(nested, 1, 0)) {
                output.vsync_position =
                    static_cast<std::uint32_t>(position->scalar);
            }
        }
    }
    return Status::success();
}

std::size_t attitudeScore(const VideoImuFrame& frame) {
    std::size_t score = 0;
    const std::optional<TimedVideoAttitude>* values[] = {
        &frame.attitude_after_fusion,
        &frame.multi_current,
        &frame.multi_previous,
        &frame.multi_next,
    };
    for (const auto* value : values) {
        if (*value) {
            score += 1000U + (*value)->imu_to_world.size();
        }
    }
    return score;
}

Status parseFrameKnown(const std::uint8_t* data,
                       std::size_t size,
                       const SchemaProfile& profile,
                       VideoImuFrame& output) {
    std::vector<ProtoField> frame;
    Status status = protoFields(data, size, frame);
    if (!status.ok()) {
        return status;
    }
    status = parseFrameHeader(frame, output);
    if (!status.ok()) {
        return status;
    }
    status = parseFrameExposure(frame, profile.camera_exposure_field,
                               std::string(profile.name) == "oq101" ||
                               std::string(profile.name) == "oqb101", output);
    if (!status.ok()) {
        return status;
    }
    const ProtoField* imu = firstField(frame, profile.imu_frame_field, 2);
    if (imu == nullptr) {
        return Status::success();
    }
    return parseImuMessage(imu->bytes, imu->size,
                           profile.primary_attitude_field,
                           profile.primary_kind,
                           profile.single_attitude_field,
                           profile.vsync_field,
                           output);
}

Status parseFrameInferred(const std::uint8_t* data,
                          std::size_t size,
                          VideoImuFrame& output) {
    std::vector<ProtoField> frame;
    Status status = protoFields(data, size, frame);
    if (!status.ok()) {
        return status;
    }
    VideoImuFrame base;
    status = parseFrameHeader(frame, base);
    if (!status.ok()) {
        return status;
    }
    status = parseFrameExposure(frame, 4, false, base);
    if (!status.ok()) {
        return status;
    }
    if (base.exposure_time.empty()) {
        status = parseFrameExposure(frame, 10, false, base);
        if (!status.ok()) {
            return status;
        }
    }

    struct Candidate {
        std::uint32_t imu_field;
        AttitudeKind kind;
        std::uint32_t single_field;
        std::uint32_t vsync_field;
    };
    constexpr Candidate candidates[] = {
        {3, AttitudeKind::multi, 4, 3},
        {3, AttitudeKind::multi, 0, 3},
        {3, AttitudeKind::single, 0, 3},
        {3, AttitudeKind::single, 0, 0},
        {5, AttitudeKind::single, 0, 3},
        {5, AttitudeKind::single, 0, 0},
    };
    std::size_t best_score = 0;
    output = base;
    for (const Candidate& candidate : candidates) {
        const ProtoField* imu = firstField(frame, candidate.imu_field, 2);
        if (imu == nullptr) {
            continue;
        }
        VideoImuFrame attempt = base;
        status = parseImuMessage(imu->bytes, imu->size, 2, candidate.kind,
                                 candidate.single_field,
                                 candidate.vsync_field, attempt);
        if (!status.ok()) {
            return status;
        }
        const std::size_t score = attitudeScore(attempt);
        if (score > best_score) {
            best_score = score;
            output = std::move(attempt);
        }
    }
    return Status::success();
}

Status parseProductSample(const std::uint8_t* data,
                          std::size_t size,
                          const SchemaProfile* profile,
                          const SampleReference& reference,
                          DjiVideoMetadata& output) {
    std::vector<ProtoField> product;
    Status status = protoFields(data, size, product);
    if (!status.ok()) {
        return status;
    }
    status = parseOq101Calibration(product, output.product_schema, output);
    if (!status.ok()) {
        return status;
    }
    for (const ProtoField& field : product) {
        if (field.number == 1 && field.wire == 2) {
            status = parseClipMetadata(field.bytes, field.size, profile, output);
            if (!status.ok()) {
                return status;
            }
        }
    }
    for (const ProtoField& field : product) {
        if (field.number != 3 || field.wire != 2) {
            continue;
        }
        VideoImuFrame frame;
        frame.metadata_track = reference.track;
        frame.metadata_sample = reference.sample;
        if (profile != nullptr) {
            status = parseFrameKnown(field.bytes, field.size, *profile, frame);
        } else {
            status = parseFrameInferred(field.bytes, field.size, frame);
        }
        if (!status.ok()) {
            return status;
        }
        if (frame.sensor_temperature) {
            output.sensor_temperature_frames.push_back({
                frame.frame_sequence, frame.frame_timestamp, frame.stream_id,
                frame.metadata_track, frame.metadata_sample,
                *frame.sensor_temperature});
        }
        if (frame.frame_header_present && frame.exposure_time_present) {
            output.exposure_frames.push_back({
                frame.frame_sequence, frame.frame_timestamp, frame.stream_id,
                frame.metadata_track, frame.metadata_sample, frame.exposure_time});
        }
        if (attitudeScore(frame) != 0) {
            output.imu_frames.push_back(std::move(frame));
        }
    }
    return Status::success();
}

Result<std::vector<std::uint8_t>> readSample(
    const RandomAccessSource& source,
    const SampleReference& reference) {
    std::vector<std::uint8_t> bytes(reference.size);
    if (!bytes.empty() &&
        !source.read(reference.offset, bytes.data(), bytes.size())) {
        return Status::error(ErrorCode::io_error,
                             "could not read DJI metadata sample");
    }
    return bytes;
}

Result<DjiVideoMetadata> parseSource(const RandomAccessSource& source) {
    if (source.size() < 8) {
        return Status::error(ErrorCode::invalid_format,
                             "media file is too short to be ISO BMFF");
    }
    std::size_t track_count = 0;
    auto references = metadataSampleReferences(source, track_count);
    if (!references) {
        return references.status();
    }

    DjiVideoMetadata output;
    output.metadata_track_count = track_count;
    for (const auto& reference : references.value()) {
        if (output.metadata_track_indices.empty() ||
            output.metadata_track_indices.back() != reference.track)
            output.metadata_track_indices.push_back(reference.track);
    }
    output.metadata_sample_count = references.value().size();

    for (const SampleReference& reference : references.value()) {
        auto sample = readSample(source, reference);
        if (!sample) {
            return sample.status();
        }
        std::string candidate;
        Status status = discoverSchema(sample.value().data(),
                                       sample.value().size(), candidate);
        if (!status.ok()) {
            return status;
        }
        if (!candidate.empty()) {
            if (!output.product_schema.empty() &&
                output.product_schema != candidate) {
                return Status::error(ErrorCode::invalid_format,
                                     "DJI metadata tracks declare conflicting product schemas");
            }
            output.product_schema = candidate;
        }
    }

    const SchemaProfile* profile = profileFor(output.product_schema);
    for (const SampleReference& reference : references.value()) {
        auto sample = readSample(source, reference);
        if (!sample) {
            return sample.status();
        }
        Status status = parseProductSample(sample.value().data(),
                                           sample.value().size(), profile,
                                           reference, output);
        if (!status.ok()) {
            return status;
        }
    }

    // oq101 的 ProductMeta wire ITD 为负值（实机素材为 -275），但
    // EisBase 构造函数随后按传感器高度写入真正参与切片采样的正值。
    // 保留原始字段用于审计，另存产品有效值供采样器使用。
    if ((output.product_schema == "oq101" || output.product_schema == "oq102") &&
        output.sensor_height) {
        if (*output.sensor_height == 3840U) {
            output.eis_itd_value = 275;
        } else if (*output.sensor_height == 1920U) {
            output.eis_itd_value = 267;
        }
    }
    return output;
}

}  // namespace

const TimedVideoAttitude* VideoImuFrame::preferredAttitude() const noexcept {
    if (multi_current) {
        return &*multi_current;
    }
    if (attitude_after_fusion) {
        return &*attitude_after_fusion;
    }
    return nullptr;
}

Result<DjiVideoMetadata> parseDjiVideoMetadata(const std::uint8_t* data,
                                               std::size_t size) {
    if (data == nullptr || size == 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "video metadata input is empty");
    }
    const MemorySource source(data, size);
    return parseSource(source);
}

Result<DjiVideoMetadata> readDjiVideoMetadata(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return Status::error(ErrorCode::io_error,
                             "could not open video: " + path);
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff end = stream.tellg();
    if (end < 0) {
        return Status::error(ErrorCode::io_error,
                             "could not determine video size: " + path);
    }
    stream.seekg(0, std::ios::beg);
    const FileSource source(stream, static_cast<std::uint64_t>(end));
    return parseSource(source);
}

VideoSliceTiming djiPanoRollingSliceTiming(
    std::int32_t calculation_mode,
    std::int32_t video_mode) noexcept {
    VideoSliceTiming timing;
    timing.slice_count = kDjiPanoRollingSliceCount;
    timing.slice_start = kDjiPanoRollingSliceStart;
    timing.slice_extent = kDjiPanoRollingSliceExtent;
    timing.calculation_mode = calculation_mode;
    timing.video_mode = video_mode;
    timing.include_next_attitudes = video_mode == 3 || video_mode == 4;
    return timing;
}

VideoSliceTiming djiPanoRollingActiveSliceTiming(
    std::int32_t calculation_mode,
    std::int32_t video_mode) noexcept {
    VideoSliceTiming timing;
    timing.slice_count = static_cast<std::size_t>(
        kDjiPanoRollingSliceExtent);
    timing.slice_start = 0;
    timing.slice_extent = kDjiPanoRollingSliceExtent;
    timing.calculation_mode = calculation_mode;
    timing.video_mode = video_mode;
    timing.include_next_attitudes = video_mode == 3 || video_mode == 4;
    return timing;
}

Result<std::vector<Quaternion>> sampleVideoSliceAttitudes(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    if (timing.slice_count == 0 || timing.slice_extent <= 0 ||
        timing.slice_count >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::invalid_argument,
            "slice timing needs a positive count and positive 32-bit extent");
    }
    if (!metadata.imu_sampling_rate || *metadata.imu_sampling_rate == 0 ||
        *metadata.imu_sampling_rate > 1000000U) {
        return Status::error(
            ErrorCode::invalid_format,
            "DJI slice timing needs an IMU sampling rate in 1..1000000 Hz");
    }
    if (!metadata.itd_value || !metadata.lro_value ||
        !metadata.sensor_height ||
        *metadata.lro_value >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        *metadata.sensor_height >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::invalid_format,
            "DJI slice timing needs 32-bit ITD, LRO, and sensor-height values");
    }

    const TimedVideoAttitude* current = current_frame.preferredAttitude();
    if (current == nullptr || current->imu_to_world.empty()) {
        return Status::error(ErrorCode::invalid_format,
                             "video frame has no current fused IMU attitudes");
    }
    const bool has_exposure_override =
        timing.exposure_numerator.has_value() ||
        timing.exposure_denominator.has_value();
    if (has_exposure_override &&
        (!timing.exposure_numerator || !timing.exposure_denominator)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "exposure numerator and denominator must be supplied together");
    }
    std::int64_t exposure_numerator = 0;
    std::int64_t exposure_denominator = 0;
    if (has_exposure_override) {
        exposure_numerator = *timing.exposure_numerator;
        exposure_denominator = *timing.exposure_denominator;
    } else if (current_frame.exposure_time.size() >= 2) {
        exposure_numerator = current_frame.exposure_time[0];
        exposure_denominator = current_frame.exposure_time[1];
    } else {
        return Status::error(
            ErrorCode::invalid_format,
            "video frame has fewer than two DJI exposure-time elements");
    }
    if (exposure_denominator == 0) {
        return Status::error(ErrorCode::invalid_format,
                             "DJI exposure-time denominator is zero");
    }

    const TimedVideoAttitude* previous = nullptr;
    if (current_frame.multi_previous &&
        !current_frame.multi_previous->imu_to_world.empty()) {
        previous = &*current_frame.multi_previous;
    } else if (previous_frame != nullptr) {
        previous = previous_frame->preferredAttitude();
    }
    const TimedVideoAttitude* next = nullptr;
    if (current_frame.multi_next &&
        !current_frame.multi_next->imu_to_world.empty()) {
        next = &*current_frame.multi_next;
    } else if (next_frame != nullptr) {
        next = next_frame->preferredAttitude();
    }

    if (!timing.include_next_attitudes) next = nullptr;

    const std::uint32_t sampling_rate = *metadata.imu_sampling_rate;
    const std::size_t previous_prefix =
        33U * static_cast<std::size_t>(sampling_rate / 1000U);
    const std::size_t next_count =
        next == nullptr ? 0U : next->imu_to_world.size();
    if (previous_prefix > std::numeric_limits<std::size_t>::max() -
                              current->imu_to_world.size() ||
        previous_prefix + current->imu_to_world.size() >
            std::numeric_limits<std::size_t>::max() - next_count) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI attitude buffer size overflows");
    }
    std::vector<Quaternion> combined;
    combined.reserve(previous_prefix + current->imu_to_world.size() +
                     next_count);
    if (previous_prefix != 0) {
        if (previous == nullptr || previous->imu_to_world.empty()) {
            combined.insert(combined.end(), previous_prefix,
                            current->imu_to_world.front());
        } else if (previous->imu_to_world.size() >= previous_prefix) {
            combined.insert(
                combined.end(),
                previous->imu_to_world.end() -
                    static_cast<std::ptrdiff_t>(previous_prefix),
                previous->imu_to_world.end());
        } else {
            // Studio 假定该向量足够长，长度不足时会越界读取。这里向左延展
            // 最早的可用姿态，在保证安全的同时保留所需的前缀对齐。
            combined.insert(combined.end(),
                            previous_prefix - previous->imu_to_world.size(),
                            previous->imu_to_world.front());
            combined.insert(combined.end(), previous->imu_to_world.begin(),
                            previous->imu_to_world.end());
        }
    }
    combined.insert(combined.end(), current->imu_to_world.begin(),
                    current->imu_to_world.end());
    if (next != nullptr) {
        combined.insert(combined.end(), next->imu_to_world.begin(),
                        next->imu_to_world.end());
    }
    for (const Quaternion& quaternion : combined) {
        if (!std::isfinite(quaternion.x) || !std::isfinite(quaternion.y) ||
            !std::isfinite(quaternion.z) || !std::isfinite(quaternion.w) ||
            norm(quaternion) <= 1.0e-12) {
            return Status::error(
                ErrorCode::invalid_format,
                "DJI slice attitude buffer contains an invalid quaternion");
        }
    }

    const std::int32_t lro = static_cast<std::int32_t>(*metadata.lro_value);
    const std::int32_t sensor_height =
        static_cast<std::int32_t>(*metadata.sensor_height);
    const std::int64_t readout_product =
        static_cast<std::int64_t>(lro) * sensor_height;
    if (readout_product > std::numeric_limits<std::int32_t>::max()) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "LRO multiplied by sensor height exceeds Studio's 32-bit range");
    }
    const double total_readout_us =
        static_cast<double>(readout_product) / 1000.0;
    const double half_exposure_us =
        0.5 * (static_cast<double>(exposure_numerator) /
               static_cast<double>(exposure_denominator)) *
        1000000.0;
    if (!std::isfinite(half_exposure_us)) {
        return Status::error(ErrorCode::invalid_argument,
                             "DJI exposure duration is not finite");
    }

    const std::int32_t sample_period_us =
        1000000 / static_cast<std::int32_t>(sampling_rate);
    const std::int32_t subperiod_us = (sample_period_us + 7) >> 3;
    const std::uint32_t vsync_unsigned =
        current_frame.vsync_position.value_or(0U);
    if (vsync_unsigned >
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI vsync position exceeds a signed 32-bit value");
    }
    const std::int32_t vsync = static_cast<std::int32_t>(vsync_unsigned);
    const std::int32_t effective_itd =
        metadata.eis_itd_value.value_or(*metadata.itd_value);
    const bool special_product = metadata.product_name == "53.0.0";
    if (special_product &&
        (!metadata.sensor_frame_rate ||
         !std::isfinite(*metadata.sensor_frame_rate) ||
         *metadata.sensor_frame_rate <= 0.0F)) {
        return Status::error(
            ErrorCode::invalid_format,
            "product 53.0.0 slice timing needs the DJI sensor frame rate");
    }

    std::vector<Quaternion> output;
    output.reserve(timing.slice_count);
    for (std::size_t index = 0; index < timing.slice_count; ++index) {
        const std::int64_t difference64 =
            static_cast<std::int64_t>(index) - timing.slice_start;
        if (difference64 < std::numeric_limits<std::int32_t>::min() ||
            difference64 > std::numeric_limits<std::int32_t>::max()) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "slice index difference exceeds 32-bit range");
        }
        const std::int32_t difference =
            static_cast<std::int32_t>(difference64);

        // 这些运算刻意保持为 float，直到 Studio 执行 fcvt。
        float row_scaled =
            static_cast<float>(difference) /
            static_cast<float>(timing.slice_extent);
        row_scaled *= static_cast<float>(lro);
        row_scaled *= static_cast<float>(sensor_height);
        const double row_time_us = static_cast<double>(row_scaled) / 1000.0;

        double sample_position = 0.0;
        if (special_product) {
            const double rate = static_cast<double>(sampling_rate);
            const double samples_per_frame =
                std::floor(rate /
                           static_cast<double>(*metadata.sensor_frame_rate)) +
                1.0;
            const double correction_double =
                samples_per_frame * 32000.0 / rate;
            if (correction_double <
                    static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                correction_double >
                    static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                return Status::error(
                    ErrorCode::out_of_bounds,
                    "product 53.0.0 timing correction exceeds 32-bit range");
            }
            const std::int32_t correction =
                static_cast<std::int32_t>(correction_double);
            const std::int64_t adjusted_itd64 =
                -static_cast<std::int64_t>(effective_itd) - correction;
            if (adjusted_itd64 < std::numeric_limits<std::int32_t>::min() ||
                adjusted_itd64 > std::numeric_limits<std::int32_t>::max()) {
                return Status::error(
                    ErrorCode::out_of_bounds,
                    "product 53.0.0 adjusted ITD exceeds 32-bit range");
            }
            const float special_offset_us = std::fma(
                static_cast<float>(adjusted_itd64) / 32000.0F,
                1000000.0F, 33000.0F);
            const double exact_sample_period = 1000000.0 / rate;
            double time_us = row_time_us +
                             static_cast<double>(special_offset_us) -
                             half_exposure_us;
            time_us = std::fma(static_cast<double>(vsync),
                               exact_sample_period * 0.125, time_us);
            sample_position = time_us / exact_sample_period;
        } else {
            double time_us = 0.0;
            if (timing.calculation_mode == 1) {
                const float doubled_row_scaled = row_scaled + row_scaled;
                time_us = static_cast<double>(doubled_row_scaled) / 1000.0 -
                          total_readout_us +
                          static_cast<double>(effective_itd) * 125.0;
                if (timing.video_mode == 2) {
                    time_us -= half_exposure_us;
                }
            } else {
                time_us = row_time_us +
                          static_cast<double>(effective_itd) * 125.0 -
                          half_exposure_us;
            }
            time_us -= static_cast<double>(subperiod_us) *
                       static_cast<double>(8 - vsync);
            sample_position = time_us /
                              static_cast<double>(sample_period_us);
        }

        const float rounded_position = static_cast<float>(sample_position);
        if (!std::isfinite(rounded_position)) {
            return Status::error(ErrorCode::invalid_format,
                                 "computed DJI slice sample position is not finite");
        }
        const std::size_t last = combined.size() - 1U;
        std::size_t lower = 0;
        std::size_t upper = 0;
        if (rounded_position >= static_cast<float>(last)) {
            lower = last;
            upper = last;
        } else if (rounded_position > 0.0F) {
            lower = static_cast<std::size_t>(std::floor(rounded_position));
            upper = static_cast<std::size_t>(std::ceil(rounded_position));
        }
        const double fraction = lower == upper
            ? 0.0
            : static_cast<double>(rounded_position -
                                  static_cast<float>(lower));
        output.push_back(djiEisQuaternionSlerp(
            combined[lower], combined[upper], fraction));
    }
    return output;
}

Result<VideoTemperatureTimeline> VideoTemperatureTimeline::fromMetadata(
    const DjiVideoMetadata& metadata, std::size_t metadata_track) {
    VideoTemperatureTimeline result;
    std::optional<std::uint64_t> first;
    std::uint64_t previous = 0;
    for (const auto& exposure : metadata.exposure_frames) {
        if (exposure.metadata_track != metadata_track) continue;
        if (!first) first = exposure.frame_timestamp;
        if (exposure.frame_timestamp < previous) {
            return Status::error(ErrorCode::invalid_format,
                                 "temperature exposure timeline is not ordered");
        }
        previous = exposure.frame_timestamp;
        result.offsets_.push_back(static_cast<std::int64_t>(
            (exposure.frame_timestamp - *first) / 1000U));
    }
    for (const auto& temperature : metadata.sensor_temperature_frames) {
        if (temperature.metadata_track == metadata_track)
            result.values_.push_back(temperature.value);
    }
    result.valid_ = !result.offsets_.empty() &&
                    result.offsets_.size() == result.values_.size();
    if (!result.valid_) result.values_.clear();
    return result;
}

float VideoTemperatureTimeline::atIndex(std::int64_t index) const noexcept {
    if (index < 0 || static_cast<std::uint64_t>(index) >= values_.size())
        return -1.0F;
    return values_[static_cast<std::size_t>(index)];
}

float VideoTemperatureTimeline::atTimeMilliseconds(std::int64_t time) const noexcept {
    if (!valid_) return -1.0F;
    const auto found = std::lower_bound(offsets_.begin(), offsets_.end(), time);
    if (found == offsets_.begin()) return values_.front();
    if (found == offsets_.end()) return values_.back();
    std::size_t index = static_cast<std::size_t>(found - offsets_.begin());
    // Interior queries lie between nonnegative offsets, so subtraction cannot
    // overflow. Strict comparison preserves the native later-frame tie rule.
    if (time - offsets_[index - 1U] < offsets_[index] - time) --index;
    return values_[index];
}

}  // namespace panostitchkit
