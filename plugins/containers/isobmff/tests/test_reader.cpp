// ISO BMFF 读取的契约测试。
//
// 媒体文件是外部数据：损坏的样本表可以指向文件之外，长度为零的盒子可以
// 让遍历原地打转。这里钉住的正是这些拒绝路径——它们不出错时看不见，
// 出错时是崩溃或读到别的轨道的字节。

#include <cstdint>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

#include "pano/containers/isobmff/reader.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';              \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;
using namespace pano::containers::isobmff;

void appendBe32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value >> 24));
    out.push_back(static_cast<std::uint8_t>(value >> 16));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
    out.push_back(static_cast<std::uint8_t>(value));
}

// 组装一个盒子：4 字节长度 + 4 字节类型 + 内容。
std::vector<std::uint8_t> box(std::uint32_t type,
                              const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> out;
    appendBe32(out, static_cast<std::uint32_t>(payload.size() + 8));
    appendBe32(out, type);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<std::uint8_t> concat(
    std::initializer_list<std::vector<std::uint8_t>> parts) {
    std::vector<std::uint8_t> out;
    for (const std::vector<std::uint8_t>& part : parts) {
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

constexpr std::uint32_t kTest = fourcc('t', 'e', 's', 't');

// 一个最小但完整的文件：moov/trak/mdia/minf/stbl，样本表描述 chunkCount
// 个 chunk、每个 samplesPerChunk 个样本，样本内容是各自序号的重复字节。
struct Built {
    std::vector<std::uint8_t> bytes;
    std::uint64_t dataOffset = 0;
};

Built buildFile(std::uint32_t sampleSize, std::uint32_t chunkCount,
                std::uint32_t samplesPerChunk, std::uint32_t entryType) {
    std::vector<std::uint8_t> stsd;
    appendBe32(stsd, 0);
    appendBe32(stsd, 1);
    std::vector<std::uint8_t> entry;
    appendBe32(entry, 16);
    appendBe32(entry, entryType);
    appendBe32(entry, 0);
    appendBe32(entry, 0);
    stsd.insert(stsd.end(), entry.begin(), entry.end());

    const std::uint32_t sampleCount = chunkCount * samplesPerChunk;
    std::vector<std::uint8_t> stsz;
    appendBe32(stsz, 0);
    appendBe32(stsz, sampleSize);
    appendBe32(stsz, sampleCount);

    std::vector<std::uint8_t> stsc;
    appendBe32(stsc, 0);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);
    appendBe32(stsc, samplesPerChunk);
    appendBe32(stsc, 1);

    // chunk 偏移要等文件布局定下来才知道，先占位。
    std::vector<std::uint8_t> stco;
    appendBe32(stco, 0);
    appendBe32(stco, chunkCount);
    const std::size_t offsetSlot = stco.size();
    for (std::uint32_t index = 0; index < chunkCount; ++index) {
        appendBe32(stco, 0);
    }

    const std::vector<std::uint8_t> stbl = box(
        fourcc('s', 't', 'b', 'l'),
        concat({box(fourcc('s', 't', 's', 'd'), stsd),
                box(fourcc('s', 't', 's', 'z'), stsz),
                box(fourcc('s', 't', 's', 'c'), stsc),
                box(fourcc('s', 't', 'c', 'o'), stco)}));
    const std::vector<std::uint8_t> moov = box(
        fourcc('m', 'o', 'o', 'v'),
        box(fourcc('t', 'r', 'a', 'k'),
            box(fourcc('m', 'd', 'i', 'a'),
                box(fourcc('m', 'i', 'n', 'f'), stbl))));

    Built built;
    built.bytes = moov;
    built.dataOffset = built.bytes.size() + 8;
    std::vector<std::uint8_t> payload;
    for (std::uint32_t index = 0; index < sampleCount; ++index) {
        payload.insert(payload.end(), sampleSize,
                       static_cast<std::uint8_t>(index + 1));
    }
    const std::vector<std::uint8_t> mdat = box(fourcc('m', 'd', 'a', 't'),
                                               payload);
    built.bytes.insert(built.bytes.end(), mdat.begin(), mdat.end());

    // 回填 chunk 偏移。stco 在 moov 里的位置 = moov 头 + trak 头 + mdia 头
    // + minf 头 + stbl 头 + 前三个盒子 + stco 头。
    const std::size_t stcoStart =
        built.bytes.size() - mdat.size() -
        (stco.size() + 8) + 8;
    for (std::uint32_t index = 0; index < chunkCount; ++index) {
        const std::uint64_t offset =
            built.dataOffset +
            static_cast<std::uint64_t>(index) * samplesPerChunk * sampleSize;
        const std::size_t at = stcoStart + offsetSlot + index * 4;
        built.bytes[at] = static_cast<std::uint8_t>(offset >> 24);
        built.bytes[at + 1] = static_cast<std::uint8_t>(offset >> 16);
        built.bytes[at + 2] = static_cast<std::uint8_t>(offset >> 8);
        built.bytes[at + 3] = static_cast<std::uint8_t>(offset);
    }
    return built;
}

void testSamplesAreLocatedAndReadable() {
    const Built built = buildFile(4, 3, 2, kTest);
    const MemorySource source(built.bytes.data(), built.bytes.size());
    const std::uint32_t accepted[] = {kTest};
    auto index = findSamples(source, accepted, 2);
    CHECK(static_cast<bool>(index));
    if (!index) return;
    const SampleIndex value = std::move(index).value();
    CHECK(value.trackCount == 1);
    CHECK(value.samples.size() == 6);
    if (value.samples.size() != 6) return;

    for (std::size_t item = 0; item < value.samples.size(); ++item) {
        CHECK(value.samples[item].sample == item);
        CHECK(value.samples[item].size == 4);
        auto bytes = readSample(source, value.samples[item]);
        CHECK(static_cast<bool>(bytes));
        if (!bytes) return;
        const std::vector<std::uint8_t> content = std::move(bytes).value();
        CHECK(content.size() == 4);
        // 样本内容是自己的序号重复四次；偏移算错会读到相邻样本。
        CHECK(content[0] == static_cast<std::uint8_t>(item + 1));
        CHECK(content[3] == static_cast<std::uint8_t>(item + 1));
    }
}

void testUnmatchedEntryTypeIsNotAnError() {
    // 类型不匹配的轨道不是损坏，只是不是要找的轨道——但整个文件里
    // 一条都没有时才报 unsupported。
    const Built built = buildFile(4, 2, 2, fourcc('o', 't', 'h', 'r'));
    const MemorySource source(built.bytes.data(), built.bytes.size());
    const std::uint32_t accepted[] = {kTest};
    auto index = findSamples(source, accepted, 2);
    CHECK(!index);
    if (!index) {
        CHECK(std::move(index).error().code() == ErrorCode::unsupported);
    }
}

void testTruncatedFileIsRejected() {
    Built built = buildFile(4, 2, 2, kTest);
    // 砍掉尾部，让最后一个样本落在文件之外。
    built.bytes.resize(built.bytes.size() - 5);
    const MemorySource source(built.bytes.data(), built.bytes.size());
    const std::uint32_t accepted[] = {kTest};
    CHECK(!findSamples(source, accepted, 2));
}

void testZeroLengthBoxIsRejected() {
    // 长度字段为 0 表示"直到父盒子结束"；在顶层它会吃掉剩余全部字节，
    // 因此这里用长度 8 的空盒子后跟一个长度 0 的盒子，确认不会死循环。
    std::vector<std::uint8_t> bytes;
    appendBe32(bytes, 8);
    appendBe32(bytes, fourcc('f', 'r', 'e', 'e'));
    appendBe32(bytes, 0);
    appendBe32(bytes, fourcc('f', 'r', 'e', 'e'));
    const MemorySource source(bytes.data(), bytes.size());
    const std::uint32_t accepted[] = {kTest};
    // 不含 moov，应当报"没有目标轨道"而不是挂住。
    auto index = findSamples(source, accepted, 2);
    CHECK(!index);
}

void testShortHeaderIsRejected() {
    const std::vector<std::uint8_t> bytes = {0, 0, 0};
    const MemorySource source(bytes.data(), bytes.size());
    const std::uint32_t accepted[] = {kTest};
    CHECK(!findSamples(source, accepted, 2));
}

void testFileSourceMatchesMemorySource() {
    const Built built = buildFile(4, 2, 2, kTest);
    std::string blob(reinterpret_cast<const char*>(built.bytes.data()),
                     built.bytes.size());
    std::istringstream stream(blob, std::ios::binary);
    const FileSource fileSource(stream, built.bytes.size());
    const MemorySource memorySource(built.bytes.data(), built.bytes.size());
    const std::uint32_t accepted[] = {kTest};

    auto viaFile = findSamples(fileSource, accepted, 2);
    auto viaMemory = findSamples(memorySource, accepted, 2);
    CHECK(static_cast<bool>(viaFile));
    CHECK(static_cast<bool>(viaMemory));
    if (!viaFile || !viaMemory) return;
    const SampleIndex a = std::move(viaFile).value();
    const SampleIndex b = std::move(viaMemory).value();
    CHECK(a.samples.size() == b.samples.size());
    if (a.samples.size() != b.samples.size()) return;
    for (std::size_t item = 0; item < a.samples.size(); ++item) {
        CHECK(a.samples[item].offset == b.samples[item].offset);
        auto fromFile = readSample(fileSource, a.samples[item]);
        auto fromMemory = readSample(memorySource, b.samples[item]);
        CHECK(static_cast<bool>(fromFile));
        CHECK(static_cast<bool>(fromMemory));
        if (!fromFile || !fromMemory) return;
        CHECK(std::move(fromFile).value() == std::move(fromMemory).value());
    }
}

// 变体：用 stz2 存样本长度、用 co64 存 chunk 偏移，并可放两条轨道。
// 这三处是同一份信息的另一种编码，实文件里都出现过。
Built buildVariant(std::uint8_t stz2FieldWidth, bool useCo64,
                   unsigned trackCount) {
    const std::uint32_t sampleSize = 3;
    const std::uint32_t samplesPerTrack = 4;

    std::vector<std::uint8_t> stsd;
    appendBe32(stsd, 0);
    appendBe32(stsd, 1);
    appendBe32(stsd, 16);
    appendBe32(stsd, kTest);
    appendBe32(stsd, 0);
    appendBe32(stsd, 0);

    // stz2 的布局是 version/flags(4) + reserved(3) + field_size(1) + count(4)。
    std::vector<std::uint8_t> stz2;
    appendBe32(stz2, 0);
    stz2.push_back(0);
    stz2.push_back(0);
    stz2.push_back(0);
    stz2.push_back(stz2FieldWidth);
    appendBe32(stz2, samplesPerTrack);
    if (stz2FieldWidth == 4) {
        for (std::uint32_t index = 0; index < samplesPerTrack; index += 2) {
            stz2.push_back(
                static_cast<std::uint8_t>((sampleSize << 4) | sampleSize));
        }
    } else if (stz2FieldWidth == 8) {
        for (std::uint32_t index = 0; index < samplesPerTrack; ++index) {
            stz2.push_back(static_cast<std::uint8_t>(sampleSize));
        }
    } else {
        for (std::uint32_t index = 0; index < samplesPerTrack; ++index) {
            stz2.push_back(0);
            stz2.push_back(static_cast<std::uint8_t>(sampleSize));
        }
    }

    std::vector<std::uint8_t> stsc;
    appendBe32(stsc, 0);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);
    appendBe32(stsc, samplesPerTrack);
    appendBe32(stsc, 1);

    std::vector<std::uint8_t> offsets;
    appendBe32(offsets, 0);
    appendBe32(offsets, 1);
    if (useCo64) appendBe32(offsets, 0);
    appendBe32(offsets, 0);
    const std::uint32_t offsetsType =
        useCo64 ? fourcc('c', 'o', '6', '4') : fourcc('s', 't', 'c', 'o');

    const std::vector<std::uint8_t> stbl = box(
        fourcc('s', 't', 'b', 'l'),
        concat({box(fourcc('s', 't', 's', 'd'), stsd),
                box(fourcc('s', 't', 'z', '2'), stz2),
                box(fourcc('s', 't', 's', 'c'), stsc),
                box(offsetsType, offsets)}));
    const std::vector<std::uint8_t> trak = box(
        fourcc('t', 'r', 'a', 'k'),
        box(fourcc('m', 'd', 'i', 'a'), box(fourcc('m', 'i', 'n', 'f'), stbl)));

    std::vector<std::uint8_t> moovPayload;
    for (unsigned track = 0; track < trackCount; ++track) {
        moovPayload.insert(moovPayload.end(), trak.begin(), trak.end());
    }
    Built built;
    built.bytes = box(fourcc('m', 'o', 'o', 'v'), moovPayload);
    built.dataOffset = built.bytes.size() + 8;

    std::vector<std::uint8_t> payload;
    for (std::uint32_t index = 0; index < samplesPerTrack; ++index) {
        payload.insert(payload.end(), sampleSize,
                       static_cast<std::uint8_t>(index + 1));
    }
    const std::vector<std::uint8_t> mdat =
        box(fourcc('m', 'd', 'a', 't'), payload);
    built.bytes.insert(built.bytes.end(), mdat.begin(), mdat.end());

    // 每条轨道的偏移盒子都指向同一段数据。按类型标签定位再回填，
    // 比按盒子长度算偏移稳——布局一改，算术就错，标签不会。
    std::vector<std::uint8_t> tag;
    appendBe32(tag, offsetsType);
    const std::size_t width = useCo64 ? 8 : 4;
    for (std::size_t at = 0; at + 4 <= built.bytes.size(); ++at) {
        if (!std::equal(tag.begin(), tag.end(), built.bytes.begin() + at)) {
            continue;
        }
        // 标签之后是 version/flags(4) + count(4)，然后才是偏移数组。
        const std::size_t slot = at + 4 + 8;
        if (slot + width > built.bytes.size()) break;
        for (std::size_t byte = 0; byte < width; ++byte) {
            built.bytes[slot + byte] = static_cast<std::uint8_t>(
                built.dataOffset >> ((width - 1 - byte) * 8));
        }
    }
    return built;
}

void testAlternateTableEncodings() {
    const std::uint32_t accepted[] = {kTest};
    const std::uint8_t widths[] = {4, 8, 16};
    for (std::uint8_t width : widths) {
        for (bool useCo64 : {false, true}) {
            const Built built = buildVariant(width, useCo64, 1);
            const MemorySource source(built.bytes.data(), built.bytes.size());
            auto index = findSamples(source, accepted, 2);
            CHECK(static_cast<bool>(index));
            if (!index) continue;
            const SampleIndex value = std::move(index).value();
            CHECK(value.samples.size() == 4);
            if (value.samples.size() != 4) continue;
            for (std::size_t item = 0; item < 4; ++item) {
                auto bytes = readSample(source, value.samples[item]);
                CHECK(static_cast<bool>(bytes));
                if (!bytes) break;
                const std::vector<std::uint8_t> content =
                    std::move(bytes).value();
                CHECK(content.size() == 3);
                CHECK(content[0] == static_cast<std::uint8_t>(item + 1));
            }
        }
    }
}

void testTrackLimitIsHonored() {
    // 两条同类型的轨道，上限 1：只取第一条，不报错。轨道序号仍然是
    // 源文件里的序号。
    const std::uint32_t accepted[] = {kTest};
    const Built built = buildVariant(8, false, 2);
    const MemorySource source(built.bytes.data(), built.bytes.size());

    auto limited = findSamples(source, accepted, 1);
    CHECK(static_cast<bool>(limited));
    if (limited) {
        const SampleIndex value = std::move(limited).value();
        CHECK(value.trackCount == 1);
        CHECK(value.samples.size() == 4);
        CHECK(value.samples.front().track == 0);
    }

    auto both = findSamples(source, accepted, 2);
    CHECK(static_cast<bool>(both));
    if (both) {
        const SampleIndex value = std::move(both).value();
        CHECK(value.trackCount == 2);
        CHECK(value.samples.size() == 8);
        CHECK(value.samples.back().track == 1);
    }
}

}  // namespace

int main() {
    testSamplesAreLocatedAndReadable();
    testUnmatchedEntryTypeIsNotAnError();
    testTruncatedFileIsRejected();
    testZeroLengthBoxIsRejected();
    testShortHeaderIsRejected();
    testFileSourceMatchesMemorySource();
    testAlternateTableEncodings();
    testTrackLimitIsHonored();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "isobmff reader contract ok\n";
    return 0;
}
