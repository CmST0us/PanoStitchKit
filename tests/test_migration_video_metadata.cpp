// 迁移等价性：新的容器层 + 线格式解码 + 机型 schema 与旧的 video_metadata
// 在同一批合成文件上给出同一个结论。
//
// 这三层各自的契约测试证明它们"自己是对的"；这里证明**接起来之后与旧实现
// 一致**。三层里任何一层的偏差都会在这里显现：容器层找错样本、线格式切错
// 字段、schema 认错机型，最终的 product_schema 就不一样。
//
// 用例故意包含旧实现会拒绝的输入。等价性不只是"都成功时结果相同"，还包括
// "都失败" ——只比成功路径会放过一个把损坏数据当合法数据吃下去的实现。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "panostitchkit/video_metadata.hpp"
#include "pano/cameras/dji/metadata_schema.hpp"
#include "pano/containers/isobmff/reader.hpp"

namespace {

int failures = 0;

void note(const char* what) {
    std::cerr << what << " mismatch\n";
    ++failures;
}

namespace isobmff = pano::containers::isobmff;
namespace dji = pano::cameras::dji;

void appendBe32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    out.push_back(static_cast<std::uint8_t>(value >> 24));
    out.push_back(static_cast<std::uint8_t>(value >> 16));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
    out.push_back(static_cast<std::uint8_t>(value));
}

void appendVarint(std::vector<std::uint8_t>& out, std::uint64_t value) {
    while (value >= 0x80U) {
        out.push_back(static_cast<std::uint8_t>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<std::uint8_t>(value));
}

void appendBytesField(std::vector<std::uint8_t>& out, std::uint32_t number,
                      const std::vector<std::uint8_t>& payload) {
    appendVarint(out, (static_cast<std::uint64_t>(number) << 3U) | 2U);
    appendVarint(out, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
}

std::vector<std::uint8_t> box(const char (&type)[5],
                              const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> out;
    appendBe32(out, static_cast<std::uint32_t>(payload.size() + 8));
    for (unsigned index = 0; index < 4; ++index) {
        out.push_back(static_cast<std::uint8_t>(type[index]));
    }
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// ProductMeta { clip[1] { header[1] { protoFilename[1] } } }
std::vector<std::uint8_t> makeProductMeta(const std::string& filename) {
    std::vector<std::uint8_t> header;
    if (!filename.empty()) {
        appendBytesField(header, 1,
                         std::vector<std::uint8_t>(filename.begin(),
                                                   filename.end()));
    }
    std::vector<std::uint8_t> clip;
    appendBytesField(clip, 1, header);
    std::vector<std::uint8_t> product;
    appendBytesField(product, 1, clip);
    return product;
}

// 一个带 djmd 轨道的最小 MP4：ftyp / mdat / moov，样本表用 stsz+stsc+stco。
std::vector<std::uint8_t> makeMp4(
    const std::vector<std::vector<std::uint8_t>>& samples,
    const char (&entryType)[5]) {
    std::vector<std::uint8_t> ftypPayload{'i', 's', 'o', 'm', 0, 0, 0, 0,
                                          'i', 's', 'o', 'm'};
    const std::vector<std::uint8_t> ftyp = box("ftyp", ftypPayload);
    std::vector<std::uint8_t> mdatPayload;
    for (const std::vector<std::uint8_t>& sample : samples) {
        mdatPayload.insert(mdatPayload.end(), sample.begin(), sample.end());
    }
    const std::vector<std::uint8_t> mdat = box("mdat", mdatPayload);

    std::vector<std::uint8_t> stsd(4, 0);
    appendBe32(stsd, 1);
    appendBe32(stsd, 8);
    for (unsigned index = 0; index < 4; ++index) {
        stsd.push_back(static_cast<std::uint8_t>(entryType[index]));
    }

    std::vector<std::uint8_t> stsz(4, 0);
    appendBe32(stsz, 0);
    appendBe32(stsz, static_cast<std::uint32_t>(samples.size()));
    for (const std::vector<std::uint8_t>& sample : samples) {
        appendBe32(stsz, static_cast<std::uint32_t>(sample.size()));
    }

    std::vector<std::uint8_t> stsc(4, 0);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);
    appendBe32(stsc, 1);

    std::vector<std::uint8_t> stco(4, 0);
    appendBe32(stco, static_cast<std::uint32_t>(samples.size()));
    auto chunkOffset = static_cast<std::uint32_t>(ftyp.size() + 8U);
    for (const std::vector<std::uint8_t>& sample : samples) {
        appendBe32(stco, chunkOffset);
        chunkOffset += static_cast<std::uint32_t>(sample.size());
    }

    std::vector<std::uint8_t> stbl;
    for (const std::vector<std::uint8_t>& child :
         {box("stsd", stsd), box("stsz", stsz), box("stsc", stsc),
          box("stco", stco)}) {
        stbl.insert(stbl.end(), child.begin(), child.end());
    }
    const std::vector<std::uint8_t> moov = box(
        "moov",
        box("trak", box("mdia", box("minf", box("stbl", stbl)))));

    std::vector<std::uint8_t> output;
    output.insert(output.end(), ftyp.begin(), ftyp.end());
    output.insert(output.end(), mdat.begin(), mdat.end());
    output.insert(output.end(), moov.begin(), moov.end());
    return output;
}

// 用新的三层重做旧实现在 product_schema 上做的事。
struct Rebuilt {
    bool ok = false;
    std::string schema;
    std::size_t sampleCount = 0;
    std::size_t trackCount = 0;
};

Rebuilt rebuild(const std::vector<std::uint8_t>& mp4) {
    Rebuilt out;
    const isobmff::MemorySource source(mp4.data(), mp4.size());
    const std::uint32_t accepted[] = {
        isobmff::fourcc('d', 'j', 'm', 'd'),
        isobmff::fourcc('x', 't', 'm', 'd'),
    };
    auto index = isobmff::findSamples(source, accepted, 2);
    if (!index) return out;
    const isobmff::SampleIndex value = std::move(index).value();
    out.sampleCount = value.samples.size();
    out.trackCount = value.trackCount;

    for (const isobmff::SampleReference& reference : value.samples) {
        auto bytes = isobmff::readSample(source, reference);
        if (!bytes) return out;
        const std::vector<std::uint8_t> sample = std::move(bytes).value();
        auto candidate = dji::discoverSchema(sample);
        if (!candidate) return out;
        const std::string name = std::move(candidate).value();
        if (name.empty()) continue;
        // 旧实现在两条轨道声明不同机型时拒绝整份文件。
        if (!out.schema.empty() && out.schema != name) return out;
        out.schema = name;
    }
    out.ok = true;
    return out;
}

void compare(const std::vector<std::uint8_t>& mp4, const char* label) {
    auto legacy = panostitchkit::parseDjiVideoMetadata(mp4.data(), mp4.size());
    const Rebuilt migrated = rebuild(mp4);
    if (static_cast<bool>(legacy) != migrated.ok) {
        note(label);
        return;
    }
    if (!legacy) return;
    const panostitchkit::DjiVideoMetadata& value = legacy.value();
    if (value.product_schema != migrated.schema ||
        value.metadata_sample_count != migrated.sampleCount ||
        value.metadata_track_count != migrated.trackCount) {
        note(label);
    }
}

}  // namespace

int main() {
    // 认得出的机型、认不出的机型、以及完全没有文件名。
    const char* filenames[] = {
        "dvtm_oqb101.proto", "dvtm_oq101.proto", "dvtm_oq102.proto",
        "dvtm_wab530.proto", "dvtm_assemble.proto", "DVTM_OQ102.PROTO",
        "dvtm_unknown.proto", "",
    };
    for (const char* filename : filenames) {
        compare(makeMp4({makeProductMeta(filename)}, "djmd"), filename);
    }

    // 多个样本：容器层必须把它们都找出来，schema 只认第一个非空的。
    compare(makeMp4({makeProductMeta("dvtm_oq102.proto"),
                     makeProductMeta(""),
                     makeProductMeta("dvtm_oq102.proto")},
                    "djmd"),
            "multiple samples");

    // 两个样本声明不同机型：两侧都必须拒绝。
    compare(makeMp4({makeProductMeta("dvtm_oq101.proto"),
                     makeProductMeta("dvtm_oq102.proto")},
                    "djmd"),
            "conflicting schemas");

    // xtmd 轨道同样被接受。
    compare(makeMp4({makeProductMeta("dvtm_oq102.proto")}, "xtmd"), "xtmd");

    // 非元数据轨道：两侧都该说"没有目标轨道"。
    compare(makeMp4({makeProductMeta("dvtm_oq102.proto")}, "vide"), "vide");

    // 截断的文件与损坏的样本内容。
    std::vector<std::uint8_t> truncated =
        makeMp4({makeProductMeta("dvtm_oq102.proto")}, "djmd");
    truncated.resize(truncated.size() / 2);
    compare(truncated, "truncated file");

    std::vector<std::uint8_t> badSample;
    appendVarint(badSample, (1U << 3U) | 2U);
    appendVarint(badSample, 200);
    badSample.push_back('x');
    compare(makeMp4({badSample}, "djmd"), "malformed sample");

    if (failures != 0) {
        std::cerr << failures << " comparison(s) failed\n";
        return 1;
    }
    std::cout << "video metadata migration equivalence ok\n";
    return 0;
}
