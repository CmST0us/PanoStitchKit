#include "pano/recipes/studio1211/compensation_tables.hpp"

#include <algorithm>
#include <span>
#include <string>

namespace pano::recipes::studio1211 {
namespace {

// 某一张表的三路来源。名字与通道数不在这里重复——它们在头文件里，这里只回答
// "内容从视图的哪几个字段来"。第三路为空表示这张表只有两路（alpha 一类）。
using SlotRows = std::array<std::span<const float>, 3>;

SlotRows rowsFor(const ColumnCompensationView& compensation,
                 CompensationTableSlot slot) {
    switch (slot) {
        case CompensationTableSlot::factor00:
            return {compensation.master.luma, compensation.master.chromaRed,
                    compensation.master.chromaBlue};
        case CompensationTableSlot::factor01:
            return {compensation.slave.luma, compensation.slave.chromaRed,
                    compensation.slave.chromaBlue};
        case CompensationTableSlot::alpha:
            return {compensation.alphas.master, compensation.alphas.slave, {}};
        case CompensationTableSlot::meanGray:
            return {compensation.meanGray.master, compensation.meanGray.slave,
                    {}};
        case CompensationTableSlot::edgeFactor00:
            return {compensation.edgeMaster.luma,
                    compensation.edgeMaster.chromaRed,
                    compensation.edgeMaster.chromaBlue};
        case CompensationTableSlot::edgeFactor01:
            return {compensation.edgeSlave.luma,
                    compensation.edgeSlave.chromaRed,
                    compensation.edgeSlave.chromaBlue};
        case CompensationTableSlot::edgeAlpha:
            break;
    }
    return {compensation.edgeAlphas.master, compensation.edgeAlphas.slave, {}};
}

Status copyRow(std::span<const float> row, const CompensationTableSpec& spec,
               unsigned channel, std::vector<float>& packed) {
    // 空的一路当占位：内容留 0。mean_gray 是可选的，alpha 与边缘不参与时也是
    // 这条路。
    if (row.empty()) return success();
    const std::size_t width = spec.width;
    if (row.size() < width ||
        (row.size() != width && !spec.placeholder)) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         std::string("逐列补偿表 ") + spec.name +
                             " 的某一路长度与表宽不符")
            .with("table", spec.name)
            .with("channel", std::to_string(channel))
            .with("width", std::to_string(width))
            .with("actual", std::to_string(row.size()));
    }
    for (std::size_t index = 0; index < width; ++index) {
        packed[index * spec.channels + channel] = row[index];
    }
    return success();
}

}  // namespace

std::array<CompensationTableSpec, kCompensationTableCount>
compensationTableSpecs(const ColumnCompensationView& compensation) noexcept {
    const auto factorWidth = static_cast<std::uint32_t>(compensation.factorWidth);
    const auto alphaWidth = static_cast<std::uint32_t>(compensation.alphaWidth());
    const auto edgeFactorWidth =
        static_cast<std::uint32_t>(compensation.edgeFactorWidth());
    const auto edgeAlphaWidth =
        static_cast<std::uint32_t>(compensation.edgeAlphaWidth());
    const bool hasAlpha = compensation.hasAlpha();
    const bool hasEdge = compensation.hasEdge();
    // mean_gray 没有"参与"标志：给了就是给了，没给就是占位。
    const bool hasMeanGray =
        !compensation.meanGray.master.empty() ||
        !compensation.meanGray.slave.empty();
    const std::uint32_t widths[kCompensationTableCount] = {
        factorWidth, factorWidth,     alphaWidth,    factorWidth,
        edgeFactorWidth, edgeFactorWidth, edgeAlphaWidth};
    const bool placeholder[kCompensationTableCount] = {
        false, false, !hasAlpha, !hasMeanGray, !hasEdge, !hasEdge, !hasEdge};
    std::array<CompensationTableSpec, kCompensationTableCount> specs{};
    for (unsigned index = 0; index < kCompensationTableCount; ++index) {
        const auto slot = static_cast<CompensationTableSlot>(index);
        specs[index] = {compensationTableName(slot),
                        compensationTableChannels(slot), widths[index],
                        placeholder[index]};
    }
    return specs;
}

ImageDescriptor compensationTableDescriptor(
    const CompensationTableSpec& spec) {
    ImageDescriptor descriptor;
    descriptor.width = spec.width;
    descriptor.height = 1;
    descriptor.sample = SampleType::float32;
    descriptor.channels =
        spec.channels == 4U ? ChannelOrder::rgba : ChannelOrder::rg;
    descriptor.bitsPerSample = 32;
    descriptor.validRegion = Rect{0, 0, spec.width, 1};
    return descriptor;
}

Result<std::vector<float>> packCompensationTable(
    const ColumnCompensationView& compensation, CompensationTableSlot slot) {
    if (static_cast<unsigned>(slot) >= kCompensationTableCount) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "逐列补偿表的槽位越界")
            .with("slot", std::to_string(static_cast<unsigned>(slot)));
    }
    const CompensationTableSpec spec =
        compensationTableSpecs(compensation)[static_cast<unsigned>(slot)];
    if (spec.width == 0) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         std::string("逐列补偿表 ") + spec.name + " 的宽度为零");
    }
    const SlotRows rows = rowsFor(compensation, slot);
    std::vector<float> packed(
        static_cast<std::size_t>(spec.width) * spec.channels, 0.0F);
    for (unsigned channel = 0; channel < 3U; ++channel) {
        if (channel >= spec.channels) break;
        if (Status ok = copyRow(rows[channel], spec, channel, packed); !ok) {
            return std::move(ok).error();
        }
    }
    return packed;
}

Result<PackedColumnCompensation> packCompensationTables(
    const ColumnCompensationView& compensation) {
    // 先过契约校验。少了这一步，长度不符会在上面变成"某一路是 0"，那在画面上
    // 是一片轻微偏色，不是一个错误。
    if (Status ok = compensation.validate(); !ok) return std::move(ok).error();
    PackedColumnCompensation packed;
    packed.specs = compensationTableSpecs(compensation);
    for (unsigned index = 0; index < kCompensationTableCount; ++index) {
        const auto slot = static_cast<CompensationTableSlot>(index);
        auto values = packCompensationTable(compensation, slot);
        if (!values) return std::move(values).error();
        packed.descriptors[index] =
            compensationTableDescriptor(packed.specs[index]);
        packed.values[index] = std::move(values).value();
    }
    return packed;
}

}  // namespace pano::recipes::studio1211
