#include "pano/contracts/image.hpp"

#include <sstream>

namespace pano {
namespace {

std::string_view sampleName(SampleType sample) noexcept {
    switch (sample) {
        case SampleType::unorm8: return "unorm8";
        case SampleType::unorm16: return "unorm16";
        case SampleType::float16: return "float16";
        case SampleType::float32: return "float32";
    }
    return "unknown";
}

std::string_view channelName(ChannelOrder channels) noexcept {
    switch (channels) {
        case ChannelOrder::r: return "r";
        case ChannelOrder::rg: return "rg";
        case ChannelOrder::rgb: return "rgb";
        case ChannelOrder::rgba: return "rgba";
        case ChannelOrder::bgra: return "bgra";
        case ChannelOrder::yuv420SemiPlanar: return "yuv420sp";
    }
    return "unknown";
}

std::uint8_t containerBits(SampleType sample) noexcept {
    switch (sample) {
        case SampleType::unorm8: return 8;
        case SampleType::unorm16:
        case SampleType::float16: return 16;
        case SampleType::float32: return 32;
    }
    return 0;
}

}  // namespace

bool ImageDescriptor::valid() const noexcept {
    if (width == 0 || height == 0) return false;
    if (bitsPerSample == 0) return false;
    // 有效位深不能超过容器：10 bit 装进 unorm16 合法，18 bit 不合法。
    if (bitsPerSample > containerBits(sample)) return false;
    if (hasAlpha && channels != ChannelOrder::rgba &&
        channels != ChannelOrder::bgra) {
        return false;
    }
    return validRegionInBounds();
}

bool ImageDescriptor::validRegionInBounds() const noexcept {
    // 未指定有效区域时按整幅图处理。
    if (validRegion.empty()) return true;
    const std::uint64_t right =
        static_cast<std::uint64_t>(validRegion.x) + validRegion.width;
    const std::uint64_t bottom =
        static_cast<std::uint64_t>(validRegion.y) + validRegion.height;
    return right <= width && bottom <= height;
}

std::string ImageDescriptor::describe() const {
    std::ostringstream out;
    out << width << 'x' << height << ' ' << channelName(channels) << '/'
        << sampleName(sample) << '@' << static_cast<int>(bitsPerSample)
        << "bit";
    if (!validRegion.empty()) {
        out << " valid=" << validRegion.width << 'x' << validRegion.height
            << '+' << validRegion.x << '+' << validRegion.y;
    }
    if (color.transfer == ColorSpec::Transfer::linear) out << " linear-light";
    return out.str();
}

}  // namespace pano
