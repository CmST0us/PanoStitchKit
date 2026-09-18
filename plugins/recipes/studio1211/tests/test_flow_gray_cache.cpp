// Emit every float bit, not decimal approximations or a checksum. CTest compares
// this executable with original per-read conversion, per-pixel mask checks and
// serial flow directions. Include interior mask holes and threshold boundaries.
#include "pano/recipes/studio1211/ab_sun_glare.hpp"
#include "pano/recipes/studio1211/optical_flow.hpp"
#include <bit>
#include <cstdio>

using namespace pano;
namespace s = recipes::studio1211;
namespace h = platforms::host;

void dump(const h::FlowBuffer& field) {
    std::printf("%zu %zu %zu\n", field.width, field.height, field.rowStride);
    for (float value : field.values)
        std::printf("%08x\n", std::bit_cast<std::uint32_t>(value));
}

int main() {
    unsigned cases = 0;
    for (auto size : {std::pair{128U, 64U}, {257U, 83U}, {768U, 64U}})
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra})
            for (int scale : {1, 2})
                for (bool prepared : {false, true})
                    for (unsigned maskPattern : {0U, 1U, 2U}) {
                        ImageDescriptor d;
                        d.width = size.first;
                        d.height = size.second;
                        d.sample = SampleType::unorm8;
                        d.channels = order;
                        d.hasAlpha = true;
                        const std::size_t stride = d.width * 4 + 12;
                        std::vector<std::uint8_t> a(stride * d.height), b(a.size());
                        h::ImageSpan upper{a.data(), stride, d},
                            lower{b.data(), stride, d};
                        s::PisTemporalState state;
                        for (unsigned frame = 0; frame < 3; ++frame) {
                            for (unsigned y = 0; y < d.height; ++y)
                                for (unsigned x = 0; x < d.width; ++x) {
                                    const auto i = y * stride + x * 4;
                                    for (unsigned c = 0; c < 3; ++c) {
                                        a[i + c] = std::uint8_t(x * 7 + y * 13 +
                                                                c * 19 + frame * 3);
                                        b[i + c] = std::uint8_t((x + 3) * 7 + y * 13 +
                                                                c * 19 + frame * 3);
                                    }
                                    a[i + 3] = y + 4 >= d.height ? 0 : 255;
                                    b[i + 3] = y < 4 ? 0 : 255;
                                    if (maskPattern == 1) {
                                        if ((x / 11 + y / 7) % 5 == 0)
                                            a[i + 3] = 0;
                                        if ((x / 13 + y / 9) % 7 == 0)
                                            b[i + 3] = 0;
                                    } else if (maskPattern == 2) {
                                        a[i + 3] = std::uint8_t(199 + (x + y) % 3);
                                        b[i + 3] = std::uint8_t(199 + (x + y + 1) % 3);
                                    }
                                }
                            s::PisFlowOptions options;
                            options.coarsestScale = scale;
                            options.materializeDiagnosticFields = frame == 0;
                            options.applyProductFilter = frame != 1;
                            options.useAlphaMask = frame != 2;
                            auto result = [&]() -> Result<s::BidirectionalFlow> {
                                if (!prepared)
                                    return s::estimatePisFlow(upper, lower, options,
                                                              &state);
                                s::AbSunGlareOptions prep;
                                prep.entry = s::DjiPisFlowAbSunGlareEntry::flow_stitch;
                                prep.coarsest_scale = scale;
                                auto low =
                                    s::applyAbSunGlare(upper, lower, nullptr, prep);
                                if (!low)
                                    return std::move(low).error();
                                return s::estimatePisFlowWithPreparedLow(
                                    upper, lower, low.value().upper_low.span(),
                                    low.value().lower_low.span(), options, &state);
                            }();
                            if (!result) {
                                std::fprintf(stderr, "%s\n",
                                             result.error().message().c_str());
                                return 1;
                            }
                            const auto& flow = result.value();
                            std::printf("case %u %zu %zu %zu %08x %08x\n", cases++,
                                        flow.computationWidth, flow.computationHeight,
                                        flow.horizontalBorder,
                                        std::bit_cast<std::uint32_t>(flow.flowScaleW),
                                        std::bit_cast<std::uint32_t>(flow.flowScaleH));
                            for (const auto* field :
                                 {&flow.firstToSecond, &flow.secondToFirst,
                                  &flow.alignment, &flow.firstToSecondGrid,
                                  &flow.secondToFirstGrid, &flow.alignmentGrid})
                                dump(*field);
                        }
                    }
    std::fprintf(stderr, "Flow cache cases: %u\n", cases);
    return 0;
}
