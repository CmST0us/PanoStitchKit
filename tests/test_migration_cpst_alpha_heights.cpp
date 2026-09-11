// 迁移等价性对照：CPST alpha 高度的业务校验，以及"gamma 视图已被覆盖"这个判断。
//
// 两件小事，但第二件值得写下来：`DjiPisFlowAiSepGammaView::validate()` **没有**
// 单独迁移，因为它就是一个 RGBA16Float 视图，而 `Rgba16FloatSpan::validate()`
// 已经覆盖了它的全部检查（还多查了首地址对齐）。"已被覆盖"是一个判断，判断要验，
// 所以这里扫一遍两者的接受/拒绝是否一致。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "panostitchkit/pis_flow_ai_sep.hpp"

#include "pano/contracts/image16.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

}  // namespace

int main() {
    std::printf("CPST alpha 高度与 gamma 视图的迁移对照\n");

    // ---- alpha 高度：穷举边界 ----
    {
        const std::int32_t heights[] = {
            -1, 0, 1, 59, 60, 61, 1000,
            std::numeric_limits<std::int32_t>::min(),
            std::numeric_limits<std::int32_t>::max(),
        };
        // **要有 SIZE_MAX 这一档。** 负高度转成 size_t 是个巨大数，通常会被
        // 后面的 `> cpstSourceHeight` 顺带拦住——于是"拒绝负高度"这条检查怎么改
        // 都测不出来。只有源高等于 SIZE_MAX 时 `size_t(-1)` 不再大于它，那条检查
        // 才是唯一能拦住它的。
        const std::size_t sources[] = {0U, 1U, 60U, 240U, 2160U,
                                       std::numeric_limits<std::size_t>::max()};
        std::size_t accepted = 0;
        std::size_t rejected = 0;
        for (std::int32_t ext : heights) {
            for (std::int32_t edge : heights) {
                for (std::size_t source : sources) {
                    const bool want =
                        panostitchkit::validateDjiPisFlowAiSepCpstAlphaHeights(
                            ext, edge, source)
                            .ok();
                    const bool got = static_cast<bool>(
                        recipe::validateCpstAlphaHeights(ext, edge, source));
                    check(want == got,
                          "alpha 高度 " + std::to_string(ext) + "/" +
                              std::to_string(edge) + " 源高 " +
                              std::to_string(source));
                    if (got) ++accepted; else ++rejected;
                }
            }
        }
        // 非空性：两边同时拒绝也算"一致"。
        check(accepted >= 10U, "有足够多的组合被接受");
        check(rejected >= 10U, "拒绝路径覆盖得足够广");
        // 边界本身：恰好等于源高要接受，多一就要拒。
        check(static_cast<bool>(recipe::validateCpstAlphaHeights(60, 60, 60U)),
              "恰好等于源高被接受");
        check(!recipe::validateCpstAlphaHeights(61, 60, 60U),
              "超出源高一格被拒绝");
    }

    // ---- gamma 视图：确认"已被 Rgba16FloatSpan 覆盖"这个判断 ----
    {
        std::vector<std::uint16_t> pixels(64U * 8U * 4U, 0U);
        struct Case {
            const char* name;
            bool withData;
            std::size_t width;
            std::size_t height;
            std::size_t rowStride;
        };
        const Case cases[] = {
            {"紧密行", true, 64U, 8U, 64U * 8U},
            {"带填充", true, 64U, 8U, 64U * 8U + 16U},
            {"空数据", false, 64U, 8U, 64U * 8U},
            {"宽为零", true, 0U, 8U, 0U},
            {"高为零", true, 64U, 0U, 64U * 8U},
            {"行跨度不足", true, 64U, 8U, 64U * 8U - 1U},
            {"单行且行跨度不足", true, 64U, 1U, 8U},
            {"行跨度奇数（未按 16 位对齐）", true, 64U, 8U, 64U * 8U + 1U},
        };
        std::size_t agreed = 0;
        std::size_t bothAccept = 0;
        for (const Case& item : cases) {
            panostitchkit::DjiPisFlowAiSepGammaView legacy;
            legacy.data = item.withData ? pixels.data() : nullptr;
            legacy.width = item.width;
            legacy.height = item.height;
            legacy.row_stride = item.rowStride;

            pano::Rgba16FloatSpan span;
            span.data = item.withData ? pixels.data() : nullptr;
            span.width = item.width;
            span.height = item.height;
            span.rowStride = item.rowStride;

            const bool want = legacy.validate().ok();
            const bool got = static_cast<bool>(span.validate());
            check(want == got,
                  std::string("gamma 视图与 RGBA16Float 视图判断一致：") +
                      item.name);
            if (want == got) ++agreed;
            if (want && got) ++bothAccept;
        }
        check(agreed == 8U, "八种情形全部一致");
        // 非空性：全都拒绝的话，"覆盖"这个判断就没被验证。
        check(bothAccept >= 2U, "其中有两种是两边都接受的");
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
