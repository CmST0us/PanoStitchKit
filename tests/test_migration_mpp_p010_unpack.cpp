// 迁移等价性对照：新的 MPP 紧凑 10 bit 解包与旧的 internal::unpackMpp10BitRow*
// 逐位相同。
//
// 这一步没有任何数值运算，只是位重排，所以"逐位相同"是唯一有意义的标准，容差
// 在这里不存在。两边各有 NEON 与标量两条实现，四种组合都比：新旧的标量、新旧的
// 最优路径，以及新最优对旧标量——最后这一组能抓住"两边的 NEON 用同一种方式错"。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#include "../src/internal/mpp_p010.hpp"

#include "pano/platforms/rockchip/p010_unpack.hpp"

namespace {

namespace legacy = panostitchkit::internal;
namespace migrated = pano::platforms::rockchip;

int failures = 0;
int reported = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        if (reported < 10) std::printf("  [FAIL] %s\n", what);
        ++reported;
        ++failures;
    }
}

}  // namespace

int main() {
    std::printf("MPP 紧凑 10 bit 解包的迁移对照\n");
    std::printf("    向量化路径：%s\n",
                migrated::vectorizedUnpackAvailable() ? "有" : "无");

    std::mt19937 rng(0xb17u);
    std::uniform_int_distribution<unsigned> byteValue(0, 255);
    std::size_t compared = 0;
    std::size_t nonZero = 0;
    std::size_t vectorTailWidths = 0;

    for (std::size_t width = 2; width <= 256; width += 2) {
        for (int trial = 0; trial < 24; ++trial) {
            const std::size_t bytes = (width * 10U + 7U) / 8U;
            std::vector<std::uint8_t> source(bytes);
            for (auto& value : source) {
                value = static_cast<std::uint8_t>(byteValue(rng));
            }
            std::vector<std::uint16_t> legacyScalar(width, 0xAAAAU);
            std::vector<std::uint16_t> legacyBest(width, 0xBBBBU);
            std::vector<std::uint16_t> migratedScalar(width, 0xCCCCU);
            std::vector<std::uint16_t> migratedBest(width, 0xDDDDU);
            legacy::unpackMpp10BitRowScalar(source.data(), legacyScalar.data(), width);
            legacy::unpackMpp10BitRow(source.data(), legacyBest.data(), width);
            migrated::unpackMpp10BitRowScalar(source.data(), migratedScalar.data(),
                                              width);
            migrated::unpackMpp10BitRow(source.data(), migratedBest.data(), width);

            check(legacyScalar == migratedScalar, "新旧标量实现逐位相同");
            check(legacyBest == migratedBest, "新旧最优实现逐位相同");
            // 交叉比较：抓"两边的向量化路径以同一种方式错"。
            check(legacyScalar == migratedBest, "新的最优实现与旧的标量实现逐位相同");
            ++compared;
            for (const std::uint16_t value : migratedBest) {
                if (value != 0U) ++nonZero;
            }
            if (width % 16U != 0U && width > 16U) ++vectorTailWidths;
        }
    }

    // 非空洞性
    check(compared > 3000, "比较了足够多的宽度与样本");
    check(nonZero > compared * 10, "解包结果不是一片零");
    check(vectorTailWidths > 0, "覆盖到向量块之后还有标量尾部的宽度");

    if (failures == 0) {
        std::printf("    %zu 组宽度×样本全部逐位相同\n\n全部一致\n", compared);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
