// 链清单的解析。**在哪儿都跑**：它是纯文本处理，而它是那一层唯一容易写错的部分。
//
// 清单少一行的后果是少跑一段、或少做一次排列——两者都不会报错，只会让某一段吃到
// 上一帧的张量。所以这条用例的重点不是"能解析"，而是**不合法的清单必须被拒绝**。

#include <cmath>
#include <cstdio>
#include <string>

#include "pano/platforms/rockchip/rknn_tensor_session.hpp"

namespace {

using namespace pano;
using pano::platforms::rockchip::parseChainManifest;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// 与 `scripts/models/split_nnflow.py` 实际写出来的那一份同形（NNFlow 的五段四排列）。
constexpr const char* kNnflow =
    "# NNFlow 切开之后的链\n"
    "# 批量轴上的排列交给主机做\n"
    "segment segment-0.rknn\n"
    "segment segment-1.rknn\n"
    "segment segment-2.rknn\n"
    "segment segment-3.rknn\n"
    "segment segment-4.rknn\n"
    "permute linear_12_cast_fp16 input_33_cast_fp16 576 576 288 288 0 288\n"
    "permute b_concat_features0_3_cast_fp16 input_47_cast_fp16 576 576 288 288 0 288\n"
    "permute linear_38_cast_fp16 input_443_cast_fp16 576 576 288 288 0 288\n"
    "permute b_concat_features0_11_cast_fp16 input_457_cast_fp16 576 576 288 288 0 288\n"
    "attention var_716_cast_fp16 var_719_cast_fp16 flow_1_cast_fp16 288 128 2 "
    "0.0883789062 flow_1_cast_fp16.value.f32 flow_1_cast_fp16.grid.f32\n"
    "attention var_2631_cast_fp16 var_2634_cast_fp16 flow_11_cast_fp16 288 128 2 "
    "0.0883789062 flow_11_cast_fp16.value.f32 flow_11_cast_fp16.grid.f32\n"
    "\n";

void testNnflow() {
    auto manifest = parseChainManifest(kNnflow);
    check(static_cast<bool>(manifest), "NNFlow 的清单能解析");
    if (!manifest) return;
    check(manifest.value().segments.size() == 5U, "五段");
    check(manifest.value().segments[2] == "segment-2.rknn", "段的顺序按清单");
    check(manifest.value().permutations.size() == 4U, "四次排列");
    const auto& rule = manifest.value().permutations[0];
    check(rule.source == "linear_12_cast_fp16" && rule.result == "input_33_cast_fp16",
          "排列的源与结果");
    check(rule.rows == 576U && rule.stride == 576U, "行数与每行元素数");
    check(rule.blocks.size() == 2U && rule.blocks[0] == std::pair<std::size_t, std::size_t>{288U, 288U} &&
              rule.blocks[1] == std::pair<std::size_t, std::size_t>{0U, 288U},
          "两块，顺序是后半再前半（两条带互换）");
    check(manifest.value().attentions.size() == 2U, "两处主机注意力");
    if (manifest.value().attentions.size() == 2U) {
        const auto& attention = manifest.value().attentions[0];
        check(attention.left == "var_716_cast_fp16" &&
                  attention.right == "var_719_cast_fp16" &&
                  attention.result == "flow_1_cast_fp16",
              "注意力的两路输入与结果");
        check(attention.rows == 288U && attention.channels == 128U &&
                  attention.components == 2U,
              "注意力的行数/通道数/分量数");
        check(std::fabs(attention.scale - 0.0883789062F) < 1e-9F, "注意力的 scale");
        check(attention.valueFile == "flow_1_cast_fp16.value.f32" &&
                  attention.gridFile == "flow_1_cast_fp16.grid.f32",
              "注意力的两个常量文件名");
    }
}

void testRefusals() {
    check(!parseChainManifest("permute a b 4 1 0 4\n"),
          "一段都没有的清单被拒绝");
    check(!parseChainManifest("segment s.rknn\nsegment\n"),
          "segment 后面没有文件名被拒绝");
    check(!parseChainManifest("segment s.rknn\npermute a b 4\n"),
          "permute 缺字段被拒绝");
    // **块加起来必须正好是全部行**：少一块的后果是结果里留着上一帧的行。
    check(!parseChainManifest("segment s.rknn\npermute a b 4 1 0 2\n"),
          "块没覆盖全部行被拒绝");
    check(!parseChainManifest("segment s.rknn\npermute a b 4 1 0 2 2 4\n"),
          "块越界被拒绝");
    check(!parseChainManifest("segment s.rknn\npermute a b 4 1 0 4 0 0\n"),
          "零长的块被拒绝");
    check(!parseChainManifest("segment s.rknn\nsomething else\n"),
          "不认识的行被拒绝（不是忽略）");
    check(!parseChainManifest("segment s.rknn\nattention a b c 288 128\n"),
          "attention 缺字段被拒绝");
    check(!parseChainManifest(
              "segment s.rknn\nattention a b c 0 128 2 0.1 v.f32 g.f32\n"),
          "attention 的行数为零被拒绝");
    // 注释与空行忽略，但不能因此把清单当空的。
    auto only = parseChainManifest("# 只有注释\n\n   \n");
    check(!only, "只有注释的清单被拒绝");
}

void testWithoutPermutations() {
    auto manifest = parseChainManifest("segment one.rknn\n");
    check(static_cast<bool>(manifest), "一段、没有排列也是合法的");
    if (manifest) {
        check(manifest.value().permutations.empty(), "没有排列");
    }
}

}  // namespace

int main() {
    std::printf("链清单的解析\n");
    testNnflow();
    testWithoutPermutations();
    testRefusals();
    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
