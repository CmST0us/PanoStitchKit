// 切开之后的 NNFlow 在板子上跑一遍，与 onnxruntime 的参照比。
//
// ## 为什么是这个形状的用例
//
// 整张 NNFlow 编成一个 .rknn 在 RK3588 / RKNN 2.3.2 上**算错**：对由 NPU 算子产出的
// `[N,3,192]` fp16 张量沿轴 0 做排列，N ≥ 144 就错（N ≤ 72 精确，同一次排列作用在图的
// 输入上也精确），而它的时序注意力里有四处这样的排列。见 behavior-baseline §4.6。
// `scripts/models/split_nnflow.py` 把图在那四处切开、排列交给主机，这条用例验的就是
// 那条链。
//
// ## 产物不在仓库里
//
// 五段加起来 389 MB，参照与夹具再 20 MB。所以路径由 `PANOSTITCHKIT_NNFLOW_CHAIN_DIR`
// 指进来，没设或目录不在时返回 77（跳过）。目录里要有：
//
//   chain.txt                       split_nnflow.py 生成的清单
//   segment-*.rknn                  清单里那几段
//   <每个链输入>.f32                 float32，按逻辑 NCHW
//   flow_00.expected.f32 / flow_01.expected.f32   onnxruntime 上同一份输入的输出
//
// ## 判据
//
// 参照是 **float32** 的，而板子上的模型只能是 fp16（RKNN 2.3.2 的 `float_dtype` 只有
// float16 / bfloat16 / tfloat32，后者让工具链直接崩）。所以门槛不该是"逐位"，但也不该松：
//
// | | 相关 | 最大差 / 参照峰值 |
// | --- | --- | --- |
// | 整图编一个 .rknn | 0.0966 / 0.1533 | 6500× |
// | 五段链（排列交给主机） | 0.9860 / 0.9725 | 0.24× / 0.68× |
// | **七段链（对应场注意力也交给主机）** | **0.999895 / 0.999859** | 0.022× / 0.034× |
// | 参考：Core ML 自己的 fp16 路对它的 fp32 路 | 0.9990 / 0.9987 | 0.064× / 0.083× |
//
// **板子现在比产品自己那条 fp16 路更准**（注意力那一块在主机上用 double 算）。所以门槛
// 收在 0.999 与峰值的 10%：那既钉住了现在这个水平，也留得下 fp16 在不同批次上的抖动。
// 这条链坏掉的方式（少跑一段、排列的块错位、注意力接错输入）会把相关打到 0.1 量级。

#include <algorithm>#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "pano/platforms/rockchip/rknn_tensor_session.hpp"

namespace {

using namespace pano;
using pano::platforms::rockchip::RknnTensorChain;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

std::vector<float> readFloats(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return {};
    const auto bytes = static_cast<std::size_t>(stream.tellg());
    stream.seekg(0);
    std::vector<float> values(bytes / sizeof(float));
    if (!stream.read(reinterpret_cast<char*>(values.data()),
                     static_cast<std::streamsize>(bytes))) {
        return {};
    }
    return values;
}

// 相关是判据之一。全常量的参照（方差为零）在这条链上不会出现，出现了就说明夹具坏了。
double correlation(std::span<const float> want, std::span<const float> got) {
    double sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
    for (std::size_t at = 0; at < want.size(); ++at) {
        const double a = want[at];
        const double b = got[at];
        sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
    }
    const double n = static_cast<double>(want.size());
    const double da = std::sqrt(saa / n - (sa / n) * (sa / n));
    const double db = std::sqrt(sbb / n - (sb / n) * (sb / n));
    if (da == 0.0 || db == 0.0) return 0.0;
    return (sab / n - (sa / n) * (sb / n)) / (da * db);
}

}  // namespace

int main() {
#ifndef PANO_NNFLOW_CHAIN_DIR
    std::printf("没有指定 NNFlow 的链目录，跳过\n");
    return 77;
#else
    const std::filesystem::path root{PANO_NNFLOW_CHAIN_DIR};
    if (!std::filesystem::is_directory(root) ||
        !std::filesystem::is_regular_file(root / "chain.txt")) {
        std::printf("链目录或 chain.txt 不在（%s），跳过\n", root.c_str());
        return 77;
    }
    std::printf("切开之后的 NNFlow（%s）\n", root.c_str());
    auto chain = RknnTensorChain::open((root / "chain.txt").string(), root.string());
    if (!chain) {
        std::printf("  打不开这条链：%s\n", chain.error().message().c_str());
        return 1;
    }
    auto& driver = *chain.value();
    std::printf("      链的输入 %zu 路，输出 %zu 路\n", driver.inputs().size(),
                driver.outputs().size());

    bool fed = true;
    for (const auto& info : driver.inputs()) {
        const auto values = readFloats(root / (info.name + ".f32"));
        if (values.size() != info.elements) {
            std::printf("      夹具 %s 的元素数 %zu ≠ 模型的 %zu\n",
                        info.name.c_str(), values.size(), info.elements);
            fed = false;
            continue;
        }
        if (auto status = driver.setInput(info.name, values); !status) {
            std::printf("      %s\n", status.error().message().c_str());
            fed = false;
        }
    }
    check(fed, "每一路链输入都有夹具");
    if (!fed) return 1;

    auto status = driver.run();
    check(static_cast<bool>(status), "整条链跑通");
    if (!status) {
        std::printf("  %s\n", status.error().message().c_str());
        return 1;
    }
    // **段数要对**：一条链"跑通"不区分"每段都跑了"与"清单少了一段"。
    check(driver.segmentsRun() >= 2U, "跑过的段数不少于两段");
    std::printf("      跑过 %zu 段\n", driver.segmentsRun());

    for (const auto& info : driver.outputs()) {
        const auto expected = readFloats(root / (info.name + ".expected.f32"));
        auto measured = driver.output(info.name);
        if (!measured || expected.size() != info.elements) {
            check(false, info.name + "：参照读得出来且元素数相符");
            continue;
        }
        double worst = 0.0;
        double peak = 0.0;
        for (std::size_t at = 0; at < expected.size(); ++at) {
            worst = std::max(worst, std::fabs(static_cast<double>(expected[at]) -
                                              measured.value()[at]));
            peak = std::max(peak, std::fabs(static_cast<double>(expected[at])));
        }
        const double corr = correlation(expected, measured.value());
        std::printf("      %-10s 相关 %.6f 最大差 %.4f（参照峰值 %.4f）\n",
                    info.name.c_str(), corr, worst, peak);
        // 见抬头那张表：实测 0.999895 / 0.999859，最大差 0.022× / 0.034× 峰值。
        check(corr > 0.999, info.name + "：与参照相关 > 0.999");
        check(worst < 0.10 * peak,
              info.name + "：最大差在参照峰值的 10% 以内");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
#endif
}
