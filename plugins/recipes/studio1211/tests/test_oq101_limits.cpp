// 声明出来的几何限制与实际行为一致吗。
//
// `oq101Limits()` 把两张表交给调用方，让它在挑尺寸之前就知道有哪些合法值。
// **声明只有在与行为一致的时候才有用**：一张说 960 合法而解析却拒绝它的表，
// 比没有表更糟——调用方会按它去生成选项，然后在运行时才发现有一半开不起来。
//
// 所以这里对**表里的每一个值**都真的解析一次，并且对表外的值断言被拒绝。
// 一个把表清空的改动会让"表外的值被拒绝"照样通过，所以每一条都配了非空性守卫。

#include <cstdio>
#include <string>

#include "pano/recipes/studio1211/oq101_configuration.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

recipe::Oq101MetadataFacts facts() {
    recipe::Oq101MetadataFacts value;
    value.productSchema = "oq101";
    value.productName = "Osmo 360";
    value.sensorWidth = 1920;
    value.sensorHeight = 1920;
    value.hasCalibration = true;
    value.hasImuFrames = true;
    value.hasEisTiming = true;
    return value;
}

recipe::Oq101Requirements baseline() {
    recipe::Oq101Requirements value;
    value.inputWidth = 1920;
    value.inputHeight = 1920;
    value.resourceRoot = "/tmp/resources";
    value.computeBackend = recipe::Oq101ComputeBackend::openglEs;
    return value;
}

}  // namespace

int main() {
    std::printf("OQ101 声明出来的几何限制\n");

    const recipe::Oq101Limits limits = recipe::oq101Limits();
    // 非空性守卫：空表会让下面每一条"表外的值被拒绝"都通过。
    check(!limits.seamWidths.empty(), "重叠宽度表非空");
    check(!limits.highPrecisionOutputWidths.empty(), "高精度全景宽度表非空");

    // ---- 表里的每一个重叠宽度都真的能解析 ----
    {
        std::size_t accepted = 0;
        for (std::size_t width : limits.seamWidths) {
            recipe::Oq101Requirements requirements = baseline();
            requirements.seamWidth = width;
            auto resolved =
                recipe::resolveOq101Configuration(requirements, facts());
            check(resolved.operator bool(),
                  "声明的重叠宽度 " + std::to_string(width) + " 能解析");
            if (resolved) {
                ++accepted;
                // 解析出来的 seam 宽度应当是请求的那个，而不是被悄悄换掉。
                check(resolved.value().requirements.seamWidth == width,
                      "解析保留了请求的重叠宽度");
            }
        }
        check(accepted == limits.seamWidths.size(), "表里每一个都走通了");
    }

    // ---- 0 表示沿用源几何，永远合法 ----
    {
        recipe::Oq101Requirements requirements = baseline();
        requirements.seamWidth = 0;
        check(recipe::resolveOq101Configuration(requirements, facts())
                  .operator bool(),
              "0 表示沿用源几何，被接受");
    }

    // ---- 表外的值被拒绝 ----
    //
    // 取 1280：它介于 960 与 1920 之间，是个"看起来很合理"的值。取一个荒谬的
    // 数（比如 7）证明不了什么——那种值可能被别的检查拦掉。
    {
        recipe::Oq101Requirements requirements = baseline();
        requirements.seamWidth = 1280;
        bool listedValue = false;
        for (std::size_t width : limits.seamWidths) {
            if (width == 1280U) listedValue = true;
        }
        check(!listedValue, "夹具：1280 确实不在表里");
        check(!recipe::resolveOq101Configuration(requirements, facts()),
              "表外的重叠宽度被拒绝");
    }

    // ---- 后端也是这条限制的一部分 ----
    //
    // 一个**合法**的宽度配上别的后端仍然会被拒绝。不单独验这一条的话，
    // 调用方看到那次拒绝会以为是宽度不对。
    {
        recipe::Oq101Requirements requirements = baseline();
        requirements.seamWidth = limits.seamWidths.front();
        requirements.computeBackend = recipe::Oq101ComputeBackend::metal;
        check(limits.seamWidthBackend != recipe::Oq101ComputeBackend::metal,
              "夹具：Metal 确实不是允许显式重叠宽度的那个后端");
        check(!recipe::resolveOq101Configuration(requirements, facts()),
              "合法宽度配上别的后端仍然被拒绝");
    }

    // ---- 高精度链不接受显式重叠宽度 ----
    {
        check(!limits.seamWidthAllowedWithHighPrecision,
              "声明里写着高精度不接受显式重叠宽度");
        recipe::Oq101Requirements requirements = baseline();
        requirements.seamWidth = limits.seamWidths.front();
        requirements.highPrecision = true;
        requirements.outputWidth = limits.highPrecisionOutputWidths.front();
        requirements.outputHeight = requirements.outputWidth / 2U;
        check(!recipe::resolveOq101Configuration(requirements, facts()),
              "高精度 + 显式重叠宽度被拒绝");
    }

    // ---- 表里的每一个高精度全景宽度都真的能解析 ----
    {
        std::size_t accepted = 0;
        for (std::size_t width : limits.highPrecisionOutputWidths) {
            recipe::Oq101Requirements requirements = baseline();
            requirements.highPrecision = true;
            requirements.outputWidth = width;
            requirements.outputHeight = width / 2U;
            auto resolved =
                recipe::resolveOq101Configuration(requirements, facts());
            check(resolved.operator bool(),
                  "声明的高精度全景宽度 " + std::to_string(width) + " 能解析");
            if (resolved) {
                ++accepted;
                check(resolved.value().configuration.outputWidth == width,
                      "解析保留了请求的全景宽度");
                check(resolved.value().configuration.highPrecision,
                      "解析出来的配置标着高精度");
            }
        }
        check(accepted == limits.highPrecisionOutputWidths.size(),
              "表里每一个都走通了");
    }

    // ---- 表外的高精度全景宽度被拒绝 ----
    //
    // 取 4096：2 的幂、常见的视频宽度，而且它在 3840 与 6000 之间。
    {
        bool listedValue = false;
        for (std::size_t width : limits.highPrecisionOutputWidths) {
            if (width == 4096U) listedValue = true;
        }
        check(!listedValue, "夹具：4096 确实不在表里");
        recipe::Oq101Requirements requirements = baseline();
        requirements.highPrecision = true;
        requirements.outputWidth = 4096;
        requirements.outputHeight = 2048;
        check(!recipe::resolveOq101Configuration(requirements, facts()),
              "表外的高精度全景宽度被拒绝");
    }

    // ---- 普通链不受高精度那张表约束 ----
    //
    // 不验这一条的话，一个把高精度的限制误加到普通链上的改动不会被发现。
    {
        recipe::Oq101Requirements requirements = baseline();
        requirements.outputWidth = 4096;
        requirements.outputHeight = 2048;
        check(recipe::resolveOq101Configuration(requirements, facts())
                  .operator bool(),
              "普通链接受不在高精度表里的全景宽度");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
