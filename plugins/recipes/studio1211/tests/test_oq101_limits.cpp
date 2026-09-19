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

#include <algorithm>
#include <memory>

#include "pano/platform/catalog.hpp"
#include "pano/platforms/host/resource_access.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/runtime/plan_compiler.hpp"
#include "pano/testing/fake_providers.hpp"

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
    // 这个旧用例的大部分是 AI wide seam 限制；普通默认另行专测。
    value.stitchMode = recipe::Oq101StitchMode::aiFlow;
    return value;
}

}  // namespace

int main() {
    std::printf("OQ101 声明出来的几何限制\n");

    const recipe::Oq101Limits limits = recipe::oq101Limits();
    {
        auto r = baseline();
        r.stitchMode = recipe::Oq101StitchMode::traditionalFlow;
        r.fisheyeSize = 1080;
        r.outputWidth = 2160;
        r.outputHeight = 1080;
        auto scaled = recipe::resolveOq101Configuration(r, facts());
        check(scaled.hasValue(), "1080 fisheye processing geometry resolves");
        if (scaled) {
            check(scaled.value().configuration.inputWidth == 1920,
                  "resize preserves original decode/calibration dimensions");
            check(scaled.value().configuration.seamWidth == 2160,
                  "resize reduces the actual seam raster");
        }
        for (auto size : {1U, 255U, 1921U, 8193U}) {
            auto invalid = r;
            invalid.fisheyeSize = size;
            check(!recipe::resolveOq101Configuration(invalid, facts()), "reject invalid resize size");
        }
        auto invalid = r;
        invalid.seamWidth = 1920;
        check(!recipe::resolveOq101Configuration(invalid, facts()), "reject two seam size controls");
        invalid = r;
        invalid.computeBackend = recipe::Oq101ComputeBackend::cpu;
        check(!recipe::resolveOq101Configuration(invalid, facts()), "reject resize without GLES");
        invalid = r;
        invalid.stitchMode = recipe::Oq101StitchMode::aiFlow;
        check(!recipe::resolveOq101Configuration(invalid, facts()), "reject AI resize path");
        auto mismatched = facts();
        mismatched.sensorWidth = 1080;
        check(!recipe::resolveOq101Configuration(r, mismatched), "resize cannot hide source metadata mismatch");
    }
    // 非空性守卫：空表会让下面每一条"表外的值被拒绝"都通过。
    check(!limits.seamWidths.empty(), "重叠宽度表非空");
    check(!limits.highPrecisionOutputWidths.empty(), "高精度全景宽度表非空");

    // ---- DJI UI 普通模式使用传统 seam 几何 ----
    {
        recipe::Oq101Requirements requirements = baseline();
        requirements.stitchMode = recipe::Oq101StitchMode::traditionalFlow;
        auto resolved =
            recipe::resolveOq101Configuration(requirements, facts());
        check(resolved.hasValue(), "传统 PISFlowAB 几何能解析");
        if (resolved) {
            check(resolved.value().configuration.seamWidth == 3840U,
                  "传统 seam 宽度跟随单眼宽度");
            check(resolved.value().configuration.seamHeight == 146U,
                  "传统 seam 用 0.038 重叠比，不用 AI wide 高度");
            check(resolved.value().configuration.flowHeight == 30U,
                  "OQ101 PISFlowAB 最细光流网格高度是 30");
        }

        requirements.stitchMode = recipe::Oq101StitchMode::highPrecision;
        check(recipe::resolveOq101Configuration(requirements, facts()).hasValue(),
              "单一模式枚举可显式切换到高精度");
    }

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
        requirements.stitchMode = recipe::Oq101StitchMode::highPrecision;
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
            requirements.stitchMode = recipe::Oq101StitchMode::highPrecision;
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
        requirements.stitchMode = recipe::Oq101StitchMode::highPrecision;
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

    // ---- 声明的预算上限对得上实测的最坏情况 ----
    //
    // `deviceMemoryBudgetBytes` 是个**数字**，而数字最容易与它的来源分叉：改了几何
    // 或加了一张中间面之后，声明的上限还在那儿，只是不再有 3.4 倍余量了。这一段
    // 把链真的编一遍，量出 `reservedBytes()`，再核对两件事：
    //
    //   1. 最坏情况确实在上限之内（否则产品配置直接编不出计划）；
    //   2. 余量确实还够（否则上限该重新定，而不是等某天恰好超了）。
    {
        constexpr pano::BackendDeviceID kHostDevice{20};
        pano::DeviceCatalog catalog;
        pano::DeviceDescriptor host;
        host.physical = pano::PhysicalDeviceID{1};
        host.backend = kHostDevice;
        host.name = "Host CPU";
        host.domains = {pano::domains::host};
        check(catalog.add(host).hasValue(), "登记主机设备");

        auto pool = pano::platforms::host::HostResourcePool::create();
        auto access = std::make_shared<pano::platforms::host::HostResourceAccess>(pool);
        pano::ProviderRegistry registry;
        check(registry
                  .add<pano::ComputeProviding>(
                      "host.studio1211", kHostDevice,
                      std::make_shared<recipe::Studio1211HostCompute>(access,
                                                              pano::domains::host))
                  .hasValue(),
              "注册 host kernel");
        check(registry
                  .addPerSession<pano::ComputeProviding>(
                      "host.studio1211.ai", kHostDevice,
                      [access] {
                          return std::make_shared<recipe::Studio1211AiCompute>(
                              access, pano::domains::host);
                      })
                  .hasValue(),
              "注册 AI kernel");
        check(registry
                  .add<pano::InferenceProviding>(
                      "host.studio1211.model", kHostDevice,
                      std::make_shared<recipe::Studio1211HostInference>(access,
                                                                pano::domains::host))
                  .hasValue(),
              "注册模型");
        const pano::CapabilityGraph capabilityGraph{catalog, registry};
        pano::testing::FakeInterop interop;
        pano::PlanCompiler compiler{catalog, capabilityGraph, interop};

        const std::uint64_t ceiling = recipe::oq101Limits().deviceMemoryBudgetBytes;
        std::uint64_t worst = 0;
        // 三个高精度全景宽度就是产品实际会出的那三种；普通链也用它们量。
        for (std::size_t width : recipe::oq101Limits().highPrecisionOutputWidths) {
            recipe::Oq101Requirements requested;
            requested.inputWidth = 3840U;
            requested.inputHeight = 3840U;
            requested.outputWidth = width;
            requested.outputHeight = width / 2U;
            requested.resourceRoot = "/tmp";
            requested.stitchMode = recipe::Oq101StitchMode::aiFlow;
            recipe::Oq101MetadataFacts facts;
            facts.productSchema = "oq101";
            facts.productName = "Osmo 360";
            facts.sensorWidth = 3840U;
            facts.sensorHeight = 3840U;
            facts.hasCalibration = true;
            facts.hasImuFrames = true;
            facts.hasEisTiming = true;
            auto resolved = recipe::resolveOq101Configuration(requested, facts);
            check(resolved.hasValue(), "产品几何解析成功");
            if (!resolved) continue;
            for (bool colorAdjust : {false, true}) {
                auto graph = recipe::buildOq101StageGraph(resolved.value().configuration,
                                                  false, colorAdjust);
                check(graph.hasValue(), "stage 图构造成功");
                if (!graph) continue;
                pano::ExecutionPolicy policy;
                // **把上限当策略交进去**，而不是只在事后比一下：编译器会按它拒绝，
                // 所以这一条同时验了"产品配置真的能在这个上限下编出计划"。
                policy.memoryBudgetBytes = ceiling;
                auto plan = compiler.compile(graph.value(), policy);
                check(plan.hasValue(), "在声明的上限下编得出计划");
                if (!plan) {
                    std::printf("  [调试] %s\n",
                                compiler.lastFailure().summary.c_str());
                    continue;
                }
                worst = std::max(worst, plan.value().reservedBytes());
            }
        }
        std::printf("  实测最坏预算：%.1f MiB，声明上限 %.0f MiB\n",
                    worst / 1048576.0, ceiling / 1048576.0);
        check(worst != 0U, "量到了非零的预算（非空性守卫）");
        check(worst <= ceiling, "最坏情况在声明的上限之内");
        // 余量至少 2 倍。低于这条说明上限该重新定，而不是等某天恰好超了。
        check(worst * 2U <= ceiling, "余量至少两倍");
        // 上界也要钉：上限比最坏情况大 10 倍以上就不再拦得住失控的计划。
        check(worst * 10U >= ceiling, "上限没有大到失去意义");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
