// OQ101 stage 图的契约。
//
// 这里不对照旧实现——旧实现里没有 stage 图这个概念，整条流水线是写死的。
// 钉的是**新契约本身**：配方声明能力与输出，不声明 provider；尺寸全部来自
// 已解析的配置，不在这里二次推导。

#include <cstdio>
#include <string>

#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

recipe::Oq101Configuration resolve(std::size_t inputWidth,
                                   std::size_t inputHeight) {
    recipe::Oq101Requirements requirements;
    requirements.inputWidth = inputWidth;
    requirements.inputHeight = inputHeight;
    requirements.resourceRoot = "/tmp/resources";
    recipe::Oq101MetadataFacts facts;
    facts.productSchema = "oq101";
    facts.productName = "Osmo 360";
    facts.sensorWidth = inputWidth;
    facts.sensorHeight = inputHeight;
    facts.hasCalibration = true;
    facts.hasImuFrames = true;
    facts.hasEisTiming = true;
    auto resolved = recipe::resolveOq101Configuration(requirements, facts);
    if (!resolved) return {};
    return resolved.value().configuration;
}

}  // namespace

int main() {
    std::printf("OQ101 stage 图的契约\n");

    const recipe::Oq101Configuration configuration = resolve(1920, 1920);
    check(configuration.seamWidth != 0U, "夹具：配置解析成功");

    auto graph = recipe::buildOq101StageGraph(configuration);
    check(graph.operator bool(), "stage 图构造成功");
    if (graph) {
        const auto& stages = graph.value().stages;
        check(stages.size() == 3U, "三个图像 stage");
        if (stages.size() == 3U) {
            check(stages[0].stage == recipe::kOq101PanoRectStage &&
                      stages[1].stage == recipe::kOq101SeamStage &&
                      stages[2].stage == recipe::kOq101CylinderStage,
                  "stage 标识与顺序固定");
            // 前两步在 seam 尺寸上，最后一步才是全景尺寸。
            check(stages[0].output.width == configuration.seamWidth &&
                      stages[0].output.height == configuration.seamHeight,
                  "PanoRect 输出是 seam 尺寸");
            check(stages[1].output.width == configuration.seamWidth &&
                      stages[1].output.height == configuration.seamHeight,
                  "AI seam 输出是 seam 尺寸");
            check(stages[2].output.width == configuration.outputWidth &&
                      stages[2].output.height == configuration.outputHeight,
                  "最终输出是全景尺寸");
            // PanoRect 是双 MRT。声明成一张不会报错，只会让预算少算一半
            // ——8K 时那一张是 225 MiB——并让下游以为只有一眼。
            check(stages[0].outputCount == 2U, "PanoRect 声明两张 MRT");
            check(stages[1].outputCount == 1U && stages[2].outputCount == 1U,
                  "另两步各出一张");
            // 两个 compute stage 带探针：只按能力筛候选会挑到注册了
            // computeProviding 却一个 kernel 都不认的实现。
            check(stages[0].computeProbe.has_value() &&
                      stages[0].computeProbe->kernel == recipe::kPanoRectKernel,
                  "PanoRect 带着自己的 kernel 探针");
            check(stages[2].computeProbe.has_value() &&
                      stages[2].computeProbe->kernel == recipe::kCylinderKernel,
                  "Cylinder 带着自己的 kernel 探针");
            // AI 那一步**故意没有探针**：它声明的粒度比真实模型大，
            // 编一个探针就是编一个没有实现者的形状。见 oq101_graph.cpp 的注释。
            check(!stages[1].computeProbe.has_value() &&
                      !stages[1].inferenceProbe.has_value(),
                  "AI seam 暂无探针（已知的粗粒度，不是遗漏）");
            // 三种能力，不是一种。
            //
            // 推理是**另一种能力**：声明成通用图像处理会让只有 NPU 的设备被
            // 排除、也会让没有推理能力的 GPU 被选中。
            check(stages[1].capability == pano::capabilities::inferenceProviding,
                  "AI 那一步要的是推理能力");
            // 投影与圆柱是**配方的 kernel**，不是固定功能 2D。`ImageProcessing`
            // 的操作集只有 resize/crop/copy/rotate，它的 supports() 注释明写要
            // 把全景投影与任意 warp 如实拒掉——声明成它，诚实的实现会拒绝，
            // 不诚实的实现会拿一个"差不多"的操作顶上。
            check(stages[0].capability == pano::capabilities::computeProviding &&
                      stages[2].capability == pano::capabilities::computeProviding,
                  "投影与圆柱要的是 kernel 派发能力");
            check(!(stages[0].capability == pano::capabilities::imageProcessing) &&
                      !(stages[2].capability ==
                        pano::capabilities::imageProcessing),
                  "它们**不是**固定功能 2D 图像处理");
            // 中间是 8 位、输出是半精度线性光——这两项都必须显式标出。
            check(stages[0].output.sample == pano::SampleType::unorm8 &&
                      stages[0].output.channels == pano::ChannelOrder::bgra,
                  "中间面是 BGRA8");
            check(stages[2].output.sample == pano::SampleType::float16 &&
                      stages[2].output.color.transfer ==
                          pano::ColorSpec::Transfer::linear,
                  "输出面是 RGBA16Float 且标了线性光");
            check(!stages[0].requiresAcceleration &&
                      !stages[1].requiresAcceleration &&
                      !stages[2].requiresAcceleration,
                  "默认不强制加速");
            for (const auto& stage : stages) {
                check(stage.output.valid(), "每个 stage 的输出描述都合法");
            }
        }
    }

    // 严格硬件模式：三步全部标成必须加速。
    {
        auto strict = recipe::buildOq101StageGraph(configuration, true);
        check(strict.operator bool(), "严格模式的 stage 图构造成功");
        if (strict) {
            bool all = true;
            for (const auto& stage : strict.value().stages) {
                if (!stage.requiresAcceleration) all = false;
            }
            check(all, "严格模式下三步都要求加速");
        }
    }

    // 尺寸跟着配置走：换一份配置，图里的尺寸必须跟着变，而不是写死的常量。
    {
        const recipe::Oq101Configuration other = resolve(3840, 3840);
        check(other.seamWidth != configuration.seamWidth,
              "夹具：两份配置的 seam 尺寸不同");
        auto graph3840 = recipe::buildOq101StageGraph(other);
        check(graph3840.operator bool(), "另一份配置也能构造 stage 图");
        if (graph3840 && graph) {
            check(graph3840.value().stages[0].output.width == other.seamWidth &&
                      graph3840.value().stages[2].output.width ==
                          other.outputWidth,
                  "尺寸跟着配置变，不是写死的");
            check(graph3840.value().stages[0].output.width !=
                      graph.value().stages[0].output.width,
                  "两份配置确实给出不同的图");
        }
    }

    // 未解析的配置必须被拒绝，而不是造出一张尺寸为零的图。
    {
        check(!recipe::buildOq101StageGraph(recipe::Oq101Configuration{}),
              "零配置被拒绝");
        recipe::Oq101Configuration partial = configuration;
        partial.seamHeight = 0;
        check(!recipe::buildOq101StageGraph(partial), "seam 高度为零被拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
