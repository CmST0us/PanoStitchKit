#include <cstdio>
#include <string>

#include "pano/assembly/traditional.hpp"
#include "pano/recipes/traditional/compute.hpp"

namespace {

using namespace pano;
namespace oq = pano::recipes::studio1211;

int failures = 0;

void check(bool value, const std::string& message) {
    if (value) return;
    std::printf("  [FAIL] %s\n", message.c_str());
    ++failures;
}

}  // namespace

int main() {
    std::printf("普通 PISFlowAB 产品图\n");

    oq::Oq101Configuration configuration;
    configuration.inputWidth = 3840;
    configuration.inputHeight = 3840;
    configuration.outputWidth = 7680;
    configuration.outputHeight = 3840;
    configuration.cylinderWidth = 3840;
    configuration.cylinderHeight = 2160;
    configuration.meshWidth = 240;
    configuration.meshHeight = 120;
    configuration.seamWidth = 7680;
    configuration.seamHeight = 292;
    configuration.seamFirstRow = 1774;
    configuration.flowWidth = 789;
    configuration.flowHeight = 30;
    configuration.traditionalFlow = true;

    oq::Oq101GraphOptions options;
    options.globalRotation = false;
    options.colorAdjust = true;  // 组合链必须改走传统内部补偿。
    auto graph = pano::assembly::buildTraditionalChainGraph(configuration, options);
    check(graph.hasValue(), "传统产品图能构建");
    if (!graph) return 1;

    bool sawFlow = false;
    bool sawInference = false;
    bool cylinderDependsOnFlow = false;
    for (const StageRequirement& stage : graph.value().stages) {
        sawInference = sawInference ||
            stage.capability == capabilities::inferenceProviding;
        if (stage.stage == pano::assembly::kTraditionalFlowStage) {
            sawFlow = stage.capability == capabilities::computeProviding &&
                stage.computeProbe.has_value() &&
                stage.computeProbe->kernel ==
                    pano::recipes::traditional::kFlowSeamKernel;
        }
        if (stage.stage == oq::kOq101CylinderStage) {
            cylinderDependsOnFlow = stage.dependsOn.size() == 1U &&
                stage.dependsOn[0] == pano::assembly::kTraditionalFlowStage;
            check(stage.computeProbe.has_value() &&
                      stage.computeProbe->kernel == oq::kCylinderKernel,
                  "传统链 Cylinder 不要 AI CPST 表");
        }
    }
    check(sawFlow, "图里有纯计算 PISFlowAB stage");
    check(!sawInference, "图里没有 inference stage");
    check(cylinderDependsOnFlow, "Cylinder 依赖 PISFlowAB 输出");

    configuration.traditionalFlow = false;
    check(!pano::assembly::buildTraditionalChainGraph(configuration, options),
          "AI 几何不能被当成传统链");

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部通过\n");
    return 0;
}
