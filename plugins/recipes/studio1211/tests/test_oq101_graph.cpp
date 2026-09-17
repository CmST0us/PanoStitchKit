// OQ101 stage 图的契约。
//
// 这里不对照旧实现——旧实现里没有 stage 图这个概念，整条流水线是写死的。
// 钉的是**新契约本身**：配方声明能力与输出，不声明 provider；尺寸全部来自
// 已解析的配置，不在这里二次推导。

#include <cstdio>
#include <string>

#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"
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
    requirements.stitchMode = recipe::Oq101StitchMode::aiFlow;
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
        check(stages.size() == 6U, "六个图像 stage");
        if (stages.size() == 6U) {
            check(stages[0].stage == recipe::kOq101PanoRectStage &&
                      stages[1].stage == recipe::kOq101AiPrepareStage &&
                      stages[2].stage == recipe::kOq101AiMotionStage &&
                      stages[3].stage == recipe::kOq101SeamStage &&
                      stages[4].stage == recipe::kOq101AiComposeStage &&
                      stages[5].stage == recipe::kOq101CylinderStage,
                  "stage 标识与顺序固定");
            check(stages[0].output.width == configuration.seamWidth &&
                      stages[0].output.height == configuration.seamHeight,
                  "PanoRect 输出是 seam 尺寸");
            check(stages[4].output.width == configuration.seamWidth &&
                      stages[4].output.height == configuration.seamHeight,
                  "拼好的 seam 还是 seam 尺寸");
            check(stages[5].output.width == configuration.outputWidth &&
                      stages[5].output.height == configuration.outputHeight,
                  "最终输出是全景尺寸");
            // PanoRect 是双 MRT。声明成一张不会报错，只会让预算少算一半
            // ——8K 时那一张是 225 MiB——并让下游以为只有一眼。
            check(stages[0].outputCount == 2U, "PanoRect 声明两张 MRT");
            check(stages[1].outputCount == 2U && stages[2].outputCount == 2U &&
                      stages[3].outputCount == 2U,
                  "降采样、motion 与推理各出两张（两眼 / 两个方向）");
            check(stages[4].outputCount == 1U && stages[5].outputCount == 1U,
                  "合成与圆柱各出一张");

            // ---- 模型那一步的形状必须是**模型的**，不是 seam 的 ----
            //
            // 这是拆分的全部意义：合成一个 stage 时它声明的是"seam 尺寸 BGRA8
            // 进出"，而模型要的是 960×96 进、480×48 的两张流场出。那个形状没有
            // 任何推理 provider 能满足，所以它当时**没有探针**。
            check(stages[3].capability == pano::capabilities::inferenceProviding,
                  "推理那一步要的是推理能力");
            check(stages[3].inferenceProbe.has_value(), "推理那一步带着探针");
            if (stages[3].inferenceProbe) {
                check(stages[3].inferenceProbe->model == recipe::kAiOverlapModel,
                      "探针点名的是这个模型");
                check(stages[3].inferenceProbe->inputCount == 2U,
                      "两条带进");
                check(stages[3].inferenceProbe->input.width ==
                              recipe::kAiFlowInputWidth &&
                          stages[3].inferenceProbe->input.height ==
                              recipe::kAiFlowInputHeight,
                      "输入张量是模型的固定尺寸，不是 seam 尺寸");
            }
            check(stages[3].output.width == recipe::kAiFlowOutputWidth &&
                      stages[3].output.height == recipe::kAiFlowOutputHeight &&
                      stages[3].output.sample == pano::SampleType::float32 &&
                      stages[3].output.channels == pano::ChannelOrder::rg,
                  "推理的输出是模型网格上的两分量流场");
            // 模型的形状**不随配置变**：它由 .rknn / 权重决定。换一份配置时
            // 这两个尺寸必须纹丝不动，否则就是有人在这里又推导了一遍几何。
            check(stages[1].output.width == recipe::kAiFlowInputWidth &&
                      stages[1].output.height == recipe::kAiFlowInputHeight,
                  "降采样的输出是模型的固定输入尺寸");

            // ---- 其余几步是配方的 kernel ----
            check(stages[1].capability == pano::capabilities::computeProviding &&
                      stages[2].capability ==
                          pano::capabilities::computeProviding &&
                      stages[4].capability ==
                          pano::capabilities::computeProviding,
                  "降采样、motion 与合成要的是 kernel 派发能力");
            check(stages[1].computeProbe.has_value() &&
                      stages[1].computeProbe->kernel == recipe::kAiPrepareKernel,
                  "降采样带着自己的 kernel 探针");
            check(stages[2].computeProbe.has_value() &&
                      stages[2].computeProbe->kernel == recipe::kAiMotionKernel,
                  "motion 带着自己的 kernel 探针");
            check(stages[4].computeProbe.has_value() &&
                      stages[4].computeProbe->kernel == recipe::kAiComposeKernel,
                  "合成带着自己的 kernel 探针");
            // motion 那一步**没有参数字节**：目标尺寸就在输出描述里，再传一遍
            // 就是给同一件事留了两份可以分叉的事实。
            check(stages[2].computeProbe &&
                      stages[2].computeProbe->parameterBytes == 0U,
                  "motion 不收参数字节");
            check(stages[4].computeProbe &&
                      stages[4].computeProbe->imageInputCount == 6U,
                  "合成收六张图：两张 seam、两张 motion、两张流场");
            // motion 图在**产品网格**上，那是由 seam 宽高比推出来的，
            // 与模型网格不是一回事。
            check(stages[2].output.width != recipe::kAiFlowInputWidth ||
                      stages[2].output.height != recipe::kAiFlowInputHeight,
                  "motion 图不是模型输入的尺寸");

            check(stages[0].computeProbe.has_value() &&
                      stages[0].computeProbe->kernel == recipe::kPanoRectKernel,
                  "PanoRect 带着自己的 kernel 探针");
            check(stages[5].computeProbe.has_value() &&
                      stages[5].computeProbe->kernel == recipe::kCylinderKernel,
                  "Cylinder 带着自己的 kernel 探针");
            check(stages[0].capability == pano::capabilities::computeProviding &&
                      stages[5].capability == pano::capabilities::computeProviding,
                  "投影与圆柱要的是 kernel 派发能力");
            check(!(stages[0].capability == pano::capabilities::imageProcessing) &&
                      !(stages[5].capability ==
                        pano::capabilities::imageProcessing),
                  "它们**不是**固定功能 2D 图像处理");
            check(stages[0].output.sample == pano::SampleType::unorm8 &&
                      stages[0].output.channels == pano::ChannelOrder::bgra,
                  "中间面是 BGRA8");
            check(stages[5].output.sample == pano::SampleType::float16 &&
                      stages[5].output.color.transfer ==
                          pano::ColorSpec::Transfer::linear,
                  "输出面是 RGBA16Float 且标了线性光");
            bool anyForced = false;
            for (const auto& stage : stages) {
                if (stage.requiresAcceleration) anyForced = true;
            }
            check(!anyForced, "默认不强制加速");
            for (const auto& stage : stages) {
                check(stage.output.valid(), "每个 stage 的输出描述都合法");
            }
        }
    }

    // 严格硬件模式：每一步都标成必须加速。
    {
        auto strict = recipe::buildOq101StageGraph(configuration, true);
        check(strict.operator bool(), "严格模式的 stage 图构造成功");
        if (strict) {
            bool all = true;
            for (const auto& stage : strict.value().stages) {
                if (!stage.requiresAcceleration) all = false;
            }
            check(all, "严格模式下每一步都要求加速");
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
                      graph3840.value().stages[5].output.width ==
                          other.outputWidth,
                  "尺寸跟着配置变，不是写死的");
            // 模型的尺寸**不跟着配置变**：它由权重决定。两份配置给出同一个。
            check(graph3840.value().stages[1].output.width ==
                      graph.value().stages[1].output.width,
                  "模型输入的尺寸不随配置变");
            check(graph3840.value().stages[0].output.width !=
                      graph.value().stages[0].output.width,
                  "两份配置确实给出不同的图");
        }
    }

    // colorAdjust：最后一步换成带逐列补偿的那个变体。
    //
    // **Metal 那条着色器只有这一个变体**（colorAdjust=0 在 Metal 上没有对应
    // 实现），所以这个开关同时决定这一步能不能落到 GPU 上。默认关，与今天一致。
    {
        auto plain = recipe::buildOq101StageGraph(configuration, false, false);
        auto adjusted = recipe::buildOq101StageGraph(configuration, false, true);
        check(plain.operator bool() && adjusted.operator bool(),
              "两个变体都构造得出来");
        if (plain && adjusted) {
            const auto& plainCylinder = plain.value().stages[5];
            const auto& adjustedCylinder = adjusted.value().stages[5];
            check(plainCylinder.computeProbe &&
                      plainCylinder.computeProbe->kernel ==
                          recipe::kCylinderKernel,
                  "默认用不带补偿的 cylinder");
            check(adjustedCylinder.computeProbe &&
                      adjustedCylinder.computeProbe->kernel ==
                          recipe::kCylinderCpstKernel,
                  "colorAdjust 打开时用 cylinder_cpst");
            // 输入数量必须跟着变：形状是筛候选的依据，只换名字不换数量会让
            // 一个接不了这组输入的实现被选中。
            check(plainCylinder.computeProbe->imageInputCount == 3U &&
                      adjustedCylinder.computeProbe->imageInputCount == 10U,
                  "两个变体的图像输入数量不同（七张补偿表）");
            check(plainCylinder.computeProbe->bufferInputCount ==
                      adjustedCylinder.computeProbe->bufferInputCount,
                  "网格缓冲两个变体都要");
            // 其余几步不该被这个开关碰到。
            check(plain.value().stages.size() ==
                      adjusted.value().stages.size(),
                  "stage 数不变");
            check(plain.value().stages[0].computeProbe->kernel ==
                      adjusted.value().stages[0].computeProbe->kernel,
                  "投影那一步不受影响");
        }
    }

    // ---- 转码那条图：解码在最前、编码在最后 ----
    //
    // **位置是契约。** `PanoramaSession::decodesInput()` / `encodesOutput()` 看的
    // 就是第一步与最后一步的能力；放中间不会报错，只会让会话以为它不该收编码样本。
    {
        recipe::Oq101GraphOptions options;
        options.transcode = true;
        // **这一条只问转码那几步**，所以把全局旋转关掉——它默认为真（它是产品链的
        // 一部分），开着会让"多几步"这个数字同时包含它。全局旋转另有一段。
        options.globalRotation = false;
        auto plain = recipe::buildOq101StageGraph(configuration);
        auto transcode = recipe::buildOq101StageGraph(configuration, options);
        check(plain.hasValue() && transcode.hasValue(), "两张图都造得出");
        if (plain && transcode) {
            // 多**三**步：解码、P010 转换、编码。转换那一步不是可选的——硬件
            // 解码器交出 P010，而这条链的第一个 kernel 只收 RGBA16Float。
            // 多**四**步：解码、P010 解包、P010 打包、编码。两次转换都不是可选的
            // ——硬件解码器交 P010，硬件编码器只收 P010，而这条链中间全是
            // RGBA16Float。
            check(transcode.value().stages.size() ==
                      plain.value().stages.size() + 4U,
                  "转码那条多四步（解码、解包、打包、编码）");
            check(transcode.value().stages[transcode.value().stages.size() - 2U]
                          .stage == recipe::kOq101P010EncodeStage,
                  "倒数第二步是 P010 打包");
            check(transcode.value().stages[transcode.value().stages.size() - 2U]
                          .computeProbe.has_value(),
                  "打包那一步有探针");
            check(transcode.value().stages.back().output.channels ==
                      pano::ChannelOrder::yuv420SemiPlanar &&
                      transcode.value().stages.back().output.bitsPerSample == 10U,
                  "编码吃的是 P010，不是 RGBA16Float");
            check(transcode.value().stages[1].stage ==
                      recipe::kOq101P010DecodeStage,
                  "第二步是 P010 转换");
            check(transcode.value().stages[1].capability ==
                      pano::capabilities::computeProviding,
                  "P010 转换是 computeProviding");
            check(transcode.value().stages[1].outputCount == 2U,
                  "P010 转换一次交两只眼");
            check(transcode.value().stages[1].computeProbe.has_value() &&
                      transcode.value().stages[1].computeProbe->imageInputCount ==
                          2U &&
                      transcode.value().stages[1].computeProbe->bufferInputCount ==
                          0U,
                  "P010 转换的探针：两张图、零个缓冲");
            // **解码那一步交的是 P010**，不是 RGBA16Float。写错会让计划里的描述符
            // 与解码器实际宣告的格式不符。
            check(transcode.value().stages.front().output.channels ==
                      pano::ChannelOrder::yuv420SemiPlanar &&
                      transcode.value().stages.front().output.sample ==
                          pano::SampleType::unorm16,
                  "解码交出的是 P010");
            // **有效位深是 10，不是 16。** `ImageDescriptor` 的注释写着
            // 「unorm16 容器里的 10 bit 样本记 10」，而 `AppleVideoEncoding` 的
            // `isHostP010` 也是 10——写成 16 会让这一步声明的格式与解码器宣告的
            // 格式不相等。
            check(transcode.value().stages.front().output.bitsPerSample == 10U,
                  "P010 的有效位深记 10");
            check(transcode.value().stages.front().output.color.range ==
                      pano::ColorSpec::Range::limited,
                  "P010 是 video range，不是 full");
            check(transcode.value().stages[1].output.sample ==
                      pano::SampleType::float16,
                  "P010 转换交出 RGBA16Float");
            check(transcode.value().stages.front().capability ==
                      pano::capabilities::videoDecoding,
                  "第一步是解码");
            check(transcode.value().stages.back().capability ==
                      pano::capabilities::videoEncoding,
                  "最后一步是编码");
            check(transcode.value().stages.front().stage ==
                      recipe::kOq101DecodeStage &&
                      transcode.value().stages.back().stage ==
                          recipe::kOq101EncodeStage,
                  "两步的 StageID");
            // **编解码 stage 没有探针。** 它们由会话开，输入是字节流而不是观测。
            check(!transcode.value().stages.front().computeProbe.has_value() &&
                      !transcode.value().stages.front().inferenceProbe.has_value() &&
                      !transcode.value().stages.front().imageProbe.has_value(),
                  "解码那一步没有探针");
            check(!transcode.value().stages.back().computeProbe.has_value(),
                  "编码那一步也没有");
            // 解码交出一只眼，不是两只。写成 2 会让预算按两倍算。
            check(transcode.value().stages.front().outputCount == 1U,
                  "解码交出一只眼");
            check(transcode.value().stages.front().output.width ==
                      static_cast<std::uint32_t>(configuration.inputWidth),
                  "解码的输出尺寸是单眼输入");
            check(transcode.value().stages.back().output.width ==
                      static_cast<std::uint32_t>(configuration.outputWidth),
                  "编码吃的是全景尺寸");
            // 中间那六步一字不改——**正向对照**：否则"多四步"可能是把六步换掉了。
            bool sameMiddle = true;
            for (std::size_t index = 0; index < plain.value().stages.size();
                 ++index) {
                // 偏移是 2：解码 + P010 解包。
                if (plain.value().stages[index].stage !=
                        transcode.value().stages[index + 2U].stage ||
                    plain.value().stages[index].capability !=
                        transcode.value().stages[index + 2U].capability) {
                    sameMiddle = false;
                }
            }
            check(sameMiddle, "中间六步与不转码那条完全一样");
        }

        // 转码要单眼尺寸；不转码那条不要。
        recipe::Oq101Configuration noInput = configuration;
        noInput.inputWidth = 0;
        noInput.inputHeight = 0;
        check(recipe::buildOq101StageGraph(noInput).hasValue(),
              "不转码时不要求单眼尺寸");
        check(!recipe::buildOq101StageGraph(noInput, options),
              "转码时缺单眼尺寸被拒绝");

        // 结构体入口与位置参数入口：**位置参数那条刻意保持六步**。
        //
        // `globalRotation` 在结构体里默认为真（它是产品链的一部分），而位置参数那条
        // 旧入口的调用方与用例都按六步写的——给它加一步会静默改掉那些计划。所以两个
        // 入口在这一项上**故意不同**，而"故意的不同"必须被断言。
        recipe::Oq101GraphOptions colorOnly;
        colorOnly.colorAdjust = true;
        colorOnly.globalRotation = false;
        auto viaStruct = recipe::buildOq101StageGraph(configuration, colorOnly);
        auto viaPositional =
            recipe::buildOq101StageGraph(configuration, false, true);
        check(viaStruct.hasValue() && viaPositional.hasValue(),
              "两个入口都造得出");
        if (viaStruct && viaPositional) {
            check(viaStruct.value().stages.size() ==
                      viaPositional.value().stages.size(),
                  "关掉全局旋转之后两个入口的 stage 数相同");
            check(viaStruct.value().stages.back().computeProbe->kernel ==
                      viaPositional.value().stages.back().computeProbe->kernel,
                  "两个入口选了同一个 Cylinder 变体");
        }
        auto positionalDefault = recipe::buildOq101StageGraph(configuration);
        recipe::Oq101GraphOptions structDefault;
        auto structured =
            recipe::buildOq101StageGraph(configuration, structDefault);
        check(positionalDefault.hasValue() && structured.hasValue(),
              "两个默认都造得出");
        if (positionalDefault && structured) {
            check(structured.value().stages.size() ==
                      positionalDefault.value().stages.size() + 1U,
                  "结构体的默认多一步（全局旋转）");
            check(structured.value().stages.back().stage ==
                      recipe::kOq101GlobalRotationStage,
                  "多出来的那一步是全局旋转");
            check(structured.value().stages.back().computeProbe.has_value() &&
                      structured.value()
                              .stages.back()
                              .computeProbe->imageInputCount == 1U,
                  "它的探针是一张图进");
            check(positionalDefault.value().stages.back().stage ==
                      recipe::kOq101CylinderStage,
                  "位置参数那条仍然以 Cylinder 结束");

            // ---- 柱面的画布 ----
            //
            // **带全局旋转时柱面渲在它自己的分辨率上**（3840×2160），由旋转那一步
            // 放大到输出；关掉旋转时没有人再放大，只能直接渲在输出尺寸上。
            //
            // 这一条要断言，因为它曾经**分析上被排除过**："柱面按归一化坐标采样、
            // 旋转按 aspect 修正，所以两者几何等价，差别只有分辨率"。几何是等价的，
            // 采样不是：渲在输出尺寸上的柱面比产品那条多一倍采样、少一次双线性
            // 放大，成片因此更清晰——真素材上十帧一律 `mse_y ≈ 300`（37 dB），
            // 改回产品那个分辨率之后第 0 帧 13.8（50.1 dB）。
            const pano::StageRequirement& rotatedCylinder =
                structured.value().stages[structured.value().stages.size() - 2U];
            check(rotatedCylinder.stage == recipe::kOq101CylinderStage,
                  "带旋转那条的倒数第二步是 Cylinder");
            check(rotatedCylinder.output.width == configuration.cylinderWidth &&
                      rotatedCylinder.output.height ==
                          configuration.cylinderHeight,
                  "带旋转时柱面渲在柱面自己的分辨率上");
            // 非空性守卫：柱面的分辨率与输出的分辨率必须**真的不同**，否则上面
            // 那一条与"渲在输出尺寸上"无法区分。
            check(configuration.cylinderWidth != configuration.outputWidth ||
                      configuration.cylinderHeight != configuration.outputHeight,
                  "夹具里柱面分辨率与输出分辨率不同（否则上一条是平凡的）");
            check(positionalDefault.value().stages.back().output.width ==
                          configuration.outputWidth &&
                      positionalDefault.value().stages.back().output.height ==
                          configuration.outputHeight,
                  "关掉旋转时柱面直接渲在输出尺寸上");
            check(structured.value().stages.back().output.width ==
                          configuration.outputWidth &&
                      structured.value().stages.back().output.height ==
                          configuration.outputHeight,
                  "旋转那一步交出的是全景尺寸");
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
