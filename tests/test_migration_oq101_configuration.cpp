// 迁移等价性对照：OQ101 Main10 的几何解析。
//
// 这一层不碰像素，只把选项与素材事实解成一组固定尺寸，或者拒绝。价值几乎全在
// **拒绝**上：解出来的尺寸互相咬合（seam 要能整除出光流宽度、高度不能超过半幅、
// 高精度只支持三种全景宽），任何一条不成立都必须当场失败——否则那些尺寸会一路
// 传到 GPU 的 dispatch 参数里，表现为画面错位而不是错误码。
//
// 所以对照扫的是**配置空间**：输入/输出尺寸 × 后端 × 高精度 × 重叠宽度 ×
// 推理后端，逐一比较接受/拒绝。
//
// ## oracle 与它的边界，说在前面
//
// 旧实现的 `resolveInitialization` 在匿名命名空间里，测试够不到。这里用公开的
// `DjiOq101Main10Stitcher::initialize()` 当 oracle——它**先**解析配置、**后**加载
// 资源，所以给一个不存在的资源根时：
//
//   * 配置被拒 → 直接返回配置的错误；
//   * 配置通过 → 继续往下走，在资源那步失败，消息带「解析 DJI 算法资源失败」前缀。
//
// 这条判别只能比**接受/拒绝**，比不了解析出来的十四个尺寸——要走到
// `configuration()` 得先备齐完整的 IMU 与时序元数据，那是另一份夹具的工作量。
//
// 派生尺寸因此用**咬合性质**钉：它们底下的 `calculateSeamGeometry()` 已经有
// 38880 组的逐位对照，剩下的只是几条把它们粘起来的算术，这里逐条断言那几条
// 关系成立。**这是一个已知的、写明的缺口**，不是"测过了"。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "panostitchkit/video_metadata.hpp"

#include "pano/recipes/studio1211/oq101_configuration.hpp"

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

// 见文件头：资源根不存在时，「配置通过」表现为在资源那步失败。
bool legacyAccepts(const panostitchkit::DjiVideoMetadata& metadata,
                   panostitchkit::DjiOq101Main10StitcherOptions options) {
    options.resource_root =
        options.resource_root.empty() ? std::string{} : "/nonexistent/psk-oracle";
    panostitchkit::DjiOq101Main10Stitcher stitcher;
    const panostitchkit::Status status = stitcher.initialize(metadata, options);
    if (status.ok()) return true;
    return status.message.rfind("解析 DJI 算法资源失败", 0) == 0;
}

}  // namespace

int main() {
    std::printf("OQ101 几何解析的迁移对照\n");

    // 旧实现只接受 DjiVideoMetadata 整份；这里造一份满足前置条件的最小元数据，
    // 新实现只收从里面取出来的事实。
    const auto makeMetadata = [](const char* schema, const char* name,
                                 std::size_t sensorWidth,
                                 std::size_t sensorHeight,
                                 bool complete) {
        panostitchkit::DjiVideoMetadata metadata;
        metadata.product_schema = schema;
        metadata.product_name = name;
        metadata.sensor_width = static_cast<std::uint32_t>(sensorWidth);
        metadata.sensor_height = static_cast<std::uint32_t>(sensorHeight);
        if (complete) {
            metadata.calibration = panostitchkit::PanoramaCalibration{};
            metadata.imu_frames.push_back(panostitchkit::VideoImuFrame{});
            metadata.readout_time = 1000;
            metadata.imu_sampling_rate = 1000;
            metadata.sensor_frame_rate = 30.0F;
            metadata.eis_itd_value = 1;
            metadata.lro_value = 1;
            metadata.sensor_direction = 1;
        }
        return metadata;
    };
    const auto makeFacts = [](const char* schema, const char* name,
                              std::size_t sensorWidth, std::size_t sensorHeight,
                              bool complete) {
        recipe::Oq101MetadataFacts facts;
        facts.productSchema = schema;
        facts.productName = name;
        facts.sensorWidth = sensorWidth;
        facts.sensorHeight = sensorHeight;
        facts.hasCalibration = complete;
        facts.hasImuFrames = complete;
        facts.hasEisTiming = complete;
        return facts;
    };

    struct Product {
        const char* schema;
        const char* name;
        bool complete;
    };
    const Product products[] = {
        {"oq101", "Osmo 360", true},
        {"oq102", "Osmo 360 II", true},
        {"oq101", "Osmo 360 II", true},   // schema 与名字不成对
        {"oq103", "Osmo 360", true},      // 未知 schema
        {"oq101", "Osmo 360", false},     // 字段不全
    };
    struct Size {
        std::size_t inputWidth;
        std::size_t inputHeight;
        std::size_t outputWidth;
        std::size_t outputHeight;
    };
    const Size sizes[] = {
        {1920, 1920, 0, 0},
        {1920, 1920, 3840, 1920},
        {1920, 1920, 3840, 0},    // 只给宽
        // **只给高的那一半也要有。** 只有 {宽, 0} 的话，后面的 2:1 检查会把它
        // 兜住（3840 != 0*2），于是"只给一项就拒绝"这条怎么改都测不出来；
        // {0, 高} 才会走进补默认值的分支，补完恰好是 2:1，从而被错误地接受。
        {1920, 1920, 0, 1920},
        {1920, 1920, 3000, 1920}, // 不是 2:1
        {3000, 3000, 0, 0},
        {3840, 3840, 0, 0},
        // **要有一组默认输出宽度不在高精度白名单里的。** 上面几组的默认输出
        // 都是 3840/6000/7680，高精度的宽度限制因此形同虚设。2000 的眼默认出
        // 4000 宽，正好不在白名单里。
        {2000, 2000, 0, 0},
        {0, 1920, 0, 0},          // 输入为零
        {1920, 1920, 6000, 3000},
        {1920, 1920, 7680, 3840},
    };
    struct Backend {
        recipe::Oq101ComputeBackend compute;
        panostitchkit::DjiOq101Main10ComputeBackend legacy;
    };
    const Backend backends[] = {
        {recipe::Oq101ComputeBackend::metal,
         panostitchkit::DjiOq101Main10ComputeBackend::metal},
        {recipe::Oq101ComputeBackend::cpu,
         panostitchkit::DjiOq101Main10ComputeBackend::cpu},
        {recipe::Oq101ComputeBackend::openglEs,
         panostitchkit::DjiOq101Main10ComputeBackend::opengl_es},
    };
    const std::size_t seamWidths[] = {0, 960, 1920, 3840, 7680, 1280};

    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::set<std::size_t> distinctSeamWidths;
    std::set<std::size_t> distinctFlowWidths;
    for (const Product& product : products) {
        for (const Size& size : sizes) {
            for (const Backend& backend : backends) {
                for (bool highPrecision : {false, true}) {
                    for (std::size_t seamWidth : seamWidths) {
                        panostitchkit::DjiOq101Main10StitcherOptions legacyOptions;
                        legacyOptions.input_width = size.inputWidth;
                        legacyOptions.input_height = size.inputHeight;
                        legacyOptions.output_width = size.outputWidth;
                        legacyOptions.output_height = size.outputHeight;
                        legacyOptions.high_precision = highPrecision;
                        legacyOptions.compute_backend = backend.legacy;
                        legacyOptions.resource_root = "/tmp/resources";
                        legacyOptions.ordinary_seam_width = seamWidth;

                        recipe::Oq101Requirements requirements;
                        requirements.inputWidth = size.inputWidth;
                        requirements.inputHeight = size.inputHeight;
                        requirements.outputWidth = size.outputWidth;
                        requirements.outputHeight = size.outputHeight;
                        requirements.highPrecision = highPrecision;
                        requirements.computeBackend = backend.compute;
                        requirements.resourceRoot = "/tmp/resources";
                        requirements.seamWidth = seamWidth;

                        const auto metadata =
                            makeMetadata(product.schema, product.name,
                                         size.inputWidth, size.inputHeight,
                                         product.complete);
                        const auto facts =
                            makeFacts(product.schema, product.name,
                                      size.inputWidth, size.inputHeight,
                                      product.complete);

                        const bool want = legacyAccepts(metadata, legacyOptions);
                        auto got = recipe::resolveOq101Configuration(requirements,
                                                                     facts);
                        const std::string label =
                            std::string(product.schema) + " " +
                            std::to_string(size.inputWidth) + "x" +
                            std::to_string(size.inputHeight) + "→" +
                            std::to_string(size.outputWidth) + " hp=" +
                            std::to_string(highPrecision) + " seam=" +
                            std::to_string(seamWidth);
                        if (want != static_cast<bool>(got)) {
                            check(false, label + "：接受/拒绝不一致");
                            continue;
                        }
                        if (!want) {
                            ++rejected;
                            continue;
                        }
                        ++accepted;
                        const auto& b = got.value().configuration;
                        // 咬合性质，见文件头：底下的 seam 几何已有逐位对照，
                        // 这里钉的是把它们粘起来的那几条算术。
                        check(b.cylinderWidth == 3840U && b.cylinderHeight == 2160U,
                              label + "：中间圆柱是固定的 3840x2160");
                        check(b.meshWidth == 240U && b.meshHeight == 120U,
                              label + "：网格是固定的 240x120");
                        check(b.outputWidth == b.outputHeight * 2U,
                              label + "：输出严格 2:1");
                        // **seam 跟着单眼输入宽，不跟着输出视口。** 这是头文件里
                        // 写明的契约，也是最容易写错的一条：8K 的眼可以出 4K 全景，
                        // 两者按谁缩放会在某些分辨率上恰好对得上。
                        if (seamWidth == 0U) {
                            check(b.seamWidth == b.inputWidth * 2U,
                                  label + "：未指定重叠宽度时 seam 宽是单眼输入宽的两倍");
                        } else {
                            check(b.seamWidth == seamWidth,
                                  label + "：指定了重叠宽度时 seam 宽等于它");
                        }
                        check(b.seamHeight != 0U &&
                                  b.seamHeight <= b.seamWidth / 2U,
                              label + "：seam 高度非零且不超过半幅");
                        check(b.seamFirstRow * 2U + b.seamHeight ==
                                  b.seamWidth / 2U,
                              label + "：seam 带在半幅里居中");
                        if (!b.highPrecision) {
                            check(b.flowHeight == 48U,
                                  label + "：普通链的光流高度固定 48");
                            check(b.flowWidth * b.seamHeight ==
                                      b.seamWidth * 48U,
                                  label + "：光流宽度由 seam 几何整除得到");
                        } else {
                            check(b.flowWidth == 768U && b.flowHeight == 96U,
                                  label + "：高精度链的光流几何是另一组固定值");
                        }
                        distinctSeamWidths.insert(b.seamWidth);
                        distinctFlowWidths.insert(b.flowWidth);
                    }
                }
            }
        }
    }
    std::printf("    接受 %zu 组、拒绝 %zu 组\n", accepted, rejected);
    // 非空性：两边同时拒绝也算"一致"，所以必须证明真的有解出来的组合，
    // 而且解出来的 seam 与光流宽度不是常数。
    check(accepted >= 30U, "有足够多的组合解出了配置");
    check(rejected >= 100U, "拒绝路径覆盖得足够广");
    check(distinctSeamWidths.size() >= 3U, "解出过至少三种 seam 宽度");
    check(distinctFlowWidths.size() >= 2U, "解出过至少两种光流宽度");

    // 推理后端的四条约束单独扫一遍：它们与上面的尺寸无关。
    {
        struct Inference {
            recipe::Oq101InferenceBackend backend;
            panostitchkit::DjiAiInferenceBackend legacy;
        };
        const Inference inferences[] = {
            {recipe::Oq101InferenceBackend::platformDefault,
             panostitchkit::DjiAiInferenceBackend::platform_default},
            {recipe::Oq101InferenceBackend::openglEs,
             panostitchkit::DjiAiInferenceBackend::opengl_es},
            {recipe::Oq101InferenceBackend::mnnCpu,
             panostitchkit::DjiAiInferenceBackend::mnn_cpu},
            {recipe::Oq101InferenceBackend::mnnVulkan,
             panostitchkit::DjiAiInferenceBackend::mnn_vulkan},
            {recipe::Oq101InferenceBackend::rknnFp16,
             panostitchkit::DjiAiInferenceBackend::rknn_fp16},
            {recipe::Oq101InferenceBackend::rknnInt8,
             panostitchkit::DjiAiInferenceBackend::rknn_int8},
        };
        std::size_t inferenceAccepted = 0;
        for (const Inference& inference : inferences) {
            for (bool withModel : {false, true}) {
                for (bool highPrecision : {false, true}) {
                    panostitchkit::DjiOq101Main10StitcherOptions legacyOptions;
                    legacyOptions.input_width = 1920;
                    legacyOptions.input_height = 1920;
                    legacyOptions.high_precision = highPrecision;
                    legacyOptions.compute_backend =
                        panostitchkit::DjiOq101Main10ComputeBackend::opengl_es;
                    legacyOptions.resource_root = "/tmp/resources";
                    legacyOptions.ordinary_inference_backend = inference.legacy;
                    recipe::Oq101Requirements requirements;
                    requirements.inputWidth = 1920;
                    requirements.inputHeight = 1920;
                    requirements.highPrecision = highPrecision;
                    requirements.computeBackend =
                        recipe::Oq101ComputeBackend::openglEs;
                    requirements.resourceRoot = "/tmp/resources";
                    requirements.inferenceBackend = inference.backend;
                    if (withModel) {
                        legacyOptions.ordinary_mnn_model = "/tmp/model.mnn";
                        legacyOptions.ordinary_rknn_model = "/tmp/model.rknn";
                        requirements.mnnModel = "/tmp/model.mnn";
                        requirements.rknnModel = "/tmp/model.rknn";
                    }
                    if (highPrecision) {
                        legacyOptions.output_width = 3840;
                        legacyOptions.output_height = 1920;
                        requirements.outputWidth = 3840;
                        requirements.outputHeight = 1920;
                    }
                    const auto metadata =
                        makeMetadata("oq101", "Osmo 360", 1920, 1920, true);
                    const auto facts =
                        makeFacts("oq101", "Osmo 360", 1920, 1920, true);
                    const bool want = legacyAccepts(metadata, legacyOptions);
                    auto got =
                        recipe::resolveOq101Configuration(requirements, facts);
                    check(want == static_cast<bool>(got),
                          "推理后端约束：接受/拒绝一致");
                    if (got) ++inferenceAccepted;
                }
            }
        }
        check(inferenceAccepted >= 4U, "推理后端扫描里有走通的组合");
    }

    // 资源根不能为空。
    {
        panostitchkit::DjiOq101Main10StitcherOptions legacyOptions;
        legacyOptions.input_width = 1920;
        legacyOptions.input_height = 1920;
        recipe::Oq101Requirements requirements;
        requirements.inputWidth = 1920;
        requirements.inputHeight = 1920;
        const auto metadata = makeMetadata("oq101", "Osmo 360", 1920, 1920, true);
        const auto facts = makeFacts("oq101", "Osmo 360", 1920, 1920, true);
        // 资源根为空时旧实现在配置阶段就拒，所以这条不依赖上面的前缀判别。
        const bool want = legacyAccepts(metadata, legacyOptions);
        auto got = recipe::resolveOq101Configuration(requirements, facts);
        check(want == static_cast<bool>(got), "空资源根：接受/拒绝一致");
        check(!got, "空资源根被拒绝");
    }

    if (failures == 0) {
        std::printf("\n全部一致\n");
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
