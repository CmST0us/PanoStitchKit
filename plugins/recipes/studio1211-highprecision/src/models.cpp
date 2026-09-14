#include "pano/recipes/highprecision/models.hpp"
#include <array>
#include "flow_resample.hpp"
#include <cmath>
#include <utility>
#include "pano/cameras/dji/model_resource.hpp"
namespace pano::recipes::highprecision {
namespace {
using platforms::apple::CoreMlModel;
using platforms::apple::CoreMlModelRequest;
using platforms::apple::CoreMlResource;
using platforms::apple::CoreMlResourceDecoder;
using platforms::apple::CoreMlTensor;

// 归一化后的字节值上界。
//
// **不是 1.0。** 原生实现算的是 `byte * (2/255) - 1`，而 255 在 float 上算出来
// 略微越过 1——那个越界是原生行为的一部分，收紧到 1.0 会把合法输入判成非法。
const float kNormalizedCeiling = std::fma(255.0F, static_cast<float>(2.0 / 255.0), -1.0F);

bool withinNormalizedRange(const std::vector<float>& values) {
    for (float value : values) {
        if (!(value >= -1.0F && value <= kNormalizedCeiling)) return false;
    }
    return true;
}

CoreMlResourceDecoder decoder() {
    return [](std::span<const std::uint8_t> bytes) {
        return cameras::dji::decodeDInferResource(bytes);
    };
}

// NNBackbone 的资源清单。
const std::vector<CoreMlResource>& backboneResources() {
    static const std::vector<CoreMlResource> value = {
        {"analytics/coremldata.bin",
         "a1cf0456ac0d8f8080467b2c7f947a024e596caeb2705a02b04d23c5bddb10e5"},
        {"coremldata.bin",
         "3f4fe06baceaa4fc9d70aaf017378a6680f39e8e93271aca1d5712942f9f1438"},
        {"metadata.json",
         "5aba85944ebbb6b5571e72d1c7fc9bf867e496f704dfd424f402c4d6058bdb01"},
        {"model.mil",
         "33692b60c9c4e3d14d28ac0b4939dc2774f8f4fd1cf7d08e1b785c61460b6f2a"},
        {"weights/weight.bin",
         "f6909f645fe9516cdc4d6af7bb62535d0680efa86284ab84daf2b35263e896b3"},
    };
    return value;
}

// NNFlow 的资源清单。
const std::vector<CoreMlResource>& flowResources() {
    static const std::vector<CoreMlResource> value = {
        {"analytics/coremldata.bin",
         "5f5c081b43cc8a6f5c2997e38e6af32969c4bcebd44c73cee884f8ec82808889"},
        {"coremldata.bin",
         "37b392d73698984d3e889cd7cabfd39dbc18685666c578389832aceb11ec86de"},
        {"metadata.json",
         "4f9e49811d8a76ffec86ef912844254a45d63027a5bf5aa5e29b841f9eb8a0a5"},
        {"model.mil",
         "9b0a3f05a28198502c042f615a0160455e2bb5271cbc2025affe51a5f4bac909"},
        {"weights/weight.bin",
         "2e56f00ea1d3ccdf6266552941f2961e7e1d002fd5f964e8ff5fa39e415fbbd6"},
    };
    return value;
}

// PostProcesser 的三套包、各两个阶段。第一个下标是几何，第二个是阶段
// （0 = WithoutBlending / warp，1 = OnlyBlending / blend）。
const std::vector<CoreMlResource>& postResources(std::size_t geometry,
                                                 unsigned stage) {
    static const std::vector<std::vector<CoreMlResource>> value = {
        // 384x3840 WithoutBlending
        {
            {"analytics/coremldata.bin",
             "1e8adbd198e17facb5fd48276f03f95c4c82b2881db2ba68c02d15082cc0a491"},
            {"coremldata.bin",
             "dec34be50c06d28ab5b0e7346fe6c3c9a92d3e39b893138ceec8b2d98e4cf83c"},
            {"metadata.json",
             "0d25a8350181cfa0e815e61941073dff9d1c392dcf19885a5a8c2d0f84a4992d"},
            {"model.mil",
             "dfad8a8bb37274c4fa4ce52b677a7ed217c57afc2bdb22ec1867513f1cc6cd8c"},
            {"weights/weight.bin",
             "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa"},
        },
        // 384x3840 OnlyBlending
        {
            {"analytics/coremldata.bin",
             "0d89f7144fb9a801d63146db6d60f9dbe6257149a7abb948a3899eb0023b2e7a"},
            {"coremldata.bin",
             "836d013d103c07acdb6ffa035ca56496500318c4b395cd354904a0335f734e1c"},
            {"metadata.json",
             "1721cf1e232a97f82ee68bd52c1ba716d812bdf7ef05b8d609fc4a3cd464156b"},
            {"model.mil",
             "f4fa92d69abbbb41df3b60470cd590f160fc150f7eaeab49c01d910ea64d37ec"},
            {"weights/weight.bin",
             "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5"},
        },
        // 600x6000 WithoutBlending
        {
            {"analytics/coremldata.bin",
             "c7bb625bc145158193cc84cbc53230a420e68c5f2f853df0c6f0a3e3d0dc1af1"},
            {"coremldata.bin",
             "8a7aeafe98e0e754d5b22bdcd0b75f19f14b391e60b4922a8396999c4eb03b21"},
            {"metadata.json",
             "a59286e247c8b3a71048de45d8d4485a0d182af7cdbc43d53d67be76e487effd"},
            {"model.mil",
             "0e93597eca4abb4070353497fa2d63c1214d0297c89fef4c8dbaff4619440e12"},
            {"weights/weight.bin",
             "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa"},
        },
        // 600x6000 OnlyBlending
        {
            {"analytics/coremldata.bin",
             "980d165d6a939b3c3db7572786c37440de17ffe1d1599c6a4b61adf7b4816942"},
            {"coremldata.bin",
             "fa7a2d3fa68ee54fabb769453fec97f7109f331b58ea296c32e136082e7e0655"},
            {"metadata.json",
             "0f3d695ffd335b9a57d3086e8c35666f99415013bd5a37bb077ed50cba503ecf"},
            {"model.mil",
             "172a0a9caa620f7e8efa0b907ddc305ce9e726de4cb171d2c356f7ea3a31abdb"},
            {"weights/weight.bin",
             "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5"},
        },
        // 768x7680 WithoutBlending
        {
            {"analytics/coremldata.bin",
             "24ea2fc98aaff03cdf3d2ba542d1ac885ceae504a3bc7652e822ac79be491b80"},
            {"coremldata.bin",
             "265b07ed90be29cc173bc7584f497da462244a377f025dcf01834303389ea36d"},
            {"metadata.json",
             "0e9bd2b51be54396bb60cbc64d5b15492fd25a11d0a95d1c46574bcccea9fe2e"},
            {"model.mil",
             "b5cab6e44466208d014c2c3f9a3fbdfa3fd64d3233bf63e68ecd3b4b3838acfb"},
            {"weights/weight.bin",
             "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa"},
        },
        // 768x7680 OnlyBlending
        {
            {"analytics/coremldata.bin",
             "b09c64b144602f0aa8cd099f756fe9156eaad5483263bdc6c946ded8ace522f4"},
            {"coremldata.bin",
             "02cd58c3d695b8c09c055b2a3adddc3a59efd792d387f62696ea7225c47b852f"},
            {"metadata.json",
             "4dd861e3a3e75307871a3bb48025996debb9e57317d1c3ce128568f30c962d23"},
            {"model.mil",
             "121a9d3cde4469e26a787b0862501c97e5def560d1881fc19213b48fdc5a509a"},
            {"weights/weight.bin",
             "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5"},
        },
    };
    return value[geometry * 2U + stage];
}

std::vector<CoreMlTensor> backboneInputs() {
    return {CoreMlTensor{"image_00", {1, 3, 96, 768}},
            CoreMlTensor{"image_01", {1, 3, 96, 768}}};
}

std::vector<CoreMlTensor> backboneOutputs() {
    return {CoreMlTensor{"features_s16_00", {2, 192, 6, 48}},
            CoreMlTensor{"features_s16_01", {2, 192, 6, 48}},
            CoreMlTensor{"features_s8_00", {2, 192, 12, 96}},
            CoreMlTensor{"features_s8_01", {2, 192, 12, 96}}};
}

// NNFlow 的 19 路输入，**顺序即契约**：`FlowInputs` 按这个顺序展开。
std::vector<CoreMlTensor> flowInputs() {
    return {
        CoreMlTensor{"image_00", {1, 3, 96, 768}},
        CoreMlTensor{"image_01", {1, 3, 96, 768}},
        CoreMlTensor{"features_s16_00_0", {2, 192, 6, 48}},
        CoreMlTensor{"features_s16_00_1", {2, 192, 6, 48}},
        CoreMlTensor{"features_s16_00_2", {2, 192, 6, 48}},
        CoreMlTensor{"features_s16_01_0", {2, 192, 6, 48}},
        CoreMlTensor{"features_s16_01_1", {2, 192, 6, 48}},
        CoreMlTensor{"features_s16_01_2", {2, 192, 6, 48}},
        CoreMlTensor{"features_s8_00_0", {2, 192, 12, 96}},
        CoreMlTensor{"features_s8_00_1", {2, 192, 12, 96}},
        CoreMlTensor{"features_s8_00_2", {2, 192, 12, 96}},
        CoreMlTensor{"features_s8_01_0", {2, 192, 12, 96}},
        CoreMlTensor{"features_s8_01_1", {2, 192, 12, 96}},
        CoreMlTensor{"features_s8_01_2", {2, 192, 12, 96}},
        CoreMlTensor{"p_flow_00", {1, 2, 96, 768}},
        CoreMlTensor{"p_flow_01", {1, 2, 96, 768}},
        CoreMlTensor{"iter_context_s16", {1, 64, 6, 48}},
        CoreMlTensor{"iter_context_s8", {1, 64, 12, 96}},
        CoreMlTensor{"is_first_frame", {1}},
    };
}

std::vector<CoreMlTensor> flowOutputs() {
    return {CoreMlTensor{"flow_00", {1, 2, 96, 768}},
            CoreMlTensor{"flow_01", {1, 2, 96, 768}}};
}

std::vector<CoreMlTensor> warpInputs(std::size_t width, std::size_t height) {
    return {CoreMlTensor{"image_hr_00", {1, 3, height, width}},
            CoreMlTensor{"image_hr_01", {1, 3, height, width}},
            CoreMlTensor{"flow_lr_00", {1, 2, 96, 768}},
            CoreMlTensor{"flow_lr_01", {1, 2, 96, 768}},
            CoreMlTensor{"mask_lr_00", {1, 3, 96, 768}},
            CoreMlTensor{"mask_lr_01", {1, 3, 96, 768}}};
}

std::vector<CoreMlTensor> warpOutputs(std::size_t width, std::size_t height) {
    return {CoreMlTensor{"warped_image_00", {1, 3, height, width}},
            CoreMlTensor{"warped_image_01", {1, 3, height, width}},
            CoreMlTensor{"warped_mask_00", {1, 3, 96, 768}},
            CoreMlTensor{"warped_mask_01", {1, 3, 96, 768}}};
}

std::vector<CoreMlTensor> blendInputs(std::size_t width, std::size_t height) {
    return warpOutputs(width, height);
}

std::vector<CoreMlTensor> blendOutputs(std::size_t width, std::size_t height) {
    return {CoreMlTensor{"stitched", {1, 3, height, width}}};
}

// 三套 PostProcesser 的几何。索引与 `postResources` 的第一个下标一致。
const std::array<PostGeometry, 3> kPostGeometries = {
    PostGeometry{3840, 384}, PostGeometry{6000, 600}, PostGeometry{7680, 768}};

std::span<const float> viewOf(const std::vector<float>& values) {
    return std::span<const float>{values.data(), values.size()};
}

}  // namespace

std::vector<PostGeometry> postGeometries() {
    return {kPostGeometries.begin(), kPostGeometries.end()};
}

// ---- NNBackbone ----

BackboneModel::BackboneModel(std::unique_ptr<CoreMlModel> model)
    : model_(std::move(model)) {}

Result<std::unique_ptr<BackboneModel>> BackboneModel::open(
    const std::string& modelRoot, CoreMlComputeUnits units) {
    CoreMlModelRequest request;
    request.directory = modelRoot + "/NNBackbone.mlmodelc";
    request.packageName = "HighPrecision NNBackbone.mlmodelc";
    request.resources = backboneResources();
    request.inputs = backboneInputs();
    request.outputs = backboneOutputs();
    request.units = units;
    auto model = CoreMlModel::open(request, decoder());
    if (!model) return std::move(model).error();
    return std::unique_ptr<BackboneModel>{
        new BackboneModel{std::move(model).value()}};
}

std::size_t BackboneModel::predictionCount() const noexcept {
    return model_->predictionCount();
}

Result<Features> BackboneModel::predict(const std::vector<float>& first,
                                        const std::vector<float>& second) const {
    for (const std::vector<float>* input : {&first, &second}) {
        if (input->size() != kModelElements) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "NNBackbone 的输入必须是 [1,3,96,768]");
        }
        // 范围包含原生归一化在 255 上的浮点越界，见 `kNormalizedCeiling`。
        if (!withinNormalizedRange(*input)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "NNBackbone 的输入超出原生归一化字节范围");
        }
    }
    const std::span<const float> inputs[2] = {viewOf(first), viewOf(second)};
    auto predicted = model_->predict(std::span{inputs, 2});
    if (!predicted) return std::move(predicted).error();
    if (predicted.value().size() != 4U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "NNBackbone 应当给出四张特征");
    }
    Features features;
    for (unsigned index = 0; index < 4U; ++index) {
        features[index] = std::move(predicted.value()[index]);
    }
    return features;
}

// ---- NNFlow ----

FlowModel::FlowModel(std::unique_ptr<CoreMlModel> model)
    : model_(std::move(model)) {}

Result<std::unique_ptr<FlowModel>> FlowModel::open(
    const std::string& modelRoot, CoreMlComputeUnits units, bool gatherResamples) {
    CoreMlModelRequest request;
    request.directory = modelRoot + "/NNFlow.mlmodelc";
    request.packageName = "HighPrecision NNFlow.mlmodelc";
    request.resources = flowResources();
    request.inputs = flowInputs();
    request.outputs = flowOutputs();
    request.units = units;
    auto decode=decoder();
    if(gatherResamples)decode=[original=std::move(decode)](std::span<const std::uint8_t> bytes)->Result<std::vector<std::uint8_t>> {
        auto decoded=original(bytes); if(!decoded)return decoded.error();
        return rewriteLargeFlowResamples(std::move(decoded).value());
    };
    auto model = CoreMlModel::open(request, decode);
    if (!model) return std::move(model).error();
    return std::unique_ptr<FlowModel>{new FlowModel{std::move(model).value()}};
}

std::size_t FlowModel::predictionCount() const noexcept {
    return model_->predictionCount();
}

Result<Flows> FlowModel::predict(const std::vector<float>& first,
                                 const std::vector<float>& second,
                                 const FlowInputs& history) const {
    return predict(first, second, flowInputViews(history));
}
Result<Flows> FlowModel::predict(const std::vector<float>& first,
                                 const std::vector<float>& second,
                                 const FlowInputViews& history) const {
    for (const std::vector<float>* input : {&first, &second}) {
        if (input->size() != kModelElements) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "NNFlow 的图像输入必须是 [1,3,96,768]");
        }
        if (!withinNormalizedRange(*input)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "NNFlow 的图像输入超出原生归一化字节范围");
        }
    }
    // 首帧标志只有两个合法值。**不是"非零即真"**：一个写错的值会让模型走另一条
    // 分支，而那不会报错。
    if (history.isFirstFrame != 0.0F && history.isFirstFrame != 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "NNFlow 的首帧标志只能是 0 或 1");
    }

    // **展开顺序就是 `flowInputs()` 的顺序。** 接反不会报错，只会让模型读到
    // 另一个时刻的特征。
    const float flag = history.isFirstFrame;
    std::vector<std::span<const float>> inputs;
    inputs.reserve(19);
    inputs.push_back(viewOf(first));
    inputs.push_back(viewOf(second));
    for (const auto& group : history.features) {
        for (const auto& slot : group) inputs.push_back(slot);
    }
    for (const auto& flow : history.previousFlow) inputs.push_back(flow);
    for (const auto& context : history.iterationContext) {
        inputs.push_back(context);
    }
    inputs.push_back(std::span<const float>{&flag, 1});

    auto predicted = model_->predict(inputs);
    if (!predicted) return std::move(predicted).error();
    if (predicted.value().size() != 2U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "NNFlow 应当给出两张流场");
    }
    Flows flows;
    flows[0] = std::move(predicted.value()[0]);
    flows[1] = std::move(predicted.value()[1]);
    return flows;
}

// ---- PostProcesser ----

PostModels::PostModels(std::unique_ptr<CoreMlModel> warp,
                       std::unique_ptr<CoreMlModel> blend, std::size_t width,
                       std::size_t height)
    : warp_(std::move(warp)),
      blend_(std::move(blend)),
      width_(width),
      height_(height) {}

Result<std::unique_ptr<PostModels>> PostModels::open(
    const std::string& modelRoot, std::size_t width, std::size_t height,
    CoreMlComputeUnits units) {
    std::size_t index = kPostGeometries.size();
    for (std::size_t at = 0; at < kPostGeometries.size(); ++at) {
        if (kPostGeometries[at].width == width &&
            kPostGeometries[at].height == height) {
            index = at;
        }
    }
    if (index == kPostGeometries.size()) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "PostProcesser 只有 384x3840 / 600x6000 / 768x7680 "
                         "三套包");
    }

    std::unique_ptr<CoreMlModel> stages[2];
    for (unsigned stage = 0; stage < 2U; ++stage) {
        const std::string name = std::string{"PostProcesser+"} +
            (stage != 0U ? "OnlyBlending_" : "WithoutBlending_") +
            std::to_string(height) + "x" + std::to_string(width) + ".mlmodelc";
        CoreMlModelRequest request;
        request.directory = modelRoot + "/" + name;
        request.packageName = name;
        request.resources = postResources(index, stage);
        request.inputs = stage != 0U ? blendInputs(width, height)
                                     : warpInputs(width, height);
        request.outputs = stage != 0U ? blendOutputs(width, height)
                                      : warpOutputs(width, height);
        request.units = units;
        auto model = CoreMlModel::open(request, decoder());
        if (!model) return std::move(model).error();
        stages[stage] = std::move(model).value();
    }
    return std::unique_ptr<PostModels>{new PostModels{
        std::move(stages[0]), std::move(stages[1]), width, height}};
}

std::size_t PostModels::predictionCount() const noexcept {
    return warp_->predictionCount() + blend_->predictionCount();
}

Result<WarpOutput> PostModels::warp(const ImageTensors &images, const Flows &flows,
                                    const ImageTensors &masks,
                                    const platforms::apple::CoreMlOutputReader &reader) const {
    return warpViews({images[0], images[1]}, flows, masks, reader);
}
Result<std::vector<float>>
PostModels::blend(const ImageTensors &images, const ImageTensors &masks,
                  const platforms::apple::CoreMlOutputReader &reader) const {
    return blendViews({images[0], images[1]}, masks, reader);
}

Result<WarpOutput> PostModels::warpViews(const ImageTensorViews &images, const Flows &flows,
                                         const ImageTensors &masks,
                                         const platforms::apple::CoreMlOutputReader &reader) const {
    const std::span<const float> inputs[6] = {images[0],        images[1],        viewOf(flows[0]),
                                              viewOf(flows[1]), viewOf(masks[0]), viewOf(masks[1])};
    auto predicted = warp_->predict(std::span{inputs, 6}, reader);
    if (!predicted) return std::move(predicted).error();
    if (predicted.value().size() != 4U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "warp 应当给出两张图与两张遮罩");
    }
    WarpOutput output;
    output.images[0] = std::move(predicted.value()[0]);
    output.images[1] = std::move(predicted.value()[1]);
    output.masks[0] = std::move(predicted.value()[2]);
    output.masks[1] = std::move(predicted.value()[3]);
    return output;
}

Result<std::vector<float>>
PostModels::blendViews(const ImageTensorViews &images, const ImageTensors &masks,
                       const platforms::apple::CoreMlOutputReader &reader) const {
    const std::span<const float> inputs[4] = {images[0], images[1], viewOf(masks[0]),
                                              viewOf(masks[1])};
    auto predicted = blend_->predict(std::span{inputs, 4}, reader);
    if (!predicted) return std::move(predicted).error();
    if (predicted.value().size() != 1U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "blend 应当给出一张成片");
    }
    return std::move(predicted.value()[0]);
}

}  // namespace pano::recipes::highprecision
