#include "pano/recipes/studio1211/coreml_inference.hpp"

#include <cstring>
#include <atomic>
#include <array>
#include <mutex>
#include <utility>
#include <vector>

#include "pano/cameras/dji/model_resource.hpp"
#include "pano/platforms/apple/coreml.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"

namespace pano::recipes::studio1211 {
namespace {

using platforms::apple::CoreMlDataType;
using platforms::apple::CoreMlModel;
using platforms::apple::CoreMlModelRequest;
using platforms::apple::CoreMlResource;
using platforms::apple::CoreMlTensor;

constexpr std::size_t kInputElements =
    3U * kAiFlowInputHeight * kAiFlowInputWidth;
constexpr std::size_t kOutputElements =
    2U * kAiFlowOutputHeight * kAiFlowOutputWidth;

// alpha 低于这个值的像素按黑色喂给模型。
//
// 与 `ai_flow.cpp` 的 `kValidAlphaThreshold` 是同一个值，理由与 RKNN 那边逐字
// 相同：**这不是某个后端的细节，是模型的输入约定**，同一个模型的几个 provider
// 在预处理上必须一致，否则换后端就换了结果。
constexpr std::uint8_t kValidAlphaThreshold = 129;

// 模型包的资源指纹。
const std::vector<CoreMlResource>& resources() {
    static const std::vector<CoreMlResource> value = {
        {"analytics/coremldata.bin",
         "a7dd72cc3d940c243ee2f64c505dca04dd131254cfc0b58fa8132cee98e9029c"},
        {"coremldata.bin",
         "df1641e45955caea650d04d50c5f8b5ddd8d63cf6599eb5bab9767ff0d77066e"},
        {"metadata.json",
         "e57021052a77d713a90baa4e9a946e397dcec050c307ff9f542a0781203549fb"},
        {"model.mil",
         "c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c"},
        {"weights/weight.bin",
         "d991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652"},
    };
    return value;
}

bool isModelInput(const ImageDescriptor& descriptor) {
    if (descriptor.width != kAiFlowInputWidth ||
        descriptor.height != kAiFlowInputHeight) {
        return false;
    }
    if (descriptor.sample != SampleType::unorm8 ||
        descriptor.bitsPerSample != 8) {
        return false;
    }
    switch (descriptor.channels) {
        case ChannelOrder::r:
        case ChannelOrder::rgb:
        case ChannelOrder::rgba:
        case ChannelOrder::bgra:
            return true;
        default:
            return false;
    }
}

bool isFlowSurface(const ImageDescriptor& descriptor) {
    return descriptor.width == kAiFlowOutputWidth &&
        descriptor.height == kAiFlowOutputHeight &&
        descriptor.sample == SampleType::float32 &&
        descriptor.channels == ChannelOrder::rg &&
        descriptor.bitsPerSample == 32;
}

}  // namespace

struct Studio1211CoreMlInference::State {
    std::unique_ptr<CoreMlModel> model;
    std::shared_ptr<ResourceAccess> access;
    ResourceDomainID domain;
    // 每帧复用的输入缓冲。**同步预测持有它**，所以它必须活过 predict 调用，
    // 而每帧新分配两块 1.1 MiB 只是白付的分配。
    std::vector<float> inputs[2];
    std::atomic<std::size_t> inferences{0};
    std::mutex predictionMutex;
    std::shared_ptr<const int> identity = std::make_shared<const int>(0);
    struct Prepared final : InferencePreparation {
        std::shared_ptr<const int> owner;
        std::array<ImageSurface,2> sources;
        std::vector<std::vector<float>> values;
    };
};

bool coreMlInferenceAvailable() noexcept {
    return platforms::apple::coreMlAvailable();
}

Result<std::unique_ptr<Studio1211CoreMlInference>>
Studio1211CoreMlInference::create(const std::string& modelDirectory,
                                  std::shared_ptr<ResourceAccess> access,
                                  ResourceDomainID domain) {
    if (access == nullptr || !domain.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "推理需要一个资源域和它的访问器来读输入、写输出");
    }
    CoreMlModelRequest request;
    request.directory = modelDirectory;
    request.packageName = "Studio1211 AiOverlap.mlmodelc";
    request.resources = resources();
    request.inputs = {
        CoreMlTensor{"in0",
                     {1, 3, kAiFlowInputHeight, kAiFlowInputWidth},
                     CoreMlDataType::float32},
        CoreMlTensor{"in1",
                     {1, 3, kAiFlowInputHeight, kAiFlowInputWidth},
                     CoreMlDataType::float32},
    };
    // **输出是 float16。** 与 HighPrecision 的三个模型不同，那三个全是 float32。
    // 这正是 `CoreMlTensor::type` 存在的理由。
    request.outputs = {
        CoreMlTensor{"out0",
                     {1, 2, kAiFlowOutputHeight, kAiFlowOutputWidth},
                     CoreMlDataType::float16},
        CoreMlTensor{"out1",
                     {1, 2, kAiFlowOutputHeight, kAiFlowOutputWidth},
                     CoreMlDataType::float16},
    };
    // 这条路的数值证据是在 `all` 策略下取的。**显式给**：一致性是策略相关的。
    request.units = platforms::apple::CoreMlComputeUnits::all;

    auto model = CoreMlModel::open(request, [](std::span<const std::uint8_t> b) {
        return cameras::dji::decodeDInferResource(b);
    });
    if (!model) return std::move(model).error();

    auto state = std::make_unique<State>();
    state->model = std::move(model).value();
    state->access = std::move(access);
    state->domain = domain;
    for (unsigned slot = 0; slot < 2U; ++slot) {
        state->inputs[slot].assign(kInputElements, 0.0F);
    }
    return std::unique_ptr<Studio1211CoreMlInference>{
        new Studio1211CoreMlInference{std::move(state)}};
}

Studio1211CoreMlInference::Studio1211CoreMlInference(
    std::unique_ptr<State> state)
    : state_(std::move(state)) {}

Studio1211CoreMlInference::~Studio1211CoreMlInference() = default;

std::size_t Studio1211CoreMlInference::inferenceCount() const noexcept {
    return state_->inferences.load();
}

bool Studio1211CoreMlInference::supports(
    const InferenceRequest& request) const {
    // **与 CPU 复刻逐条相同的判据。** 两边对同一个请求给出不同的答案，就等于
    // 同一个契约有两种解释——计划编译会按其中一种排好计划，执行时落到另一种上。
    if (request.model != kAiOverlapModel) return false;
    if (request.inputCount != 2U || request.outputCount != 2U) return false;
    if (request.batch != 1U) return false;
    return isModelInput(request.input) && isFlowSurface(request.output);
}

bool Studio1211CoreMlInference::supportsPreparation(const InferenceRequest& request) const {
    return supports(request);
}

Result<std::unique_ptr<InferencePreparation>> Studio1211CoreMlInference::prepare(
    const InferenceRequest& request, std::span<const ImageSurface> inputs) {
    if(!supports(request)||inputs.size()!=2)
        return makeError(domain::contracts,ErrorCode::invalidArgument,"Invalid ordinary preparation request");
    for(const auto& input:inputs) {
        if(!input.valid()||input.domain()!=state_->domain||input.descriptor()!=request.input)
            return makeError(domain::contracts,ErrorCode::incompatibleSurface,"Invalid ordinary preparation input");
        if(auto ready=input.ready().wait();!ready)return std::move(ready).error();
    }
    // One provider may serve several sessions. Only model execution and its reusable
    // NCHW scratch are serialized; publishing another frame uses packet-owned values.
    std::lock_guard lock(state_->predictionMutex);
    const std::size_t pixelBytes = pano::bytesPerPixel(
        request.input.sample, request.input.channels);
    const bool gated = request.input.channels == ChannelOrder::rgba ||
        request.input.channels == ChannelOrder::bgra;
    const std::size_t plane =
        static_cast<std::size_t>(kAiFlowInputHeight) * kAiFlowInputWidth;

    for (unsigned slot = 0; slot < 2U; ++slot) {
        auto view = state_->access->mapRead(inputs[slot]);
        if (!view) return std::move(view).error();
        auto mapped = view.value()->plane(0U);
        if (!mapped) return std::move(mapped).error();
        float* const target = state_->inputs[slot].data();
        // 模型的输入是 planar NCHW，喂进去的是 [0,255] 的原始像素值——
        // 归一化由编译进模型的那一层做。
        for (std::uint32_t y = 0; y < kAiFlowInputHeight; ++y) {
            const std::uint8_t* const row = mapped.value().data +
                static_cast<std::size_t>(y) * mapped.value().rowStride;
            for (std::uint32_t x = 0; x < kAiFlowInputWidth; ++x) {
                const std::uint8_t* const pixel = row + x * pixelBytes;
                const bool valid = !gated || pixel[3] >= kValidAlphaThreshold;
                for (std::size_t logical = 0; logical < 3U; ++logical) {
                    const std::size_t component = platforms::host::channelIndex(
                        request.input.channels, logical);
                    target[logical * plane +
                           static_cast<std::size_t>(y) * kAiFlowInputWidth + x] =
                        valid ? static_cast<float>(pixel[component]) : 0.0F;
                }
            }
        }
    }

    const std::span<const float> tensors[2] = {
        std::span<const float>{state_->inputs[0]},
        std::span<const float>{state_->inputs[1]}};
    auto predicted = state_->model->predict(std::span{tensors, 2});
    if (!predicted) return std::move(predicted).error();
    if (predicted.value().size() != 2U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "这个模型应当给出两张流场");
    }

    auto packet=std::make_unique<State::Prepared>();
    packet->owner = state_->identity;
    packet->sources = {inputs[0], inputs[1]};
    packet->values=std::move(predicted).value();
    return std::unique_ptr<InferencePreparation>(std::move(packet));
}

Result<std::vector<ResourceLease>> Studio1211CoreMlInference::submit(
    const InferenceRequest& request, std::span<const ImageSurface> inputs,
    std::span<WritableLease> outputs) {
    return submitPrepared(request,inputs,outputs,{});
}

Result<std::vector<ResourceLease>> Studio1211CoreMlInference::submitPrepared(
    const InferenceRequest& request, std::span<const ImageSurface> inputs,
    std::span<WritableLease> outputs, std::unique_ptr<InferencePreparation> preparation) {
    if (!supports(request)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "Core ML 推理不支持这次请求：" + request.model);
    }
    if (inputs.size() != request.inputCount ||
        outputs.size() != request.outputCount) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    for (const ImageSurface& input : inputs) {
        if (!input.valid() || input.domain() != state_->domain) {
            return makeError(domain::contracts, ErrorCode::incompatibleSurface,
                             "输入面无效或不在本 provider 的资源域上");
        }
        if (!(input.descriptor() == request.input)) {
            return makeError(domain::contracts, ErrorCode::incompatibleSurface,
                             "提交的输入描述与请求不一致");
        }
        if (Status ready = input.ready().wait(); !ready) {
            return std::move(ready).error();
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != state_->domain) {
            return makeError(domain::contracts, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在本 provider 的资源域上");
        }
    }
    // 两路输出是两个方向。同一块的话第二次覆盖第一次，而下游拿到的两个方向
    // 会完全相同——那看起来像是模型失效，不像是绑错了。
    if (outputs[0].descriptor().allocation ==
        outputs[1].descriptor().allocation) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "两路输出必须是两块不同的分配");
    }

    if (!preparation) {
        auto result=prepare(request,inputs); if(!result)return std::move(result).error();
        preparation=std::move(result).value();
    }
    auto* packet=dynamic_cast<State::Prepared*>(preparation.get());
    if (!packet || packet->owner != state_->identity)
        return makeError(domain::contracts,ErrorCode::invalidArgument,"Foreign ordinary inference preparation");
    for(unsigned i=0;i<2;++i) {
        const auto& a=packet->sources[i].lease().descriptor();
        const auto& b=inputs[i].lease().descriptor();
        if(a.domain!=b.domain||a.allocation!=b.allocation||a.generation!=b.generation||
           packet->sources[i].descriptor()!=inputs[i].descriptor())
            return makeError(domain::contracts,ErrorCode::invalidArgument,"Preparation belongs to different inputs");
    }
    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const std::vector<float>& values = packet->values[slot];
        if (values.size() != kOutputElements) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "流场的元素数与声明不符");
        }
        auto target = state_->access->mapOutput(outputs[slot], request.output);
        if (!target) return std::move(target).error();
        auto mapped = target.value()->plane(0U);
        if (!mapped) return std::move(mapped).error();

        // **NCHW → 交错 rg。** 模型给的是两个分开的平面（先整张 x 分量、再
        // 整张 y 分量），而 `ChannelOrder::rg` 的面是交错的。直接 memcpy 会让
        // 上半张图的两个分量都变成 x、下半张都变成 y——图像看起来还"有内容"，
        // 所以这一步错了不会崩，只会让流场整体失真。
        const std::size_t flowPlane =
            static_cast<std::size_t>(kAiFlowOutputHeight) * kAiFlowOutputWidth;
        for (std::uint32_t y = 0; y < kAiFlowOutputHeight; ++y) {
            auto* const row = reinterpret_cast<float*>(
                mapped.value().data +
                static_cast<std::size_t>(y) * mapped.value().rowStride);
            for (std::uint32_t x = 0; x < kAiFlowOutputWidth; ++x) {
                const std::size_t at =
                    static_cast<std::size_t>(y) * kAiFlowOutputWidth + x;
                row[x * 2U] = values[at];
                row[x * 2U + 1U] = values[flowPlane + at];
            }
        }
        target.value().reset();
        auto lease = std::move(outputs[slot]).publish(immediateCompletion());
        if (!lease) return std::move(lease).error();
        published.push_back(std::move(lease).value());
    }
    ++state_->inferences;
    return published;
}

}  // namespace pano::recipes::studio1211
