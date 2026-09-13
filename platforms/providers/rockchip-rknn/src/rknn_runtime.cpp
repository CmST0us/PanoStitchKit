// RKNN 运行时上的推理实现。
//
// 只在有 librknnrt 的平台编译；其余平台编 `rknn_unavailable.cpp`。
//
// 这份实现刻意**不包装** `src/internal/ordinary_rknn.hpp`：那份把模型标识、
// 遗留的 `DjiPisFlowAiCoreMlOutput`、三种输入模式（fp32 / native fp16 /
// GPU DMA）和环境变量开关绑在一起，而这一层要的只是"按契约跑一次模型"。
// 从它那里搬过来的是**事实**，不是代码：张量名、几何、fp16 未量化的要求、
// 以及"模型自带归一化，所以喂 [0,255] 的浮点、pass_through=0"这一条。

#include "pano/platforms/rockchip/rknn_inference.hpp"

#include <rknn_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/rockchip/rknn_custom_ops.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::rockchip {
namespace {

// 模型文件的上限。**不是随手定的**：没有上限的话一个被换成几百 MB 的文件会让
// 进程在读取时就 OOM，而那看起来像是"模型太大"，不像是"文件不对"。
constexpr std::uintmax_t kMaxModelBytes = 256U * 1024U * 1024U;

// alpha 低于这个值的像素按黑色喂给模型。
//
// 这**不是 RKNN 的细节，是模型的输入约定**：重叠带之外没有像素，喂进去的必须
// 是确定的值而不是上一帧的残留。host 那份复刻用的是同一个阈值
// （`ai_flow.cpp` 的 `kValidAlphaThreshold`）——同一个模型的两个 provider 在
// 预处理上必须一致，否则换后端就换了结果。两处各写一份是有意的：
// `platforms/` 不引 `plugins/`。
constexpr std::uint8_t kValidAlphaThreshold = 129;

// **返回 `Error` 而不是 `Status`。** `Status` 是 `Result<void>`，它不会隐式转成
// `Result<T>`——写成 Status 的话每一处 `return failure(...)` 都编译不过，而这
// 只有在真正编译这份实现的机器上才看得见（macOS 上编的是 unavailable 那一份）。
Error failure(const char* operation, int code) {
    return makeError(domain::platform, ErrorCode::ioError,
                     std::string{"RKNN "} + operation + " 失败：" +
                         std::to_string(code));
}

Error invalidModel(std::string what) {
    return makeError(domain::platform, ErrorCode::invalidFormat,
                     "RKNN 模型不满足这个 provider 的要求：" + std::move(what));
}

// 名字是否带终止符。`rknn_tensor_attr::name` 是定长数组，运行时没填满时
// `strcmp` 会读过界——这条检查在比较之前。
bool nameTerminated(const rknn_tensor_attr& attr) {
    return std::memchr(attr.name, '\0', sizeof(attr.name)) != nullptr;
}

// 量化元数据是否等价于"没量化"。
//
// RKNN 2.3.2 对 do_quantization=False 的模型也可能报 AFFINE，但带的是恒等参数。
// 只接受那个恒等；真正带量化参数的张量拒掉——这一层不做反量化。
bool unquantized(const rknn_tensor_attr& attr) {
    return attr.qnt_type == RKNN_TENSOR_QNT_NONE ||
        (attr.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && attr.zp == 0 &&
         attr.scale == 1.0F);
}

}  // namespace

struct RknnInference::State {
    rknn_context handle = 0;
    bool initialized = false;
    // 模型缓冲要活到 context 销毁为止。
    std::vector<unsigned char> model;
    std::array<std::uint32_t, 2> inputIndex{};
    std::array<std::uint32_t, 2> outputIndex{};
    // 每路输入在模型里声明的布局。**按它给**，不要统一成 NCHW：带融合归一化
    // 的模型会拒绝运行时的布局转换，而 `rknn_inputs_set` 仍然返回成功。
    std::array<rknn_tensor_format, 2> inputFormat{};
    std::array<std::vector<float>, 2> inputHost;
    // 输出按**半精度位型**接回来，不是 float。见 submit 里的说明。
    std::array<std::vector<std::uint16_t>, 2> outputHost;
    std::size_t inputElements = 0;
    std::size_t outputElements = 0;

    ~State() {
        if (initialized) rknn_destroy(handle);
    }
};

bool rknnAvailable() noexcept {
    // 库在不在与驱动能不能用是两件事，只有问它才知道。
    rknn_context probe = 0;
    unsigned char empty = 0;
    const int code = rknn_init(&probe, &empty, 0, 0, nullptr);
    if (code == RKNN_SUCC) {
        rknn_destroy(probe);
        return true;
    }
    // 参数错 / 模型错说明库确实加载了、只是这次调用不合法——那正说明运行时可用。
    return code == RKNN_ERR_PARAM_INVALID || code == RKNN_ERR_MODEL_INVALID;
}

Result<std::unique_ptr<RknnInference>> RknnInference::create(
    std::string modelIdentity, const std::string& modelPath,
    std::shared_ptr<ResourceAccess> access, ResourceDomainID domain) {
    if (modelIdentity.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "模型标识不能为空：它是 supports() 唯一的匹配依据");
    }
    if (access == nullptr || !domain.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "推理需要一个资源域和它的访问器来读输入、写输出");
    }

    std::error_code ec;
    if (!std::filesystem::is_regular_file(modelPath, ec) || ec) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "模型必须是一个可读的普通文件：" + modelPath);
    }
    const auto size = std::filesystem::file_size(modelPath, ec);
    if (ec) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "读不到模型文件大小：" + modelPath);
    }
    if (size == 0U || size > kMaxModelBytes) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "模型文件为空或过大：" + modelPath);
    }

    auto state = std::make_unique<State>();
    state->model.resize(static_cast<std::size_t>(size));
    std::ifstream stream(modelPath, std::ios::binary);
    // 读完之后还要确认真的到了文件尾：读的过程中文件被换掉时，只检查 read()
    // 成功会拿到一个前半段正确、后半段是旧内容的模型。
    if (!stream.read(reinterpret_cast<char*>(state->model.data()),
                     static_cast<std::streamsize>(size)) ||
        stream.peek() != std::ifstream::traits_type::eof()) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "模型文件没有被完整读出，或读取期间发生了变化");
    }

    if (const int code =
            rknn_init(&state->handle, state->model.data(),
                      static_cast<std::uint32_t>(size), 0, nullptr);
        code != RKNN_SUCC) {
        return failure("init", code);
    }
    state->initialized = true;

    // 自定义算子**无条件注册**，不看模型里有没有用到它。
    //
    // 这不是猜的：`provider.rockchip.grid_sample_custom_op` 顺带量了"在不含
    // `cstGridSample` 的模型上注册会不会被拒"，板子上的答案是**接受**。所以这里
    // 不需要先问模型用了哪些算子——而"按需注册"反而要引入一次类型名的匹配，
    // 那一处写错的后果是 run 时才失败。
    if (const auto status = registerGridSampleCustomOp(
            static_cast<std::uint64_t>(state->handle));
        !status) {
        return status.error();
    }

    // 三核优先；要不到就退到 AUTO。**退了要说出来**——单核片子上的性能差异
    // 看起来会像是模型变慢了，而不是像"这台机器只有一个核"。
    std::string_view coreMask = "0_1_2";
    if (rknn_set_core_mask(state->handle, RKNN_NPU_CORE_0_1_2) != RKNN_SUCC) {
        coreMask = "auto";
        if (const int code =
                rknn_set_core_mask(state->handle, RKNN_NPU_CORE_AUTO);
            code != RKNN_SUCC) {
            return failure("core mask", code);
        }
    }

    rknn_input_output_num counts{};
    if (const int code = rknn_query(state->handle, RKNN_QUERY_IN_OUT_NUM,
                                    &counts, sizeof(counts));
        code != RKNN_SUCC) {
        return failure("in/out num query", code);
    }
    if (counts.n_input != 2U || counts.n_output != 2U) {
        return invalidModel("必须是两进两出");
    }

    // ## 按名字定槽位，不按下标
    //
    // 哪一路是"第一条带"决定了流场的方向。下标顺序在不同的转换工具下会变，
    // 而接反了**不会报错**，只会让后续融合把两个方向弄颠倒。所以张量名是
    // 这个 provider 对 .rknn 文件的要求之一：没有 in0/in1/out0/out1 就在
    // create() 拒掉，而不是在第一帧默默接反。
    RknnModelShape shape;
    const char* const inputNames[2] = {"in0", "in1"};
    const char* const outputNames[2] = {"out0", "out1"};
    std::array<bool, 2> foundInput{};
    for (std::uint32_t index = 0; index < 2U; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        if (const int code = rknn_query(state->handle, RKNN_QUERY_INPUT_ATTR,
                                        &attr, sizeof(attr));
            code != RKNN_SUCC) {
            return failure("input attr query", code);
        }
        if (attr.index != index || !nameTerminated(attr)) {
            return invalidModel("输入张量的下标或名字不合法");
        }
        const int slot = std::strcmp(attr.name, inputNames[0]) == 0 ? 0
            : std::strcmp(attr.name, inputNames[1]) == 0            ? 1
                                                                    : -1;
        if (slot < 0 || foundInput[static_cast<std::size_t>(slot)]) {
            return invalidModel("输入张量必须恰好叫 in0 与 in1");
        }
        if (attr.n_dims != 4U || attr.dims[0] != 1U) {
            return invalidModel("输入张量必须是 batch 为 1 的四维张量");
        }
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        if (attr.fmt == RKNN_TENSOR_NHWC) {
            if (attr.dims[3] != 3U) return invalidModel("输入必须是 3 通道");
            height = attr.dims[1];
            width = attr.dims[2];
        } else if (attr.fmt == RKNN_TENSOR_NCHW) {
            if (attr.dims[1] != 3U) return invalidModel("输入必须是 3 通道");
            height = attr.dims[2];
            width = attr.dims[3];
        } else {
            return invalidModel("输入张量的布局既不是 NHWC 也不是 NCHW");
        }
        const std::size_t elements =
            3U * static_cast<std::size_t>(height) * width;
        if (width == 0U || height == 0U || attr.n_elems != elements) {
            return invalidModel("输入张量的几何与它声明的维度不符");
        }
        if (attr.type != RKNN_TENSOR_FLOAT16 || !unquantized(attr) ||
            attr.size != elements * sizeof(std::uint16_t)) {
            return invalidModel("输入张量必须是未量化的 FP16");
        }
        if (slot == 0) {
            shape.inputWidth = width;
            shape.inputHeight = height;
            state->inputElements = elements;
        } else if (width != shape.inputWidth || height != shape.inputHeight) {
            // 两条带尺寸不同的模型这一层不接：`InferenceRequest` 只有一个
            // `input` 描述符，接了就等于其中一条带的形状无法表达。
            return invalidModel("两路输入的几何必须相同");
        }
        foundInput[static_cast<std::size_t>(slot)] = true;
        state->inputIndex[static_cast<std::size_t>(slot)] = index;
        state->inputFormat[static_cast<std::size_t>(slot)] = attr.fmt;
    }

    std::array<bool, 2> foundOutput{};
    for (std::uint32_t index = 0; index < 2U; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        if (const int code = rknn_query(state->handle, RKNN_QUERY_OUTPUT_ATTR,
                                        &attr, sizeof(attr));
            code != RKNN_SUCC) {
            return failure("output attr query", code);
        }
        if (attr.index != index || !nameTerminated(attr)) {
            return invalidModel("输出张量的下标或名字不合法");
        }
        const int slot = std::strcmp(attr.name, outputNames[0]) == 0 ? 0
            : std::strcmp(attr.name, outputNames[1]) == 0             ? 1
                                                                      : -1;
        if (slot < 0 || foundOutput[static_cast<std::size_t>(slot)]) {
            return invalidModel("输出张量必须恰好叫 out0 与 out1");
        }
        // 输出只接 NCHW：`convertFlow` 那一侧要的是 2 分量流场，
        // 而 NHWC 的 2 通道输出与 NCHW 的字节序完全不同。
        if (attr.fmt != RKNN_TENSOR_NCHW || attr.n_dims != 4U ||
            attr.dims[0] != 1U || attr.dims[1] != 2U) {
            return invalidModel("输出必须是 NCHW 的 2 通道张量");
        }
        const std::uint32_t height = attr.dims[2];
        const std::uint32_t width = attr.dims[3];
        const std::size_t elements =
            2U * static_cast<std::size_t>(height) * width;
        if (width == 0U || height == 0U || attr.n_elems != elements) {
            return invalidModel("输出张量的几何与它声明的维度不符");
        }
        if (attr.type != RKNN_TENSOR_FLOAT16 || !unquantized(attr) ||
            attr.size != elements * sizeof(std::uint16_t)) {
            return invalidModel("输出张量必须是未量化的 FP16");
        }
        if (slot == 0) {
            shape.outputWidth = width;
            shape.outputHeight = height;
            state->outputElements = elements;
        } else if (width != shape.outputWidth ||
                   height != shape.outputHeight) {
            return invalidModel("两路输出的几何必须相同");
        }
        foundOutput[static_cast<std::size_t>(slot)] = true;
        state->outputIndex[static_cast<std::size_t>(slot)] = index;
    }

    for (unsigned slot = 0; slot < 2U; ++slot) {
        state->inputHost[slot].assign(state->inputElements, 0.0F);
        state->outputHost[slot].assign(state->outputElements, 0U);
    }
    return std::unique_ptr<RknnInference>{new RknnInference{
        std::move(state), std::move(modelIdentity), std::move(access), domain,
        shape, coreMask}};
}

RknnInference::RknnInference(std::unique_ptr<State> state,
                             std::string modelIdentity,
                             std::shared_ptr<ResourceAccess> access,
                             ResourceDomainID domain, RknnModelShape shape,
                             std::string_view coreMask)
    : state_(std::move(state)),
      modelIdentity_(std::move(modelIdentity)),
      access_(std::move(access)),
      domain_(domain),
      shape_(shape),
      coreMask_(coreMask) {}

RknnInference::~RknnInference() = default;

bool RknnInference::supports(const InferenceRequest& request) const {
    if (request.model != modelIdentity_) return false;
    // 两条带进、两张流场出。声明成一进一出的请求如实拒绝：那种请求即使跑通，
    // 也是把同一个模型跑了两遍。
    if (request.inputCount != 2U || request.outputCount != 2U) return false;
    if (request.batch != 1U) return false;

    const ImageDescriptor& in = request.input;
    if (in.width != shape_.inputWidth || in.height != shape_.inputHeight) {
        return false;
    }
    if (in.sample != SampleType::unorm8 || in.bitsPerSample != 8) return false;
    switch (in.channels) {
        case ChannelOrder::r:
        case ChannelOrder::rgb:
        case ChannelOrder::rgba:
        case ChannelOrder::bgra:
            break;
        default:
            return false;
    }

    const ImageDescriptor& out = request.output;
    return out.width == shape_.outputWidth &&
        out.height == shape_.outputHeight &&
        out.sample == SampleType::float32 &&
        out.channels == ChannelOrder::rg && out.bitsPerSample == 32;
}

Result<std::vector<ResourceLease>> RknnInference::submit(
    const InferenceRequest& request, std::span<const ImageSurface> inputs,
    std::span<WritableLease> outputs) {
    if (!supports(request)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "RKNN 不支持这次请求：" + request.model);
    }
    if (inputs.size() != request.inputCount ||
        outputs.size() != request.outputCount) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    for (const ImageSurface& input : inputs) {
        if (!input.valid() || input.domain() != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输入面无效或不在本 provider 的资源域上");
        }
        if (!(input.descriptor() == request.input)) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "提交的输入描述与请求不一致");
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != domain_) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在本 provider 的资源域上");
        }
    }
    // **两路输出不能是同一块。** 两张流场是两个方向，写进同一块分配的结果是
    // 第二次覆盖第一次，而下游拿到的两个方向会完全相同——那看起来像是模型
    // 失效，不像是绑错了。
    if (outputs[0].descriptor().allocation ==
        outputs[1].descriptor().allocation) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "两路输出必须是两块不同的分配");
    }

    const std::size_t pixelBytes = pano::bytesPerPixel(
        request.input.sample, request.input.channels);
    const bool gated = request.input.channels == ChannelOrder::rgba ||
        request.input.channels == ChannelOrder::bgra;
    const std::size_t plane = state_->inputElements / 3U;

    for (unsigned slot = 0; slot < 2U; ++slot) {
        // 持有句柄不等于可以读。
        if (Status ready = inputs[slot].ready().wait(); !ready) {
            return std::move(ready).error();
        }
        auto view = access_->mapRead(inputs[slot]);
        if (!view) return std::move(view).error();
        auto mapped = view.value()->plane(0U);
        if (!mapped) return std::move(mapped).error();

        // 布局按模型声明的来。NHWC 时三个分量相邻；NCHW 时隔一整个平面。
        const bool nhwc = state_->inputFormat[slot] == RKNN_TENSOR_NHWC;
        const std::size_t pixelStride = nhwc ? 3U : 1U;
        const std::size_t channelStride = nhwc ? 1U : plane;
        float* const target = state_->inputHost[slot].data();
        for (std::uint32_t y = 0; y < shape_.inputHeight; ++y) {
            const std::uint8_t* const row =
                mapped.value().data + static_cast<std::size_t>(y) *
                    mapped.value().rowStride;
            for (std::uint32_t x = 0; x < shape_.inputWidth; ++x) {
                const std::uint8_t* const pixel = row + x * pixelBytes;
                const bool valid =
                    !gated || pixel[3] >= kValidAlphaThreshold;
                float* const packed = target +
                    (static_cast<std::size_t>(y) * shape_.inputWidth + x) *
                        pixelStride;
                for (std::size_t logical = 0; logical < 3U; ++logical) {
                    const std::size_t component = platforms::host::channelIndex(
                        request.input.channels, logical);
                    packed[logical * channelStride] = valid
                        ? static_cast<float>(pixel[component])
                        : 0.0F;
                }
            }
        }
    }

    // 数组按张量下标摆位，每项也带自己的 index：两者不一致时运行时以哪个为准
    // 没有文档保证，所以两边都对。
    std::array<rknn_input, 2> tensors{};
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const std::uint32_t index = state_->inputIndex[slot];
        rknn_input& tensor = tensors[index];
        tensor.index = index;
        tensor.buf = state_->inputHost[slot].data();
        tensor.size = static_cast<std::uint32_t>(state_->inputElements *
                                                 sizeof(float));
        tensor.type = RKNN_TENSOR_FLOAT32;
        tensor.fmt = state_->inputFormat[slot];
        // **保留模型里融合的输入归一化。** 喂的是 [0,255] 的原始像素值，
        // 均值/方差由编译进模型的那一层做——pass_through=1 会把这一层跳过，
        // 而那不会报错，只会让模型吃到没归一化的输入。
        tensor.pass_through = 0;
    }
    if (const int code = rknn_inputs_set(state_->handle, 2U, tensors.data());
        code != RKNN_SUCC) {
        return failure("inputs_set", code);
    }
    if (const int code = rknn_run(state_->handle, nullptr); code != RKNN_SUCC) {
        return failure("run", code);
    }

    // ## 输出按半精度位型接回来
    //
    // `want_float = 1` 也能工作（量过：两种取法给出逐位相同的结果）。这里用
    // `want_float = 0` 是为了与被替换的遗留实现走**同一条取法**——等价性对照
    // 要证明的就是"换了适配器结果不变"，取法不同会让那条对照多一个变量。
    // 顺带也省掉一次 FP16 → FP32 → 存储的往返。
    std::array<rknn_output, 2> results{};
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const std::uint32_t index = state_->outputIndex[slot];
        rknn_output& result = results[index];
        result.index = index;
        result.is_prealloc = 1;
        result.want_float = 0;
        result.buf = state_->outputHost[slot].data();
        result.size = static_cast<std::uint32_t>(state_->outputElements *
                                                 sizeof(std::uint16_t));
    }
    if (const int code =
            rknn_outputs_get(state_->handle, 2U, results.data(), nullptr);
        code != RKNN_SUCC) {
        return failure("outputs_get", code);
    }
    // 从这里往下每一条返回都要先归还输出缓冲。漏掉不会报错，只会让 RKNN 的
    // 内部缓冲一直挂着，慢慢耗尽——所以用一个作用域守卫，而不是逐条补。
    struct OutputsLease {
        rknn_context handle;
        std::array<rknn_output, 2>& results;
        bool held = true;
        ~OutputsLease() {
            if (held) rknn_outputs_release(handle, 2U, results.data());
        }
        int release() {
            held = false;
            return rknn_outputs_release(handle, 2U, results.data());
        }
    } lease{state_->handle, results};

    std::vector<ResourceLease> published;
    published.reserve(outputs.size());
    for (unsigned slot = 0; slot < 2U; ++slot) {
        const rknn_output& result = results[state_->outputIndex[slot]];
        // 预分配的缓冲被运行时换掉时，继续读 outputHost 就是读上一帧。
        if (result.buf != state_->outputHost[slot].data() ||
            result.size !=
                state_->outputElements * sizeof(std::uint16_t)) {
            return makeError(domain::platform, ErrorCode::invalidFormat,
                             "RKNN 返回了另一块输出缓冲");
        }
        // 非有限值在半精度里是指数位全 1。解码之后再用 isfinite 判也行，
        // 但那要先把 NaN 搬进浮点寄存器，位型判等价且更直接。
        for (std::uint16_t bits : state_->outputHost[slot]) {
            if ((bits & 0x7C00U) == 0x7C00U) {
                return makeError(domain::platform, ErrorCode::invalidFormat,
                                 "RKNN 的输出里有非有限值");
            }
        }

        auto target = access_->mapOutput(outputs[slot], request.output);
        if (!target) return std::move(target).error();
        auto mapped = target.value()->plane(0U);
        if (!mapped) return std::move(mapped).error();

        // **NCHW → 交错 rg。** 模型给的是两个分开的平面（先整张 x 分量、再
        // 整张 y 分量），而 `ChannelOrder::rg` 的面是交错的。直接 memcpy 会让
        // 上半张图的两个分量都变成 x、下半张都变成 y——图像看起来还"有内容"，
        // 所以这一步错了不会崩，只会让流场整体失真。
        const std::size_t flowPlane =
            static_cast<std::size_t>(shape_.outputHeight) * shape_.outputWidth;
        const std::uint16_t* const source = state_->outputHost[slot].data();
        for (std::uint32_t y = 0; y < shape_.outputHeight; ++y) {
            auto* const row = reinterpret_cast<float*>(
                mapped.value().data +
                static_cast<std::size_t>(y) * mapped.value().rowStride);
            for (std::uint32_t x = 0; x < shape_.outputWidth; ++x) {
                const std::size_t at =
                    static_cast<std::size_t>(y) * shape_.outputWidth + x;
                row[x * 2U] = decodeBinary16(source[at]);
                row[x * 2U + 1U] = decodeBinary16(source[flowPlane + at]);
            }
        }
        target.value().reset();
        // RKNN 的 run 是同步的：返回时输出已经在主机内存里，所以立即就绪的
        // Completion 是**真的**。改成异步提交的那天这里必须换成真正的完成信号。
        auto leased = std::move(outputs[slot]).publish(immediateCompletion());
        if (!leased) return std::move(leased).error();
        published.push_back(std::move(leased).value());
    }

    if (const int code = lease.release(); code != RKNN_SUCC) {
        return failure("outputs_release", code);
    }
    ++inferences_;
    return published;
}

}  // namespace pano::platforms::rockchip
