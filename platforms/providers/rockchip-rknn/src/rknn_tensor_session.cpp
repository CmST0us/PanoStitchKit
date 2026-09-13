// 按名字取张量的 RKNN 会话与链。只在有 librknnrt 的平台编译。
//
// 抬头的理由写在 `rknn_tensor_session.hpp` 里。

#include "pano/platforms/rockchip/rknn_tensor_session.hpp"

#include <rknn_api.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <system_error>
#include <utility>

#include "pano/platforms/rockchip/rknn_custom_ops.hpp"

namespace pano::platforms::rockchip {
namespace {

Error failure(const char* operation, int code) {
    return makeError(domain::platform, ErrorCode::ioError,
                     std::string{"RKNN "} + operation + " 失败：" +
                         std::to_string(code));
}

Error badModel(std::string what) {
    return makeError(domain::platform, ErrorCode::invalidFormat,
                     "RKNN 模型不满足这一层的要求：" + std::move(what));
}

// 逻辑形状：4 维且产物里是 NHWC 时，`[N,H,W,C]` 还原成 `[N,C,H,W]`。
// 尾部的零维要丢掉——标量输入在产物里是 `dims=[1,0,0,0]`，照抄会得到 0 个元素。
RknnTensorInfo describe(const rknn_tensor_attr& attr) {
    RknnTensorInfo info;
    info.name = attr.name;
    info.elements = attr.n_elems;
    std::vector<std::size_t> dims;
    for (std::uint32_t index = 0; index < attr.n_dims; ++index) {
        dims.push_back(attr.dims[index]);
    }
    while (dims.size() > 1U && dims.back() == 0U) dims.pop_back();
    if (dims.size() == 4U && attr.fmt == RKNN_TENSOR_NHWC) {
        info.packedNhwc = true;
        info.shape = {dims[0], dims[3], dims[1], dims[2]};
    } else {
        info.shape = std::move(dims);
    }
    return info;
}

// 逻辑 NCHW → 产物里的 NHWC。
void packNhwc(std::span<const float> source, const RknnTensorInfo& info,
              std::vector<float>& into) {
    const std::size_t batch = info.shape[0];
    const std::size_t channels = info.shape[1];
    const std::size_t height = info.shape[2];
    const std::size_t width = info.shape[3];
    into.resize(source.size());
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t y = 0; y < height; ++y) {
                const float* line =
                    source.data() + ((n * channels + c) * height + y) * width;
                for (std::size_t x = 0; x < width; ++x) {
                    into[((n * height + y) * width + x) * channels + c] = line[x];
                }
            }
        }
    }
}

void unpackNhwc(std::span<const float> source, const RknnTensorInfo& info,
                std::vector<float>& into) {
    const std::size_t batch = info.shape[0];
    const std::size_t channels = info.shape[1];
    const std::size_t height = info.shape[2];
    const std::size_t width = info.shape[3];
    into.resize(source.size());
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t y = 0; y < height; ++y) {
                float* line = into.data() + ((n * channels + c) * height + y) * width;
                for (std::size_t x = 0; x < width; ++x) {
                    line[x] = source[((n * height + y) * width + x) * channels + c];
                }
            }
        }
    }
}

}  // namespace

struct RknnTensorSession::State {
    rknn_context handle = 0;
    bool initialized = false;
    std::vector<unsigned char> model;
    std::vector<RknnTensorInfo> inputs;
    std::vector<RknnTensorInfo> outputs;
    std::vector<rknn_tensor_format> inputFormat;
    std::vector<std::vector<float>> inputStaging;
    std::vector<bool> inputSet;
    std::vector<std::vector<float>> outputRaw;
    std::vector<std::vector<float>> outputLogical;
    bool ran = false;

    ~State() {
        if (initialized) rknn_destroy(handle);
    }
};

RknnTensorSession::RknnTensorSession(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

RknnTensorSession::~RknnTensorSession() = default;

Result<std::unique_ptr<RknnTensorSession>> RknnTensorSession::open(
    const std::string& modelPath, std::uintmax_t maxBytes) {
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
    if (size == 0U || size > maxBytes) {
        return makeError(domain::platform, ErrorCode::invalidFormat,
                         "模型文件为空或超过上限：" + modelPath);
    }
    auto state = std::make_unique<State>();
    state->model.resize(static_cast<std::size_t>(size));
    std::ifstream stream(modelPath, std::ios::binary);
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
    // 与 `RknnInference` 同一条理由：无条件注册（在不含该算子的模型上注册被接受，
    // 板子上量过），不需要先问模型用了哪些算子。
    if (auto status = registerGridSampleCustomOp(
            static_cast<std::uint64_t>(state->handle));
        !status) {
        return status.error();
    }
    rknn_input_output_num counts{};
    if (const int code = rknn_query(state->handle, RKNN_QUERY_IN_OUT_NUM, &counts,
                                    sizeof(counts));
        code != RKNN_SUCC) {
        return failure("in/out num query", code);
    }
    if (counts.n_input == 0U || counts.n_output == 0U) {
        return badModel("至少要有一进一出");
    }
    for (std::uint32_t index = 0; index < counts.n_input; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        if (const int code = rknn_query(state->handle, RKNN_QUERY_INPUT_ATTR,
                                        &attr, sizeof(attr));
            code != RKNN_SUCC) {
            return failure("input attr query", code);
        }
        if (std::memchr(attr.name, '\0', sizeof(attr.name)) == nullptr) {
            return badModel("输入张量的名字没有终止符");
        }
        state->inputs.push_back(describe(attr));
        state->inputFormat.push_back(attr.fmt);
    }
    for (std::uint32_t index = 0; index < counts.n_output; ++index) {
        rknn_tensor_attr attr{};
        attr.index = index;
        if (const int code = rknn_query(state->handle, RKNN_QUERY_OUTPUT_ATTR,
                                        &attr, sizeof(attr));
            code != RKNN_SUCC) {
            return failure("output attr query", code);
        }
        if (std::memchr(attr.name, '\0', sizeof(attr.name)) == nullptr) {
            return badModel("输出张量的名字没有终止符");
        }
        state->outputs.push_back(describe(attr));
    }
    state->inputStaging.resize(state->inputs.size());
    state->inputSet.assign(state->inputs.size(), false);
    state->outputRaw.resize(state->outputs.size());
    state->outputLogical.resize(state->outputs.size());
    for (std::size_t index = 0; index < state->outputs.size(); ++index) {
        state->outputRaw[index].assign(state->outputs[index].elements, 0.0F);
        state->outputLogical[index].assign(state->outputs[index].elements, 0.0F);
    }
    return std::unique_ptr<RknnTensorSession>{
        new RknnTensorSession{std::move(state)}};
}

std::span<const RknnTensorInfo> RknnTensorSession::inputs() const noexcept {
    return state_->inputs;
}

std::span<const RknnTensorInfo> RknnTensorSession::outputs() const noexcept {
    return state_->outputs;
}

Status RknnTensorSession::setInput(std::string_view name,
                                  std::span<const float> values) {
    for (std::size_t index = 0; index < state_->inputs.size(); ++index) {
        const RknnTensorInfo& info = state_->inputs[index];
        if (info.name != name) continue;
        if (values.size() != info.elements) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "输入 " + info.name + " 的元素数不符：给了 " +
                                 std::to_string(values.size()) + "，要 " +
                                 std::to_string(info.elements));
        }
        if (info.packedNhwc) {
            packNhwc(values, info, state_->inputStaging[index]);
        } else {
            state_->inputStaging[index].assign(values.begin(), values.end());
        }
        state_->inputSet[index] = true;
        return {};
    }
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "这个模型里没有叫 " + std::string{name} + " 的输入");
}

Status RknnTensorSession::run() {
    for (std::size_t index = 0; index < state_->inputs.size(); ++index) {
        if (!state_->inputSet[index]) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "输入 " + state_->inputs[index].name +
                                 " 还没设过；少设一路不会报错，只会让模型吃到全零");
        }
    }
    std::vector<rknn_input> tensors(state_->inputs.size());
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        tensors[index].index = static_cast<std::uint32_t>(index);
        tensors[index].buf = state_->inputStaging[index].data();
        tensors[index].size = static_cast<std::uint32_t>(
            state_->inputStaging[index].size() * sizeof(float));
        tensors[index].type = RKNN_TENSOR_FLOAT32;
        // **按产物声明的布局报**，而字节已经按它排好了（见头文件）。
        tensors[index].fmt = state_->inputFormat[index];
        tensors[index].pass_through = 0;
    }
    if (const int code = rknn_inputs_set(
            state_->handle, static_cast<std::uint32_t>(tensors.size()),
            tensors.data());
        code != RKNN_SUCC) {
        return failure("inputs_set", code);
    }
    if (const int code = rknn_run(state_->handle, nullptr); code != RKNN_SUCC) {
        return failure("run", code);
    }
    std::vector<rknn_output> results(state_->outputs.size());
    for (std::size_t index = 0; index < results.size(); ++index) {
        results[index].index = static_cast<std::uint32_t>(index);
        results[index].is_prealloc = 1;
        results[index].want_float = 1;
        results[index].buf = state_->outputRaw[index].data();
        results[index].size = static_cast<std::uint32_t>(
            state_->outputRaw[index].size() * sizeof(float));
    }
    if (const int code = rknn_outputs_get(
            state_->handle, static_cast<std::uint32_t>(results.size()),
            results.data(), nullptr);
        code != RKNN_SUCC) {
        return failure("outputs_get", code);
    }
    rknn_outputs_release(state_->handle,
                         static_cast<std::uint32_t>(results.size()),
                         results.data());
    for (std::size_t index = 0; index < state_->outputs.size(); ++index) {
        const RknnTensorInfo& info = state_->outputs[index];
        if (info.packedNhwc) {
            unpackNhwc(state_->outputRaw[index], info,
                       state_->outputLogical[index]);
        } else {
            state_->outputLogical[index] = state_->outputRaw[index];
        }
    }
    state_->ran = true;
    return {};
}

Result<std::span<const float>> RknnTensorSession::output(
    std::string_view name) const {
    if (!state_->ran) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "还没跑过，取不到输出");
    }
    for (std::size_t index = 0; index < state_->outputs.size(); ++index) {
        if (state_->outputs[index].name == name) {
            return std::span<const float>{state_->outputLogical[index]};
        }
    }
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "这个模型里没有叫 " + std::string{name} + " 的输出");
}

// 主机上那一段注意力。**用 double 累加**：留在 NPU 上是 fp16，而这一块的误差会被坐标的
// 臂长放大成光流误差（0.4046 px 对 0.0144 px，板子实测）。见头文件。
Status computeHostAttention(const RknnHostAttention& rule,
                           const std::filesystem::path& directory,
                           std::span<const float> left,
                           std::span<const float> right,
                           std::vector<float>& into) {
    const std::size_t rows = rule.rows;
    const std::size_t channels = rule.channels;
    const std::size_t components = rule.components;
    if (left.size() != channels * rows || right.size() != channels * rows) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "注意力 " + rule.result + " 的输入元素数与声明的不符");
    }
    const auto read = [&](const std::string& file, std::vector<float>& into) {
        std::ifstream stream(directory / file, std::ios::binary | std::ios::ate);
        if (!stream) return false;
        const auto bytes = static_cast<std::size_t>(stream.tellg());
        if (bytes != rows * components * sizeof(float)) return false;
        stream.seekg(0);
        into.resize(rows * components);
        return static_cast<bool>(
            stream.read(reinterpret_cast<char*>(into.data()),
                        static_cast<std::streamsize>(bytes)));
    };
    std::vector<float> value;
    std::vector<float> grid;
    if (!read(rule.valueFile, value) || !read(rule.gridFile, grid)) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "注意力 " + rule.result + " 的常量读不出来（" +
                             rule.valueFile + " / " + rule.gridFile + "）");
    }
    into.assign(rows * components, 0.0F);
    std::vector<double> logits(rows, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        double largest = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < rows; ++j) {
            double total = 0.0;
            for (std::size_t c = 0; c < channels; ++c) {
                total += static_cast<double>(left[c * rows + i]) *
                    static_cast<double>(right[c * rows + j]);
            }
            logits[j] = total * static_cast<double>(rule.scale);
            largest = std::max(largest, logits[j]);
        }
        // 减最大值再 exp：softmax 的标准做法，避免 exp 溢出。
        double sum = 0.0;
        for (std::size_t j = 0; j < rows; ++j) {
            logits[j] = std::exp(logits[j] - largest);
            sum += logits[j];
        }
        for (std::size_t component = 0; component < components; ++component) {
            double weighted = 0.0;
            for (std::size_t j = 0; j < rows; ++j) {
                weighted += logits[j] *
                    static_cast<double>(value[j * components + component]);
            }
            into[i * components + component] = static_cast<float>(
                weighted / sum -
                static_cast<double>(grid[i * components + component]));
        }
    }
    return {};
}

struct RknnTensorChain::State {
    RknnChainManifest manifest;
    std::filesystem::path directory;
    std::vector<std::unique_ptr<RknnTensorSession>> sessions;
    std::vector<RknnTensorInfo> inputs;
    std::vector<RknnTensorInfo> outputs;
    std::map<std::string, std::vector<float>> pool;
    std::size_t ran = 0;
};

RknnTensorChain::RknnTensorChain(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

RknnTensorChain::~RknnTensorChain() = default;

Result<std::unique_ptr<RknnTensorChain>> RknnTensorChain::open(
    const std::string& manifestPath, const std::string& directory) {
    std::ifstream stream(manifestPath);
    if (!stream) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "读不到清单：" + manifestPath);
    }
    std::ostringstream text;
    text << stream.rdbuf();
    auto manifest = parseChainManifest(text.str());
    if (!manifest) {
        return Result<std::unique_ptr<RknnTensorChain>>{std::move(manifest).error()};
    }
    auto state = std::make_unique<State>();
    state->manifest = std::move(manifest).value();
    state->directory = directory;
    for (const std::string& file : state->manifest.segments) {
        auto session = RknnTensorSession::open(
            (std::filesystem::path{directory} / file).string());
        if (!session) {
            return Result<std::unique_ptr<RknnTensorChain>>{
                std::move(session).error()};
        }
        state->sessions.push_back(std::move(session).value());
    }
    // 链的输入 = 各段的输入里，不由任何一段产出、也不由任何一次排列产出的那些。
    std::vector<std::string> produced;
    for (const auto& session : state->sessions) {
        for (const RknnTensorInfo& info : session->outputs()) {
            produced.push_back(info.name);
        }
    }
    for (const RknnRowPermutation& rule : state->manifest.permutations) {
        produced.push_back(rule.result);
    }
    for (const RknnHostAttention& rule : state->manifest.attentions) {
        produced.push_back(rule.result);
    }
    for (const auto& session : state->sessions) {
        for (const RknnTensorInfo& info : session->inputs()) {
            const bool known =
                std::find(produced.begin(), produced.end(), info.name) !=
                produced.end();
            const bool listed =
                std::any_of(state->inputs.begin(), state->inputs.end(),
                            [&](const RknnTensorInfo& entry) {
                                return entry.name == info.name;
                            });
            if (!known && !listed) state->inputs.push_back(info);
        }
    }
    for (const RknnTensorInfo& info : state->sessions.back()->outputs()) {
        state->outputs.push_back(info);
    }
    return std::unique_ptr<RknnTensorChain>{new RknnTensorChain{std::move(state)}};
}

std::span<const RknnTensorInfo> RknnTensorChain::inputs() const noexcept {
    return state_->inputs;
}

std::span<const RknnTensorInfo> RknnTensorChain::outputs() const noexcept {
    return state_->outputs;
}

Status RknnTensorChain::setInput(std::string_view name,
                                std::span<const float> values) {
    for (const RknnTensorInfo& info : state_->inputs) {
        if (info.name != name) continue;
        if (values.size() != info.elements) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "链的输入 " + info.name + " 的元素数不符");
        }
        state_->pool[info.name].assign(values.begin(), values.end());
        return {};
    }
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "这条链没有叫 " + std::string{name} + " 的输入");
}

Status RknnTensorChain::run() {
    state_->ran = 0;
    for (const RknnTensorInfo& info : state_->inputs) {
        if (!state_->pool.contains(info.name)) {
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "链的输入 " + info.name + " 还没设过");
        }
    }
    for (const auto& session : state_->sessions) {
        for (const RknnTensorInfo& info : session->inputs()) {
            const auto entry = state_->pool.find(info.name);
            if (entry == state_->pool.end()) {
                return makeError(domain::platform, ErrorCode::notReady,
                                 "第 " + std::to_string(state_->ran + 1U) +
                                     " 段要的 " + info.name +
                                     " 还没有人产出——清单的顺序不对");
            }
            if (auto status = session->setInput(info.name, entry->second);
                !status) {
                return status;
            }
        }
        if (auto status = session->run(); !status) return status;
        for (const RknnTensorInfo& info : session->outputs()) {
            auto value = session->output(info.name);
            if (!value) return value.error();
            state_->pool[info.name].assign(value.value().begin(),
                                           value.value().end());
            // 这一段刚产出的张量里，有谁是某次排列的源就立刻做那次排列。
            for (const RknnRowPermutation& rule : state_->manifest.permutations) {
                if (rule.source != info.name) continue;
                const auto& from = state_->pool[info.name];
                if (rule.rows * rule.stride != from.size()) {
                    return makeError(domain::platform, ErrorCode::invalidFormat,
                                     "排列 " + rule.source +
                                         " 声明的行数×每行元素数与张量不符");
                }
                std::vector<float>& to = state_->pool[rule.result];
                to.resize(from.size());
                std::size_t at = 0;
                for (const auto& [start, count] : rule.blocks) {
                    std::copy_n(from.begin() +
                                    static_cast<std::ptrdiff_t>(start * rule.stride),
                                count * rule.stride,
                                to.begin() + static_cast<std::ptrdiff_t>(at));
                    at += count * rule.stride;
                }
            }
        }
        // 两路输入都到齐的注意力就地算掉。
        for (const RknnHostAttention& rule : state_->manifest.attentions) {
            if (state_->pool.contains(rule.result)) continue;
            const auto left = state_->pool.find(rule.left);
            const auto right = state_->pool.find(rule.right);
            if (left == state_->pool.end() || right == state_->pool.end()) continue;
            if (auto status = computeHostAttention(
                    rule, state_->directory, left->second, right->second,
                    state_->pool[rule.result]);
                !status) {
                return status;
            }
        }
        ++state_->ran;
    }
    return {};
}

Result<std::span<const float>> RknnTensorChain::output(
    std::string_view name) const {
    const auto entry = state_->pool.find(std::string{name});
    if (entry == state_->pool.end()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "这条链没有产出叫 " + std::string{name} + " 的张量");
    }
    return std::span<const float>{entry->second};
}

std::size_t RknnTensorChain::segmentsRun() const noexcept { return state_->ran; }

}  // namespace pano::platforms::rockchip
