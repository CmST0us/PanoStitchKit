#pragma once

// Core ML 上的模型执行。**这一层不认识任何厂商的资源格式。**
//
// 它做的事很窄：把一组（指纹已锁定的）资源文件解出来、装成一个 .mlmodelc、
// 按声明的张量契约校验模型描述、然后用 float32 的 multiarray 跑一次同步预测。
//
// ## 为什么资源解码由调用方注入
//
// 提取出来的模型资源是**数据**，但它的封装格式属于产出它的那个产品——那是配方
// 的知识，不是平台的。让这一层认识某一家的格式，等于把"用 Core ML 跑模型"与
// "读 DJI Studio 1.2.11 的资源包"绑在一起，而下一个产品版本换了格式就要改平台层。
//
// ## 为什么三个模型合并成一份实现
//
// 迁进来之前，NNBackbone / NNFlow / PostProcesser 各有一份近 150 行的 ObjC++，
// 三份只在**名字与形状**上不同：指纹校验、解码、写 scratch、缓存、加载、
// 描述校验、strided 回读，全都是同一段。三份代码会各自漂移，而漂移的地方正好是
// 最难看出来的那些（某一份忘了检查 stride，某一份漏了非有限值）。所以这里把
// 机制收成一份，模型变成一张**表**。
//
// ## 描述校验不是可选的
//
// 模型描述与声明的张量契约对不上时 `open()` 失败，而不是"先跑跑看"。形状不符时
// Core ML 不一定报错——它可能按自己的形状解释那块内存，给出一张几何错位的输出，
// 而那不会崩。

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::platforms::apple {

// Core ML 的计算单元策略。**必须显式给**：数值一致性是策略相关的，
// 一个默认值会让"这份证据是在哪种策略下取的"变得不可知。
enum class CoreMlComputeUnits : std::uint8_t {
    cpuOnly = 0,
    cpuAndGpu = 1,
    all = 2,
    cpuAndNeuralEngine = 3,
};

// 张量的元素类型。
//
// 输入一律以 float 交给这一层；`float16` 说的是**模型声明的类型**。输出是
// float16 时这一层解半精度再交出来——调用方拿到的始终是 float，位型的事不该
// 泄到它那边。
//
// 为什么要有这个字段：ordinary 的 AI 重叠模型输出的就是 float16，而
// HighPrecision 的三个模型全是 float32。写死 float32 的话第二个消费者接不上，
// 而"描述对不上"在 Core ML 那边不一定报错——它可能按自己的类型解释那块内存。
enum class CoreMlDataType : std::uint8_t { float32, float16 };

// 一路张量的名字与形状。形状是**逐维**的，密集行主序。
struct CoreMlTensor {
    std::string name;
    std::vector<std::size_t> shape;
    CoreMlDataType type = CoreMlDataType::float32;

    std::size_t elementCount() const noexcept {
        std::size_t count = 1;
        for (std::size_t size : shape) count *= size;
        return count;
    }
};

// Borrowed output, valid only during the synchronous reader callback. Readers
// must validate logical values as finite; padding is not part of the tensor.
struct CoreMlOutputView {
    const void *data = nullptr;
    const CoreMlTensor *tensor = nullptr;
    std::span<const std::size_t> strides;
    Result<std::vector<float>> copy() const;
};
using CoreMlOutputReader = std::function<Result<std::vector<float>>(const CoreMlOutputView &)>;

// 一个要解出来的资源文件：包内相对路径，加上它的 SHA-256。
//
// 指纹是**对源文件**的，不是对解出来的内容——先验证再解码，这样一个被换掉的
// 文件在进解码器之前就被拦住。
struct CoreMlResource {
    std::string path;
    std::string sha256;
};

// 资源解码器。拿到的是已经通过指纹校验的原始字节。
using CoreMlResourceDecoder =
    std::function<Result<std::vector<std::uint8_t>>(
        std::span<const std::uint8_t>)>;

struct CoreMlModelRequest {
    // 含 `<path>.eng.enc` 的目录。**必须是绝对路径**：相对路径的含义取决于
    // 谁在什么目录下跑，而那不是模型身份的一部分。
    std::string directory;
    // 解出来的 .mlmodelc 目录名。它只影响诊断与缓存键的可读性。
    std::string packageName;
    std::vector<CoreMlResource> resources;
    std::vector<CoreMlTensor> inputs;
    std::vector<CoreMlTensor> outputs;
    CoreMlComputeUnits units = CoreMlComputeUnits::all;
};

// 这台机器上有没有可用的 Core ML。
bool coreMlAvailable() noexcept;

class CoreMlModel {
public:
    static Result<std::unique_ptr<CoreMlModel>> open(
        const CoreMlModelRequest& request,
        const CoreMlResourceDecoder& decoder);

    ~CoreMlModel();
    CoreMlModel(const CoreMlModel&) = delete;
    CoreMlModel& operator=(const CoreMlModel&) = delete;

    // 跑一次同步预测。输入按 `request.inputs` 的顺序给，输出按
    // `request.outputs` 的顺序回。
    //
    // **输入只接 float32 的模型张量。** float16 的输入要先在这一层做转换，
    // 而那需要一块中间缓冲与它的生存期约定——没有消费者之前不摆那个壳子。
    //
    // **调用必须串行。** Core ML 的同步预测持有调用方的存储，所以输入跨度必须
    // 在返回之前一直有效——这一条由"同步"保证，但并发调用同一个实例不在契约内。
    Result<std::vector<std::vector<float>>> predict(std::span<const std::span<const float>> inputs,
                                                    const CoreMlOutputReader &reader = {}) const;

    std::size_t predictionCount() const noexcept;

private:
    struct State;
    explicit CoreMlModel(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::apple
