#pragma once

// OQ101 Main10 一条链的**几何解析**：把调用方给的选项与素材事实解成一组
// 固定尺寸，或者给出拒绝的理由。
//
// 它不碰像素、不碰设备、不解析容器。元数据由调用方先取出来（见
// `Oq101MetadataFacts`）——配方不认识 MP4，这条在 ViewHold 的构造里已经立过。
//
// ## 这一层的全部价值是**拒绝**
//
// 解析出来的尺寸互相咬合：seam 几何要能整除出 AI 光流的宽度、seam 高度不能
// 超过半幅、高精度只支持三种全景宽度。任何一条不成立时必须当场失败，而不是
// 解出一组"看起来合理"的尺寸——那些尺寸会一路传到 GPU 的 dispatch 参数里，
// 在那儿表现为画面错位而不是错误码。
//
// ## 几组尺寸彼此独立，不要互相推导
//
//   * **中间圆柱固定 3840×2160**，与最终全景尺寸无关；
//   * **seam 的投影宽度跟着单眼输入宽**，不跟着输出视口——8K 的眼可以出 4K 全景；
//   * **AI 光流高度固定 48**，宽度由 seam 几何整除得到。
//
// 把其中任意一组按另一组缩放，都会在某些分辨率上恰好对得上、在另一些上错位。

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

enum class Oq101ComputeBackend : std::uint8_t { metal, cpu, openglEs };

enum class Oq101InferenceBackend : std::uint8_t {
    platformDefault,
    openglEs,
    openglEsNativeFloat,
    mnnCpu,
    mnnVulkan,
    rknnFp16,
    rknnInt8,
};

// 与 DJI Studio 的产品语义对齐。AI flow 是内部算法分支，不是
// UI 的“普通”同义词，因此必须显式选它。
enum class Oq101StitchMode : std::uint8_t {
    traditionalFlow,
    aiFlow,
    highPrecision,
};

struct Oq101Requirements {
    // 单颗鱼眼的尺寸。输出宽高同时为 0 时解析成 2*inputWidth × inputHeight；
    // **只给其中一项会被拒绝**——那多半是调用方漏填，而不是想要某种默认。
    std::size_t inputWidth = 0;
    std::size_t inputHeight = 0;
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;

    // 默认就是 DJI Studio UI 的“普通/光流拼接”。
    Oq101StitchMode stitchMode = Oq101StitchMode::traditionalFlow;
    Oq101ComputeBackend computeBackend = Oq101ComputeBackend::metal;
    Oq101InferenceBackend inferenceBackend = Oq101InferenceBackend::platformDefault;

    // 算法资源根必须显式给出：没有默认搜索路径。
    std::string resourceRoot;
    // 只有对应的推理后端才需要。
    std::string mnnModel;
    std::string rknnModel;

    // 可选的性能取舍：只降低 AI 重叠区的分辨率，全景与视频帧不受影响。
    // 0 表示沿用源几何；其余取值只接受 960 / 1920 / 3840 / 7680。
    std::size_t seamWidth = 0;
    // Optional square processing raster after decode. Source dimensions and
    // normalized calibration UVs remain unchanged; caller must resize both eyes.
    // Currently supported only by the ordinary GLES pipeline.
    std::size_t fisheyeSize = 0;
};

// 调用方从元数据里取出来的事实。配方只看这些，不看容器。
struct Oq101MetadataFacts {
    // 产品 schema 与名字必须成对匹配，见 `validateOq101Facts`。
    std::string productSchema;
    std::string productName;
    // 传感器尺寸必须与单眼输入尺寸一致——对不上说明选的素材与选项不是一套。
    std::size_t sensorWidth = 0;
    std::size_t sensorHeight = 0;
    // EIS 需要的标定与时序字段是否齐备。缺一不可，所以合成一个布尔即可；
    // 具体缺哪一个由取元数据的那一层报告。
    bool hasCalibration = false;
    bool hasImuFrames = false;
    bool hasEisTiming = false;
};

struct Oq101Configuration {
    // 与最终全景尺寸无关的固定中间圆柱。
    std::size_t cylinderWidth = 0;
    std::size_t cylinderHeight = 0;
    std::size_t inputWidth = 0;
    std::size_t inputHeight = 0;
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;
    std::size_t meshWidth = 0;
    std::size_t meshHeight = 0;
    // 跟着单眼输入宽，不跟着输出视口。
    std::size_t seamWidth = 0;
    std::size_t seamHeight = 0;
    std::size_t seamFirstRow = 0;
    std::size_t flowWidth = 0;
    std::size_t flowHeight = 0;
    bool highPrecision = false;
    bool traditionalFlow = false;
    Oq101ComputeBackend computeBackend = Oq101ComputeBackend::metal;
    Oq101InferenceBackend inferenceBackend = Oq101InferenceBackend::platformDefault;
};

// 这条配方**声明出来**的几何限制。
//
// 这两张表原先只以字面量的形式活在解析函数里。区别不是整洁：调用方需要在挑
// 尺寸之前就知道有哪些合法值，只在解析里拒绝的话它只能靠试，而"试出来的"与
// "契约允许的"是两回事——后者才是可以写进接口文档、可以被上层用来生成选项的
// 东西。解析用的就是这两张表，所以两者不会分叉。
struct Oq101Limits {
    // 显式重叠宽度的合法取值。0 永远合法，表示"沿用源几何"。
    std::span<const std::size_t> seamWidths;
    // 高精度链的全景宽度。普通链不受这张表约束。
    std::span<const std::size_t> highPrecisionOutputWidths;
    // 显式重叠宽度**只在这个后端上开放**。它是这条限制的一部分：一个合法的
    // 宽度配上别的后端仍然会被拒绝，而调用方看不到这一条就会以为是宽度不对。
    Oq101ComputeBackend seamWidthBackend = Oq101ComputeBackend::openglEs;
    // 高精度链**不接受**显式重叠宽度。同理：不写出来的话那次拒绝看起来像
    // 宽度不在表里。
    bool seamWidthAllowedWithHighPrecision = false;

    // 这条链允许的**设备内存预算上限**（字节）。
    //
    // ## 它是量出来的，不是拍的
    //
    // 计划自己会算 `reservedBytes()`（各 stage 的输出面字节加在途传输），而这条链
    // 在产品几何上的最坏情况是**可以直接量的**：8K 全景（7680×3840）加 3840² 的眼，
    // 一共 293.7 MiB——其中 225.0 MiB 是最后那张 RGBA16Float 全景，45.0 MiB 是
    // PanoRect 的两张 MRT，22.5 MiB 是拼好的 seam，AI 那三步合起来 1.3 MiB。
    // 6000 宽是 206.1 MiB，4K 是 125.0 MiB。`colorAdjust` 不改变这个数（七张补偿表
    // 是输入，不是输出面）。
    //
    // 上限取 **1 GiB**：约为最坏情况的 3.4 倍，留给两眼的输入面（P010 那条路每眼
    // 42 MiB，零拷贝那条路更小）、会话攥着的那一帧待编码结果，以及编码器自己的
    // 缓冲。在 16 GiB 的 RK3588 上这是 6%——足够宽松，又能拦住失控的计划
    // （比如有人声明 16K：那会超过它）。
    //
    // 它由 `test_oq101_limits` 对着实测的最坏情况核对，所以"量出来的最坏情况"与
    // "声明的上限"不会分叉。
    std::uint64_t deviceMemoryBudgetBytes = 1024ULL * 1024ULL * 1024ULL;
};

Oq101Limits oq101Limits() noexcept;

// 素材事实是否满足这条链的前置条件。
Status validateOq101Facts(const Oq101MetadataFacts& facts,
                          std::size_t inputWidth, std::size_t inputHeight);

// 解析几何。输入不自洽时失败，**不给近似值**。
//
// 返回的 requirements 是补全过的那一份（输出尺寸可能从 0 补成默认值），
// 调用方应当以它为准，而不是自己再算一遍。
struct Oq101Resolution {
    Oq101Requirements requirements;
    Oq101Configuration configuration;
};

Result<Oq101Resolution> resolveOq101Configuration(
    const Oq101Requirements& requested, const Oq101MetadataFacts& facts);

}  // namespace pano::recipes::studio1211
