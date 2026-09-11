#pragma once

// GPU 侧的 BGRA8Unorm 帧、它的有界池，以及与 host 之间的搬运。
//
// ## 池为什么是有界的，以及为什么槽满时失败
//
// 这些纹理是 storage private 的 GPU 资源，下游可能还在采样。池满时**失败闭合**：
// 既不覆盖仍在使用的纹理，也不临时扩容。
//
// 两个替代做法都更糟。覆盖会让一个仍被采样的纹理变成另一帧的内容——不报错，
// 只是画面错。临时扩容会把"下游没有及时释放"从一个可见的错误变成静默的内存
// 增长，等发现时已经是几百 MB。
//
// 槽的空闲判定是 **lease 的引用计数为 1**，即只有池自己持有。拿到 frame 的人
// 只要还留着它，那个槽就不会被回收。
//
// ## 搬运的行对齐是**保守的**，而且在实测设备上不承重
//
// host ↔ 纹理经共享 staging buffer，行跨度按
// `max(256, minimumLinearTextureAlignmentForPixelFormat:)` 补齐——与旧实现逐字
// 一致。但这条规则的实际分量要说清楚，否则后来的人会以为它承重：
//
//   · Apple M1 Max 上这个查询对 BGRA8Unorm / RGBA16Float / R8Unorm **一律返回
//     16**，恒小于 256 的下限。也就是说在这台机器上查询是死代码，永远是 256。
//   · 反向验证把跨度改成完全不对齐的行长（宽 50 时是 200 字节），上传再读回
//     **仍然逐字节相同**。所以 256 这个下限在这台设备上也不承重。
//
// 原因大概是这个查询描述的是 `newTextureWithDescriptor:offset:bytesPerRow:`
// 建**线性纹理**时的约束，而这里做的是 buffer ↔ 纹理的 blit，后者的要求宽松
// 得多（只要求是像素大小的整数倍）。旧实现把前者的约束套在了后者上。
//
// 保留这个写法是因为迁移期的规则是逐字搬运，而且它是安全的方向。**但"对齐更严
// 的设备上会错位"是一条未验证的推测**——手边只有 M1 Max，无从证伪。
//
// ## 读回不返回拥有内存的图像类型
//
// 与 GLES 侧的 `transfer.hpp` 同一条理由：流水线里这些纹理本该留在 GPU 上，
// 读回只在对照与调试时发生，内存从哪来由调用方决定。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal {

// 池里的一张 BGRA8Unorm 纹理。持有 lease；析构后槽才可能被回收。
class NativeBgraFrame {
public:
    NativeBgraFrame() = default;

    void* texture() const noexcept { return texture_; }
    std::size_t width() const noexcept { return width_; }
    std::size_t height() const noexcept { return height_; }
    bool valid() const noexcept { return texture_ != nullptr && lease_ != nullptr; }

private:
    friend class NativeBgraPool;
    void* texture_ = nullptr;
    std::size_t width_ = 0;
    std::size_t height_ = 0;
    std::shared_ptr<void> lease_;
};

class NativeBgraPool {
public:
    // 不持有上下文，只引用它。上下文的生存期覆盖池。
    explicit NativeBgraPool(MetalContext& context) noexcept;
    ~NativeBgraPool();
    NativeBgraPool(NativeBgraPool&&) noexcept;
    NativeBgraPool& operator=(NativeBgraPool&&) noexcept;
    NativeBgraPool(const NativeBgraPool&) = delete;
    NativeBgraPool& operator=(const NativeBgraPool&) = delete;

    // 容量**只能在取出第一张之前**设定。中途改容量会让"槽满"的含义在一次运行
    // 里前后不同，那种时序相关的错误极难复现。
    //
    // 这里接受 1..64，比旧实现宽：`MetalGpuSession::setNativeBgraPoolCapacity`
    // 只接受 3 或 4。那不是设备约束，是**流水线的策略**——三槽够一条 MRT 加一个
    // 在途帧，四槽留给更深的重排。策略属于会话外观（尚未迁移，见 ROADMAP 里
    // "整份搬过去等于重建那个单体"），不属于这个 provider 原语。
    //
    // 换句话说这是一处**有意的拓宽**，不是漏掉了校验。会话外观迁过来时要把
    // {3, 4} 的限制带上；在那之前，直接用这个池的调用方自己负责选容量。
    Status setCapacity(std::size_t capacity);
    std::size_t capacity() const noexcept;
    // 已创建的槽数，以及其中被调用方持有的数量。
    std::size_t slotCount() const noexcept;
    std::size_t inUseCount() const noexcept;

    // 取一张**未初始化**的纹理。尺寸相同的空闲槽优先复用；没有相同尺寸时复用
    // 任一空闲槽并重建纹理；全部占用且已达容量时返回 outOfBounds。
    Result<NativeBgraFrame> acquire(std::size_t width, std::size_t height);

    // 释放全部槽。仍被持有的 frame 之后会变成悬垂——只在上下文销毁前调用。
    void clear() noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// 传输计数。两个方向分开记：一次多余的读回与一次多余的上传在性能上的含义
// 不同，合并成一个数字就看不出是哪边。
struct NativeTransferCounters {
    std::size_t bgraReadbacks = 0;
    std::size_t bgraUploads = 0;
};

// 把纹理按 BGRA8 读回调用方给的缓冲。
Status readBackNativeBgra(MetalContext& context, MetalResourceCache& cache,
                          const NativeBgraFrame& frame,
                          std::span<std::uint8_t> destination,
                          std::size_t destinationRowStride,
                          NativeTransferCounters& counters);

// 把 host 的 BGRA8 上传成池里的一张纹理。
Result<NativeBgraFrame> uploadNativeBgra(MetalContext& context,
                                         MetalResourceCache& cache,
                                         NativeBgraPool& pool,
                                         std::span<const std::uint8_t> source,
                                         std::size_t width, std::size_t height,
                                         std::size_t sourceRowStride,
                                         NativeTransferCounters& counters);

}  // namespace pano::platforms::metal
