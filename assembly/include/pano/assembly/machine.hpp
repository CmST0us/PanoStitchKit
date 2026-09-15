#pragma once
#include "pano/interop/dmabuf/resource_pool.hpp"

// 组合根：把这台机器上**真的有**的后端装成一套可用的 `Context`。
//
// ## 为什么必须有这一层，而且必须在这里
//
// 架构的每一层都刻意不认识别的层：配方不认识 provider，provider 不认识配方，
// 运行时不认识两者。这是对的——但那意味着**没有任何一层能把它们装起来**。
// 在此之前，唯一装得起来的地方是测试文件：于是"新架构能跑"这句话只对测试成立。
//
// 它依赖 `platforms/` 与 `plugins/` 两边，所以它不能住在其中任何一边
// （`platforms/` 不许依赖 `plugins/`）。`assembly/` 是唯一允许同时依赖两者的地方，
// 这也正是"组合根"的定义。
//
// ## 它只装**不需要外部素材**的那些
//
// 编解码、RGA、GPU 的 kernel 派发、资源服务、跨域协商——这些只需要机器本身。
// 需要模型权重或算法资源根的（RKNN、Core ML、配方的模型）由
// `pano/assembly/studio1211.hpp` 在这之上登记：让 Machine 认识资源根，就等于让
// "这台机器有什么"与"这次导出用哪份素材"这两件事纠缠在一起。
//
// ## 每一条"没装"都要说得出原因
//
// `report()` 是这一层的主要产出，不是调试辅助。一条链跑不起来时，第一个问题总是
// "少了哪个后端、为什么"——而"没有 GPU"与"有 GPU 但缺 EGL 扩展"是完全不同的下一步。

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pano/kit/session.hpp"
#include "pano/platform/catalog.hpp"
#include "pano/platform/device_services.hpp"
#include "pano/platform/upload.hpp"
#include "pano/interop/dmabuf/adopted.hpp"
#include "pano/platform/registry.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/apple/video_codec.hpp"
#include "pano/platforms/metal/resource_pool.hpp"

namespace pano::assembly {

struct BackendReport {
    // 形如 "gpu.gles"、"codec.mpp"。稳定标识，出现在诊断里。
    std::string id;
    bool available = false;
    // 可用时是设备名或版本，不可用时是**原因**。空串是缺陷，不是"没什么可说的"。
    std::string detail;
};

struct MachineOptions {
    // 0 表示不限。主机与设备分开：它们是两个池。
    std::uint64_t hostBudgetBytes = 0;
    std::uint64_t deviceBudgetBytes = 0;

    // 显式关掉某个后端。**这不是调试开关**：P3 出口门的负面路径（没有 GPU、
    // 没有 RGA、没有 DMA-BUF）要能从这里关，而不是靠找一台缺那样东西的机器。
    bool enableGpu = true;
    bool enableRga = true;
    bool enableDmaBuf = true;
    bool enableHardwareCodec = true;
    // Apple provider registration only; unsupported platforms reject non-default tuning.
    platforms::apple::AppleEncoderPolicy appleEncoderPolicy;
};

class Machine {
public:
    // 探测这台机器。**它不会因为缺某个后端而失败**——缺什么写在 `report()` 里。
    // 只有主机域也装不起来才是失败，而那意味着连内存都分配不出来。
    static Result<std::unique_ptr<Machine>> probe(MachineOptions options = {});
    ~Machine();
    Machine(const Machine&) = delete;
    Machine& operator=(const Machine&) = delete;

    const DeviceCatalog& catalog() const noexcept;
    // 非 const：配方层要往里登记自己的 provider。
    ProviderRegistry& registry() noexcept;
    const ProviderRegistry& registry() const noexcept;
    const DeviceServicesSet& services() const noexcept;
    ResourceInterop& interop() noexcept;
    const std::vector<BackendReport>& report() const noexcept;

    // 主机域一定有。
    BackendDeviceID hostDevice() const noexcept;
    // GPU 与 DMA-BUF 可能没有——`std::optional` 而不是一个哨兵值：哨兵值会被当成
    // 一台真实设备传下去，而那要到分配输出面时才失败。
    std::optional<BackendDeviceID> gpuDevice() const noexcept;
    std::optional<BackendDeviceID> dmaBufDevice() const noexcept;

    // 供配方层登记自己的 provider 用。没有对应后端时为空。
    const std::shared_ptr<ResourceAccess>& hostAccess() const noexcept;
    // DMA-BUF 那两样。配方层的 GLES 适配要 `ImageSource` 才收得下解码器的帧。
    const std::shared_ptr<interop::dmabuf::DmaBufResourcePool>& dmaBufPool() const noexcept;
    const std::shared_ptr<interop::dmabuf::ImageSource>& dmaBufSource()
        const noexcept;

    // GPU 侧那一套按平台不同，所以两个平台的类型都列着——用不到的那一半在对应平台
    // 上是空的。**这个类型是公开的**：配方层要拿上下文与池去造它自己的 kernel 派发，
    // 而把它藏起来就等于让配方层没法用 GPU。
    struct GpuHandles {
        platforms::metal::MetalContext metal;
        std::shared_ptr<platforms::metal::MetalResourcePool> metalPool;
        platforms::gles::GlesContext gles;
        std::shared_ptr<platforms::gles::GlesResourcePool> glesPool;
        bool usingMetal = false;
        bool usingGles = false;
    };
    // 没有可用 GPU 时为空。
    GpuHandles* gpu() noexcept;
    const GpuHandles* gpu() const noexcept;

    // 造一个 `Context`。**Machine 必须活得比它久**：`Context` 持有指向
    // catalog / registry / interop 的指针。
    Context makeContext();

    // 造一个往某台设备上传的 `DomainUploader`。
    //
    // **暂存域是哪一个由这一层说**，不由调用方说：上传必须先落到主机域再进目标域
    // （`ResourceAccess::uploadFromHost` 的源必须在 host 域），而"这台机器的主机
    // 设备是哪一个"正是组合根知道的事。调用方自己拼 `DomainUploader::create` 也
    // 行，但那就要它认识设备号。
    //
    // 目标设备没有登记映射口时**如实失败**。GPU 不可用时 `gpuDevice()` 为空，
    // 那时连设备号都拿不到，所以这里不会静默退回主机域。
    Result<DomainUploader> uploaderFor(BackendDeviceID device) const;

    // 一行一个后端，供日志与诊断。
    std::string describe() const;

    // 往报告里追加一条。配方层用它记自己那几个 provider 的去向——报告是这一层的
    // 主要产出，把它只留给 `probe()` 会让"配方为什么没装上"无处可写。
    void noteBackend(std::string id, bool available, std::string detail);

private:
    struct State;
    explicit Machine(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace pano::assembly
