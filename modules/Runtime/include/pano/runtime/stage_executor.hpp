#pragma once

// 按已冻结的计划**真的执行**每一个 stage。
//
// 在它之前，`PanoramaSession::tryReceive()` 只做三件事：按计划里最后一个 stage
// 的描述分配一张输出面、发布、提交——**没有任何 provider 被调用过**，返回的那张
// 面里是未初始化的字节。计划编译出来了，但没有任何东西执行它。
//
// ## 职责边界：运行时管"在哪儿、什么时候"，配方管"是什么"
//
// 运行时不知道 `studio1211.pano_rect` 需要一张 remap 表、一个网格尺寸、一段
// 参数字节——那是配方的知识。反过来，配方也不该知道计划把这个 stage 排到了哪个
// provider、哪块设备、预算还剩多少。
//
// 所以每个 stage 有一个 **binding**：配方实现它，每帧回答"这一步的请求与输入
// 是什么"；运行时负责解析 provider、按计划分配输出、按序执行、把失败如实报出来。
//
// ## 用名字解析 provider，不用能力+设备
//
// `PlannedStage::provider` 是编译阶段在诸多候选里**选定的那一个**。按能力+设备
// 去找会在同一设备注册了两个同能力 provider 时取到先注册的那个——那样执行的就
// 不是计划里写的实现，而且不会有任何报错。

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <span>
#include <unordered_map>
#include <vector>

#include "pano/contracts/buffer.hpp"
#include "pano/contracts/device_services.hpp"
#include "pano/contracts/image.hpp"
#include "pano/contracts/media.hpp"
#include "pano/platform/device_services.hpp"
#include "pano/platform/upload.hpp"
#include "pano/platform/registry.hpp"
#include "pano/runtime/execution_plan.hpp"
#include "pano/runtime/frame_set.hpp"

namespace pano {

// 一个 stage 本帧的输入。三路与 `ComputeProviding::submit` 一一对应。
struct StageInputs {
    std::vector<ImageSurface> images;
    std::vector<BufferSurface> buffers;
    std::vector<std::byte> parameters;
};

// 到目前为止每个 stage 的输出。
//
// 这里曾经只给"上一个 stage 的输出"，而那**只够用一次**：AI 合成要的是
// PanoRect 的两张 MRT（隔了三步）加上模型的两张流场（上一步）。只给上一个的
// 话配方只能自己把看过的东西偷偷存下来，于是"这一步的输入是什么"这件事就从
// 绑定里消失了，散进各个绑定对象的成员里。
//
// 按 `StageID` 取，取不到返回**空跨度**——调用方据此如实报错，而不是拿到
// "第 0 个 stage 的输出"。
class StageOutputs {
public:
    std::span<const ImageSurface> of(StageID stage) const;
    // 上一个跑完的 stage 的输出。第一个 stage 拿到空跨度。
    std::span<const ImageSurface> previous() const;

    // Frame-owned recipe data, pinned with the continuation across pipeline stages.
    std::shared_ptr<const void> attachment(const void* key) const {
        auto it=attachments_.find(key); return it==attachments_.end()?nullptr:it->second;
    }
    void attach(const void* key,std::shared_ptr<const void> value) const { attachments_[key]=std::move(value); }

    // 执行器用。配方侧只读。
    void record(StageID stage, std::vector<ImageSurface> produced);

private:
    std::unordered_map<std::uint64_t, std::vector<ImageSurface>> byStage_;
    std::vector<ImageSurface> previous_;
    mutable std::unordered_map<const void*,std::shared_ptr<const void>> attachments_;
};

// 配方为一个 stage 提供的每帧绑定。
//
// `produced` 是到目前为止每个 stage 的输出。把它交给绑定而不是由执行器自动
// 接上，是因为**接法不唯一**：Cylinder 要的是两眼原图加上 AI seam，不是
// "上一步的输出"。自动接会在多输入的地方悄悄接错。
class StageBinding {
public:
    virtual ~StageBinding() = default;

    // 本帧这个 stage 的输入。
    //
    // **绑定不声明请求。** 请求的形状（kernel 名、各路输入的数量、参数字节数、
    // 输出描述与张数）来自计划里的探针——那是编译期用来筛候选的同一份事实。
    // 让绑定再声明一遍，就等于给同一件事留了两份可以分叉的事实，而分叉的那一
    // 刻两边都"看起来对"。
    //
    // `frames` 是本帧的全部观测。按 `CameraID` 取，不要按下标——
    // `FrameSet::observation()` 缺该路时返回 nullptr 而不是"第 0 路"，
    // 正是为了不让少一只眼变成静默地用错一只眼。
    virtual Result<StageInputs> bind(const FrameSet& frames,
                                     const StageOutputs& produced) = 0;
};

// 一个 stage 本帧花了多久。
//
// **不是"可选的性能诊断"。** 调度要做的第一件事是知道时间花在哪儿：哪一步在
// 等设备、哪一步在等主机搬运、哪一步根本不该落在这个 provider 上。没有它的话
// "这一帧慢了"只能表现为整帧的总时长，而那句话对任何决定都没有用。
//
// 记录的是**墙钟**，因为要回答的是"这一帧的时间去哪儿了"。两次
// `steady_clock::now()` 对一个 stage 来说可以忽略不计——8K 的一步是毫秒量级。
struct StageTiming {
    StageID stage;
    std::string name;
    // provider 的注册名。同一个 stage 在两次编译里可能落到不同实现上，
    // 只记 stage 名的话那两次的耗时看起来就是同一件事在波动。
    std::string provider;
    double milliseconds = 0.0;
};

// 执行一条线性计划。
//
// 目前执行 `computeProviding` 与 `imageProcessing` 两种 stage。推理与编解码
// 各有自己的输入形状，逐个接入而不是先摆一个空壳——**声明了却没有实现的能力
// 会被误当成"能用"**，这个项目已经在能力标识上栽过一次。
// Move-only continuation pins prefix surfaces and single-use inference preparation.
struct PreparedExecution {
    const ExecutionPlan* plan = nullptr;
    FrameID frame;
    StageOutputs produced;
    struct TransferredImage {
        ImageSurface source, destination;
        BackendDeviceID device;
    };
    // One-frame cache, owned by this continuation across prepare/resume. It is
    // released on completion or failure, never reused across frames or seeks.
    std::vector<TransferredImage> transferredImages;
    std::size_t next = 0, dispatched = 0;
    std::uint64_t transferredBytes = 0;
    std::vector<StageTiming> prefixTimings;
    std::optional<StageInputs> inputs;
    std::unique_ptr<InferencePreparation> preparation;
    struct PreparedCompute {
        std::string provider;
        std::unique_ptr<ComputePreparation> state;
    };
    std::vector<PreparedCompute> computePreparations;
};
class StageExecutor {
public:
    // 每台设备一份资源服务。
    //
    // 输出面从**这个 stage 所在设备**的分配器里取。只有一份服务时所有输出都
    // 来自同一个域，于是 GPU 的 stage 会拿到一张主机内存的面——provider 只能
    // 拒绝，新链上就不存在能跑的 GPU 路径。见 `DeviceServicesSet` 的抬头。
    StageExecutor(const ExecutionPlan& plan, const ProviderRegistry& registry,
                  DeviceServicesSet services);

    // 单设备的简写。计划里的每个 stage 都必须在这台设备上；不在时
    // `run()` 会如实失败，而不是从这一份里分出别的域的面。
    StageExecutor(const ExecutionPlan& plan, const ProviderRegistry& registry,
                  BackendDeviceID device,
                  std::shared_ptr<DeviceResourceServices> services)
        : StageExecutor(plan, registry,
                        DeviceServicesSet{device, std::move(services)}) {}

    // 绑定一个 stage。每个 computeProviding 的 stage 都必须绑定；漏绑在
    // `run()` 时如实失败，而不是跳过那一步。
    Status bindStage(StageID stage, std::shared_ptr<StageBinding> binding);

    // 跑完整条链，返回最后一个 stage 的全部输出面。
    Result<std::vector<ImageSurface>> run(const FrameSet& frames);

    Result<std::unique_ptr<PreparedExecution>> prepareUntil(
        const FrameSet& frames, std::size_t inferenceIndex);
    Result<std::vector<ImageSurface>> resume(const FrameSet& frames,
        std::unique_ptr<PreparedExecution> prepared);
    std::unique_ptr<StageExecutor> withRegistry(const ProviderRegistry& registry) const;

    // 实际派发了多少次，**累计**。
    //
    // 它与计划里的 stage 数不一定相等，而那有两种完全不同的原因：编解码那两种
    // stage 由会话驱动（**设计**），或者循环漏了一步（**缺陷**）。只有这一个
    // 数字的话两者分不开，"少跑了一步不该只表现为结果不对"这句话就落不了地。
    // 所以另有 `executableStageCount()`。
    std::size_t dispatchCount() const noexcept { return dispatches_; }

    // 这条计划里**由本执行器负责**的 stage 数：compute、固定功能 2D、推理。
    //
    // 一次成功的 `run()` 必须正好派发这么多次；不等时 `run()` 返回
    // internalError 而不是一个"看起来成功"的结果。
    std::size_t executableStageCount() const noexcept;

    // 最近一次 `run()` 里每个 stage 的耗时，按执行顺序。
    //
    // 失败的那一次也留着已经跑完的那几步——**失败时的耗时恰恰是最要紧的那份**，
    // 它说明中止发生在哪一步之后。
    const std::vector<StageTiming>& timings() const noexcept {
        return timings_;
    }

    // 这一趟跨域搬了多少字节。**累计**，与 `dispatchCount()` 同类。
    //
    // 它不是可选的性能诊断：跨域是这条链最大的单项开销（产品计划上每帧几百 MB），
    // 而计划里那份 `transfers()` 是**编译期的预算**，不是实测。两者不符说明执行
    // 与计划分叉了。
    std::uint64_t transferredBytes() const noexcept;

private:
    Result<std::vector<ImageSurface>> runRange(const FrameSet&, PreparedExecution&,
                                              std::optional<std::size_t> prepareAt);
    // 跨域搬运。按需建（第一次遇到不同域的输入时），因为单域的计划一次都不需要。
    Result<DomainTransfer*> transfer();
    // 这两个域之间是不是原生共享（判据取自计划）。见实现处的注释。
    bool nativelyShared(ResourceDomainID source, ResourceDomainID target) const;

    const ExecutionPlan* plan_;
    const ProviderRegistry* registry_;
    DeviceServicesSet services_;
    std::optional<DomainTransfer> transfer_;
    std::unordered_map<std::uint64_t, std::shared_ptr<StageBinding>> bindings_;
    std::vector<StageTiming> timings_;
    std::size_t dispatches_ = 0;
    std::uint64_t preparedTransferBytes_ = 0;
};

}  // namespace pano
