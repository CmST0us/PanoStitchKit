#pragma once

// 公共用例层。
//
// 一条清晰的路径：Context → Asset + Composition → PreparedComposition →
// Session。每一步的失败都是可处理的返回值，成功构造的对象已经满足不变量，
// 不存在"已构造但未初始化"的中间态。

#include <memory>
#include <optional>
#include <vector>

#include "pano/contracts/camera.hpp"
#include "pano/contracts/device_services.hpp"
#include "pano/kit/composition.hpp"
#include "pano/platform/catalog.hpp"
#include "pano/runtime/frame_joiner.hpp"
#include "pano/runtime/session.hpp"
#include "pano/runtime/stage_executor.hpp"

namespace pano {

// 采集内容与其相机装配。由 Importer 提供，只读。
class Asset {
public:
    Asset() = default;
    Asset(CaptureDescriptor capture, CameraRig rig)
        : capture_(std::move(capture)), rig_(std::move(rig)) {}

    const CaptureDescriptor& capture() const noexcept { return capture_; }
    const CameraRig& rig() const noexcept { return rig_; }
    bool valid() const noexcept {
        return capture_.valid() && rig_.cameraCount() != 0;
    }

private:
    CaptureDescriptor capture_;
    CameraRig rig_;
};

// 一次执行的结果。持有输出租约：长期保留会消耗计划中的 output credit，
// 这是明确的背压，不是暗中复制像素。
//
// `outputs` 是最后一个 stage 的**全部**输出面；`output` 是其中第一张，
// 留给只要一张的调用方。多输出的 stage（PanoRect 的两张 MRT）不能只交一张。
struct FrameResult {
    FrameID frame;
    ImageSurface output;
    std::vector<ImageSurface> outputs;
};

// 有序的单生产者会话。
//
// 同一 session 的 submit 必须按序；调用线程可以变化。取消与进度查询允许
// 从其他线程调用。
class PanoramaSession {
public:
    PanoramaSession(ClipID clip, Epoch epoch, std::vector<CameraID> cameras,
                    std::shared_ptr<DeviceResourceServices> services,
                    ExecutionPlan plan, const ProviderRegistry& registry);

    // 绑定一个 stage。**每个 stage 都必须绑定，否则 tryReceive 会失败。**
    //
    // 会话不替调用方猜绑定：`tryReceive()` 曾经在没有任何绑定的情况下返回一张
    // 刚分配的面当作"结果"——那张面里是未初始化的字节，而所有会话测试都过，
    // 因为它们断言的是状态机，没人问过结果里有没有东西。
    Status bindStage(StageID stage, std::shared_ptr<StageBinding> binding);

    // 提交一路观测。满载时返回 wouldBlock —— 等 credit 后重试，
    // 不要在调用方无界缓存。
    Status submit(CameraObservation observation);

    // 取一帧已完成的结果。尚未就绪时返回 nullopt。
    Result<std::optional<FrameResult>> tryReceive();

    // 输入结束：停止预取，排空在途，然后进入 completed。
    Status finish();
    Status cancel();

    SessionState state() const noexcept { return coordinator_.state(); }
    std::uint64_t acceptedCount() const noexcept {
        return coordinator_.acceptedCount();
    }
    std::uint64_t committedCount() const noexcept {
        return coordinator_.committedCount();
    }
    const ExecutionPlan& plan() const noexcept { return plan_; }
    const Error* failure() const noexcept { return coordinator_.failure(); }

private:
    FrameJoiner joiner_;
    SessionCoordinator coordinator_;
    std::shared_ptr<DeviceResourceServices> services_;
    ExecutionPlan plan_;
    StageExecutor executor_;
    // 已配对但尚未提交给执行器的帧。
    std::vector<FrameSet> ready_;
};

// 已解析并冻结的计划。它已经完成能力协商与预算预留，因此创建会话不会
// 再失败于"缺能力"。
class PreparedComposition {
public:
    PreparedComposition(Asset asset, Composition composition,
                        ExecutionPlan plan,
                        std::shared_ptr<DeviceResourceServices> services,
                        const ProviderRegistry& registry);

    const ExecutionPlan& plan() const noexcept { return plan_; }
    const Composition& composition() const noexcept { return composition_; }

    Result<std::unique_ptr<PanoramaSession>> makeFrameSession(
        Epoch epoch = Epoch{1}) const;

private:
    Asset asset_;
    Composition composition_;
    ExecutionPlan plan_;
    std::shared_ptr<DeviceResourceServices> services_;
    const ProviderRegistry* registry_;
};

// 明确创建的设备资源域，不是进程全局单例。
class Context {
public:
    Context(const DeviceCatalog& catalog, const ProviderRegistry& registry,
            ResourceInterop& interop,
            std::shared_ptr<DeviceResourceServices> services);

    // 六步计划编译在这里发生。失败时给出可解释的诊断，而不是一个空指针。
    Result<PreparedComposition> prepare(const Asset& asset,
                                        const Composition& composition,
                                        const StageGraph& graph);

    const PlanFailure& lastFailure() const noexcept {
        return compiler_.lastFailure();
    }

private:
    CapabilityGraph graph_;
    PlanCompiler compiler_;
    std::shared_ptr<DeviceResourceServices> services_;
    // 执行期要按**名字**取用 provider，所以注册表必须活到会话结束。
    // 能力图只回答"谁在哪儿提供了什么"，拿不到实例。
    const ProviderRegistry* registry_;
};

}  // namespace pano
