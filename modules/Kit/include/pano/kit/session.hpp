#pragma once

// 公共用例层。
//
// 一条清晰的路径：Context → Asset + Composition → PreparedComposition →
// Session。每一步的失败都是可处理的返回值，成功构造的对象已经满足不变量，
// 不存在"已构造但未初始化"的中间态。

#include <map>
#include <memory>
#include <optional>
#include <string>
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

    // 这个会话是从**编码样本**开始的吗。
    //
    // 由已冻结的计划决定：第一个 stage 是 `videoDecoding` 时为真。这不是运行时
    // 的惊喜——`PreparedComposition` 在编译完计划的那一刻就知道答案，所以走错口
    // 的调用方拿到的是一条说得清的错误，而不是一帧错乱的画面。
    bool decodesInput() const noexcept { return decodes_; }

    // 为某一路相机开一个解码器。
    //
    // **只在 `decodesInput()` 为真时有效。** 解码器是每条流一个的有状态对象，
    // 所以每路相机各开一个——共用一个会把两条流的重排序缓冲与 EOS 状态混在
    // 一起，而那不会报错。
    //
    // 配置字节由调用方给：它是从容器里读出来的（HEVC 是 hvcC），会话不去猜。
    Status openDecoder(CameraID camera, VideoDecoderRequest request);

    // 提交一路观测。满载时返回 wouldBlock —— 等 credit 后重试，
    // 不要在调用方无界缓存。
    //
    // **只在 `decodesInput()` 为假时有效。** 计划从解码开始时，调用方该交的是
    // 编码样本；直接交已解码的帧会绕过计划里的解码 stage，而策略（禁用、偏好、
    // 拒绝主机搬运）恰恰只管得着计划里的东西。
    Status submit(CameraObservation observation);

    // 提交一路的编码样本。**只在 `decodesInput()` 为真时有效。**
    //
    // 解码器满载时返回 wouldBlock——那是背压信号，调用方等 credit 后重试。
    Status submit(CameraID camera, EncodedSample sample);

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
    // 计划是不是从解码开始。构造时定下，之后不变。
    bool decodes_ = false;
    // 计划里那个解码 stage 选中的 provider 名。按名字取工厂，理由同执行器。
    std::string decoderProvider_;
    const ProviderRegistry* registry_ = nullptr;
    // 每路相机一个解码器。
    std::map<CameraID, std::unique_ptr<VideoDecoding>> decoders_;
    // 每路已经宣告过的格式。**第一次 formatChanged 是初次宣告，不是变化**
    // ——解码器在交出第一帧之前必然报一次，那时它才第一次知道格式。
    std::map<CameraID, ImageDescriptor> announcedFormats_;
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
