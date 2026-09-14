#pragma once

// 公共用例层。
//
// 一条清晰的路径：Context → Asset + Composition → PreparedComposition →
// Session。每一步的失败都是可处理的返回值，成功构造的对象已经满足不变量，
// 不存在"已构造但未初始化"的中间态。

#include <deque>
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
    // 这一帧的呈现时间与时长，取自配好对的观测。
    //
    // **不是便利字段**：计划以编码结束时，编码器拿不到它只能按提交顺序编号，
    // 而那在丢帧或变帧率时立刻就错。它与 `DecodedPicture` 要解决的是同一个洞，
    // 只是在输出端。
    MediaTime presentationTime;
    MediaTime duration;
};

// 有序的单生产者会话。
//
// 同一 session 的 submit 必须按序；调用线程可以变化。取消与进度查询允许
// 从其他线程调用。
class PanoramaSession {
public:
    // 注册表**按值**传入：会话拥有它。
    //
    // 之前这里存的是 `const ProviderRegistry*`，于是所有会话共用同一份注册表，
    // 也就共用其中每一个 provider 实例——包括带跨帧状态的那几个。现在
    // `PreparedComposition::makeFrameSession()` 交进来的是
    // `instantiateForSession()` 造的那一份：共享的照旧，每会话的是这个会话
    // 自己的。
    PanoramaSession(ClipID clip, Epoch epoch, std::vector<CameraID> cameras,
                    DeviceServicesSet services, ExecutionPlan plan,
                    ProviderRegistry registry);

    ~PanoramaSession();

    // 在开好编解码器、绑定 stage 后启用。解码/配对独占一个工作线程，
    // 拼接与跨帧状态仍由调用线程顺序执行。固定上限：4 个压缩包（32 MiB）、
    // 2 对已解码帧，另加工作中的一个包及 provider 自身的重排序窗口。
    // 必须在首次提交之前调用；并发调用范围见下方说明。
    Status enableDecodePipeline();
    // Opt-in prefix/Backbone preparation on the decode worker. Call before enabling decode.
    Status enableInferencePrefetch();
    bool decodePipelineEnabled() const noexcept { return pipeline_ != nullptr; }
    // 启用后允许一个输入线程调用 submit(camera, sample)，与一个输出线程
    // 调用 tryReceive/tryReceiveSample 并行。finish/cancel/析构前须停止输入线程。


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

    // 这个会话的输出是**编码样本**吗。
    //
    // 与 `decodesInput()` 对称，由已冻结的计划决定：最后一个 stage 是
    // `videoEncoding` 时为真。不是两套并行的 API，是同一个会话的两种合法形态，
    // 由计划挑——会话构造时就能把错的那一口关掉。
    bool encodesOutput() const noexcept { return encodes_; }

    // 开输出编码器。**只在 `encodesOutput()` 为真时有效。**
    //
    // 与解码那边不同的是**只有一个**：输出是一条流。编码器持有这一路的分辨率、
    // 码率控制状态与重排序缓冲，所以重复开一次会把在途状态丢掉而不报错——
    // 要换参数就换会话。
    Status openEncoder(VideoEncoderRequest request);

    // 取一帧已完成的结果。尚未就绪时返回 nullopt。
    //
    // **只在 `encodesOutput()` 为假时有效。** 计划以编码结束时，调用方该取的是
    // 编码样本；取已拼好的帧会绕过计划里的编码 stage，而策略（禁用、偏好、
    // 拒绝主机搬运）恰恰只管得着计划里的东西。
    Result<std::optional<FrameResult>> tryReceive();

    // 取一个编码样本。**只在 `encodesOutput()` 为真时有效。**
    //
    // 它会在需要时先跑一帧：编码器要有输入才有输出。尚未就绪时返回 nullopt，
    // 那可能是"还没有配好对的帧"，也可能是"编码器还在攒重排序窗口"——两者对
    // 调用方是同一件事：等 credit 后再来。
    Result<std::optional<EncodedSample>> tryReceiveSample();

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

    // 这个会话自己的那一份注册表。
    //
    // **给宿主用来把配方内部的每会话对象接起来。** 每会话一个的 provider 实例是
    // `instantiateForSession()` 之后才存在的，而配方里有些东西必须与那个实例是
    // 同一份——OQ101 那七张逐列补偿表的交接口就是一例：分析在 AI 那个实例里做，
    // 表由柱面那一步的绑定取走。宿主从**这一份**里按名字取实例，向它要那个口；
    // 从别处新造一份不会报错，只会让柱面那一步每帧都说"没有可用的分析结果"。
    //
    // 只读：会话拥有注册表，宿主不该往里加东西——计划已经冻结了，之后加的候选
    // 没有任何 stage 会用到它。
    const ProviderRegistry& providers() const noexcept { return registry_; }

private:
    std::unique_ptr<ProviderRegistry> prefetchRegistry_;
    std::unique_ptr<StageExecutor> prefetchExecutor_;
    std::optional<std::size_t> prefetchIndex_;
    std::unique_ptr<PreparedExecution> readyPreparation_;
    struct DecodePipeline;
    std::unique_ptr<DecodePipeline> pipeline_;
    FrameJoiner joiner_;
    SessionCoordinator coordinator_;
    DeviceServicesSet services_;
    ExecutionPlan plan_;
    // **必须声明在 executor_ 之前**：执行器持有指向它的指针，而成员按声明顺序
    // 构造。反过来写的话执行器会拿到一个还没构造完的注册表。
    ProviderRegistry registry_;
    StageExecutor executor_;
    // 计划是不是从解码开始。构造时定下，之后不变。
    bool decodes_ = false;
    bool inputStarted_ = false;
    // 计划里那个解码 stage 选中的 provider 名。按名字取工厂，理由同执行器。
    std::string decoderProvider_;
    // 每路相机一个解码器。
    std::map<CameraID, std::unique_ptr<VideoDecoding>> decoders_;
    // 每路已经宣告过的格式。**第一次 formatChanged 是初次宣告，不是变化**
    // ——解码器在交出第一帧之前必然报一次，那时它才第一次知道格式。
    std::map<CameraID, ImageDescriptor> announcedFormats_;
    // 计划是不是以编码结束。构造时定下，之后不变。
    bool encodes_ = false;
    // 计划里那个编码 stage 选中的 provider 名。
    std::string encoderProvider_;
    // 输出编码器。只有一个——输出是一条流。
    std::unique_ptr<VideoEncoding> encoder_;
    // 已经排空过编码器了。排空之后不再接受新帧。
    bool encoderDrained_ = false;
    // `finish()` 为了完成排空会自己把管道推到底——它必须**把取出来的东西留下**，
    // 而不是丢掉。
    //
    // 这两个队列是补出来的，而缺它们的后果是每一次导出都**少最后几帧**：
    // `finish()` 原先在两条排空循环里调 `tryReceiveSample()` / `tryReceive()`
    // 然后只看"有没有"、把值扔掉。编码器重排序窗口里的那几帧、以及
    // `endOfStream()` 之后配对器才配出来的那一帧，就此消失。而丢帧**不报错**：
    // 文件是合法的，只是短了。真码流那一趟（`assembly.oq101_transcode`）四帧进去
    // 只出来两个样本，就是这么撞上的。
    std::deque<EncodedSample> finishedSamples_;
    std::deque<FrameResult> finishedFrames_;
    // 已配对但尚未提交给执行器的帧。
    std::vector<FrameSet> ready_;
    // 已经跑完但编码器当时满了的那一帧。**留着它**：丢掉就是白跑一整帧，
    // 而重跑会让有跨帧状态的 provider 多走一次历史。
    std::optional<FrameResult> pendingPicture_;

    // 跑一帧并提交给协调器。两个取口共用它——各写一份的话"跑一帧"这件事会有
    // 两处可以分叉的实现。
    Result<std::optional<FrameResult>> runFrame();
    // `tryReceiveSample()` 的下半截：只问编码器，不看 `finishedSamples_`。
    // `finish()` 用它，否则它会把自己刚停下的那些又取一遍，永远排不干。
    Result<std::optional<EncodedSample>> receiveSampleFromEncoder();
    // 把某一路解码器已经解出来的帧全部喂进配对器。`submit(camera, sample)` 与
    // `finish()` 都用它——后者在 drain 之后用，否则最后几帧永远出不来。
    Status pumpDecoder(CameraID camera);
    Status decodeSample(CameraID camera, EncodedSample sample);
    Status acceptObservation(CameraObservation observation);
};

// 已解析并冻结的计划。它已经完成能力协商与预算预留，因此创建会话不会
// 再失败于"缺能力"。
class PreparedComposition {
public:
    PreparedComposition(Asset asset, Composition composition,
                        ExecutionPlan plan, DeviceServicesSet services,
                        const ProviderRegistry& registry);

    const ExecutionPlan& plan() const noexcept { return plan_; }
    const Composition& composition() const noexcept { return composition_; }

    Result<std::unique_ptr<PanoramaSession>> makeFrameSession(
        Epoch epoch = Epoch{1}) const;

private:
    Asset asset_;
    Composition composition_;
    ExecutionPlan plan_;
    DeviceServicesSet services_;
    const ProviderRegistry* registry_;
};

// 明确创建的设备资源域，不是进程全局单例。
class Context {
public:
    // 每台设备一份资源服务。GPU 的 stage 要从它自己域里的分配器取输出面，
    // 见 `DeviceServicesSet` 的抬头。
    Context(const DeviceCatalog& catalog, const ProviderRegistry& registry,
            ResourceInterop& interop, DeviceServicesSet services);

    // 单设备的简写。计划里的每个 stage 都必须落在这台设备上。
    Context(const DeviceCatalog& catalog, const ProviderRegistry& registry,
            ResourceInterop& interop, BackendDeviceID device,
            std::shared_ptr<DeviceResourceServices> services)
        : Context(catalog, registry, interop,
                  DeviceServicesSet{device, std::move(services)}) {}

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
    DeviceServicesSet services_;
    // 执行期要按**名字**取用 provider，所以注册表必须活到会话结束。
    // 能力图只回答"谁在哪儿提供了什么"，拿不到实例。
    const ProviderRegistry* registry_;
};

}  // namespace pano
