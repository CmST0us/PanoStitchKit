#pragma once

// OQ101 这条链六个 stage 的**绑定**。
//
// 在这之前，绑定只存在于用例里（`test_oq101_execute.cpp` 与 `test_ai_stages.cpp`
// 各写了一份）。`buildOq101StageGraph()` 声明了图，`PlanCompiler` 编得出计划，
// `StageExecutor` 也跑得起来——但**配方外面的任何人都没法把这六步接上**，因为
// "这一步的输入是什么"这件事只写在测试文件里。所以"新架构不在产品路径上"不是
// 一句判断，是一个具体的缺件：图有、执行器有、中间那一层没有。
//
// ## 每帧变的与每片段变的分开
//
// * **每片段**：网格缓冲、遮罩、CPST 的七张补偿表、尺寸。它们在
//   `Oq101BindingResources` 里，构造一次。
// * **每帧**：rolling 网格的四个行区间。EIS 每帧都会更新它们，所以它们在
//   `Oq101FrameParameters` 里，由调用方在 `submit` 之前写一次。
//
// 把行区间也当成每片段的会让每一帧都用第一帧的增稳结果——**不报错**，画面看
// 起来只是增稳失效。反过来，把网格当成每帧的会让 8K 网格每帧重传一次。
//
// ## 绑定不声明请求
//
// kernel 名、各路输入的数量、参数字节数、输出描述都来自计划里的探针，那是编译
// 期用来筛候选的同一份事实。绑定只回答"输入是哪几张面"。

#include <cstdint>
#include <memory>
#include <vector>

#include "pano/platform/upload.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/oq101_geometry.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/recipes/studio1211/global_rotation.hpp"
#include "pano/runtime/stage_executor.hpp"

namespace pano::recipes::studio1211 {

// 每帧的姿态从哪来。
//
// **配方不认识容器。** `Oq101GeometryDriver` 收的是已经采好的切片姿态与温度读数，
// 而"哪一帧、哪个字段、怎么插值"是相机插件与组合根的事
// （`assembly/studio1211_geometry.hpp`）。所以这里只有一个口。
//
// ## 为什么每帧几何必须由绑定拉，而不是调用方在两次 submit 之间推
//
// 解码驱动的会话里，调用方**无从知道**执行器下一步要拼哪一帧：重排序缓冲在解码器
// 里，一次 `submit` 可能吐出零帧也可能吐出好几帧。"先写本帧参数、再取一帧"这个
// 用法只在调用方自己逐帧喂已解码观测时成立；`transportClip` 那条路上它根本不成立
// ——而那正是产品那条路。所以每帧的量由绑定按它手里的 `FrameSet` 去取。
class Oq101AttitudeSource {
public:
    virtual ~Oq101AttitudeSource() = default;

    // `sequence` 是会话内的帧序号（`FrameID::sequence`），从 0 开始严格递增。
    //
    // 取不到时**如实失败**：返回上一帧的姿态不会报错，只会让增稳停在那一帧，
    // 而那在成片上是一段忽然不稳的画面。
    virtual Result<Oq101FrameAttitudes> attitudesFor(std::uint64_t sequence) = 0;
};

// 把一侧网格送进某个域。
//
// 公开它是因为**每帧的网格有两条来路**：产品那条由绑定自己推进几何并上传，诊断
// 那条由组合根手工装（`assembly::uploadOq101FrameResources`）。两处各写一遍
// `elementStride` 与字节数就是留两份可以分叉的事实，而分叉那一刻缓冲的长度对不上
// ——报出来是"网格点数与声明的宽高不符"，指向的却是几何。
Result<BufferSurface> uploadPanoMeshSide(
    const DomainUploader& uploader,
    const std::vector<PanoMeshTexCoord>& points);

// 每片段固定的那一批。
struct Oq101BindingResources {
    // 两眼在 `FrameSet` 里的相机号。**按号取，不按下标**：少一只眼时
    // `FrameSet::observation()` 返回 nullptr，而按下标会静默地用错一路。
    //
    // **0 是"未指定"，不是"第一路"**（见 `Identifier::valid()`）。默认值原先是
    // 0/1，于是跟着默认走的调用方拿到的 rig 造不出来——`CameraDescriptor::valid()`
    // 拒绝 id 为 0 的相机，而那个失败发生在离这里很远的 `CameraRig::make`。
    CameraID masterCamera{1};
    CameraID slaveCamera{2};

    // PanoRect 的两块网格与两张遮罩。
    BufferSurface masterMesh;
    BufferSurface slaveMesh;
    ImageSurface masterMask;
    ImageSurface slaveMask;

    // Cylinder 的两块 texcoord 表。
    //
    // **在 OQ101 的产品路径上，它们与上面那对网格是同一份数据。** 旧实现把同一个
    // `rolling_mesh` 同时交给 PanoRect 与 Cylinder（`src/oq101_main10_stitcher.cpp`
    // 的 `render_views` 与 `render_final` 收的是同一个参数），两边都把它当
    // meshWidth×meshHeight 的 `PanoMeshTexCoord` 解释。
    //
    // 这里**仍然是两个字段**，因为两个 stage 各自声明自己的缓冲输入，而"这两路
    // 恰好相同"是配方这一版的事实，不是 kernel 契约的一部分。装配时把同一对面
    // 填进四个字段即可——`BufferSurface` 是可复制的只读租约。
    //
    // 早先这里写着"与 PanoRect 的网格不是同一对"。那是错的，而它的代价是让人去
    // 算第二份网格：8K 网格每帧一份，算出来的还与第一份逐位相同。
    BufferSurface masterTexcoord;
    BufferSurface slaveTexcoord;

    // colorAdjust 那条分支的七张逐列补偿表。**按那个顺序**——它是 kernel 的
    // 契约，换一换不会报错，只会让补偿加到别的通道上。
    //
    // **两条来路，互斥。** 给了 `compensationExchange` 时这七张由柱面那一步每帧
    // 自己装（分析结果来自 ai.compose 那一步的同一次分析，见
    // `ai_compensation.hpp`），这个字段留空；没给交接口时才用这里写死的七张——
    // 那是用例与单帧诊断的入口，产品路径上表是**每帧都变**的。
    std::vector<ImageSurface> compensationTables;

    // 本帧七张表的交接口，以及把它们送进柱面那一步所在域的上传口。
    //
    // 两个必须**成对**给：有交接口没上传口就装不出面，有上传口没交接口就没有
    // 数据。只给一个时 `valid()` 拒绝——那两种都不是"少一个便利字段"，而是
    // 每帧的颜色补偿整段失效，且不报错。
    //
    // 交接口必须是**这个会话自己的** `Studio1211AiCompute` 那一份，见
    // `Studio1211AiCompute::compensationTables()`。
    std::shared_ptr<CompensationTableExchange> compensationExchange;
    std::shared_ptr<const DomainUploader> compensationUploader;

    // 每帧的几何：网格、四个行区间与全局旋转矩阵。
    //
    // 给了这三样时，上面那两块网格与两块 texcoord 会被**每帧现算的**那一份顶掉，
    // `Oq101FrameParameters` 里的行区间与旋转矩阵也一样。见 `Oq101AttitudeSource`
    // 的抬头：产品那条路上调用方没法在两次 submit 之间插进来。
    //
    // 三样必须一起给。驱动是**有状态且串行**的，所以它是 shared_ptr 而不是值：
    // 两份绑定共用一条片段的驱动是对的，而复制一份会让两条时间轴各自滤温度。
    std::shared_ptr<Oq101GeometryDriver> geometry;
    std::shared_ptr<Oq101AttitudeSource> attitudes;
    std::shared_ptr<const DomainUploader> geometryUploader;

    bool valid() const noexcept;
};

// 每帧变的那一批。
struct Oq101FrameParameters {
    // rolling 网格的四个行区间。EIS 每帧更新。
    std::uint32_t masterRowBegin = 0;
    std::uint32_t masterRowEnd = 0;
    std::uint32_t slaveRowBegin = 0;
    std::uint32_t slaveRowEnd = 0;
    // 重叠比例，对应 `PanoRectPass::getOverlapRatio()`。
    float stitchWidth = 0.2F;
    // 传进来的网格已经是该帧最终网格。这个标志只把上游的事实带下来，
    // **不会**让 cylinder 再作用一次增稳。
    bool meshContainsIntraFrameStabilization = true;

    // CPST 的三个高度。见 `CylinderCpstKernelParameters`：源图高度**不能**从
    // 输入面推。只有 colorAdjust 那条分支用得到。
    std::int32_t cpstSourceHeight = 0;
    std::int32_t extAlphaHeight = 0;
    std::int32_t edgeExtAlphaHeight = 0;

    // 本帧的全局旋转矩阵，**行主序**。来自
    // `composeGlobalRotation(direction, eisAndHorizontal)`——也就是
    // `Oq101GeometryDriver` 每帧给出的那两个矩阵。
    //
    // 只有图里带全局旋转那一步时用得到。默认是单位矩阵，而**单位矩阵是一个合法
    // 但错的值**：它不报错，画面只是没有增稳。所以带了那一步就必须写它。
    GlobalRotation3 globalRotation;

    bool valid() const noexcept;
};

// 六个 stage 的绑定，以及把它们挂到执行器上的那一步。
//
// 每帧参数由**共享**的一份 `Oq101FrameParameters` 提供：六个绑定读的是同一份，
// 所以不可能出现"PanoRect 用了新的行区间而 Cylinder 用了旧的"——那种错位只会
// 表现成画面接缝错开一点。
class Oq101Bindings {
public:
    // `transcode` 必须与图的形态一致。为真时两眼从 P010 转换那一步的输出来，
    // 不从观测来——**给错这个标志不会报错**：给假而图是转码的，PanoRect 会收到
    // P010 观测，报出来是"两眼原图必须是 RGBA16Float"；给真而图不是转码的，
    // 挂绑定那一步就会失败（计划里没有那个 stage），那一条是对的。
    // 三个标志都必须与图的形态一致。给错不会报错——给假而图里有那一步，挂绑定时
    // 会失败（那是对的）；给真而图里没有，也会失败。
    //
    // `encodeInput` 必须与图的 `Oq101GraphOptions::encodeInput` 一致：出口那一步
    // 的 StageID 跟着它走，不一致时挂绑定会失败（计划里没有那个 stage）——那是对的。
    // `decodeOutput` 必须与图一致：零拷贝那条图里没有 P010 转换那一步，
    // PanoRect 因此直接收观测。给错了不会静默——PanoRect 的绑定会说
    // "P010 转换还没交出两只眼"，那句话指得出真正的原因。
    //
    // `seamStage` 是**重叠带由哪一步产出**。默认是这条链自己的 AI 合成；
    // `Oq101GraphOptions::externalSeam` 那种图里它是组合根插进去的那一步
    // （HighPrecision 的 blend），此时中间那四步的绑定**不挂**——图里也没有它们。
    // 两处必须同一个判据，否则挂绑定时会失败（而那句话是对的：图与绑定不是一套）。
    static Result<std::shared_ptr<Oq101Bindings>> create(
        const Oq101Configuration& configuration, Oq101BindingResources resources,
        bool colorAdjust = false, bool transcode = false,
        bool globalRotation = false,
        Oq101EncodeInput encodeInput = Oq101EncodeInput::p010,
        Oq101DecodeOutput decodeOutput = Oq101DecodeOutput::hostP010,
        StageID seamStage = kOq101AiComposeStage);

    // 最近一帧那份**现算的**几何。
    //
    // **诊断与对照用。** 成片上只看得出"两帧不同"，看不出旋转矩阵是哪一个——而
    // "用了调用方写的那一份而不是本帧算出来的"正是一处不报错的错法：画面仍然
    // 逐帧变（网格在动），只是没有增稳。所以这份快照存在，与几何驱动那边
    // `frameCount()` 是同一类东西。
    //
    // 没有接几何驱动、或者还没跑过一帧时 `valid` 为假。
    struct FrameGeometrySnapshot {
        bool valid = false;
        std::uint64_t sequence = 0;
        std::uint32_t masterRowBegin = 0;
        std::uint32_t masterRowEnd = 0;
        std::uint32_t slaveRowBegin = 0;
        std::uint32_t slaveRowEnd = 0;
        GlobalRotation3 rotation;
    };
    // Latest generated geometry; prefetch can be ahead of the last exported frame.
    FrameGeometrySnapshot frameGeometry() const noexcept;

    // 本帧的参数。调用方在 submit 之前写，六个绑定读同一份。
    Status setFrameParameters(const Oq101FrameParameters& parameters);
    const Oq101FrameParameters& frameParameters() const noexcept;

    // 把六个 stage 全部挂上。**计划里有的每一步都要挂上**，少一个
    // `StageExecutor::run` 会如实失败而不是跳过。
    //
    // 计划里没有的 stage 不会被挂（比如没有 AI 的那种图），因为 `bindStage`
    // 对计划里不存在的 stage 会拒绝——那正是要的：它说明图与绑定不是一套。
    Status attachTo(StageExecutor& executor) const;

    // 六个 (stage, 绑定) 对。
    //
    // **给 `StageExecutor` 之外的宿主用。** `PanoramaSession` 也按 stage 收绑定，
    // 但它住在 Kit 里；让配方去认识 Kit，只为了多一个 `attachTo` 重载，是把一层
    // 依赖换一行代码。交出这张表，谁都能自己挂。
    //
    // 六个绑定共享**同一份**每帧参数，所以这张表必须整份取走：只挂其中几个会让
    // 计划里剩下的 stage 在第一帧如实失败（那是对的），但把这张表取两次再各挂一半
    // 就不对了——两半会指向同一份状态，看起来能跑。
    struct Attachment {
        StageID stage;
        std::shared_ptr<StageBinding> binding;
    };
    std::vector<Attachment> attachments() const;

    // 六个绑定共享的那份状态。**公开的是类型名，不是内容**：绑定实现住在
    // .cpp 里，它们要能拿到这个类型；字段仍然只有 .cpp 看得见。
    struct State;

    ~Oq101Bindings();

private:
    explicit Oq101Bindings(std::unique_ptr<State> state);

    std::unique_ptr<State> state_;
};

}  // namespace pano::recipes::studio1211
