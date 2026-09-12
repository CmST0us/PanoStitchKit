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

#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_graph.hpp"
#include "pano/runtime/stage_executor.hpp"

namespace pano::recipes::studio1211 {

// 每片段固定的那一批。
struct Oq101BindingResources {
    // 两眼在 `FrameSet` 里的相机号。**按号取，不按下标**：少一只眼时
    // `FrameSet::observation()` 返回 nullptr，而按下标会静默地用错一路。
    CameraID masterCamera{0};
    CameraID slaveCamera{1};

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
    std::vector<ImageSurface> compensationTables;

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

    bool valid() const noexcept;
};

// 六个 stage 的绑定，以及把它们挂到执行器上的那一步。
//
// 每帧参数由**共享**的一份 `Oq101FrameParameters` 提供：六个绑定读的是同一份，
// 所以不可能出现"PanoRect 用了新的行区间而 Cylinder 用了旧的"——那种错位只会
// 表现成画面接缝错开一点。
class Oq101Bindings {
public:
    static Result<std::shared_ptr<Oq101Bindings>> create(
        const Oq101Configuration& configuration, Oq101BindingResources resources,
        bool colorAdjust = false);

    // 本帧的参数。调用方在 submit 之前写，六个绑定读同一份。
    Status setFrameParameters(const Oq101FrameParameters& parameters);
    const Oq101FrameParameters& frameParameters() const noexcept;

    // 把六个 stage 全部挂上。**计划里有的每一步都要挂上**，少一个
    // `StageExecutor::run` 会如实失败而不是跳过。
    //
    // 计划里没有的 stage 不会被挂（比如没有 AI 的那种图），因为 `bindStage`
    // 对计划里不存在的 stage 会拒绝——那正是要的：它说明图与绑定不是一套。
    Status attachTo(StageExecutor& executor) const;

    // 六个绑定共享的那份状态。**公开的是类型名，不是内容**：绑定实现住在
    // .cpp 里，它们要能拿到这个类型；字段仍然只有 .cpp 看得见。
    struct State;

    ~Oq101Bindings();

private:
    explicit Oq101Bindings(std::unique_ptr<State> state);

    std::unique_ptr<State> state_;
};

}  // namespace pano::recipes::studio1211
