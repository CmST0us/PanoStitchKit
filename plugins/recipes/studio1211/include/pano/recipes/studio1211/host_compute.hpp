#pragma once

// OQ101 配方 kernel 的 **host 实现**：第一个真实的 `ComputeProviding`。
//
// 在它之前，`ComputeProviding` 只有拒绝型替身。协议、资源域、计划编译各自都
// 能单独测，但没有一条路径把三者串起来跑过一次——所以下面这些事都是写这个类
// 时才第一次成立的：
//
//   * 写租约真的被 `publish()` 消费掉，只读租约真的被交回去；
//   * 缓冲输入真的被 `mapReadBuffer` 映射并按元素解释；
//   * `supports()` 真的会对不认识的 kernel 名说不。
//
// ## 它为什么在配方里，不在 host provider 里
//
// kernel 的名字与参数布局是**配方的契约**：`studio1211.pano_rect` 的第 0 号
// 缓冲是逐像素 remap 表，这件事只有配方知道。host provider 提供的是可移植的
// 算法（`renderPanoRectCpuRemapBgra8`），它不该知道有人把它当 kernel 派发。
// 依赖方向也只允许这一种：配方在最外层，可以依赖 provider；反过来不行。
//
// ## 参数形状
//
// 按 §7 item 0 定下的走法：**大资源当输入面传、小标量走字节 span**。
//
//   images[0]  master（camera 0）RGBA16Float
//   images[1]  slave （camera 1）RGBA16Float
//   buffers[0] `PanoRectCpuRemapPoint` 数组，长度 = 输出像素数
//   parameters `PanoRectKernelParameters`
//   output     BGRA8，尺寸取自参数
//
// ## 一个 stage 两张 MRT：v1 的 StageGraph 表达不了
//
// 产品的 PanoRect 一次出**两张** MRT（upper=slave、lower=master），而
// `StageRequirement` 只有一个 `output`。这里的处理是让 kernel 每次只出一张，
// 由 `eye` 参数选；两张就提交两次。这不是理想形状——它让"一次光栅两次采样"
// 的实现无法表达为一次派发——但**把不匹配放在参数里是显式的**，而把一个
// 双输出 stage 硬塞进单输出的 StageGraph 会让计划里的尺寸与实际产出对不上。
// 记为 §7 的一条待确认事项。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace pano::recipes::studio1211 {

// `studio1211.pano_rect` 的 kernel 名。出现在 `ComputeRequest::kernel` 与
// 诊断里，是契约的一部分。
inline constexpr const char* kPanoRectKernel = "studio1211.pano_rect";

// 选哪一张 MRT。数值与产品的 camera 序号一致，不要重排。
enum class PanoRectEye : std::uint32_t {
    // camera 0 / lower。
    master = 0,
    // camera 1 / upper。
    slave = 1,
};

// `kPanoRectKernel` 的标量参数块。
//
// **按值逐字节传递**，所以布局是契约：不要插入指针、不要依赖默认值。
// 尺寸写在这里而不是从输出描述推导，是为了让 provider 能核对两者一致——
// 推导出来的东西无法与它自己比对。
struct PanoRectKernelParameters {
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
    std::uint32_t meshWidth = 0;
    std::uint32_t meshHeight = 0;
    PanoRectEye eye = PanoRectEye::master;
};

// `studio1211.cylinder` 的 kernel 名。
inline constexpr const char* kCylinderKernel = "studio1211.cylinder";

// `kCylinderKernel` 的标量参数块。
//
// 网格的两张 texcoord 表走**两个缓冲**（master、slave），行区间这四个整数是
// 标量所以走这里。把行区间塞进缓冲头部也能跑，但那样缓冲的元素数就不再等于
// 网格点数，长度校验随之失去意义。
//
// 布局是契约，理由同 `PanoRectKernelParameters`。
struct CylinderKernelParameters {
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
    std::uint32_t meshWidth = 0;
    std::uint32_t meshHeight = 0;
    std::uint32_t masterRowBegin = 0;
    std::uint32_t masterRowEnd = 0;
    std::uint32_t slaveRowBegin = 0;
    std::uint32_t slaveRowEnd = 0;
    // 对应 PanoRectPass::getOverlapRatio() 写入 fragment buffer(1) 的值。
    float stitchWidth = 0.2F;
    std::int32_t effectTextureHeight = 0;
    // 传进来的 mesh 必须已经是该帧最终 mesh。这个标志只是把上游的事实带下来，
    // **不会**让 cylinder 再作用一次增稳——重复作用会把增稳叠两遍。
    std::uint32_t meshContainsIntraFrameStabilization = 1;
};

// host 域上的配方 kernel 派发。
//
// 它是**软件替代**：`PlanCompiler::isAccelerated` 认 host 域为非加速，所以
// `requiresAcceleration` 的 stage 不会落到这里。这正是想要的——它是功能基线，
// 不是性能路径。
class Studio1211HostCompute : public ComputeProviding {
public:
    Studio1211HostCompute(std::shared_ptr<ResourceAccess> access,
                          ResourceDomainID domain)
        : access_(std::move(access)), domain_(domain) {}

    // 认两个 kernel：`studio1211.pano_rect` 与 `studio1211.cylinder`。
    bool supports(const ComputeRequest& request) const override;
    Result<ResourceLease> submit(const ComputeRequest& request,
                                 std::span<const ImageSurface> images,
                                 std::span<const BufferSurface> buffers,
                                 std::span<const std::byte> parameters,
                                 WritableLease output) override;

    std::size_t dispatchCount() const noexcept { return dispatches_; }

private:
    // 两个 kernel 各自的实现。公共校验（数量、域、输出可写）留在 submit 里，
    // 免得两条路各写一遍然后慢慢分叉。
    Result<ResourceLease> submitPanoRect(const ComputeRequest& request,
                                         std::span<const ImageSurface> images,
                                         std::span<const BufferSurface> buffers,
                                         std::span<const std::byte> parameters,
                                         WritableLease output);
    Result<ResourceLease> submitCylinder(const ComputeRequest& request,
                                         std::span<const ImageSurface> images,
                                         std::span<const BufferSurface> buffers,
                                         std::span<const std::byte> parameters,
                                         WritableLease output);

    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    std::size_t dispatches_ = 0;
};

}  // namespace pano::recipes::studio1211
