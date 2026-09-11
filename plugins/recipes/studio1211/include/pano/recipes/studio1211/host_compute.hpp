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
//   images[2]  camera 0 / master 的遮罩（4 通道 unorm8）
//   images[3]  camera 1 / slave  的遮罩（同上）
//   buffers[0] master 的 `PanoMeshTexCoord` 表（meshWidth × meshHeight）
//   buffers[1] slave  的同上
//   parameters `PanoRectKernelParameters`
//   outputs    两张 BGRA8：[0] = master/lower，[1] = slave/upper
//
// ## 遮罩的编码方式由**描述符**说，不是参数块里的平行标志
//
// 遮罩是否按 sRGB EOTF 采样，写在 `ImageDescriptor::color.transfer` 里
// （`sRgb` 或 `linear`）。参数块里一度有两个 `maskSrgb` 标志——那是**同一件事
// 的第二份声明**，而两份可以分叉。
//
// 更要紧的是后端能不能照做：GL ES 的核心里没有单通道 sRGB 格式，所以遮罩必须
// 以 4 通道到达，由驱动按 `SRGB8_ALPHA8` 做硬件 EOTF。写成 R8 + 一个标志的话，
// GLES 只能在着色器里算 EOTF——那与硬件的舍入不同，会改数值。Metal 侧同理
// （`BGRA8Unorm_sRGB` vs `BGRA8Unorm`）。
//
// **编码方式写在描述符里，每个后端各自映射到自己的原生格式**，三边才都能照做。
//
// ## 为什么是**网格**，不是每像素的 remap 表
//
// 这个 kernel 一度收一张输出尺寸的 `PanoRectCpuRemapPoint` 数组。那是一个
// **只有 host 能实现的形状**：GPU 的 PanoRect 走顶点属性 + triangle strip，
// 把网格展开成逐像素的表正是它要避免的事——8K 输出时那张表约 0.8 GiB
// （`renderPanoRectCpuMeshBgra8` 的注释写着这个数）。
//
// kernel 名是契约，**契约必须是所有后端都表达得了的形状**。定成 host 形状，
// 第一个 GPU 后端就只能如实拒绝它，而那时已经有实现者、请求结构已成事实契约。
//
// ## 两张 MRT 在一次派发里出
//
// `outputCount = 2`：outputs[0] 是 lower/master/camera 0，outputs[1] 是
// upper/slave/camera 1。**顺序按 camera 序号**，不按 `PanoRectBgra8Pair` 的
// 字段顺序（那个结构是 upper 在前）——两处顺序不同是有意的，所以实现里那一步
// 赋值必须显式写出来，不能靠"看起来一一对应"。
//
// 这里一度是"每次出一张，由 eye 参数选，两张就提交两次"。那样做不只是难看：
// 产品的 PanoRect 是**一次光栅、两个 MRT**，拆成两次提交就是把整个光栅循环
// 跑两遍。`ComputeRequest::outputCount` 就是为这件事加的。

#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace pano::recipes::studio1211 {

// `studio1211.pano_rect` 的 kernel 名。出现在 `ComputeRequest::kernel` 与
// 诊断里，是契约的一部分。
inline constexpr const char* kPanoRectKernel = "studio1211.pano_rect";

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
    // 网格的有效行区间。slave 写 [0, 0.65H)，master 写 [0.35H, H)。
    std::uint32_t masterRowBegin = 0;
    std::uint32_t masterRowEnd = 0;
    std::uint32_t slaveRowBegin = 0;
    std::uint32_t slaveRowEnd = 0;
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
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) override;

    std::size_t dispatchCount() const noexcept { return dispatches_; }

private:
    // 两个 kernel 各自的实现。公共校验（数量、域、输出可写）留在 submit 里，
    // 免得两条路各写一遍然后慢慢分叉。
    Result<std::vector<ResourceLease>> submitPanoRect(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitCylinder(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);

    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    std::size_t dispatches_ = 0;
};

}  // namespace pano::recipes::studio1211
