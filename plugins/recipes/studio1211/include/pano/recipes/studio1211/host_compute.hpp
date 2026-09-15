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

#include <array>
#include <cstdint>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace pano::recipes::studio1211 {

// P010 → RGBA16Float。**这一步是转码那条计划的第一步。**
//
// 为什么需要它：硬件解码器交出的是 P010（`AppleVideoDecoding` 与
// `MppVideoDecoding` 都是），而这条链的第一个 kernel（PanoRect）只收
// RGBA16Float——旧实现里这次转换发生在 stitcher 之外，由驱动解码器的那一层做
// （`DjiOq101Main10StitcherOptions` 的注释写着"单颗鱼眼的 RGBA16Float 尺寸"）。
// 新架构把解码放进了计划，于是这次转换也必须在计划里有位置，否则
// "从解码开始"的那种会话根本喂不进 PanoRect，而失败会以"两眼原图必须是
// RGBA16Float"的形式出现在一个指不出原因的地方。
//
// **一次处理两只眼**：`outputCount = 2`，与 PanoRect 的双 MRT 同理。两眼分两次
// 派发也行，但那样这一步的输出就不是"一对眼睛"，下游要自己把两次结果配起来。
//
// 输入面的 `bitsPerSample` 是 **10**（不是 16）：容器宽度由 `sample = unorm16`
// 说，这一项说的是有效位深。见 `ImageDescriptor` 的注释。
//
// 数值本身不在这里：转换是 `platforms::host::convertP010ToRgba16Float` 的，
// 它与旧实现逐位对照过（`sdk.migration_p010_bt709`）。这个 kernel 只是它的
// **派发口**。
inline constexpr const char* kP010DecodeKernel = "studio1211.p010_decode";
// P010 → half-size RGBA, 2x2 box filtering of decoded half RGB.
// Separate capability: providers without input resizing must reject it.
inline constexpr const char* kP010DecodeHalfKernel = "studio1211.p010_decode_half";

// `kP010DecodeKernel` 的标量参数块。尺寸写在这里而不是从描述符推导，理由与
// PanoRect 的那一份相同：provider 要能核对两者一致。
struct P010DecodeKernelParameters {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

// 全景的后置全局旋转。**这一步此前在新链上整个缺着。**
//
// 旧实现在 Cylinder 之后还有一步：GLES 那条是
// `renderGlobalRotationRgba16Float`，Metal 那条把它与 Cylinder **融进一次调用**
// （`renderDjiEisCpstCylinderGlobalRotationRgba16Float`）。新链的 `cylinder_cpst`
// 参数块里没有旋转矩阵，所以那一步谁都没做——交出来的全景没有经过增稳与坐标基
// 变换。它不报错，画面只是朝向不对。
//
// **做成单独一个 stage，而不是塞进 Cylinder。** 塞进去要改那个 kernel 的参数块，
// 而它的数值被逐位迁移测试钉着；单独一步与 GLES 那条的结构一致，三个后端的
// `renderGlobalRotation` 也都已经在。
inline constexpr const char* kGlobalRotationKernel =
    "studio1211.global_rotation";

// `kGlobalRotationKernel` 的标量参数块。
//
// 矩阵**行主序**（`values[row * 3 + column]`），与 `GlobalRotation3` 逐字相同。
// 与 `EisRotation3d`（行主序 double）和 `EisMatrix4`（列主序 float）都不是同一个
// 类型——这三者混用过一次就会调半天。
struct GlobalRotationKernelParameters {
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
    std::array<float, 9> rowMajor{{1.0F, 0.0F, 0.0F,
                                   0.0F, 1.0F, 0.0F,
                                   0.0F, 0.0F, 1.0F}};
};

// RGBA16Float → P010。**转码那条计划的最后一步（编码之前）。**
//
// 与 `kP010DecodeKernel` 对称，理由也对称：硬件编码器只收 P010
// （`AppleVideoEncoding::isHostP010`），而这条链交出来的全景是 RGBA16Float。
// 少了这一步，`openEncoder` 会如实拒绝那份输入描述——而那句拒绝指向的是编码器，
// 不是图的形态。
//
// 一次一张（全景只有一张），所以 `outputCount = 1`。
inline constexpr const char* kP010EncodeKernel = "studio1211.p010_encode";

// `kP010EncodeKernel` 的标量参数块。**宽高必须都是偶数**：Cb/Cr 是每 2×2 一对。
using P010EncodeKernelParameters = P010DecodeKernelParameters;

// RGBA16Float → NV12。**RK3588 那条计划的最后一步（编码之前）。**
//
// 与 `kP010EncodeKernel` 是**两条平行的出口，不是一条的降级**：RK3588 的硬件
// HEVC 编码器只出 8 bit（`h265:profile = 2` 配了也没用，MPP 交回来的仍是
// profileIdc 1 / bitDepth 8，板子实测），所以那条产品路径的成片是 Main 8 bit；
// Apple 那条收 P010、出 Main10。输出格式是**平台事实**，两条都要有。
//
// 数值契约与 P010 那条**不同**（亮度系数、量化与色度求和方式都不同），各自取自
// 各自那一侧的旧实现，见 `platforms/host/nv12_bt709.hpp` 的抬头。
inline constexpr const char* kNv12EncodeKernel = "studio1211.nv12_encode";

// `kNv12EncodeKernel` 的标量参数块。**宽高必须都是偶数**：Cb/Cr 是每 2×2 一对。
using Nv12EncodeKernelParameters = P010DecodeKernelParameters;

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

    // **全幅光栅的高度与这条带子的首行。**
    //
    // 产品只消费全景中央的一条带（`seamHeight` 行），而那条带的投影坐标必须按
    // **全幅**高度算。把输出面的高度当全幅会把整个球压进那几百行——**不报错**，
    // 出来的 seam 里有图，只是整幅被竖向压扁了，接到柱面上之后中央一条是黑的、
    // 两个半球也对不上。旧实现传的是 `seam_width / 2` 与 `seam_first_row`
    // （`oq101_main10_stitcher.cpp` 的 `render_views`），而这两个数在新的参数块里
    // **一度根本不存在**：三个适配都写着 `firstRow = 0; rowCount = outputHeight`。
    // 真素材上第一次跑就是这个样子。
    //
    // 0 表示"这条带就是全幅"（`panoramaHeight = outputHeight`、`firstRow = 0`），
    // 也就是单元用例里那种整幅小光栅。给了非零值时必须满足
    // `firstRow + outputHeight <= panoramaHeight`。
    std::uint32_t panoramaHeight = 0;
    std::uint32_t firstRow = 0;
};

// `studio1211.cylinder` 的 kernel 名。
inline constexpr const char* kCylinderKernel = "studio1211.cylinder";
// 带逐列颜色补偿的柱面。见 `CylinderCpstKernelParameters` 的抬头。
inline constexpr const char* kCylinderCpstKernel = "studio1211.cylinder_cpst";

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

// `studio1211.cylinder_cpst` 的标量参数块。
//
// ## 为什么是**另一个 kernel 名**，不是同一个的一个开关
//
// 产品的柱面 fragment 有 colorAdjust=0 与 colorAdjust=1 两条分支，而它们要的
// **输入不同**：后者多七张逐列补偿表。`ComputeRequest` 的形状（各路输入的数量）
// 就是筛候选的依据，同一个名字挂两种输入数量会让 `supports()` 无法回答"这一步
// 你能不能做"——它只能回答其中一种。
//
// 这也解释了 Metal 那边为什么只有这一个：那条着色器**总是**应用 CPST
// （`cylinder.hpp` 的抬头写着它的七张查表纹理），所以 colorAdjust=0 那条分支在
// Metal 上没有对应实现。cylinder 这个 kernel 的第二个后端只能是这一个。
struct CylinderCpstKernelParameters {
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
    std::uint32_t meshWidth = 0;
    std::uint32_t meshHeight = 0;
    std::uint32_t masterRowBegin = 0;
    std::uint32_t masterRowEnd = 0;
    std::uint32_t slaveRowBegin = 0;
    std::uint32_t slaveRowEnd = 0;
    float stitchWidth = 0.2F;
    std::uint32_t meshContainsIntraFrameStabilization = 1;

    // CPST 的两个 alpha 高度，以及它们相对的**源图高度**。
    //
    // 源图高度**不能从输入面推**：`validateCpstAlphaHeights` 明写「它不读 core
    // seam 高度或 wide 高度——参考实现比的就是 CPST 源图高度」。推一下会在某些
    // 几何上恰好相等，于是错法只在另一些几何上显形。
    std::int32_t cpstSourceHeight = 0;
    std::int32_t extAlphaHeight = 0;
    std::int32_t edgeExtAlphaHeight = 0;
    // Metal 那条着色器的纹理缩放。**host 实现只接 1**：产品就是 1，而 host 那
    // 条链里没有对应的缩放——接了别的值就得发明一个产品没有的行为。
    float textureScale = 1.0F;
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

    // 认三个 kernel：`studio1211.pano_rect`、`studio1211.cylinder` 与
    // `studio1211.cylinder_cpst`。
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
    Result<std::vector<ResourceLease>> submitGlobalRotation(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitP010Encode(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitNv12Encode(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitP010Decode(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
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
    Result<std::vector<ResourceLease>> submitCylinderCpst(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);

    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    std::size_t dispatches_ = 0;
};

}  // namespace pano::recipes::studio1211
