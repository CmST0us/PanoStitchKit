#pragma once

// 传统 PISFlowAB 路径的去眩光。
//
// 与 host provider 里那条**不是**同一条：那条是 GPU platforms::host::SunGlarePass 的逐位
// 复刻，这条是 AB 路径自己的简化版本。两者的判据、作用范围与参数都不同，
// 名字相近但不能互相替换。

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <utility>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/sun_glare.hpp"

namespace pano::recipes::studio1211 {

using AbLowImagePair = std::pair<platforms::host::ImageBuffer,
                                 platforms::host::ImageBuffer>;
Result<AbLowImagePair> prepareAbLowImages(
    platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
    std::size_t width, std::size_t height);
class AbLowImagePreparing {
public:
    virtual ~AbLowImagePreparing() = default;
    virtual Result<AbLowImagePair> prepareLow(
        platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
        std::size_t width, std::size_t height) = 0;
};

// DJI Studio 1.1.45 传统 PISFlow/PISFlowAB 中 SunGlare 的两个宿主入口。
// simple_stitch 对应 PISFlowAB::calcSunGlare；flow_stitch 对应传统
// PISFlow/PISFlowAB::calcBidirection 开头的同一段处理。
enum class DjiPisFlowAbSunGlareEntry {
    simple_stitch,
    flow_stitch,
};

struct AbSunGlareOptions {
    DjiPisFlowAbSunGlareEntry entry =
        DjiPisFlowAbSunGlareEntry::simple_stitch;
    bool enable_sun_glare = false;

    // 仅 flow_stitch 的 PISFlowAB 构造器读取低档标志，将 kernel_max 从 8
    // 降为 7。simple_stitch 的惰性 PISFlowAB 构造点硬编码正常档，忽略该值。
    bool low_level = false;

    // simple_stitch 在产品中固定使用 coarsest_scale=2，目标 low 高度为 60；
    // 非并行 flow_stitch 由产品构造分支确定：10.1.0/10.2.0 为 1，
    // 53.0.0 为 2，分别得到 30 或 60。独立低层入口保留显式参数；正式安装
    // 的并行配置命中时，00.1.0/10.1.0/10.2.0 会改走独立 PISFlowAB_Sep Host。
    int coarsest_scale = 1;

    // calcSunGlare 的尾部 deviceType 参数及 calcBidirection 的 SunGlare
    // 分支都不读取该值。保留它是为了让研究调用能记录高层路由；2、3、4
    // 选择 PISFlowAB，其他值选择 PISFlow，但两者的传统 SunGlare 前导一致。
    int device_type = 2;
    // Borrowed synchronous helper; returned low images must own their storage.
    AbLowImagePreparing* low_preparer = nullptr;
    // Internal orchestration may keep borrowing its inputs when render is skipped.
    // If false and rendered=false, result.upper/lower are empty; gamma and lows
    // remain owned. Default preserves the public owning-output contract.
    bool copy_unmodified_full = true;
};

struct AbSunGlareResult {
    platforms::host::ImageBuffer upper;
    platforms::host::ImageBuffer lower;
    std::optional<platforms::host::ImageBuffer> gamma;

    // 产品即使在禁用或 gamma=nil 时也会刷新这两张私有 low 纹理。正式
    // 接口返回它们，便于逐阶段 oracle；它们不会被后续拼接 API 直接暴露。
    platforms::host::ImageBuffer upper_low;
    platforms::host::ImageBuffer lower_low;
    bool rendered = false;
};

// 复现传统 PISFlowAB SunGlare 的宿主控制流和 antiAliasingDownsample。
// platforms::host::SunGlarePass 是有状态资源：首次真正 render 后锁定几何；改变尺寸前调用 reset。
class AbSunGlare {
public:
    explicit AbSunGlare(
        AbSunGlareOptions options = {});

    // gamma==nullptr 等价于 Objective-C 的 nil。gamma 的已有内容只在不执行
    // render 时原样保留；产品执行 render 时会完整覆写该纹理。
    Result<AbSunGlareResult> process(
        platforms::host::ImageSpan upper,
        platforms::host::ImageSpan lower,
        const platforms::host::ImageSpan* gamma = nullptr);

    void reset() noexcept;
    const AbSunGlareOptions& options() const noexcept;

private:
    AbSunGlareOptions options_;
    platforms::host::SunGlarePass pass_;
};

// 无需跨帧复用 platforms::host::SunGlarePass 状态时的单次入口。
Result<AbSunGlareResult> applyAbSunGlare(
    platforms::host::ImageSpan upper,
    platforms::host::ImageSpan lower,
    const platforms::host::ImageSpan* gamma = nullptr,
    AbSunGlareOptions options = {});

}  // panostitchkit 命名空间
