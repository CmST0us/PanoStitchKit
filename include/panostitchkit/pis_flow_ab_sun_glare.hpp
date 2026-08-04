#pragma once

#include <cstddef>
#include <optional>

#include "panostitchkit/image.hpp"
#include "panostitchkit/sun_glare.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45 传统 PISFlow/PISFlowAB 中 SunGlare 的两个宿主入口。
// simple_stitch 对应 PISFlowAB::calcSunGlare；flow_stitch 对应传统
// PISFlow/PISFlowAB::calcBidirection 开头的同一段处理。
enum class DjiPisFlowAbSunGlareEntry {
    simple_stitch,
    flow_stitch,
};

struct DjiPisFlowAbSunGlareOptions {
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
};

struct DjiPisFlowAbSunGlareResult {
    Image upper;
    Image lower;
    std::optional<Image> gamma;

    // 产品即使在禁用或 gamma=nil 时也会刷新这两张私有 low 纹理。正式
    // 接口返回它们，便于逐阶段 oracle；它们不会被后续拼接 API 直接暴露。
    Image upper_low;
    Image lower_low;
    bool rendered = false;
};

// 复现传统 PISFlowAB SunGlare 的宿主控制流和 antiAliasingDownsample。
// SunGlarePass 是有状态资源：首次真正 render 后锁定几何；改变尺寸前调用 reset。
class DjiPisFlowAbSunGlare {
public:
    explicit DjiPisFlowAbSunGlare(
        DjiPisFlowAbSunGlareOptions options = {});

    // gamma==nullptr 等价于 Objective-C 的 nil。gamma 的已有内容只在不执行
    // render 时原样保留；产品执行 render 时会完整覆写该纹理。
    Result<DjiPisFlowAbSunGlareResult> process(
        ConstImageView upper,
        ConstImageView lower,
        const ConstImageView* gamma = nullptr);

    void reset() noexcept;
    const DjiPisFlowAbSunGlareOptions& options() const noexcept;

private:
    DjiPisFlowAbSunGlareOptions options_;
    SunGlarePass pass_;
};

// 无需跨帧复用 SunGlarePass 状态时的单次入口。
Result<DjiPisFlowAbSunGlareResult> applyDjiPisFlowAbSunGlare(
    ConstImageView upper,
    ConstImageView lower,
    const ConstImageView* gamma = nullptr,
    DjiPisFlowAbSunGlareOptions options = {});

}  // panostitchkit 命名空间
