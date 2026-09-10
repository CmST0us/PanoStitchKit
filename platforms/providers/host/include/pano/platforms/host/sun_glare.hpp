#pragma once

// 太阳眩光去除。
//
// 太阳直射进鱼眼镜头时，两路在重叠区看到的眩光形状完全不同——一路有光斑
// 另一路没有。直接按接缝混合会让光斑在过渡带里突然出现或消失。这条通道
// 用一个引导滤波求解器把两路的低频结构对齐，再据此重写重叠区。
//
// 实现是 DJI Studio SunGlarePass 的**逐位复刻**，包括 Apple 纹理单元的
// 8 位定点插值权重与 half 写回的截断舍入。这些不是可以"改准一点"的实现
// 细节：GPU 路径与 CPU 路径必须给出同一张成片。

#include <cstddef>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

// 固定参数。产品路径固定启用 AI 分支；useAi 保留只是为了复现二进制里
// 尚存但产品未调用的旧分支。
struct SunGlareOptions {
    bool lowLevel = false;
    bool useAi = true;
    float ssimEps = 1.0F;
    float ssimC = 0.001F;
};

// 通道会像原实现一样同时改写上下两张接缝图，并完整覆写 gamma。
struct SunGlareResult {
    ImageBuffer upper;
    ImageBuffer lower;
    ImageBuffer gamma;
};

// 复用中间资源的通道对象。
//
// 第一次成功调用会锁定全部几何与像素格式。这对应原实现"资源只分配一次"
// 的行为，但尺寸变化时返回明确错误，而不是继续按旧尺寸访问纹理——后者
// 在原实现里是一次越界读。reset() 之后可以接受另一组几何。
class SunGlarePass {
public:
    explicit SunGlarePass(SunGlareOptions options = {});

    Result<SunGlareResult> render(ImageSpan upper, ImageSpan lower,
                                  ImageSpan upperLow, ImageSpan lowerLow,
                                  std::size_t gammaWidth,
                                  std::size_t gammaHeight);

    void reset() noexcept;
    bool initialized() const noexcept;
    const SunGlareOptions& options() const noexcept;

private:
    struct Geometry {
        std::size_t width = 0;
        std::size_t height = 0;
        std::size_t lowWidth = 0;
        std::size_t lowHeight = 0;
        std::size_t gammaWidth = 0;
        std::size_t gammaHeight = 0;
        ChannelOrder format = ChannelOrder::rgba;
    };

    SunGlareOptions options_;
    bool initialized_ = false;
    Geometry geometry_;
};

// 不需要复用中间资源时的单次调用入口。
Result<SunGlareResult> applySunGlare(ImageSpan upper, ImageSpan lower,
                                     ImageSpan upperLow, ImageSpan lowerLow,
                                     std::size_t gammaWidth,
                                     std::size_t gammaHeight,
                                     SunGlareOptions options = {});

}  // namespace pano::platforms::host
