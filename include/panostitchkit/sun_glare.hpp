#pragma once

#include <cstddef>

#include "panostitchkit/image.hpp"

namespace panostitchkit {

// DJI Studio 1.1.45（26798）SunGlarePass 的固定参数。产品路径固定启用
// AI 分支；保留 use_ai 只用于复现二进制里尚存但产品未调用的旧分支。
struct SunGlareOptions {
    bool low_level = false;
    bool use_ai = true;
    float ssim_eps = 1.0F;
    float ssim_c = 0.001F;
};

// render 会像原实现一样同时改写上下两张 seam，并完整覆写 gamma。
struct SunGlareResult {
    Image upper;
    Image lower;
    Image gamma;
};

// CPU 参考实现会在第一次成功调用时锁定 U/D、low 与 gamma 的全部几何和
// 像素格式。这对应 DJI 私有实现“资源只分配一次”的行为，但尺寸变化时返回
// 明确错误，而不是继续访问旧尺寸纹理。调用 reset() 后可接受另一组几何。
class SunGlarePass {
public:
    explicit SunGlarePass(SunGlareOptions options = {});

    Result<SunGlareResult> render(ConstImageView upper,
                                  ConstImageView lower,
                                  ConstImageView upper_low,
                                  ConstImageView lower_low,
                                  std::size_t gamma_width,
                                  std::size_t gamma_height);

    void reset() noexcept;
    bool initialized() const noexcept;
    const SunGlareOptions& options() const noexcept;

private:
    struct Geometry {
        std::size_t width = 0;
        std::size_t height = 0;
        std::size_t low_width = 0;
        std::size_t low_height = 0;
        std::size_t gamma_width = 0;
        std::size_t gamma_height = 0;
        PixelFormat format = PixelFormat::rgba8;
    };

    SunGlareOptions options_;
    bool initialized_ = false;
    Geometry geometry_;
};

// 无需复用中间资源时的单次调用入口。
Result<SunGlareResult> applySunGlare(ConstImageView upper,
                                     ConstImageView lower,
                                     ConstImageView upper_low,
                                     ConstImageView lower_low,
                                     std::size_t gamma_width,
                                     std::size_t gamma_height,
                                     SunGlareOptions options = {});

}  // namespace panostitchkit
