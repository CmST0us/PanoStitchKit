#pragma once

// 全局旋转：EIS 施加在整幅全景上的 3×3 姿态修正。
//
// 它放在 contracts 而不是某个 provider 里，是因为三个后端（host / Metal / GLES）
// 用的是**同一个**矩阵和**同一套**合法性判据。此前三处各自定义了一遍，行列式
// 检查有两份拷贝，而默认值还不一致——host 默认单位阵、另两个默认全零（全零是
// 退化的，校验会拒）。默认构造出来的东西在一个后端上合法、在另一个后端上非法，
// 这种差异不会在编译期暴露。
//
// ## 判据是**行列式非退化**，不是"看起来像旋转"
//
// 不检查正交性：参考实现允许带缩放的矩阵通过。只要求全部元素有限、且行列式的
// 绝对值大于 1e-8——退化矩阵会把整幅画面压成一条线，而那在着色器里不报错。

#include <array>
#include <cstddef>

#include "pano/core/result.hpp"

namespace pano {

struct GlobalRotation3 {
    // 行主序。默认单位阵：默认构造出来的旋转必须是合法的恒等变换。
    std::array<float, 9> values{
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
    };

    float operator()(std::size_t row, std::size_t column) const noexcept {
        return values[row * 3U + column];
    }
};

// 判据本身。单独导出是因为有的调用方自己管尺寸，只需要这一半；
// 让它们各写一遍行列式，就是此前三份拷贝的来路。
bool finiteNonDegenerateRotation(const std::array<float, 9>& values) noexcept;

// 矩阵有限且非退化；输出尺寸为 0 时**就地**填成输入尺寸。
//
// 尺寸上界是 uint32：kernel 的参数就是 uint32，超出的话截断发生在驱动里，
// 表现为几何错乱而不是错误码。
Status validateGlobalRotation(const GlobalRotation3& rotation,
                              std::size_t inputWidth, std::size_t inputHeight,
                              std::size_t& outputWidth,
                              std::size_t& outputHeight);

}  // namespace pano
