#pragma once

// D-8 之后 GLES 的两个光栅 kernel 把顶点 y 翻过来，直接写成自上而下（见 ROADMAP
// 的 D-8）。**那个翻转不是数值中性的**，这个头就是为了把那句话写成可证伪的形式。
//
// ## 为什么不是中性的
//
// 取样点在**数学上完全相同**：旧实现按 +y 光栅、读回时翻行，图像第 i 行来自
// framebuffer 第 h-1-i 行，窗口坐标 y_win = h - 0.5 - i；新实现按 -y 光栅、不翻，
// 第 i 行就是 framebuffer 第 i 行，y_win = i + 0.5，而顶点 y 取了反，折算回去是
// 同一个 NDC y（`1 - (2i+1)/h`）。两者逐项相等，不是近似相等。
//
// 但 GPU 求插值用的是**窗口坐标的平面方程**，而那套算术在镜像下不对称：两条路给
// 同一个片元算出的 UV 差在 1e-7 量级，于是**落在舍入边界上的**少数样本会差一个
// 最低位。板子上量到的是 1/16384 到 19/32768（0.006%–0.06%），每一处都正好差一步。
//
// ## 于是断言换成三条，而不是放宽成一个容差
//
// * 每一处不同都必须**正好差一步**：unorm8 差 1，half 在单调序上差 1。这一条是
//   承重的那条——真正的缺陷（行错位、viewport 原点算错、UV 接反）会差得远不止
//   一步，而且会差在几乎所有样本上。
// * 不同的样本数不超过给定比例。这一条是次要的，防的是"边界样本"悄悄变多。
// * **把参照上下倒置再比必须差得多得多。** 没有这一条，前两条可以由"行序其实还
//   是反的、而画面上下大致对称"平凡地满足。但这一条**只在参照本身不上下对称时
//   才有意义**：产品的取景里有的行区间整段落在某只眼的覆盖之外（例如 lower 眼
//   在最上面那 16 行），那一格全黑，倒置与原样逐位相同，"差得多得多"于是无从谈
//   起。所以先量参照自身的倒置距离，只在它足够大时才要求守卫，并在末尾统计守卫
//   真的跑过多少格——否则"守卫全被跳过"本身会变成一个新的空洞。
//
// 跨后端不比逐位（`p010_convert.hpp` 的抬头写了理由）；这里是**同一个后端**的两
// 种坐标约定，所以要求到"差一步"这个粒度是有依据的，放宽到容差则没有。

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace psk_test {

// half 的单调序号：+0 与 -0 映到同一个 0，相邻可表示值相差 1。NaN 不在序里，
// 但两侧都产生 NaN 时位型相同即视为相等（下面按位先判一次）。
inline long long halfOrderKey(std::uint16_t bits) noexcept {
    const long long magnitude = static_cast<long long>(bits & 0x7fffU);
    return (bits & 0x8000U) != 0U ? -magnitude : magnitude;
}

struct FlipParity {
    std::size_t total = 0;
    std::size_t differing = 0;
    // 差值超过一步的样本数。必须是 0。
    std::size_t beyondOneStep = 0;
    // 观察到的最大步数。总是打出来，这样比例悄悄变化时日志里看得见。
    long long maxStep = 0;
    std::size_t firstIndex = 0;
    long long expectedAtFirst = 0;
    long long actualAtFirst = 0;

    double fraction() const noexcept {
        return total == 0 ? 0.0
                          : static_cast<double>(differing) /
                              static_cast<double>(total);
    }
    // 舍入噪声：一步以内，且不超过给定比例。
    bool withinRoundingNoise(double maxFraction) const noexcept {
        return beyondOneStep == 0 && fraction() <= maxFraction;
    }
    bool identical() const noexcept { return differing == 0; }
};

namespace detail {

inline void note(FlipParity& report, std::size_t index, long long want,
                 long long got) {
    if (report.differing == 0) {
        report.firstIndex = index;
        report.expectedAtFirst = want;
        report.actualAtFirst = got;
    }
    ++report.differing;
    const long long step = want > got ? want - got : got - want;
    if (step > report.maxStep) report.maxStep = step;
    if (step > 1) ++report.beyondOneStep;
}

}  // namespace detail

// 逐行比较 8 位样本。两侧跨度可以不同。
inline FlipParity compareRowsBytes(const std::uint8_t* want,
                                   std::size_t wantStride,
                                   const std::uint8_t* got,
                                   std::size_t gotStride, std::size_t rows,
                                   std::size_t rowBytes) {
    FlipParity report;
    report.total = rows * rowBytes;
    for (std::size_t row = 0; row < rows; ++row) {
        const std::uint8_t* a = want + row * wantStride;
        const std::uint8_t* b = got + row * gotStride;
        for (std::size_t byte = 0; byte < rowBytes; ++byte) {
            if (a[byte] == b[byte]) continue;
            detail::note(report, row * rowBytes + byte,
                         static_cast<long long>(a[byte]),
                         static_cast<long long>(b[byte]));
        }
    }
    return report;
}

// 比较 half 的位型。位型相同直接算相等（NaN 也因此相等）；不同则按单调序算步数。
inline FlipParity compareHalves(const std::uint16_t* want,
                                const std::uint16_t* got, std::size_t count) {
    FlipParity report;
    report.total = count;
    for (std::size_t index = 0; index < count; ++index) {
        if (want[index] == got[index]) continue;
        const long long a = halfOrderKey(want[index]);
        const long long b = halfOrderKey(got[index]);
        if (a == b) continue;  // ±0
        detail::note(report, index, a, b);
    }
    return report;
}

inline void printParity(const char* label, const FlipParity& report) {
    if (report.identical()) {
        std::printf("      %s：%zu 个样本逐位相同\n", label, report.total);
        return;
    }
    std::printf("      %s：%zu / %zu 不同（%.4f%%），最大步数 %lld，"
                "首个在 index %zu：旧=%lld 新=%lld\n",
                label, report.differing, report.total,
                report.fraction() * 100.0, report.maxStep, report.firstIndex,
                report.expectedAtFirst, report.actualAtFirst);
}

// 非空性守卫用的上下倒置副本。
inline std::vector<std::uint8_t> invertRowsBytes(const std::uint8_t* source,
                                                 std::size_t sourceStride,
                                                 std::size_t rows,
                                                 std::size_t rowBytes) {
    std::vector<std::uint8_t> flipped(rows * rowBytes);
    for (std::size_t row = 0; row < rows; ++row) {
        const std::uint8_t* from = source + (rows - 1U - row) * sourceStride;
        std::uint8_t* to = flipped.data() + row * rowBytes;
        for (std::size_t byte = 0; byte < rowBytes; ++byte) to[byte] = from[byte];
    }
    return flipped;
}

inline std::vector<std::uint16_t> invertRowsHalves(const std::uint16_t* source,
                                                   std::size_t width,
                                                   std::size_t height,
                                                   std::size_t channels) {
    const std::size_t rowSamples = width * channels;
    std::vector<std::uint16_t> flipped(rowSamples * height);
    for (std::size_t row = 0; row < height; ++row) {
        const std::uint16_t* from = source + (height - 1U - row) * rowSamples;
        std::uint16_t* to = flipped.data() + row * rowSamples;
        for (std::size_t sample = 0; sample < rowSamples; ++sample) {
            to[sample] = from[sample];
        }
    }
    return flipped;
}

}  // namespace psk_test
