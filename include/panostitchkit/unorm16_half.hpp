#pragma once

#include <cstddef>
#include <cstdint>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// UNORM16 与 IEEE 754 binary16 批量转换实际采用的实现。
// Apple arm64 在编译器提供 FP16 vector arithmetic 时使用 8-lane NEON；
// 该路径会为一次批处理暂存并规范化线程 FPCR，返回前原样恢复，因此舍入、
// flush-to-zero 或 alternative-half 状态不会改变转换结果。其他目标使用与
// image16.hpp 公共编解码函数相同语义的标量实现。
enum class Unorm16HalfConversionBackend {
    scalar,
    // AArch64 的 NEON FP16 路径。vcvt_f16_f32 与 FPCR 的 mrs/msr 都是
    // 通用 AArch64 指令，不是 Apple 扩展，因此 Apple Silicon、Linux arm64
    // 与 Android arm64 共用同一实现。
    arm64_neon_fp16,
    // x86-64 上经 CPUID 运行期探测启用：F16C 的 VCVTPS2PH 以立即数 RNE 收窄，
    // 与 encodeIeee754Binary16 对全部非 NaN 输入逐位一致；本转换的中间值恒为
    // 有限数，因此该后端与 scalar 后端在全部 65536 个输入位型上逐位相同
    //（由穷举测试验证）。CPU 缺少 F16C/AVX2 时自动回退 scalar。
    x86_f16c_avx2,
};

Unorm16HalfConversionBackend unorm16HalfConversionBackend() noexcept;

// 把 sample_count 个 0..65535 UNORM16 样本转换为 IEEE 754 binary16 位型。
// 数值契约逐样本等价于：
//
//   encodeIeee754Binary16(float(unorm) * (1.0F / 65535.0F))
//
// input 与 output 可以完全相同以执行原地转换；除此之外不能部分重叠。
// sample_count==0 时允许两个指针为空。函数不读取或写入指定范围之外的尾部。
Status convertUnorm16ToIeee754Binary16(
    const std::uint16_t* input,
    std::uint16_t* output,
    std::size_t sample_count);

// 把 sample_count 个 IEEE 754 binary16 位型转换为 UNORM16。数值契约逐样本
// 等价于当前流式边界：NaN 或 value<=0 输出 0，value>=1 输出 65535，其他值
// 输出 floor(value*65535+0.5)。正负无穷、正负零和全部 NaN payload 均按此
// 规则处理。
//
// input 与 output 可以完全相同以执行原地转换；除此之外不能部分重叠。
// sample_count==0 时允许两个指针为空。函数不读取或写入指定范围之外的尾部。
Status convertIeee754Binary16ToUnorm16(
    const std::uint16_t* input,
    std::uint16_t* output,
    std::size_t sample_count);

inline Status convertUnorm16ToIeee754Binary16InPlace(
    std::uint16_t* samples,
    std::size_t sample_count) {
    return convertUnorm16ToIeee754Binary16(
        samples, samples, sample_count);
}

inline Status convertIeee754Binary16ToUnorm16InPlace(
    std::uint16_t* samples,
    std::size_t sample_count) {
    return convertIeee754Binary16ToUnorm16(
        samples, samples, sample_count);
}

}  // namespace panostitchkit
