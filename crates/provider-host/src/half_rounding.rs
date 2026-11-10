// SPDX-License-Identifier: LicenseRef-Proprietary

//! 统计核共用的 half 舍入：可移植实现与 ARM 原生 `fcvt`。
//!
//! 原生路径只在 worker 的 FPCR 确实是 IEEE half、就近偶数、且 float 与 half 的次正规都
//! 开启时启用；此时它与可移植实现对有限值逐位相同（两者都是 RNE）。检查放在每个 worker
//! 区间里做：复用的 worker 线程不一定继承调用方的 FPCR。

use pano_core::half::{decode_binary16, encode_binary16};

/// half 舍入用哪一条路径。
///
/// 这里是显式参数，不是全局开关：原实现用线程局部变量表达"当前这次渲染允许走快路径"，
/// 那让同一个函数在不同调用方下给出不同结果。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HalfRounding {
    /// 软件实现，处处一致。
    #[default]
    Portable,
    /// ARM 的原生 half 转换。FPCR 不满足条件时退回 `Portable`，而不是给出另一个结果。
    NativeFp16,
}

/// 就近偶数舍入到 binary16 网格。
pub(crate) const fn round_to_half(value: f32) -> f32 {
    decode_binary16(encode_binary16(value))
}

#[cfg(target_arch = "aarch64")]
fn native_half_is_ieee() -> bool {
    let fpcr: u64;
    // SAFETY: 读 FPCR 是无副作用的系统寄存器读取，在 EL0 上总是允许。
    unsafe {
        core::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
    }
    let incompatible: u64 = (3 << 22) | (1 << 24) | (1 << 19) | (1 << 26);
    (fpcr & incompatible) == 0
}

#[cfg(target_arch = "aarch64")]
fn round_to_half_native(value: f32) -> f32 {
    let output: f32;
    // SAFETY: 两条 `fcvt` 只读写给出的向量寄存器，不访问内存、不改栈。
    unsafe {
        core::arch::asm!(
            "fcvt {half:h}, {input:s}",
            "fcvt {output:s}, {half:h}",
            input = in(vreg) value,
            half = out(vreg) _,
            output = lateout(vreg) output,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    output
}

/// 按请求与当前线程的浮点环境选出舍入函数。每个 worker 区间调用一次。
pub(crate) fn select(rounding: HalfRounding) -> fn(f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if rounding == HalfRounding::NativeFp16 && native_half_is_ieee() {
        return round_to_half_native;
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = rounding;
    round_to_half
}
