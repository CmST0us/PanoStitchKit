// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把 MPP 的紧凑 10 bit 行解包成 P010。
//!
//! MPP 的 Main10 输出是**紧凑**排布：四个 10 bit 分量正好占五个字节，没有填充。
//! P010 则是每分量一个 `u16`、有效位在**高** 10 位、低 6 位为零。两者之间只是位
//! 重排，没有任何数值运算——所以这一步必须逐位精确，容差在这里没有意义。
//!
//! 放在 rockchip-mpp provider 里而不是 Contracts：这是 MPP 那个具体打包格式的解释，
//! 不是通用的 P010 布局契约（那个在 `pano_contracts::p010`）。
//!
//! ## 两条实现
//!
//! aarch64 上走 NEON，其余走标量。两条**必须**逐位相同——它们不是快慢两档，而是
//! 同一个函数的两种写法，差一位就是解码出来的像素差一位。
//!
//! NEON 那条一次处理 16 个分量、消费 20 个源字节，但它的第二次加载从 `src+12` 起
//! 读 8 字节，即触及到 `src+19`——仍在这 20 字节之内，包括一行的最后一块。调用方
//! 只需保证源至少 `ceil(width * 10 / 8)` 字节。

use pano_core::{Error, ErrorCode, Status, domain};

/// 一行紧凑 10 bit 至少要多少个源字节。
fn packed_row_bytes(width: usize) -> Option<usize> {
    width.checked_mul(10).map(|bits| bits.div_ceil(8))
}

/// 入口处的尺寸校验。两条实现共用它：之后的切片访问都落在这里确认过的范围内。
fn check_row(source: &[u8], destination: &[u16], width: usize) -> Status {
    if width % 2 != 0 {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "紧凑 10 bit 解包要求偶数宽度",
        ));
    }
    match packed_row_bytes(width) {
        Some(bytes) if source.len() >= bytes && destination.len() >= width => Ok(()),
        _ => Err(Error::new(
            domain::PLATFORM,
            ErrorCode::OutOfBounds,
            "紧凑 10 bit 解包的源或目的比一行短",
        )),
    }
}

/// 四个紧凑分量中的前两个。
fn first_pair(s0: u8, s1: u8, s2: u8) -> (u16, u16) {
    let (s0, s1, s2) = (u32::from(s0), u32::from(s1), u32::from(s2));
    (
        ((s0 | ((s1 & 3) << 8)) << 6) as u16,
        (((s1 >> 2) | ((s2 & 15) << 6)) << 6) as u16,
    )
}

/// 四个紧凑分量中的后两个。
fn second_pair(s2: u8, s3: u8, s4: u8) -> (u16, u16) {
    let (s2, s3, s4) = (u32::from(s2), u32::from(s3), u32::from(s4));
    (
        (((s2 >> 4) | ((s3 & 63) << 4)) << 6) as u16,
        (((s3 >> 6) | (s4 << 2)) << 6) as u16,
    )
}

/// 标量解包。前置条件已由 [`check_row`] 确认。
fn unpack_scalar(source: &[u8], destination: &mut [u16], width: usize) {
    let quads = width / 4;
    // 四个紧凑的 10 bit 分量正好占五个字节。
    for (packed, out) in source
        .chunks_exact(5)
        .zip(destination.chunks_exact_mut(4))
        .take(quads)
    {
        if let (&[s0, s1, s2, s3, s4], [d0, d1, d2, d3]) = (packed, out) {
            (*d0, *d1) = first_pair(s0, s1, s2);
            (*d2, *d3) = second_pair(s2, s3, s4);
        }
    }
    // 宽度是偶数，所以剩下的要么是零个要么是两个分量。
    if width % 4 != 0 {
        let packed = source.get(quads * 5..);
        let out = destination.get_mut(quads * 4..);
        if let (Some(&[s0, s1, s2, ..]), Some([d0, d1, ..])) = (packed, out) {
            (*d0, *d1) = first_pair(s0, s1, s2);
        }
    }
}

/// NEON 解包整块的 16 个分量，返回处理了多少个分量。尺寸前置条件已由 [`check_row`]
/// 确认；所有内存访问都落在切片之内。
///
/// # Safety
///
/// 调用方所在的 CPU 必须支持 NEON。aarch64 的基线指令集包含 NEON，所以在 aarch64 上
/// 总是成立。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_neon_blocks(source: &[u8], destination: &mut [u16], width: usize) -> usize {
    use core::arch::aarch64::{
        uint8x16x2_t, vandq_u16, vcombine_u8, vdup_n_u8, vdupq_n_u16, vget_high_u8, vget_low_u8,
        vld1_u8, vld1q_s16, vld1q_u8, vmovl_u8, vorrq_u16, vqtbl2q_u8, vshll_n_u8, vshlq_u16,
        vst1q_u16,
    };

    // 十六个分量正好消费 20 个源字节。第二次加载从 src+12 起读 8 字节，触及 src+19，
    // 仍在这 20 字节之内——包括一行的最后一块。
    const LOW_INDICES: [u8; 16] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 20, 21, 22];
    const HIGH_INDICES: [u8; 16] = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 20, 21, 22, 23];
    const SHIFTS: [i16; 8] = [6, 4, 2, 0, 6, 4, 2, 0];

    // SAFETY: `LOW_INDICES` 是 16 个 u8 的常量数组，读 16 字节不越界。
    let low_indices = unsafe { vld1q_u8(LOW_INDICES.as_ptr()) };
    // SAFETY: `HIGH_INDICES` 是 16 个 u8 的常量数组，读 16 字节不越界。
    let high_indices = unsafe { vld1q_u8(HIGH_INDICES.as_ptr()) };
    // SAFETY: `SHIFTS` 是 8 个 i16 的常量数组，读 8 个元素不越界。
    let shifts = unsafe { vld1q_s16(SHIFTS.as_ptr()) };
    let mask = vdupq_n_u16(0xffc0);

    let blocks = width / 16;
    for (packed, out) in source
        .chunks_exact(20)
        .zip(destination.chunks_exact_mut(16))
        .take(blocks)
    {
        // SAFETY: `packed` 恰好 20 字节，从首地址读 16 字节不越界。
        let first_bytes = unsafe { vld1q_u8(packed.as_ptr()) };
        let Some(tail) = packed.get(12..20) else {
            continue;
        };
        // SAFETY: `tail` 恰好 8 字节，`vld1_u8` 读 8 字节不越界。
        let tail_bytes = unsafe { vld1_u8(tail.as_ptr()) };
        let bytes = uint8x16x2_t(first_bytes, vcombine_u8(tail_bytes, vdup_n_u8(0)));
        let low = vqtbl2q_u8(bytes, low_indices);
        let high = vqtbl2q_u8(bytes, high_indices);
        let first = vorrq_u16(
            vmovl_u8(vget_low_u8(low)),
            vshll_n_u8::<8>(vget_low_u8(high)),
        );
        let second = vorrq_u16(
            vmovl_u8(vget_high_u8(low)),
            vshll_n_u8::<8>(vget_high_u8(high)),
        );
        let first = vandq_u16(vshlq_u16(first, shifts), mask);
        let second = vandq_u16(vshlq_u16(second, shifts), mask);
        let (head, rest) = out.split_at_mut(8);
        // SAFETY: `head` 恰好 8 个 u16，`vst1q_u16` 写 8 个元素不越界。
        unsafe { vst1q_u16(head.as_mut_ptr(), first) };
        // SAFETY: `rest` 恰好 8 个 u16，`vst1q_u16` 写 8 个元素不越界。
        unsafe { vst1q_u16(rest.as_mut_ptr(), second) };
    }
    blocks * 16
}

/// 标量实现。
///
/// # Errors
///
/// `width` 不是偶数时返回 [`ErrorCode::InvalidArgument`]；源不足
/// `ceil(width * 10 / 8)` 字节或目的不足 `width` 个元素时返回
/// [`ErrorCode::OutOfBounds`]。
pub fn unpack_mpp_10bit_row_scalar(source: &[u8], destination: &mut [u16], width: usize) -> Status {
    check_row(source, destination, width)?;
    unpack_scalar(source, destination, width);
    Ok(())
}

/// 平台最优实现。结果与标量实现逐位相同。
///
/// # Errors
///
/// 同 [`unpack_mpp_10bit_row_scalar`]。
pub fn unpack_mpp_10bit_row(source: &[u8], destination: &mut [u16], width: usize) -> Status {
    check_row(source, destination, width)?;
    // SAFETY: NEON 是 aarch64 基线指令集的一部分，这台 CPU 一定支持。
    #[cfg(target_arch = "aarch64")]
    let done = unsafe { unpack_neon_blocks(source, destination, width) };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0usize;
    let (Some(rest_source), Some(rest_destination)) =
        (source.get(done / 16 * 20..), destination.get_mut(done..))
    else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "紧凑 10 bit 解包的向量段越过了行尾",
        ));
    };
    unpack_scalar(rest_source, rest_destination, width - done);
    Ok(())
}

/// 这台机器上 [`unpack_mpp_10bit_row`] 是否走了向量化路径。只用于诊断与测试的覆盖
/// 判断——要能说出"NEON 那条真的跑过了"，而不是在 x86 上跑了两遍标量还报告一致。
#[must_use]
pub const fn vectorized_unpack_available() -> bool {
    cfg!(target_arch = "aarch64")
}
