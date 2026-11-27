// SPDX-License-Identifier: LicenseRef-Proprietary

//! Core ML 输出张量的 strided 回读。

use core::ffi::c_void;

use pano_core::half::decode_binary16;

/// 是否全部为有限值。不提前退出，让循环可以向量化。
pub(crate) fn all_finite(values: &[f32]) -> bool {
    let mut non_finite = 0_u32;
    for value in values {
        non_finite |= u32::from((value.to_bits() & 0x7f80_0000) == 0x7f80_0000);
    }
    non_finite == 0
}

/// IEEE 754 binary16 切片是否全部为有限值（指数全 1 `0x7c00` 为 Inf/NaN）。
pub(crate) fn all_finite_f16(values: &[u16]) -> bool {
    let mut non_finite = 0_u32;
    for &bits in values {
        non_finite |= u32::from((bits & 0x7c00) == 0x7c00);
    }
    non_finite == 0
}

/// 读一段物理连续的元素到 `output`，返回它们是否全部有限。
///
/// # Safety
///
/// `source` 按元素类型（`half` 为真时是 `u16`，否则是 `f32`）对齐，且从第 `offset`
/// 个元素起的 `output.len()` 个元素都在同一块有效、不被修改的存储内。
unsafe fn read_run(source: *const c_void, half: bool, offset: usize, output: &mut [f32]) -> bool {
    if half {
        let start = source.cast::<u16>().wrapping_add(offset);
        // SAFETY: 调用方保证 `start` 起的 `output.len()` 个 `u16` 有效、对齐且不被修改。
        let input = unsafe { core::slice::from_raw_parts(start, output.len()) };
        // binary16 → f32 是精确展宽，包括有符号零与次正规数。
        for (value, &bits) in output.iter_mut().zip(input) {
            *value = decode_binary16(bits);
        }
    } else {
        let start = source.cast::<f32>().wrapping_add(offset);
        // SAFETY: 调用方保证 `start` 起的 `output.len()` 个 `f32` 有效、对齐且不被修改。
        let input = unsafe { core::slice::from_raw_parts(start, output.len()) };
        output.copy_from_slice(input);
    }
    all_finite(output)
}

/// 按跨度把一个张量读成密集行主序。有非有限的逻辑元素时返回 `false`。
///
/// 只合并物理连续的后缀维；尺寸为 1 的维不约束跨度。padded 的行成为各自的段，
/// 转置或完全 strided 的张量退化为逐元素读取。
///
/// # Safety
///
/// - `shape` 与 `strides` 等长且各项为正，元素总数等于 `output.len()`，跨度范围不溢出；
/// - `source` 按元素类型对齐，覆盖该 strided 布局的全部元素，且在调用期间有效、不被
///   修改；`output` 是独立的存储。
pub(crate) unsafe fn read_tensor(
    source: *const c_void,
    half: bool,
    shape: &[usize],
    strides: &[usize],
    output: &mut [f32],
) -> bool {
    // 下面的乘加都以已校验的元素总数与跨度范围为上界，不会溢出。
    let mut run = 1_usize;
    let mut prefix = shape.len();
    while prefix > 0 {
        let axis = prefix - 1;
        if shape[axis] != 1 && strides[axis] != run {
            break;
        }
        run *= shape[axis];
        prefix -= 1;
    }
    let mut cursor = vec![0_usize; prefix];
    let mut flat = 0_usize;
    while flat < output.len() {
        let offset: usize = cursor
            .iter()
            .zip(strides)
            .map(|(&index, &stride)| index * stride)
            .sum();
        let Some(segment) = output.get_mut(flat..flat + run) else {
            return false;
        };
        // SAFETY: `offset` 与段长都落在调用方保证的 strided 布局之内。
        if !unsafe { read_run(source, half, offset, segment) } {
            return false;
        }
        for axis in (0..prefix).rev() {
            cursor[axis] += 1;
            if cursor[axis] < shape[axis] {
                break;
            }
            cursor[axis] = 0;
        }
        flat += run;
    }
    true
}

/// 按跨度把 `Float16` 输出张量直接读成密集行主序 `u16`（零半精度展宽开销）。有非有限逻辑元素时返回 `false`。
///
/// # Safety
///
/// - `shape` 与 `strides` 等长且各项为正，元素总数等于 `output.len()`，跨度范围不溢出；
/// - `source` 按 `u16` 对齐，覆盖该 strided 布局的全部元素，且在调用期间有效、不被修改；
/// - `output` 是独立的可写存储。
pub(crate) unsafe fn read_tensor_f16(
    source: *const c_void,
    shape: &[usize],
    strides: &[usize],
    output: &mut [u16],
) -> bool {
    let mut run = 1_usize;
    let mut prefix = shape.len();
    while prefix > 0 {
        let axis = prefix - 1;
        if shape[axis] != 1 && strides[axis] != run {
            break;
        }
        run *= shape[axis];
        prefix -= 1;
    }
    let mut cursor = vec![0_usize; prefix];
    let mut flat = 0_usize;
    while flat < output.len() {
        let offset: usize = cursor
            .iter()
            .zip(strides)
            .map(|(&index, &stride)| index * stride)
            .sum();
        let Some(segment) = output.get_mut(flat..flat + run) else {
            return false;
        };
        let start = source.cast::<u16>().wrapping_add(offset);
        // SAFETY: `offset` 与 `run` 已由调用方保证落在有效、对齐、只读的 `u16` 存储内。
        let input = unsafe { core::slice::from_raw_parts(start, segment.len()) };
        segment.copy_from_slice(input);
        if !all_finite_f16(segment) {
            return false;
        }
        for axis in (0..prefix).rev() {
            cursor[axis] += 1;
            if cursor[axis] < shape[axis] {
                break;
            }
            cursor[axis] = 0;
        }
        flat += run;
    }
    true
}
