// SPDX-License-Identifier: LicenseRef-Proprietary

//! studio1211 配方的接缝求解与放大。
//!
//! 接缝是全景图上两路交接的那条线。它的每一处都决定该列取哪一路的像素，因此这里的
//! 平局规则、取整方向和边界分支都是数值契约的一部分——差一行在成片上就是一条可见的
//! 错位。
//!
//! ## 浮点收缩
//!
//! C++ 源文件在文件顶部（所有函数之前）写了 `#pragma clang fp contract(off)`，覆盖
//! 整个文件，因此本模块全部逐位一致。注意 C++ 的 `CMakeLists.txt` 注释说 `seam.cpp` 在旧工程
//! 中**没有**加 `-ffp-contract=off` 编译选项——那说的是编译选项；源码里的 pragma
//! 跟着源文件走，仍然生效。迁移时漏掉它，代价场会与参考实现差一个 ulp——接缝随之在
//! 等代价的区域里选到相邻的一行。显式的 `std::fma` 写成 [`f32::mul_add`]。

use pano_core::{Error, ErrorCode, Result, domain};

/// `i32::MAX` 作为 `usize`。
// i32::MAX 为正，转换无损。
const MAX_INT32: usize = i32::MAX as usize;

/// AI Sep 渲染缓冲的源接缝列数。
const AI_SEAM_WIDTH: usize = 120;
/// AI Sep 渲染缓冲的源网格行数。
const AI_SEAM_HEIGHT: usize = 48;

fn invalid_argument(what: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, what)
}

/// 三邻居动态规划求水平接缝。
///
/// `cost` 是行主序的 `height × width` 代价矩阵，返回每一列的行号。
///
/// 平局规则不是实现细节：除底边前驱分支外，平局保持当前行；底边分支使用 `<=`，因此
/// 平局时改选上方。这两条规则与参考实现一致，改动会让接缝在代价平坦的区域整体偏移。
///
/// C++ 的 `stepPenalty` 默认值为 `0.1F`。
///
/// # Errors
///
/// 尺寸为零、溢出、与 `cost` 长度不符、高度超过 `i32`，或步进惩罚非有限、为负时返回
/// [`ErrorCode::InvalidArgument`]；代价矩阵含非有限值时同样返回
/// [`ErrorCode::InvalidArgument`]。
pub fn find_horizontal_seam(
    cost: &[f32],
    width: usize,
    height: usize,
    step_penalty: f32,
) -> Result<Vec<i32>> {
    if width == 0
        || height == 0
        || width.checked_mul(height) != Some(cost.len())
        || !step_penalty.is_finite()
        || step_penalty < 0.0
        || height > MAX_INT32
    {
        return Err(invalid_argument("水平接缝的代价矩阵或步进惩罚非法"));
    }
    if cost.iter().any(|value| !value.is_finite()) {
        return Err(invalid_argument("代价矩阵含非有限值"));
    }

    let mut previous: Vec<f32> = (0..height).map(|y| cost[y * width]).collect();
    let mut current = vec![0.0_f32; height];
    let mut direction = vec![0_i8; width * height];

    for x in 1..width {
        for y in 0..height {
            let mut best = previous[y];
            let mut step = 0_i8;
            if y == 0 {
                // 顶边：只有向下一个前驱，平局保持当前行。
                if height > 1 && previous[1] + step_penalty < best {
                    best = previous[1] + step_penalty;
                    step = 1;
                }
            } else if y + 1 == height {
                // 底边：这里用 `<=`，平局时改选上方。这与其余分支不同，是参考实现的
                // 行为，不是笔误。
                let candidate = previous[y - 1] + step_penalty;
                if candidate <= best {
                    best = candidate;
                    step = -1;
                }
            } else {
                let up = previous[y - 1] + step_penalty;
                if up < best {
                    best = up;
                    step = -1;
                }
                let down = previous[y + 1] + step_penalty;
                if down < best {
                    best = down;
                    step = 1;
                }
            }
            current[y] = cost[y * width + x] + best;
            direction[x * height + y] = step;
        }
        core::mem::swap(&mut previous, &mut current);
    }

    let mut best_row = 0_usize;
    for y in 1..height {
        if previous[y] < previous[best_row] {
            best_row = y;
        }
    }
    let mut seam = vec![0_i32; width];
    seam[width - 1] = row_to_i32(best_row);
    for x in (1..width).rev() {
        let step = direction[x * height + best_row];
        // 前驱方向保证行号留在 [0, height) 内。
        best_row = best_row.wrapping_add_signed(isize::from(step));
        seam[x - 1] = row_to_i32(best_row);
    }
    Ok(seam)
}

/// 行号转 `i32`。调用方已保证行号不超过 `i32::MAX`。
fn row_to_i32(row: usize) -> i32 {
    i32::try_from(row).unwrap_or(i32::MAX)
}

/// 把接缝放大到目标网格：X 方向半像素线性插值，Y 方向半像素缩放后最近舍入。
///
/// 半像素偏移来自像素中心约定；省掉它会让接缝整体偏移半个像素。
///
/// # Errors
///
/// 尺寸为零、超过 `i32` 或 `seam` 长度不等于 `source_width` 时返回
/// [`ErrorCode::InvalidArgument`]；接缝行号落在源网格之外时返回
/// [`ErrorCode::OutOfBounds`]。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "逐位复刻 C++ 的 static_cast<float> 与 static_cast<int32_t>"
)]
pub fn upscale_seam_precise(
    seam: &[i32],
    source_width: usize,
    source_height: usize,
    destination_width: usize,
    destination_height: usize,
) -> Result<Vec<i32>> {
    if source_width == 0
        || source_height == 0
        || destination_width == 0
        || destination_height == 0
        || seam.len() != source_width
        || source_width > MAX_INT32
        || source_height > MAX_INT32
        || destination_width > MAX_INT32
        || destination_height > MAX_INT32
    {
        return Err(invalid_argument("接缝放大的尺寸非法"));
    }
    if seam
        .iter()
        .any(|&row| usize::try_from(row).map_or(true, |row| row >= source_height))
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::OutOfBounds,
            "源接缝的行号超出其网格",
        ));
    }

    let horizontal_scale = destination_width as f32 / source_width as f32;
    let vertical_scale = destination_height as f32 / source_height as f32;
    let final_source_x = (source_width - 1) as f32;
    let final_destination_y = (destination_height - 1) as i32;
    let final_source_column = (source_width - 1) as i32;

    let output = (0..destination_width)
        .map(|x| {
            // 半像素偏移来自像素中心约定；省掉它接缝会整体偏移半像素。
            // 两端均为有限值，clamp 与 C++ std::clamp 等价。
            let source_x = ((x as f32 + 0.5) / horizontal_scale - 0.5).clamp(0.0, final_source_x);
            let first = source_x.floor() as i32;
            let second = (first + 1).min(final_source_column);
            let fraction = source_x - first as f32;
            // first、second 均落在 [0, source_width) 内。
            let first_row = seam[first as usize] as f32;
            let second_row = seam[second as usize] as f32;
            let interpolated = (1.0 - fraction).mul_add(first_row, fraction * second_row);
            let destination_y = (interpolated + 0.5).mul_add(vertical_scale, -0.5);
            // std::round 是半值远离零，与 f32::round 相同。
            (destination_y.round() as i32).clamp(0, final_destination_y)
        })
        .collect();
    Ok(output)
}

/// AI Sep 渲染缓冲的专用放大：源网格固定为 48 行 × 120 列。
///
/// 缺失或长度不为 120 的接缝**填充中心行**，而不是报错——这是参考实现的行为：AI 推理
/// 可能没有产出接缝，此时退化为直线接缝而不是让整帧失败。
///
/// # Errors
///
/// 目标尺寸为零或超过 `i32` 时返回 [`ErrorCode::InvalidArgument`]；其余错误同
/// [`upscale_seam_precise`]。
pub fn upscale_ai_seam_to_buffer(
    seam: &[i32],
    destination_width: usize,
    destination_height: usize,
) -> Result<Vec<i32>> {
    if destination_width == 0
        || destination_height == 0
        || destination_width > MAX_INT32
        || destination_height > MAX_INT32
    {
        return Err(invalid_argument("AI 接缝缓冲尺寸非法"));
    }
    // 参考实现：缺失或长度不为 120 的接缝退化为中心行的直线接缝，而不是让整帧失败
    // ——AI 推理可能没有产出接缝。
    if seam.len() != AI_SEAM_WIDTH {
        return Ok(vec![row_to_i32(destination_height / 2); destination_width]);
    }
    upscale_seam_precise(
        seam,
        AI_SEAM_WIDTH,
        AI_SEAM_HEIGHT,
        destination_width,
        destination_height,
    )
}
