// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景后置渲染的全局旋转矩阵合成。
//!
//! 3×3 单精度矩阵在这里刻意规定为**行主序**（`values[row * 3 + column]`），好让 Metal
//! 的列向量布局与 `GLKMatrix3` 的转置约定都不泄漏到调用方。渲染时按数学意义计算
//! `direction = M * direction`。
//!
//! 与 [`crate::eis_rotation`] 的 [`EisRotation3d`](crate::eis_rotation::EisRotation3d)
//! （行主序 double）和 [`EisMatrix4`]（列主序 float）都不是同一个类型——这三者混用过
//! 一次就会调半天，所以名字和注释都写死。
//!
//! C++ 源文件没有关闭浮点收缩；显式的 `std::fma` 写成 `mul_add`，其余保留普通乘加。

use pano_contracts::global_rotation::finite_non_degenerate_rotation;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::eis_rotation::EisMatrix4;
use crate::eis_runtime::EisRuntimeMatrix3;

/// 与契约层的那个**逐字相同**，直接复用。
pub use pano_contracts::GlobalRotation3;

type Matrix3Array = [f32; 9];

/// `MLTEisCylinderNode` 与 `FisheyeToCylinderEisPipeline` 在每帧后置球面旋转前无条件构造
/// 的 `GLKMatrix3` 里的余弦：产品 `cosf(pi/2)` 的精确 float 结果。
const DJI_CYLINDER_BASE_COS: f32 = -4.371_139e-8;
/// 矩阵按数学行列解释为 Ry(-pi/2)，并位于 runtime 矩阵右侧。
const DJI_CYLINDER_BASE_ROTATION: Matrix3Array = [
    DJI_CYLINDER_BASE_COS,
    0.0,
    -1.0,
    0.0,
    1.0,
    0.0,
    1.0,
    0.0,
    DJI_CYLINDER_BASE_COS,
];

/// 基变换 `C = [[0,0,1],[0,-1,0],[1,0,0]]`。
const COORDINATE_CHANGE: Matrix3Array = [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0];

fn element(matrix: &Matrix3Array, row: usize, column: usize) -> f32 {
    matrix[row * 3 + column]
}

fn multiply(left: &Matrix3Array, right: &Matrix3Array) -> Matrix3Array {
    let mut result = [0.0_f32; 9];
    for row in 0..3 {
        for column in 0..3 {
            let mut value = 0.0_f32;
            for inner in 0..3 {
                value += element(left, row, inner) * element(right, inner, column);
            }
            result[row * 3 + column] = value;
        }
    }
    result
}

fn multiply_studio_d_and_e(direction: &Matrix3Array, eis: &Matrix3Array) -> Matrix3Array {
    let mut result = [0.0_f32; 9];
    for row in 0..3 {
        for column in 0..3 {
            // EisWrapper 的 arm64 指令顺序是先独立计算 inner=1，再用两次 FMA 合入
            // inner=0/2；不能用通用的 0→1→2 累加代替，否则真实 D/E 会出现数十 ULP 的
            // 低位差异。
            let middle = element(direction, row, 1) * element(eis, 1, column);
            let with_first = element(direction, row, 0).mul_add(element(eis, 0, column), middle);
            result[row * 3 + column] =
                element(direction, row, 2).mul_add(element(eis, 2, column), with_first);
        }
    }
    result
}

fn transpose(matrix: &Matrix3Array) -> Matrix3Array {
    let mut result = [0.0_f32; 9];
    for row in 0..3 {
        for column in 0..3 {
            result[row * 3 + column] = element(matrix, column, row);
        }
    }
    result
}

/// 复现 `PanoRenderer` 的正式全局矩阵链。
///
/// ```text
/// A = DirectionLock * EisAndHorizontal
/// M = (Cᵀ * A * C)ᵀ
/// B = Ry(-π/2)，其中 cos(π/2) 保留产品的 float 常量
/// result = userRotation * M * B
/// ```
///
/// 其中 `C = [[0,0,1],[0,-1,0],[1,0,0]]`。两个 [`EisMatrix4`] 虽然按列主序保存，但会
/// 先按其数学行列值读取；返回值始终是明确的行主序。
///
/// B 是 `MLTEisCylinderNode` / `FisheyeToCylinderEisPipeline` **无条件**传给后置
/// `sphereRotate` 的固定 cylinder 坐标基，不是用户 Euler，也**不能**放到 M 左侧。
///
/// # Errors
///
/// 任一矩阵包含非有限值或已经退化时返回 [`ErrorCode::InvalidArgument`]。
pub fn compose_global_rotation(
    direction_lock: &EisMatrix4,
    eis_and_horizontal: &EisMatrix4,
    user_rotation: &GlobalRotation3,
) -> Result<GlobalRotation3> {
    let mut direction = [0.0_f32; 9];
    let mut eis = [0.0_f32; 9];
    for row in 0..3 {
        for column in 0..3 {
            direction[row * 3 + column] = direction_lock.at(row, column);
            eis[row * 3 + column] = eis_and_horizontal.at(row, column);
        }
    }
    if !finite_non_degenerate_rotation(&direction)
        || !finite_non_degenerate_rotation(&eis)
        || !finite_non_degenerate_rotation(&user_rotation.values)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "DJI 全局旋转矩阵包含非有限值或已经退化",
        ));
    }

    // Cylinder wrapper 的 9 个连续 float 按行看是 Cᵀ*(D*E)*C，但
    // `Matrix_GLKMatrix3Tofloat3x3` 把每三项原样作为 Metal 的一列，所以 shader 中 M*d
    // 的数学矩阵是整体的转置。C 对称且 C⁻¹=Cᵀ=C。
    let product = multiply_studio_d_and_e(&direction, &eis);
    let converted = transpose(&multiply(
        &multiply(&COORDINATE_CHANGE, &product),
        &COORDINATE_CHANGE,
    ));
    Ok(GlobalRotation3 {
        values: multiply(
            &user_rotation.values,
            &multiply(&converted, &DJI_CYLINDER_BASE_ROTATION),
        ),
    })
}

/// 从**已经合成好的** Studio 视图矩阵接着做。
///
/// 把 double 行主序的 `(Cᵀ·(D·E)·C)ᵀ` 收窄为 float，再按产品顺序组成
/// `userRotation * studioView * Ry(-π/2)`。
///
/// 与 [`compose_global_rotation`] 的区别只在**起点**：那一条从 D 与 E 开始，自己算
/// `D*E` 与基变换；这一条接的是
/// [`compose_studio_view_matrix`](crate::eis_runtime::compose_studio_view_matrix) 的
/// 产物。逐帧驱动走的是后者——`D*E` 的收窄顺序是契约（先窄到 float 再用 FMA 相乘），
/// 让它在两处各算一遍就是留两份可以分叉的事实。
///
/// # Errors
///
/// 收窄不了（非有限、超出 float 范围）或退化时**拒绝**，不给一个看起来合法的矩阵。
#[expect(
    clippy::cast_possible_truncation,
    reason = "范围已校验，收窄到 float 是参考实现的契约"
)]
pub fn osmo360_global_rotation(
    studio_view: &EisRuntimeMatrix3,
    user_rotation: &GlobalRotation3,
) -> Result<GlobalRotation3> {
    let mut studio = [0.0_f32; 9];
    for (target, &value) in studio.iter_mut().zip(studio_view.row_major.iter()) {
        // 收窄不了就拒绝。给一个饱和到 float 最大值的矩阵会让渲染"成功"，而画面绕着
        // 一个毫无意义的轴转。
        if !value.is_finite() || value > f64::from(f32::MAX) || value < -f64::from(f32::MAX) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "EIS 全局矩阵无法收窄为有限 float",
            ));
        }
        *target = value as f32;
    }
    if !finite_non_degenerate_rotation(&studio)
        || !finite_non_degenerate_rotation(&user_rotation.values)
    {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "EIS 或用户全局矩阵已经退化",
        ));
    }
    Ok(GlobalRotation3 {
        values: multiply(
            &user_rotation.values,
            &multiply(&studio, &DJI_CYLINDER_BASE_ROTATION),
        ),
    })
}
