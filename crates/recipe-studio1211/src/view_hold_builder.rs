// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从标定与姿态样本构造 [`ViewHoldOptions`]。
//!
//! **这里不解析任何容器。** 旧实现有五个入口，分别吃 `DNG` 元数据、视频元数据、视频
//! 元数据 + 切片时序……差别全在"从哪儿把这几个值取出来"，而真正的计算只有两行：
//!
//! ```text
//! panorama_to_imu = normalize(camera_imu_extrinsic × extrinsic_quaternion(p, y, r))
//! reverse_scan    = sensor_direction < 0
//! ```
//!
//! 把取值和计算缝在一起，就得为每一种元数据来源复制一遍那两行——旧实现正是如此，五个
//! 入口里有四个是转发壳。所以这里只收**已经取出来的**值：容器解析留在调用方，配方不认识
//! `DNG` 也不认识 `MP4`。
//!
//! ## `panorama_to_imu` 的乘法顺序不能反
//!
//! `camera_imu_extrinsic × panorama_to_raw`——先把全景方向转到原始相机系，再转到 `IMU` 系。
//! 反过来写同样能得到一个单位四元数，画面也不会崩，只是整体转了一个固定角度；在静止
//! 画面上几乎看不出来，一转动就散。
//!
//! C++ 源文件没有关闭浮点收缩，本模块允许最低有效位级别的差异。

use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::pano_mesh::LensCalibration;
use crate::panorama_remap::dji_extrinsic_quaternion;
use crate::quaternion_slerp::normalized_for_dji_view_hold;
use crate::view_hold::{ViewHoldOptions, ViewHoldSampleLayout};

fn finite_quaternion(value: &Quaternion) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite() && value.w.is_finite()
}

fn assemble(
    panorama_to_imu: Quaternion,
    attitudes: &[Quaternion],
    reference_imu_to_world: &Quaternion,
    sensor_direction: i32,
    layout: ViewHoldSampleLayout,
) -> Result<ViewHoldOptions> {
    if !finite_quaternion(reference_imu_to_world) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "参考 IMU 姿态不是有效的四元数",
        ));
    }
    if attitudes.is_empty() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "没有姿态样本",
        ));
    }
    if !attitudes.iter().all(finite_quaternion) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "姿态序列里有无效的四元数",
        ));
    }
    Ok(ViewHoldOptions {
        enabled: true,
        reference_imu_to_world: normalized_for_dji_view_hold(reference_imu_to_world),
        current_imu_to_world: attitudes.to_vec(),
        // **原样存，不再归一化一次。** panorama_to_imu_from_calibration 已经归一化过，再来
        // 一次会在末位上与旧实现分叉——归一化不是幂等的：`x * (1/|q|)` 里的 `|q|` 第二次
        // 算出来未必恰好是 1.0。直接给 panorama_to_imu 的那两个入口在调用这里之前自己
        // 归一化一次，对应旧实现的同一处。
        panorama_to_imu,
        // 负号表示自底向上扫描。取不到时调用方传 0，那是"不反转"，不是猜测。
        reverse_scan: sensor_direction < 0,
        sample_layout: layout,
    })
}

fn checked_panorama_to_imu(panorama_to_imu: &Quaternion) -> Result<Quaternion> {
    if !finite_quaternion(panorama_to_imu) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "panoramaToImu 不是有效的四元数",
        ));
    }
    Ok(normalized_for_dji_view_hold(panorama_to_imu))
}

/// 主镜头标定 → 全景到 `IMU` 的旋转。
///
/// 只读 master：两颗镜头的外参不同，但 `ViewHold` 是**整幅全景**的稳定，全景的基准就是
/// 主镜头。改用 slave 会让稳定的参考系偏转一个双目夹角。
///
/// # Errors
///
/// 外参四元数或欧拉角非有限时返回 [`ErrorCode::InvalidFormat`]。
pub fn panorama_to_imu_from_calibration(master: &LensCalibration) -> Result<Quaternion> {
    if !finite_quaternion(&master.camera_imu_extrinsic) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "主镜头的相机到 IMU 外参四元数无效",
        ));
    }
    if !master.pitch.is_finite() || !master.yaw.is_finite() || !master.roll.is_finite() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "主镜头的欧拉角无效",
        ));
    }
    let panorama_to_raw = dji_extrinsic_quaternion(master.pitch, master.yaw, master.roll);
    // 顺序见模块文档：先全景→原始相机，再原始相机→IMU。
    Ok(normalized_for_dji_view_hold(
        &master.camera_imu_extrinsic.multiplied(panorama_to_raw),
    ))
}

/// 逐行姿态的 `ViewHold`。
///
/// `sensor_direction` 是 `DNG`/视频元数据里的扫描方向，为负表示自底向上，此时样本序要反着
/// 用。取不到时传 0——**不是**猜一个方向：猜错会让 `ViewHold` 的校正随时间倒放。
///
/// # Errors
///
/// 标定无效、参考姿态无效（[`ErrorCode::InvalidArgument`]）、姿态序列为空或含无效
/// 四元数（[`ErrorCode::InvalidFormat`]）时返回错误。
pub fn build_view_hold(
    master: &LensCalibration,
    current_imu_to_world: &[Quaternion],
    reference_imu_to_world: &Quaternion,
    sensor_direction: i32,
) -> Result<ViewHoldOptions> {
    let panorama_to_imu = panorama_to_imu_from_calibration(master)?;
    assemble(
        panorama_to_imu,
        current_imu_to_world,
        reference_imu_to_world,
        sensor_direction,
        ViewHoldSampleLayout::NormalizedEndpoints,
    )
}

/// 已知 `panorama_to_imu` 时的版本：静态 remap 复用同一份表，不必每帧再从标定算一次。
///
/// # Errors
///
/// `panorama_to_imu` 或参考姿态无效时返回 [`ErrorCode::InvalidArgument`]；姿态序列为空
/// 或含无效四元数时返回 [`ErrorCode::InvalidFormat`]。
pub fn build_view_hold_from_panorama_to_imu(
    panorama_to_imu: &Quaternion,
    current_imu_to_world: &[Quaternion],
    reference_imu_to_world: &Quaternion,
    sensor_direction: i32,
) -> Result<ViewHoldOptions> {
    assemble(
        checked_panorama_to_imu(panorama_to_imu)?,
        current_imu_to_world,
        reference_imu_to_world,
        sensor_direction,
        ViewHoldSampleLayout::NormalizedEndpoints,
    )
}

/// 滚动快门：姿态由 `sample_slice_attitudes()` 按**切片中心**求出。
///
/// 与上面那对只差一件事——`sample_layout` 变成 `SliceCenters`。单列成入口就是为了把这个
/// 耦合钉死：样本是按切片中心算出来的，再按行的归一化端点去索引会整体错半个切片，而画面
/// 只是略微错位，不报错。
///
/// # Errors
///
/// 同 [`build_view_hold`]。
pub fn build_slice_view_hold(
    master: &LensCalibration,
    slice_centre_attitudes: &[Quaternion],
    reference_imu_to_world: &Quaternion,
    sensor_direction: i32,
) -> Result<ViewHoldOptions> {
    let panorama_to_imu = panorama_to_imu_from_calibration(master)?;
    assemble(
        panorama_to_imu,
        slice_centre_attitudes,
        reference_imu_to_world,
        sensor_direction,
        ViewHoldSampleLayout::SliceCenters,
    )
}

/// [`build_slice_view_hold`] 的已知 `panorama_to_imu` 版本。
///
/// # Errors
///
/// 同 [`build_view_hold_from_panorama_to_imu`]。
pub fn build_slice_view_hold_from_panorama_to_imu(
    panorama_to_imu: &Quaternion,
    slice_centre_attitudes: &[Quaternion],
    reference_imu_to_world: &Quaternion,
    sensor_direction: i32,
) -> Result<ViewHoldOptions> {
    assemble(
        checked_panorama_to_imu(panorama_to_imu)?,
        slice_centre_attitudes,
        reference_imu_to_world,
        sensor_direction,
        ViewHoldSampleLayout::SliceCenters,
    )
}
