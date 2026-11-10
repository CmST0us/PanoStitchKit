// SPDX-License-Identifier: LicenseRef-Proprietary

//! 相机与 rig。
//!
//! rig 可以有 N 路相机；具体配方限定 N 的取值（当前发布的配方只验证 N=2）。每一路由
//! [`CameraId`] 标识，rig 里的顺序不承载 master/slave 语义。

use pano_core::{CameraId, ClipId, Error, ErrorCode, MediaTime, Result, domain};

use crate::geometry::{CameraOpticalFrame, ImuFrame, RigFrame, Transform};

/// 镜头模型。不同模型的畸变参数含义不同，因此模型本身必须显式声明，不能靠"有几个
/// 系数"推断。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LensModel {
    /// 针孔 + 径向/切向畸变，5 或 8 个系数。
    PinholeBrownConrady,
    /// 等距鱼眼，最多 4 个径向系数。
    #[default]
    FisheyeEquidistant,
    /// 等立体角鱼眼。
    FisheyeEquisolid,
    /// f-theta 多项式：最多 10 个径向 + 2 个切向系数，可带统一模型的 xi 与传感器
    /// skew。OQ 系列的出厂标定用的是这一种。
    FThetaPolynomial,
}

/// 内参。单位是像素，主点使用像素中心约定（见 [`crate::geometry`]）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraIntrinsics {
    /// 镜头模型。
    pub model: LensModel,
    /// x 方向焦距。
    pub focal_length_x: f64,
    /// y 方向焦距。
    pub focal_length_y: f64,
    /// 主点 x。
    pub principal_point_x: f64,
    /// 主点 y。
    pub principal_point_y: f64,
    /// 径向畸变系数。数量由 model 决定。
    pub radial: Vec<f64>,
    /// 切向畸变系数。与径向分开存放：位置约定正是最容易在跨模块传递时错位的东西。
    pub tangential: Vec<f64>,
    /// 统一（Mei）模型的镜面参数。仅 f-theta 模型使用。
    pub xi: Option<f64>,
    /// 传感器 skew。绝大多数标定为 0，但不能假定它一定是 0。
    pub skew: Option<f64>,
    /// 传感器有效成像圆的半径（像素）。鱼眼用它界定有效区域。
    pub image_circle_radius: Option<f64>,
}

impl CameraIntrinsics {
    /// 焦距为正，系数数量与模型相符。
    #[must_use]
    pub fn valid(&self) -> bool {
        if self.focal_length_x <= 0.0 || self.focal_length_y <= 0.0 {
            return false;
        }
        if self.image_circle_radius.is_some_and(|radius| radius <= 0.0) {
            return false;
        }
        // xi 与 skew 只属于 f-theta 模型：把它们带到别的模型上没有定义，静默忽略会让
        // 标定看起来被接受了。
        match self.model {
            LensModel::PinholeBrownConrady => {
                if self.xi.is_some() || self.skew.is_some() {
                    return false;
                }
                (self.radial.len() == 3 || self.radial.len() == 6) && self.tangential.len() == 2
            }
            LensModel::FisheyeEquidistant | LensModel::FisheyeEquisolid => {
                if self.xi.is_some() || self.skew.is_some() {
                    return false;
                }
                self.radial.len() <= 4 && self.tangential.is_empty()
            }
            LensModel::FThetaPolynomial => self.radial.len() <= 10 && self.tangential.len() <= 2,
        }
    }
}

/// 卷帘读出方向。rolling shutter 的姿态补偿依赖它；未知不是"逐行从上到下"。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReadoutDirection {
    /// 未声明。
    #[default]
    Unspecified,
    /// 从上到下。
    TopToBottom,
    /// 从下到上。
    BottomToTop,
    /// 从左到右。
    LeftToRight,
    /// 从右到左。
    RightToLeft,
}

/// 一路相机的完整描述。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraDescriptor {
    /// 相机标识。
    pub id: CameraId,
    /// 内参。
    pub intrinsics: CameraIntrinsics,
    /// 相机光学系相对 rig 的外参。
    pub camera_to_rig: Transform<CameraOpticalFrame, RigFrame>,
    /// 读出方向。
    pub readout: ReadoutDirection,
    /// 整帧读出耗时。卷帘补偿需要它；全局快门为零。
    pub readout_duration: MediaTime,
    /// 该路输入图像的宽。
    pub width: u32,
    /// 该路输入图像的高。
    pub height: u32,
}

impl CameraDescriptor {
    /// 标识、尺寸、内参与读出声明都自洽。
    #[must_use]
    pub fn valid(&self) -> bool {
        if !self.id.valid() {
            return false;
        }
        if self.width == 0 || self.height == 0 {
            return false;
        }
        if !self.intrinsics.valid() {
            return false;
        }
        // 卷帘读出时长非零却没声明方向，是缺失而不是"默认从上到下"。
        !(self.readout_duration.valid()
            && self.readout_duration.value() != 0
            && self.readout == ReadoutDirection::Unspecified)
    }
}

/// 多相机装配体。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraRig {
    cameras: Vec<CameraDescriptor>,
    imu_to_rig: Transform<ImuFrame, RigFrame>,
}

impl CameraRig {
    /// 校验并构造。
    ///
    /// # Errors
    ///
    /// 没有相机或 [`CameraId`] 重复返回 [`ErrorCode::InvalidArgument`]；相机描述不完整
    /// 返回 [`ErrorCode::InvalidFormat`]。
    pub fn new(
        cameras: Vec<CameraDescriptor>,
        imu_to_rig: Transform<ImuFrame, RigFrame>,
    ) -> Result<Self> {
        if cameras.is_empty() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "rig 至少需要一路相机",
            ));
        }
        if let Some(camera) = cameras.iter().find(|camera| !camera.valid()) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "相机描述不完整",
            )
            .with("camera", camera.id.value()));
        }
        // CameraId 必须唯一：它是标签，不是下标。
        for (outer, camera) in cameras.iter().enumerate() {
            if cameras
                .iter()
                .skip(outer + 1)
                .any(|other| other.id == camera.id)
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "同一个 CameraID 在 rig 中出现多次",
                )
                .with("camera", camera.id.value()));
            }
        }
        Ok(Self {
            cameras,
            imu_to_rig,
        })
    }

    /// 全部相机。
    #[must_use]
    pub fn cameras(&self) -> &[CameraDescriptor] {
        &self.cameras
    }

    /// 相机数。
    #[must_use]
    pub fn camera_count(&self) -> usize {
        self.cameras.len()
    }

    /// 按 [`CameraId`] 取。缺该路返回 `None`，不返回"第 0 路"。
    #[must_use]
    pub fn camera(&self, id: CameraId) -> Option<&CameraDescriptor> {
        self.cameras.iter().find(|camera| camera.id == id)
    }

    /// IMU 到 rig 的变换。
    #[must_use]
    pub fn imu_to_rig(&self) -> &Transform<ImuFrame, RigFrame> {
        &self.imu_to_rig
    }

    /// 从一路相机的光学系到另一路的光学系。
    ///
    /// 由两路各自的外参推导，而不是另存一份"相对外参"再期待两者一致。
    ///
    /// # Errors
    ///
    /// 任一路不在 rig 中时返回 [`ErrorCode::InvalidArgument`]。
    pub fn between(
        &self,
        from: CameraId,
        to: CameraId,
    ) -> Result<Transform<CameraOpticalFrame, CameraOpticalFrame>> {
        let (Some(source), Some(target)) = (self.camera(from), self.camera(to)) else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "rig 中不存在该相机",
            )
            .with("from", from.value())
            .with("to", to.value()));
        };
        Ok(target.camera_to_rig.inverse() * source.camera_to_rig)
    }
}

/// 采集内容的描述。由 Importer 提供，只读。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CaptureDescriptor {
    /// 片段标识。
    pub clip: ClipId,
    /// 机型标识。领域算法不解析它，只有 `CameraProfile` 在边界上转换一次。
    pub product_schema: String,
    /// 该采集使用的时间轴 timescale。
    pub timescale: i32,
    /// 帧数。
    pub frame_count: u64,
    /// 元数据是否包含标定。缺失与"值为零"必须不同。
    pub has_calibration: bool,
    /// 元数据是否包含 IMU 样本。
    pub has_imu_samples: bool,
}

impl CaptureDescriptor {
    /// 片段、机型与 timescale 都已指定。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.clip.valid() && !self.product_schema.is_empty() && self.timescale > 0
    }
}
