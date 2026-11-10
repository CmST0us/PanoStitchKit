// SPDX-License-Identifier: LicenseRef-Proprietary

//! 一帧的多路观测。
//!
//! 旧接口用两个同类型参数的先后顺序表示 master/slave，调用方必须记住"先 slave 后
//! master"这类约定，传反了不会报错，只会得到一张接缝错位的全景图。这里每一路观测都由
//! [`CameraId`] 标记，顺序不承载语义。

use pano_contracts::ImageSurface;
use pano_core::{CameraId, FrameId, MediaTime};

/// 一路相机在某一时刻的观测。
#[derive(Clone, Debug, Default)]
pub struct CameraObservation {
    /// 相机。
    pub camera: CameraId,
    /// 呈现时间。
    pub presentation_time: MediaTime,
    /// 画面。
    pub image: ImageSurface,
    /// 这一帧的时长。解码器手里有它，丢字段的地方不会报错，所以它在这里。
    pub duration: MediaTime,
}

/// 同一采集时刻的完整观测集合。构造后不可变。
#[derive(Clone, Debug, Default)]
pub struct FrameSet {
    id: FrameId,
    observations: Vec<CameraObservation>,
}

impl FrameSet {
    /// 以身份与观测构造。
    #[must_use]
    pub fn new(id: FrameId, observations: Vec<CameraObservation>) -> Self {
        Self { id, observations }
    }

    /// 帧身份。
    #[must_use]
    pub fn id(&self) -> &FrameId {
        &self.id
    }

    /// 全部观测。
    #[must_use]
    pub fn observations(&self) -> &[CameraObservation] {
        &self.observations
    }

    /// 路数。
    #[must_use]
    pub fn camera_count(&self) -> usize {
        self.observations.len()
    }

    /// 按 [`CameraId`] 取观测。缺该路时返回 `None`——不返回"第 0 路"。
    #[must_use]
    pub fn observation(&self, camera: CameraId) -> Option<&CameraObservation> {
        self.observations
            .iter()
            .find(|observation| observation.camera == camera)
    }

    /// 第一路的呈现时间，供诊断用；没有观测时为未初始化时间。
    #[must_use]
    pub fn first_presentation_time(&self) -> MediaTime {
        self.observations
            .first()
            .map(|observation| observation.presentation_time)
            .unwrap_or_default()
    }
}
