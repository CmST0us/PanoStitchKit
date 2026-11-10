// SPDX-License-Identifier: LicenseRef-Proprietary

//! 按 PTS 配对多路解码输出。
//!
//! 解码器会重排，两路的输出顺序也不保证一致，因此配对必须按归一化后的呈现时间做，
//! 而不是按到达顺序。默认严格匹配：缺眼、重复时间戳都返回明确错误，而不是凑合出一帧。
//! 允许容差的配对必须由 profile 显式声明——它不能被当作"更宽容一点"的默认值悄悄套用
//! 到所有机型上。

use core::cmp::Ordering;
use core::fmt::Write as _;
use std::collections::VecDeque;

use pano_core::{
    CameraId, ClipId, Epoch, Error, ErrorCode, FrameId, MediaTime, Result, Status, domain,
};

use crate::frame_set::{CameraObservation, FrameSet};

/// 配对策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinPolicy {
    /// 允许的时间差。默认 `None`：两路必须落在同一个呈现时刻。
    pub tolerance: Option<MediaTime>,
    /// 每路允许积压的观测数。超过它说明另一路已经落后太多，属于预算问题，应当报错
    /// 而不是无界缓存。
    pub max_pending: usize,
}

impl Default for JoinPolicy {
    fn default() -> Self {
        Self {
            tolerance: None,
            max_pending: 8,
        }
    }
}

#[derive(Debug)]
struct Queue {
    camera: CameraId,
    observations: VecDeque<CameraObservation>,
}

/// 按呈现时间配对的多路观测。
#[derive(Debug)]
pub struct FrameJoiner {
    clip: ClipId,
    epoch: Epoch,
    policy: JoinPolicy,
    queues: Vec<Queue>,
    next_sequence: u64,
    end_of_stream: bool,
}

impl FrameJoiner {
    /// `expected_cameras` 描述这个 rig 有几路、分别是谁。领域可表示 N 路；具体配方限定
    /// N 的取值。
    #[must_use]
    pub fn new(
        clip: ClipId,
        epoch: Epoch,
        expected_cameras: Vec<CameraId>,
        policy: JoinPolicy,
    ) -> Self {
        Self {
            clip,
            epoch,
            policy,
            queues: expected_cameras
                .into_iter()
                .map(|camera| Queue {
                    camera,
                    observations: VecDeque::new(),
                })
                .collect(),
            next_sequence: 0,
            end_of_stream: false,
        }
    }

    fn queue_for(&self, camera: CameraId) -> Option<&Queue> {
        self.queues.iter().find(|queue| queue.camera == camera)
    }

    /// 提交一路观测。重复的 (camera, time) 会被拒绝：同一路的同一时刻出现两次意味着
    /// 上游有问题，静默覆盖会让问题延后暴露。
    ///
    /// # Errors
    ///
    /// EOS 之后、未知相机或缺少时间返回 [`ErrorCode::InvalidArgument`]；重复时间返回
    /// [`ErrorCode::InvalidFormat`]；积压达上限返回 [`ErrorCode::WouldBlock`]。
    pub fn submit(&mut self, observation: CameraObservation) -> Status {
        if self.end_of_stream {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "EOS 之后不能再提交观测",
            ));
        }
        let max_pending = self.policy.max_pending;
        let Some(queue) = self
            .queues
            .iter_mut()
            .find(|queue| queue.camera == observation.camera)
        else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "该 rig 不包含这一路相机",
            )
            .with("camera", observation.camera.value()));
        };
        if !observation.presentation_time.valid() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "观测缺少有效的呈现时间",
            ));
        }
        // 同一路的同一时刻出现两次意味着上游重排或去重出了问题。
        for pending in &queue.observations {
            if pending
                .presentation_time
                .same_instant(observation.presentation_time)?
            {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidFormat,
                    "同一路相机出现重复的呈现时间",
                )
                .with("camera", observation.camera.value())
                .with("time", observation.presentation_time));
            }
        }
        if queue.observations.len() >= max_pending {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::WouldBlock,
                "该路观测积压已达上限，另一路落后太多",
            )
            .with("camera", observation.camera.value())
            .with("maxPending", max_pending));
        }
        queue.observations.push_back(observation);
        Ok(())
    }

    fn within_tolerance(&self, a: MediaTime, b: MediaTime) -> Result<bool> {
        let Some(tolerance) = self.policy.tolerance else {
            return a.same_instant(b);
        };
        let difference = a.checked_sub(b)?;
        // |a - b| <= tolerance
        let magnitude = MediaTime::new_unchecked(
            difference.value().checked_abs().unwrap_or(i64::MAX),
            difference.timescale(),
            difference.clock(),
        );
        Ok(magnitude.compare(tolerance)? != Ordering::Greater)
    }

    /// 取出一个已完整配对的 [`FrameSet`]。尚不完整时返回 `None`。
    ///
    /// # Errors
    ///
    /// 没有配置相机返回 [`ErrorCode::InvalidArgument`]；目标时刻缺某一路返回
    /// [`ErrorCode::InvalidFormat`]；时间比较失败时透传。
    pub fn try_join(&mut self) -> Result<Option<FrameSet>> {
        if self.queues.is_empty() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "FrameJoiner 没有配置任何相机",
            ));
        }
        let mut fronts = Vec::with_capacity(self.queues.len());
        for queue in &self.queues {
            let Some(front) = queue.observations.front() else {
                return Ok(None);
            };
            fronts.push(front.presentation_time);
        }
        // 以各路队首中最早的呈现时间作为本次配对的目标时刻。解码乱序时，落后的那一路
        // 会先补齐，而不是让先到的那一路自己凑一帧。
        let mut target = fronts[0];
        for &candidate in &fronts {
            if candidate.compare(target)? == Ordering::Less {
                target = candidate;
            }
        }
        for (queue, &front) in self.queues.iter().zip(&fronts) {
            if !self.within_tolerance(front, target)? {
                // 有一路的队首晚于目标时刻，说明目标时刻那一帧在这一路缺失。严格配对下
                // 这是错误，不是"跳过这一帧继续"。
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidFormat,
                    "该呈现时刻缺少某一路观测",
                )
                .with("camera", queue.camera.value())
                .with("expectedTime", target)
                .with("actualTime", front));
            }
        }
        let observations = self
            .queues
            .iter_mut()
            .filter_map(|queue| queue.observations.pop_front())
            .collect();
        let id = FrameId {
            clip: self.clip,
            epoch: self.epoch,
            sequence: self.next_sequence,
        };
        self.next_sequence = self.next_sequence.saturating_add(1);
        Ok(Some(FrameSet::new(id, observations)))
    }

    /// 两路解码都 drain 完毕后调用。此时仍有残留观测说明缺眼，必须报错，而不是当作
    /// 正常结束。
    ///
    /// # Errors
    ///
    /// 仍有残留观测时返回 [`ErrorCode::InvalidFormat`]。
    pub fn end_of_stream(&mut self) -> Status {
        self.end_of_stream = true;
        let mut leftovers = String::new();
        let mut total = 0usize;
        for queue in &self.queues {
            if queue.observations.is_empty() {
                continue;
            }
            if total != 0 {
                leftovers.push_str(", ");
            }
            let _ = write!(
                leftovers,
                "camera{}={}",
                queue.camera.value(),
                queue.observations.len()
            );
            total += queue.observations.len();
        }
        if total != 0 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidFormat,
                "EOS 后仍有未配对的观测，输入缺眼",
            )
            .with("leftover", leftovers));
        }
        Ok(())
    }

    /// 某一路积压的观测数。
    #[must_use]
    pub fn pending_count(&self, camera: CameraId) -> usize {
        self.queue_for(camera)
            .map_or(0, |queue| queue.observations.len())
    }

    /// 已配对的帧数。
    #[must_use]
    pub fn joined_count(&self) -> u64 {
        self.next_sequence
    }
}
