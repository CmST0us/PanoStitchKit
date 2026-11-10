// SPDX-License-Identifier: LicenseRef-Proprietary

//! 会话的生命周期与状态提交。
//!
//! 两条规则决定了这里的全部设计：
//!
//! 1. 半帧成功不能污染下一帧。任一任务失败，就丢弃该帧及其依赖的全部候选状态，停止
//!    后续输入并汇合在途任务。v1 不尝试自动重跑污染过的会话。
//! 2. 终态不可复用。新片段、seek 或算法切换创建新 session/epoch，而不是 reset +
//!    initialize 那种半初始化组合。

use core::fmt;
use std::collections::HashMap;

use pano_core::{ClipId, Epoch, Error, ErrorCode, FrameId, StageId, Status, domain};

use crate::frame_set::FrameSet;

/// 会话状态。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SessionState {
    /// 工厂成功即就绪，不存在"已构造但未初始化"的中间态。
    #[default]
    Ready,
    /// 运行中。
    Running,
    /// EOF 后排空在途工作。
    Draining,
    /// 已完成。
    Completed,
    /// 取消中。
    Cancelling,
    /// 已取消。
    Cancelled,
    /// 失败后仍需汇合在途任务，之后才是 failed。
    Failing,
    /// 已失败。
    Failed,
}

impl SessionState {
    /// 稳定名称。
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Running => "running",
            Self::Draining => "draining",
            Self::Completed => "completed",
            Self::Cancelling => "cancelling",
            Self::Cancelled => "cancelled",
            Self::Failing => "failing",
            Self::Failed => "failed",
        }
    }

    /// 是否终态。
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

impl fmt::Display for SessionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// 一个有状态 stage 在某一帧上的候选状态。
///
/// 候选先记进 journal，只有整帧成功后才由协调器一次性提交。无法隔离自身状态的
/// provider 声明为不可隔离：它的帧间推进必须等待前帧提交，取消或失败后实例销毁。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageStateCandidate {
    /// stage。
    pub stage: StageId,
    /// 状态描述的指纹。提交的是描述，不是可跨设备复用的句柄。
    pub fingerprint: u64,
    /// 能否隔离。
    pub isolatable: bool,
}

impl Default for StageStateCandidate {
    fn default() -> Self {
        Self {
            stage: StageId::default(),
            fingerprint: 0,
            isolatable: true,
        }
    }
}

/// 单生产者的有序执行协调器。
///
/// 提交入口只有一个逻辑生产者，同一 session 的提交必须按序；调用线程可以变化。
#[derive(Debug)]
pub struct SessionCoordinator {
    clip: ClipId,
    epoch: Epoch,
    state: SessionState,
    last_accepted: Option<FrameId>,
    last_committed: Option<FrameId>,
    accepted: u64,
    committed: u64,
    failure: Option<Error>,
    // 每帧的候选状态，提交或失败时整体处理。
    journal: HashMap<u64, Vec<StageStateCandidate>>,
}

impl SessionCoordinator {
    /// 新建一个就绪的协调器。
    #[must_use]
    pub fn new(clip: ClipId, epoch: Epoch) -> Self {
        Self {
            clip,
            epoch,
            state: SessionState::Ready,
            last_accepted: None,
            last_committed: None,
            accepted: 0,
            committed: 0,
            failure: None,
            journal: HashMap::new(),
        }
    }

    /// 当前状态。
    #[must_use]
    pub fn state(&self) -> SessionState {
        self.state
    }

    fn require_intake_open(&self) -> Status {
        match self.state {
            SessionState::Ready | SessionState::Running => Ok(()),
            SessionState::Draining => Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "会话正在排空，不再接收新帧",
            )),
            SessionState::Cancelling | SessionState::Cancelled => Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Cancelled,
                "会话已取消",
            )),
            SessionState::Failing | SessionState::Failed => Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InternalError,
                "会话已失败，不再接收新帧",
            )),
            SessionState::Completed => Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "会话已完成，终态不可复用",
            )),
        }
    }

    /// 第一步 Validate：检查 epoch / sequence 与相机集合。失败时不接收该帧，也不推进
    /// 任何状态。
    ///
    /// # Errors
    ///
    /// 会话不再接收新帧、帧不属于本会话、没有观测或帧序不连续时失败。
    pub fn accept(&mut self, frames: &FrameSet) -> Status {
        self.require_intake_open()?;
        let id = *frames.id();
        if id.clip != self.clip || id.epoch != self.epoch {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "帧不属于本会话的 clip/epoch",
            )
            .at_frame(id));
        }
        if frames.camera_count() == 0 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "FrameSet 不含任何观测",
            )
            .at_frame(id));
        }
        match self.last_accepted {
            // 会话的第一帧必须是本 epoch 的 0 号。不允许从中间开始，那属于新建 epoch
            // 的情况。
            None if id.sequence != 0 => {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    "会话必须从本 epoch 的第 0 帧开始",
                )
                .at_frame(id));
            }
            // 严格连续：跳帧和重复都不接受，且不推进状态。离线导出不丢帧。
            Some(previous) if !id.follows(&previous) => {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    "帧序不连续；seek 或算法切换必须建立新 epoch",
                )
                .at_frame(id)
                .with("previousSequence", previous.sequence));
            }
            _ => {}
        }
        self.last_accepted = Some(id);
        self.accepted = self.accepted.saturating_add(1);
        self.state = SessionState::Running;
        self.journal.entry(id.sequence).or_default();
        Ok(())
    }

    /// 第二步 Prepare candidate：记录各有状态 stage 的候选状态。
    ///
    /// # Errors
    ///
    /// 该帧未被接收时返回 [`ErrorCode::InvalidArgument`]。
    pub fn record_candidate(&mut self, frame: &FrameId, candidate: StageStateCandidate) -> Status {
        let Some(entry) = self.journal.get_mut(&frame.sequence) else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "该帧未被接收，不能记录候选状态",
            )
            .at_frame(*frame));
        };
        entry.push(candidate);
        Ok(())
    }

    /// 第四步 Commit：整帧成功后按帧序一次性提交。提交步骤本身不执行可失败的设备
    /// 操作，也不做临时分配。
    ///
    /// # Errors
    ///
    /// 状态不允许、帧未被接收或提交顺序与帧序不一致时失败。
    pub fn commit(&mut self, frame: &FrameId) -> Status {
        if self.state != SessionState::Running && self.state != SessionState::Draining {
            return Err(
                Error::new(domain::RUNTIME, ErrorCode::NotReady, "当前状态不允许提交")
                    .at_frame(*frame)
                    .with("state", self.state),
            );
        }
        if !self.journal.contains_key(&frame.sequence) {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "提交了未被接收的帧",
            )
            .at_frame(*frame));
        }
        // 按帧序提交：N+1 不能先于 N 发布。
        match self.last_committed {
            Some(last) if !frame.follows(&last) => {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    "提交顺序与帧序不一致",
                )
                .at_frame(*frame)
                .with("lastCommitted", last.sequence));
            }
            None if frame.sequence != 0 => {
                return Err(Error::new(
                    domain::RUNTIME,
                    ErrorCode::InvalidArgument,
                    "第一次提交必须是本 epoch 的第 0 帧",
                )
                .at_frame(*frame));
            }
            _ => {}
        }
        self.journal.remove(&frame.sequence);
        self.last_committed = Some(*frame);
        self.committed = self.committed.saturating_add(1);
        Ok(())
    }

    /// 任一任务失败：丢弃该帧及其后候选，停止接收新输入。
    ///
    /// # Errors
    ///
    /// 终态会话返回 [`ErrorCode::NotReady`]。
    pub fn fail(&mut self, frame: &FrameId, error: Error) -> Status {
        if self.state.is_terminal() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "终态会话不能再次失败",
            ));
        }
        // 丢弃该帧及其后所有候选状态：依赖污染状态的帧不能继续推进。
        self.journal
            .retain(|&sequence, _| sequence < frame.sequence);
        self.failure = Some(error.at_frame(*frame));
        self.state = SessionState::Failing;
        Ok(())
    }

    /// EOF：停止预取，进入排空。
    ///
    /// # Errors
    ///
    /// 当前状态不能排空时返回 [`ErrorCode::NotReady`]。
    pub fn begin_drain(&mut self) -> Status {
        if self.state != SessionState::Ready && self.state != SessionState::Running {
            return Err(
                Error::new(domain::RUNTIME, ErrorCode::NotReady, "当前状态不能进入排空")
                    .with("state", self.state),
            );
        }
        self.state = SessionState::Draining;
        Ok(())
    }

    /// 排空完成，进入 completed。
    ///
    /// # Errors
    ///
    /// 不在排空中或仍有未提交的帧时返回 [`ErrorCode::NotReady`]。
    pub fn finish_drain(&mut self) -> Status {
        if self.state != SessionState::Draining {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "只有排空中的会话才能完成",
            ));
        }
        if !self.journal.is_empty() {
            // 还有帧被接收但没提交，说明排空没有真正完成。
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "仍有已接收但未提交的帧",
            )
            .with("pendingFrames", self.journal.len()));
        }
        self.state = SessionState::Completed;
        Ok(())
    }

    /// 取消：先禁止新提交，再等待已提交的设备工作终止。
    ///
    /// # Errors
    ///
    /// 终态会话返回 [`ErrorCode::NotReady`]。
    pub fn cancel(&mut self) -> Status {
        if self.state.is_terminal() {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "终态会话不能取消",
            ));
        }
        self.state = SessionState::Cancelling;
        Ok(())
    }

    /// 取消或失败的会话进入终态。
    ///
    /// # Errors
    ///
    /// 不在取消中或失败中时返回 [`ErrorCode::NotReady`]。
    pub fn finish_cancel(&mut self) -> Status {
        if self.state != SessionState::Cancelling && self.state != SessionState::Failing {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "只有取消中或失败中的会话才能进入终态",
            ));
        }
        // 在途工作已经终止或失效后，候选状态整体丢弃。
        self.journal.clear();
        self.state = if self.state == SessionState::Cancelling {
            SessionState::Cancelled
        } else {
            SessionState::Failed
        };
        Ok(())
    }

    /// 已接收的帧数。帧被接收不等于结果已发布。
    #[must_use]
    pub fn accepted_count(&self) -> u64 {
        self.accepted
    }

    /// 已提交的帧数。
    #[must_use]
    pub fn committed_count(&self) -> u64 {
        self.committed
    }

    /// 失败原因。仅在 failing / failed 状态下有值。
    #[must_use]
    pub fn failure(&self) -> Option<&Error> {
        self.failure.as_ref()
    }
}
