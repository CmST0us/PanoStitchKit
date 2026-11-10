// SPDX-License-Identifier: LicenseRef-Proprietary

//! 强类型身份。
//!
//! 身份是领域事实的一部分。用强类型包装而不是裸整数：把相机序号当帧序号传进去
//! 应该编译不过，而不是在运行期产生一张错位的全景图。

use core::fmt;
use core::hash::Hash;
use core::marker::PhantomData;

/// 带标签的整数身份。相同底层类型、不同标签的身份之间不可隐式转换。
///
/// 0 保留给"未指定"：缺失的身份和一个恰好为零的身份必须能区分。
pub struct Identifier<Tag, U = u64> {
    value: U,
    tag: PhantomData<fn() -> Tag>,
}

impl<Tag, U: Copy + Default + PartialEq> Identifier<Tag, U> {
    /// 以底层值构造。
    #[must_use]
    pub const fn new(value: U) -> Self {
        Self {
            value,
            tag: PhantomData,
        }
    }

    /// 底层值。
    #[must_use]
    pub const fn value(self) -> U {
        self.value
    }

    /// 是否已指定（非零）。
    #[must_use]
    pub fn valid(self) -> bool {
        self.value != U::default()
    }
}

impl<Tag, U: Default> Default for Identifier<Tag, U> {
    fn default() -> Self {
        Self {
            value: U::default(),
            tag: PhantomData,
        }
    }
}

impl<Tag, U: Clone> Clone for Identifier<Tag, U> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            tag: PhantomData,
        }
    }
}

impl<Tag, U: Copy> Copy for Identifier<Tag, U> {}

impl<Tag, U: PartialEq> PartialEq for Identifier<Tag, U> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<Tag, U: Eq> Eq for Identifier<Tag, U> {}

impl<Tag, U: PartialOrd> PartialOrd for Identifier<Tag, U> {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<Tag, U: Ord> Ord for Identifier<Tag, U> {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.value.cmp(&other.value)
    }
}

impl<Tag, U: Hash> Hash for Identifier<Tag, U> {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.value.hash(state);
    }
}

impl<Tag, U: fmt::Debug> fmt::Debug for Identifier<Tag, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.value.fmt(f)
    }
}

/// [`ClipId`] 的标签。
pub enum ClipTag {}
/// [`CameraId`] 的标签。
pub enum CameraTag {}
/// [`StageId`] 的标签。
pub enum StageTag {}
/// [`SessionId`] 的标签。
pub enum SessionTag {}
/// [`PlanId`] 的标签。
pub enum PlanTag {}
/// [`Epoch`] 的标签。
pub enum EpochTag {}

/// 一段连续采集的内容标识。
pub type ClipId = Identifier<ClipTag>;
/// rig 中的一路相机。它是标签，不是数组下标——不要用它的大小关系表达 master/slave。
pub type CameraId = Identifier<CameraTag, u32>;
/// 算法图中的一个节点。
pub type StageId = Identifier<StageTag, u32>;
/// 会话标识。
pub type SessionId = Identifier<SessionTag>;
/// 执行计划标识。
pub type PlanId = Identifier<PlanTag>;
/// 时间轴的世代。seek、算法切换或新片段都会推进 epoch；同一 epoch 内 sequence 必须
/// 严格连续，跨 epoch 的 sequence 之间没有连续性可言。
pub type Epoch = Identifier<EpochTag, u32>;

/// 一帧的完整身份。同一 clip 的同一 epoch 内，sequence 从 0 开始严格递增。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FrameId {
    /// 所属片段。
    pub clip: ClipId,
    /// 所属世代。
    pub epoch: Epoch,
    /// 世代内序号。
    pub sequence: u64,
}

impl FrameId {
    /// 是否与另一帧处在同一条连续序列上。跨 clip 或跨 epoch 一律为 false。
    #[must_use]
    pub fn same_sequence_as(&self, other: &Self) -> bool {
        self.clip == other.clip && self.epoch == other.epoch
    }

    /// 本帧是否紧接在 `previous` 之后。
    ///
    /// 运行时用它执行严格连续帧契约：不连续不是"跳过几帧"，而是必须显式建立新 epoch。
    #[must_use]
    pub fn follows(&self, previous: &Self) -> bool {
        self.same_sequence_as(previous) && previous.sequence.checked_add(1) == Some(self.sequence)
    }

    /// 同一序列的下一帧。序号达到上限时返回 `None`。
    #[must_use]
    pub fn next(&self) -> Option<Self> {
        Some(Self {
            clip: self.clip,
            epoch: self.epoch,
            sequence: self.sequence.checked_add(1)?,
        })
    }
}

impl fmt::Display for FrameId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "clip{}:epoch{}:{}",
            self.clip.value(),
            self.epoch.value(),
            self.sequence
        )
    }
}
