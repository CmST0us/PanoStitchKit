// SPDX-License-Identifier: LicenseRef-Proprietary

//! 按 demux **登记过的** PTS 配对多路解码输出。
//!
//! 与 [`crate::FrameJoiner`] 是两件事，不要合并：
//!
//! - `FrameJoiner` 只看解码输出，按时间容差把各路凑成一帧；
//! - 这里先记录 demux 往每路解码器送了哪些 PTS，再用那份登记决定**应该**出现哪些帧对、
//!   以什么顺序出现。
//!
//! 只看输出的话，一路少解出一帧时另一路的后续帧会顺势和更晚的帧配上——结果是整段视频
//! 从某一帧起两眼错开一帧，画面仍然合理，接缝却全程偏。有登记在手，缺帧当场报错。
//!
//! ## 三条彼此独立的单调性
//!
//! 1. 每一路**登记**的 PTS 必须严格递增；
//! 2. 每一路**解码输出**的 PTS 必须来自登记且不重复（解码器会重排，所以这里不要求
//!    递增）；
//! 3. **输出**的帧对 PTS 必须严格递增。
//!
//! ## PTS 比较用交叉相乘，不转公共 timescale
//!
//! 两路的 timescale 可以不同。转到公共 timescale 需要 lcm 存在且不溢出；交叉相乘只
//! 需要一个更宽的中间类型。

use core::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use pano_core::{
    CameraId, ClipId, Epoch, Error, ErrorCode, FrameId, MediaTime, Result, Status, clocks, domain,
};

use crate::frame_set::{CameraObservation, FrameSet};

/// 按交叉相乘比较的时间键。入口已检查时钟与有效性，之后可以直接比。
#[derive(Clone, Copy, Debug)]
struct TimeKey(MediaTime);

impl TimeKey {
    fn cross(self, other: Self) -> (i128, i128) {
        (
            i128::from(self.0.value()) * i128::from(other.0.timescale()),
            i128::from(other.0.value()) * i128::from(self.0.timescale()),
        )
    }
}

impl PartialEq for TimeKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for TimeKey {}

impl PartialOrd for TimeKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimeKey {
    fn cmp(&self, other: &Self) -> Ordering {
        let (a, b) = self.cross(*other);
        a.cmp(&b)
    }
}

#[derive(Debug)]
struct Lane {
    camera: CameraId,
    // 已登记但还没配上对的 PTS，按登记顺序。
    unpaired_submitted: VecDeque<TimeKey>,
    // 已登记的全部 PTS，用来验证解码输出确实来自 demux。
    submitted: BTreeSet<TimeKey>,
    // 已经到达的解码输出。
    decoded: BTreeMap<TimeKey, CameraObservation>,
    last_submitted: Option<TimeKey>,
    input_ended: bool,
}

impl Lane {
    // CameraId 是标签不是下标，所以错误消息里给出它的数值而不是序号。
    fn name(&self) -> String {
        format!("camera {}", self.camera.value())
    }
}

/// 按登记配对的调度器。
#[derive(Debug)]
pub struct DecodeScheduler {
    lanes: Vec<Lane>,
    expected_pairs: VecDeque<TimeKey>,
    last_emitted: Option<TimeKey>,
    clip: ClipId,
    epoch: Epoch,
    next_sequence: u64,
    emitted: usize,
    finished: bool,
    failure: Option<Error>,
}

fn invalid_argument(message: impl Into<String>) -> Error {
    Error::new(domain::RUNTIME, ErrorCode::InvalidArgument, message)
}

fn invalid_format(message: impl Into<String>) -> Error {
    Error::new(domain::RUNTIME, ErrorCode::InvalidFormat, message)
}

impl DecodeScheduler {
    /// `cameras` 是这个 rig 的全部路数。顺序不承载语义——配对靠 [`CameraId`]，不靠
    /// 位置。重复或空的列表使调度器进入失败状态，之后每个操作都返回那个错误。
    #[must_use]
    pub fn new(clip: ClipId, epoch: Epoch, cameras: Vec<CameraId>) -> Self {
        let mut scheduler = Self {
            lanes: cameras
                .into_iter()
                .map(|camera| Lane {
                    camera,
                    unpaired_submitted: VecDeque::new(),
                    submitted: BTreeSet::new(),
                    decoded: BTreeMap::new(),
                    last_submitted: None,
                    input_ended: false,
                })
                .collect(),
            expected_pairs: VecDeque::new(),
            last_emitted: None,
            clip,
            epoch,
            next_sequence: 0,
            emitted: 0,
            finished: false,
            failure: None,
        };
        if scheduler.lanes.is_empty() {
            let _ = scheduler.fail(invalid_argument("调度器至少要有一路"));
            return scheduler;
        }
        let duplicate = scheduler.lanes.iter().enumerate().any(|(index, lane)| {
            scheduler
                .lanes
                .iter()
                .skip(index + 1)
                .any(|other| other.camera == lane.camera)
        });
        if duplicate {
            let _ = scheduler.fail(invalid_argument("调度器的相机列表里有重复项"));
        }
        scheduler
    }

    fn fail(&mut self, error: Error) -> Status {
        let failure = self.failure.get_or_insert(error);
        Err(failure.clone())
    }

    fn check_failed(&self) -> Status {
        self.failure
            .as_ref()
            .map_or(Ok(()), |error| Err(error.clone()))
    }

    fn lane_index(&self, camera: CameraId) -> Option<usize> {
        self.lanes.iter().position(|lane| lane.camera == camera)
    }

    /// 各路队头的 PTS 一致时就确定一对；不一致时，队头**更早**的那些路说明另外那些路
    /// 缺了这个时刻的包。
    fn reconcile(&mut self) -> Status {
        loop {
            let mut fronts = Vec::with_capacity(self.lanes.len());
            for lane in &self.lanes {
                match lane.unpaired_submitted.front() {
                    Some(&front) => fronts.push(front),
                    None => break,
                }
            }
            if fronts.len() != self.lanes.len() {
                break;
            }
            let Some(earliest) = fronts.iter().copied().min() else {
                break;
            };
            if fronts.iter().any(|&front| front != earliest) {
                // 报的是**没有**这个最早时刻的那些路：它们的队头更晚。
                let missing = self
                    .lanes
                    .iter()
                    .zip(&fronts)
                    .filter(|&(_, &front)| front != earliest)
                    .map(|(lane, _)| lane.name())
                    .collect::<Vec<_>>()
                    .join("、");
                return self.fail(invalid_format(format!(
                    "{missing} 缺少与其余路相同的已登记 PTS"
                )));
            }
            self.expected_pairs.push_back(earliest);
            for lane in &mut self.lanes {
                lane.unpaired_submitted.pop_front();
            }
        }
        // 某一路已经 EOF 却还有别的路留着未配对的登记，那些登记永远等不到对。
        if self.lanes.iter().any(|lane| lane.input_ended) {
            if let Some(lane) = self
                .lanes
                .iter()
                .find(|lane| !lane.unpaired_submitted.is_empty())
            {
                let message = format!("已有路 EOF，{} 的已登记 PTS 配不上对", lane.name());
                return self.fail(invalid_format(message));
            }
        }
        Ok(())
    }

    /// demux 把一个包送进某一路解码器时调用。
    ///
    /// # Errors
    ///
    /// 已失败、已 finish、未知相机、PTS 无效或不在呈现时钟上、该路已 EOF、PTS 不严格
    /// 递增或无法配对时失败。
    pub fn register_submitted(&mut self, camera: CameraId, presentation_time: MediaTime) -> Status {
        self.check_failed()?;
        if self.finished {
            return Err(invalid_argument("调度器已经 finish"));
        }
        let Some(index) = self.lane_index(camera) else {
            return self.fail(invalid_argument("调度器收到不属于这个 rig 的相机"));
        };
        if !presentation_time.valid() {
            return self.fail(invalid_argument("调度器要求有效的 PTS"));
        }
        if presentation_time.clock() != clocks::PRESENTATION {
            return self.fail(invalid_argument("调度器只接受呈现时钟上的 PTS"));
        }
        let key = TimeKey(presentation_time);
        let Some(lane) = self.lanes.get_mut(index) else {
            return self.fail(invalid_argument("调度器收到不属于这个 rig 的相机"));
        };
        if lane.input_ended {
            let message = format!("{} 已 EOF，不能再登记输入", lane.name());
            return self.fail(invalid_argument(message));
        }
        if let Some(last) = lane.last_submitted {
            if last >= key {
                let message = if last == key {
                    format!("{} 登记了重复 PTS", lane.name())
                } else {
                    format!("{} 登记的 PTS 不是严格递增", lane.name())
                };
                return self.fail(invalid_format(message));
            }
        }
        if !lane.submitted.insert(key) {
            let message = format!("{} 登记了重复 PTS", lane.name());
            return self.fail(invalid_format(message));
        }
        lane.last_submitted = Some(key);
        lane.unpaired_submitted.push_back(key);
        self.reconcile()
    }

    /// 解码器异步吐出一帧时调用。PTS 必须已经登记过。
    ///
    /// # Errors
    ///
    /// 已失败、已 finish、未知相机、观测相机不符、PTS 无效、未登记或重复时失败。
    pub fn push_decoded(&mut self, camera: CameraId, observation: CameraObservation) -> Status {
        self.check_failed()?;
        if self.finished {
            return Err(invalid_argument("调度器已经 finish"));
        }
        let Some(index) = self.lane_index(camera) else {
            return self.fail(invalid_argument("调度器收到不属于这个 rig 的相机"));
        };
        if observation.camera != camera {
            return self.fail(invalid_argument("观测里的 CameraID 与参数不一致"));
        }
        let time = observation.presentation_time;
        if !time.valid() || time.clock() != clocks::PRESENTATION {
            return self.fail(invalid_argument("调度器要求呈现时钟上的有效 PTS"));
        }
        let key = TimeKey(time);
        let Some(lane) = self.lanes.get_mut(index) else {
            return self.fail(invalid_argument("调度器收到不属于这个 rig 的相机"));
        };
        if !lane.submitted.contains(&key) {
            let message = format!("{} 的解码输出 PTS 没有在 demux 登记过", lane.name());
            return self.fail(invalid_format(message));
        }
        if lane.decoded.contains_key(&key) {
            let message = format!("{} 的解码输出出现重复 PTS", lane.name());
            return self.fail(invalid_format(message));
        }
        lane.decoded.insert(key, observation);
        Ok(())
    }

    /// 成功但返回 `None`，表示当前最早的那一对还没到齐——**不会**跳过它去输出更晚的。
    ///
    /// # Errors
    ///
    /// 已失败或输出 PTS 不严格递增时失败。
    pub fn pop_ready(&mut self) -> Result<Option<FrameSet>> {
        self.check_failed()?;
        let Some(&expected) = self.expected_pairs.front() else {
            return Ok(None);
        };
        // **不跳过它去看更晚的。** 跳过就等于允许一路缺帧后整段错位。
        if self
            .lanes
            .iter()
            .any(|lane| !lane.decoded.contains_key(&expected))
        {
            return Ok(None);
        }
        if self.last_emitted.is_some_and(|last| last >= expected) {
            self.fail(invalid_format("调度器输出的 PTS 不是严格递增"))?;
        }
        let observations = self
            .lanes
            .iter_mut()
            .filter_map(|lane| lane.decoded.remove(&expected))
            .collect();
        let id = FrameId {
            clip: self.clip,
            epoch: self.epoch,
            sequence: self.next_sequence,
        };
        self.next_sequence = self.next_sequence.saturating_add(1);
        self.expected_pairs.pop_front();
        self.last_emitted = Some(expected);
        self.emitted = self.emitted.saturating_add(1);
        Ok(Some(FrameSet::new(id, observations)))
    }

    /// 标记某一路输入结束。允许在解码器的异步输出全部回调之前调用；此后仍可继续
    /// `push_decoded()`。
    ///
    /// # Errors
    ///
    /// 已失败、未知相机、重复 EOF 或无法配对时失败。
    pub fn end_input(&mut self, camera: CameraId) -> Status {
        self.check_failed()?;
        if self.finished {
            return Ok(());
        }
        let Some(index) = self.lane_index(camera) else {
            return self.fail(invalid_argument("调度器收到不属于这个 rig 的相机"));
        };
        let Some(lane) = self.lanes.get_mut(index) else {
            return self.fail(invalid_argument("调度器收到不属于这个 rig 的相机"));
        };
        if lane.input_ended {
            let message = format!("{} 被重复标记 EOF", lane.name());
            return self.fail(invalid_argument(message));
        }
        lane.input_ended = true;
        self.reconcile()
    }

    /// 所有路都 EOF、所有帧对都已取走之后调用，做一致性收尾检查。
    ///
    /// # Errors
    ///
    /// 有路未 EOF、登记不一致或仍有未取走的帧时失败。
    pub fn finish(&mut self) -> Status {
        self.check_failed()?;
        if self.finished {
            return Ok(());
        }
        if self.lanes.iter().any(|lane| !lane.input_ended) {
            return self.fail(invalid_argument("finish 前每一路都要先 EOF"));
        }
        self.reconcile()?;
        if self
            .lanes
            .iter()
            .any(|lane| !lane.unpaired_submitted.is_empty())
        {
            return self.fail(invalid_format("EOF 时各路登记的 PTS 集合不一致"));
        }
        if !self.expected_pairs.is_empty() {
            return self.fail(invalid_format(
                "EOF 时仍有缺路的解码帧，或有已配好但没取走的帧",
            ));
        }
        // 这一条在当前的不变量下不可达，保留它是为了让不变量一旦被改动就当场暴露。
        if self.lanes.iter().any(|lane| !lane.decoded.is_empty()) {
            return self.fail(invalid_format("EOF 时存在没配上对的解码输出"));
        }
        self.finished = true;
        Ok(())
    }

    /// 已输出的帧对数。
    #[must_use]
    pub fn emitted_count(&self) -> usize {
        self.emitted
    }

    /// 已到达但尚未配对取走的解码输出数。
    #[must_use]
    pub fn pending_decoded_count(&self) -> usize {
        self.lanes.iter().map(|lane| lane.decoded.len()).sum()
    }

    /// 是否已失败。
    #[must_use]
    pub fn failed(&self) -> bool {
        self.failure.is_some()
    }

    /// 是否已 finish。
    #[must_use]
    pub fn finished(&self) -> bool {
        self.finished
    }
}
