// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 光流模型的输入状态：三帧特征滑窗、上一帧的流、逐帧清零的迭代上下文，
//! 以及首帧标志 `is_first_frame`。

use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 主干网络四个尺度的特征：`s16_00`、`s16_01`、`s8_00`、`s8_01`。
pub type Features = [Vec<f32>; 4];
/// 两个方向的流场：`[flow_00, flow_01]`。
pub type Flows = [Vec<f32>; 2];

const FEATURE_SIZES: [usize; 4] = [
    2 * 192 * 6 * 48,  // s16_00
    2 * 192 * 6 * 48,  // s16_01
    2 * 192 * 12 * 96, // s8_00
    2 * 192 * 12 * 96, // s8_01
];
const FLOW_SIZE: usize = 2 * 96 * 768;
const CONTEXT_S16: usize = 64 * 6 * 48;
const CONTEXT_S8: usize = 64 * 12 * 96;

/// 拥有所有权的光流模型时序输入。
#[derive(Clone, Debug)]
pub struct FlowInputs {
    /// 每个尺度三帧特征，从最旧到最新。
    pub features: [[Vec<f32>; 3]; 4],
    /// 上一帧的两个方向流场。
    pub previous_flow: Flows,
    /// `s16` 与 `s8` 两级的迭代上下文（每帧清零）。
    pub iteration_context: [Vec<f32>; 2],
    /// 第一帧为 `1.0`，之后为 `0.0`。
    pub is_first_frame: f32,
}

impl Default for FlowInputs {
    fn default() -> Self {
        Self {
            features: core::array::from_fn(|_| core::array::from_fn(|_| Vec::new())),
            previous_flow: [Vec::new(), Vec::new()],
            iteration_context: [Vec::new(), Vec::new()],
            is_first_frame: 1.0,
        }
    }
}

/// 借用的光流模型时序输入视图。
#[derive(Clone, Copy, Debug)]
pub struct FlowInputViews<'a> {
    /// 每个尺度三帧特征切片，从最旧到最新。
    pub features: [[&'a [f32]; 3]; 4],
    /// 上一帧的两个方向流场切片。
    pub previous_flow: [&'a [f32]; 2],
    /// `s16` 与 `s8` 两级的迭代上下文切片。
    pub iteration_context: [&'a [f32]; 2],
    /// 第一帧为 `1.0`，之后为 `0.0`。
    pub is_first_frame: f32,
}

/// 将 [`FlowInputs`] 借用为 [`FlowInputViews`]。
#[must_use]
pub fn flow_input_views(input: &FlowInputs) -> FlowInputViews<'_> {
    FlowInputViews {
        features: core::array::from_fn(|f| {
            core::array::from_fn(|t| input.features[f][t].as_slice())
        }),
        previous_flow: [
            input.previous_flow[0].as_slice(),
            input.previous_flow[1].as_slice(),
        ],
        iteration_context: [
            input.iteration_context[0].as_slice(),
            input.iteration_context[1].as_slice(),
        ],
        is_first_frame: input.is_first_frame,
    }
}

/// 三槽位特征与流场历史管理器：两个已提交帧与一个待定帧。
///
/// `prepare` 从不覆盖已提交的两帧；只有在 `blend` 成功后才可调用 `commit` 推进历史。
#[derive(Clone, Debug)]
pub struct FlowHistory {
    slots: [Features; 3],
    previous_flow: Flows,
    contexts: [Vec<f32>; 2],
    pending: Option<usize>,
    latest: usize,
    frames: u64,
}

impl Default for FlowHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl FlowHistory {
    /// 创建初始化为空（第一帧状态）的 [`FlowHistory`]。
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: core::array::from_fn(|_| core::array::from_fn(|_| Vec::new())),
            previous_flow: [vec![0.0f32; FLOW_SIZE], vec![0.0f32; FLOW_SIZE]],
            contexts: [vec![0.0f32; CONTEXT_S16], vec![0.0f32; CONTEXT_S8]],
            pending: None,
            latest: 0,
            frames: 0,
        }
    }

    /// 放入当前帧特征并返回借用的模型输入视图。
    ///
    /// # Errors
    ///
    /// - 存在未提交的待定帧时返回 [`ErrorCode::NotReady`]；
    /// - `current` 任一尺度的元素数不符时返回 [`ErrorCode::InvalidArgument`]。
    pub fn prepare(&mut self, current: Features) -> Result<FlowInputViews<'_>> {
        if self.pending.is_some() {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::NotReady,
                "Uncommitted flow history",
            ));
        }
        for f in 0..4 {
            if current[f].len() != FEATURE_SIZES[f] {
                return Err(Error::new(
                    domain::CORE,
                    ErrorCode::InvalidArgument,
                    "Invalid feature shape",
                ));
            }
        }
        let next = if self.frames != 0 {
            (self.latest + 1) % 3
        } else {
            0
        };
        self.slots[next] = current;
        self.pending = Some(next);
        let idx0 = if self.frames >= 2 {
            (self.latest + 2) % 3
        } else if self.frames != 0 {
            self.latest
        } else {
            next
        };
        let idx1 = if self.frames != 0 { self.latest } else { next };
        let features = core::array::from_fn(|f| {
            [
                self.slots[idx0][f].as_slice(),
                self.slots[idx1][f].as_slice(),
                self.slots[next][f].as_slice(),
            ]
        });
        Ok(FlowInputViews {
            features,
            previous_flow: [
                self.previous_flow[0].as_slice(),
                self.previous_flow[1].as_slice(),
            ],
            iteration_context: [self.contexts[0].as_slice(), self.contexts[1].as_slice()],
            is_first_frame: if self.frames != 0 { 0.0f32 } else { 1.0f32 },
        })
    }

    /// 提交待定帧及其预测流场，推进帧计数。
    ///
    /// # Errors
    ///
    /// - 没有待定帧时返回 [`ErrorCode::NotReady`]；
    /// - `flows` 形状不符时返回 [`ErrorCode::InvalidArgument`]。
    pub fn commit(&mut self, flows: Flows) -> Status {
        let Some(pending) = self.pending else {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::NotReady,
                "No pending flow history",
            ));
        };
        for flow in &flows {
            if flow.len() != FLOW_SIZE {
                return Err(Error::new(
                    domain::CORE,
                    ErrorCode::InvalidArgument,
                    "Invalid flow shape",
                ));
            }
        }
        self.previous_flow = flows;
        self.latest = pending;
        self.pending = None;
        self.frames += 1;
        Ok(())
    }

    /// 丢弃尚未提交的待定帧。
    pub fn discard(&mut self) {
        if let Some(pending) = self.pending.take() {
            self.slots[pending] = core::array::from_fn(|_| Vec::new());
        }
    }

    /// 清空全部跨帧历史，回到第 0 帧状态。
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            *slot = core::array::from_fn(|_| Vec::new());
        }
        for flow in &mut self.previous_flow {
            flow.fill(0.0f32);
        }
        self.pending = None;
        self.latest = 0;
        self.frames = 0;
    }

    /// 是否有尚未提交的待定帧。
    #[must_use]
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }

    /// 已成功提交的帧数。
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frames
    }
}

/// 纯函数形式：根据当前特征以及可选的上一帧输入与结果构造本帧 [`FlowInputs`]。
///
/// `previous` 与 `previous_result` 必须同时为 `None` 或同时为 `Some`。
///
/// # Errors
///
/// 当两个可选参数只给了一个，或任一特征/流场形状不符时返回 [`ErrorCode::InvalidArgument`]。
pub fn prepare_flow_inputs(
    current: &Features,
    previous: Option<&FlowInputs>,
    previous_result: Option<&Flows>,
) -> Result<FlowInputs> {
    if previous.is_some() != previous_result.is_some() {
        return Err(Error::new(
            domain::CORE,
            ErrorCode::InvalidArgument,
            "HighPrecision 的历史要求同时给出上一帧的输入与结果",
        ));
    }
    for f in 0..4 {
        if current[f].len() != FEATURE_SIZES[f] {
            return Err(Error::new(
                domain::CORE,
                ErrorCode::InvalidArgument,
                "HighPrecision 主干特征的形状不符",
            ));
        }
        if let Some(prev) = previous {
            for slot in &prev.features[f] {
                if slot.len() != FEATURE_SIZES[f] {
                    return Err(Error::new(
                        domain::CORE,
                        ErrorCode::InvalidArgument,
                        "HighPrecision 特征历史的形状不符",
                    ));
                }
            }
        }
    }
    if let Some(prev_res) = previous_result {
        for flow in prev_res {
            if flow.len() != FLOW_SIZE {
                return Err(Error::new(
                    domain::CORE,
                    ErrorCode::InvalidArgument,
                    "HighPrecision 上一帧流场的形状不符",
                ));
            }
        }
    }

    let mut result = FlowInputs::default();
    for (f, cur_feat) in current.iter().enumerate() {
        for t in 0..3 {
            result.features[f][t] = if let (Some(prev), true) = (previous, t < 2) {
                prev.features[f][t + 1].clone()
            } else {
                cur_feat.clone()
            };
        }
    }
    if let Some(prev_res) = previous_result {
        result.previous_flow.clone_from(prev_res);
    } else {
        result.previous_flow = [vec![0.0f32; FLOW_SIZE], vec![0.0f32; FLOW_SIZE]];
    }
    result.iteration_context[0] = vec![0.0f32; CONTEXT_S16];
    result.iteration_context[1] = vec![0.0f32; CONTEXT_S8];
    result.is_first_frame = if previous.is_some() { 0.0f32 } else { 1.0f32 };
    Ok(result)
}
