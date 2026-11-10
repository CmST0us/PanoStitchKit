// SPDX-License-Identifier: LicenseRef-Proprietary

//! 按名字喂张量、按名字取张量的 RKNN 会话，以及把若干段串起来的链。
//!
//! ## 为什么不是 `RknnInference`
//!
//! 那一个是 `InferenceProviding` 的适配：**图像**进、流场出，两进两出，形状由
//! `ImageDescriptor` 表达。`NNFlow` 是 **19 进 2 出**，输入里有 192 通道的特征与 64 通道
//! 的迭代上下文——`ImageDescriptor` 表达不了它们。把那个类型放宽到能装这些，等于让它同时
//! 承担两种契约，而"两进两出、按名字定槽位"那几条检查正是它的价值。
//!
//! ## 布局这一层必须在这里，不在调用方
//!
//! 产物里 4 维输入的 dims 是**被 permute 过的 NHWC**（`[2,192,6,48]` 存成
//! `[2,6,48,192]`）。`rknn_input::fmt` 文档上说的是"buf 里的字节怎么排、转换由运行时
//! 做"，但在 RK3588 / librknnrt 2.3.2 上把它填成 `RKNN_TENSOR_NCHW` 的结果是**算子收到
//! 全零**，而 `rknn_inputs_set` 与 `rknn_run` 都返回 0（量过，见 behavior-baseline
//! §4.6）。所以这里收**逻辑 NCHW**、自己排成 NHWC；把这件事留给调用方的代价是一张乱掉
//! 的图而没有任何报错。
//!
//! ## 链是干什么的
//!
//! RKNN 2.3.2 在一件事上算错：对由 NPU 算子产出的 `[N,3,192]` fp16 张量沿轴 0 做排列，
//! `N ≥ 144` 就错（`N ≤ 72` 精确，同一次排列作用在图的输入上也精确）。`NNFlow` 的时序
//! 注意力里有四处这样的排列，所以它不能编成一个 .rknn。模型转换时把图在那四处切开，排列
//! 交给主机——[`RknnTensorChain`] 就是"按顺序跑各段、段间做那次排列"这件事，清单是它的
//! 契约。
//!
//! 链本身（排列、主机注意力、张量池）不碰厂商的 API，到处都编；只有段里的会话需要
//! librknnrt。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::chain_manifest::{RknnChainManifest, RknnHostAttention, parse_chain_manifest};
use crate::model_file::read_model_file;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[path = "tensor_session_rknn.rs"]
mod imp;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[path = "tensor_session_unavailable.rs"]
mod imp;

/// 会话打开模型文件时的默认上限。
///
/// 与 `RknnInference` 同一个理由：没有上限时一个被换成几百 MB 的文件会在读取时就 OOM，
/// 而那看起来像"模型太大"，不像"文件不对"。切开之后每段都远小于它。
pub const DEFAULT_MAX_MODEL_BYTES: u64 = 256 * 1024 * 1024;

/// 一路张量在产物里的样子。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RknnTensorInfo {
    /// 张量名。
    pub name: String,
    /// **逻辑形状**：ONNX 声明的那个顺序（4 维时是 NCHW）。不是产物里的 dims。
    pub shape: Vec<usize>,
    /// 元素数。
    pub elements: usize,
    /// 产物里是不是按 NHWC 存的（4 维时才可能为真）。
    pub packed_nhwc: bool,
}

fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "这台机器上没有 RKNN 运行时",
    )
}

fn invalid(message: String) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 4 维逻辑形状 `[N, C, H, W]`。
fn nchw(info: &RknnTensorInfo) -> Option<(usize, usize, usize, usize)> {
    match *info.shape.as_slice() {
        [batch, channels, height, width] => Some((batch, channels, height, width)),
        _ => None,
    }
}

/// 逻辑 NCHW → 产物里的 NHWC。
fn pack_nhwc(source: &[f32], info: &RknnTensorInfo, into: &mut Vec<f32>) {
    into.clear();
    into.resize(source.len(), 0.0);
    let Some((batch, channels, height, width)) = nchw(info) else {
        return;
    };
    for n in 0..batch {
        for c in 0..channels {
            for y in 0..height {
                let line = ((n * channels + c) * height + y) * width;
                for x in 0..width {
                    let target = ((n * height + y) * width + x) * channels + c;
                    if let (Some(slot), Some(&value)) = (into.get_mut(target), source.get(line + x))
                    {
                        *slot = value;
                    }
                }
            }
        }
    }
}

/// 产物里的 NHWC → 逻辑 NCHW。
fn unpack_nhwc(source: &[f32], info: &RknnTensorInfo, into: &mut Vec<f32>) {
    into.clear();
    into.resize(source.len(), 0.0);
    let Some((batch, channels, height, width)) = nchw(info) else {
        return;
    };
    for n in 0..batch {
        for c in 0..channels {
            for y in 0..height {
                let line = ((n * channels + c) * height + y) * width;
                for x in 0..width {
                    let from = ((n * height + y) * width + x) * channels + c;
                    if let (Some(slot), Some(&value)) = (into.get_mut(line + x), source.get(from)) {
                        *slot = value;
                    }
                }
            }
        }
    }
}

/// 按名字喂张量、按名字取张量的 RKNN 会话。
pub struct RknnTensorSession {
    device: imp::Device,
    inputs: Vec<RknnTensorInfo>,
    outputs: Vec<RknnTensorInfo>,
    input_staging: Vec<Vec<f32>>,
    input_set: Vec<bool>,
    output_raw: Vec<Vec<f32>>,
    output_logical: Vec<Vec<f32>>,
    ran: bool,
}

impl core::fmt::Debug for RknnTensorSession {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RknnTensorSession")
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("ran", &self.ran)
            .finish_non_exhaustive()
    }
}

impl RknnTensorSession {
    /// 以默认上限打开一个 .rknn。
    ///
    /// # Errors
    ///
    /// 同 [`RknnTensorSession::open_with_limit`]。
    pub fn open(model_path: &Path) -> Result<Self> {
        Self::open_with_limit(model_path, DEFAULT_MAX_MODEL_BYTES)
    }

    /// 打开一个 .rknn，文件不得超过 `max_bytes`。
    ///
    /// # Errors
    ///
    /// 没有 RKNN 运行时时返回 [`ErrorCode::Unsupported`]；文件读不出时返回
    /// [`ErrorCode::IoError`]；文件为空、超过上限或张量名没有终止符时返回
    /// [`ErrorCode::InvalidFormat`]；RKNN 调用失败时返回 [`ErrorCode::IoError`]。
    pub fn open_with_limit(model_path: &Path, max_bytes: u64) -> Result<Self> {
        if !imp::LINKED {
            return Err(unavailable());
        }
        let model = read_model_file(model_path, max_bytes, "模型文件为空或超过上限：")?;
        let (device, inputs, outputs) = imp::Device::open(model)?;
        let output_raw: Vec<Vec<f32>> = outputs
            .iter()
            .map(|info| vec![0.0; info.elements])
            .collect();
        Ok(Self {
            device,
            input_staging: vec![Vec::new(); inputs.len()],
            input_set: vec![false; inputs.len()],
            output_logical: output_raw.clone(),
            output_raw,
            inputs,
            outputs,
            ran: false,
        })
    }

    /// 各路输入。
    #[must_use]
    pub fn inputs(&self) -> &[RknnTensorInfo] {
        &self.inputs
    }

    /// 各路输出。
    #[must_use]
    pub fn outputs(&self) -> &[RknnTensorInfo] {
        &self.outputs
    }

    /// 按名字设一路输入。`values` 是**逻辑 NCHW** 的 float32，元素数必须精确相符。
    ///
    /// # Errors
    ///
    /// 没有这个名字或元素数不符时返回 [`ErrorCode::InvalidArgument`]。
    pub fn set_input(&mut self, name: &str, values: &[f32]) -> Status {
        let Some(index) = self.inputs.iter().position(|info| info.name == name) else {
            return Err(invalid(format!("这个模型里没有叫 {name} 的输入")));
        };
        let (Some(info), Some(staging), Some(set)) = (
            self.inputs.get(index),
            self.input_staging.get_mut(index),
            self.input_set.get_mut(index),
        ) else {
            return Err(invalid(format!("这个模型里没有叫 {name} 的输入")));
        };
        if values.len() != info.elements {
            return Err(invalid(format!(
                "输入 {} 的元素数不符：给了 {}，要 {}",
                info.name,
                values.len(),
                info.elements
            )));
        }
        if info.packed_nhwc {
            pack_nhwc(values, info, staging);
        } else {
            staging.clear();
            staging.extend_from_slice(values);
        }
        *set = true;
        Ok(())
    }

    /// 跑一次。**每一路输入都必须先设过**——少设一路不会报错，只会让模型吃到上一帧或
    /// 全零，所以这里如实拒绝。
    ///
    /// # Errors
    ///
    /// 有输入没设过时返回 [`ErrorCode::InvalidArgument`]；RKNN 调用失败时返回
    /// [`ErrorCode::IoError`]。
    pub fn run(&mut self) -> Status {
        if let Some(index) = self.input_set.iter().position(|set| !set) {
            let name = self
                .inputs
                .get(index)
                .map(|info| info.name.as_str())
                .unwrap_or_default();
            return Err(invalid(format!(
                "输入 {name} 还没设过；少设一路不会报错，只会让模型吃到全零"
            )));
        }
        self.device
            .run(&mut self.input_staging, &mut self.output_raw)?;
        for ((info, raw), logical) in self
            .outputs
            .iter()
            .zip(&self.output_raw)
            .zip(&mut self.output_logical)
        {
            if info.packed_nhwc {
                unpack_nhwc(raw, info, logical);
            } else {
                logical.clone_from(raw);
            }
        }
        self.ran = true;
        Ok(())
    }

    /// 按名字取一路输出，**逻辑 NCHW** 的 float32。只在 [`RknnTensorSession::run`] 成功
    /// 之后有效。
    ///
    /// # Errors
    ///
    /// 还没跑过时返回 [`ErrorCode::NotReady`]；没有这个名字时返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn output(&self, name: &str) -> Result<&[f32]> {
        if !self.ran {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "还没跑过，取不到输出",
            ));
        }
        self.outputs
            .iter()
            .zip(&self.output_logical)
            .find(|(info, _)| info.name == name)
            .map(|(_, values)| values.as_slice())
            .ok_or_else(|| invalid(format!("这个模型里没有叫 {name} 的输出")))
    }
}

/// 读一个 `rows × components` 个 float32 的常量文件。
fn read_constant(path: &Path, count: usize) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() != count.checked_mul(size_of::<f32>())? {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_ne_bytes(word.try_into().unwrap_or_default()))
            .collect(),
    )
}

/// 主机上那一段注意力。**用 double 累加**：留在 NPU 上是 fp16，而这一块的误差会被坐标的
/// 臂长放大成光流误差（0.4046 px 对 0.0144 px，板子实测）。见 [`RknnHostAttention`]。
fn compute_host_attention(
    rule: &RknnHostAttention,
    directory: &Path,
    left: &[f32],
    right: &[f32],
) -> Result<Vec<f32>> {
    let rows = rule.rows;
    let channels = rule.channels;
    let components = rule.components;
    let expected = channels.checked_mul(rows);
    if expected != Some(left.len()) || expected != Some(right.len()) {
        return Err(invalid(format!(
            "注意力 {} 的输入元素数与声明的不符",
            rule.result
        )));
    }
    let constants = rows.checked_mul(components).and_then(|count| {
        Some((
            read_constant(&directory.join(&rule.value_file), count)?,
            read_constant(&directory.join(&rule.grid_file), count)?,
        ))
    });
    let Some((value, grid)) = constants else {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!(
                "注意力 {} 的常量读不出来（{} / {}）",
                rule.result, rule.value_file, rule.grid_file
            ),
        ));
    };
    let mut into = vec![0.0f32; value.len()];
    let mut logits = vec![0.0f64; rows];
    let scale = f64::from(rule.scale);
    for i in 0..rows {
        let mut largest = f64::NEG_INFINITY;
        for (j, logit) in logits.iter_mut().enumerate() {
            let mut total = 0.0f64;
            for c in 0..channels {
                let x = left.get(c * rows + i).copied().unwrap_or_default();
                let y = right.get(c * rows + j).copied().unwrap_or_default();
                total += f64::from(x) * f64::from(y);
            }
            *logit = total * scale;
            // 与 `std::max(largest, logit)` 同一种比较：只有严格更大才替换。
            if largest < *logit {
                largest = *logit;
            }
        }
        // 减最大值再 exp：softmax 的标准做法，避免 exp 溢出。
        let mut sum = 0.0f64;
        for logit in &mut logits {
            *logit = (*logit - largest).exp();
            sum += *logit;
        }
        for component in 0..components {
            let mut weighted = 0.0f64;
            for (j, logit) in logits.iter().enumerate() {
                let sample = value
                    .get(j * components + component)
                    .copied()
                    .unwrap_or_default();
                weighted += logit * f64::from(sample);
            }
            let offset = grid
                .get(i * components + component)
                .copied()
                .unwrap_or_default();
            if let Some(slot) = into.get_mut(i * components + component) {
                *slot = (weighted / sum - f64::from(offset)) as f32;
            }
        }
    }
    Ok(into)
}

/// 若干段 [`RknnTensorSession`] 按清单串起来，段间在主机上做排列与注意力。
pub struct RknnTensorChain {
    manifest: RknnChainManifest,
    directory: PathBuf,
    sessions: Vec<RknnTensorSession>,
    inputs: Vec<RknnTensorInfo>,
    outputs: Vec<RknnTensorInfo>,
    pool: BTreeMap<String, Vec<f32>>,
    ran: usize,
}

impl core::fmt::Debug for RknnTensorChain {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RknnTensorChain")
            .field("directory", &self.directory)
            .field("segments", &self.sessions.len())
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .field("ran", &self.ran)
            .finish_non_exhaustive()
    }
}

impl RknnTensorChain {
    /// 打开一条链。`directory` 是清单里那些文件所在的目录。
    ///
    /// # Errors
    ///
    /// 没有 RKNN 运行时时返回 [`ErrorCode::Unsupported`]；清单读不出时返回
    /// [`ErrorCode::IoError`]；清单格式不对时透传 [`parse_chain_manifest`] 的错误；任何
    /// 一段打不开时透传 [`RknnTensorSession::open`] 的错误。
    pub fn open(manifest_path: &Path, directory: &Path) -> Result<Self> {
        if !imp::LINKED {
            return Err(unavailable());
        }
        let Ok(bytes) = std::fs::read(manifest_path) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                format!("读不到清单：{}", manifest_path.display()),
            ));
        };
        let manifest = parse_chain_manifest(&String::from_utf8_lossy(&bytes))?;
        let mut sessions = Vec::with_capacity(manifest.segments.len());
        for file in &manifest.segments {
            sessions.push(RknnTensorSession::open(&directory.join(file))?);
        }
        // 链的输入 = 各段的输入里，不由任何一段产出、也不由任何一次排列或注意力产出的那些。
        let mut produced: Vec<&str> = Vec::new();
        for session in &sessions {
            produced.extend(session.outputs().iter().map(|info| info.name.as_str()));
        }
        produced.extend(
            manifest
                .permutations
                .iter()
                .map(|rule| rule.result.as_str()),
        );
        produced.extend(manifest.attentions.iter().map(|rule| rule.result.as_str()));
        let mut inputs: Vec<RknnTensorInfo> = Vec::new();
        for session in &sessions {
            for info in session.inputs() {
                let known = produced.contains(&info.name.as_str());
                let listed = inputs.iter().any(|entry| entry.name == info.name);
                if !known && !listed {
                    inputs.push(info.clone());
                }
            }
        }
        // 链的输出 = 最后一段的输出。清单至少有一段（解析时已核对）。
        let outputs = sessions
            .last()
            .map(|session| session.outputs().to_vec())
            .unwrap_or_default();
        Ok(Self {
            manifest,
            directory: directory.to_path_buf(),
            sessions,
            inputs,
            outputs,
            pool: BTreeMap::new(),
            ran: 0,
        })
    }

    /// 整条链要外部提供的张量（各段的输入里，不由任何一段或任何一次排列产生的那些）。
    #[must_use]
    pub fn inputs(&self) -> &[RknnTensorInfo] {
        &self.inputs
    }

    /// 整条链的输出（最后一段的输出）。
    #[must_use]
    pub fn outputs(&self) -> &[RknnTensorInfo] {
        &self.outputs
    }

    /// 按名字设一路链的输入，逻辑 NCHW 的 float32。
    ///
    /// # Errors
    ///
    /// 没有这个名字或元素数不符时返回 [`ErrorCode::InvalidArgument`]。
    pub fn set_input(&mut self, name: &str, values: &[f32]) -> Status {
        let Some(info) = self.inputs.iter().find(|info| info.name == name) else {
            return Err(invalid(format!("这条链没有叫 {name} 的输入")));
        };
        if values.len() != info.elements {
            return Err(invalid(format!("链的输入 {} 的元素数不符", info.name)));
        }
        self.pool.insert(info.name.clone(), values.to_vec());
        Ok(())
    }

    /// 这一段刚产出 `name`：凡是以它为源的排列立刻做掉。
    fn permute_from(&mut self, name: &str) -> Status {
        for rule in &self.manifest.permutations {
            if rule.source != name {
                continue;
            }
            let Some(from) = self.pool.get(name) else {
                continue;
            };
            if rule.rows.checked_mul(rule.stride) != Some(from.len()) {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidFormat,
                    format!("排列 {} 声明的行数×每行元素数与张量不符", rule.source),
                ));
            }
            let mut to = Vec::with_capacity(from.len());
            for &(start, count) in &rule.blocks {
                let begin = start * rule.stride;
                if let Some(block) = from.get(begin..begin + count * rule.stride) {
                    to.extend_from_slice(block);
                }
            }
            to.resize(from.len(), 0.0);
            self.pool.insert(rule.result.clone(), to);
        }
        Ok(())
    }

    /// 两路输入都到齐、结果还没有的注意力就地算掉。
    fn attend(&mut self) -> Status {
        for rule in &self.manifest.attentions {
            if self.pool.contains_key(&rule.result) {
                continue;
            }
            let (Some(left), Some(right)) = (self.pool.get(&rule.left), self.pool.get(&rule.right))
            else {
                continue;
            };
            let result = compute_host_attention(rule, &self.directory, left, right)?;
            self.pool.insert(rule.result.clone(), result);
        }
        Ok(())
    }

    /// 按顺序跑各段，段间做排列与注意力。
    ///
    /// # Errors
    ///
    /// 有链的输入没设过时返回 [`ErrorCode::InvalidArgument`]；某段要的张量还没有人产出
    /// （清单顺序不对）时返回 [`ErrorCode::NotReady`]；排列声明与张量不符时返回
    /// [`ErrorCode::InvalidFormat`]；其余透传各段与注意力的错误。
    pub fn run(&mut self) -> Status {
        self.ran = 0;
        if let Some(missing) = self
            .inputs
            .iter()
            .find(|info| !self.pool.contains_key(&info.name))
        {
            return Err(invalid(format!("链的输入 {} 还没设过", missing.name)));
        }
        for index in 0..self.sessions.len() {
            let Some(session) = self.sessions.get_mut(index) else {
                break;
            };
            for info in session.inputs().to_vec() {
                let Some(values) = self.pool.get(&info.name) else {
                    return Err(Error::new(
                        domain::PLATFORM,
                        ErrorCode::NotReady,
                        format!(
                            "第 {} 段要的 {} 还没有人产出——清单的顺序不对",
                            self.ran + 1,
                            info.name
                        ),
                    ));
                };
                session.set_input(&info.name, values)?;
            }
            session.run()?;
            let mut produced = Vec::with_capacity(session.outputs().len());
            for info in session.outputs() {
                produced.push((info.name.clone(), session.output(&info.name)?.to_vec()));
            }
            for (name, values) in produced {
                self.pool.insert(name.clone(), values);
                // 这一段刚产出的张量里，有谁是某次排列的源就立刻做那次排列。
                self.permute_from(&name)?;
            }
            self.attend()?;
            self.ran += 1;
        }
        Ok(())
    }

    /// 按名字取一个张量（链的输出或任何中间结果），逻辑 NCHW 的 float32。
    ///
    /// # Errors
    ///
    /// 链没有产出这个名字时返回 [`ErrorCode::InvalidArgument`]。
    pub fn output(&self, name: &str) -> Result<&[f32]> {
        self.pool
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("这条链没有产出叫 {name} 的张量")))
    }

    /// 跑过几段。诊断用：一条链跑通不区分"每段都跑了"与"少跑了一段"。
    #[must_use]
    pub fn segments_run(&self) -> usize {
        self.ran
    }
}
