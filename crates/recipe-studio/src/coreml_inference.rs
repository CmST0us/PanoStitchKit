// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 的 AI 重叠推理在 Core ML 上的实现。
//!
//! 与 [`crate::host_inference::StudioHostInference`]（CPU 复刻）实现的是**同一个
//! [`InferenceRequest`]**：同一个模型标识、同一组形状、同一套预处理。区别只在谁来跑那
//! 张图。
//!
//! 这也是 `pano-provider-apple-coreml` 的**第二个**消费者，而那正是它要证明的事：第一个
//! 实现证明机制能跑，第二个（而且是另一套形状与另一种输出类型——这个模型的输出是
//! float16，HighPrecision 的三个模型全是 float32）才证明它是一层机制，不是第一个模型的
//! 形状。
//!
//! ## 权重是提取出来的数据
//!
//! 模型包在 `Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc`，
//! 指纹锁在实现里。执行用的是**系统的** Core ML，不装载任何 DJI 的二进制。解码器来自
//! `pano-camera-dji`——两条链共用同一种封装。
//!
//! ## 预处理必须与 CPU 复刻一致
//!
//! 同一个模型的两个 provider 在预处理上不一致，就等于换后端换了结果。alpha 门控的阈值、
//! 通道的取法、喂进去的是 [0,255] 的原始像素值——三条都与那一份相同，而不是"差不多"。

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use pano_contracts::{
    ChannelOrder, ImageSurface, InferencePreparation, InferenceProviding, InferenceRequest,
    ResourceAccess, ResourceDomainId, ResourceLease, WritableLease, bytes_per_pixel,
    immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_apple_coreml::{
    CoreMlComputeUnits, CoreMlDataType, CoreMlModel, CoreMlModelRequest, CoreMlResource,
    CoreMlTensor, core_ml_available,
};
use pano_provider_host::{channel_index, view_as_span};

use crate::ai_flow::{
    AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AI_FLOW_OUTPUT_HEIGHT, AI_FLOW_OUTPUT_WIDTH,
};
use crate::host_inference::{supports_overlap_request, write_flow_rows};

const INPUT_ELEMENTS: usize = 3 * AI_FLOW_INPUT_HEIGHT * AI_FLOW_INPUT_WIDTH;
const OUTPUT_ELEMENTS: usize = 2 * AI_FLOW_OUTPUT_HEIGHT * AI_FLOW_OUTPUT_WIDTH;

/// alpha 低于这个值的像素按黑色喂给模型。
///
/// 与 `ai_flow` 的有效 alpha 阈值是同一个值，理由与 RKNN 那边逐字相同：**这不是某个
/// 后端的细节，是模型的输入约定**，同一个模型的几个 provider 在预处理上必须一致，否则
/// 换后端就换了结果。
const VALID_ALPHA_THRESHOLD: u8 = 129;

const MODEL_RESOURCES_PRIMARY: [(&str, &str); 5] = [
    (
        "analytics/coremldata.bin",
        "e2b1b194a9eccc651d2a95ff1e17757044291b70c25a8ff9a314ec7dba69dd05",
    ),
    (
        "coremldata.bin",
        "417936fdbc1b64e7ab08b467e29a154060a90382571100d652f7b17e79d33a6f",
    ),
    (
        "metadata.json",
        "f93d5d25ad4320e1456d7a143b9abd1c20a58c2188744c39ab4c7055d54b0f81",
    ),
    (
        "model.mil",
        "e8a2871ddd749d9d637c9bd8ac0f329b255e6f422aba95282277f8e6b5a19772",
    ),
    (
        "weights/weight.bin",
        "aeee17028bff1d27788c2cd712016deac8a4cd6e8de905d843203833549f1684",
    ),
];

const MODEL_RESOURCES_LEGACY: [(&str, &str); 5] = [
    (
        "analytics/coremldata.bin",
        "a7dd72cc3d940c243ee2f64c505dca04dd131254cfc0b58fa8132cee98e9029c",
    ),
    (
        "coremldata.bin",
        "df1641e45955caea650d04d50c5f8b5ddd8d63cf6599eb5bab9767ff0d77066e",
    ),
    (
        "metadata.json",
        "e57021052a77d713a90baa4e9a946e397dcec050c307ff9f542a0781203549fb",
    ),
    (
        "model.mil",
        "c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c",
    ),
    (
        "weights/weight.bin",
        "d991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652",
    ),
];

/// 模型包的资源指纹（默认使用当前 Studio 指纹集，同时兼容旧版历史指纹集）。
fn resources_for(model_directory: &str) -> Vec<CoreMlResource> {
    let probe = std::path::Path::new(model_directory).join("analytics/coremldata.bin.eng.enc");
    let table = if let Ok(bytes) = std::fs::read(&probe) {
        let hex = pano_core::digest::to_hex(&pano_core::digest::sha256(&bytes));
        if hex == MODEL_RESOURCES_LEGACY[0].1 {
            &MODEL_RESOURCES_LEGACY
        } else {
            &MODEL_RESOURCES_PRIMARY
        }
    } else {
        &MODEL_RESOURCES_PRIMARY
    };
    table
        .iter()
        .map(|&(path, sha256)| CoreMlResource {
            path: path.to_owned(),
            sha256: sha256.to_owned(),
        })
        .collect()
}

fn tensor(
    name: &str,
    channels: usize,
    height: usize,
    width: usize,
    data_type: CoreMlDataType,
) -> CoreMlTensor {
    CoreMlTensor {
        name: name.to_owned(),
        shape: vec![1, channels, height, width],
        data_type,
        trusted_finite: false,
    }
}

/// 这台机器上能不能用 Core ML 跑这个模型。
#[must_use]
pub fn core_ml_inference_available() -> bool {
    core_ml_available()
}

/// 串行执行的那一部分：模型本身与它每帧复用的 NCHW 输入缓冲。
///
/// 输入缓冲**同步预测持有它**，所以它必须活过 predict 调用，而每帧新分配两块 1.1 MiB
/// 只是白付的分配。
#[derive(Debug)]
struct Execution {
    model: CoreMlModel,
    inputs: [Vec<f32>; 2],
}

/// 一次预备的产物：两张流场的 NCHW 值，以及它们来自哪两张输入面。
struct Prepared {
    owner: Arc<()>,
    sources: [ImageSurface; 2],
    values: Vec<Vec<f32>>,
}

impl InferencePreparation for Prepared {
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Core ML 上的 AI 重叠推理。
pub struct StudioCoreMlInference {
    execution: Mutex<Execution>,
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    inferences: AtomicUsize,
    // 预备结果的归属标记：只认本实例产出的预备。
    identity: Arc<()>,
}

impl core::fmt::Debug for StudioCoreMlInference {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StudioCoreMlInference")
            .field("domain", &self.domain)
            .field("inferences", &self.inferences)
            .finish_non_exhaustive()
    }
}

impl StudioCoreMlInference {
    /// `model_directory` 是含 `<path>.eng.enc` 的 .mlmodelc 目录。
    ///
    /// **不接受"资源根 + 猜名字"**：让 provider 去某个目录里按名字找，等于让它替调用方
    /// 决定用哪个模型。
    ///
    /// # Errors
    ///
    /// 资源域无效时返回 [`ErrorCode::InvalidArgument`]；模型打开失败（没有 Core ML、
    /// 指纹不符、描述不符等）时透传 [`CoreMlModel::open`] 的错误。
    pub fn create(
        model_directory: &str,
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
    ) -> Result<Self> {
        if !domain.valid() {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "推理需要一个资源域和它的访问器来读输入、写输出",
            ));
        }
        let request = CoreMlModelRequest {
            directory: model_directory.to_owned(),
            package_name: "Studio AiOverlap.mlmodelc".to_owned(),
            resources: resources_for(model_directory),
            inputs: vec![
                tensor(
                    "in0",
                    3,
                    AI_FLOW_INPUT_HEIGHT,
                    AI_FLOW_INPUT_WIDTH,
                    CoreMlDataType::Float32,
                ),
                tensor(
                    "in1",
                    3,
                    AI_FLOW_INPUT_HEIGHT,
                    AI_FLOW_INPUT_WIDTH,
                    CoreMlDataType::Float32,
                ),
            ],
            // **输出是 float16。** 与 HighPrecision 的三个模型不同，那三个全是 float32。
            // 这正是 `CoreMlTensor::data_type` 存在的理由。
            outputs: vec![
                tensor(
                    "out0",
                    2,
                    AI_FLOW_OUTPUT_HEIGHT,
                    AI_FLOW_OUTPUT_WIDTH,
                    CoreMlDataType::Float16,
                ),
                tensor(
                    "out1",
                    2,
                    AI_FLOW_OUTPUT_HEIGHT,
                    AI_FLOW_OUTPUT_WIDTH,
                    CoreMlDataType::Float16,
                ),
            ],
            // 这条路的数值证据是在 `All` 策略下取的。**显式给**：一致性是策略相关的。
            units: CoreMlComputeUnits::All,
        };
        let model = CoreMlModel::open(&request, &pano_camera_dji::decode_dinfer_resource)?;
        Ok(Self {
            execution: Mutex::new(Execution {
                model,
                inputs: [vec![0.0; INPUT_ELEMENTS], vec![0.0; INPUT_ELEMENTS]],
            }),
            access,
            domain,
            inferences: AtomicUsize::new(0),
            identity: Arc::new(()),
        })
    }

    /// 成功跑过几次。
    #[must_use]
    pub fn inference_count(&self) -> usize {
        self.inferences.load(Ordering::Relaxed)
    }

    fn prepare_packet(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
    ) -> Result<Prepared> {
        let (true, [first, second]) = (self.supports(request), inputs) else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "Invalid ordinary preparation request",
            ));
        };
        for input in [first, second] {
            if !input.valid()
                || input.domain() != self.domain
                || *input.descriptor() != request.input
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "Invalid ordinary preparation input",
                ));
            }
            input.ready().wait()?;
        }
        // 一个 provider 可能服务多个会话。串行的只有模型执行与它复用的 NCHW 缓冲；发布
        // 另一帧用的是预备包自己持有的值。
        let mut guard = self
            .execution
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let execution = &mut *guard;
        let pixel_bytes = bytes_per_pixel(request.input.sample, request.input.channels);
        let gated = matches!(
            request.input.channels,
            ChannelOrder::Rgba | ChannelOrder::Bgra
        );
        let plane = AI_FLOW_INPUT_HEIGHT * AI_FLOW_INPUT_WIDTH;

        for (input, target) in [first, second].into_iter().zip(execution.inputs.iter_mut()) {
            let view = self.access.map_read(input)?;
            let span = view_as_span(view.as_ref(), &request.input)?;
            // 模型的输入是 planar NCHW，喂进去的是 [0,255] 的原始像素值——归一化由编译
            // 进模型的那一层做。
            for y in 0..AI_FLOW_INPUT_HEIGHT {
                let row = span.row(y);
                for x in 0..AI_FLOW_INPUT_WIDTH {
                    let pixel = &row[x * pixel_bytes..(x + 1) * pixel_bytes];
                    let valid = !gated || pixel[3] >= VALID_ALPHA_THRESHOLD;
                    for logical in 0..3 {
                        let component = channel_index(request.input.channels, logical);
                        target[logical * plane + y * AI_FLOW_INPUT_WIDTH + x] = if valid {
                            f32::from(pixel[component])
                        } else {
                            0.0
                        };
                    }
                }
            }
        }

        let [first_tensor, second_tensor] = &execution.inputs;
        let tensors: [&[f32]; 2] = [first_tensor, second_tensor];
        let predicted = execution.model.predict(&tensors, None)?;
        drop(guard);
        if predicted.len() != 2 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "这个模型应当给出两张流场",
            ));
        }
        Ok(Prepared {
            owner: Arc::clone(&self.identity),
            sources: [first.clone(), second.clone()],
            values: predicted,
        })
    }
}

impl InferenceProviding for StudioCoreMlInference {
    fn supports(&self, request: &InferenceRequest) -> bool {
        // **与 CPU 复刻逐条相同的判据。** 两边对同一个请求给出不同的答案，就等于同一个
        // 契约有两种解释——计划编译会按其中一种排好计划，执行时落到另一种上。
        supports_overlap_request(request)
    }

    fn supports_preparation(&self, request: &InferenceRequest) -> bool {
        self.supports(request)
    }

    fn prepare(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
    ) -> Result<Box<dyn InferencePreparation>> {
        Ok(Box::new(self.prepare_packet(request, inputs)?))
    }

    fn submit(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        self.submit_prepared(request, inputs, outputs, None)
    }

    fn submit_prepared(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
        prepared: Option<Box<dyn InferencePreparation>>,
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                format!("Core ML 推理不支持这次请求：{}", request.model),
            ));
        }
        if inputs.len() != request.input_count as usize
            || outputs.len() != request.output_count as usize
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        for input in inputs {
            if !input.valid() || input.domain() != self.domain {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "输入面无效或不在本 provider 的资源域上",
                ));
            }
            if *input.descriptor() != request.input {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "提交的输入描述与请求不一致",
                ));
            }
            input.ready().wait()?;
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != self.domain {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::IncompatibleSurface,
                    "输出写租约无效或不在本 provider 的资源域上",
                ));
            }
        }
        // 两路输出是两个方向。同一块的话第二次覆盖第一次，而下游拿到的两个方向会完全
        // 相同——那看起来像是模型失效，不像是绑错了。
        if let [first, second] = &*outputs
            && first.descriptor().allocation == second.descriptor().allocation
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "两路输出必须是两块不同的分配",
            ));
        }

        let packet = match prepared {
            None => self.prepare_packet(request, inputs)?,
            Some(prepared) => match prepared.into_any().downcast::<Prepared>() {
                Ok(packet) if Arc::ptr_eq(&packet.owner, &self.identity) => *packet,
                _ => {
                    return Err(Error::new(
                        domain::CONTRACTS,
                        ErrorCode::InvalidArgument,
                        "Foreign ordinary inference preparation",
                    ));
                }
            },
        };
        for (source, input) in packet.sources.iter().zip(inputs) {
            let a = source.lease().descriptor();
            let b = input.lease().descriptor();
            if a.domain != b.domain
                || a.allocation != b.allocation
                || a.generation != b.generation
                || source.descriptor() != input.descriptor()
            {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "Preparation belongs to different inputs",
                ));
            }
        }

        let flow_plane = AI_FLOW_OUTPUT_HEIGHT * AI_FLOW_OUTPUT_WIDTH;
        let mut published = Vec::with_capacity(outputs.len());
        for (output, values) in outputs.iter_mut().zip(&packet.values) {
            if values.len() != OUTPUT_ELEMENTS {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidFormat,
                    "流场的元素数与声明不符",
                ));
            }
            // **NCHW → 交错 rg。** 模型给的是两个分开的平面（先整张 x 分量、再整张 y
            // 分量），而 `ChannelOrder::Rg` 的面是交错的。直接整块拷贝会让上半张图的两个
            // 分量都变成 x、下半张都变成 y——图像看起来还"有内容"，所以这一步错了不会
            // 崩，只会让流场整体失真。
            write_flow_rows(
                self.access.as_ref(),
                output,
                &request.output,
                AI_FLOW_OUTPUT_HEIGHT,
                AI_FLOW_OUTPUT_WIDTH * 2,
                |y| {
                    let mut row = Vec::with_capacity(AI_FLOW_OUTPUT_WIDTH * 2);
                    for x in 0..AI_FLOW_OUTPUT_WIDTH {
                        let at = y * AI_FLOW_OUTPUT_WIDTH + x;
                        row.push(values[at]);
                        row.push(values[flow_plane + at]);
                    }
                    Some(row)
                },
            )?;
            published.push(core::mem::take(output).publish(immediate_completion())?);
        }
        self.inferences.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }
}
