// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 的 AI 重叠推理在 host 上的实现：第一个真实的 [`InferenceProviding`]。
//!
//! 模型是**无运行时依赖的 CPU 复刻**，权重作为提取出来的数据资产编进
//! `data/recipe-studio1211/ai_flow_model_*.bin`。这条路径不 dlopen 任何厂商库，也不需要
//! 调用方提供模型文件路径——[`InferenceRequest`] 用模型**标识**而不是路径，正是为了不让
//! 调用方替 provider 选后端。
//!
//! ## 两进两出
//!
//! - `inputs[0]`：第一条带（960×96，unorm8）
//! - `inputs[1]`：第二条带（同尺寸同格式）
//! - `outputs[0]`：`first_to_second` 流场（480×48，float32 × 2 分量）
//! - `outputs[1]`：`second_to_first` 流场（同上）
//!
//! 两张输出是**同一次模型运行**的两个产物。拆成两次提交就是把模型跑两遍——
//! [`InferenceRequest::output_count`] 就是为这件事加的。
//!
//! ## 流场用 rg/float32 表达
//!
//! [`ImageDescriptor`] 能表达它：两通道、每通道 32 位浮点。不为流场另起一个面类型，是
//! 因为它在资源域、租约、跨域协商上与图像没有任何区别——另起一套只会多一个交界处。
//!
//! 但**行跨度的单位不一样**：`FlowBuffer::row_stride` 以 float 计（一行 width*2 个
//! float），而 [`pano_contracts::MappedPlane::row_stride`] 以字节计。这两处的换算必须
//! 显式写出来；`flow_field` 的抬头专门警告过混淆会让整个流场错位半行。

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pano_contracts::{
    ChannelOrder, ImageDescriptor, ImageSurface, InferenceProviding, InferenceRequest,
    ResourceAccess, ResourceDomainId, ResourceLease, SampleType, WritableLease,
    immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{FlowBuffer, view_as_span};

use crate::ai_flow::{
    AI_FLOW_INPUT_HEIGHT, AI_FLOW_INPUT_WIDTH, AI_FLOW_OUTPUT_HEIGHT, AI_FLOW_OUTPUT_WIDTH,
    run_ai_flow_model,
};

/// 模型标识。出现在 [`InferenceRequest::model`] 与诊断里，是契约的一部分。
pub const AI_OVERLAP_MODEL: &str = "studio1211.ai_overlap";

/// 模型的输入张量是固定尺寸。**不接受别的尺寸，也不在这里缩放**——降采样是
/// `prepare_ai_flow_inputs` 的职责，由调用方在提交之前做完。在 provider 里偷偷缩一次会
/// 让"模型吃到的是什么"变得不可知。
pub(crate) fn is_model_input(descriptor: &ImageDescriptor) -> bool {
    if descriptor.width as usize != AI_FLOW_INPUT_WIDTH
        || descriptor.height as usize != AI_FLOW_INPUT_HEIGHT
    {
        return false;
    }
    if descriptor.sample != SampleType::Unorm8 || descriptor.bits_per_sample != 8 {
        return false;
    }
    matches!(
        descriptor.channels,
        ChannelOrder::R | ChannelOrder::Rgb | ChannelOrder::Rgba | ChannelOrder::Bgra
    )
}

/// 流场面：两分量 float32。
pub(crate) fn is_flow_surface(descriptor: &ImageDescriptor) -> bool {
    descriptor.width as usize == AI_FLOW_OUTPUT_WIDTH
        && descriptor.height as usize == AI_FLOW_OUTPUT_HEIGHT
        && descriptor.sample == SampleType::Float32
        && descriptor.channels == ChannelOrder::Rg
        && descriptor.bits_per_sample == 32
}

/// 与 CPU 复刻、Core ML 两个实现逐条相同的请求判据。
pub(crate) fn supports_overlap_request(request: &InferenceRequest) -> bool {
    // 模型标识不做宽松匹配，理由与 kernel 名相同。
    if request.model != AI_OVERLAP_MODEL {
        return false;
    }
    // 两条带进、两张流场出。声明成一进一出的请求如实拒绝：那种请求即使跑通，也是把
    // 同一个模型跑了两遍。
    if request.input_count != 2 || request.output_count != 2 {
        return false;
    }
    if request.batch != 1 {
        return false;
    }
    is_model_input(&request.input) && is_flow_surface(&request.output)
}

fn incompatible(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IncompatibleSurface, message)
}

/// 把一张流场按行写进映射出来的 rg/float32 输出面。
///
/// **单位换算在这里。** `FlowBuffer::row_stride` 以 float 计（一行 width*2 个 float），
/// 而映射平面的 `row_stride` 以字节计。直接把两者相加或相比就会让整个流场错位半行。
pub(crate) fn write_flow_rows(
    access: &dyn ResourceAccess,
    output: &WritableLease,
    descriptor: &ImageDescriptor,
    rows: usize,
    row_values: usize,
    row_at: impl Fn(usize) -> Option<Vec<f32>>,
) -> Result<()> {
    let target = access.map_output(output, descriptor)?;
    let plane = target.plane(0)?;
    let row_bytes = row_values * size_of::<f32>();
    if plane.data.is_null() || plane.row_stride < row_bytes || (plane.height as usize) < rows {
        return Err(incompatible("映射出的输出平面容不下流场"));
    }
    for row in 0..rows {
        let Some(values) = row_at(row) else {
            return Err(incompatible("模型输出的流场尺寸与请求的输出描述不一致"));
        };
        let start = plane.data.wrapping_add(row * plane.row_stride);
        // SAFETY: 映射视图 `target` 在本函数内一直存活；平面行跨度不小于 `row_bytes`、
        // 行数不小于 `rows`，所以第 `row` 行的 `row_bytes` 字节落在映射内；写租约保证
        // 此刻没有别的读者或写者。
        let bytes = unsafe { core::slice::from_raw_parts_mut(start, row_bytes) };
        for (chunk, value) in bytes.chunks_exact_mut(size_of::<f32>()).zip(&values) {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
    }
    // 映射视图必须在 publish 之前销毁：发布之后这块内存就是只读的了。
    drop(target);
    Ok(())
}

/// host 上的 AI 重叠推理。
pub struct Studio1211HostInference {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    inferences: AtomicUsize,
}

impl core::fmt::Debug for Studio1211HostInference {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Studio1211HostInference")
            .field("domain", &self.domain)
            .field("inferences", &self.inferences)
            .finish_non_exhaustive()
    }
}

impl Studio1211HostInference {
    /// 以资源访问器与本 provider 的资源域构造。
    #[must_use]
    pub fn new(access: Arc<dyn ResourceAccess>, domain: ResourceDomainId) -> Self {
        Self {
            access,
            domain,
            inferences: AtomicUsize::new(0),
        }
    }

    /// 成功跑过几次。
    #[must_use]
    pub fn inference_count(&self) -> usize {
        self.inferences.load(Ordering::Relaxed)
    }
}

impl InferenceProviding for Studio1211HostInference {
    fn supports(&self, request: &InferenceRequest) -> bool {
        supports_overlap_request(request)
    }

    fn submit(
        &self,
        request: &InferenceRequest,
        inputs: &[ImageSurface],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                format!("host 推理不支持这次请求：{}", request.model),
            ));
        }
        if inputs.len() != request.input_count as usize
            || outputs.len() != request.output_count as usize
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        }
        // 这里**不再**自己比两条带的通道顺序。`run_ai_flow_model_from_views` 比的就是同一
        // 个 ChannelOrder 字段，语义完全一致，找不出任何只有适配器能拦的输入——那就是
        // 重复校验。
        for input in inputs {
            if !input.valid() || input.domain() != self.domain {
                return Err(incompatible("输入面无效或不在本 provider 的资源域上"));
            }
            if !is_model_input(input.descriptor()) {
                return Err(incompatible("输入不是模型的固定输入张量尺寸/格式"));
            }
        }
        for output in outputs.iter() {
            if !output.valid() || output.descriptor().domain != self.domain {
                return Err(incompatible("输出写租约无效或不在本 provider 的资源域上"));
            }
        }
        let (Some(first_input), Some(second_input)) = (inputs.first(), inputs.get(1)) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "提交的输入或输出数量与请求声明不一致",
            ));
        };

        let first_view = self.access.map_read(first_input)?;
        let second_view = self.access.map_read(second_input)?;
        let first = view_as_span(first_view.as_ref(), first_input.descriptor())?;
        let second = view_as_span(second_view.as_ref(), second_input.descriptor())?;

        let flows = run_ai_flow_model(&first, &second)?;

        // 顺序显式写出来：outputs[0] = first_to_second，outputs[1] = second_to_first。
        // 接反不会报错，只会让后续的融合把两个方向弄颠倒。
        let ordered: [&FlowBuffer; 2] = [&flows.first_to_second, &flows.second_to_first];

        let mut published = Vec::with_capacity(outputs.len());
        for (output, flow) in outputs.iter_mut().zip(ordered) {
            if flow.width != request.output.width as usize
                || flow.height != request.output.height as usize
            {
                return Err(incompatible("模型输出的流场尺寸与请求的输出描述不一致"));
            }
            let row_values = flow.width * 2;
            write_flow_rows(
                self.access.as_ref(),
                output,
                &request.output,
                flow.height,
                row_values,
                |row| {
                    let start = row.checked_mul(flow.row_stride)?;
                    flow.values
                        .get(start..start.checked_add(row_values)?)
                        .map(<[f32]>::to_vec)
                },
            )?;
            published.push(core::mem::take(output).publish(immediate_completion())?);
        }

        self.inferences.fetch_add(1, Ordering::Relaxed);
        Ok(published)
    }
}
