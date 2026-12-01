// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI Studio 1.2.41 的双层光流与接缝颜色推理。每个连续片段使用一个实例。

mod metal;
mod temporal;

use crate::column_compensation_build::ColumnCompensationStorage;
use std::path::Path;

use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
use pano_core::half::{decode_binary16 as decode, encode_binary16 as encode};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_apple_coreml::{CoreMlDataType, CoreMlModel, CoreMlTensor};
use pano_provider_host::{ImageBuffer, ImageSpan};
use pano_provider_metal::{AutoreleasePool, MetalContext, MetalObject};

const INPUT_W: usize = 1920;
const INPUT_H: usize = 192;
const W: usize = 960;
const H: usize = 96;
const FLOW: &str = "abc223496389def0.mlmodelc";
const CHROMA: &str = "abc223486389def0.mlmodelc";
const FLOW_OUTPUTS: [(&str, usize); 9] = [
    ("flow_FA_1", 2),
    ("flow_FB_1", 2),
    ("w_1", 1),
    ("flow_FA_2", 2),
    ("flow_FB_2", 2),
    ("w_2", 1),
    ("alpha", 1),
    ("flow_LR", 2),
    ("flow_RL", 2),
];

fn tensor(name: &str, channels: usize, h: usize, w: usize) -> CoreMlTensor {
    CoreMlTensor {
        name: name.into(),
        shape: vec![1, channels, h, w],
        data_type: CoreMlDataType::Float16,
        trusted_finite: false,
    }
}

fn model(
    root: &Path,
    name: &str,
    inputs: Vec<CoreMlTensor>,
    outputs: Vec<CoreMlTensor>,
) -> Result<CoreMlModel> {
    crate::studio_model::open(
        root,
        &format!("Stitcher-Mac.bundle/case_00/ai_stitcher_model/{name}"),
        name,
        inputs,
        outputs,
    )
}

/// 处理连续帧的双层拼接器。输入顺序为上、下接缝。
pub struct Phase3Stitcher {
    renderer: metal::Renderer,
    flow: CoreMlModel,
    chroma: CoreMlModel,
    last_size: Option<(u32, u32)>,
    history: Vec<temporal::HalfField>,
    fields: Vec<temporal::Field>,
    flow_output: [Vec<u16>; 9],
    chroma_output: [Vec<u16>; 2],
    transition: Option<ColumnCompensationStorage>,
}

impl Phase3Stitcher {
    /// 从指定资源根校验并加载两个 1.2.41 模型。
    ///
    /// # Errors
    ///
    /// 当前后端不支持 FP16 推理、资源缺失或指纹不符时返回错误。
    pub fn open(root: &Path) -> Result<Self> {
        let context = MetalContext::new();
        context.initialize("", true)?;
        Self::with_context(root, &context)
    }

    /// 在现有 Metal 设备上创建每段素材独立的拼接会话。
    ///
    /// # Errors
    ///
    /// 加载模型或编译着色器失败时返回错误。
    pub fn with_context(root: &Path, context: &MetalContext) -> Result<Self> {
        let flow = model(
            root,
            FLOW,
            // pack_eyes 由 UNORM8 生成 0–255 的整数 RGB 与二值遮罩。
            [("image1", 3), ("image2", 3), ("mask1", 1), ("mask2", 1)]
                .map(|(n, c)| CoreMlTensor {
                    trusted_finite: true,
                    ..tensor(n, c, INPUT_H, INPUT_W)
                })
                .to_vec(),
            FLOW_OUTPUTS.map(|(n, c)| tensor(n, c, H, W)).to_vec(),
        )?;
        let chroma = model(
            root,
            CHROMA,
            ["up_seam", "dn_seam"]
                .map(|n| tensor(n, 3, 29, 768))
                .to_vec(),
            ["g_up29", "g_dn29"].map(|n| tensor(n, 3, 29, 192)).to_vec(),
        )?;
        Ok(Self {
            flow,
            chroma,
            last_size: None,
            history: vec![[0; 11]; W * H],
            fields: vec![[0.0; 11]; W * H],
            flow_output: FLOW_OUTPUTS.map(|(_, c)| vec![0; c * W * H]),
            chroma_output: std::array::from_fn(|_| vec![0; 3 * 29 * 192]),
            transition: None,
            renderer: metal::Renderer::new(context)?,
        })
    }

    /// 跳帧、换素材或切换接缝几何时清空历史。
    pub fn reset(&mut self) {
        self.last_size = None;
        self.transition = None;
    }

    /// 取出刚完成一帧的两侧 RGB 增益，供全景或取景投影着色器向接缝外渐隐。
    pub fn take_transition(&mut self) -> Option<ColumnCompensationStorage> {
        self.transition.take()
    }

    /// 融合两条等大的 RGBA8 / BGRA8 接缝，保持通道顺序。
    ///
    /// # Errors
    ///
    /// 输入格式或尺寸不符、推理失败时返回错误，下一次调用从首帧开始。
    pub fn stitch(
        &mut self,
        upper: &ImageSpan<'_>,
        lower: &ImageSpan<'_>,
        compensate: bool,
    ) -> Result<ImageBuffer> {
        let _pool = AutoreleasePool::new();
        upper
            .validate()
            .and_then(|()| lower.validate())
            .inspect_err(|_| self.reset())?;
        let d = &upper.descriptor;
        let previous = self.begin_frame(d)?;
        if d != &lower.descriptor {
            return Err(incompatible());
        }
        let mut image = ImageBuffer::allocate(*d)?;
        let (eyes, dst) = self.renderer.host_textures([upper, lower])?;
        self.render(eyes, dst, (d.width, d.height), compensate, previous)?;
        // SAFETY: host_textures 分配同尺寸的 shared 输出，融合已同步完成。
        let readback = unsafe {
            pano_provider_metal::transfer::read_back_rgba8(
                dst,
                d.width as usize,
                d.height as usize,
                &mut image.pixels,
                image.row_stride,
            )
        };
        readback.inspect_err(|_| self.reset())?;
        Ok(image)
    }

    /// 直接融合两张已就绪的 Metal 接缝纹理，返回时输出可读。
    ///
    /// # Safety
    ///
    /// 三张纹理须属于会话设备、与描述符尺寸和 `RGBA8Unorm` / `BGRA8Unorm` 格式一致，
    /// 并在调用期间存活。输入可采样，输出可写且独占，与输入分离。
    ///
    /// # Errors
    ///
    /// 描述无效、推理或 GPU 派发失败时返回错误并中断连续帧历史。
    pub unsafe fn stitch_textures(
        &mut self,
        eyes: [MetalObject; 2],
        dst: MetalObject,
        desc: &ImageDescriptor,
        compensate: bool,
    ) -> Result<()> {
        let _pool = AutoreleasePool::new();
        let previous = self.begin_frame(desc)?;
        self.render(eyes, dst, (desc.width, desc.height), compensate, previous)
    }

    fn begin_frame(&mut self, d: &ImageDescriptor) -> Result<bool> {
        self.transition = None;
        let previous = self.last_size.take();
        if !d.valid()
            || d.sample != SampleType::Unorm8
            || !d.has_alpha
            || d.bits_per_sample != 8
            || !matches!(d.channels, ChannelOrder::Bgra | ChannelOrder::Rgba)
            || d.width > 16384
            || !(2..=4096).contains(&d.height)
        {
            return Err(incompatible());
        }
        Ok(previous == Some((d.width, d.height)))
    }

    fn render(
        &mut self,
        eyes: [MetalObject; 2],
        dst: MetalObject,
        size: (u32, u32),
        compensate: bool,
        has_previous: bool,
    ) -> Result<()> {
        let packed = self.renderer.pack_eyes(eyes, size, has_previous)?;
        self.flow.predict_f16(
            &packed.inputs,
            &mut self.flow_output.each_mut().map(Vec::as_mut_slice),
        )?;
        temporal::filter_into(
            [packed.inputs[0], packed.inputs[1]],
            &self.flow_output,
            packed.previous,
            &mut self.fields,
            &mut self.history,
        );
        let fields = self.renderer.upload_fields(&self.fields)?;
        if compensate {
            let samples = self.renderer.chroma_input(&fields)?;
            self.chroma.predict_f16(
                &samples,
                &mut self.chroma_output.each_mut().map(Vec::as_mut_slice),
            )?;
        }
        self.transition = self.renderer.blend(
            eyes,
            dst,
            size,
            &fields,
            compensate.then_some(&self.chroma_output),
        )?;
        self.last_size = Some(size);
        Ok(())
    }
}

fn incompatible() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::IncompatibleSurface,
        "Phase 3 需要相同尺寸的四通道 8 位接缝",
    )
}
