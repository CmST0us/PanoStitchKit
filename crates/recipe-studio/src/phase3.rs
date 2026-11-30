// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI Studio 1.2.41 的双层光流与接缝颜色推理。每个连续片段使用一个实例。

mod metal;
mod temporal;

use crate::column_compensation_build::ColumnCompensationStorage;
use std::path::Path;

use pano_contracts::{ChannelOrder, SampleType};
use pano_core::half::{decode_binary16 as decode, encode_binary16 as encode};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_apple_coreml::{
    CoreMlDataType, CoreMlModel, CoreMlModelRequest, CoreMlResource, CoreMlTensor,
};
use pano_provider_host::{ImageBuffer, ImageSpan, channel_index};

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
    let relative = format!("Stitcher-Mac.bundle/case_00/ai_stitcher_model/{name}");
    let prefix = format!("./{relative}/");
    let resources = include_str!("../../../resources/studio/SHA256SUMS")
        .lines()
        .filter_map(|line| {
            let (sha, path) = line.split_once("  ")?;
            Some(CoreMlResource {
                path: path
                    .strip_prefix(&prefix)?
                    .strip_suffix(".eng.enc")?
                    .to_owned(),
                sha256: sha.to_owned(),
            })
        })
        .collect();
    let request = CoreMlModelRequest {
        directory: root.join(relative).to_string_lossy().into_owned(),
        package_name: name.into(),
        resources,
        inputs,
        outputs,
        ..Default::default()
    };
    CoreMlModel::open(&request, &pano_camera_dji::decode_dinfer_resource)
}

fn predict(model: &CoreMlModel, input: &[Vec<u16>], sizes: &[usize]) -> Result<Vec<Vec<f32>>> {
    let mut output: Vec<_> = sizes.iter().map(|&size| vec![0; size]).collect();
    model.predict_f16(
        &input.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        &mut output.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
    )?;
    Ok(output
        .into_iter()
        .map(|data| data.into_iter().map(decode).collect())
        .collect())
}

fn pack_eye(image: &ImageSpan<'_>) -> (Vec<u16>, Vec<u16>) {
    let (w, h) = (
        image.descriptor.width as usize,
        image.descriptor.height as usize,
    );
    let mut rgb = vec![0; 3 * INPUT_H * INPUT_W];
    let mut mask = vec![0; INPUT_H * INPUT_W];
    let channels = [0, 1, 2].map(|c| channel_index(image.descriptor.channels, c));
    for y in 0..INPUT_H {
        let y0 = y * h;
        let y1 = y0 + h;
        for x in 0..INPUT_W {
            let x0 = x * w;
            let x1 = x0 + w;
            let p = y * INPUT_W + x;
            let alpha = image.row(y0 / INPUT_H)[x0 / INPUT_W * 4 + 3];
            mask[p] = if alpha > 128 { encode(1.0) } else { 0 };
            if alpha == 0 {
                continue;
            }
            // 整数坐标表示覆盖面积，非整比（如 6000→1920）也保留两端分数。
            let mut sum = [0_u64; 3];
            for sy in y0 / INPUT_H..y1.div_ceil(INPUT_H) {
                let row = image.row(sy);
                let wy = y1.min((sy + 1) * INPUT_H) - y0.max(sy * INPUT_H);
                for sx in x0 / INPUT_W..x1.div_ceil(INPUT_W) {
                    let wx = x1.min((sx + 1) * INPUT_W) - x0.max(sx * INPUT_W);
                    for c in 0..3 {
                        sum[c] += (wx * wy) as u64 * u64::from(row[sx * 4 + channels[c]]);
                    }
                }
            }
            for c in 0..3 {
                rgb[c * INPUT_H * INPUT_W + p] =
                    encode((sum[c] as f64 / (w * h) as f64).round_ties_even() as f32);
            }
        }
    }
    (rgb, mask)
}

/// 处理连续帧的双层拼接器。输入顺序为上、下接缝。
pub struct Phase3Stitcher {
    renderer: metal::Renderer,
    flow: CoreMlModel,
    chroma: CoreMlModel,
    history: Option<temporal::History>,
    transition: Option<ColumnCompensationStorage>,
}

impl Phase3Stitcher {
    /// 从指定资源根校验并加载两个 1.2.41 模型。
    ///
    /// # Errors
    ///
    /// 当前后端不支持 FP16 推理、资源缺失或指纹不符时返回错误。
    pub fn open(root: &Path) -> Result<Self> {
        let flow = model(
            root,
            FLOW,
            [("image1", 3), ("image2", 3), ("mask1", 1), ("mask2", 1)]
                .map(|(n, c)| tensor(n, c, INPUT_H, INPUT_W))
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
            history: None,
            transition: None,
            renderer: metal::Renderer::open()?,
        })
    }

    /// 跳帧、换素材或切换接缝几何时清空历史。
    pub fn reset(&mut self) {
        self.history = None;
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
        self.transition = None;
        let previous = self.history.take();
        upper.validate()?;
        lower.validate()?;
        let d = &upper.descriptor;
        if d != &lower.descriptor
            || d.sample != SampleType::Unorm8
            || !d.has_alpha
            || d.bits_per_sample != 8
            || !matches!(d.channels, ChannelOrder::Bgra | ChannelOrder::Rgba)
            || d.width > 16384
            || d.height < 2
            || d.height > 4096
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::IncompatibleSurface,
                "Phase 3 需要相同尺寸的四通道 8 位接缝",
            ));
        }
        let (a, ma) = pack_eye(upper);
        let (b, mb) = pack_eye(lower);
        let input = [a, b, ma, mb];
        let raw = predict(&self.flow, &input, &FLOW_OUTPUTS.map(|(_, c)| c * W * H))?;
        let previous = previous.filter(|h| h.size == (d.width, d.height));
        let (fields, state) = temporal::filter(&input, &raw, previous.as_ref());
        let fields = self.renderer.upload_fields(&fields)?;
        let gains = if compensate {
            let samples = self.renderer.chroma_input(&input, &fields)?;
            Some(predict(&self.chroma, &samples, &[3 * 29 * 192; 2])?)
        } else {
            None
        };
        let (out, transition) = self
            .renderer
            .blend([upper, lower], &fields, gains.as_deref())?;
        self.transition = transition;
        let [a, b, _, _] = input;
        self.history = Some(temporal::History {
            size: (d.width, d.height),
            images: [a, b],
            fields: state,
        });
        Ok(out)
    }
}
