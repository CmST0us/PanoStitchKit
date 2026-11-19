// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` 的三个 Core ML 模型：`NNBackbone`、`NNFlow`、`PostProcesser`。
//!
//! 权重是提取出来的数据资产，SHA-256 指纹锁在本模块中；运行时由系统的 Core ML 执行。

use pano_camera_dji::decode_dinfer_resource;
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_apple_coreml::{
    CoreMlComputeUnits, CoreMlDataType, CoreMlModel, CoreMlModelRequest, CoreMlOutputReader,
    CoreMlResource, CoreMlTensor,
};

use crate::flow_resample::rewrite_large_flow_resamples;
use crate::temporal::{Features, FlowInputViews, FlowInputs, Flows, flow_input_views};

/// 模型的固定输入宽度。
pub const MODEL_WIDTH: usize = 768;
/// 模型的固定输入高度。
pub const MODEL_HEIGHT: usize = 96;
/// 模型的固定输入通道数。
pub const MODEL_CHANNELS: usize = 3;
/// 单张模型输入的元素总数（`3 * 96 * 768`）。
pub const MODEL_ELEMENTS: usize = MODEL_CHANNELS * MODEL_HEIGHT * MODEL_WIDTH;

/// `PostProcesser` 支持的几何尺寸。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostGeometry {
    /// 全尺寸宽度。
    pub width: usize,
    /// 全尺寸高度。
    pub height: usize,
}

/// 双目图像张量的只读切片视图。
pub type ImageTensorViews<'a> = [&'a [f32]; 2];
/// 双目图像张量（拥有所有权）。
pub type ImageTensors = [Vec<f32>; 2];

/// `PostModels::warp` 的输出：两张对齐后的图像张量与两张遮罩张量。
#[derive(Clone, Debug, Default)]
pub struct WarpOutput {
    /// 对齐后的两张图像张量 `[1, 3, height, width]`。
    pub images: ImageTensors,
    /// 对齐后的两张遮罩张量 `[1, 3, 96, 768]`。
    pub masks: ImageTensors,
}

const POST_GEOMETRIES: [PostGeometry; 3] = [
    PostGeometry {
        width: 3840,
        height: 384,
    },
    PostGeometry {
        width: 6000,
        height: 600,
    },
    PostGeometry {
        width: 7680,
        height: 768,
    },
];

/// 返回 `PostProcesser` 支持的三套几何。
#[must_use]
pub fn post_geometries() -> Vec<PostGeometry> {
    POST_GEOMETRIES.to_vec()
}

fn normalized_ceiling() -> f32 {
    255.0f32.mul_add((2.0f64 / 255.0f64) as f32, -1.0f32)
}

fn within_normalized_range(values: &[f32]) -> bool {
    let ceiling = normalized_ceiling();
    values.iter().all(|&v| (-1.0f32..=ceiling).contains(&v))
}

fn tensor(name: &str, shape: &[usize]) -> CoreMlTensor {
    CoreMlTensor {
        name: name.to_owned(),
        shape: shape.to_vec(),
        data_type: CoreMlDataType::Float32,
        trusted_finite: false,
    }
}

/// u8 派生输入（packHigh/areaPack 的 u8→f32 归一化）：由构造保证有限，跳过进模型前全量扫描。
/// 仅用于确由解码帧 u8 派生的张量；模型输出派生张量一律用 [`tensor`]。
fn tensor_trusted(name: &str, shape: &[usize]) -> CoreMlTensor {
    CoreMlTensor {
        trusted_finite: true,
        ..tensor(name, shape)
    }
}

fn resources(pairs: &[(&str, &str); 5]) -> Vec<CoreMlResource> {
    pairs
        .iter()
        .map(|&(path, sha256)| CoreMlResource {
            path: path.to_owned(),
            sha256: sha256.to_owned(),
        })
        .collect()
}

fn backbone_resources() -> Vec<CoreMlResource> {
    resources(&[
        (
            "analytics/coremldata.bin",
            "a1cf0456ac0d8f8080467b2c7f947a024e596caeb2705a02b04d23c5bddb10e5",
        ),
        (
            "coremldata.bin",
            "3f4fe06baceaa4fc9d70aaf017378a6680f39e8e93271aca1d5712942f9f1438",
        ),
        (
            "metadata.json",
            "5aba85944ebbb6b5571e72d1c7fc9bf867e496f704dfd424f402c4d6058bdb01",
        ),
        (
            "model.mil",
            "33692b60c9c4e3d14d28ac0b4939dc2774f8f4fd1cf7d08e1b785c61460b6f2a",
        ),
        (
            "weights/weight.bin",
            "f6909f645fe9516cdc4d6af7bb62535d0680efa86284ab84daf2b35263e896b3",
        ),
    ])
}

fn flow_resources() -> Vec<CoreMlResource> {
    resources(&[
        (
            "analytics/coremldata.bin",
            "5f5c081b43cc8a6f5c2997e38e6af32969c4bcebd44c73cee884f8ec82808889",
        ),
        (
            "coremldata.bin",
            "37b392d73698984d3e889cd7cabfd39dbc18685666c578389832aceb11ec86de",
        ),
        (
            "metadata.json",
            "4f9e49811d8a76ffec86ef912844254a45d63027a5bf5aa5e29b841f9eb8a0a5",
        ),
        (
            "model.mil",
            "9b0a3f05a28198502c042f615a0160455e2bb5271cbc2025affe51a5f4bac909",
        ),
        (
            "weights/weight.bin",
            "2e56f00ea1d3ccdf6266552941f2961e7e1d002fd5f964e8ff5fa39e415fbbd6",
        ),
    ])
}

fn post_resources(geometry: usize, stage: usize) -> Vec<CoreMlResource> {
    const TABLE: [[(&str, &str); 5]; 6] = [
        // 384x3840 WithoutBlending
        [
            (
                "analytics/coremldata.bin",
                "1e8adbd198e17facb5fd48276f03f95c4c82b2881db2ba68c02d15082cc0a491",
            ),
            (
                "coremldata.bin",
                "dec34be50c06d28ab5b0e7346fe6c3c9a92d3e39b893138ceec8b2d98e4cf83c",
            ),
            (
                "metadata.json",
                "0d25a8350181cfa0e815e61941073dff9d1c392dcf19885a5a8c2d0f84a4992d",
            ),
            (
                "model.mil",
                "dfad8a8bb37274c4fa4ce52b677a7ed217c57afc2bdb22ec1867513f1cc6cd8c",
            ),
            (
                "weights/weight.bin",
                "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa",
            ),
        ],
        // 384x3840 OnlyBlending
        [
            (
                "analytics/coremldata.bin",
                "0d89f7144fb9a801d63146db6d60f9dbe6257149a7abb948a3899eb0023b2e7a",
            ),
            (
                "coremldata.bin",
                "836d013d103c07acdb6ffa035ca56496500318c4b395cd354904a0335f734e1c",
            ),
            (
                "metadata.json",
                "1721cf1e232a97f82ee68bd52c1ba716d812bdf7ef05b8d609fc4a3cd464156b",
            ),
            (
                "model.mil",
                "f4fa92d69abbbb41df3b60470cd590f160fc150f7eaeab49c01d910ea64d37ec",
            ),
            (
                "weights/weight.bin",
                "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5",
            ),
        ],
        // 600x6000 WithoutBlending
        [
            (
                "analytics/coremldata.bin",
                "c7bb625bc145158193cc84cbc53230a420e68c5f2f853df0c6f0a3e3d0dc1af1",
            ),
            (
                "coremldata.bin",
                "8a7aeafe98e0e754d5b22bdcd0b75f19f14b391e60b4922a8396999c4eb03b21",
            ),
            (
                "metadata.json",
                "a59286e247c8b3a71048de45d8d4485a0d182af7cdbc43d53d67be76e487effd",
            ),
            (
                "model.mil",
                "0e93597eca4abb4070353497fa2d63c1214d0297c89fef4c8dbaff4619440e12",
            ),
            (
                "weights/weight.bin",
                "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa",
            ),
        ],
        // 600x6000 OnlyBlending
        [
            (
                "analytics/coremldata.bin",
                "980d165d6a939b3c3db7572786c37440de17ffe1d1599c6a4b61adf7b4816942",
            ),
            (
                "coremldata.bin",
                "fa7a2d3fa68ee54fabb769453fec97f7109f331b58ea296c32e136082e7e0655",
            ),
            (
                "metadata.json",
                "0f3d695ffd335b9a57d3086e8c35666f99415013bd5a37bb077ed50cba503ecf",
            ),
            (
                "model.mil",
                "172a0a9caa620f7e8efa0b907ddc305ce9e726de4cb171d2c356f7ea3a31abdb",
            ),
            (
                "weights/weight.bin",
                "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5",
            ),
        ],
        // 768x7680 WithoutBlending
        [
            (
                "analytics/coremldata.bin",
                "24ea2fc98aaff03cdf3d2ba542d1ac885ceae504a3bc7652e822ac79be491b80",
            ),
            (
                "coremldata.bin",
                "265b07ed90be29cc173bc7584f497da462244a377f025dcf01834303389ea36d",
            ),
            (
                "metadata.json",
                "0e9bd2b51be54396bb60cbc64d5b15492fd25a11d0a95d1c46574bcccea9fe2e",
            ),
            (
                "model.mil",
                "b5cab6e44466208d014c2c3f9a3fbdfa3fd64d3233bf63e68ecd3b4b3838acfb",
            ),
            (
                "weights/weight.bin",
                "26ac14e622a19dfc745bee37e4c95dc6de49fba2664419df1747276edc9872aa",
            ),
        ],
        // 768x7680 OnlyBlending
        [
            (
                "analytics/coremldata.bin",
                "b09c64b144602f0aa8cd099f756fe9156eaad5483263bdc6c946ded8ace522f4",
            ),
            (
                "coremldata.bin",
                "02cd58c3d695b8c09c055b2a3adddc3a59efd792d387f62696ea7225c47b852f",
            ),
            (
                "metadata.json",
                "4dd861e3a3e75307871a3bb48025996debb9e57317d1c3ce128568f30c962d23",
            ),
            (
                "model.mil",
                "121a9d3cde4469e26a787b0862501c97e5def560d1881fc19213b48fdc5a509a",
            ),
            (
                "weights/weight.bin",
                "5bb8db499c95412c68df53488a28670007a77f0e9aa522d31b41a6b905025dd5",
            ),
        ],
    ];
    resources(&TABLE[geometry * 2 + stage])
}

fn warp_inputs(width: usize, height: usize) -> Vec<CoreMlTensor> {
    vec![
        tensor_trusted("image_hr_00", &[1, 3, height, width]),
        tensor_trusted("image_hr_01", &[1, 3, height, width]),
        tensor("flow_lr_00", &[1, 2, 96, 768]),
        tensor("flow_lr_01", &[1, 2, 96, 768]),
        tensor_trusted("mask_lr_00", &[1, 3, 96, 768]),
        tensor_trusted("mask_lr_01", &[1, 3, 96, 768]),
    ]
}

fn warp_outputs(width: usize, height: usize) -> Vec<CoreMlTensor> {
    vec![
        tensor("warped_image_00", &[1, 3, height, width]),
        tensor("warped_image_01", &[1, 3, height, width]),
        tensor("warped_mask_00", &[1, 3, 96, 768]),
        tensor("warped_mask_01", &[1, 3, 96, 768]),
    ]
}

fn blend_inputs(width: usize, height: usize) -> Vec<CoreMlTensor> {
    warp_outputs(width, height)
}

fn blend_outputs(width: usize, height: usize) -> Vec<CoreMlTensor> {
    vec![tensor("stitched", &[1, 3, height, width])]
}

fn decode_flow_with_gather(bytes: &[u8]) -> Result<Vec<u8>> {
    let decoded = decode_dinfer_resource(bytes)?;
    rewrite_large_flow_resamples(decoded)
}

/// 主干特征模型（`NNBackbone.mlmodelc`）：两张归一化的 RGB `[1, 3, 96, 768]` 进，四张特征出。
#[derive(Debug)]
pub struct BackboneModel {
    model: CoreMlModel,
}

fn backbone_request(model_root: &str, units: CoreMlComputeUnits) -> CoreMlModelRequest {
    CoreMlModelRequest {
        directory: format!("{model_root}/NNBackbone.mlmodelc"),
        package_name: "HighPrecision NNBackbone.mlmodelc".to_owned(),
        resources: backbone_resources(),
        inputs: vec![
            tensor_trusted("image_00", &[1, 3, 96, 768]),
            tensor_trusted("image_01", &[1, 3, 96, 768]),
        ],
        outputs: vec![
            tensor("features_s16_00", &[2, 192, 6, 48]),
            tensor("features_s16_01", &[2, 192, 6, 48]),
            tensor("features_s8_00", &[2, 192, 12, 96]),
            tensor("features_s8_01", &[2, 192, 12, 96]),
        ],
        units,
    }
}

impl BackboneModel {
    /// 打开 `model_root/NNBackbone.mlmodelc`。
    ///
    /// # Errors
    ///
    /// 当模型包缺失、指纹不符或 Core ML 加载失败时透传错误。
    pub fn open(model_root: &str, units: CoreMlComputeUnits) -> Result<Self> {
        let request = backbone_request(model_root, units);
        let model = CoreMlModel::open(&request, &decode_dinfer_resource)?;
        Ok(Self { model })
    }

    /// 预测两张 `[1, 3, 96, 768]` 输入张量的四张特征。
    ///
    /// # Errors
    ///
    /// 当输入形状不等于 [`MODEL_ELEMENTS`]、数值超出原生归一化范围，或 Core ML 预测失败时返回错误。
    pub fn predict(&self, first: &[f32], second: &[f32]) -> Result<Features> {
        for input in [first, second] {
            if input.len() != MODEL_ELEMENTS {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "NNBackbone 的输入必须是 [1,3,96,768]",
                ));
            }
            if !within_normalized_range(input) {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "NNBackbone 的输入超出原生归一化字节范围",
                ));
            }
        }
        let mut predicted = self.model.predict(&[first, second], None)?;
        if predicted.len() != 4 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "NNBackbone 应当给出四张特征",
            ));
        }
        let mut drain = predicted.drain(..);
        Ok([
            drain.next().unwrap_or_default(),
            drain.next().unwrap_or_default(),
            drain.next().unwrap_or_default(),
            drain.next().unwrap_or_default(),
        ])
    }

    /// 成功执行的预测次数。
    #[must_use]
    pub fn prediction_count(&self) -> usize {
        self.model.prediction_count()
    }
}

/// 光流模型（`NNFlow.mlmodelc`）：两张图 + 三帧历史特征 + 上一帧流场 + 迭代上下文 + 首帧标志 → 两张流场。
#[derive(Debug)]
pub struct FlowModel {
    model: CoreMlModel,
}

fn flow_request(model_root: &str, units: CoreMlComputeUnits) -> CoreMlModelRequest {
    CoreMlModelRequest {
        directory: format!("{model_root}/NNFlow.mlmodelc"),
        package_name: "HighPrecision NNFlow.mlmodelc".to_owned(),
        resources: flow_resources(),
        inputs: vec![
            tensor_trusted("image_00", &[1, 3, 96, 768]),
            tensor_trusted("image_01", &[1, 3, 96, 768]),
            tensor("features_s16_00_0", &[2, 192, 6, 48]),
            tensor("features_s16_00_1", &[2, 192, 6, 48]),
            tensor("features_s16_00_2", &[2, 192, 6, 48]),
            tensor("features_s16_01_0", &[2, 192, 6, 48]),
            tensor("features_s16_01_1", &[2, 192, 6, 48]),
            tensor("features_s16_01_2", &[2, 192, 6, 48]),
            tensor("features_s8_00_0", &[2, 192, 12, 96]),
            tensor("features_s8_00_1", &[2, 192, 12, 96]),
            tensor("features_s8_00_2", &[2, 192, 12, 96]),
            tensor("features_s8_01_0", &[2, 192, 12, 96]),
            tensor("features_s8_01_1", &[2, 192, 12, 96]),
            tensor("features_s8_01_2", &[2, 192, 12, 96]),
            tensor("p_flow_00", &[1, 2, 96, 768]),
            tensor("p_flow_01", &[1, 2, 96, 768]),
            tensor("iter_context_s16", &[1, 64, 6, 48]),
            tensor("iter_context_s8", &[1, 64, 12, 96]),
            tensor("is_first_frame", &[1]),
        ],
        outputs: vec![
            tensor("flow_00", &[1, 2, 96, 768]),
            tensor("flow_01", &[1, 2, 96, 768]),
        ],
        units,
    }
}

impl FlowModel {
    /// 打开 `model_root/NNFlow.mlmodelc`。
    ///
    /// # Errors
    ///
    /// 当模型包缺失、指纹不符、MIL 改写失败或 Core ML 加载失败时返回错误。
    pub fn open(
        model_root: &str,
        units: CoreMlComputeUnits,
        gather_resamples: bool,
    ) -> Result<Self> {
        let request = flow_request(model_root, units);
        let decoder: &pano_provider_apple_coreml::CoreMlResourceDecoder = if gather_resamples {
            &decode_flow_with_gather
        } else {
            &decode_dinfer_resource
        };
        let model = CoreMlModel::open(&request, decoder)?;
        Ok(Self { model })
    }

    /// 使用拥有所有权的 [`FlowInputs`] 预测两张流场。
    ///
    /// # Errors
    ///
    /// 同 [`Self::predict_views`]。
    pub fn predict(&self, first: &[f32], second: &[f32], history: &FlowInputs) -> Result<Flows> {
        self.predict_views(first, second, &flow_input_views(history))
    }

    /// 使用借用的 [`FlowInputViews`] 预测两张流场。
    ///
    /// # Errors
    ///
    /// 当图像输入长度不等于 [`MODEL_ELEMENTS`]、超出归一化范围、`is_first_frame` 不是 `0.0` 或 `1.0`，
    /// 或 Core ML 预测失败时返回错误。
    pub fn predict_views(
        &self,
        first: &[f32],
        second: &[f32],
        history: &FlowInputViews<'_>,
    ) -> Result<Flows> {
        for input in [first, second] {
            if input.len() != MODEL_ELEMENTS {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "NNFlow 的图像输入必须是 [1,3,96,768]",
                ));
            }
            if !within_normalized_range(input) {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidArgument,
                    "NNFlow 的图像输入超出原生归一化字节范围",
                ));
            }
        }
        if history.is_first_frame != 0.0f32 && history.is_first_frame != 1.0f32 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "NNFlow 的首帧标志只能是 0 或 1",
            ));
        }

        let flag = [history.is_first_frame];
        let mut inputs: Vec<&[f32]> = Vec::with_capacity(19);
        inputs.push(first);
        inputs.push(second);
        for group in &history.features {
            for slot in group {
                inputs.push(slot);
            }
        }
        for flow in &history.previous_flow {
            inputs.push(flow);
        }
        for context in &history.iteration_context {
            inputs.push(context);
        }
        inputs.push(&flag);

        let mut predicted = self.model.predict(&inputs, None)?;
        if predicted.len() != 2 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "NNFlow 应当给出两张流场",
            ));
        }
        let second_flow = predicted.pop().unwrap_or_default();
        let first_flow = predicted.pop().unwrap_or_default();
        Ok([first_flow, second_flow])
    }

    /// 成功执行的预测次数。
    #[must_use]
    pub fn prediction_count(&self) -> usize {
        self.model.prediction_count()
    }
}

/// 成对的 `PostProcesser+WithoutBlending` 与 `PostProcesser+OnlyBlending` 模型包。
#[derive(Debug)]
pub struct PostModels {
    warp: CoreMlModel,
    blend: CoreMlModel,
    width: usize,
    height: usize,
}

fn post_request(
    model_root: &str,
    width: usize,
    height: usize,
    units: CoreMlComputeUnits,
    index: usize,
    stage: usize,
) -> CoreMlModelRequest {
    let prefix = if stage != 0 {
        "OnlyBlending_"
    } else {
        "WithoutBlending_"
    };
    let name = format!("PostProcesser+{prefix}{height}x{width}.mlmodelc");
    CoreMlModelRequest {
        directory: format!("{model_root}/{name}"),
        package_name: name,
        resources: post_resources(index, stage),
        inputs: if stage != 0 {
            blend_inputs(width, height)
        } else {
            warp_inputs(width, height)
        },
        outputs: if stage != 0 {
            blend_outputs(width, height)
        } else {
            warp_outputs(width, height)
        },
        units,
    }
}

impl PostModels {
    /// 打开指定几何尺寸下的 `WithoutBlending` 与 `OnlyBlending` 两个模型包。
    ///
    /// # Errors
    ///
    /// - 当 `(width, height)` 不在 [`post_geometries()`] 中时返回 [`ErrorCode::Unsupported`]；
    /// - 当模型包缺失、指纹不符或 Core ML 加载失败时透传错误。
    pub fn open(
        model_root: &str,
        width: usize,
        height: usize,
        units: CoreMlComputeUnits,
    ) -> Result<Self> {
        let Some(index) = POST_GEOMETRIES
            .iter()
            .position(|g| g.width == width && g.height == height)
        else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                "PostProcesser 只有 384x3840 / 600x6000 / 768x7680 三套包",
            ));
        };

        let open_stage = |stage: usize| -> Result<CoreMlModel> {
            let request = post_request(model_root, width, height, units, index, stage);
            CoreMlModel::open(&request, &decode_dinfer_resource)
        };

        let warp = open_stage(0)?;
        let blend = open_stage(1)?;
        Ok(Self {
            warp,
            blend,
            width,
            height,
        })
    }

    /// 执行 `WithoutBlending`（warp）阶段。
    ///
    /// # Errors
    ///
    /// 同 [`Self::warp_views`]。
    pub fn warp(
        &self,
        images: &ImageTensors,
        flows: &Flows,
        masks: &ImageTensors,
        reader: Option<&CoreMlOutputReader>,
    ) -> Result<WarpOutput> {
        self.warp_views(
            [images[0].as_slice(), images[1].as_slice()],
            flows,
            masks,
            reader,
        )
    }

    /// 执行 `OnlyBlending`（blend）阶段。
    ///
    /// # Errors
    ///
    /// 同 [`Self::blend_views`]。
    pub fn blend(
        &self,
        images: &ImageTensors,
        masks: &ImageTensors,
        reader: Option<&CoreMlOutputReader>,
    ) -> Result<Vec<f32>> {
        self.blend_views([images[0].as_slice(), images[1].as_slice()], masks, reader)
    }

    /// 使用切片视图执行 `WithoutBlending`（warp）阶段。
    ///
    /// # Errors
    ///
    /// 当输入形状不符或 Core ML 预测失败时返回错误。
    pub fn warp_views(
        &self,
        images: ImageTensorViews<'_>,
        flows: &Flows,
        masks: &ImageTensors,
        reader: Option<&CoreMlOutputReader>,
    ) -> Result<WarpOutput> {
        let inputs: [&[f32]; 6] = [
            images[0],
            images[1],
            flows[0].as_slice(),
            flows[1].as_slice(),
            masks[0].as_slice(),
            masks[1].as_slice(),
        ];
        let mut predicted = self.warp.predict(&inputs, reader)?;
        if predicted.len() != 4 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "warp 应当给出两张图与两张遮罩",
            ));
        }
        let mut drain = predicted.drain(..);
        Ok(WarpOutput {
            images: [
                drain.next().unwrap_or_default(),
                drain.next().unwrap_or_default(),
            ],
            masks: [
                drain.next().unwrap_or_default(),
                drain.next().unwrap_or_default(),
            ],
        })
    }

    /// 使用切片视图执行 `OnlyBlending`（blend）阶段。
    ///
    /// # Errors
    ///
    /// 当输入形状不符或 Core ML 预测失败时返回错误。
    pub fn blend_views(
        &self,
        images: ImageTensorViews<'_>,
        masks: &ImageTensors,
        reader: Option<&CoreMlOutputReader>,
    ) -> Result<Vec<f32>> {
        let inputs: [&[f32]; 4] = [
            images[0],
            images[1],
            masks[0].as_slice(),
            masks[1].as_slice(),
        ];
        let mut predicted = self.blend.predict(&inputs, reader)?;
        if predicted.len() != 1 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidFormat,
                "blend 应当给出一张成片",
            ));
        }
        Ok(predicted.pop().unwrap_or_default())
    }

    /// 模型宽度。
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// 模型高度。
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// 两个阶段已完成的预测次数总和。
    #[must_use]
    pub fn prediction_count(&self) -> usize {
        self.warp.prediction_count() + self.blend.prediction_count()
    }
}

/// Original CUDA model graphs in backbone, flow, warp, blend order.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn cuda_graphs(
    root: &str,
    width: usize,
    height: usize,
) -> Result<[pano_provider_nvidia::MilGraph; 4]> {
    let units = CoreMlComputeUnits::All;
    let index = POST_GEOMETRIES
        .iter()
        .position(|g| (g.width, g.height) == (width, height))
        .ok_or_else(|| {
            Error::new(
                domain::CONTRACTS,
                ErrorCode::Unsupported,
                "Unsupported post geometry",
            )
        })?;
    let load =
        |request| pano_provider_apple_coreml::load_cuda_graph(&request, &decode_dinfer_resource);
    let requests = [
        backbone_request(root, units),
        flow_request(root, units),
        post_request(root, width, height, units, index, 0),
        post_request(root, width, height, units, index, 1),
    ];
    std::thread::scope(|scope| {
        let tasks = requests.map(|request| scope.spawn(move || load(request)));
        let [backbone, flow, warp, blend] = tasks.map(|task| {
            task.join()
                .map_err(|_| {
                    Error::new(
                        domain::PLATFORM,
                        ErrorCode::InternalError,
                        "CUDA model loader stopped",
                    )
                })
                .and_then(|graph| graph)
        });
        Ok([backbone?, flow?, warp?, blend?])
    })
}
