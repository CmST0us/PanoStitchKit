// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI OQ / Avata 360 系列相机 profile、色彩还原与 djmd 元数据的机型 schema。
//!
//! 机型语义的唯一转换点：字段号的含义按机型不同，这里转换一次，之后整条链路只见
//! 字段的含义，不见机型。
//!
//! 不解析容器结构本身：容器层在 `pano-container-isobmff`，线格式在
//! [`pano_core::wire`]。isobmff 是共享的基础设施而不是同级的能力插件——它不认识
//! 任何机型，只会走盒子树。

pub mod camera_profile;
pub mod color_grading;
pub mod color_pipeline;
pub mod denoise_config;
pub mod denoise_tables;
pub mod factory_calibration;
pub mod metadata_frames;
pub mod metadata_schema;
pub mod model_resource;
pub mod quaternion;
pub mod temperature_timeline;
pub mod video_metadata;

pub use camera_profile::{
    LensCalibrationInput, ProductModel, ResolvedProfile, RigInput, STREAM0, STREAM1, describe,
    parse_product_model, resolve_profile,
};
pub use color_grading::{ColorTransferPreset, CubeLut3D};
pub use color_pipeline::{ColorGrade, ColorPipeline, DisplayTarget, HdrStyle};
pub use denoise_config::{
    AI_MODEL_A_LIGHT_RESOURCES, AI_MODEL_A_RESOURCES, AI_MODEL_B_RESOURCES, AiComputeUnitsHint,
    AiFrameParams, AiModelResourceEntry, AiTemporalMetaState, BasicFrameParams, DenoiseEngineKind,
    DenoiseLevel, DenoiseMetaInput, FT_DENOISE_AES128_KEY, LightFrameParams, ai_source_mode_tag,
    blind_noise_estimation, decrypt_ft_denoise_bin, device_version_for_schema, fps_bucket_for,
    is_apple_silicon_nn_denoise_supported, load_external_ai_preset, load_external_basic_preset,
    load_external_light_preset, resolve_ai_params, resolve_ai_params_from_bundle,
    resolve_basic_params, resolve_basic_params_from_bundle, resolve_light_params,
    resolve_light_params_from_bundle, select_ai_compute_units_for_chip,
};
pub use denoise_tables::{
    AiDrcEntry, AiPresetBundle, BasicMulTable, BasicPresetBundle, BasicSpeDrcEntry, KfCommonTable,
    LightKfTable, LightMulTable, LightPresetBundle, LightSpeDrcEntry, NrSettingTable, TplDrcEntry,
    embedded_ai_basic_preset, embedded_ai_light_preset, embedded_basic_preset,
    embedded_light_preset,
};
pub use factory_calibration::{
    CalibrationSlot, FactoryLensCalibration, PanoramaCalibration, PanoramaCalibrationSet,
    parse_dewarp_params, parse_panorama_calibration, parse_panorama_calibration_set,
};
pub use metadata_frames::{
    CameraExposureMetaFrame, ClipMetadata, ColorMode, ExposureFrame, ExtriLensMode, ImuFrame,
    SampleContents, SensorTemperatureFrame, StreamMetadata, TimedAttitude, VideoStreamType,
    attitude_score, merge_clip_metadata, merge_stream_metadata, parse_product_sample,
};
pub use metadata_schema::{
    AttitudeKind, MetadataSchema, discover_schema, known_schema_names, schema_for,
    schema_from_proto_filename,
};
pub use model_resource::decode_dinfer_resource;
pub use quaternion::normalized_dji_compatible;
pub use temperature_timeline::TemperatureTimeline;
pub use video_metadata::{
    VideoMetadata, discover_chapter_segments, parse_video_metadata, read_video_metadata,
    read_video_metadata_segments,
};

/// 线格式辅助：按字段号取第一个指定线类型的值。
mod fields {
    use pano_core::wire::{Field, FieldValue, WireType, first_field, read_f32};

    /// 第一个长度前缀字段的字节。
    pub(crate) fn bytes<'a>(fields: &[Field<'a>], number: u32) -> Option<&'a [u8]> {
        first_field(fields, number, Some(WireType::LengthDelimited)).and_then(Field::bytes)
    }

    /// 第一个 varint 字段的值。
    pub(crate) fn varint(fields: &[Field<'_>], number: u32) -> Option<u64> {
        first_field(fields, number, Some(WireType::Varint)).and_then(Field::scalar)
    }

    /// 第一个 fixed32 字段按小端 `f32` 解释的值，不检查有限性。
    pub(crate) fn fixed32(fields: &[Field<'_>], number: u32) -> Option<f32> {
        match first_field(fields, number, Some(WireType::Fixed32))?.value {
            FieldValue::Fixed32(bytes) => Some(read_f32(bytes)),
            _ => None,
        }
    }

    /// 所有指定字段号的长度前缀字段的字节，按出现顺序。
    pub(crate) fn all_bytes<'f, 'a>(
        fields: &'f [Field<'a>],
        number: u32,
    ) -> impl Iterator<Item = &'a [u8]> + 'f {
        fields.iter().filter_map(move |field| match field.value {
            FieldValue::LengthDelimited(bytes) if field.number == number => Some(bytes),
            _ => None,
        })
    }
}
