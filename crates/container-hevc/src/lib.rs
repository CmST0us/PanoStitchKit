// SPDX-License-Identifier: LicenseRef-Proprietary

//! HEVC 码流描述：hvcC 记录、Annex-B ↔ length-prefixed 的换装，以及 SPS 里
//! hvcC 需要的那几个字段。
//!
//! 没有任何平台依赖——不用 `FFmpeg`、不用 `VideoToolbox`。这些都是容器与码流
//! 之间的描述，谁解码、谁封装都不改变字节布局，所以它属于容器插件。编解码
//! provider 引用这里，而不是反过来让容器去依赖某个平台的编解码模块。

pub mod bitstream;
pub mod configuration;

pub use bitstream::{
    NAL_PPS, NAL_SPS, NAL_VPS, Sample, SpsConfigurationFields, annex_b_nal_units,
    build_configuration_from_parameter_sets, build_length_prefixed_access_unit, is_irap_nal_type,
    nal_unit_type, parse_sps_configuration_fields, split_annex_b_nal_units,
};
pub use configuration::{
    DecoderConfigurationRecord, NalArray, ParameterSets, build_configuration_record,
    extract_parameter_sets, parse_configuration_record, validate_access_unit,
};
