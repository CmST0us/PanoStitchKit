// SPDX-License-Identifier: LicenseRef-Proprietary

//! DNG/TIFF 里的 DJI 私有元数据。
//!
//! DNG 就是带私有标签的 TIFF：这里走 IFD 链找到那几个标签，把里面的结构体按
//! 已恢复的偏移读出来。偏移是**逆向得到的 ABI**，不是可以整理的布局——结构里
//! 那几个 opaque 字段保留原样正是为了让偏移不漂移。
//!
//! 只解析文件，不认识任何渲染或几何语义——那些在配方与相机插件里。
//!
//! 全程不信任输入：每一个偏移、长度与计数都对文件实际大小校验过。DNG 是外部
//! 数据，损坏的 IFD 可以指向文件之外。

mod xmp;

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use pano_core::math::Quaternion;
use pano_core::{Error, ErrorCode, Result, Status, domain};

pub use xmp::parse_xmp;

/// f-theta 多项式模型的参数子集。
///
/// 容器只负责把它从文件里读出来；怎么投影是配方的事，所以这里不依赖配方的
/// 同名类型——那会让一个纯解析库反过来依赖渲染配方。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FThetaCalibration {
    /// 焦距 x。
    pub fx: f64,
    /// 焦距 y。
    pub fy: f64,
    /// 主点 x。
    pub cx: f64,
    /// 主点 y。
    pub cy: f64,
    /// 径向系数。
    pub radial: [f64; 10],
    /// 有效的径向系数个数。
    pub radial_count: usize,
    /// 切向系数。
    pub tangential: [f64; 2],
    /// 有效的切向系数个数。
    pub tangential_count: usize,
}

/// TIFF 字节序。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ByteOrder {
    /// `II`。
    #[default]
    LittleEndian,
    /// `MM`。
    BigEndian,
}

/// DJI 全景标定标签。
pub const DJI_PANO_CALIBRATION_TAG: u16 = 0x100D;
/// DJI 设备姿态标签。
pub const DJI_DEVICE_ATTITUDE_TAG: u16 = 0x100E;
/// XMP 标签。
pub const XMP_TAG: u16 = 700;
/// 设备姿态 blob 的最小字节数。
pub const DEVICE_ATTITUDE_BLOB_SIZE: usize = 0xC90;
/// 单个镜头出厂标定记录的字节数。
pub const FACTORY_CALIBRATION_RECORD_SIZE: usize = 0x258;
/// 全景标定 blob（两条记录）的最小字节数。
pub const PANORAMA_CALIBRATION_BLOB_SIZE: usize = 0x4B0;
/// 设备姿态里四元数个数的上限。
pub const MAXIMUM_ATTITUDE_QUATERNIONS: usize = 200;

/// DJI 设备姿态标签的内容。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceAttitude {
    /// 第一个解析字。Studio 把前两个字组合成内部 64 位值；二进制中没有它们的
    /// 语义字段名。
    pub word0: u32,
    /// 第二个解析字。
    pub word1: u32,
    /// IMU 到世界坐标的旋转序列。
    pub imu_to_world: Vec<Quaternion>,
    /// blob 末尾的标量。
    pub trailing_scalar: f32,
}

impl DeviceAttitude {
    /// 以 `word0` 为低 32 位、`word1` 为高 32 位组合的值。
    #[must_use]
    pub fn packed_words_low_first(&self) -> u64 {
        u64::from(self.word0) | (u64::from(self.word1) << 32)
    }
}

/// 单个镜头的出厂标定记录。字段名中的十六进制后缀是它在记录里的偏移。
#[derive(Clone, Debug, PartialEq)]
pub struct LensCalibration {
    /// 0x000 处的不透明字节。
    pub opaque000: [u8; 16],
    /// 0x010 处的不透明字节。
    pub opaque010: [u8; 16],
    /// 0x020 处的不透明字节。
    pub opaque020: [u8; 64],

    /// 主点 x。
    pub cx: f64,
    /// 主点 y。
    pub cy: f64,
    /// 焦距 x。
    pub fx: f64,
    /// 焦距 y。
    pub fy: f64,
    /// 统一模型的 xi。
    pub xi: f64,
    /// 径向系数。
    pub radial: [f64; 10],
    /// 有效的径向系数个数（不超过 10）。
    pub radial_count: u8,
    /// 切向系数。
    pub tangential: [f64; 2],
    /// 有效的切向系数个数（不超过 2）。
    pub tangential_count: u8,
    /// 标定温度。
    pub calibration_temperature: i16,
    /// 标定图像宽度。
    pub image_width: u16,
    /// 标定图像高度。
    pub image_height: u16,
    /// 0x0F8 处的标量。
    pub scalar0f8: f32,

    /// 俯仰角。
    pub pitch: f64,
    /// 横滚角。
    pub roll: f64,
    /// 偏航角。
    pub yaw: f64,
    /// 0x118 处的不透明字节。
    pub opaque118: [u8; 16],
    /// 相机外参。
    pub camera_extrinsic: Quaternion,
    /// 相机到 IMU 的外参。
    pub camera_imu_extrinsic: Quaternion,
    /// 0x168 处的系数组。
    pub coefficients168: [f64; 14],
    /// 0x1D8 处的系数组。
    pub coefficients1d8: [f64; 14],
    /// 相机-IMU 标定是否启用。
    pub camera_imu_calibration_enabled: bool,
    /// 温度补偿是否启用。
    pub temperature_compensation_enabled: bool,
    /// 0x24A 处的不透明字节。
    pub opaque24a: [u8; 6],
    /// 温度补偿系数。
    pub temperature_compensation_k: f64,
}

impl Default for LensCalibration {
    fn default() -> Self {
        Self {
            opaque000: [0; 16],
            opaque010: [0; 16],
            opaque020: [0; 64],
            cx: 0.0,
            cy: 0.0,
            fx: 0.0,
            fy: 0.0,
            xi: 0.0,
            radial: [0.0; 10],
            radial_count: 0,
            tangential: [0.0; 2],
            tangential_count: 0,
            calibration_temperature: 0,
            image_width: 0,
            image_height: 0,
            scalar0f8: 0.0,
            pitch: 0.0,
            roll: 0.0,
            yaw: 0.0,
            opaque118: [0; 16],
            camera_extrinsic: Quaternion::default(),
            camera_imu_extrinsic: Quaternion::default(),
            coefficients168: [0.0; 14],
            coefficients1d8: [0.0; 14],
            camera_imu_calibration_enabled: false,
            temperature_compensation_enabled: false,
            opaque24a: [0; 6],
            temperature_compensation_k: 0.0,
        }
    }
}

impl LensCalibration {
    /// 取出 f-theta 模型需要的参数。
    #[must_use]
    pub fn ftheta(&self) -> FThetaCalibration {
        FThetaCalibration {
            fx: self.fx,
            fy: self.fy,
            cx: self.cx,
            cy: self.cy,
            radial: self.radial,
            radial_count: usize::from(self.radial_count),
            tangential: self.tangential,
            tangential_count: usize::from(self.tangential_count),
        }
    }
}

/// 双镜头标定。顺序与 Studio 的 `dng::genInnateMeta` 一致。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DualLensCalibration {
    /// 主镜头。
    pub master: LensCalibration,
    /// 从镜头。
    pub slave: LensCalibration,
}

/// 从 XMP 里读出的 DJI 字段。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XmpMetadata {
    /// `drone-dji:ReadoutTimer`。
    pub readout_timer: Option<u64>,
    /// `drone-dji:SensorDirection`。
    pub sensor_direction: Option<i64>,
    /// `drone-dji:ImuSamplingRate`。
    pub imu_sampling_rate: Option<u32>,
    /// `drone-dji:ITDValue`。
    pub itd_value: Option<i64>,
    /// `drone-dji:SensorWidth`。
    pub sensor_width: Option<u32>,
    /// `drone-dji:SensorHeight`。
    pub sensor_height: Option<u32>,
    /// `drone-dji:EposureEIMode`。DJI 写入和解析的键名确实采用了这个拼写。
    pub eposure_ei_mode: Option<u32>,
}

/// 渲染侧使用的固有元数据。
#[derive(Clone, Debug, PartialEq)]
pub struct InnateMetadata {
    /// 双镜头标定。
    pub cameras: DualLensCalibration,
    /// 读出时间。
    pub readout_time: Option<u64>,
    /// IMU 采样率。
    pub imu_sampling_rate: Option<u32>,
    /// 传感器帧率。
    pub sensor_frame_rate: f64,
    /// ITD 值。
    pub itd_value: Option<i64>,
    /// LRO 值。
    pub lro_value: i64,
    /// 传感器宽度。
    pub sensor_width: Option<u32>,
    /// 传感器高度。
    pub sensor_height: Option<u32>,
    /// 卷帘快门网格宽度。
    pub rolling_shutter_grid_width: i32,
    /// 卷帘快门网格高度。
    pub rolling_shutter_grid_height: i32,
    /// 全景网格宽度。
    pub panorama_grid_width: i32,
    /// 全景网格高度。
    pub panorama_grid_height: i32,
    /// 标定宽度。
    pub calibration_width: i32,
    /// 标定高度。
    pub calibration_height: i32,
    /// 镜头类型。
    pub camera_lens_type: i32,
    /// 外参类型。
    pub extrinsic_type: i32,
}

impl Default for InnateMetadata {
    fn default() -> Self {
        Self {
            cameras: DualLensCalibration::default(),
            readout_time: None,
            imu_sampling_rate: None,
            sensor_frame_rate: 30.0,
            itd_value: None,
            lro_value: 4702,
            sensor_width: None,
            sensor_height: None,
            rolling_shutter_grid_width: 0,
            rolling_shutter_grid_height: 0,
            panorama_grid_width: 240,
            panorama_grid_height: 240,
            calibration_width: 3840,
            calibration_height: 3840,
            camera_lens_type: 8,
            extrinsic_type: 0,
        }
    }
}

/// 一个 DNG 文件里的 DJI 元数据。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    /// 文件字节序。
    pub byte_order: ByteOrder,
    /// 是否为 `BigTIFF`。
    pub is_bigtiff: bool,
    /// 设备姿态标签。
    pub attitude: Option<DeviceAttitude>,
    /// 全景标定标签。
    pub calibration: Option<DualLensCalibration>,
    /// XMP 字段。
    pub xmp: XmpMetadata,
}

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

/// `offset + length` 落在 `capacity` 内，且加法不溢出。
fn range_fits(offset: u64, length: u64, capacity: u64) -> bool {
    offset <= capacity && length <= capacity - offset
}

/// 按字节序读取标量。所有读取越界返回 `None`。
#[derive(Clone, Copy)]
struct ScalarReader<'a> {
    data: &'a [u8],
    order: ByteOrder,
}

impl<'a> ScalarReader<'a> {
    fn new(data: &'a [u8], order: ByteOrder) -> Self {
        Self { data, order }
    }

    fn slice(&self, offset: u64, count: usize) -> Option<&'a [u8]> {
        if !range_fits(offset, count as u64, self.data.len() as u64) {
            return None;
        }
        let start = usize::try_from(offset).ok()?;
        self.data.get(start..start.checked_add(count)?)
    }

    fn array<const N: usize>(&self, offset: u64) -> Option<[u8; N]> {
        self.slice(offset, N)?.try_into().ok()
    }

    fn u8(&self, offset: u64) -> Option<u8> {
        self.slice(offset, 1)?.first().copied()
    }

    fn u16(&self, offset: u64) -> Option<u16> {
        let raw = self.array::<2>(offset)?;
        Some(match self.order {
            ByteOrder::LittleEndian => u16::from_le_bytes(raw),
            ByteOrder::BigEndian => u16::from_be_bytes(raw),
        })
    }

    fn i16(&self, offset: u64) -> Option<i16> {
        self.u16(offset).map(|raw| raw as i16)
    }

    fn u32(&self, offset: u64) -> Option<u32> {
        let raw = self.array::<4>(offset)?;
        Some(match self.order {
            ByteOrder::LittleEndian => u32::from_le_bytes(raw),
            ByteOrder::BigEndian => u32::from_be_bytes(raw),
        })
    }

    fn u64(&self, offset: u64) -> Option<u64> {
        let raw = self.array::<8>(offset)?;
        Some(match self.order {
            ByteOrder::LittleEndian => u64::from_le_bytes(raw),
            ByteOrder::BigEndian => u64::from_be_bytes(raw),
        })
    }

    fn f32(&self, offset: u64) -> Option<f32> {
        self.u32(offset).map(f32::from_bits)
    }

    fn f64(&self, offset: u64) -> Option<f64> {
        self.u64(offset).map(f64::from_bits)
    }

    /// 读一个按 w, x, y, z 顺序存放的 f64 四元数。
    fn quaternion(&self, offset: u64) -> Option<Quaternion> {
        let w = self.f64(offset)?;
        let x = self.f64(offset + 8)?;
        let y = self.f64(offset + 16)?;
        let z = self.f64(offset + 24)?;
        Some(Quaternion::new(x, y, z, w))
    }
}

fn calibration_record(data: &[u8], order: ByteOrder) -> Result<LensCalibration> {
    if data.len() < FACTORY_CALIBRATION_RECORD_SIZE {
        return Err(error(
            ErrorCode::OutOfBounds,
            "factory panorama calibration record is shorter than 0x258 bytes",
        ));
    }
    let reader = ScalarReader::new(data, order);
    let mut output = LensCalibration::default();

    let truncated = || {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration intrinsic fields are truncated",
        )
    };
    output.opaque000 = reader.array(0x000).ok_or_else(truncated)?;
    output.opaque010 = reader.array(0x010).ok_or_else(truncated)?;
    output.opaque020 = reader.array(0x020).ok_or_else(truncated)?;
    output.cx = reader.f64(0x060).ok_or_else(truncated)?;
    output.cy = reader.f64(0x068).ok_or_else(truncated)?;
    output.fx = reader.f64(0x070).ok_or_else(truncated)?;
    output.fy = reader.f64(0x078).ok_or_else(truncated)?;
    output.xi = reader.f64(0x080).ok_or_else(truncated)?;

    for (index, value) in (0_u64..).zip(output.radial.iter_mut()) {
        *value = reader.f64(0x088 + index * 8).ok_or_else(|| {
            error(
                ErrorCode::OutOfBounds,
                "factory calibration radial coefficients are truncated",
            )
        })?;
    }
    output.radial_count = reader.u8(0x0D8).ok_or_else(|| {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration radial count is truncated",
        )
    })?;
    if usize::from(output.radial_count) > output.radial.len() {
        return Err(error(
            ErrorCode::InvalidFormat,
            "factory calibration radial count exceeds ten",
        ));
    }

    for (index, value) in (0_u64..).zip(output.tangential.iter_mut()) {
        *value = reader.f64(0x0E0 + index * 8).ok_or_else(|| {
            error(
                ErrorCode::OutOfBounds,
                "factory calibration tangential coefficients are truncated",
            )
        })?;
    }
    output.tangential_count = reader.u8(0x0F0).ok_or_else(|| {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration tangential count is truncated",
        )
    })?;
    if usize::from(output.tangential_count) > output.tangential.len() {
        return Err(error(
            ErrorCode::InvalidFormat,
            "factory calibration tangential count exceeds two",
        ));
    }

    let truncated = || {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration image/orientation fields are truncated",
        )
    };
    output.calibration_temperature = reader.i16(0x0F2).ok_or_else(truncated)?;
    output.image_width = reader.u16(0x0F4).ok_or_else(truncated)?;
    output.image_height = reader.u16(0x0F6).ok_or_else(truncated)?;
    output.scalar0f8 = reader.f32(0x0F8).ok_or_else(truncated)?;
    output.pitch = reader.f64(0x100).ok_or_else(truncated)?;
    output.roll = reader.f64(0x108).ok_or_else(truncated)?;
    output.yaw = reader.f64(0x110).ok_or_else(truncated)?;
    output.opaque118 = reader.array(0x118).ok_or_else(truncated)?;

    let truncated = || {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration quaternion fields are truncated",
        )
    };
    output.camera_extrinsic = reader.quaternion(0x128).ok_or_else(truncated)?;
    output.camera_imu_extrinsic = reader.quaternion(0x148).ok_or_else(truncated)?;

    let truncated = || {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration coefficient arrays are truncated",
        )
    };
    for (index, (first, second)) in (0_u64..).zip(
        output
            .coefficients168
            .iter_mut()
            .zip(output.coefficients1d8.iter_mut()),
    ) {
        *first = reader.f64(0x168 + index * 8).ok_or_else(truncated)?;
        *second = reader.f64(0x1D8 + index * 8).ok_or_else(truncated)?;
    }

    let truncated = || {
        error(
            ErrorCode::OutOfBounds,
            "factory calibration flags are truncated",
        )
    };
    let camera_imu_enabled = reader.u8(0x248).ok_or_else(truncated)?;
    let temperature_enabled = reader.u8(0x249).ok_or_else(truncated)?;
    output.opaque24a = reader.array(0x24A).ok_or_else(truncated)?;
    output.temperature_compensation_k = reader.f64(0x250).ok_or_else(truncated)?;
    output.camera_imu_calibration_enabled = camera_imu_enabled != 0;
    output.temperature_compensation_enabled = temperature_enabled != 0;
    Ok(output)
}

/// TIFF 字段类型的单元字节数；未知类型返回 0。
fn tiff_type_size(kind: u16) -> u64 {
    match kind {
        // 无符号字节、ASCII 文本、有符号字节、未定义字节。
        1 | 2 | 6 | 7 => 1,
        // 无符号短整数、有符号短整数。
        3 | 8 => 2,
        // 无符号长整数、有符号长整数、单精度浮点数、IFD 偏移。
        4 | 9 | 11 | 13 => 4,
        // 无符号有理数、有符号有理数、双精度浮点数、八字节无符号/有符号长整数、
        // 八字节 IFD 偏移。
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => 0,
    }
}

#[derive(Default)]
struct LocatedTags {
    xmp: Option<Vec<u8>>,
    calibration: Option<Vec<u8>>,
    attitude: Option<Vec<u8>>,
}

struct TiffWalker<'a> {
    data: &'a [u8],
    bigtiff: bool,
    reader: ScalarReader<'a>,
    visited: BTreeSet<u64>,
    tags: LocatedTags,
}

impl<'a> TiffWalker<'a> {
    fn new(data: &'a [u8], order: ByteOrder, bigtiff: bool) -> Self {
        Self {
            data,
            bigtiff,
            reader: ScalarReader::new(data, order),
            visited: BTreeSet::new(),
            tags: LocatedTags::default(),
        }
    }

    fn size(&self) -> u64 {
        self.data.len() as u64
    }

    fn walk_ifd_chain(&mut self, mut offset: u64, depth: u32) -> Status {
        while offset != 0 {
            offset = self.walk_one_ifd(offset, depth)?;
        }
        Ok(())
    }

    /// 解析一个 IFD 并递归其子 IFD，返回链上下一个 IFD 的偏移。
    fn walk_one_ifd(&mut self, offset: u64, depth: u32) -> Result<u64> {
        if depth > 32 {
            return Err(error(
                ErrorCode::InvalidFormat,
                "TIFF IFD nesting exceeds 32 levels",
            ));
        }
        if !self.visited.insert(offset) {
            return Ok(0);
        }

        let bigtiff = self.bigtiff;
        let count_size: u64 = if bigtiff { 8 } else { 2 };
        let entry_size: u64 = if bigtiff { 20 } else { 12 };
        let next_size: u64 = if bigtiff { 8 } else { 4 };
        let entry_count = if bigtiff {
            self.reader.u64(offset).ok_or_else(|| {
                error(
                    ErrorCode::OutOfBounds,
                    "BigTIFF IFD count is outside the file",
                )
            })?
        } else {
            let count16 = self.reader.u16(offset).ok_or_else(|| {
                error(ErrorCode::OutOfBounds, "TIFF IFD count is outside the file")
            })?;
            u64::from(count16)
        };
        if entry_count > 1_000_000 {
            return Err(error(
                ErrorCode::InvalidFormat,
                "TIFF IFD has an unreasonable entry count",
            ));
        }
        if entry_count > (u64::MAX - count_size - next_size) / entry_size {
            return Err(error(
                ErrorCode::OutOfBounds,
                "TIFF IFD byte count overflows",
            ));
        }
        let ifd_length = count_size + entry_count * entry_size + next_size;
        if !range_fits(offset, ifd_length, self.size()) {
            return Err(error(
                ErrorCode::OutOfBounds,
                "TIFF IFD extends beyond the file",
            ));
        }
        // 上面已校验 offset + ifd_length 落在文件内，下面的条目偏移都不会溢出。

        let mut child_ifds = Vec::new();
        for index in 0..entry_count {
            let entry_offset = offset + count_size + index * entry_size;
            let header_truncated =
                || error(ErrorCode::OutOfBounds, "TIFF entry header is truncated");
            let tag = self.reader.u16(entry_offset).ok_or_else(header_truncated)?;
            let kind = self
                .reader
                .u16(entry_offset + 2)
                .ok_or_else(header_truncated)?;
            let count = if bigtiff {
                self.reader.u64(entry_offset + 4).ok_or_else(|| {
                    error(ErrorCode::OutOfBounds, "BigTIFF entry count is truncated")
                })?
            } else {
                let count32 = self.reader.u32(entry_offset + 4).ok_or_else(|| {
                    error(ErrorCode::OutOfBounds, "TIFF entry count is truncated")
                })?;
                u64::from(count32)
            };

            let unit_size = tiff_type_size(kind);
            if unit_size == 0 {
                continue;
            }
            let Some(payload_size) = count.checked_mul(unit_size) else {
                return Err(error(
                    ErrorCode::OutOfBounds,
                    "TIFF tag payload size overflows",
                ));
            };
            let value_field = entry_offset + if bigtiff { 12 } else { 8 };
            let inline_capacity: u64 = if bigtiff { 8 } else { 4 };
            let mut payload_offset = value_field;
            if payload_size > inline_capacity {
                payload_offset = if bigtiff {
                    self.reader.u64(value_field).ok_or_else(|| {
                        error(ErrorCode::OutOfBounds, "BigTIFF tag offset is truncated")
                    })?
                } else {
                    let offset32 = self.reader.u32(value_field).ok_or_else(|| {
                        error(ErrorCode::OutOfBounds, "TIFF tag offset is truncated")
                    })?;
                    u64::from(offset32)
                };
            }
            if !range_fits(payload_offset, payload_size, self.size()) {
                return Err(error(
                    ErrorCode::OutOfBounds,
                    "TIFF tag payload extends beyond the file",
                ));
            }

            if tag == XMP_TAG || tag == DJI_PANO_CALIBRATION_TAG || tag == DJI_DEVICE_ATTITUDE_TAG {
                let payload = usize::try_from(payload_offset)
                    .ok()
                    .zip(usize::try_from(payload_size).ok())
                    .and_then(|(start, length)| self.data.get(start..start.checked_add(length)?))
                    .ok_or_else(|| {
                        error(
                            ErrorCode::OutOfBounds,
                            "TIFF tag payload extends beyond the file",
                        )
                    })?;
                let slot = match tag {
                    XMP_TAG => &mut self.tags.xmp,
                    DJI_PANO_CALIBRATION_TAG => &mut self.tags.calibration,
                    _ => &mut self.tags.attitude,
                };
                if slot.is_none() {
                    *slot = Some(payload.to_vec());
                }
            }

            if matches!(tag, 330 | 34665 | 34853 | 40965) {
                self.append_ifd_offsets(kind, count, payload_offset, &mut child_ifds)?;
            }
        }

        let next_offset_location = offset + count_size + entry_count * entry_size;
        let next_ifd = if bigtiff {
            self.reader.u64(next_offset_location).ok_or_else(|| {
                error(
                    ErrorCode::OutOfBounds,
                    "BigTIFF next-IFD pointer is truncated",
                )
            })?
        } else {
            let next32 = self.reader.u32(next_offset_location).ok_or_else(|| {
                error(ErrorCode::OutOfBounds, "TIFF next-IFD pointer is truncated")
            })?;
            u64::from(next32)
        };

        for child in child_ifds {
            if child == 0 {
                continue;
            }
            self.walk_ifd_chain(child, depth + 1)?;
        }
        Ok(next_ifd)
    }

    fn append_ifd_offsets(
        &self,
        kind: u16,
        count: u64,
        payload_offset: u64,
        output: &mut Vec<u64>,
    ) -> Status {
        let width: u64 = match kind {
            3 => 2,
            4 | 13 => 4,
            16 | 18 => 8,
            _ => return Ok(()),
        };
        if count > 1_000_000 {
            return Err(error(
                ErrorCode::InvalidFormat,
                "TIFF child-IFD array is unreasonably large",
            ));
        }
        let truncated = || {
            let message = if width == 8 {
                "BigTIFF child-IFD pointer is truncated"
            } else {
                "TIFF child-IFD pointer is truncated"
            };
            error(ErrorCode::OutOfBounds, message)
        };
        for index in 0..count {
            let location = index
                .checked_mul(width)
                .and_then(|delta| payload_offset.checked_add(delta))
                .ok_or_else(truncated)?;
            let value = match width {
                2 => self.reader.u16(location).map(u64::from),
                4 => self.reader.u32(location).map(u64::from),
                _ => self.reader.u64(location),
            };
            output.push(value.ok_or_else(truncated)?);
        }
        Ok(())
    }
}

/// 解析 DJI 设备姿态标签（0x100E）的内容。
///
/// # Errors
///
/// 数据短于 0xC90 字节或字段被截断时返回 [`ErrorCode::OutOfBounds`]；四元数
/// 个数超过 200 或含非有限值时返回 [`ErrorCode::InvalidFormat`]。
pub fn parse_device_attitude(data: &[u8], byte_order: ByteOrder) -> Result<DeviceAttitude> {
    if data.len() < DEVICE_ATTITUDE_BLOB_SIZE {
        return Err(error(
            ErrorCode::OutOfBounds,
            "DJI device-attitude tag is shorter than 0xC90 bytes",
        ));
    }
    let reader = ScalarReader::new(data, byte_order);
    let header_truncated = || {
        error(
            ErrorCode::OutOfBounds,
            "DJI device-attitude header is truncated",
        )
    };
    let word0 = reader.u32(0).ok_or_else(header_truncated)?;
    let word1 = reader.u32(4).ok_or_else(header_truncated)?;
    let count = reader.u32(8).ok_or_else(header_truncated)?;
    let count = count as usize;
    if count > MAXIMUM_ATTITUDE_QUATERNIONS {
        return Err(error(
            ErrorCode::InvalidFormat,
            "DJI device-attitude quaternion count exceeds 200",
        ));
    }

    let mut imu_to_world = Vec::with_capacity(count);
    for index in 0..count as u64 {
        let offset = 12 + index * 16;
        let read = || -> Option<[f32; 4]> {
            Some([
                reader.f32(offset)?,
                reader.f32(offset + 4)?,
                reader.f32(offset + 8)?,
                reader.f32(offset + 12)?,
            ])
        };
        let Some([w, x, y, z]) = read() else {
            return Err(error(
                ErrorCode::OutOfBounds,
                "DJI device-attitude quaternion array is truncated",
            ));
        };
        if !w.is_finite() || !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(error(
                ErrorCode::InvalidFormat,
                "DJI device-attitude quaternion contains a non-finite value",
            ));
        }
        imu_to_world.push(Quaternion::new(
            f64::from(x),
            f64::from(y),
            f64::from(z),
            f64::from(w),
        ));
    }
    let trailing_scalar = reader.f32(0xC8C).ok_or_else(|| {
        error(
            ErrorCode::OutOfBounds,
            "DJI device-attitude trailing scalar is truncated",
        )
    })?;
    Ok(DeviceAttitude {
        word0,
        word1,
        imu_to_world,
        trailing_scalar,
    })
}

/// 解析 DJI 全景标定标签（0x100D）的内容：两条连续的 0x258 字节记录。
///
/// # Errors
///
/// 数据不足两条完整记录或字段被截断时返回 [`ErrorCode::OutOfBounds`]；系数
/// 个数超出上限时返回 [`ErrorCode::InvalidFormat`]。
pub fn parse_dual_lens_calibration(
    data: &[u8],
    byte_order: ByteOrder,
) -> Result<DualLensCalibration> {
    let Some(slave_data) = data
        .get(FACTORY_CALIBRATION_RECORD_SIZE..)
        .filter(|_| data.len() >= PANORAMA_CALIBRATION_BLOB_SIZE)
    else {
        return Err(error(
            ErrorCode::OutOfBounds,
            "DJI panorama-calibration tag needs two complete 0x258-byte records",
        ));
    };
    let master = calibration_record(data, byte_order)?;
    let slave = calibration_record(slave_data, byte_order)?;
    Ok(DualLensCalibration { master, slave })
}

/// 解析 TIFF/DNG 文件的完整字节，走 IFD 链读出 DJI 元数据。
///
/// # Errors
///
/// 输入过短时返回 [`ErrorCode::InvalidArgument`]；字节序标记错误或 IFD 结构
/// 不合理时返回 [`ErrorCode::InvalidFormat`]；不是 Classic TIFF 或受支持的
/// `BigTIFF` 时返回 [`ErrorCode::Unsupported`]；偏移越界时返回
/// [`ErrorCode::OutOfBounds`]；私有标签内容无法解析时返回对应解析函数的错误。
pub fn parse_metadata(data: &[u8]) -> Result<Metadata> {
    let order = match data {
        [b'I', b'I', _, _, _, _, _, _, ..] => ByteOrder::LittleEndian,
        [b'M', b'M', _, _, _, _, _, _, ..] => ByteOrder::BigEndian,
        [_, _, _, _, _, _, _, _, ..] => {
            return Err(error(
                ErrorCode::InvalidFormat,
                "TIFF byte-order marker is neither II nor MM",
            ));
        }
        _ => {
            return Err(error(
                ErrorCode::InvalidArgument,
                "input is too short to be a TIFF/DNG file",
            ));
        }
    };
    let reader = ScalarReader::new(data, order);
    let version = reader
        .u16(2)
        .ok_or_else(|| error(ErrorCode::OutOfBounds, "TIFF version field is truncated"))?;

    let mut bigtiff = false;
    let first_ifd = match version {
        42 => {
            let offset32 = reader.u32(4).ok_or_else(|| {
                error(
                    ErrorCode::OutOfBounds,
                    "TIFF first-IFD pointer is truncated",
                )
            })?;
            u64::from(offset32)
        }
        43 => {
            bigtiff = true;
            if data.len() < 16 {
                return Err(error(ErrorCode::OutOfBounds, "BigTIFF header is truncated"));
            }
            let truncated = || {
                error(
                    ErrorCode::OutOfBounds,
                    "BigTIFF header fields are truncated",
                )
            };
            let offset_size = reader.u16(4).ok_or_else(truncated)?;
            let reserved = reader.u16(6).ok_or_else(truncated)?;
            let first_ifd = reader.u64(8).ok_or_else(truncated)?;
            if offset_size != 8 || reserved != 0 {
                return Err(error(
                    ErrorCode::Unsupported,
                    "unsupported BigTIFF offset-size/reserved fields",
                ));
            }
            first_ifd
        }
        _ => {
            return Err(error(
                ErrorCode::Unsupported,
                "input is neither Classic TIFF nor BigTIFF",
            ));
        }
    };

    let mut output = Metadata {
        byte_order: order,
        is_bigtiff: bigtiff,
        ..Metadata::default()
    };
    if first_ifd == 0 {
        return Ok(output);
    }

    let mut walker = TiffWalker::new(data, order, bigtiff);
    walker.walk_ifd_chain(first_ifd, 0)?;
    let tags = walker.tags;

    if let Some(mut xmp) = tags.xmp {
        while xmp.last() == Some(&0) {
            xmp.pop();
        }
        output.xmp = parse_xmp(&xmp);
    }
    if let Some(calibration) = tags.calibration {
        output.calibration = Some(parse_dual_lens_calibration(&calibration, order)?);
    }
    if let Some(attitude) = tags.attitude {
        output.attitude = Some(parse_device_attitude(&attitude, order)?);
    }
    Ok(output)
}

/// 读取整个文件并调用 [`parse_metadata`]。
///
/// # Errors
///
/// 文件无法打开、大小无法确定或读取不完整时返回 [`ErrorCode::IoError`]；
/// 其余同 [`parse_metadata`]。
pub fn read_metadata(path: impl AsRef<Path>) -> Result<Metadata> {
    let path = path.as_ref();
    let Ok(mut file) = File::open(path) else {
        return Err(error(
            ErrorCode::IoError,
            &format!("cannot open DNG file: {}", path.display()),
        ));
    };
    let size = file
        .metadata()
        .ok()
        .and_then(|metadata| usize::try_from(metadata.len()).ok());
    let Some(size) = size else {
        return Err(error(
            ErrorCode::IoError,
            &format!("cannot determine DNG file size: {}", path.display()),
        ));
    };
    let mut bytes = vec![0_u8; size];
    if !bytes.is_empty() && file.read_exact(&mut bytes).is_err() {
        return Err(error(
            ErrorCode::IoError,
            &format!("cannot read complete DNG file: {}", path.display()),
        ));
    }
    parse_metadata(&bytes)
}

/// 由 [`Metadata`] 组装渲染侧使用的 [`InnateMetadata`]，未知字段取默认值。
///
/// # Errors
///
/// 文件里没有全景标定标签时返回 [`ErrorCode::InvalidFormat`]。
pub fn make_innate_metadata(metadata: &Metadata) -> Result<InnateMetadata> {
    let Some(calibration) = &metadata.calibration else {
        return Err(error(
            ErrorCode::InvalidFormat,
            "DNG has no DJI panorama-calibration tag 0x100D",
        ));
    };
    Ok(InnateMetadata {
        cameras: calibration.clone(),
        readout_time: metadata.xmp.readout_timer,
        imu_sampling_rate: metadata.xmp.imu_sampling_rate,
        itd_value: metadata.xmp.itd_value,
        sensor_width: metadata.xmp.sensor_width,
        sensor_height: metadata.xmp.sensor_height,
        ..InnateMetadata::default()
    })
}
