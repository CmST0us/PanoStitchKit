// SPDX-License-Identifier: LicenseRef-Proprietary

//! protobuf 线格式的只读解码。
//!
//! 这里**不**做 schema：它只把字节流切成 (字段号, 线类型, 值) 三元组，字段含义由
//! 调用方按自己的 schema 解释。
//!
//! 全程不信任输入。截断的 varint、越界的长度、超出范围的字段号都返回错误：这些字节
//! 来自媒体文件，可以是损坏的。不支持 group（线类型 3/4）：静默跳过会让后面的字段
//! 整体错位，所以显式拒绝。

use crate::error::{Error, ErrorCode, Result, domain};

/// 线类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireType {
    /// varint。
    Varint,
    /// 小端 64 位。
    Fixed64,
    /// 长度前缀。
    LengthDelimited,
    /// 小端 32 位。
    Fixed32,
}

/// 一个字段的值。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldValue<'a> {
    /// varint 的标量值。
    Varint(u64),
    /// 8 字节。
    Fixed64(&'a [u8; 8]),
    /// 任意长度字节。
    LengthDelimited(&'a [u8]),
    /// 4 字节。
    Fixed32(&'a [u8; 4]),
}

/// 一个字段，借用调用方提供的缓冲。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field<'a> {
    /// 字段号，范围 `1..=2^29-1`。
    pub number: u32,
    /// 字段值。
    pub value: FieldValue<'a>,
}

impl<'a> Field<'a> {
    /// 线类型。
    #[must_use]
    pub fn wire_type(&self) -> WireType {
        match self.value {
            FieldValue::Varint(_) => WireType::Varint,
            FieldValue::Fixed64(_) => WireType::Fixed64,
            FieldValue::LengthDelimited(_) => WireType::LengthDelimited,
            FieldValue::Fixed32(_) => WireType::Fixed32,
        }
    }

    /// varint 字段的标量值。
    #[must_use]
    pub fn scalar(&self) -> Option<u64> {
        match self.value {
            FieldValue::Varint(value) => Some(value),
            _ => None,
        }
    }

    /// 非 varint 字段的原始字节。
    #[must_use]
    pub fn bytes(&self) -> Option<&'a [u8]> {
        match self.value {
            FieldValue::Varint(_) => None,
            FieldValue::Fixed64(bytes) => Some(bytes),
            FieldValue::LengthDelimited(bytes) => Some(bytes),
            FieldValue::Fixed32(bytes) => Some(bytes),
        }
    }
}

fn malformed(message: &str) -> Error {
    Error::new(domain::CORE, ErrorCode::InvalidFormat, message)
}

/// 读一个 varint。最多 10 字节；第 10 字节只能携带最高 1 位。
fn read_varint(data: &[u8], offset: &mut usize) -> Option<u64> {
    let mut value = 0_u64;
    let mut shift = 0_u32;
    while shift < 70 {
        let byte = *data.get(*offset)?;
        *offset += 1;
        if shift == 63 && (byte & 0xfe) != 0 {
            return None;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
        shift += 7;
    }
    None
}

fn take<'a, const N: usize>(data: &'a [u8], offset: &mut usize) -> Option<&'a [u8; N]> {
    let end = offset.checked_add(N)?;
    let bytes = data.get(*offset..end)?.try_into().ok()?;
    *offset = end;
    Some(bytes)
}

/// 把一段字节切成字段。顺序保持原样：重复字段按出现次序排列。
///
/// # Errors
///
/// 截断、字段号非法时返回 [`ErrorCode::InvalidFormat`]；遇到 group 返回
/// [`ErrorCode::Unsupported`]。
pub fn decode_fields(data: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut output = Vec::new();
    let mut offset = 0_usize;
    while offset < data.len() {
        let key = read_varint(data, &mut offset).ok_or_else(|| malformed("protobuf 字段键无效"))?;
        let number = key >> 3;
        if number == 0 || number > 0x1fff_ffff {
            return Err(malformed("protobuf 字段键无效"));
        }
        let value = match key & 7 {
            0 => FieldValue::Varint(
                read_varint(data, &mut offset)
                    .ok_or_else(|| malformed("protobuf varint 被截断"))?,
            ),
            1 => FieldValue::Fixed64(
                take::<8>(data, &mut offset).ok_or_else(|| malformed("protobuf fixed64 被截断"))?,
            ),
            2 => {
                let truncated = || malformed("protobuf 变长字段被截断");
                let length = read_varint(data, &mut offset).ok_or_else(truncated)?;
                let length = usize::try_from(length).map_err(|_| truncated())?;
                let end = offset.checked_add(length).ok_or_else(truncated)?;
                let bytes = data.get(offset..end).ok_or_else(truncated)?;
                offset = end;
                FieldValue::LengthDelimited(bytes)
            }
            5 => FieldValue::Fixed32(
                take::<4>(data, &mut offset).ok_or_else(|| malformed("protobuf fixed32 被截断"))?,
            ),
            _ => {
                return Err(Error::new(
                    domain::CORE,
                    ErrorCode::Unsupported,
                    "不支持 protobuf group",
                ));
            }
        };
        output.push(Field {
            number: number as u32,
            value,
        });
    }
    Ok(output)
}

/// 第一个匹配的字段。给了 `wire_type` 就同时匹配线类型——同一个字段号在损坏的数据里
/// 可能带着别的线类型出现。
#[must_use]
pub fn first_field<'f, 'a>(
    fields: &'f [Field<'a>],
    number: u32,
    wire_type: Option<WireType>,
) -> Option<&'f Field<'a>> {
    fields.iter().find(|field| {
        field.number == number && wire_type.is_none_or(|expected| field.wire_type() == expected)
    })
}

/// 小端 `f32`。protobuf 的 fixed32 一律小端，与主机字节序无关。
#[must_use]
pub fn read_f32(bytes: &[u8; 4]) -> f32 {
    f32::from_le_bytes(*bytes)
}

/// 小端 `f64`。
#[must_use]
pub fn read_f64(bytes: &[u8; 8]) -> f64 {
    f64::from_le_bytes(*bytes)
}

/// packed 的 `f32` 数组。`field` 为 `None` 返回空向量——字段缺失是合法的。
///
/// # Errors
///
/// 线类型不对、长度不是 4 的倍数或含非有限值时返回 [`ErrorCode::InvalidFormat`]。
pub fn packed_f32(field: Option<&Field<'_>>) -> Result<Vec<f32>> {
    let Some(field) = field else {
        return Ok(Vec::new());
    };
    let FieldValue::LengthDelimited(bytes) = field.value else {
        return Err(malformed("protobuf packed float 数组长度无效"));
    };
    if bytes.len() % 4 != 0 {
        return Err(malformed("protobuf packed float 数组长度无效"));
    }
    bytes
        .chunks_exact(4)
        .map(|chunk| {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(malformed("protobuf packed float 数组含非有限值"))
            }
        })
        .collect()
}

fn fixed32_of(fields: &[Field<'_>], number: u32) -> Option<f32> {
    match first_field(fields, number, Some(WireType::Fixed32))?.value {
        FieldValue::Fixed32(bytes) => Some(read_f32(bytes)),
        _ => None,
    }
}

/// proto3 的隐式 presence：标量字段的默认零值不会被序列化。
///
/// 调用方已经通过外层 message 确认这个字段该存在时，找不到必须按生成代码的 getter
/// 语义读成 0，而不是判成"缺项"。
///
/// # Errors
///
/// 字段存在但不是有限值时返回 [`ErrorCode::InvalidFormat`]。
pub fn proto3_f32(fields: &[Field<'_>], number: u32) -> Result<f32> {
    match fixed32_of(fields, number) {
        None => Ok(0.0),
        Some(value) if value.is_finite() => Ok(value),
        Some(_) => Err(malformed("protobuf float 是非有限值")),
    }
}

/// 显式 presence 的读法：字段必须存在，且必须是有限值。
#[must_use]
pub fn present_f32(fields: &[Field<'_>], number: u32) -> Option<f32> {
    fixed32_of(fields, number).filter(|value| value.is_finite())
}
