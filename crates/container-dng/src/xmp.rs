// SPDX-License-Identifier: LicenseRef-Proprietary

//! 从 XMP 文本里按键名取出 DJI 的几个数值字段。
//!
//! 不做 XML 解析：DJI 既会把值写成属性（`key="value"`），也会写成元素
//! （`<key>value</key>`），这里只按键名定位后取紧随其后的值。输入按字节处理，
//! 不要求是合法 UTF-8；数值转换复刻 C 的 `strtoull` / `strtoll`（十进制）语义。

use crate::XmpMetadata;

/// C 语言 `isspace` 在 "C" locale 下的判定。
fn is_c_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

fn trim(value: &[u8]) -> &[u8] {
    let Some(first) = value.iter().position(|&byte| !is_c_space(byte)) else {
        return &[];
    };
    let last = value
        .iter()
        .rposition(|&byte| !is_c_space(byte))
        .map_or(first, |index| index + 1);
    value.get(first..last).unwrap_or_default()
}

/// 在 `haystack[from..]` 中查找 `needle`，返回绝对位置。
fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() {
        return (from <= haystack.len()).then_some(from);
    }
    haystack
        .get(from..)?
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|position| position + from)
}

/// 从 `from` 起查找第一个满足 `predicate` 的字节，返回绝对位置。
fn find_byte(haystack: &[u8], from: usize, predicate: impl Fn(u8) -> bool) -> Option<usize> {
    haystack
        .get(from..)?
        .iter()
        .position(|&byte| predicate(byte))
        .map(|position| position + from)
}

fn skip_spaces(xmp: &[u8], mut cursor: usize) -> usize {
    while xmp.get(cursor).copied().is_some_and(is_c_space) {
        cursor += 1;
    }
    cursor
}

fn xmp_value<'a>(xmp: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let mut search_from = 0_usize;
    loop {
        let position = find(xmp, key, search_from)?;
        let mut cursor = skip_spaces(xmp, position + key.len());
        match xmp.get(cursor) {
            Some(b'=') => {
                cursor = skip_spaces(xmp, cursor + 1);
                let &quote = xmp.get(cursor)?;
                if quote == b'\'' || quote == b'"' {
                    cursor += 1;
                    if let Some(end) = find_byte(xmp, cursor, |byte| byte == quote) {
                        return Some(trim(xmp.get(cursor..end)?));
                    }
                } else {
                    let end = find_byte(xmp, cursor, |byte| {
                        matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b'>')
                    })
                    .unwrap_or(xmp.len());
                    return Some(trim(xmp.get(cursor..end)?));
                }
            }
            Some(b'>') => {
                cursor += 1;
                if let Some(end) = find_byte(xmp, cursor, |byte| byte == b'<') {
                    return Some(trim(xmp.get(cursor..end)?));
                }
            }
            _ => {}
        }
        search_from = position + key.len();
    }
}

/// 复刻 `strtoull` / `strtoll` 的前半段：跳过前导空白、读可选符号与十进制数字。
///
/// 返回 (是否为负, 数值的绝对值, 剩余字节)；没有数字时返回 `None`，数值超出
/// `u64` 时返回 `Some((negative, None, rest))` 表示 `ERANGE`。
fn parse_digits(text: &[u8]) -> Option<(bool, Option<u64>, &[u8])> {
    // C 字符串在第一个 NUL 处结束。
    let text = text
        .iter()
        .position(|&byte| byte == 0)
        .and_then(|end| text.get(..end))
        .unwrap_or(text);
    let start = skip_spaces(text, 0);
    let mut rest = text.get(start..)?;
    let mut negative = false;
    if let Some((&sign, tail)) = rest.split_first() {
        if sign == b'+' || sign == b'-' {
            negative = sign == b'-';
            rest = tail;
        }
    }
    let digits = rest.iter().take_while(|byte| byte.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let (number, rest) = rest.split_at_checked(digits)?;
    let magnitude = number.iter().try_fold(0_u64, |value, &digit| {
        value
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(digit - b'0')))
    });
    Some((negative, magnitude, rest))
}

fn only_trailing_spaces(rest: &[u8]) -> bool {
    rest.iter().all(|&byte| is_c_space(byte))
}

fn parse_unsigned(text: Option<&[u8]>) -> Option<u64> {
    let text = text?;
    if text.first().is_none_or(|&first| first == b'-') {
        return None;
    }
    let (negative, magnitude, rest) = parse_digits(text)?;
    let magnitude = magnitude?;
    if !only_trailing_spaces(rest) {
        return None;
    }
    // strtoull 对带负号的输入返回取反后的无符号值。
    Some(if negative {
        magnitude.wrapping_neg()
    } else {
        magnitude
    })
}

fn parse_signed(text: Option<&[u8]>) -> Option<i64> {
    let text = text?;
    if text.is_empty() {
        return None;
    }
    let (negative, magnitude, rest) = parse_digits(text)?;
    let magnitude = magnitude?;
    let value = if negative {
        0_i64.checked_sub_unsigned(magnitude)?
    } else {
        i64::try_from(magnitude).ok()?
    };
    if !only_trailing_spaces(rest) {
        return None;
    }
    Some(value)
}

fn narrow_u32(value: Option<u64>) -> Option<u32> {
    value.and_then(|value| u32::try_from(value).ok())
}

/// 从 XMP 文本中读出 DJI 字段。缺失或无法解析的字段为 `None`。
#[must_use]
pub fn parse_xmp(xmp: &[u8]) -> XmpMetadata {
    let value = |key: &str| xmp_value(xmp, key.as_bytes());
    XmpMetadata {
        readout_timer: parse_unsigned(value("drone-dji:ReadoutTimer")),
        sensor_direction: parse_signed(value("drone-dji:SensorDirection")),
        imu_sampling_rate: narrow_u32(parse_unsigned(value("drone-dji:ImuSamplingRate"))),
        itd_value: parse_signed(value("drone-dji:ITDValue")),
        sensor_width: narrow_u32(parse_unsigned(value("drone-dji:SensorWidth"))),
        sensor_height: narrow_u32(parse_unsigned(value("drone-dji:SensorHeight"))),
        eposure_ei_mode: narrow_u32(parse_unsigned(value("drone-dji:EposureEIMode"))),
    }
}
