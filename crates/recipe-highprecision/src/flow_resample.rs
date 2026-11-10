// SPDX-License-Identifier: LicenseRef-Proprietary

//! `HighPrecision` `NNFlow.mlmodelc` 的 8 处大尺寸相关性 `resample` 节点改写。
//!
//! 将 `NNFlow` 的 `program(1.0)` MIL 中形如
//! `tensor<fp16, [1152, 1, 9, 9]> <out> = resample(..., coordinates = <coords>, ..., x = <img)...)`
//! 的 8 处大尺寸 `resample` 替换为显式的双线性坐标与 `gather` 算子块（模板位于
//! `data/recipe-highprecision/shaders/flow_resample.mil`）。

use pano_core::{Error, ErrorCode, Result, domain};

const REPLACEMENT: &str =
    include_str!("../../../data/recipe-highprecision/shaders/flow_resample.mil");

fn extract_between<'a>(line: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    let start = line.find(prefix)? + prefix.len();
    let rest = &line[start..];
    let end = rest.find(suffix)?;
    let token = &rest[..end];
    if !token.is_empty()
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        Some(token)
    } else {
        None
    }
}

/// 改写 `NNFlow.mlmodelc` 解密后的资源：若为 `program(1.0)` MIL 文本，则将 8 处大尺寸
/// `resample` 替换为显式 `gather` 双线性插值；非 MIL 资源原样返回。
///
/// # Errors
///
/// 当 MIL 文本不含 `func main<ios17>`、已含 `PSK_PREFIX_`、相关性 `resample` 形状不符或数量
/// 不等于 8 时返回 [`ErrorCode::InvalidFormat`]。
pub fn rewrite_large_flow_resamples(decoded: Vec<u8>) -> Result<Vec<u8>> {
    if !decoded.starts_with(b"program(1.0)") {
        return Ok(decoded);
    }
    let Ok(view) = core::str::from_utf8(&decoded) else {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "Unexpected NNFlow MIL encoding",
        ));
    };
    if !view.contains("func main<ios17>") || view.contains("PSK_PREFIX_") {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "Unexpected NNFlow MIL opset",
        ));
    }

    let mut rewritten = String::with_capacity(view.len() + REPLACEMENT.len() * 8);
    let mut count = 0usize;
    for raw_line in view.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.contains(" = resample(") && line.contains("tensor<fp16, [1152, 1, 9, 9]>") {
            let Some(out_name) = extract_between(line, "]> ", " = resample") else {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidFormat,
                    "Unexpected correlation resample shape",
                ));
            };
            let Some(coord_name) = extract_between(line, "coordinates = ", ",") else {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidFormat,
                    "Unexpected correlation resample shape",
                ));
            };
            let Some(image_name) = extract_between(line, ", x = ", ")") else {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidFormat,
                    "Unexpected correlation resample shape",
                ));
            };
            let needle = format!("tensor<fp16, [1152, 1, 12, 96]> {image_name} =");
            if !view.contains(&needle) {
                return Err(Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InvalidFormat,
                    "Unexpected correlation resample shape",
                ));
            }
            let block = REPLACEMENT
                .replace("PSK_PREFIX_", &format!("psk_gather_{count}_"))
                .replace("PSK_IMAGE", image_name)
                .replace("PSK_COORDINATES", coord_name)
                .replace("PSK_OUTPUT", out_name);
            rewritten.push_str(&block);
            rewritten.push('\n');
            count += 1;
        } else {
            rewritten.push_str(line);
            rewritten.push('\n');
        }
    }
    // `split('\n')` 会在末尾原本就有 '\n' 时多出一个空尾段；与 C++ `std::getline` 对齐：
    if view.ends_with('\n') && rewritten.ends_with("\n\n") {
        rewritten.pop();
    }
    if count != 8 {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "Expected eight large NNFlow resamples",
        ));
    }
    Ok(rewritten.into_bytes())
}
