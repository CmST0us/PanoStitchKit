// SPDX-License-Identifier: LicenseRef-Proprietary

//! 链清单（`chain.txt`）的类型与解析。**到处都编**，不只在有 librknnrt 的平台。
//!
//! 它是纯文本处理，没有一行碰厂商的 API，而它是 [`crate::RknnTensorChain`] 唯一容易写错
//! 的部分（清单少一行的后果是少跑一段或少做一次排列，而那不会报错）。放在这里就能在
//! macOS 上有一条每次 CI 都走的路径——板子上跑的那一份与它是同一份代码。

use core::str::FromStr;

use pano_core::{Error, ErrorCode, Result, domain};

/// 一次"把轴 0 的若干整块重排"。`blocks` 是输出顺序上的 (起始行, 行数)。
///
/// **排列写成"块"而不是下标数组**：split+concat 产生的排列一定是若干整块的重排，写成
/// 块之后清单是可读的，而一个 576 项的下标数组不是。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RknnRowPermutation {
    /// 源张量名。
    pub source: String,
    /// 结果张量名。
    pub result: String,
    /// 轴 0 的行数。
    pub rows: usize,
    /// 每一行有多少个元素（后面所有轴的积）。
    pub stride: usize,
    /// 输出顺序上的 (起始行, 行数)。
    pub blocks: Vec<(usize, usize)>,
}

/// 一次在主机上算的"对应场注意力"。
///
/// **为什么它不留在 NPU 上。** 这一块是
/// `flow[i] = Σ_j softmax(<X_i, Y_j>·scale)[j]·value[j] − grid[i]`，而 `value` 与 `grid`
/// 是坐标常量：softmax 权重上的误差会被坐标的臂长（±47）放大成光流误差。板子实测——
/// 整块留在 fp16 上，`flow_1` 最大差 **0.4046 px**（RMS 0.0947）；同一份板子产出的输入
/// 交给主机按 double 算，最大差 **0.0144 px**（RMS 0.0019）。而那个光流正是用来采样相关
/// 体的，相关体沿采样方向变化很快，于是 0.4 px 被放大成值上几倍均值，再经六次递归精化
/// 累积——这就是整条链此前停在 0.986 的原因。见 behavior-baseline §4.6。
///
/// `left` / `right` 都是 `[1, channels, rows]`，结果是 `rows × components` 个元素。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RknnHostAttention {
    /// 左输入张量名。
    pub left: String,
    /// 右输入张量名。
    pub right: String,
    /// 结果张量名。
    pub result: String,
    /// 行数。
    pub rows: usize,
    /// 通道数。
    pub channels: usize,
    /// 分量数。
    pub components: usize,
    /// softmax 之前乘上的比例。
    pub scale: f32,
    /// value 常量的文件名（相对清单所在目录），`rows × components` 个 float32。
    pub value_file: String,
    /// grid 常量的文件名（相对清单所在目录），`rows × components` 个 float32。
    pub grid_file: String,
}

/// 一条链的清单（`chain.txt`），由模型转换时生成。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RknnChainManifest {
    /// 各段 .rknn 的文件名，按执行顺序。
    pub segments: Vec<String>,
    /// 段间的行排列。
    pub permutations: Vec<RknnRowPermutation>,
    /// 主机上算的注意力。
    pub attentions: Vec<RknnHostAttention>,
}

fn format_error(number: usize, message: &str) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InvalidFormat,
        format!("清单第 {number} 行{message}"),
    )
}

/// 按空白分开的字段。与 C++ 的 `istringstream >>` 同一种切法。
struct Fields<'a> {
    tokens: core::str::SplitAsciiWhitespace<'a>,
}

impl<'a> Fields<'a> {
    fn word(&mut self) -> Option<&'a str> {
        self.tokens.next()
    }

    fn string(&mut self) -> Option<String> {
        self.word().map(str::to_owned)
    }

    fn number<T: FromStr>(&mut self) -> Option<T> {
        self.word()?.parse().ok()
    }
}

fn parse_permute(fields: &mut Fields<'_>, number: usize) -> Result<RknnRowPermutation> {
    let header = (|| {
        Some((
            fields.string()?,
            fields.string()?,
            fields.number::<usize>()?,
            fields.number::<usize>()?,
        ))
    })();
    let Some((source, result, rows, stride)) = header else {
        return Err(format_error(
            number,
            "：permute 要有 源 结果 行数 每行元素数",
        ));
    };
    let mut rule = RknnRowPermutation {
        source,
        result,
        rows,
        stride,
        blocks: Vec::new(),
    };
    let mut covered = 0usize;
    // 与 C++ 的 `while (fields >> start >> count)` 一致：读不出一对完整的数就停。
    while let (Some(start), Some(count)) = (fields.number::<usize>(), fields.number::<usize>()) {
        if count == 0 || start.checked_add(count).is_none_or(|end| end > rows) {
            return Err(format_error(number, "：块越界"));
        }
        rule.blocks.push((start, count));
        covered = covered.saturating_add(count);
    }
    // **覆盖必须正好是全部行**：少一块的后果是结果里留着上一帧的行，而那不会报错。
    if rule.blocks.is_empty() || covered != rows {
        return Err(format_error(
            number,
            &format!("：块加起来必须正好是 {rows} 行"),
        ));
    }
    Ok(rule)
}

fn parse_attention(fields: &mut Fields<'_>, number: usize) -> Result<RknnHostAttention> {
    let parsed = (|| {
        Some(RknnHostAttention {
            left: fields.string()?,
            right: fields.string()?,
            result: fields.string()?,
            rows: fields.number()?,
            channels: fields.number()?,
            components: fields.number()?,
            scale: fields.number::<f64>()? as f32,
            value_file: fields.string()?,
            grid_file: fields.string()?,
        })
    })();
    let Some(rule) = parsed else {
        return Err(format_error(
            number,
            "：attention 要有 左 右 结果 行数 通道数 分量数 scale value 文件 grid 文件",
        ));
    };
    if rule.rows == 0 || rule.channels == 0 || rule.components == 0 {
        return Err(format_error(number, "：行数/通道数/分量数都必须非零"));
    }
    Ok(rule)
}

/// 解析 `chain.txt`。格式是面向行的：
///
/// ```text
/// segment <文件名>
/// permute <源> <结果> <行数> <每行元素数> <起始> <行数> [<起始> <行数> ...]
/// attention <左> <右> <结果> <行数> <通道数> <分量数> <scale> <value 文件> <grid 文件>
/// ```
///
/// 空行与 `#` 开头的行忽略。**不认的行是一次失败**，不是忽略——清单少一行的后果是少
/// 跑一段或少做一次排列，而那不会报错。
///
/// # Errors
///
/// 任何一行格式不对、块越界或覆盖不全、或一段都没有时返回
/// [`ErrorCode::InvalidFormat`]，信息里带行号。
pub fn parse_chain_manifest(text: &str) -> Result<RknnChainManifest> {
    let mut manifest = RknnChainManifest::default();
    for (index, line) in text.split('\n').enumerate() {
        let number = index + 1;
        let content = line.trim_start_matches([' ', '\t', '\r']);
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let mut fields = Fields {
            tokens: line.split_ascii_whitespace(),
        };
        match fields.word().unwrap_or_default() {
            "segment" => {
                let Some(file) = fields.string() else {
                    return Err(format_error(number, "：segment 后面要有文件名"));
                };
                manifest.segments.push(file);
            }
            "permute" => manifest
                .permutations
                .push(parse_permute(&mut fields, number)?),
            "attention" => manifest
                .attentions
                .push(parse_attention(&mut fields, number)?),
            _ => return Err(format_error(number, &format!("不认识：{line}"))),
        }
    }
    if manifest.segments.is_empty() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidFormat,
            "清单里一段都没有",
        ));
    }
    Ok(manifest)
}
