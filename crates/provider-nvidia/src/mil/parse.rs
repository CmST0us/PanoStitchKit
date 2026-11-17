// SPDX-License-Identifier: LicenseRef-Proprietary

//! MIL 文本程序的解析。
//!
//! 语法是 Core ML 编译器输出的固定形态：
//!
//! ```text
//! tensor<fp16, [1, 3, 96, 768]> y = conv(x = a, weight = w, ...)[name = tensor<string, []>("op")];
//! ```
//!
//! 常量在 `const()` 的 `val` 里：标量 / 列表内联，大张量走
//! `BLOBFILE(path, offset)`。blob 文件是一串 chunk：64 字节头
//! （magic `0xDEADBEEF`、u32 版本 1/2、u64 字节数、u64 数据绝对偏移）+ 数据。
//! `offset` 指向 **chunk 头**。
//!
//! 解析器只做语法与形状层面的校验；算子语义由执行器负责。不认识的算子在这里
//! **保留**（执行器遇到才报错），这样解析器可以先于执行器覆盖新模型。

use std::collections::BTreeMap;

use pano_core::half::decode_binary16;
use pano_core::{Error, ErrorCode, Result, domain};

fn invalid(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidFormat, message)
}

/// MIL 的元素类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MilDType {
    /// IEEE binary16。
    Fp16,
    /// IEEE binary32。
    Fp32,
    /// 32 位有符号整数。
    Int32,
    /// 64 位有符号整数。
    Int64,
    /// 8 位无符号整数。
    Uint8,
    /// 16 位无符号整数。
    Uint16,
    /// 32 位无符号整数。
    Uint32,
    /// 64 位无符号整数。
    Uint64,
    /// 布尔（存储为 u8）。
    Bool,
    /// 字符串（只出现在属性里）。
    String,
}

impl MilDType {
    fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "fp16" => Self::Fp16,
            "fp32" => Self::Fp32,
            "int32" => Self::Int32,
            "int64" => Self::Int64,
            "uint8" => Self::Uint8,
            "uint16" => Self::Uint16,
            "uint32" => Self::Uint32,
            "uint64" => Self::Uint64,
            "bool" => Self::Bool,
            "string" => Self::String,
            other => return Err(invalid(format!("不认识的 MIL 类型：{other}"))),
        })
    }

    /// 每元素字节数。字符串没有存储宽度，返回 0。
    #[must_use]
    pub fn bytes(self) -> usize {
        match self {
            Self::Fp16 | Self::Uint16 => 2,
            Self::Fp32 | Self::Int32 | Self::Uint32 => 4,
            Self::Int64 | Self::Uint64 => 8,
            Self::Uint8 | Self::Bool => 1,
            Self::String => 0,
        }
    }
}

/// 常量数据：按声明类型解码后的宿主表示。
#[derive(Clone, Debug)]
pub enum MilData {
    /// 浮点（fp16 已精确展宽到 f32；执行器按目标类型再打包）。
    Float(Vec<f32>),
    /// 有符号整数。
    Int(Vec<i64>),
    /// 无符号整数。
    Uint(Vec<u64>),
    /// 布尔。
    Bool(Vec<bool>),
    /// 字符串。
    Str(String),
}

impl MilData {
    /// 元素数。
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Uint(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(_) => 1,
        }
    }

    /// 是否为空。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 取一个 f32（整型/布尔按数值转换）。
    ///
    /// # Errors
    ///
    /// 下标越界或数据是字符串时返回错误。
    pub fn f32_at(&self, index: usize) -> Result<f32> {
        Ok(match self {
            Self::Float(v) => *v.get(index).ok_or_else(|| invalid("常量下标越界"))?,
            Self::Int(v) => *v.get(index).ok_or_else(|| invalid("常量下标越界"))? as f32,
            Self::Uint(v) => *v.get(index).ok_or_else(|| invalid("常量下标越界"))? as f32,
            Self::Bool(v) => {
                if *v.get(index).ok_or_else(|| invalid("常量下标越界"))? {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Str(_) => return Err(invalid("字符串常量不能当数值")),
        })
    }

    /// 取一个 i64。
    ///
    /// # Errors
    ///
    /// 下标越界或类型不符时返回错误。
    pub fn i64_at(&self, index: usize) -> Result<i64> {
        Ok(match self {
            Self::Int(v) => *v.get(index).ok_or_else(|| invalid("常量下标越界"))?,
            Self::Uint(v) => *v.get(index).ok_or_else(|| invalid("常量下标越界"))? as i64,
            Self::Float(v) => *v.get(index).ok_or_else(|| invalid("常量下标越界"))? as i64,
            Self::Bool(v) => i64::from(*v.get(index).ok_or_else(|| invalid("常量下标越界"))?),
            Self::Str(_) => return Err(invalid("字符串常量不能当整数")),
        })
    }

    /// 全部元素按 i64 读出（形状/轴参数用）。
    ///
    /// # Errors
    ///
    /// 类型不符时返回错误。
    pub fn as_i64s(&self) -> Result<Vec<i64>> {
        (0..self.len()).map(|i| self.i64_at(i)).collect()
    }

    /// 字符串值。
    ///
    /// # Errors
    ///
    /// 不是字符串时返回错误。
    pub fn as_str(&self) -> Result<&str> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err(invalid("常量不是字符串")),
        }
    }
}

/// 一个 SSA 值：名字、类型、形状；常量的数据在 [`MilOp::Const`] 里。
#[derive(Clone, Debug)]
pub struct MilValue {
    /// SSA 名字。
    pub name: String,
    /// 元素类型。
    pub dtype: MilDType,
    /// 逐维形状。
    pub shape: Vec<usize>,
}

impl MilValue {
    /// 元素总数。
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// 算子属性：常量数据或 SSA 引用（列表）。
#[derive(Clone, Debug)]
pub enum MilAttr {
    /// 内联常量。
    Data(MilData),
    /// 一个 SSA 引用。
    Ref(String),
    /// SSA 引用列表（`values = (a, b, ...)`）。
    Refs(Vec<String>),
}

/// 一条算子。
#[derive(Clone, Debug)]
pub struct MilOp {
    /// 算子名（MIL dialect 名，如 `conv` / `resample`）。
    pub kind: String,
    /// 输出值（`split` 有多个）。
    pub outputs: Vec<MilValue>,
    /// 属性表（含 `x` / `y` 等输入引用）。
    pub attrs: BTreeMap<String, MilAttr>,
}

impl MilOp {
    /// 取引用属性。
    ///
    /// # Errors
    ///
    /// 属性缺失或不是引用时返回错误。
    pub fn reference(&self, key: &str) -> Result<&str> {
        match self.attrs.get(key) {
            Some(MilAttr::Ref(name)) => Ok(name),
            _ => Err(invalid(format!("{} 缺少引用属性 {key}", self.kind))),
        }
    }

    /// 取引用列表属性（单引用也接受）。
    ///
    /// # Errors
    ///
    /// 属性缺失时返回错误。
    pub fn references(&self, key: &str) -> Result<Vec<String>> {
        match self.attrs.get(key) {
            Some(MilAttr::Refs(names)) => Ok(names.clone()),
            Some(MilAttr::Ref(name)) => Ok(vec![name.clone()]),
            _ => Err(invalid(format!("{} 缺少列表属性 {key}", self.kind))),
        }
    }

    /// 取常量属性（内联的）。
    #[must_use]
    pub fn data(&self, key: &str) -> Option<&MilData> {
        match self.attrs.get(key) {
            Some(MilAttr::Data(data)) => Some(data),
            _ => None,
        }
    }
}

/// 解析后的完整图。
#[derive(Clone, Debug)]
pub struct MilGraph {
    /// 函数输入（顺序即调用方喂入顺序）。
    pub inputs: Vec<MilValue>,
    /// 函数输出名（顺序即返回顺序）。
    pub outputs: Vec<String>,
    /// 算子序列（SSA 拓扑序）。
    pub ops: Vec<MilOp>,
    /// 全部值（含常量与中间值），按名字。
    pub values: BTreeMap<String, MilValue>,
    /// 常量数据，按 SSA 名字。
    pub constants: BTreeMap<String, MilData>,
}

/// blob 文件索引：offset → 数据切片。
struct Blob<'a> {
    chunks: BTreeMap<u64, &'a [u8]>,
}

impl<'a> Blob<'a> {
    fn index(data: &'a [u8]) -> Result<Self> {
        let mut chunks = BTreeMap::new();
        let mut at = 0_usize;
        while at + 24 <= data.len() {
            if data[at..at + 4] != [0xEF, 0xBE, 0xAD, 0xDE] {
                at += 1;
                continue;
            }
            let version =
                u32::from_le_bytes([data[at + 4], data[at + 5], data[at + 6], data[at + 7]]);
            let size = u64::from_le_bytes(
                data[at + 8..at + 16]
                    .try_into()
                    .map_err(|_| invalid("blob 头损坏"))?,
            );
            let offset = u64::from_le_bytes(
                data[at + 16..at + 24]
                    .try_into()
                    .map_err(|_| invalid("blob 头损坏"))?,
            );
            if (version == 1 || version == 2)
                && let Ok(start) = usize::try_from(offset)
                && let Ok(len) = usize::try_from(size)
                && start.checked_add(len).is_some_and(|end| end <= data.len())
            {
                chunks.insert(at as u64, &data[start..start + len]);
                at = start.saturating_add(len).max(at + 64);
            } else {
                at += 1;
            }
        }
        Ok(Self { chunks })
    }

    fn get(&self, offset: u64) -> Result<&'a [u8]> {
        self.chunks
            .get(&offset)
            .copied()
            .ok_or_else(|| invalid(format!("blob 里没有 offset {offset} 的 chunk")))
    }
}

/// 顶层逗号切分（括号 / 尖括号 / 引号嵌套感知）。
fn split_top(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0_i32;
    let mut quoted = false;
    let mut start = 0_usize;
    for (index, ch) in text.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            '(' | '[' | '{' | '<' if !quoted => depth += 1,
            ')' | ']' | '}' | '>' if !quoted => depth -= 1,
            ',' if !quoted && depth == 0 => {
                out.push(text[start..index].trim());
                start = index + 1;
            }
            _ => {}
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// 解析 `tensor<dtype, [dims]>` 前缀，返回 (dtype, shape, 剩余)。
fn tensor_prefix(text: &str) -> Result<(MilDType, Vec<usize>, &str)> {
    let text = text.trim_start();
    let Some(rest) = text.strip_prefix("tensor<") else {
        return Err(invalid(format!(
            "不是 tensor 前缀：{}",
            &text[..text.len().min(60)]
        )));
    };
    let Some(comma) = rest.find(',') else {
        return Err(invalid("tensor 前缀缺逗号"));
    };
    let dtype = MilDType::from_name(rest[..comma].trim())?;
    let rest = &rest[comma + 1..];
    let Some(open) = rest.find('[') else {
        return Err(invalid("tensor 前缀缺形状"));
    };
    let Some(close) = rest.find(']') else {
        return Err(invalid("tensor 形状未闭合"));
    };
    let mut shape = Vec::new();
    for dim in rest[open + 1..close].split(',') {
        let dim = dim.trim();
        if dim.is_empty() {
            continue;
        }
        shape.push(
            dim.parse::<usize>()
                .map_err(|_| invalid(format!("形状维不是整数：{dim}")))?,
        );
    }
    let rest = rest[close + 1..].trim_start();
    let Some(rest) = rest.strip_prefix('>') else {
        return Err(invalid("tensor 前缀未闭合"));
    };
    Ok((dtype, shape, rest))
}

/// 解析一个声明 `tensor<...> name`。
fn value_decl(text: &str) -> Result<MilValue> {
    let (dtype, shape, rest) = tensor_prefix(text)?;
    let name = rest.trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(invalid(format!("非法 SSA 名字：{name}")));
    }
    Ok(MilValue {
        name: name.to_owned(),
        dtype,
        shape,
    })
}

/// 解析十六进制浮点（`0x1.99999ap-4`，可带负号）。
fn hex_float(text: &str) -> Result<f32> {
    let (neg, core) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let core = core
        .strip_prefix("0x")
        .ok_or_else(|| invalid(format!("不是十六进制浮点：{text}")))?;
    let (mantissa, exponent) = core
        .split_once(['p', 'P'])
        .ok_or_else(|| invalid(format!("十六进制浮点缺指数：{text}")))?;
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut value = u64::from_str_radix(int_part, 16)
        .map_err(|_| invalid(format!("十六进制整数部分非法：{int_part}")))?
        as f64;
    let mut scale = 1.0_f64 / 16.0;
    for ch in frac_part.chars() {
        let digit = ch
            .to_digit(16)
            .ok_or_else(|| invalid(format!("十六进制小数非法：{frac_part}")))?;
        value += f64::from(digit) * scale;
        scale /= 16.0;
    }
    let exponent: i32 = exponent
        .parse()
        .map_err(|_| invalid(format!("指数非法：{exponent}")))?;
    value *= (2.0_f64).powi(exponent);
    Ok((if neg { -value } else { value }) as f32)
}

fn parse_number(text: &str, dtype: MilDType) -> Result<f64> {
    let text = text.trim();
    if text.starts_with("0x") || text.starts_with("-0x") {
        return Ok(f64::from(hex_float(text)?));
    }
    if matches!(dtype, MilDType::Fp16 | MilDType::Fp32) {
        text.parse::<f64>()
            .map_err(|_| invalid(format!("浮点字面量非法：{text}")))
    } else {
        text.parse::<i64>()
            .map(|v| v as f64)
            .map_err(|_| invalid(format!("整数字面量非法：{text}")))
    }
}

/// 解析 `tensor<...>(body)` 字面量。
fn tensor_literal(text: &str, blob: &Blob<'_>) -> Result<(MilDType, Vec<usize>, MilData)> {
    let (dtype, shape, rest) = tensor_prefix(text)?;
    let rest = rest.trim();
    let Some(body) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')')) else {
        return Err(invalid("tensor 字面量缺括号"));
    };
    let numel: usize = shape.iter().product();
    if dtype == MilDType::String {
        let body = body.trim();
        let Some(inner) = body.strip_prefix('"').and_then(|r| r.strip_suffix('"')) else {
            return Err(invalid("字符串字面量缺引号"));
        };
        return Ok((dtype, shape, MilData::Str(inner.to_owned())));
    }
    if let Some(at) = body.find("BLOBFILE(") {
        let tail = &body[at..];
        let marker = "offset = tensor<uint64, []>(";
        let start = tail
            .find(marker)
            .ok_or_else(|| invalid("BLOBFILE 缺 offset"))?
            + marker.len();
        let end = tail[start..]
            .find(')')
            .ok_or_else(|| invalid("BLOBFILE offset 未闭合"))?
            + start;
        let offset: u64 = tail[start..end]
            .trim()
            .parse()
            .map_err(|_| invalid("BLOBFILE offset 非法"))?;
        let bytes = blob.get(offset)?;
        let data = decode_blob(bytes, dtype, numel)?;
        return Ok((dtype, shape, data));
    }
    // 内联列表或标量
    let body = body.trim();
    let items: Vec<&str> =
        if let Some(list) = body.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            list.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect()
        } else {
            vec![body]
        };
    if items.len() != numel {
        return Err(invalid(format!(
            "内联常量元素数 {} 与形状积 {numel} 不符",
            items.len()
        )));
    }
    let data = match dtype {
        MilDType::Fp16 | MilDType::Fp32 => MilData::Float(
            items
                .iter()
                .map(|s| parse_number(s, dtype).map(|v| v as f32))
                .collect::<Result<_>>()?,
        ),
        MilDType::Bool => MilData::Bool(
            items
                .iter()
                .map(|s| match *s {
                    "true" => Ok(true),
                    "false" => Ok(false),
                    other => Err(invalid(format!("布尔字面量非法：{other}"))),
                })
                .collect::<Result<_>>()?,
        ),
        MilDType::Int32 | MilDType::Int64 => MilData::Int(
            items
                .iter()
                .map(|s| parse_number(s, dtype).map(|v| v as i64))
                .collect::<Result<_>>()?,
        ),
        _ => MilData::Uint(
            items
                .iter()
                .map(|s| parse_number(s, dtype).map(|v| v as u64))
                .collect::<Result<_>>()?,
        ),
    };
    Ok((dtype, shape, data))
}

/// 按类型解码 blob 字节。fp16 精确展宽到 f32。
fn decode_blob(bytes: &[u8], dtype: MilDType, numel: usize) -> Result<MilData> {
    let width = dtype.bytes();
    if width == 0 || bytes.len() != numel * width {
        return Err(invalid(format!(
            "blob 字节数 {} 与 {dtype:?}×{numel} 不符",
            bytes.len()
        )));
    }
    Ok(match dtype {
        MilDType::Fp16 => MilData::Float(
            bytes
                .chunks_exact(2)
                .map(|c| decode_binary16(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        ),
        MilDType::Fp32 => MilData::Float(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        MilDType::Int32 => MilData::Int(
            bytes
                .chunks_exact(4)
                .map(|c| i64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
        ),
        MilDType::Int64 => MilData::Int(
            bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap_or_default()))
                .collect(),
        ),
        MilDType::Uint8 | MilDType::Bool => {
            MilData::Uint(bytes.iter().map(|b| u64::from(*b)).collect())
        }
        MilDType::Uint16 => MilData::Uint(
            bytes
                .chunks_exact(2)
                .map(|c| u64::from(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        ),
        MilDType::Uint32 => MilData::Uint(
            bytes
                .chunks_exact(4)
                .map(|c| u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
        ),
        MilDType::Uint64 => MilData::Uint(
            bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()))
                .collect(),
        ),
        MilDType::String => return Err(invalid("字符串不能进 blob")),
    })
}

/// 解析一份 MIL 文本与它的权重 blob。
///
/// # Errors
///
/// 文本不符合 MIL 编译输出形态、blob 缺 chunk、常量形状与声明不符时返回
/// [`ErrorCode::InvalidFormat`]。
pub fn parse_mil(text: &str, weight_blob: &[u8]) -> Result<MilGraph> {
    let blob = Blob::index(weight_blob)?;
    // 函数签名
    let func_at = text
        .find("func main<")
        .ok_or_else(|| invalid("MIL 里没有 func main"))?;
    let open = text[func_at..]
        .find('(')
        .map(|i| func_at + i)
        .ok_or_else(|| invalid("func main 缺参数表"))?;
    // 参数表的闭合括号：深度感知
    let mut depth = 0_i32;
    let mut close = None;
    for (i, ch) in text[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close.ok_or_else(|| invalid("func main 参数表未闭合"))?;
    let mut inputs = Vec::new();
    for arg in split_top(&text[open + 1..close]) {
        inputs.push(value_decl(arg)?);
    }
    // 返回表：`} -> (a, b);`
    let ret_at = text.rfind("-> (").ok_or_else(|| invalid("MIL 缺返回表"))?;
    let ret_open = ret_at + 4;
    let ret_close = text[ret_open..]
        .find(')')
        .map(|i| ret_open + i)
        .ok_or_else(|| invalid("返回表未闭合"))?;
    let outputs: Vec<String> = text[ret_open..ret_close]
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    // 函数体：签名后的 `{` 到返回表前的 `}`
    let body_start = text[close..]
        .find('{')
        .map(|i| close + i + 1)
        .ok_or_else(|| invalid("func main 缺函数体"))?;
    let body_end = text[..ret_at]
        .rfind('}')
        .ok_or_else(|| invalid("函数体未闭合"))?;
    let body = &text[body_start..body_end];

    let mut values: BTreeMap<String, MilValue> = BTreeMap::new();
    let mut constants: BTreeMap<String, MilData> = BTreeMap::new();
    for input in &inputs {
        values.insert(input.name.clone(), input.clone());
    }
    let mut ops = Vec::new();
    for raw_stmt in body.split("];") {
        let trimmed = raw_stmt.trim();
        if trimmed.is_empty() {
            continue;
        }
        // split 吃掉了结尾的 `]`（分隔符是 `];`），补回来。
        let stmt = format!("{trimmed}]");
        let stmt = stmt.as_str();
        // lhs = kind(args)[bracket]。赋值号是**第一个顶层 `=`**（属性里还有
        // `name = ...`，不能拿第一个 ` = ` 当赋值）。
        let mut depth = 0_i32;
        let mut angle = 0_i32;
        let mut quoted = false;
        let mut eq_at = None;
        for (i, ch) in stmt.char_indices() {
            match ch {
                '"' => quoted = !quoted,
                '(' | '[' | '{' if !quoted => depth += 1,
                ')' | ']' | '}' if !quoted => depth -= 1,
                // 尖括号只数 tensor<...> 的前缀；`fp16, [..]>` 里的形状括号
                // 不影响顶层判据。`->` 的 `>` 不配对，跳过。
                '<' if !quoted => angle += 1,
                '>' if !quoted
                    && angle > 0
                    && stmt.as_bytes().get(i.wrapping_sub(1)) != Some(&b'-') =>
                {
                    angle -= 1
                }
                '=' if !quoted && depth == 0 && angle == 0 => {
                    eq_at = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let Some(eq) = eq_at else {
            return Err(invalid(format!(
                "语句缺赋值：{}",
                &stmt[..stmt.len().min(80)]
            )));
        };
        let lhs = stmt[..eq].trim();
        let rest = stmt[eq + 1..].trim_start();
        let Some(paren) = rest.find('(') else {
            return Err(invalid("算子缺参数表"));
        };
        let kind = rest[..paren].trim().to_owned();
        // 参数表闭合：深度感知（BLOBFILE 里有嵌套括号）
        let mut depth = 0_i32;
        let mut quoted = false;
        let mut args_close = None;
        for (i, ch) in rest[paren..].char_indices() {
            match ch {
                '"' => quoted = !quoted,
                '(' if !quoted => depth += 1,
                ')' if !quoted => {
                    depth -= 1;
                    if depth == 0 {
                        args_close = Some(paren + i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let args_close = args_close.ok_or_else(|| invalid("算子参数表未闭合"))?;
        let argstr = &rest[paren + 1..args_close];
        let bracket = rest[args_close + 1..].trim();
        let bracket = bracket
            .strip_prefix('[')
            .and_then(|r| r.strip_suffix(']'))
            .unwrap_or(bracket);

        let mut op_outputs = Vec::new();
        for decl in split_top(lhs) {
            let value = value_decl(decl)?;
            values.insert(value.name.clone(), value.clone());
            op_outputs.push(value);
        }
        let mut attrs: BTreeMap<String, MilAttr> = BTreeMap::new();
        let mut combined = String::with_capacity(argstr.len() + bracket.len() + 1);
        combined.push_str(argstr);
        if !argstr.trim().is_empty() && !bracket.trim().is_empty() {
            combined.push(',');
        }
        combined.push_str(bracket);
        for attr in split_top(&combined) {
            if attr.is_empty() {
                continue;
            }
            let Some(eq) = attr.find('=') else {
                return Err(invalid(format!("属性缺等号：{attr}")));
            };
            let key = attr[..eq].trim().to_owned();
            let raw = attr[eq + 1..].trim();
            if key == "name" {
                continue;
            }
            if raw.starts_with("tensor<") {
                let (dtype, shape, data) = tensor_literal(raw, &blob)?;
                if key == "val" && kind == "const" {
                    let out = &op_outputs[0];
                    if out.dtype != dtype || out.shape != shape {
                        return Err(invalid(format!("const {} 的声明与字面量不符", out.name)));
                    }
                    constants.insert(out.name.clone(), data.clone());
                }
                attrs.insert(key, MilAttr::Data(data));
            } else if let Some(list) = raw.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
                let names: Vec<String> = split_top(list).iter().map(|s| (*s).to_owned()).collect();
                attrs.insert(key, MilAttr::Refs(names));
            } else if !raw.is_empty() && raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                if key == "values" {
                    attrs.insert(key, MilAttr::Refs(vec![raw.to_owned()]));
                } else {
                    attrs.insert(key, MilAttr::Ref(raw.to_owned()));
                }
            } else {
                return Err(invalid(format!("属性值形态不认识：{key} = {raw}")));
            }
        }
        ops.push(MilOp {
            kind,
            outputs: op_outputs,
            attrs,
        });
    }
    for name in &outputs {
        if !values.contains_key(name) {
            return Err(invalid(format!("输出 {name} 没有定义")));
        }
    }
    Ok(MilGraph {
        inputs,
        outputs,
        ops,
        values,
        constants,
    })
}
