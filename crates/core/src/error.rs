// SPDX-License-Identifier: LicenseRef-Proprietary

//! 错误类型。
//!
//! 错误是可处理的值。[`Error`] 携带足够的上下文让调用方定位问题：属于哪个领域、
//! 什么语义、发生在哪个 stage 和哪一帧、由什么原因引起。展示与本地化由应用负责，
//! 这里只保证信息不丢失。

use core::fmt;
use std::sync::Arc;

use crate::ident::{FrameId, StageId};

/// 错误语义。
///
/// 取值描述"发生了什么"，不描述"谁报的"——后者是 [`ErrorDomain`]。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ErrorCode {
    /// 调用方给出的参数本身非法。
    InvalidArgument = 1,
    /// 数据结构合法但内容不符合声明的格式或语义。
    InvalidFormat,
    /// 索引、尺寸或偏移越界。
    OutOfBounds,
    /// 请求本身合理，但当前实现不提供该能力。
    Unsupported,
    /// 单项都支持，但这个组合没有合法路径；诊断应列出被排除的候选。
    UnsupportedCombination,
    /// 目标资源域无法导入源布局，且策略不允许显式传输。
    IncompatibleSurface,
    /// 资源存在但描述符、generation 或所有权与请求不符。
    ResourceMismatch,
    /// 预算不足；诊断应给出请求量与实测可用量。
    InsufficientMemory,
    /// 设备或驱动失效。会话必须终止，资源被隔离而不是回池。
    DeviceLost,
    /// 队列已满。这是背压信号——调用方应等待额度后重试。
    WouldBlock,
    /// 对象尚未进入可用状态。
    NotReady,
    /// 被取消。
    Cancelled,
    /// I/O 失败。
    IoError,
    /// 不变量被破坏。出现它说明有缺陷，不是可预期的运行时状况。
    InternalError,
}

impl ErrorCode {
    /// 稳定的机器可读名称。
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::InvalidArgument => "invalidArgument",
            Self::InvalidFormat => "invalidFormat",
            Self::OutOfBounds => "outOfBounds",
            Self::Unsupported => "unsupported",
            Self::UnsupportedCombination => "unsupportedCombination",
            Self::IncompatibleSurface => "incompatibleSurface",
            Self::ResourceMismatch => "resourceMismatch",
            Self::InsufficientMemory => "insufficientMemory",
            Self::DeviceLost => "deviceLost",
            Self::WouldBlock => "wouldBlock",
            Self::NotReady => "notReady",
            Self::Cancelled => "cancelled",
            Self::IoError => "ioError",
            Self::InternalError => "internalError",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// 报错方的身份。
///
/// 用可扩展的字符串而不是封闭枚举：插件要能声明自己的域，核心不应为新增一个
/// provider 修改自己的定义。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ErrorDomain(&'static str);

impl ErrorDomain {
    /// 以稳定名称构造一个域。
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    /// 域名。
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.0
    }
}

/// 核心层自带的错误域。
pub mod domain {
    use super::ErrorDomain;

    /// `pano-core`。
    pub const CORE: ErrorDomain = ErrorDomain::new("pano.core");
    /// `pano-contracts`。
    pub const CONTRACTS: ErrorDomain = ErrorDomain::new("pano.contracts");
    /// `pano-platform`。
    pub const PLATFORM: ErrorDomain = ErrorDomain::new("pano.platform");
    /// `pano-runtime`。
    pub const RUNTIME: ErrorDomain = ErrorDomain::new("pano.runtime");
    /// `pano-kit`。
    pub const KIT: ErrorDomain = ErrorDomain::new("pano.kit");
}

/// 一条诊断上下文。键是稳定的机器可读标识，值是人类可读的说明。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorContext {
    /// 机器可读的键。
    pub key: String,
    /// 人类可读的值。
    pub value: String,
}

/// 失败的完整描述。
///
/// `cause` 形成因果链：底层 provider 的原始失败在向上传递时不会被抹掉，只是被包裹。
#[derive(Clone, Debug)]
pub struct Error {
    domain: ErrorDomain,
    code: ErrorCode,
    message: String,
    stage: Option<StageId>,
    frame: Option<FrameId>,
    context: Vec<ErrorContext>,
    cause: Option<Arc<Error>>,
}

impl Error {
    /// 构造一个错误。
    #[must_use]
    pub fn new(domain: ErrorDomain, code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            domain,
            code,
            message: message.into(),
            stage: None,
            frame: None,
            context: Vec::new(),
            cause: None,
        }
    }

    /// 报错方。
    #[must_use]
    pub fn domain(&self) -> ErrorDomain {
        self.domain
    }

    /// 错误语义。
    #[must_use]
    pub fn code(&self) -> ErrorCode {
        self.code
    }

    /// 人类可读的说明。
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// 失败发生在哪个 stage。并非所有失败都发生在帧处理过程中。
    #[must_use]
    pub fn stage(&self) -> Option<StageId> {
        self.stage
    }

    /// 失败发生在哪一帧。
    #[must_use]
    pub fn frame(&self) -> Option<FrameId> {
        self.frame
    }

    /// 附加的诊断上下文。
    #[must_use]
    pub fn context(&self) -> &[ErrorContext] {
        &self.context
    }

    /// 引发本次失败的下层错误。
    #[must_use]
    pub fn cause(&self) -> Option<&Error> {
        self.cause.as_deref()
    }

    /// 标注失败所在的 stage。
    #[must_use]
    pub fn at_stage(mut self, stage: StageId) -> Self {
        self.stage = Some(stage);
        self
    }

    /// 标注失败所在的帧。
    #[must_use]
    pub fn at_frame(mut self, frame: FrameId) -> Self {
        self.frame = Some(frame);
        self
    }

    /// 追加一条上下文。
    #[must_use]
    pub fn with(mut self, key: impl Into<String>, value: impl fmt::Display) -> Self {
        self.context.push(ErrorContext {
            key: key.into(),
            value: value.to_string(),
        });
        self
    }

    /// 记录下层原因。
    #[must_use]
    pub fn caused_by(mut self, cause: Error) -> Self {
        self.cause = Some(Arc::new(cause));
        self
    }

    /// 单行摘要加完整因果链，供日志使用。不做本地化，也不保证格式稳定。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}: {}", self.domain.name(), self.code, self.message)?;
        if let Some(stage) = self.stage {
            write!(f, " [stage={}]", stage.value())?;
        }
        if let Some(frame) = self.frame {
            write!(f, " [frame={frame}]")?;
        }
        for entry in &self.context {
            write!(f, " [{}={}]", entry.key, entry.value)?;
        }
        // 因果链完整展开：底层 provider 的原始失败往往才是真正有用的那条。
        let mut cause = self.cause.as_deref();
        while let Some(inner) = cause {
            write!(
                f,
                "\n  caused by {}/{}: {}",
                inner.domain.name(),
                inner.code,
                inner.message
            )?;
            cause = inner.cause.as_deref();
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause
            .as_deref()
            .map(|cause| cause as &(dyn std::error::Error + 'static))
    }
}

/// 本 SDK 传递失败的唯一方式。
pub type Result<T, E = Error> = core::result::Result<T, E>;

/// 只表达成功或失败的操作。
pub type Status = Result<()>;

/// 构造一个失败结果的简写。
#[must_use]
pub fn make_error(domain: ErrorDomain, code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain, code, message)
}
