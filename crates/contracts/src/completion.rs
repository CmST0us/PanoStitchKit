// SPDX-License-Identifier: LicenseRef-Proprietary

//! 提交返回 [`Completion`]，不是返回"已经做完了"。
//!
//! 回调返回、函数返回、拿到裸句柄——这三件事都不代表硬件已经用完那块内存。归还资源、
//! 复用池、发布结果都必须以 Completion 为准。失败与取消同样要经过它：被取消不等于
//! 设备已经停下，仍然需要 drain。
//!
//! ## 信号源是可替换的，而那不是为了灵活
//!
//! 原生 fence **不是由我们这边推进到终态的**：内核推进它，我们只能通过 poll 一个 fd
//! 得知。一个只能被创建者 `signal_*()` 推进的信号源表达不了那件事——要么给每个 fence
//! 配一条专门的线程去 poll 然后 signal，要么假装它已经就绪（而"假的已就绪"会让下游
//! 读到还没画完的纹理）。
//!
//! 所以 [`CompletionSignal`] 是 trait：fence 那一份直接 poll。[`CompletionSource`] 是
//! "谁创建谁推进"的默认实现，绝大多数 provider 用的是它。

use core::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use pano_core::{Error, ErrorCode, Status, domain};

/// 一次提交的状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompletionState {
    /// 已提交，尚未完成。
    Pending,
    /// 结果可用。
    Ready,
    /// 失败。`error()` 给出原因。
    Failed,
    /// 被取消。在途工作可能仍未停止，调用方仍需 drain。
    Cancelled,
}

/// Identity of a single ordered GPU command stream. A recreated stream gets a fresh identity.
#[derive(Clone, Debug, Default)]
pub struct CommandQueueId(Arc<()>);

/// provider 侧信号源的查询面。
pub trait CompletionSignal: core::any::Any + Send + Sync {
    /// The queue in which this fence was issued, if later commands in it are already ordered.
    fn command_queue(&self) -> Option<&CommandQueueId> {
        None
    }

    /// 当前状态。
    fn state(&self) -> CompletionState;

    /// 阻塞直到进入终态。
    ///
    /// # Errors
    ///
    /// 失败时返回失败原因；取消时返回 [`ErrorCode::Cancelled`]。
    fn wait(&self) -> Status;

    /// 失败原因。尚未失败时为 `None`。
    fn error(&self) -> Option<Error>;
}

#[derive(Debug)]
struct Settlement {
    state: CompletionState,
    error: Option<Error>,
}

/// 默认的信号源。谁创建它，谁负责最终把它推进到终态——包括失败路径。
#[derive(Debug)]
pub struct CompletionSource {
    settlement: Mutex<Settlement>,
    settled: Condvar,
}

impl Default for CompletionSource {
    fn default() -> Self {
        Self::new()
    }
}

impl CompletionSource {
    /// 新建一个处于 pending 的信号源。
    #[must_use]
    pub const fn new() -> Self {
        Self {
            settlement: Mutex::new(Settlement {
                state: CompletionState::Pending,
                error: None,
            }),
            settled: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Settlement> {
        self.settlement
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn settle(&self, state: CompletionState, error: Option<Error>) {
        {
            let mut settlement = self.lock();
            // 终态不可改写：一次提交只有一个结局。
            if settlement.state != CompletionState::Pending {
                return;
            }
            settlement.error = error;
            settlement.state = state;
        }
        self.settled.notify_all();
    }

    /// 推进到 ready。
    pub fn signal_ready(&self) {
        self.settle(CompletionState::Ready, None);
    }

    /// 推进到 failed。
    pub fn signal_failed(&self, error: Error) {
        self.settle(CompletionState::Failed, Some(error));
    }

    /// 推进到 cancelled。
    pub fn signal_cancelled(&self) {
        self.settle(CompletionState::Cancelled, None);
    }
}

impl CompletionSignal for CompletionSource {
    fn state(&self) -> CompletionState {
        self.lock().state
    }

    fn wait(&self) -> Status {
        let mut settlement = self.lock();
        while settlement.state == CompletionState::Pending {
            settlement = self
                .settled
                .wait(settlement)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match settlement.state {
            CompletionState::Ready => Ok(()),
            CompletionState::Cancelled => Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::Cancelled,
                "提交在完成前被取消",
            )),
            CompletionState::Failed => Err(settlement.error.clone().unwrap_or_else(|| {
                Error::new(
                    domain::CONTRACTS,
                    ErrorCode::InternalError,
                    "失败的 Completion 缺少原因",
                )
            })),
            CompletionState::Pending => Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InternalError,
                "Completion 在等待返回后仍处于 pending",
            )),
        }
    }

    fn error(&self) -> Option<Error> {
        self.lock().error.clone()
    }
}

/// 消费者侧的句柄。可复制，多个消费者可以等待同一次提交。
///
/// 默认值表示"无需等待"，用于纯 CPU 的同步结果。
#[derive(Clone, Default)]
pub struct Completion {
    source: Option<Arc<dyn CompletionSignal>>,
}

impl Completion {
    /// 已经完成的 Completion，供不需要异步的实现使用。
    #[must_use]
    pub const fn immediate() -> Self {
        Self { source: None }
    }

    /// 绑定到一个信号源。
    #[must_use]
    pub fn new(source: Arc<dyn CompletionSignal>) -> Self {
        Self {
            source: Some(source),
        }
    }

    /// 当前状态。
    #[must_use]
    pub fn state(&self) -> CompletionState {
        self.source
            .as_ref()
            .map_or(CompletionState::Ready, |source| source.state())
    }

    /// 是否已就绪。
    #[must_use]
    pub fn ready(&self) -> bool {
        self.state() == CompletionState::Ready
    }

    /// Access the native signal when a consumer can enqueue its dependency on a device stream.
    #[must_use]
    pub fn native_signal<S: CompletionSignal>(&self) -> Option<&S> {
        self.source
            .as_deref()
            .and_then(|s| (s as &dyn core::any::Any).downcast_ref())
    }

    /// True for synchronous results and fences already ordered before this queue's next command.
    /// A host reader must always use `wait` or `ready`.
    #[must_use]
    pub fn ordered_before(&self, queue: Option<&CommandQueueId>) -> bool {
        self.source.as_ref().is_none_or(|source| {
            source
                .command_queue()
                .zip(queue)
                .is_some_and(|(a, b)| Arc::ptr_eq(&a.0, &b.0))
        })
    }

    /// 阻塞直到进入终态。
    ///
    /// # Errors
    ///
    /// 与 [`CompletionSignal::wait`] 相同。
    pub fn wait(&self) -> Status {
        self.source.as_ref().map_or(Ok(()), |source| source.wait())
    }

    /// 失败原因。
    #[must_use]
    pub fn error(&self) -> Option<Error> {
        self.source.as_ref().and_then(|source| source.error())
    }
}

impl fmt::Debug for Completion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Completion")
            .field("state", &self.state())
            .finish()
    }
}

/// 已经完成的 Completion。
#[must_use]
pub const fn immediate_completion() -> Completion {
    Completion::immediate()
}
