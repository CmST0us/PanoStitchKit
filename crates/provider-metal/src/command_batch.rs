// SPDX-License-Identifier: LicenseRef-Proprietary

//! 一条命令链：至多四级编码串进同一个命令缓冲。
//!
//! 生产者持有批次（`Arc`）；Completion 与资源池上的注记只弱引用它，避免租约与完成信号
//! 之间形成所有权环。
//!
//! 完成不经 Objective-C block：与 C++ 一致，[`MetalCommandBatch::finish`] 用
//! `waitUntilCompleted` 阻塞等待，`Completion::state()` 则在第一次查询时提交并轮询命令
//! 缓冲的 `status`（4 = completed，5 = error）。

use core::any::Any;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use pano_contracts::{
    Completion, CompletionSignal, CompletionSource, CompletionState, ResourceLease,
};
use pano_core::{Error, ErrorCode, Result, Status};

use crate::context::MetalContext;
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, Retained, error_description, platform_error, sel, send,
};
use crate::render_pass::commit_and_wait;

/// `MTLCommandBufferStatusCompleted`。
const STATUS_COMPLETED: u64 = 4;
/// `MTLCommandBufferStatusError`。
const STATUS_ERROR: u64 = 5;
/// 一条链最多追加的级数（允许 Stitch/DirectReframe + 降噪 + P010 同批提交）。
const MAX_STAGES: usize = 6;

/// 批次的完成信号：批次还活着时查询会推进它（提交、轮询或等待）。
struct Signal {
    source: CompletionSource,
    batch: Weak<MetalCommandBatch>,
}

impl CompletionSignal for Signal {
    fn state(&self) -> CompletionState {
        match self.batch.upgrade() {
            Some(batch) => batch.poll(),
            None => self.source.state(),
        }
    }

    fn wait(&self) -> Status {
        match self.batch.upgrade() {
            Some(batch) => batch.finish(),
            None => self.source.wait(),
        }
    }

    fn error(&self) -> Option<Error> {
        self.source.error()
    }
}

struct BatchState {
    command: Retained,
    leases: Vec<ResourceLease>,
    owners: Vec<Arc<dyn Any + Send + Sync>>,
    closed: bool,
    submitted: bool,
    stages: usize,
}

// SAFETY: 命令缓冲只在批次的互斥锁内被访问；Metal 允许在任意线程上提交与等待命令缓冲，
// 只要求访问是串行的。
unsafe impl Send for BatchState {}

/// 一条命令链，至多追加四级。
pub struct MetalCommandBatch {
    label: &'static str,
    state: Mutex<BatchState>,
    signal: Arc<Signal>,
}

impl core::fmt::Debug for MetalCommandBatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MetalCommandBatch")
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl MetalCommandBatch {
    /// 从上下文的命令队列取一个命令缓冲。默认标签是 `"Metal postprocess batch"`。
    ///
    /// # Errors
    ///
    /// 命令队列给不出命令缓冲时返回 unsupported。
    pub fn create(context: &MetalContext, label: Option<&'static str>) -> Result<Arc<Self>> {
        let label = label.unwrap_or("Metal postprocess batch");
        let _pool = AutoreleasePool::new();
        let queue = context.command_queue();
        // SAFETY: `queue` 为 nil 或上下文持有的 MTLCommandQueue；`commandBuffer` 返回
        // autoreleased 对象或 nil。
        let command: MetalObject = unsafe { send(queue, sel!("commandBuffer"), ()) };
        if command.is_null() {
            return Err(platform_error(
                ErrorCode::Unsupported,
                "Cannot create Metal command batch",
            ));
        }
        // SAFETY: `command` 存活；`retain` 返回接收者本身并增加一份引用。
        let retained: MetalObject = unsafe { send(command, sel!("retain"), ()) };
        // SAFETY: 刚 retain 的那份引用转交给批次。
        let command = unsafe { Retained::adopt(retained) };
        Ok(Arc::new_cyclic(|weak| Self {
            label,
            state: Mutex::new(BatchState {
                command,
                leases: Vec::new(),
                owners: Vec::new(),
                closed: false,
                submitted: false,
                stages: 0,
            }),
            signal: Arc::new(Signal {
                source: CompletionSource::new(),
                batch: weak.clone(),
            }),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, BatchState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 这条链的完成信号。
    #[must_use]
    pub fn completion(&self) -> Completion {
        Completion::new(self.signal.clone())
    }

    fn settle(&self, state: &mut BatchState, status: Status) -> Status {
        state.closed = true;
        match &status {
            Ok(()) => self.signal.source.signal_ready(),
            Err(error) => self.signal.source.signal_failed(error.clone()),
        }
        state.command.clear();
        state.leases.clear();
        state.owners.clear();
        status
    }

    fn complete_locked(&self, state: &mut BatchState) -> Status {
        if state.closed {
            return self.signal.source.wait();
        }
        if !state.submitted {
            // SAFETY: 命令缓冲由批次持有且尚未提交。
            let status = unsafe { commit_and_wait(state.command.get(), self.label) };
            return self.settle(state, status);
        }
        // SAFETY: 命令缓冲已提交；`waitUntilCompleted` 无返回值。
        unsafe { send::<(), _>(state.command.get(), sel!("waitUntilCompleted"), ()) };
        // SAFETY: 命令缓冲已完成；`error` 返回 NSError 或 nil。
        let error: MetalObject = unsafe { send(state.command.get(), sel!("error"), ()) };
        if !error.is_null() {
            // SAFETY: `error` 是存活的 NSError。
            let description = unsafe { error_description(error) };
            return self.settle(
                state,
                Err(platform_error(ErrorCode::DeviceLost, description)),
            );
        }
        self.settle(state, Ok(()))
    }

    /// 提交（若尚未提交）并等待完成。已结束时返回当初的结局。
    ///
    /// # Errors
    ///
    /// GPU 执行失败时返回 device lost。
    pub fn finish(&self) -> Status {
        let mut state = self.lock();
        self.complete_locked(&mut state)
    }

    /// 异步提交命令缓冲（若尚未提交且未关闭），不等待 GPU 完成。
    ///
    /// 用于在下一帧编码依赖同一跨帧状态纹理（如时域降噪历史帧）的新批次前，保证上一帧批次
    /// 先按 FIFO 顺序进入同一个 `MTLCommandQueue`，避免 CPU 阻塞等待。
    pub fn commit(&self) {
        let mut state = self.lock();
        if !state.closed && !state.submitted && !state.command.get().is_null() {
            // SAFETY: 命令缓冲由批次持有且尚未提交；`commit` 无返回值。
            unsafe { send::<(), _>(state.command.get(), sel!("commit"), ()) };
            state.submitted = true;
        }
    }

    fn poll(&self) -> CompletionState {
        let mut state = self.lock();
        if !state.closed {
            if !state.submitted {
                // SAFETY: 命令缓冲由批次持有且尚未提交；`commit` 无返回值。
                unsafe { send::<(), _>(state.command.get(), sel!("commit"), ()) };
                state.submitted = true;
            }
            // SAFETY: 命令缓冲存活；`status` 返回 NSUInteger 枚举值。
            let status: u64 = unsafe { send(state.command.get(), sel!("status"), ()) };
            if status == STATUS_COMPLETED || status == STATUS_ERROR {
                let _ = self.complete_locked(&mut state);
            }
        }
        self.signal.source.state()
    }

    /// 追加一级编码。`encode` 收到命令缓冲，只编码不提交。
    ///
    /// 链已结束、已提交或已满四级时不再追加：先把现有的链做完，返回 `Ok(false)`，调用方
    /// 应另起一个批次。`finish_now` 为真时追加后立即提交并等待。
    ///
    /// # Errors
    ///
    /// 编码失败时整条链以该错误结束；等待失败时返回 GPU 侧的错误。
    pub fn append(
        &self,
        encode: impl FnOnce(MetalObject) -> Status,
        finish_now: bool,
    ) -> Result<bool> {
        let mut state = self.lock();
        // Bound deferred chains even when a caller repeatedly feeds outputs back in.
        if state.closed || state.submitted || state.stages >= MAX_STAGES {
            self.complete_locked(&mut state)?;
            return Ok(false);
        }
        if let Err(error) = encode(state.command.get()) {
            return self.settle(&mut state, Err(error)).map(|()| false);
        }
        state.stages += 1;
        if finish_now {
            self.complete_locked(&mut state)?;
        }
        Ok(true)
    }

    /// 让一个租约活到这条链结束。
    pub fn hold(&self, lease: ResourceLease) {
        let mut state = self.lock();
        if !state.closed {
            state.leases.push(lease);
        }
    }

    /// 让任意拥有者活到这条链结束。
    pub fn hold_owner(&self, owner: Arc<dyn Any + Send + Sync>) {
        let mut state = self.lock();
        if !state.closed {
            state.owners.push(owner);
        }
    }
}

impl Drop for MetalCommandBatch {
    fn drop(&mut self) {
        let mut state = self.lock();
        if !state.command.get().is_null() {
            let _ = self.complete_locked(&mut state);
        }
    }
}
