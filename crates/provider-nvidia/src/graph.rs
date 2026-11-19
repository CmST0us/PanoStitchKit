// SPDX-License-Identifier: LicenseRef-Proprietary

//! CUDA Graph：把一次图执行录制下来，之后整图一次提交。
//!
//! MIL 执行器一张 NNFlow 有 2600+ 次 kernel launch，每次都走驱动的提交路径
//! （参数校验、命令缓冲写入），单次几微秒累计就是上百毫秒。CUDA Graph 把同一串
//! launch 录成一张静态图，实例化后每次执行只有一次 `cuGraphLaunch`——launch 的
//! 驱动开销从 O(算子数) 降到 O(1)。
//!
//! 录制条件：录制期间全部 launch 进同一条非默认流，且设备缓冲地址不变。MIL 执行
//! 器首帧预热并固定槽位，第二帧录制后回放，第三帧起直接回放。
//!
//! # 线程
//!
//! 录制与回放都经 [`CudaContext::enter`] 绑定调用线程；同一个 [`CudaGraphExec`]
//! 不并发回放（调用方串行，MIL 执行器内部互斥已保证）。

use std::sync::Arc;

use pano_core::Result;
use pano_sys_nvidia as sys;

use crate::context::CudaContext;
use crate::cuda_api::check_cuda;

/// 一次流录制。`begin` 后把要录的 launch 全部提交到 [`Self::stream`]，然后
/// [`Self::finish`] 得到可回放的 [`CudaGraphExec`]。
pub struct StreamCapture {
    context: Arc<CudaContext>,
    stream: sys::CUstream,
    finished: bool,
}

impl core::fmt::Debug for StreamCapture {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("StreamCapture")
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl StreamCapture {
    /// 建一条非阻塞流并开始录制（THREAD_LOCAL 模式：不影响其他线程的默认流）。
    ///
    /// # Errors
    ///
    /// 流创建、上下文绑定或驱动拒绝开始录制时返回错误。
    pub fn begin(context: &Arc<CudaContext>) -> Result<Self> {
        let stream = context.create_stream()?;
        let result = (|| {
            let _guard = context.enter()?;
            check_cuda(
            &context.api().cuda,
            // SAFETY: stream 刚创建且归本对象持有；模式是头文件常量；上下文已绑定。
            unsafe {
                context.api().cuda.cuStreamBeginCapture_v2(
                    stream,
                    sys::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "cuStreamBeginCapture",
            )
        })();
        if let Err(error) = result {
            context.destroy_stream(stream);
            return Err(error);
        }
        Ok(Self {
            context: Arc::clone(context),
            stream,
            finished: false,
        })
    }

    /// 录制用的流。录制期间所有要进图的 launch 都提交到它。
    #[must_use]
    pub fn stream(&self) -> sys::CUstream {
        self.stream
    }

    /// 结束录制并实例化。失败时图与流都被清理，本对象作废。
    ///
    /// # Errors
    ///
    /// 录制内容非法（如混入了同步调用）、实例化或驱动调用失败时返回错误。
    pub fn finish(mut self) -> Result<CudaGraphExec> {
        self.finished = true;
        let _guard = self.context.enter()?;
        let api = &self.context.api().cuda;
        let mut graph: sys::CUgraph = core::ptr::null_mut();
        let ended = check_cuda(
            api,
            // SAFETY: stream 处于录制中（begin 成功且未 finish）；graph 是本地出参。
            unsafe { api.cuStreamEndCapture(self.stream, &raw mut graph) },
            "cuStreamEndCapture",
        );
        self.context.destroy_stream(self.stream);
        self.stream = core::ptr::null_mut();
        ended?;
        let mut exec: sys::CUgraphExec = core::ptr::null_mut();
        let instantiated = check_cuda(
            api,
            // SAFETY: graph 由 EndCapture 产出且非空（成功路径）；exec 是本地出参；
            // flags=0 是默认实例化。
            unsafe { api.cuGraphInstantiateWithFlags(&raw mut exec, graph, 0) },
            "cuGraphInstantiateWithFlags",
        );
        // SAFETY: graph 由 EndCapture 产出，实例化与否都要销毁。
        unsafe { api.cuGraphDestroy(graph) };
        instantiated?;
        Ok(CudaGraphExec {
            context: Arc::clone(&self.context),
            exec,
        })
    }
}

impl Drop for StreamCapture {
    fn drop(&mut self) {
        if self.finished || self.stream.is_null() {
            return;
        }
        // 未 finish 就丢弃：结束录制并丢掉图，再销毁流。
        if let Ok(_guard) = self.context.enter() {
            let mut graph: sys::CUgraph = core::ptr::null_mut();
            // SAFETY: stream 仍在录制中；graph 是本地出参。
            let _ = unsafe {
                self.context
                    .api()
                    .cuda
                    .cuStreamEndCapture(self.stream, &raw mut graph)
            };
            if !graph.is_null() {
                // SAFETY: graph 由 EndCapture 产出，只销毁一次。
                let _ = unsafe { self.context.api().cuda.cuGraphDestroy(graph) };
            }
        }
        self.context.destroy_stream(self.stream);
    }
}

/// 一张已实例化、可反复回放的 CUDA Graph。
pub struct CudaGraphExec {
    context: Arc<CudaContext>,
    exec: sys::CUgraphExec,
}

// SAFETY: 图执行句柄不绑定线程；回放经 enter 绑定，调用方保证不并发回放同一张图。
unsafe impl Send for CudaGraphExec {}
// SAFETY: 同上。
unsafe impl Sync for CudaGraphExec {}

impl core::fmt::Debug for CudaGraphExec {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_struct("CudaGraphExec").finish_non_exhaustive()
    }
}

impl CudaGraphExec {
    /// 在给定流上回放（异步，不等待完成）。`stream` 为 null 时用默认流。
    ///
    /// # Errors
    ///
    /// 上下文绑定或驱动调用失败时返回错误。
    pub fn launch(&self, stream: sys::CUstream) -> Result<()> {
        let _guard = self.context.enter()?;
        check_cuda(
            &self.context.api().cuda,
            // SAFETY: exec 由本对象持有且存活；stream 契约由调用方保证（本上下文
            // 创建且存活，或 null）；图引用的设备缓冲由录制方保证仍存活。
            unsafe { self.context.api().cuda.cuGraphLaunch(self.exec, stream) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if self.exec.is_null() {
            return;
        }
        if let Ok(_guard) = self.context.enter() {
            // SAFETY: exec 由本对象持有，只销毁一次。
            let _ = unsafe { self.context.api().cuda.cuGraphExecDestroy(self.exec) };
        }
    }
}
