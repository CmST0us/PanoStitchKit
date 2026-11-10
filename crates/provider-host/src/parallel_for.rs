// SPDX-License-Identifier: LicenseRef-Proprietary

//! CPU 行并行。
//!
//! 采用**动态分块**而不是静态等分：块数远多于 worker，worker 用原子游标抢下一块。
//!
//! 回调必须是纯粹的 `[begin, end)` 行区间处理器：不持有 per-worker 状态，可以被同一个
//! worker 以不同区间反复调用。输出区间互不重叠，因此并行与串行执行的结果**逐位相同**
//! ——这是数值可复现的前提。
//!
//! ## 两个平台走同一个池
//!
//! C++ 在 Apple 上用 `dispatch_apply`，在其余平台用常驻池。这里统一用常驻池
//! （[`HostWorkerPool`]），worker 在 Apple 上声明 `QOS_CLASS_USER_INITIATED`。分块参数、
//! 内联判据（并行度、行数、嵌套）与 C++ 逐字相同；区间互不重叠，所以结果与调度无关。
//!
//! ## 写输出：[`SharedMut`]
//!
//! 多个 worker 同时写同一块输出的**不同区间**，在 Rust 的借用规则下无法用 `&mut` 表达。
//! [`SharedMut`] 把输出缓冲交给所有 worker，取子区间是 `unsafe` 的：调用方保证自己只
//! 碰本次回调分到的那一段。

use core::marker::PhantomData;

use crate::worker_pool::HostWorkerPool;

/// 每个 worker 目标抢 8 块：块足够小才能均衡尾部，又足够大以摊薄原子竞争与调用开销。
pub const TARGET_CHUNKS_PER_WORKER: usize = 8;

/// 行数低于此值时并行的开销超过收益。
pub const MINIMUM_PARALLEL_ROWS: usize = 8;

/// 把当前线程声明为用户发起的前台计算。
///
/// Apple Silicon 是异构核，默认 `QoS` 的线程可能整批落到 E-core 上。这不是抢占式提权，
/// 系统仍按热与功耗状态调度。其余平台什么都不做。
pub fn apply_worker_qos_class() {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: 只修改调用线程自身的 QoS 属性，参数是头文件里的合法常量。
        let _ = unsafe {
            pano_sys_libc::pthread_set_qos_class_self_np(pano_sys_libc::QOS_CLASS_USER_INITIATED, 0)
        };
    }
}

/// 有多少次 [`parallel_for_rows`] 根本没有并行（并行度 1、行数太少、或嵌套）。
#[must_use]
pub fn parallel_for_rows_inline_run_count() -> usize {
    HostWorkerPool::shared().inline_run_count()
}

/// [`parallel_for_rows`] 的总调用次数。
#[must_use]
pub fn parallel_for_rows_run_count() -> usize {
    HostWorkerPool::shared().run_count()
}

/// 在共享 worker 池上对 `[0, row_count)` 做动态分块的行并行。
///
/// `function(begin, end)` 处理一个区间；区间互不重叠，并且合起来恰好覆盖全部行。
pub fn parallel_for_rows<F>(row_count: usize, function: F)
where
    F: Fn(usize, usize) + Sync,
{
    if row_count == 0 {
        return;
    }
    HostWorkerPool::shared().run(row_count, &function);
}

/// 行并行，并把输出缓冲按行切开交给回调。
///
/// `data` 被看成 `row_count` 行、每行 `row_len` 个元素；`function(row, slice)` 拿到第
/// `row` 行的独占切片。`data` 不足的尾部行拿到的是截短的切片。这是最常见的"每行写自己
/// 那一段"的形状，调用方不必碰 `unsafe`。
pub fn parallel_for_each_row_mut<T, F>(
    data: &mut [T],
    row_len: usize,
    row_count: usize,
    function: F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let shared = SharedMut::new(data);
    parallel_for_rows(row_count, |begin, end| {
        for row in begin..end {
            // SAFETY: `parallel_for_rows` 交出的区间互不重叠，每一行的元素区间只在这里被
            // 取一次，所以这段切片在本次回调期间是独占的。
            let slice = unsafe { shared.slice(row * row_len, (row + 1) * row_len) };
            function(row, slice);
        }
    });
}

/// 可被多个 worker 同时写入不同区间的输出缓冲。
///
/// # Invariants
///
/// `pointer` 与 `length` 来自一个在 `'a` 期间被独占借用的切片。
#[derive(Debug)]
pub struct SharedMut<'a, T> {
    pointer: *mut T,
    length: usize,
    _borrow: PhantomData<&'a mut [T]>,
}

// SAFETY: 本类型只把元素交给调用方以 `&mut` 访问（`T: Send` 足以跨线程移交），而互不
// 重叠由 `unsafe` 取区间的调用方保证。
unsafe impl<T: Send> Send for SharedMut<'_, T> {}
// SAFETY: 同上。
unsafe impl<T: Send> Sync for SharedMut<'_, T> {}

impl<'a, T> SharedMut<'a, T> {
    /// 独占借用 `slice`，直到本对象析构。
    #[must_use]
    pub fn new(slice: &'a mut [T]) -> Self {
        // INVARIANT: 指针与长度来自独占借用的切片，`PhantomData` 把借用延续到 `'a`。
        Self {
            pointer: slice.as_mut_ptr(),
            length: slice.len(),
            _borrow: PhantomData,
        }
    }

    /// 元素个数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.length
    }

    /// 是否为空。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// 取 `[start, end)`。超出范围的部分被截掉（之后的下标访问会如实越界报错）。
    ///
    /// # Safety
    ///
    /// 返回的切片存活期间，任何其他线程或调用都不得访问与它重叠的元素。
    #[must_use]
    #[expect(
        clippy::mut_from_ref,
        reason = "互不重叠由调用方按 unsafe 契约保证，这正是本类型存在的理由"
    )]
    pub unsafe fn slice(&self, start: usize, end: usize) -> &mut [T] {
        let end = end.min(self.length);
        let start = start.min(end);
        // SAFETY: `start <= end <= length`，区间落在原切片内；互不重叠由调用方保证。
        unsafe { core::slice::from_raw_parts_mut(self.pointer.wrapping_add(start), end - start) }
    }

    /// 写一个元素。越界时什么都不做。
    ///
    /// # Safety
    ///
    /// 与 [`SharedMut::slice`] 相同：此刻没有别的访问与 `index` 重叠。
    pub unsafe fn write(&self, index: usize, value: T) {
        if index < self.length {
            // SAFETY: 下标在范围内；独占性由调用方保证。
            unsafe { self.pointer.wrapping_add(index).write(value) };
        }
    }
}

impl<T: Copy> SharedMut<'_, T> {
    /// 读一个元素。越界时返回 `None`。
    ///
    /// # Safety
    ///
    /// 此刻没有别的线程在写 `index`。
    #[must_use]
    pub unsafe fn read(&self, index: usize) -> Option<T> {
        if index < self.length {
            // SAFETY: 下标在范围内；没有并发写由调用方保证。
            Some(unsafe { self.pointer.wrapping_add(index).read() })
        } else {
            None
        }
    }
}
