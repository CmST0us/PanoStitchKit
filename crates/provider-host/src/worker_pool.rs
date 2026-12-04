// SPDX-License-Identifier: LicenseRef-Proprietary

//! 一组**常驻**的 CPU worker。
//!
//! 一帧里行并行会被走上几十次（投影、融合、补偿、重采样、时序……）。每次现建 N-1
//! 条线程再 join，在 RK3588 上是毫秒量级的纯开销，且完全不做任何像素，所以这里的
//! worker 常驻。
//!
//! ## 调用方参与，所以 N 路并行只要 N-1 条线程
//!
//! 提交之后调用线程自己也去抢块，而不是空等。
//!
//! ## 嵌套调用直接内联
//!
//! 一个已经在 worker 上跑的回调再要一次 N 路并行，会把机器超订成 N×N。这里用线程
//! 局部标记识别嵌套，嵌套时直接串行执行整个区间。
//!
//! ## 动态分块，不静态等分
//!
//! 块数远多于 worker，worker 用原子游标抢下一块。静态等分在核间速度不均的机器上会让
//! barrier 等最慢的那一份。
//!
//! ## 回调 panic 时
//!
//! 第一个 panic 被记下来，其余 worker 尽快停手，`run()` 在调用线程上重新抛出。panic
//! 不能穿过 worker 线程——那会让池少一条线程而调用方永远等不到。

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;

use crate::parallel_for::{
    MINIMUM_PARALLEL_ROWS, TARGET_CHUNKS_PER_WORKER, apply_worker_qos_class,
};

thread_local! {
    /// 这条线程此刻是否正在给某个 job 干活。嵌套调用据此直接内联。
    static PARTICIPATING: Cell<bool> = const { Cell::new(false) };
}

/// 进入时立旗，离开时恢复原值。
struct Participation {
    previous: bool,
}

impl Participation {
    fn enter() -> Self {
        Self {
            previous: PARTICIPATING.with(|flag| flag.replace(true)),
        }
    }
}

impl Drop for Participation {
    fn drop(&mut self) {
        PARTICIPATING.with(|flag| flag.set(self.previous));
    }
}

fn participating() -> bool {
    PARTICIPATING.with(Cell::get)
}

/// 在当前线程内串行执行闭包，使闭包期间的 [`HostWorkerPool::run`] 全部自动内联，
/// 不抢占全局共享 worker 池（供后台异步预览任务避免与前台播放线程竞争 CPU 核与任务队列）。
///
/// 由动态分块的区间互不重叠性保证，内联串行与多线程并行产出逐位一致的数值结果。
pub fn run_inline_on_current_thread<R>(f: impl FnOnce() -> R) -> R {
    let _guard = Participation::enter();
    f()
}

/// 区间处理器。生存期被擦除：见 [`Job::body`] 的不变量。
type Body = dyn Fn(usize, usize) + Sync;

struct JobState {
    remaining: usize,
    panic: Option<Box<dyn Any + Send + 'static>>,
}

/// 一次派发。
///
/// # Invariants
///
/// `body` 指向调用方栈上的闭包。调用方在 `remaining` 归零之前不会返回，而每个参与者
/// 只在递减 `remaining` 之前解引用 `body`，所以每一次解引用时闭包都还活着。
struct Job {
    count: usize,
    chunk: usize,
    cursor: AtomicUsize,
    cancelled: AtomicBool,
    body: *const Body,
    state: Mutex<JobState>,
    done: Condvar,
}

// SAFETY: `body` 指向的闭包是 `Sync` 的，跨线程共享引用是安全的；它的存活由类型不变量
// 保证。其余字段本身就是 `Send + Sync`。
unsafe impl Send for Job {}
// SAFETY: 同上。
unsafe impl Sync for Job {}

impl Job {
    fn lock(&self) -> MutexGuard<'_, JobState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn claim(&self) -> Option<(usize, usize)> {
        let mut begin = self.cursor.load(Ordering::Relaxed);
        while begin != self.count {
            let end = begin + self.chunk.min(self.count - begin);
            match self.cursor.compare_exchange_weak(
                begin,
                end,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some((begin, end)),
                Err(actual) => begin = actual,
            }
        }
        None
    }

    fn execute(&self) {
        let outcome = {
            let _participation = Participation::enter();
            catch_unwind(AssertUnwindSafe(|| {
                while !self.cancelled.load(Ordering::Relaxed) {
                    let Some((begin, end)) = self.claim() else {
                        break;
                    };
                    // SAFETY: 本参与者尚未递减 `remaining`，按类型不变量闭包仍然存活。
                    let body = unsafe { &*self.body };
                    body(begin, end);
                }
            }))
        };
        let mut state = self.lock();
        if let Err(payload) = outcome {
            // 记下第一个 panic 并让其余 worker 尽快停手。
            self.cancelled.store(true, Ordering::Relaxed);
            if state.panic.is_none() {
                state.panic = Some(payload);
            }
        }
        state.remaining -= 1;
        if state.remaining == 0 {
            self.done.notify_one();
        }
        // 这行之后不得再解引用 `body`。
    }

    fn wait(self: &Arc<Self>, shared: &Shared) {
        let mut state = self.lock();
        if state.remaining != 0 {
            // The caller has drained the cursor (or cancelled the job). Workers that
            // never claimed their ticket cannot have borrowed the callback. Remove
            // their tickets before waiting for the participants that actually ran.
            // Workers release the queue lock before entering a job.
            shared.lock().queue.retain(|entry| {
                if Arc::ptr_eq(&entry.job, self) {
                    state.remaining -= entry.tickets;
                    false
                } else {
                    true
                }
            });
        }
        while state.remaining != 0 {
            state = self
                .done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if let Some(payload) = state.panic.take() {
            drop(state);
            resume_unwind(payload);
        }
    }
}

struct Queued {
    job: Arc<Job>,
    /// 还需要多少条 worker 来认领；由队列锁保护。
    tickets: usize,
}

struct QueueState {
    queue: VecDeque<Queued>,
    stopping: bool,
}

struct Shared {
    queue: Mutex<QueueState>,
    available: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn worker_loop(&self) {
        apply_worker_qos_class();
        loop {
            let job = {
                let mut state = self.lock();
                while !state.stopping && state.queue.is_empty() {
                    state = self
                        .available
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                let Some(front) = state.queue.front_mut() else {
                    return;
                };
                let job = Arc::clone(&front.job);
                // 一个 job 只需要 tickets 条 worker；发完就出队，免得后来的 worker 抢到
                // 一个已经满员的 job 而队尾的 job 一直没人认领。
                front.tickets -= 1;
                if front.tickets == 0 {
                    state.queue.pop_front();
                }
                job
            };
            job.execute();
        }
    }
}

/// 常驻 worker 池。
pub struct HostWorkerPool {
    concurrency: usize,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    runs: AtomicUsize,
    inline_runs: AtomicUsize,
}

impl core::fmt::Debug for HostWorkerPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostWorkerPool")
            .field("concurrency", &self.concurrency)
            .field("runs", &self.runs)
            .field("inline_runs", &self.inline_runs)
            .finish_non_exhaustive()
    }
}

impl HostWorkerPool {
    /// 硬件并行度，至少 1。
    #[must_use]
    pub fn default_concurrency() -> usize {
        std::thread::available_parallelism().map_or(1, usize::from)
    }

    /// 以给定并行度创建。线程建不起来时并行度按实际建成的数目收缩——那只影响吞吐，
    /// 不影响结果。
    #[must_use]
    pub fn new(concurrency: usize) -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::new(QueueState {
                queue: VecDeque::new(),
                stopping: false,
            }),
            available: Condvar::new(),
        });
        let wanted = concurrency.max(1);
        let mut workers = Vec::with_capacity(wanted - 1);
        for index in 1..wanted {
            let worker_shared = Arc::clone(&shared);
            let spawned = std::thread::Builder::new()
                .name(format!("pano-host-{index}"))
                .spawn(move || worker_shared.worker_loop());
            match spawned {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self {
            concurrency: workers.len() + 1,
            shared,
            workers,
            runs: AtomicUsize::new(0),
            inline_runs: AtomicUsize::new(0),
        }
    }

    /// 并行度（含调用线程）。
    #[must_use]
    pub fn concurrency(&self) -> usize {
        self.concurrency
    }

    /// 跑一次动态分块的行并行。`body` 会被以不同区间反复调用，因此它必须是纯粹的
    /// `[begin, end)` 区间处理器，不持有 per-worker 状态。
    ///
    /// 回调 panic 时在调用线程上重新抛出。
    pub fn run(&self, row_count: usize, body: &(dyn Fn(usize, usize) + Sync)) {
        if row_count == 0 {
            return;
        }
        self.runs.fetch_add(1, Ordering::Relaxed);
        let workers = self.concurrency.min(row_count);
        // 行数太少、机器只有一个核、或者已经在 worker 上——三种情况都直接内联。
        if workers <= 1 || row_count < MINIMUM_PARALLEL_ROWS || participating() {
            self.inline_runs.fetch_add(1, Ordering::Relaxed);
            body(0, row_count);
            return;
        }

        let chunk = (row_count / (workers * TARGET_CHUNKS_PER_WORKER)).max(1);
        #[expect(
            clippy::transmute_ptr_to_ptr,
            reason = "擦除 trait 对象的生存期无法用 `as` 表达"
        )]
        // SAFETY: 只擦除生存期，布局不变。闭包的存活由 `Job` 的类型不变量保证：本函数在
        // `job.wait()` 返回（所有参与者都已递减 `remaining`）之前不会返回。
        let erased: *const Body = unsafe {
            core::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const Body>(
                core::ptr::from_ref(body),
            )
        };
        // INVARIANT: 见上；`remaining` 计入调用线程自己。
        let job = Arc::new(Job {
            count: row_count,
            chunk,
            cursor: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            body: erased,
            state: Mutex::new(JobState {
                remaining: workers,
                panic: None,
            }),
            done: Condvar::new(),
        });
        {
            let mut state = self.shared.lock();
            if state.stopping {
                drop(state);
                self.inline_runs.fetch_add(1, Ordering::Relaxed);
                body(0, row_count);
                return;
            }
            state.queue.push_back(Queued {
                job: Arc::clone(&job),
                tickets: workers - 1,
            });
        }
        self.shared.available.notify_all();
        // 调用方自己也去抢块，而不是空等。
        job.execute();
        job.wait(&self.shared);
    }

    /// 进程共享的那一个。不要为每个 stage 各建一个池：常驻线程数会随 stage 数增长，
    /// 而它们大部分时间都在睡。
    pub fn shared() -> &'static Self {
        static POOL: OnceLock<HostWorkerPool> = OnceLock::new();
        POOL.get_or_init(|| Self::new(Self::default_concurrency()))
    }

    /// 诊断用：总调用次数。
    #[must_use]
    pub fn run_count(&self) -> usize {
        self.runs.load(Ordering::Relaxed)
    }

    /// 诊断用：没有真的并行的次数（并行度为 1、行数太少、或者嵌套）。它不该在正常的
    /// 大图链路上增长。
    #[must_use]
    pub fn inline_run_count(&self) -> usize {
        self.inline_runs.load(Ordering::Relaxed)
    }
}

impl Drop for HostWorkerPool {
    fn drop(&mut self) {
        self.shared.lock().stopping = true;
        self.shared.available.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    #[test]
    fn a_completed_job_does_not_wait_for_an_unscheduled_worker() {
        let mut pool = HostWorkerPool::new(1);
        let shared = Arc::clone(&pool.shared);
        let (resume, paused) = mpsc::channel();
        pool.workers.push(std::thread::spawn(move || {
            if paused.recv().is_ok() {
                shared.worker_loop();
            }
        }));
        pool.concurrency = 2;
        let rows = AtomicUsize::new(0);
        let (done, receipt) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                pool.run(128, &|begin, end| {
                    rows.fetch_add(end - begin, Ordering::Relaxed);
                });
                let _ = done.send(());
            });
            let finished = receipt.recv_timeout(Duration::from_secs(2)).is_ok();
            // Allow the worker to exit even if a regression leaves its ticket queued.
            let _ = resume.send(());
            assert!(finished);
        });
        assert_eq!(rows.load(Ordering::Relaxed), 128);
    }
}
