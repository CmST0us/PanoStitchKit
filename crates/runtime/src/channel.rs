// SPDX-License-Identifier: LicenseRef-Proprietary

//! 有界队列。
//!
//! close 与 cancel 是两件不同的事，混用它们会得到很难查的收尾 bug：
//!
//! - close —— 输入结束。已排队的项仍然会被消费完，然后 pop 返回空。这是 EOF 的语义：
//!   尾帧必须走完，不能丢。
//! - cancel —— 放弃。丢弃已排队的项，并唤醒所有生产者与消费者。这是取消的语义：不再
//!   产出结果，但仍需 drain 在途工作。
//!
//! 容量有界是背压的实现方式：生产者阻塞在 push 上，而不是在自己那边无界缓存——后者
//! 只是把内存压力挪个位置，并让死锁更难定位。

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use pano_core::{Error, ErrorCode, Result, domain};

#[derive(Debug)]
struct ChannelState<T> {
    items: VecDeque<T>,
    closed: bool,
    cancelled: bool,
}

/// 有界的多生产者多消费者队列。跨线程共享时放进 `Arc`。
#[derive(Debug)]
pub struct BoundedChannel<T> {
    capacity: usize,
    state: Mutex<ChannelState<T>>,
    changed: Condvar,
}

impl<T> BoundedChannel<T> {
    /// 容量必须为正。容量为零的队列不是"无界"，是永远无法推进。
    ///
    /// # Errors
    ///
    /// 容量为零时返回 [`ErrorCode::InvalidArgument`]。
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InvalidArgument,
                "队列容量必须为正",
            ));
        }
        Ok(Self {
            capacity,
            state: Mutex::new(ChannelState {
                items: VecDeque::new(),
                closed: false,
                cancelled: false,
            }),
            changed: Condvar::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, ChannelState<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// 阻塞直到有空位。已 close 或 cancel 时返回 false，不接收该项。
    pub fn push(&self, item: T) -> bool {
        let mut state = self.lock();
        while !(state.closed || state.cancelled || state.items.len() < self.capacity) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.closed || state.cancelled {
            return false;
        }
        state.items.push_back(item);
        drop(state);
        self.changed.notify_all();
        true
    }

    /// 阻塞直到有项可取。close 之后仍会把已排队的项取完，取完才返回空；cancel 之后
    /// 立即返回空。
    pub fn pop(&self) -> Option<T> {
        let mut state = self.lock();
        while !(state.closed || state.cancelled || !state.items.is_empty()) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.cancelled {
            return None;
        }
        let item = state.items.pop_front()?;
        drop(state);
        self.changed.notify_all();
        Some(item)
    }

    /// 输入结束。已排队的项仍会被消费完。
    pub fn close(&self) {
        self.lock().closed = true;
        self.changed.notify_all();
    }

    /// 放弃。丢弃已排队的项并唤醒所有等待者。
    pub fn cancel(&self) {
        {
            let mut state = self.lock();
            state.cancelled = true;
            state.items.clear();
        }
        self.changed.notify_all();
    }

    /// 容量。
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 当前排队数。
    #[must_use]
    pub fn size(&self) -> usize {
        self.lock().items.len()
    }
}
