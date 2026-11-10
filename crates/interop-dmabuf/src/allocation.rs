// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF **分配**的身份，以及两个分配是否是同一块。
//!
//! 与 [`crate::same_identity`] 分工：那个回答"这两个描述指的是同一次借用吗"（比 lease
//! 与描述字段）；这里回答"这两个 fd 指向同一块内核分配吗"（比 fstat 的结果）。两者都
//! 需要，因为 fd 的**数值**会被回收：
//!
//! - 只比 fd → 两块不同的缓冲会被认成同一块；
//! - 只比 lease → 同一块分配经由两次 dup 得到的两个 fd 会被认成两块。
//!
//! 缓存想跨帧留住一张导入好的纹理时，必须自己 dup 一份 fd 并按**分配身份**匹配——按
//! lease 匹配会让缓存把分配器的缓冲一直钉住不放。

use core::ffi::c_int;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_libc as sys;

use crate::image::{Image, same_layout_fields};

/// 一个 fd 的分配身份（`fstat` 的相关字段）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AllocationIdentity {
    /// `st_dev`。
    pub device: i128,
    /// `st_ino`。
    pub inode: i128,
    /// `st_mode`。
    pub mode: i128,
    /// `st_rdev`。
    pub raw_device: i128,
    /// `st_size`。
    pub size: i128,
}

/// 取一个 fd 的分配身份。
///
/// `st_ino == 0` 当作不可用：有些文件系统对非常规文件返回零 inode，而零 inode 会让
/// 任意两块分配互相匹配。
///
/// # Errors
///
/// fd 非法、fstat 失败或 inode 为零时返回 [`ErrorCode::InvalidArgument`]。
pub fn allocation_identity(fd: i32) -> Result<AllocationIdentity> {
    let failure = || {
        Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "取不到 DMA-BUF 的分配身份",
        )
    };
    if fd < 0 {
        return Err(failure());
    }
    let mut stat = core::mem::MaybeUninit::<sys::stat>::zeroed();
    // SAFETY: `stat` 是一块足够大的可写内存；对已关闭的 fd，fstat 只返回 EBADF。
    let status = unsafe { sys::fstat(fd, stat.as_mut_ptr()) };
    if status != 0 {
        return Err(failure());
    }
    // SAFETY: fstat 成功时已完整填写结构体；在此之前它已被清零，任何位型都合法。
    let stat = unsafe { stat.assume_init() };
    if stat.st_ino == 0 {
        return Err(failure());
    }
    Ok(AllocationIdentity {
        device: i128::from(stat.st_dev),
        inode: i128::from(stat.st_ino),
        mode: i128::from(stat.st_mode),
        raw_device: i128::from(stat.st_rdev),
        size: i128::from(stat.st_size),
    })
}

/// 两个身份是否是同一块内核分配。
#[must_use]
pub fn same_allocation(a: &AllocationIdentity, b: &AllocationIdentity) -> bool {
    a == b
}

/// 两个描述的**布局**是否相同（不比 fd、不比 lease）。
///
/// 单 fd 的图像要么是隐含的线性平面，要么是固定的稀疏 AFBC；YUV 的颜色与范围提示由
/// 导入方固定为 BT.709 limited，所以不在比较范围内。
#[must_use]
pub fn same_layout(a: &Image, b: &Image) -> bool {
    same_layout_fields(a, b)
}

/// 一个被缓存持有的分配：自己 dup 出来的 fd，加上取得它时的身份。
///
/// 析构会关闭 fd。它**不**持有原始的 lease——那正是重点：缓存留住的是分配，不是
/// 分配器的缓冲对象。
#[derive(Debug, Default)]
pub struct RetainedAllocation {
    fd: Option<OwnedFd>,
    identity: AllocationIdentity,
}

impl RetainedAllocation {
    /// dup 一份 fd 并记下身份。
    ///
    /// dup 之后会**再取一次**身份并与传入的比对：fd 在这两步之间被换掉的话，缓存会
    /// 记住一个与它实际持有的分配不符的身份。
    ///
    /// # Errors
    ///
    /// dup 失败返回 [`ErrorCode::IoError`]；取不到身份或身份不符返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn retain(fd: i32, expected: &AllocationIdentity) -> Result<Self> {
        // SAFETY: F_DUPFD_CLOEXEC 只读取 fd 并返回一个新 fd；fd 非法时返回 -1。
        let duplicated = unsafe { sys::fcntl(fd, sys::F_DUPFD_CLOEXEC as c_int, 0 as c_int) };
        if duplicated < 0 {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IoError,
                "复制 DMA-BUF 的分配 fd 失败",
            ));
        }
        // SAFETY: `duplicated` 是刚由 fcntl 返回的新 fd，此后只由这个 `OwnedFd` 拥有。
        let owned = unsafe { OwnedFd::from_raw_fd(duplicated) };
        let identity = allocation_identity(owned.as_raw_fd())?;
        // fd 在 dup 前后被换掉的话，记下的身份与实际持有的分配不符——而且错得沉默。
        if !same_allocation(expected, &identity) {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "保留 DMA-BUF 分配期间 fd 被换掉了",
            ));
        }
        Ok(Self {
            fd: Some(owned),
            identity,
        })
    }

    /// 持有的 fd；无效时为 -1。
    #[must_use]
    pub fn fd(&self) -> i32 {
        self.fd.as_ref().map_or(-1, AsRawFd::as_raw_fd)
    }

    /// 取得时的身份。
    #[must_use]
    pub fn identity(&self) -> &AllocationIdentity {
        &self.identity
    }

    /// 是否持有 fd。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.fd.is_some()
    }
}
