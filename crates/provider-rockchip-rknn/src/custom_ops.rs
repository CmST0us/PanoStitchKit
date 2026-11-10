// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把 host 那份重采样注册成 RKNN 的自定义算子。
//!
//! ## 为什么需要这一层
//!
//! librknnrt 2.3.2 **没有 `GridSample` 的 CPU 实现**：只含一个 `GridSample` 的最小 .rknn
//! 在板子上 `rknn_init` 就失败。编译期的工具链对此是沉默的——它照常编出产物，把那一步
//! 标成 CPU，而"标成 CPU"与"CPU 上有这个 kernel"是两件事。`HighPrecision` 的 `NNFlow`
//! 里有十个这样的节点（相关性查找），所以在 RK3588 上它是整条链唯一的拦路石。
//!
//! 厂商给的路是自定义算子：编译期 `RKNN.reg_custom_op()` 声明一个**标准算子集里没有的
//! 类型名**，运行期 `rknn_register_custom_ops()` 把 C 的实现挂上去。
//!
//! ## 数值只有一份
//!
//! 实现直接调 [`pano_provider_host::grid_sample_bilinear_batch`]，不在这里重写一遍。
//! 那一份对着 onnxruntime 的六组黄金数据逐值验过（三种填充 × 两种 `align_corners`），
//! 而重写的第二份即使错了也只会让流场变形，不会报错。
//!
//! ## 注册与 init 的顺序
//!
//! 厂商的头文件写得很明确：`rknn_register_custom_ops` 在 `rknn_init` **之后**调用。这与
//! 标准算子缺 kernel 的情形不同——那种 init 就失败；自定义算子的类型名在产物里被标记为
//! "用户提供"，init 通得过，只是不注册就没法 run。

use pano_core::Status;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[path = "grid_sample_custom_op.rs"]
mod imp;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[path = "custom_ops_unavailable.rs"]
mod imp;

/// 自定义算子的类型名，必须与模型导出时声明的类型名一致；对不上时 run 会失败，失败
/// 信息里有这个名字。
pub const GRID_SAMPLE_CUSTOM_OP_TYPE: &str = "cstGridSample";

/// 填充模式在算子属性里的整数编码：零填充。与
/// [`pano_provider_host::GridSamplePadding`] 同序。为什么是整数而不是 ONNX 的
/// `padding_mode` 字符串：`rknn_custom_op_get_op_attr` 给出的是 `rknn_tensor_type` +
/// 定长数组，那里没有字符串这一种。
pub const GRID_SAMPLE_PADDING_ZEROS: i64 = 0;
/// 填充模式：夹到边缘。
pub const GRID_SAMPLE_PADDING_BORDER: i64 = 1;
/// 填充模式：镜像折回。
pub const GRID_SAMPLE_PADDING_REFLECTION: i64 = 2;

/// 在一个**已经 init 过**的 context 上注册 `cstGridSample`。
///
/// `context_handle` 是 `rknn_context` 的整数值：厂商的类型不出现在公开接口里，使用方不
/// 必能找到 RKNN 的 SDK。
///
/// # Errors
///
/// 句柄为 0 时返回 [`pano_core::ErrorCode::InvalidArgument`]；注册失败或没有 RKNN
/// 运行时的平台上返回 [`pano_core::ErrorCode::Unsupported`]——那是一个结果，不是链接期
/// 的失败。
pub fn register_grid_sample_custom_op(context_handle: u64) -> Status {
    imp::register_grid_sample_custom_op(context_handle)
}

/// 注册回调实际被调用过多少次。**测试需要它**：一个"跑通了"的模型无法区分"自定义算子
/// 算对了"与"这一步被换成了别的实现"，而这个计数能。进程内累计。
#[must_use]
pub fn grid_sample_custom_op_invocations() -> usize {
    imp::grid_sample_custom_op_invocations()
}
