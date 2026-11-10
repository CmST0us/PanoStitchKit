// SPDX-License-Identifier: LicenseRef-Proprietary

//! RKNN 原生对象的安全封装。只在链接 librknnrt 的平台编译。

use core::ffi::{c_char, c_int, c_void};

use pano_core::{Error, ErrorCode, domain};
use pano_sys_rockchip::rknn;

/// `RKNN_SUCC`。绑定里它是 `u32`，而函数返回 `c_int`。
pub(crate) const SUCC: c_int = 0;

/// 一次 RKNN 调用失败。
pub(crate) fn failure(operation: &str, code: c_int) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::IoError,
        format!("RKNN {operation} 失败：{code}"),
    )
}

/// 定长 `c_char` 数组里以 NUL 结尾的名字。
///
/// 数组是定长的，运行时没填满时按 C 字符串去比会读过界——没有终止符时返回 `None`，
/// 这条检查在任何比较之前。
pub(crate) fn terminated_name(name: &[c_char]) -> Option<String> {
    let bytes: Vec<u8> = name
        .iter()
        .map(|&character| character.to_ne_bytes()[0])
        .collect();
    let end = bytes.iter().position(|&byte| byte == 0)?;
    Some(String::from_utf8_lossy(bytes.get(..end)?).into_owned())
}

/// 一个 RKNN context，以及它要求活到销毁为止的模型缓冲。
///
/// # Invariants
///
/// `handle` 由一次成功的 `rknn_init` 创建、由本对象独占；`model` 是那次 `rknn_init` 读的
/// 缓冲，在 `handle` 销毁之前不被移动或释放。
pub(crate) struct Context {
    handle: rknn::rknn_context,
    /// 模型缓冲要活到 context 销毁为止。`Vec` 的堆内存不随结构体移动。
    _model: Vec<u8>,
}

impl Context {
    /// `rknn_init`。失败时返回 RKNN 的错误码。
    pub(crate) fn init(mut model: Vec<u8>) -> Result<Self, c_int> {
        let size = u32::try_from(model.len()).map_err(|_| rknn::RKNN_ERR_MODEL_INVALID)?;
        let mut handle: rknn::rknn_context = 0;
        // SAFETY: 出参是本地变量的地址；model 指向 size 个有效字节，并移进返回的
        // Context，在 rknn_destroy 之前一直有效；extend 传空表示不用扩展参数。
        let code = unsafe {
            rknn::rknn_init(
                &raw mut handle,
                model.as_mut_ptr().cast::<c_void>(),
                size,
                0,
                core::ptr::null_mut(),
            )
        };
        if code != SUCC {
            return Err(code);
        }
        // INVARIANT: handle 来自刚才成功的 rknn_init，model 与它一起移交。
        Ok(Self {
            handle,
            _model: model,
        })
    }

    /// 原始句柄。
    pub(crate) fn handle(&self) -> rknn::rknn_context {
        self.handle
    }

    /// `rknn_set_core_mask`。
    pub(crate) fn set_core_mask(&self, mask: rknn::rknn_core_mask) -> c_int {
        // SAFETY: 按类型不变量，handle 有效。
        unsafe { rknn::rknn_set_core_mask(self.handle, mask) }
    }

    /// `rknn_query(RKNN_QUERY_IN_OUT_NUM)`。
    pub(crate) fn query_counts(&self) -> Result<rknn::rknn_input_output_num, c_int> {
        let mut counts = rknn::rknn_input_output_num::default();
        // SAFETY: handle 有效（类型不变量）；info 指向一个大小为 size 的本地结构。
        let code = unsafe {
            rknn::rknn_query(
                self.handle,
                rknn::_rknn_query_cmd::RKNN_QUERY_IN_OUT_NUM,
                (&raw mut counts).cast::<c_void>(),
                size_of::<rknn::rknn_input_output_num>() as u32,
            )
        };
        if code == SUCC { Ok(counts) } else { Err(code) }
    }

    /// `rknn_query(RKNN_QUERY_INPUT_ATTR / RKNN_QUERY_OUTPUT_ATTR)`。
    pub(crate) fn query_attr(
        &self,
        command: rknn::rknn_query_cmd,
        index: u32,
    ) -> Result<rknn::rknn_tensor_attr, c_int> {
        let mut attr = rknn::rknn_tensor_attr {
            index,
            ..rknn::rknn_tensor_attr::default()
        };
        // SAFETY: handle 有效（类型不变量）；info 指向一个大小为 size 的本地结构。
        let code = unsafe {
            rknn::rknn_query(
                self.handle,
                command,
                (&raw mut attr).cast::<c_void>(),
                size_of::<rknn::rknn_tensor_attr>() as u32,
            )
        };
        if code == SUCC { Ok(attr) } else { Err(code) }
    }

    /// `rknn_inputs_set`。
    ///
    /// # Safety
    ///
    /// 每一项的 `buf` 必须指向至少 `size` 字节的有效内存，并在调用期间有效。
    pub(crate) unsafe fn inputs_set(&self, inputs: &mut [rknn::rknn_input]) -> c_int {
        let Ok(count) = u32::try_from(inputs.len()) else {
            return rknn::RKNN_ERR_PARAM_INVALID;
        };
        // SAFETY: handle 有效（类型不变量）；inputs 是 count 个元素的数组；buf 的要求由
        // 调用方按本函数的安全约定保证。
        unsafe { rknn::rknn_inputs_set(self.handle, count, inputs.as_mut_ptr()) }
    }

    /// `rknn_run`，同步执行。
    pub(crate) fn run(&self) -> c_int {
        // SAFETY: handle 有效（类型不变量）；extend 传空表示同步执行、不用扩展参数。
        unsafe { rknn::rknn_run(self.handle, core::ptr::null_mut()) }
    }

    /// `rknn_outputs_get`。
    ///
    /// # Safety
    ///
    /// `is_prealloc` 为 1 的项，`buf` 必须指向至少 `size` 字节的可写内存，并在调用期间
    /// 有效。
    pub(crate) unsafe fn outputs_get(&self, outputs: &mut [rknn::rknn_output]) -> c_int {
        let Ok(count) = u32::try_from(outputs.len()) else {
            return rknn::RKNN_ERR_PARAM_INVALID;
        };
        // SAFETY: handle 有效（类型不变量）；outputs 是 count 个元素的数组；预分配缓冲的
        // 要求由调用方按本函数的安全约定保证；extend 传空。
        unsafe {
            rknn::rknn_outputs_get(
                self.handle,
                count,
                outputs.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        }
    }

    /// `rknn_outputs_release`。
    pub(crate) fn outputs_release(&self, outputs: &mut [rknn::rknn_output]) -> c_int {
        let Ok(count) = u32::try_from(outputs.len()) else {
            return rknn::RKNN_ERR_PARAM_INVALID;
        };
        // SAFETY: handle 有效（类型不变量）；outputs 是同一组刚由 rknn_outputs_get 填过的
        // 描述。
        unsafe { rknn::rknn_outputs_release(self.handle, count, outputs.as_mut_ptr()) }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量，handle 由本对象独占，这里是唯一一次销毁；模型缓冲在这之后
        // 才随字段释放。
        unsafe { rknn::rknn_destroy(self.handle) };
    }
}
