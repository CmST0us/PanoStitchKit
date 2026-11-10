// SPDX-License-Identifier: LicenseRef-Proprietary

//! 链接 librknnrt 的张量会话设备侧。

use core::ffi::c_void;

use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_sys_rockchip::rknn;

use super::RknnTensorInfo;
use crate::custom_ops::register_grid_sample_custom_op;
use crate::rknn_handle::{Context, SUCC, failure, terminated_name};

/// 构建时是否链接了 RKNN 运行时。
pub(super) const LINKED: bool = true;

fn bad_model(what: &str) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InvalidFormat,
        format!("RKNN 模型不满足这一层的要求：{what}"),
    )
}

/// 逻辑形状：4 维且产物里是 NHWC 时，`[N,H,W,C]` 还原成 `[N,C,H,W]`。尾部的零维要丢掉
/// ——标量输入在产物里是 `dims=[1,0,0,0]`，照抄会得到 0 个元素。
fn describe(attr: &rknn::rknn_tensor_attr, name: String) -> RknnTensorInfo {
    let mut dims: Vec<usize> = attr
        .dims
        .iter()
        .take(attr.n_dims as usize)
        .map(|&value| value as usize)
        .collect();
    while dims.len() > 1 && dims.last() == Some(&0) {
        dims.pop();
    }
    let mut info = RknnTensorInfo {
        name,
        shape: Vec::new(),
        elements: attr.n_elems as usize,
        packed_nhwc: false,
    };
    match *dims.as_slice() {
        [n, h, w, c] if attr.fmt == rknn::_rknn_tensor_format::RKNN_TENSOR_NHWC => {
            info.packed_nhwc = true;
            info.shape = vec![n, c, h, w];
        }
        _ => info.shape = dims,
    }
    info
}

/// 链接了 RKNN 的设备侧会话。
pub(super) struct Device {
    context: Context,
    input_format: Vec<rknn::rknn_tensor_format>,
}

impl Device {
    pub(super) fn open(model: Vec<u8>) -> Result<(Self, Vec<RknnTensorInfo>, Vec<RknnTensorInfo>)> {
        let context = Context::init(model).map_err(|code| failure("init", code))?;
        // 与 `RknnInference` 同一条理由：无条件注册（在不含该算子的模型上注册被接受，
        // 板子上量过），不需要先问模型用了哪些算子。
        register_grid_sample_custom_op(context.handle())?;
        let counts = context
            .query_counts()
            .map_err(|code| failure("in/out num query", code))?;
        if counts.n_input == 0 || counts.n_output == 0 {
            return Err(bad_model("至少要有一进一出"));
        }
        let mut inputs = Vec::with_capacity(counts.n_input as usize);
        let mut input_format = Vec::with_capacity(counts.n_input as usize);
        for index in 0..counts.n_input {
            let attr = context
                .query_attr(rknn::_rknn_query_cmd::RKNN_QUERY_INPUT_ATTR, index)
                .map_err(|code| failure("input attr query", code))?;
            let Some(name) = terminated_name(&attr.name) else {
                return Err(bad_model("输入张量的名字没有终止符"));
            };
            inputs.push(describe(&attr, name));
            input_format.push(attr.fmt);
        }
        let mut outputs = Vec::with_capacity(counts.n_output as usize);
        for index in 0..counts.n_output {
            let attr = context
                .query_attr(rknn::_rknn_query_cmd::RKNN_QUERY_OUTPUT_ATTR, index)
                .map_err(|code| failure("output attr query", code))?;
            let Some(name) = terminated_name(&attr.name) else {
                return Err(bad_model("输出张量的名字没有终止符"));
            };
            outputs.push(describe(&attr, name));
        }
        Ok((
            Self {
                context,
                input_format,
            },
            inputs,
            outputs,
        ))
    }

    /// `inputs` 已按产物声明的布局排好；`outputs` 按元素数预分配。
    pub(super) fn run(&mut self, inputs: &mut [Vec<f32>], outputs: &mut [Vec<f32>]) -> Status {
        let mut tensors: Vec<rknn::rknn_input> = inputs
            .iter_mut()
            .zip(&self.input_format)
            .enumerate()
            .map(|(index, (staging, &fmt))| rknn::rknn_input {
                index: index as u32,
                buf: staging.as_mut_ptr().cast::<c_void>(),
                size: (staging.len() * size_of::<f32>()) as u32,
                type_: rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT32,
                // **按产物声明的布局报**，而字节已经按它排好了（见模块文档）。
                fmt,
                pass_through: 0,
            })
            .collect();
        // SAFETY: 每一项的 buf 指向 inputs 里对应的 Vec，大小正是 size 字节；这些 Vec 在
        // 调用期间不被移动或修改。
        let code = unsafe { self.context.inputs_set(&mut tensors) };
        if code != SUCC {
            return Err(failure("inputs_set", code));
        }
        let code = self.context.run();
        if code != SUCC {
            return Err(failure("run", code));
        }
        let mut results: Vec<rknn::rknn_output> = outputs
            .iter_mut()
            .enumerate()
            .map(|(index, raw)| rknn::rknn_output {
                index: index as u32,
                is_prealloc: 1,
                want_float: 1,
                buf: raw.as_mut_ptr().cast::<c_void>(),
                size: (raw.len() * size_of::<f32>()) as u32,
            })
            .collect();
        // SAFETY: 每一项都是预分配：buf 指向 outputs 里对应的 Vec，大小正是 size 字节，
        // 调用期间不被移动或读取。
        let code = unsafe { self.context.outputs_get(&mut results) };
        if code != SUCC {
            return Err(failure("outputs_get", code));
        }
        // 与遗留实现一致：归还的返回码不检查，数据已经在预分配的缓冲里。
        let _ = self.context.outputs_release(&mut results);
        Ok(())
    }
}
