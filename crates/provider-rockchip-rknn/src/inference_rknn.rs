// SPDX-License-Identifier: LicenseRef-Proprietary

//! 链接 librknnrt 的推理会话。
//!
//! 这份实现刻意**不包装**遗留的 `ordinary_rknn`：那份把模型标识、遗留的输出类型、三种
//! 输入模式（fp32 / native fp16 / GPU DMA）和环境变量开关绑在一起，而这一层要的只是
//! "按契约跑一次模型"。

use core::ffi::{c_int, c_void};

use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_rockchip::rknn;

use super::RknnModelShape;
use crate::custom_ops::register_grid_sample_custom_op;
use crate::rknn_handle::{Context, SUCC, failure, terminated_name};

/// 构建时是否链接了 RKNN 运行时。
pub(super) const LINKED: bool = true;

pub(super) fn rknn_available() -> bool {
    // 库在不在与驱动能不能用是两件事，只有问它才知道。
    let mut probe: rknn::rknn_context = 0;
    let mut empty = 0u8;
    // SAFETY: 出参是本地变量的地址；model 指向一个本地字节、长度为 0；extend 传空。
    let code = unsafe {
        rknn::rknn_init(
            &raw mut probe,
            (&raw mut empty).cast::<c_void>(),
            0,
            0,
            core::ptr::null_mut(),
        )
    };
    if code == SUCC {
        // SAFETY: probe 来自刚才成功的 rknn_init，这里是唯一一次销毁。
        unsafe { rknn::rknn_destroy(probe) };
        return true;
    }
    // 参数错 / 模型错说明库确实加载了、只是这次调用不合法——那正说明运行时可用。
    code == rknn::RKNN_ERR_PARAM_INVALID || code == rknn::RKNN_ERR_MODEL_INVALID
}

fn invalid_model(what: &str) -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::InvalidFormat,
        format!("RKNN 模型不满足这个 provider 的要求：{what}"),
    )
}

/// 量化元数据是否等价于"没量化"。
///
/// RKNN 2.3.2 对 `do_quantization=False` 的模型也可能报 AFFINE，但带的是恒等参数。只接受
/// 那个恒等；真正带量化参数的张量拒掉——这一层不做反量化。
fn unquantized(attr: &rknn::rknn_tensor_attr) -> bool {
    attr.qnt_type == rknn::_rknn_tensor_qnt_type::RKNN_TENSOR_QNT_NONE
        || (attr.qnt_type == rknn::_rknn_tensor_qnt_type::RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC
            && attr.zp == 0
            && attr.scale == 1.0)
}

fn dimension(attr: &rknn::rknn_tensor_attr, index: usize) -> u32 {
    attr.dims.get(index).copied().unwrap_or(0)
}

/// 按名字定槽位，不按下标。
fn slot_for(name: &str, names: [&str; 2]) -> Option<usize> {
    names.iter().position(|candidate| *candidate == name)
}

/// 链接了 RKNN 的推理会话。
pub(super) struct Session {
    context: Context,
    input_index: [u32; 2],
    output_index: [u32; 2],
    /// 每路输入在模型里声明的布局。**按它给**，不要统一成 NCHW：带融合归一化的模型会
    /// 拒绝运行时的布局转换，而 `rknn_inputs_set` 仍然返回成功。
    input_format: [rknn::rknn_tensor_format; 2],
    input_host: [Vec<f32>; 2],
    /// 输出按**半精度位型**接回来，不是 float。见 `run` 里的说明。
    output_host: [Vec<u16>; 2],
    input_elements: usize,
    output_elements: usize,
}

impl Session {
    pub(super) fn open(model: Vec<u8>) -> Result<(Self, RknnModelShape, &'static str)> {
        let context = Context::init(model).map_err(|code| failure("init", code))?;

        // 自定义算子**无条件注册**，不看模型里有没有用到它。
        //
        // 这不是猜的：`provider.rockchip.grid_sample_custom_op` 顺带量了"在不含
        // `cstGridSample` 的模型上注册会不会被拒"，板子上的答案是**接受**。所以这里不需要
        // 先问模型用了哪些算子——而"按需注册"反而要引入一次类型名的匹配，那一处写错的
        // 后果是 run 时才失败。
        register_grid_sample_custom_op(context.handle())?;

        // 三核优先；要不到就退到 AUTO。**退了要说出来**——单核片子上的性能差异看起来会
        // 像是模型变慢了，而不是像"这台机器只有一个核"。
        let mut core_mask = "0_1_2";
        if context.set_core_mask(rknn::_rknn_core_mask::RKNN_NPU_CORE_0_1_2) != SUCC {
            core_mask = "auto";
            let code = context.set_core_mask(rknn::_rknn_core_mask::RKNN_NPU_CORE_AUTO);
            if code != SUCC {
                return Err(failure("core mask", code));
            }
        }

        let counts = context
            .query_counts()
            .map_err(|code| failure("in/out num query", code))?;
        if counts.n_input != 2 || counts.n_output != 2 {
            return Err(invalid_model("必须是两进两出"));
        }

        // ## 按名字定槽位，不按下标
        //
        // 哪一路是"第一条带"决定了流场的方向。下标顺序在不同的转换工具下会变，而接反了
        // **不会报错**，只会让后续融合把两个方向弄颠倒。所以张量名是这个 provider 对
        // .rknn 文件的要求之一：没有 in0/in1/out0/out1 就在 create() 拒掉，而不是在第一
        // 帧默默接反。
        let mut shape = RknnModelShape::default();
        let mut input_index = [0u32; 2];
        let mut output_index = [0u32; 2];
        let mut input_format = [rknn::_rknn_tensor_format::RKNN_TENSOR_NCHW; 2];
        let mut input_elements = 0usize;
        let mut output_elements = 0usize;
        let mut found_input = [false; 2];
        for index in 0..2u32 {
            let attr = context
                .query_attr(rknn::_rknn_query_cmd::RKNN_QUERY_INPUT_ATTR, index)
                .map_err(|code| failure("input attr query", code))?;
            let name = terminated_name(&attr.name).filter(|_| attr.index == index);
            let Some(name) = name else {
                return Err(invalid_model("输入张量的下标或名字不合法"));
            };
            let slot = slot_for(&name, ["in0", "in1"]).filter(|&slot| !found_input[slot]);
            let Some(slot) = slot else {
                return Err(invalid_model("输入张量必须恰好叫 in0 与 in1"));
            };
            if attr.n_dims != 4 || dimension(&attr, 0) != 1 {
                return Err(invalid_model("输入张量必须是 batch 为 1 的四维张量"));
            }
            let (width, height) = if attr.fmt == rknn::_rknn_tensor_format::RKNN_TENSOR_NHWC {
                if dimension(&attr, 3) != 3 {
                    return Err(invalid_model("输入必须是 3 通道"));
                }
                (dimension(&attr, 2), dimension(&attr, 1))
            } else if attr.fmt == rknn::_rknn_tensor_format::RKNN_TENSOR_NCHW {
                if dimension(&attr, 1) != 3 {
                    return Err(invalid_model("输入必须是 3 通道"));
                }
                (dimension(&attr, 3), dimension(&attr, 2))
            } else {
                return Err(invalid_model("输入张量的布局既不是 NHWC 也不是 NCHW"));
            };
            let elements = 3 * height as usize * width as usize;
            if width == 0 || height == 0 || attr.n_elems as usize != elements {
                return Err(invalid_model("输入张量的几何与它声明的维度不符"));
            }
            if attr.type_ != rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT16
                || !unquantized(&attr)
                || attr.size as usize != elements * 2
            {
                return Err(invalid_model("输入张量必须是未量化的 FP16"));
            }
            if slot == 0 {
                shape.input_width = width;
                shape.input_height = height;
                input_elements = elements;
            } else if width != shape.input_width || height != shape.input_height {
                // 两条带尺寸不同的模型这一层不接：`InferenceRequest` 只有一个 `input`
                // 描述符，接了就等于其中一条带的形状无法表达。
                return Err(invalid_model("两路输入的几何必须相同"));
            }
            found_input[slot] = true;
            input_index[slot] = index;
            input_format[slot] = attr.fmt;
        }

        let mut found_output = [false; 2];
        for index in 0..2u32 {
            let attr = context
                .query_attr(rknn::_rknn_query_cmd::RKNN_QUERY_OUTPUT_ATTR, index)
                .map_err(|code| failure("output attr query", code))?;
            let name = terminated_name(&attr.name).filter(|_| attr.index == index);
            let Some(name) = name else {
                return Err(invalid_model("输出张量的下标或名字不合法"));
            };
            let slot = slot_for(&name, ["out0", "out1"]).filter(|&slot| !found_output[slot]);
            let Some(slot) = slot else {
                return Err(invalid_model("输出张量必须恰好叫 out0 与 out1"));
            };
            // 输出只接 NCHW：`convertFlow` 那一侧要的是 2 分量流场，而 NHWC 的 2 通道输出
            // 与 NCHW 的字节序完全不同。
            if attr.fmt != rknn::_rknn_tensor_format::RKNN_TENSOR_NCHW
                || attr.n_dims != 4
                || dimension(&attr, 0) != 1
                || dimension(&attr, 1) != 2
            {
                return Err(invalid_model("输出必须是 NCHW 的 2 通道张量"));
            }
            let height = dimension(&attr, 2);
            let width = dimension(&attr, 3);
            let elements = 2 * height as usize * width as usize;
            if width == 0 || height == 0 || attr.n_elems as usize != elements {
                return Err(invalid_model("输出张量的几何与它声明的维度不符"));
            }
            if attr.type_ != rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT16
                || !unquantized(&attr)
                || attr.size as usize != elements * 2
            {
                return Err(invalid_model("输出张量必须是未量化的 FP16"));
            }
            if slot == 0 {
                shape.output_width = width;
                shape.output_height = height;
                output_elements = elements;
            } else if width != shape.output_width || height != shape.output_height {
                return Err(invalid_model("两路输出的几何必须相同"));
            }
            found_output[slot] = true;
            output_index[slot] = index;
        }

        let session = Self {
            context,
            input_index,
            output_index,
            input_format,
            input_host: [vec![0.0; input_elements], vec![0.0; input_elements]],
            output_host: [vec![0; output_elements], vec![0; output_elements]],
            input_elements,
            output_elements,
        };
        Ok((session, shape, core_mask))
    }

    pub(super) fn input_nhwc(&self, slot: usize) -> bool {
        self.input_format.get(slot).copied() == Some(rknn::_rknn_tensor_format::RKNN_TENSOR_NHWC)
    }

    pub(super) fn input_elements(&self) -> usize {
        self.input_elements
    }

    pub(super) fn input_buffer(&mut self, slot: usize) -> &mut [f32] {
        self.input_host
            .get_mut(slot)
            .map(Vec::as_mut_slice)
            .unwrap_or_default()
    }

    pub(super) fn output(&self, slot: usize) -> &[u16] {
        self.output_host
            .get(slot)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    pub(super) fn run(&mut self) -> Result<()> {
        // 数组按张量下标摆位，每项也带自己的 index：两者不一致时运行时以哪个为准没有文档
        // 保证，所以两边都对。
        let mut tensors = [rknn::rknn_input::default(); 2];
        for slot in 0..2 {
            let index = self.input_index[slot];
            let Some(tensor) = tensors.get_mut(index as usize) else {
                return Err(invalid_model("输入张量的下标越界"));
            };
            let buffer = &mut self.input_host[slot];
            tensor.index = index;
            tensor.buf = buffer.as_mut_ptr().cast::<c_void>();
            tensor.size = (buffer.len() * size_of::<f32>()) as u32;
            tensor.type_ = rknn::_rknn_tensor_type::RKNN_TENSOR_FLOAT32;
            tensor.fmt = self.input_format[slot];
            // **保留模型里融合的输入归一化。** 喂的是 [0,255] 的原始像素值，均值/方差由
            // 编译进模型的那一层做——pass_through=1 会把这一层跳过，而那不会报错，只会让
            // 模型吃到没归一化的输入。
            tensor.pass_through = 0;
        }
        // SAFETY: 每一项的 buf 指向 input_host 里对应的 Vec，大小正是 size 字节；这些 Vec
        // 在调用期间不被移动或修改。
        let code = unsafe { self.context.inputs_set(&mut tensors) };
        if code != SUCC {
            return Err(failure("inputs_set", code));
        }
        let code = self.context.run();
        if code != SUCC {
            return Err(failure("run", code));
        }

        // ## 输出按半精度位型接回来
        //
        // `want_float = 1` 也能工作（量过：两种取法给出逐位相同的结果）。这里用
        // `want_float = 0` 是为了与被替换的遗留实现走**同一条取法**——等价性对照要证明的
        // 就是"换了适配器结果不变"，取法不同会让那条对照多一个变量。顺带也省掉一次
        // FP16 → FP32 → 存储的往返。
        let expected_size = (self.output_elements * size_of::<u16>()) as u32;
        let mut results = [rknn::rknn_output::default(); 2];
        for slot in 0..2 {
            let index = self.output_index[slot];
            let Some(result) = results.get_mut(index as usize) else {
                return Err(invalid_model("输出张量的下标越界"));
            };
            result.index = index;
            result.is_prealloc = 1;
            result.want_float = 0;
            result.buf = self.output_host[slot].as_mut_ptr().cast::<c_void>();
            result.size = expected_size;
        }
        // SAFETY: 两项都是预分配：buf 指向 output_host 里对应的 Vec，大小正是 size 字节，
        // 调用期间不被移动或读取。
        let code = unsafe { self.context.outputs_get(&mut results) };
        if code != SUCC {
            return Err(failure("outputs_get", code));
        }
        // 预分配的缓冲被运行时换掉时，继续读 output_host 就是读上一帧。
        let replaced = (0..2).any(|slot| {
            let index = self.output_index[slot] as usize;
            results.get(index).is_none_or(|result| {
                result.buf.cast_const() != self.output_host[slot].as_ptr().cast::<c_void>()
                    || result.size != expected_size
            })
        });
        // 每一条返回都要先归还输出缓冲。漏掉不会报错，只会让 RKNN 的内部缓冲一直挂着，
        // 慢慢耗尽。数据已经在 output_host 里，归还在发布之前进行。
        let released: c_int = self.context.outputs_release(&mut results);
        if replaced {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidFormat,
                "RKNN 返回了另一块输出缓冲",
            ));
        }
        if released != SUCC {
            return Err(failure("outputs_release", released));
        }
        Ok(())
    }
}
