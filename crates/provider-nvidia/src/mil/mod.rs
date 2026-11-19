// SPDX-License-Identifier: LicenseRef-Proprietary

//! Core ML MIL 图在 CUDA 上的执行。
//!
//! # 它执行的是什么
//!
//! `.mlmodelc/model.mil` 是 Core ML 编译后的 **MIL 文本程序**：一条 SSA 形式的算子
//! 序列，权重以 `BLOBFILE(offset)` 引用 `weights/weight.bin`。这里的解析器逐条读那份
//! 文本（[`parse`]），执行器把每个算子映射到 `kernels/mil.cu` 里的一个 CUDA kernel
//! （[`exec`]）。**图与权重都来自模型包本身**——不是重新实现的网络，也不是转换到
//! 别的格式：Mac 上 Core ML 跑的是这份文件，这里跑的也是这份文件。
//!
//! # 为什么走 PTX 而不是 cubin
//!
//! kernel 库离线编到 **PTX**（`compute_75`），运行时由驱动的 JIT
//! （`libnvidia-ptxjitcompiler`，随驱动分发）编到本机 SM。DJI 的 `.trt` 引擎只带
//! SM80/86/89/90 的 cubin，在 Turing 上反序列化失败；PTX 这条路没有那个限制。
//!
//! # 数值
//!
//! fp16 张量以 `__half` 存储、float 累加——与 Core ML GPU/ANE 的 fp16 存储语义一致。
//! 逐算子的求值顺序在 kernel 里固定，但驱动 JIT 的指令调度与 Apple GPU 不同，
//! 允许最低有效位级别的差异；这与本仓库其余 GPU 路径的立场相同。
//!
//! # 平台
//!
//! 解析器在所有平台编译（纯文本处理）；执行器需要 CUDA。没有驱动的机器上
//! [`exec::MilProgram::load`] 如实返回 unsupported。

pub mod exec;
pub mod parse;

pub use exec::{MilProgram, MilTensor};
pub use parse::{MilAttr, MilDType, MilData, MilGraph, MilOp, MilValue, parse_mil};
