# 嵌入数据

C++ 实现以 `.inc` 形式嵌入的数据表与着色器原文，转换后放在这里，按使用它的 crate 分目录。

- 数据表：小端二进制，元素类型与顺序与 C++ 数组逐字节一致。用 `include_bytes!` 引入，加载时先校验长度（下表"字节数"），再按小端解码；不得用指针强转读取（`include_bytes!` 不保证对齐）。
- 着色器：原始字符串字面量 `R"DELIM(...)DELIM"` 括号之间的内容原样保存，用 `include_str!` 引入。

所有文件都已与 C++ 逐字节比对：把原始 `.inc` 直接 `#include` 进一个 C++20 小程序（clang++，LP64），按内存原样 `fwrite` 数组（结构体逐字段拷入清零缓冲以排除填充字节的不确定性；字符串按 `strlen` 写出；压缩表用 zlib `uncompress` 展开），输出与本目录文件 `cmp` 完全相同。

## 1. 文件清单

| 文件 | 来源 `.inc`（C++ 符号） | 元素类型 | 元素数 | 字节数 | SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| `provider-host/metal_integer_reciprocals.bin` | `platforms/providers/host/src/metal_integer_reciprocals.inc`（`metalIntegerReciprocal` 内的 `bits[]`） | `u32` LE（`f32` 位模式） | 16384 | 65536 | `941a6f9f9c6301360029ba9cbee1b765ddb484439aa468d4e77c049259481c94` |
| `provider-host/metal_reciprocal_corrections.bin` | `platforms/providers/host/src/metal_reciprocal_corrections.inc`（`corrections()` 内的 `compressed[]`，已展开） | `u8` | 2097152 | 2097152 | `1179295ab6d7e532ae566aa6bab2c8aac12a6a5b35250f1b305d387df14edde0` |
| `provider-host/metal_reciprocal_corrections.zlib` | 同上，未展开的 `compressed[]` 原样 | `u8`（zlib 流） | 105292 | 105292 | `06249b5126fe4b6c0397089de3e2b5f6183d3833057ce5fd6cf9e31ed93291a6` |
| `recipe-studio1211/ai_flow_model_parameters.bin` | `plugins/recipes/studio1211/src/ai_flow_model_data.inc`（`kPisFlowAiParameterBits`） | `u32` LE（`f32` 位模式） | 716076 | 2864304 | `ffeac4a6930658a4c6bebab3b24ccc7dbd83986086064f7fdbb31d8c4c1ec10b` |
| `recipe-studio1211/ai_flow_model_convs.bin` | 同上（`kPisFlowAiConvs`，`PisFlowAiEmbeddedConv`） | 88 字节记录，见 §2.1 | 79 | 6952 | `6e9808cb30d2f7ecbc68a32acf090e378545d72660bf77ad9f1ac071b8b64183` |
| `recipe-studio1211/nn_color_model_parameters.bin` | `plugins/recipes/studio1211/src/nn_color_model_data.inc`（`kNnColorParameterBits`） | `u32` LE（`f32` 位模式） | 49996 | 199984 | `e0afd5239e12cc148fce76213c9f94d06e2ab62d1c7a4e78b60bd1c6e8780a5a` |
| `recipe-studio1211/nn_color_model_convs.bin` | 同上（`kNnColorConvs`，`NnColorEmbeddedConv`） | 64 字节记录，见 §2.2 | 26 | 1664 | `71bf61ca790e7593343738460b932c311be89359890cb380b65a744ea8765205` |
| `recipe-studio1211/shaders/gles_statistics.glsl` | `plugins/recipes/studio1211/src/gles_statistics_shader.inc`（`kStatisticsShader`） | UTF-8 文本 | — | 6643 | `b9300ed75d264f8b886433b66a8b6f7414f013736bc77b83d0a0078034a7287b` |
| `recipe-studio1211/shaders/metal_compensation_statistics.metal` | `plugins/recipes/studio1211/src/metal_compensation_statistics.inc` | UTF-8 文本 | — | 8530 | `a3503ad15685d2292ff59dc3a2c39c7a8e98baac2f4d5a6c40f22b428f394a92` |
| `recipe-highprecision/shaders/flow_resample.mil` | `plugins/recipes/studio1211-highprecision/src/flow_resample_mil.inc`（`replacement`） | UTF-8 文本（Core ML MIL） | — | 43102 | `09d6500e2b4b75a47bd3fffe7c4beda44f7b4146ab9fd894de86b91e0e10a807` |

`plugins/recipes/studio1211/src/gles_statistics_reduction.inc` 是 C++ 代码片段（`GpuStatisticsFrame`），不是数据，随 `gles_compensation_statistics.cpp` 一起移植，不在此处。

## 2. 记录布局

两张卷积表都按 LP64 下的 C++ 结构体原样保存：`std::size_t` 为 `u64` LE，`std::int32_t` 为 `i32` LE，`bool` 为 `u8`（0 或 1），记录按 8 字节对齐，尾部填充为零。

### 2.1 `ai_flow_model_convs.bin`（每条 88 字节）

| 偏移 | 类型 | 字段 |
| ---: | --- | --- |
| 0 | `u64` | `operation` |
| 8 | `u64` | `weight_offset` |
| 16 | `u64` | `weight_count` |
| 24 | `u64` | `bias_offset` |
| 32 | `u64` | `bias_count` |
| 40 | `i32` ×11 | `input_count`、`output_count`、`kernel_x`、`kernel_y`、`pad_x`、`pad_y`、`stride_x`、`stride_y`、`dilate_x`、`dilate_y`、`group` |
| 84 | `u8` | `relu` |
| 85 | `u8` | `relu6` |
| 86 | 2 字节 | 填充（零） |

### 2.2 `nn_color_model_convs.bin`（每条 64 字节）

| 偏移 | 类型 | 字段 |
| ---: | --- | --- |
| 0 | `u64` | `weight_offset` |
| 8 | `u64` | `weight_count` |
| 16 | `u64` | `bias_offset` |
| 24 | `u64` | `bias_count` |
| 32 | `i32` ×7 | `input_count`、`output_count`、`kernel_x`、`kernel_y`、`pad_x`、`pad_y`、`group` |
| 60 | `u8` | `relu` |
| 61 | `u8` | `relu6` |
| 62 | 2 字节 | 填充（零） |

`weight_offset`、`bias_offset` 是对应 `*_parameters.bin` 中的元素下标（不是字节偏移）。

## 3. 加载约定

- 参数表：`include_bytes!` 后校验 `len == 元素数 * 4`，按 `u32::from_le_bytes` 逐项取出，再 `f32::from_bits`，与 C++ 的 `memcpy` 位转换等价。C++ 中的 `static_assert`（PISFlowAi 716076 个参数、79 个卷积；nn_color 26 个卷积；整数倒数 16384 项）在 Rust 中对应这里的长度校验。
- 卷积表：校验 `len == 记录数 * 记录字节数`，用 `chunks_exact` 按 §2 的偏移解码；`u64` 字段用 `usize::try_from` 转换。
- 倒数修正表：C++ 在首次使用时用 zlib 展开 `compressed[]`。工作区没有 zlib 依赖，Rust 直接引入已展开的 `metal_reciprocal_corrections.bin`（校验长度为 `1 << 21`），省去运行时解压；`.zlib` 文件只作为 C++ 数组的原样副本保留，供核对来源。
- 着色器：`include_str!`。`gles_statistics.glsl` 在 C++ 中于第一行之后插入 `#define STAT_MODE <n>` 再编译；`metal_compensation_statistics.metal` 在 C++ 中作为相邻字符串字面量拼接在 `metal_compensation.cpp` 内联 MSL 之后，Rust 侧需按同一顺序拼接；`flow_resample.mil` 是 `rewriteLargeFlowResamples` 的替换模板，其中 `PSK_*` 占位符由调用方替换。
