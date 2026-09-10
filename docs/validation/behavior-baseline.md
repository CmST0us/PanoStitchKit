# 行为基线（P0）

> 基线提交：`6debe9c`（2026-09-10）。对应 [ROADMAP](../ROADMAP.md) P0 第 2 项与执行规则 R-A：
> **任何模块拆分之前，被移动代码的数值行为必须已被固定证据锁住。**
>
> 本文只记录**已经实测**的范围。未跑过的组合不出现在这里，也不因架构更换自动变成已验证。

## 1. 数值行为锁在哪里

重构期间保护数值行为的不是文档，而是三层可执行证据：

| 层 | 位置 | 数量 | 作用 |
| --- | --- | --- | --- |
| 纯数学 fixture → golden | `tests/fixtures/` | 139 个头文件，约 1.0 MB | 把单个 stage 的输入与期望输出固定为源码内常量，不依赖外部素材 |
| Apple 逐位参考用例 | CTest label `apple-reference` | 7 组 | 直接对照 Apple 原版捕获的哈希 |
| 端到端导出 | `pano-stitch` 全片导出 + SHA-256 | 见第 3 节 | 覆盖解码、配对、调度、编码、封装的完整链 |

`apple-reference` 的七组是：`compensation_alpha`、`compensation_curve`、
`compensation_frame`、`compensation_gains`、`compensation_postprocess`、
`dynamic_seam_1211`、`edge_compensation`。它们在 Apple 上默认运行；Linux 需显式
`-DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON` 并按 label 选择。

## 2. 本次记录（P0 完成时）

平台：macOS 26.5 / arm64 / Apple clang，preset `macos-dev`。

```
cmake --preset macos-dev
cmake --build --preset macos-dev --parallel 8
ctest --preset macos-dev
```

结果：**64 项全部通过**，其中 3 项按平台跳过
（`gpu_compute`、`gpu_p010`、`high_capacity_cpu_scope`）。
64 = 60 项 SDK 回归 + `cli.help` / `cli.resources` / `package.relocation`
+ 新增的 `research.dji_hosts` 契约测试。

产品闭包审计（preset `macos`，harness 默认 OFF）：

```
nm -u build/macos/lib/libpanostitchkit.a | grep -cE 'ML_ImageStitcher|EisInit'   # 0
strings build/macos/lib/libpanostitchkit.a | grep -cE 'PanoPreview|DualStitcher' # 0
tools/dev/check-boundaries.sh --all --build-dir build/macos                      # PASS
```

安装的公共头由 64 个减为 57 个；安装清单不含 `research/`。

## 3. 已继承的端到端结论（未在本轮重跑）

这些是重构开始前已经取得的结果，作为迁移期的对照目标。它们的**范围就是范围**，
不能外推：

| 路径 | 结论 | 明确不包含 |
| --- | --- | --- |
| Linux RK3588 / 455 帧 OSV | 源码构建与移动后的安装包导出同一素材，两个 MP4 的 SHA-256 完全相同；3840×1920 HEVC 8-bit + 427 个 AAC 包 | 实时、Main10、整链零拷贝、与原版逐位相同 |
| Linux RK3588 常规测试 | 42 项通过 | 七组 `apple-reference` 在 Linux 上仍有既有差异，见下 |
| macOS 安装迁移 | Ninja / Make / Xcode Debug+Release 均构建通过；移动后的 Release 包成功导出 16 帧 7680×3840 HEVC Main10 | 全素材、全配置的长序列 |
| macOS OQ102 普通 NN | 单份 455 帧素材两路输入与最终 RGBA16Float 摘要全部相同 | 所有固件、模式、帧率及 OQ102 高精度 |
| macOS OQ101 普通 NN | 6,606 帧对照 | **仍有 3 帧跨次差异未归因** |
| macOS 高精度 | 共同完成 3,274 帧一致后停止 | 完整长序列 |

## 4. 冻结的已知差异

以下差异在重构期间保持**冻结记录**状态（ROADMAP D-5）：重构不得让它扩大，
也不得在结构变更中"顺手"修复，否则两者都无法验收。

1. **Linux 七组数值差异**：`compensation_alpha`、`compensation_curve`、
   `compensation_frame`、`compensation_gains`、`compensation_postprocess`、
   `dynamic_seam_1211`、`edge_compensation` 在 Ubuntu 24.04 / GCC 13.3 的
   RK3588 上与 Apple 参考值不同。整理前后差异一致，属于既有差异而非新引入。
2. **OQ101 三帧跨次差异**：普通 NN 6,606 帧对照中未归因。
3. **高精度长序列**：3,274 帧后停止，未覆盖完整素材。

## 5. 无法重建的资产

这些资产没有可复现的生成链，删除即永久丢失，迁移时必须整体保留：

| 资产 | 位置 | 说明 |
| --- | --- | --- |
| 提取的 DJI 算法资源 | `resources/dji-studio/1.2.11-build28782/` | 模型权重、remap 表、标定、遮罩；由 SHA256SUMS 锁定 |
| 转换后的推理模型 | `resources/models/` | `ordinary-fp16.rknn`、`ordinary-static-fused.mnn`，有 SHA256SUMS |
| 内嵌模型图 | `src/*_model_data.inc`、`src/high_precision_post_resources.inc` | 暂无可复现的生成器，按固定源资产审计，不直接删除 |
| golden 头文件 | `tests/fixtures/` | 部分捕获自 Apple 原版，无法在非 Apple 环境重建 |
| Rockchip 用户态运行库 | `third_party/rockchip/` | 有 `provenance.json` 与 SHA256SUMS |

## 6. 复现命令

```sh
# macOS 全量回归（含 harness 契约测试）
cmake --preset macos-dev -DPANOSTITCHKIT_BUILD_DJI_HOST_HARNESS=ON
cmake --build --preset macos-dev --parallel 8
ctest --preset macos-dev

# 只跑 Apple 逐位参考
ctest --test-dir build/macos-dev -L apple-reference --output-on-failure

# Linux RK3588 上执行同一组逐位对照
cmake --preset linux-rk3588 -DPANOSTITCHKIT_BUILD_TESTS=ON \
  -DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON
ctest --test-dir build/linux-rk3588 -L apple-reference --output-on-failure

# 产品边界
tools/dev/check-boundaries.sh --all
python3 tools/dev/asset_inventory.py --check
```
