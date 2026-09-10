# DJI Studio 对照 Host（研究用）

这些实现在运行期 `dlopen` **DJI Studio 自己的编译产物** —— `DualStitcher`、
`ml_fis`、`libdInfer`、`libMNN`、`openmcv2`，以及由 `PanoPreview` 可执行文件
派生的 `PanoPreview.full.bundle`。它们是数值对照 oracle，**不是产品能力**。

产品库 `panostitchkit` 不编译、不链接、不安装本目录的任何内容。

## 为什么迁到这里

项目的价值是**独立重实现** DJI Studio 的拼接管线。运行期调用 DJI 自己的
二进制不是重实现，只是包装。而这些 Host 在验证阶段仍然有用：它们能给出
逐位参考值。因此结论是隔离，不是删除。

对应 [ROADMAP](../../../docs/ROADMAP.md) P0 与架构文档的 ADR-002。

## 构建

```sh
cmake --preset macos-dev -DPANOSTITCHKIT_BUILD_DJI_HOST_HARNESS=ON
cmake --build --preset macos-dev --target psk_dji_host_harness psk_test_dji_hosts
./build/macos-dev/research/harness/dji-hosts/psk_test_dji_hosts
```

契约测试在没有 DJI Studio 的机器上也能跑：它们验证 Host 在缺依赖、尺寸不符
或未初始化时 fail-closed。真正产出对照数值需要本机安装对应版本的 DJI Studio
（1.1.45 build 26798），且资源树的 SHA-256 与 Host 内固定的指纹一致。

## 内容

| 文件 | Host | 对照目标 |
| --- | --- | --- |
| `src/pis_flow_ai_sep_host.cpp` | `DjiPisFlowAiSepHost` | 并行普通 AI 两阶段（method=1） |
| `src/pis_flow_ai_ab.cpp` | `DjiPisFlowAiAbHost` | 53.0.0 的 PISFlowAiAB |
| `src/pis_flow_ab_sep.cpp` | `DjiPisFlowAbSepHost` | 并行 dynamic 两阶段 |
| `src/traditional_compensation.cpp` | `DjiTraditionalCompensationHost` | 非并行 dynamic 与 ordinary AI 的完整 selector |
| `src/high_precision.cpp` | `DjiHighPrecisionHost` | ml_fis 的 StepA/StepB 内核 |
| `src/high_precision_compensation.cpp` | `DjiHighPrecisionCompensationHost` | 完整高精度补偿 selector |
| `src/high_precision_seams.cpp` | — | 上面两个 Host 的 seam 入口封装 |
| `src/raw_stitcher.cpp` | `DjiRawStitcherHost` | 四 seam RAW ABI |
| `src/dji_eis_runtime.cpp` | `DjiEisRuntimeHost` | PanoPreview 的 D/E 增稳数值 ABI |

## 已经失去的能力

产品的 `stitchExtractedDjiSeamsWithDjiStudioDispatch` 曾接收 Host 指针，
按 DJI 的 selector 逻辑把工作交给对应 Host。那些指针字段随本次迁移一起从
`DjiStudioStitchOptions` 移除，因此**“经由 dispatcher 调用 Host”的对照不再
可用**；直接调用 Host 的对照能力完整保留。

需要复原 selector 级对照时，应在本目录内实现一个 harness 侧 dispatcher，
而不是把 Host 指针放回产品契约。
