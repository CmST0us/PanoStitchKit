# 独立 SDK：当前使用方式与验收范围

本页描述当前代码；历史恢复过程见 [研究记录](research-high-precision-source-1211.md)。
目标基准为 DJI Studio 1.2.11 build 28782。当前正式入口为
`DjiOq101Main10Stitcher`，面向 OQ101/Osmo 360 双路视频，默认采用源码
`source` 后端与系统 Metal。普通 NN、高精度 NN 和增稳均已接入该入口。
正式 source 路径不加载 DJI framework、dylib、派生 bundle 或私有 metallib。
模型权重、配置、标定和遮罩是独立数据资源，仍需随应用提供。

## 三项要求的当前证据

| 要求 | 实现与验证 | 范围与进度 |
| --- | --- | --- |
| 不安装 DJI Studio 也能运行 | 安装包移至仓库外，通过外部 CMake 工程导入；同时拒绝 Studio 与源码仓库读取，普通 NN/高精度加增稳均成功并与参考一致 | 当前验证平台为 macOS arm64 |
| 高精度拼接 | source HighPrecision 模型、时序、融合、补偿进入完整视频链；4K/6K 各两帧、8K 连续 16 帧与原版逐位一致 | 长序列共同完成 3,274 帧，摘要一致；随后停止，整段未验收 |
| NN 拼接并同时增稳 | source 普通 NN 与滚动快门网格、全局增稳组合；4K/6K 各两帧、8K 连续 16 帧与原版逐位一致 | 6,606 帧整段比较已结束，3 帧输出不一致，尚未通过 |

上述真实输入对照来自同一个 OSV 素材，不能据此宣称所有素材和配置已完成
1:1 验收。整段通过必须有原版和 SDK 的完整结束记录、完整输入/输出摘要，
且严格比较通过；中途帧一致不等于整段完成。本轮长序列对照已结束，当前
交付为验证版 SDK，严格的全面 1:1 结论仍未成立。

整段普通 NN 验证确认第 4,027–4,029 帧（从 0 编号）的输出摘要与原版
不同，其余帧输出及全部两路输入摘要一致；两侧渲染器与解码器均正常结束。
这项差异尚未解释：原版诊断重放捕获的这三帧与首次 SDK 输出完全相同，
却与首次原版不同。同一原版探针的 1,000 帧重复对照通过；更长重复对照
及 SDK 重放已停止，归因仍未确定。不能将短序列通过或不同运行间的吻合
视为完整 1:1 验收。

## 安装与集成

当前 NN/高精度正式计算后端为 macOS arm64 的 Core ML/Metal。构建需要
Xcode Metal 工具链、Python 3、Zlib；OSV/MP4 容器功能还需要 pkg-config
能够找到 FFmpeg 开发库。这些是系统或公开依赖，不来自 Studio 应用包。

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/sdk --target verify-dji-resources
cmake --build build/sdk -j 4
cmake --install build/sdk --prefix /absolute/path/PanoStitchKit
```

将外部工程的 `CMAKE_PREFIX_PATH` 设为安装目录，然后：

```cmake
find_package(PanoStitchKit CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE PanoStitchKit::panostitchkit)
```

安装目录可以整体移动。CMake 变量 `PanoStitchKit_RESOURCE_ROOT` 指向当前
安装目录内的 1.2.11 数据；将此路径通过应用自己的运行时配置传给
`DjiOq101Main10StitcherOptions::resource_root`。它不是固定的源码仓库路径。
如果配置 `PANOSTITCHKIT_INSTALL_RESOURCES=OFF`，调用方须另行提供完整数据。

库调用顺序：

1. 用 `readDjiVideoMetadata()` 读取原始 OSV 的标定、IMU 与帧时间信息。
2. 设置输入眼宽、高和输出宽、高，传入独立 `resource_root`。
   `ai_backend` 保持 `source`；高精度模式设置 `high_precision=true`。
3. 调用 `initialize(metadata, options)` 并检查返回状态。
4. 在同一实例按从 0 开始的连续索引调用 `processFrame()` 或
   `processGpuFrame()`，参数顺序为 slave、master；检查每帧返回状态。
   增稳包含在该流水线中，无需调用方再叠加一次。
5. 原生 GPU 导出使用 `processGpuFrameToEncoderP010()`，再交给编码器。

CPU 图像入口使用 RGBA16Float。GPU 输入可由 `MetalP010Session` 从
BT.709 limited P010 转换。最终输出是 2:1 全景；已直接对照的宽度为
3840、6000、7680。当前 NN 接缝由输入眼宽决定，不随最终输出视口缩小。
具体格式、所有权、同一 Metal device 和失败状态契约以公开头文件为准。

显式旧版 `mnn`/`studio` Host 入口保留用于历史研究，会加载私有实现；
它们不属于此处验证的独立 source 运行方式。

## 直接导出视频

安装默认包含已构建的 OSV 导出工具和 `share/PanoStitchKit/1.2.11-build28782`
资源。下例导出前 16 帧 8K Main10；普通 NN 去掉 `--high-precision`：

```sh
/absolute/path/PanoStitchKit/bin/pano_stitch_dji_osv_main10 \
  /path/to/input.OSV /path/to/output.mp4 --frames 16 --high-precision \
  --backend source \
  --resources /absolute/path/PanoStitchKit/share/PanoStitchKit/1.2.11-build28782
```

工具输出为视频轨，不复用音频。实际两种模式的 8K50 Main10 导出及独立
解码检查已通过。HEVC 压缩码流一致性与逐帧算法像素一致性是不同验收项；
当前没有宣称与 Studio 导出的压缩文件逐字节相同。
