# 支持范围

| 能力 | macOS arm64 | Linux RK3588 |
| --- | --- | --- |
| 普通 PISFlowAB、补偿、增稳 | CPU + Metal | CPU + GLES |
| 显式 AI 光流 | Core ML + Metal | RKNN FP16 + GLES + CPU 时域处理 |
| 高精度 | 支持现有实现 | 正式 CLI 尚未支持 |
| 视频硬件解码 | VideoToolbox Main10 | MPP Main10 |
| 编码 | HEVC Main10 | HEVC Main / 8-bit |
| 音频 | 当前仅视频轨 | 支持标准 2-byte AAC-LC 配置的单/双声道包复制 |
| 默认输出 | 7680×3840 | 3840×1920 |

输入为带相机标定及 IMU 元数据的 OQ101/OQ102 OSV 双路 3840×3840 视频。
实际视频导出的可用格式还取决于设备编解码能力。普通 NN 的 OQ102 适配范围
不能代替所有机型、帧率、输入尺寸和高精度路径的验证。

算法基准为 DJI Studio 1.2.11。历史普通 NN 长序列对照有少量跨次差异尚未归因；
高精度长序列验证也尚未覆盖所有输入。因此当前不承诺所有平台逐像素 1:1。
Linux 的 RKNN/GLES 运算精度与 Apple 路径不同。工程整理和构建通过不改变这些边界。

Linux 默认接缝宽度 960，是已部署的性能配置；输出分辨率独立设置。
AFBC、INT8、GPU 直写 NPU、快速投影等实验选项保留显式选择，默认不启用，
实验产物不作为必需运行资源。INT8 需要调用者提供经过校准的模型。
当前没有跨所有输入的实时性能保证。

已保留的 `tests/` 是维护 SDK 行为所需的回归测试，固定参考数据放在
`tests/fixtures/`。硬件不可用的测试返回 77 并由 CTest 标记跳过。
一次性反编译探针、扫描脚本和原版 Host 对照工具不属于交付内容。

## 测试边界

macOS 常规测试包含 Apple 原版的逐位参考值。2026-09-10 在 Ubuntu 24.04 /
GCC 13.3 的 RK3588 设备对照整理前提交 `e779351`，以下七组参考用例在整理前后
均出现相同差异：compensation_alpha、compensation_curve、compensation_frame、
compensation_gains、compensation_postprocess、dynamic_seam_1211、edge_compensation。
这些既有数值差异尚未修复，不能报告为 Linux 原版精度通过。

这七组用例始终保留，在 Apple 上默认运行。Linux 要执行相同逐位对照，可显式启用：

```sh
cmake --preset linux-rk3588 -DPANOSTITCHKIT_BUILD_TESTS=ON \
  -DPANOSTITCHKIT_TEST_APPLE_REFERENCE=ON
cmake --build --preset linux-rk3588 --parallel 6
ctest --test-dir build/linux-rk3588 -L apple-reference --output-on-failure
```

Metal bridge 测试仅在 Apple 上构建；Linux 的 GPU 回归使用 GLES 接口。

## 工程整理验证（2026-09-10）

- macOS arm64：Ninja 预设、Make 安装和 Xcode Debug/Release 均完成构建；
  SDK/CLI/安装测试 60 项通过、3 项按平台跳过。Xcode 的两个配置均通过安装迁移
  和外部 SDK 集成检查，移动后的 Release 包成功拼接 16 帧 7680×3840 HEVC Main10。
  macOS 安装包使用包内 Core ML 模型，不依赖 Linux 转换模型目录。
- Ubuntu 24.04 / RK3588：从临时 Git 仓库 clone 后执行 `git clean -xdf`，模型保留，
  默认配置可完成构建；整理后的 42 项 Linux 常规测试全部通过。
- Linux 源码构建与移动后的安装包均完成同一 455 帧 OSV 的全片导出，3840×1920
  HEVC 8-bit、427 个 AAC 包，两个 MP4 的 SHA-256 完全相同。
- 外部 `find_package(PanoStitchKit)` 消费者在两端均完成编译、链接和资源定位。
  模型缺失、FFmpeg 缺失、错误平台的捆绑运行库配置都在 CMake 阶段明确失败。

这些检查验证工程可构建和可部署；上文列出的跨平台逐位差异仍然存在。
