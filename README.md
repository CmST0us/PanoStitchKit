# PanoStitchKit

以 DJI Studio **1.2.11（build 28782）** 为算法复刻基准的 C++17 全景拼接 SDK。
当前 OQ101/Osmo 360 视频入口支持普通 NN、高精度拼接和同步增稳，使用本库源码与
系统 Core ML/Metal，运行无需安装 DJI Studio。模型权重、配置、标定和遮罩须作为
独立数据随应用提供。OQ102/Osmo 360 II 已接入独立元数据和机型参数分支，
普通 NN 的实测范围见 [OQ102 适配记录](docs/oq102-adaptation.md)。

当前交付为 **macOS arm64 验证版**。普通 NN 的 6,606 帧完整对照仍有三帧跨次差异
未归因；高精度长序列共同完成 3,274 帧一致，随后停止。严格的全面逐位 1:1 尚未
完成验收，详细范围见 [交付状态](docs/delivery-status.md)。

## 使用与构建

公开入口为 `DjiOq101Main10Stitcher`，默认 `source` 后端。
高精度模式设置 `high_precision=true`，两种模式均包含增稳。
完整调用顺序、数据格式与视频导出示例见 [独立 SDK 使用说明](docs/standalone-sdk.md)。

构建需要 Xcode Metal 工具链、Python 3、Zlib，以及 pkg-config 可发现的 FFmpeg 开发库。

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/sdk --target verify-dji-resources
cmake --build build/sdk -j 4
cmake --install build/sdk --prefix /absolute/path/PanoStitchKit
```

外部工程将 `CMAKE_PREFIX_PATH` 指向安装目录后使用：

```cmake
find_package(PanoStitchKit CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE PanoStitchKit::panostitchkit)
```

将安装位置对应的 `PanoStitchKit_RESOURCE_ROOT` 通过应用配置传给
`options.resource_root`。显式旧版 `mnn`/`studio` Host 仍依赖私有实现，保留用于研究。
视频导出目前仅包含视频轨，不处理音频。

## TUI 拼接示例

运行 `python3 examples/stitch-tui/stitch.py input.OSV output.mp4`，
可在终端显示逐帧进度并取消任务；默认拼接完整视频，支持 `--high-precision`。
构建和参数见 [TUI 示例](examples/stitch-tui/README.md)。

## 代码库导航

| 目录 | 内容 |
| --- | --- |
| `include/panostitchkit/` | SDK 公共接口与格式契约 |
| `src/` | 算法、平台后端及本地 shader 实现 |
| `cmake/` | 可迁移安装包的 CMake 配置 |
| `resources/dji-studio/` | 按版本固定的数据快照与校验清单 |
| `tests/` | 回归测试、输入 fixture 与参考结果 |
| `tools/` | 命令行工具、构建辅助及研究探针，见 [工具导航](tools/README.md) |
| `docs/` | 使用说明与研究证据，见 [文档索引](docs/README.md) |
| `examples/` | [TUI 拼接](examples/stitch-tui/README.md)、[Web 全景播放器](examples/web-panorama-player/README.md)等独立示例 |
| `build/` | 本机构建、临时输出与对照原始证据，不纳入 Git |
| `dist/` | 安装目录与交付压缩包，不纳入 Git |

## 开发验证

```sh
cmake -S . -B build/dev -DPANOSTITCHKIT_BUILD_TESTS=ON
cmake --build build/dev -j 4
ctest --test-dir build/dev --output-on-failure
```

默认关闭需要旧版私有库的研究集成测试；显式启用选项为
`PANOSTITCHKIT_TEST_PRIVATE_HOST_1145`，同时须显式设置外部
`PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT`；旧版数据已从仓库移除，默认路径为空。
已有构建目录若缓存了旧路径，应清空该配置或创建新的构建目录。
长序列原版对照是单独的研究流程，
本轮已经停止，不是上述构建命令的一部分。

平台细节、旧版 Host、底层接口与历史命令见 [历史实现与构建参考](docs/legacy-reference.md)。
