# TUI 全景拼接示例

入口是 [`stitch.py`](stitch.py)。使用 Python 3 标准库 `curses` 绘制终端界面，
通过子进程调用 [`pano_stitch_dji_osv_main10.mm`](../../tools/pano_stitch_dji_osv_main10.mm)
构建出的原生程序，复用 SDK 的解码、NN/高精度拼接、增稳及编码链。
无需安装 Python 第三方包或 DJI Studio。

## 构建与运行

目前支持 macOS arm64，输入为 OQ101/Osmo 360 双路 3840×3840 Main10 OSV，
输出为 7680×3840 HEVC Main10 MP4，仅视频轨。依赖及验证范围见
[独立 SDK](../../docs/standalone-sdk.md)。从仓库根目录执行：

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/sdk --target pano_stitch_dji_osv_main10 -j 4
python3 examples/stitch-tui/stitch.py "/path/input.OSV" "/path/panorama.mp4"
```

性能优化及 60 秒导出验收见[拼接性能验证](../../docs/stitch-performance.md)。更新代码后需重新构建原生入口。

不传输入、输出参数时会先提示输入路径，再进入进度界面。
默认处理完整视频，先扫描双路压缩包核对帧数，再开始拼接。
进度显示完成帧数、百分比、处理速度、耗时和预计剩余时间；初始化时不虚构百分比。
帧处理达到 100% 后仍等待编码封装和进程成功退出，才报告完成。

```sh
# 高精度模式，包含增稳
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 --high-precision

# 只导出前 16 帧，快速试跑
python3 examples/stitch-tui/stitch.py input.OSV preview.mp4 --frames 16

# 使用其他构建位置或新构建的安装包
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 \
  --binary /path/sdk/bin/pano_stitch_dji_osv_main10 \
  --resources /path/sdk/share/PanoStitchKit/1.2.11-build28782
```

原生程序须包含本次新增的 `--all-frames` / `--progress-every` 参数；此前交付的
压缩包不含这些参数，使用前须重新构建。CLI 单独运行时仍保留原来的默认 300 帧，
本示例显式选择完整视频。

按 **q、Esc 或 Ctrl-C** 取消。临时输出位于目标目录下的独立临时文件夹，
取消或失败时清理；只有成功后才原子发布到目标路径。默认拒绝覆盖，
显式 `--overwrite` 才在成功后替换原文件。输出目录须已存在。
每次运行的详细日志保存在目标目录中，结束时打印路径。

没有交互终端时自动使用文本进度，也可通过 `--no-tui` 指定。
运行中可调整终端尺寸；建议至少 80 列、18 行。

## 验证

```sh
python3 -m unittest discover -s examples/stitch-tui -v
```

示例测试使用模拟子进程检查完成发布、失败保留原文件、取消清理和写入竞争；
算法一致性以 SDK 自身对照证据为准。

### 编码速度选项

```sh
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 --encoder-speed-priority
```

显式启用 VideoToolbox 编码速度优先。拼接算法、8K50、Main10、默认 170 Mbps 不变，
但压缩结果和画质可能变化；省略此参数则保留原编码质量策略。
M1 Max 上的 60 秒实测为 58.23 秒，默认策略为 67.93 秒；详见[性能验证](../../docs/stitch-performance.md)。

### 素材兼容性

源码拼接入口支持 `OQ101 / Osmo 360` 和 `OQ102 / Osmo 360 II` 的 3840×3840 双路
Main10 素材。OQ102 使用独立的元数据布局、EIS 标定开关、双目顺序和遮罩，
运行时不需要 DJI Studio 私有动态库。验证范围见[OQ102 适配记录](../../docs/oq102-adaptation.md)。
程序会在初始化前报告文件声明的机型及 proto 文件名；缺失传感器帧率、实际帧率不匹配、
请求范围超过 IMU 数量分别报告，不再合并成“帧数不一致”。
