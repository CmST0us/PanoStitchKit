# 可选终端界面

这个 Python 标准库示例调用正式的 `pano-stitch`，显示进度并支持取消。

```sh
cmake --preset release
cmake --build --preset release --parallel 4
python3 examples/stitch-tui/stitch.py input.OSV output.mp4
```

优先寻找当前平台的 `build/macos/bin/pano-stitch` 或
`build/linux-rk3588/bin/pano-stitch`，再查找 `build/release`、`build/dev`。
macOS 还支持 `build/macos-dev` 及 `build/macos-xcode/bin/{Release,Debug}`，
最后查找 PATH 中的安装命令。可用 `--binary PATH` 显式指定。
`--frames 16` 导出前 16 帧，`--no-tui` 使用文本日志，`--overwrite` 仅在成功后替换输出。

Linux 正式命令自动选取仓库/安装包中的 FP16 模型。指定其他模型时使用
`--rknn-model PATH` 或启用 MNN 后使用 `--mnn-model PATH`。
平台输出格式、音频和高精度范围见 [平台说明](../../docs/platforms.md)。
