# Web 经纬图全景视频播放器

这是 PanoStitchKit 的独立 Web 示例，用 Three.js 把已经拼接完成的 2:1 经纬图
视频映射到球体内表面。它不会参与顶层 C++/Metal SDK 的构建，也不会读取或暴露
`resources/dji-studio` 中的算法模型。

界面实现参考项目内的
[播放器视觉概念](../../docs/web-player/panorama-player-concept.png)。

## 运行

需要 Node.js 20.19+ 或 22.12+：

```sh
cd examples/web-panorama-player
npm ci
npm run dev
```

打开终端输出的本地地址，点击“打开视频”或把 MP4 拖入页面。不要直接以
`file://` 打开 `index.html`。

生产构建：

```sh
npm run test
npm run build
npm run preview
```

## 操作

- 鼠标或单指拖动：环视；
- 滚轮或双指捏合：缩放视角；
- 空格：播放/暂停；方向键：调整视角；
- `+`/`-`：缩放；`Home`：重置视角；
- `M`：静音；`F`：全屏；
- “经纬图”：在可拖动全景与 2:1 平面预览之间切换。

播放器只接收 SDK 已输出的 2:1 视频，不直接处理双路 `.OSV`。视频通过
`URL.createObjectURL()` 就地读取，不会把数 GB 文件整体载入内存，也不会上传。

## 8K HEVC 注意事项

当前原生工具输出为 7680×3840、HEVC Main10、`hvc1` 的 MP4。播放器会检查
浏览器声明的 HEVC 能力、MediaCapabilities 结果和 WebGL2 最大纹理尺寸，但是否
能流畅播放最终仍取决于浏览器、操作系统与硬件。若目标环境无法解码，可额外生成
4K H.264 预览代理；这不会影响 SDK 原始成片。该页面用于交互预览，不作为 10-bit
码值或色彩管理的参考验收工具。

为了避免空闲时重复绘制同一帧，支持的浏览器使用
`requestVideoFrameCallback()` 按视频帧刷新；旧浏览器回退到
`requestAnimationFrame()`。更换视频时会释放旧的 Blob URL、VideoTexture 和
帧回调。
