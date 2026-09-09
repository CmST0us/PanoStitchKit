# Rock 5B 性能续做记录（2026-09-09）

用户已通过新地址 `flange@172.17.30.177` 恢复工作。继续按完整流程、实时导出、
再精度的优先级推进，每个验证阶段单独 commit。本轮未 push。

## 已验证状态

- `3383308`：Linux GPU 拼接、MPP/RGA、RKNN、常驻图像和 DMA allocation 复用基线。
- `d0a411d`：GPU overlap 准备/混合分离、可选 CPU 补偿并行及生命周期测试。
- 后续可选并行 alpha 扫描通过测试，默认关闭；补偿并行也默认关闭。
- 板上 `/home/flange/PanoStitchKit` 已部署对应源码和 `build/linux/pano_stitch_linux`。
  该部署目录没有 Git 元数据，本地仓库在 `main`。

同份 `/home/flange/test.OSV`：455 帧、50 fps、9.1 秒，输出 3840×1920。
本轮默认调度 **17.963 秒**（此前基线 18.030 秒）；补偿并行 19.576 秒，
并行 alpha 18.077 秒。两项实验均没有确认的速度收益，继续使用默认调度。
文件 SHA-256 均为：

```text
709ef92ed0fb0f13b87cb70f317f88e550c416e75dfe6a8344e9f44a20563619
```

当前 HEVC Main 8-bit、仅视频轨；实时目标、Main10、音频及原版 1:1 验收尚未完成。
原始鱼眼、PanoRect、warp、seam 和最终全景避免 CPU 像素往返；NN 小图、张量、
统计和参数仍有传输，不是整个算法完全零拷贝。

默认运行命令（在板上项目目录执行，输出文件自行指定）：

```sh
python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input nv15 --rknn-model build/ordinary-fp16.rknn \
  --seam-width 960
```

## 恢复后的诊断

`src/internal/gles_timer_profile.hpp` 提供 `PSK_GPU_PROFILE=1`，默认关闭，
固定 128 个区间槽，支持 disjoint 丢弃和池满跳过。只在原有 glFinish 之后读取；
Panfrost 25.2.8 的查询实现没有遵守 `wait=false` 提示，不能在单张纹理读回后
轮询全部查询。没有添加新的 glFinish/flush。42 组 GPU 边界测试通过；
50 帧记录 900 个区间、无丢弃，输出 hash 与基线相同。计时含驱动批次、
依赖和可能的空闲，不能将区间之和或某个区间直接当作纯 shader 耗时。
日志 `build/gpu-timer-finish50.log`。关闭计时的 50 帧对照为 2.308 秒。

`tools/nn/rknn_probe_input.cpp` 已比较 FP32、UINT8、FP16 和持久绑定的
UINT8/FP32 输入。8 组生成图像含 RGBA/BGRA、padding、alpha 127/128；
所有输出逐位一致。轮换 20 次热运行的总耗时分别约 13.470、13.636、14.941、
13.596、13.467 ms（包含打包、输入处理、推理和输出检查）。绑定输入使
`inputs_set` 的约 4.7 ms 转移到 `rknn_run`，没有消除输入转换成本。
SDK 默认输入接口保持原样。日志 `build/rknn-probe-input-bound.log`。

后续 native probe 发现，应直接绑定原始 `[0,255]` FP16 像素，保留模型的
归一化，不能先手动归一化。原生密集 NHWC FP16 路径的 8 组输出逐位一致，
热运行约 8.479 ms；原 FP32 约 13.885 ms。SDK 已接入
`PSK_RKNN_NATIVE_INPUT=1`，默认关闭，固定两个 RKNN 输入缓冲，每帧重绑并
同步 CPU 写入。图像/带小数 float API 交替、padding、错误恢复、reset/replay
和实际 MPP 生命周期验证通过。这是 CPU 直接写 NPU 输入内存，尚未取消
GPU 模型小图读回。

整片没有确认的导出收益，继续保持默认关闭：同轮原生输入 18.670 秒、
默认 18.062 秒；原生输入加补偿并行 19.235 秒（其中 stitch 17.418 秒）。
三份 455 帧文件的 SHA-256 均与基线相同。日志分别为
`/home/flange/test-ai-native-input-full.mp4.2xuyk92y.log`、
`/home/flange/test-ai-resumed-control-full.mp4.6r_eunwf.log`、
`/home/flange/test-ai-native-comp-full.mp4.bbltv85t.log`。
只把整个进程绑定到四个大核的 50 帧实验也无提升，没有修改系统 affinity 策略。

最后只读系统检查：GPU userspace 900 MHz，NPU ondemand 上限 1 GHz，
大核 userspace 2.304 GHz，小核 1.8 GHz，DMC 2.112 GHz；温度约 51–52°C。
本轮没有修改频率策略。CPU stage profile 包含排队与同步，不能直接当作纯 GPU/NPU 时间。

详细测速日志和验证范围见 [部署记录](rock5b-deployment.md)。历史未跟踪研究文件保留原样，
没有作为本轮提交或部署的一部分。测试只上传自编源码，不上传私有二进制或参考素材。
