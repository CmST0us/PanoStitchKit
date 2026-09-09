# Rock 5B 性能续做记录（2026-09-09）

用户要求先收敛暂停；不要自动启动下一轮实验。后续仍按完整流程、实时导出、
再精度的优先级继续，每个验证阶段单独 commit。本轮未 push。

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

## 下一步候选，尚未实现

1. 增加可选 GPU timestamp 计时，以区分 GPU 运算与 CPU 等待。板上探针已确认
   `GL_EXT_disjoint_timer_query` 支持，elapsed/timestamp 均为 64 bits。
   应使用固定查询池、延迟 AVAILABLE 检查和 disjoint 丢弃，不加入额外 glFinish。
   计划的 `src/internal/gles_timer_profile.hpp` 尚未创建。
2. 独立探针比较 RKNN 图像输入 FP32/UINT8/FP16，保持 pass_through=0、现有模型、
   尺寸和更新频率。当前每帧两眼 host FP32 约 2.2 MB，UINT8 约 0.55 MB；
   需先验证不同输入类型的实际 FP16 输出及归一化行为。分别计时 pack、inputs_set、
   run、outputs_get；generic float API 保留。计划的
   `tools/nn/rknn_probe_input.cpp` 尚未创建。

最后只读系统检查：GPU userspace 900 MHz，NPU ondemand 上限 1 GHz，
大核 userspace 2.304 GHz，小核 1.8 GHz，DMC 2.112 GHz；温度约 51–52°C。
本轮没有修改频率策略。CPU stage profile 包含排队与同步，不能直接当作纯 GPU/NPU 时间。

详细测速日志和验证范围见 [部署记录](rock5b-deployment.md)。历史未跟踪研究文件保留原样，
没有作为本轮提交或部署的一部分。测试只上传自编源码，不上传私有二进制或参考素材。
