# Rock 5B 性能续做记录（更新至 2026-09-10）

用户已通过新地址 `flange@172.17.30.177` 恢复工作。继续按完整流程、实时导出、
再精度的优先级推进，每个验证阶段单独 commit。本轮未 push。

最新可选配置为 AFBC、直接 mesh、异步 GPU、RKNN FP16 GPU 输入、两项 GPU
补偿统计、两帧预取、补偿 CPU 能力偏好、MPP RGBA 直入、16 像素旋转网格，
以及独立 NN 推理/后处理调度。默认复用 SDK 固定 mask 后，同份 9.1 秒完整
素材四轮平均 **9.401 秒**，TUI 为 **9.573 秒**，尚未实时。固定 mask 复用
不改变像素；拆分调度仍默认关闭，本轮成片 hash 不变。
旋转网格是有误差的近似，与逐像素投影的整片 PSNR 为 47.02 dB，默认关闭。
RGBA 直入与原 RGA 色彩转换有舍入差异，默认关闭；预取深度和 CPU 偏好仍需显式启用。
AFBC 与快速投影仍是实验选项，
Main10、音频及原版 1:1 验收仍未完成。以下保留各阶段测量历史，最新实验和
清理记录在文末。

## 已验证状态

- `3383308`：Linux GPU 拼接、MPP/RGA、RKNN、常驻图像和 DMA allocation 复用基线。
- `d0a411d`：GPU overlap 准备/混合分离、可选 CPU 补偿并行及生命周期测试。
- 后续可选并行 alpha 扫描通过测试，默认关闭；补偿并行也默认关闭。
- `58d87f5`、`e890256`：GPU 计时、RKNN 输入探针及可选原生 FP16 输入。
- `c266edc`：显式异步 DMA completion，原同步入口保持原有契约。
- 板上 `/home/flange/PanoStitchKit` 已部署对应源码和 `build/linux/pano_stitch_linux`。
  该部署目录没有 Git 元数据，本地仓库在 `main`。

同份 `/home/flange/test.OSV`：455 帧、50 fps、9.1 秒，输出 3840×1920。
恢复初测默认调度 **17.963 秒**（此前基线 18.030 秒）；补偿并行 19.576 秒，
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

## 原生 GPU fence 与最终投影实验

`submitDmaBufFrame` 新增显式异步 DMA 入口，原 `processDmaBufFrame` 仍同步完成。
GLES 导出原生 sync_file，保留至多三批帧 lease；消费者在 RGA/CPU 访问或复用
allocation 前调用 `completion->wait()`。同一 completion 可从不同线程等待，
reset/销毁后仍可等待；EGL 句柄不会跨线程逸出。创建 fence、flush、dup fd
及所有权遵循 [EGL_ANDROID_native_fence_sync](https://registry.khronos.org/EGL/extensions/ANDROID/EGL_ANDROID_native_fence_sync.txt)。

CLI/TUI 追加 `--async-gpu` 使用此入口，默认关闭；GPU 等待独立记录到
`gpu_wait_seconds`。转换后的 RGBA/NV12 输入槽改写前也会等待，NV15 则由
completion 保持 MPP buffer 引用，避免解码器过早覆盖。错误和丢弃路径同样
保留依赖直到完成。只保留异步调度，着色器及像素计算没有变化。

455 帧、4K50、9.1 秒素材：异步 17.718 秒，先后同步对照为 18.062、18.160 秒。
异步加原生 RKNN 输入的完整 TUI 导出为 17.986 秒，没有进一步提升。
三份输出的 SHA-256 都与上文基线相同。17.718 秒的实时系数为 0.514，
仍未达到 1 分钟视频 1 分钟导出；按短素材折算约 117 秒，未用 60 秒素材实测。
日志 `build/async-full.log`、`build/async-control-full.log`、
`/home/flange/test-ai-async-native-full.mp4.zawjnp8n.log`。最早 `async-full.log`
尚将 fence 等待计入 output_rga；最终版已单列，不能比较旧新 RGA 字段得出转换加速。

合成验证包括两帧 resident seam 与同步输出逐位一致、29 帧 DMA/cache 压力、
两个等待线程、重复等待、占用 completion 拒绝覆盖、reset 后等待、丢弃 completion
与 session 销毁。实际 MPP/RKNN 异步 lookahead 包括三帧、非法帧/描述符/owner、
未消费推理加未等待渲染时 reset/reinitialize；均通过。日志
`build/async-synthetic.log`、`build/async-lifecycle.log`。macOS SDK 构建和 TUI 9 项测试通过。
RGA 转 RGBA 的 12 帧同步/异步输出逐位相同，覆盖输入槽反复改写；
关闭 allocation cache 的异步 NV15 50 帧也与默认基线 hash 相同。

已撤回的实验：全局 compute 工作组 8×8、16×8、16×16、32×4 的 50 帧导出
为 2.297、2.369、2.309、2.303 秒，输出一致，没有提升；UV 投影加最终补偿
融合的 50 帧为 2.310 秒、整片 18.466 秒，未提速且改变插值顺序，代码已撤回。
不要重新启用或把后者当作原算法等价实现。

## 可选快速投影：片元阶段直接采样增稳网格

`PSK_DMA_DIRECT_MESH=1` 跳过整张 RGBA16F Cylinder 中间图，只上传每帧
滚动增稳网格的两眼 UV。全局旋转、网格三角形插值、原图/接缝采样及 CPST
在最终片元着色器中完成，输出直接写 RGBA8 DMA-BUF。普通 AI、时域光流、
补偿、增稳、输出尺寸和帧数均保留；但舍入与采样顺序改变，**不是逐位等价
或 1:1 精度验收路径，默认关闭**。启动日志为 `projection=direct_mesh_experimental`。

在板上项目目录执行可复现的快速 TUI 命令：

```sh
PSK_DMA_DIRECT_MESH=1 python3 examples/stitch-tui/stitch.py \
  /home/flange/test.OSV output.mp4 --dma-buf --dma-input nv15 --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

修正后的完整导出 `/home/flange/test-ai-direct-mesh-fixed-full.mp4` 为 **15.318 秒**，
3840×1920、50 fps、455 帧、9.1 秒、HEVC Main 8-bit、仅视频。相对默认
18.062 秒减少约 15.2%，实时系数 0.594，**仍未达到实时**。按短素材折算
1 分钟约需 101 秒，尚未实测 60 秒素材。日志
`/home/flange/test-ai-direct-mesh-fixed-full.mp4.3htkk8q8.log`。
加原生 RKNN 输入和补偿并行为 16.022 秒，没有进一步提升；输出与这份快速
投影成片逐字节相同（`build/direct-mesh-native-comp-full.log`）。

完整双路解码比较默认与快速输出：PSNR Y=44.385、U=51.547、V=51.638、
平均 45.751 dB（帧间最小 43.212、最大 47.854）；这是两份编码成片之间的
差异，不是相对 DJI Studio 的精度指标。已查看中间帧，未再见实验中的大片
色偏；接缝边界插值和高频细节仍需要后续精度评估。日志
`build/direct-mesh-fixed-psnr-full.log`，输出 SHA-256：

```text
ce307b4f9e93190feaa05ebce3d830983d96be7d8af1be6d2e0aac4981394c62
```

合成测试生成 RGBA、NV12 和紧凑 NV15，包含非线性 4×3 三角网格、两眼
梯度、普通/edge 颜色补偿。在接缝两侧各留 4 行边距后，平滑区域与原投影的
最大码差均为 1；边界不在此容差承诺中。真实 NV15 成片的全帧 PSNR 包含边界。
resident/CPU seam、同步/异步、重置和 29 帧 cache 压力等测试也通过，见
`build/direct-mesh-fixed-synthetic.log`。关闭实验后的 50 帧输出仍与原基线 hash 相同。

诊断中曾尝试在 compute 阶段直接读 NV15，虽然能编译、RGBA 测试正常，
真实 NV15 成片却出现大片色彩异常（平均 PSNR 约 19 dB）。重排纹理绑定、
改用 SSBO 传补偿均未修复；改到片元阶段后修复。其 15.009/15.806 秒结果
**无效，不作为可用加速成果**；最终代码仅保留片元版本，并加入自生成 NV15
回归。没有把尚未确认的具体驱动内部原因当作结论。

### 按需插值网格（2026-09-09 续做）

快速投影改为在对应的鱼眼分支内插值网格：接缝区直接取已有接缝图，其余像素
只使用当前眼的 UV，不再提前计算双眼坐标。采样与补偿公式保持原样，仍属于
`PSK_DMA_DIRECT_MESH=1` 的实验路径，默认投影未改动。

同轮原快速路径 455 帧对照为 15.233 秒，优化后两次为 **14.831、14.903 秒**，
约减少 2–3%；输出 SHA-256 均为上文 `ce307b4f...394c62`，与保留的快速代表
成片逐字节相同。仍为 3840×1920、50 fps、455 帧、9.1 秒、Main8、仅视频，
实时系数约 0.61，尚未达标。按短素材折算 1 分钟约需 98 秒，未实测 60 秒素材。
日志为板上 `build/benchmarks/selective-mesh-full-{0,1}.log`，50 帧复测见同目录
`selective-mesh50-{0,1}.log`。重复成片均在完成哈希及流信息检查后自动清理，
现有快速代表成片仍可作为本次输出的完整复现结果。

合成回归通过：非线性网格的 RGBA/NV12/NV15 三种输入，以及 resident 图像、
双线程等待、29 帧 fence/cache/lease 压力、重置/销毁、非法输入和 42 组 alpha
边界检查；日志 `build/benchmarks/selective-mesh-synthetic.log`。网格测试仍只对
接缝边界外的平滑区承诺最大码差 1；整片哈希一致的结论覆盖本次修改前后的所有像素。

本轮另外两项实验已撤回，生产代码不保留这些开关：

- 六张准备小图写入同一个 PBO 后统一映射：50 帧原路径 1.959/1.972 秒，
  PBO 路径 2.726/2.695 秒，输出哈希相同但明显变慢。只改变读回方式，
  没有改变 shader 计算；日志 `build/benchmarks/batch50-*.log`。
- 输出 RGA 转换拆成独立工作线程：455 帧 15.140 秒，对照 15.233 秒，
  50 帧复测也没有稳定提升。两份整片均完整解码到 455 帧，哈希与快速代表成片
  相同。当前不值得增加线程及缓冲所有权的维护成本，继续原有有界输出队列；
  日志 `build/benchmarks/output-worker-full-{0,1}.log`。

详细测速日志和验证范围见 [部署记录](rock5b-deployment.md)。历史未跟踪研究文件保留原样，
没有作为本轮提交或部署的一部分。测试只上传自编源码，不上传私有二进制或参考素材。

## 中间产物清理与后续保留规则

2026-09-09 已清理板上 77 份重复测速或失败实验 MP4，以及经过逐文件 SHA-256
比对、确认已完整解包的 `build/rknn-packages/psk-rknn-dependencies.tar`，
删除文件合计 1,099,934,064 字节（约 1.10 GB）。板上可用空间约 19 GB。
原始 OSV、模型、SDK 程序、依赖源码、虚拟环境和解包后的离线安装包继续保留。
`test-ai-*.mp4` 仅保留两份代表成片：

- `/home/flange/test-ai-resumed-control-full.mp4`：默认路径，455 帧，18.062 秒。
- `/home/flange/test-ai-direct-mesh-fixed-full.mp4`：实验快速路径，455 帧，15.318 秒。

历史基础版本成片 `test-basic.mp4` 保留。上文其他测速 MP4 已删除，原日志、
测量结论和哈希留存；已失效的 compute/NV15 色偏实验成片不再保留。
板上逐文件清理清单为 `build/cleanup/2026-09-09-rock5b.json`。

本地清理了 100 份可重新生成的 `.dSYM` 调试符号包、已完成部署的源码传输
压缩包、本轮临时预览和诊断脚本/下载文件，合计 275,731,850 字节（约 276 MB）。
保留当前与历史构建目录、原素材、已有输出、参考捕获、研究数据和未跟踪研究源码。
逐文件清单为 `build/cleanup/2026-09-09-local.json`。删除前检查文件类型、大小和
SHA-256；删除后再次核对受保护的素材、代表成片、模型和当前程序哈希，均未改变。
清单属于本机构建产物，不随源码提交。

后续性能实验遵循以下规则：

- 每次实验在 `build/benchmarks/` 下用 `tempfile.TemporaryDirectory` 创建独立
  工作目录，MP4、预览、张量转储和临时传输包都放在其中。先将日志、参数、耗时、
  输出尺寸/帧数和哈希保存到工作目录之外，再结束实验并自动清理临时目录。
- 正常完成、失败和正常取消都清理该次临时产物；强制终止或断电留下的目录，
  下次继续时确认没有进程使用后再清理。不要按文件年龄批量删除正在使用的目录。
- 需要保留成片时，在完成解码、帧数及必要的画面比较后，将其提升为新的代表
  成片，再删除被替代的版本。默认路径和快速路径各保留一份；对比期间允许临时并存。
- 原始素材、模型、参考捕获、精度研究数据、源码和构建依赖不纳入临时文件清理。
  普通 TUI 导出仍保留用户指定的最终输出；现有 `.panostitch-*` 临时目录已通过
  `TemporaryDirectory` 在正常退出、失败和正常取消时清理。

### 可复用的自动清理测速入口

`tools/benchmark_export.py` 在独立临时目录生成测试 MP4，保留导出日志、ffprobe
日志和 JSON 记录（命令、指定性能环境变量、进程耗时、文件大小、SHA-256、
视频流信息和验证结果）。成功、导出失败、验证失败、超时、SIGINT/SIGTERM
都会退出临时目录；超时或取消时先终止导出进程组，再清理文件。它不扫描或
删除其他运行目录，也不接触用户的正式成片。强制杀进程或断电仍需下次确认
残留目录无人使用后清理。此工具用于 Linux/macOS 的直接 CLI 导出测速。

也可通过此入口测速 TUI。停止导出进程组后、删除工作目录前，脚本保留输出
旁的 `output.mp4.*.log` 到该次记录的 `child-01.log` 等文件；最多 4 份，每份
最多保留末尾 256 KiB，总计不超过 1 MiB。JSON 记录原大小、保留大小、是否
截断及超出数量限制的文件数，不复制符号链接或特殊文件。日志保留耗时不计入
导出墙钟；日志复制失败会记入结果，不阻止临时文件清理。普通 TUI 的正式
成片和日志保留行为不变。

板上完整快速路径示例（保留日志，自动删除本次测试成片）：

```sh
PSK_DMA_DIRECT_MESH=1 python3 tools/benchmark_export.py \
  --label fast-full --timeout 120 \
  --expected-width 3840 --expected-height 1920 --expected-fps 50 \
  --expected-frames 455 \
  --expected-sha256 ce307b4f9e93190feaa05ebce3d830983d96be7d8af1be6d2e0aac4981394c62 \
  -- build/linux/pano_stitch_linux /home/flange/test.OSV '{output}' \
  --resources resources/dji-studio/1.2.11-build28782 \
  --dma-buf --dma-input nv15 --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

`{output}` 必须是独立参数，由脚本替换为该次临时 MP4 的绝对路径。每次结果写入
`build/benchmarks/<UTC时间>-<label>-<唯一后缀>/result.json`；墙钟耗时只包含导出
进程及必要的异常终止，不包含后续哈希和探测。ffprobe 检查的是封装中的流信息，
不等于完整逐帧解码；新画面算法仍需独立的解码和精度验证。

2026-09-10 计时修正：Linux/macOS 的 `Popen.wait(timeout=...)` 采用轮询等待，
可额外引入约 50 ms 的观测延迟，短片结果曾出现约 50 ms 间隔的聚集。
测速入口改用阻塞 `waitpid` 等待退出，以 `SIGALRM` 单独落实超时；退出后
关闭计时器并恢复原信号处理器，已有 alarm 计时器存在时拒绝覆盖。JSON 追加
`timing_method`，区分新旧记录；既有进程组终止及临时文件清理保持有效。
这是测量误差修正，不是导出算法提速，历史记录不据此回写。
Mac 和 Rock 5B 均通过 8 项回归，含超时后的 alarm 恢复及已有计时器保护。

本地已验证三帧合成视频成功导出、尺寸验证不符、写出半成品后退出 7、超时和
SIGTERM 取消：五种情况下日志和结果均保留，临时工作目录均删除。


## 小图合并读回（2026-09-10）

`src/internal/ai_readback_gles.inc` 将模型、接缝和运动输入的六次 framebuffer
读回合并为一次 GPU 打包和一次同步 buffer map。计算着色器完成行翻转及 BGRA
字节排列，返回的六张 `Image` 各自拥有存储；重采样和模型计算不变。
默认开启，`PSK_GLES_PACK_READBACK=0` 恢复原读回。仅 little-endian 且运动图
宽不超过 960、高不超过 96 时使用；其他合法尺寸走原路径。每个后端复用一个
最多 1,658,880 字节的 GPU 缓冲，shape 改变时重分配，不累计历史帧。
这仍是 GPU→CPU 小图传输，不是 GPU→NPU 直接零拷贝。

最终源码的同轮 455 帧、3840×1920、50 fps、9.1 秒完整导出：

| 配置（均开启直接网格投影和异步 DMA） | 程序报告耗时 | 进程墙钟耗时 |
| --- | ---: | ---: |
| 关闭合并读回 | 14.906 秒 | 15.142 秒 |
| 默认合并读回 | 14.038 秒 | 14.270 秒 |
| 合并读回 + Panfrost nocache | 16.768 秒 | 16.997 秒 |
| 合并读回 + 原生 RKNN 输入 | 14.908 秒 | 15.126 秒 |
| 合并读回 + 原生输入 + 补偿并行 | 14.960 秒 | 15.149 秒 |

本轮合并读回减少约 5.8% 程序耗时。此前两次完整预验证为 13.976 秒，
二维 dispatch 版为 13.931 秒；最终版复用了 uniform location，计算未改变。
五份最终成片的 SHA-256 均为快速路径既有值
`ce307b4f9e93190feaa05ebce3d830983d96be7d8af1be6d2e0aac4981394c62`。
不开启直接网格投影的异步普通路径预验证为 16.413 秒，关闭打包为 17.848 秒，
两份完整文件也与普通路径既有 hash 相同。

14.038 秒对应实时系数 0.648；按短素材线性折算，一分钟视频约需 93 秒，
尚未达到实时，且没有以一分钟素材实测。Main10、音轨和 1:1 精度仍待验收。
详细命令、环境、日志、哈希和流信息保存在板上
`build/benchmarks/pack-final-results.json`；五份视频都在独立临时目录内完成
验证后自动删除，最终确认无该轮残留目录。

`pano_test_gles_packed_preparation` 的 18 组生成图像逐字节一致，覆盖 BGRA/RGBA、
alpha 0..255、黑白区域、padding、奇数尺寸、相同字节数不同形状、扩缩缓冲、
越界尺寸回退、非法输入后恢复、后续 GL 操作和输出跨后端销毁保留。
普通 resident 合成套件、独立 RKNN callback 生命周期、真实 MPP 异步 lookahead
以及 macOS SDK 构建通过。板上最终日志为 `build/benchmarks/pack-clean-*.log`。

### 组合回归发现的显存复用问题（未修复）

将所有 resident 合成测试与 RKNN callback 在同一进程顺序运行时，后续 callback
出现 PanoRect 内容变化或准备图不一致。关闭合并读回也能复现；单独 callback
通过。测试补充了源图准备前后不变和六张输入图逐字节一致的检查，避免只在
后续 NN 输出中发现问题。

```sh
# 当前板上此组合失败，保留为复现入口。
build/linux/pano_test_gles_resident_images --rknn-model build/ordinary-fp16.rknn
# 诊断性绕过通过；该环境仅用于本次命令，不修改系统设置。
PAN_MESA_DEBUG=nocache build/linux/pano_test_gles_resident_images \
  --rknn-model build/ordinary-fp16.rknn
```

仅在当前 Panfrost 25.2.8 环境下验证：关闭驱动 BO cache 后完整组合通过。
这将问题缩小到显存复用相关路径，尚不能断定驱动或 SDK 中的具体根因。
增加 glFinish、解绑 framebuffer、关闭 AFBC、强制重发状态、关闭 readpixels
缓存或 transaction elimination 均未使完整组合通过；这些实验没有接入代码。
`PAN_MESA_DEBUG=sync` 诊断触发驱动作业超时，也未作为运行设置保留。
关闭 BO cache 会拖慢本轮完整导出，因此未默认启用；不能宣称全部组合回归已通过。
日志 `pack-clean-combined.log`、`pack-clean-combined-nocache.log` 及
`pack-debug-*.log` 保留复现证据；当前没有待保留的 core dump 或诊断视频。


## 补偿统计与列边界合并读回（2026-09-10）

合并 NN 输入后，50 帧 CPU stage profile 中统计准备平均约 6.606 ms，补偿分析
5.211 ms，下一帧小图准备 11.619 ms。各区间含 GPU 排队和同步，不能当作纯
计算时间相加。日志 `build/benchmarks/packed-profile50.log`。

现在将两张补偿统计小图和两组列边界合入一个 GPU buffer，再一次同步映射。
统计缩放、高斯、边界扫描和 CPU 补偿算法不变；返回图像和整数向量仍拥有独立
存储。默认开启，`PSK_GLES_PACK_STATISTICS=0` 恢复旧读回。适用 little-endian、
列数和统计宽度均不超过 1920、统计高度不超过 192；其他合法尺寸走原路径。
每后端复用一个最多 2,964,480 字节的缓冲，销毁时释放，不累计中间帧。

同轮完整 455 帧、3840×1920、50 fps、9.1 秒，直接网格投影及异步 DMA 开启：

| 统计读回 | 程序报告耗时 | 进程墙钟耗时 |
| --- | ---: | ---: |
| 合并，第 1 次 | 13.130 秒 | 13.353 秒 |
| 原读回，对照 | 14.032 秒 | 14.243 秒 |
| 合并，第 2 次 | 13.261 秒 | 13.496 秒 |

相对同轮对照，耗时减少约 5.5–6.4%。两次实时系数约 0.69，按短素材线性
折算一分钟约需 87 秒，尚未实时。三份完整文件 SHA-256 都为快速路径既有值
`ce307b4f9e93190feaa05ebce3d830983d96be7d8af1be6d2e0aac4981394c62`。
未启用直接网格投影的普通异步路径为 16.274 秒，完整文件 hash 仍为
`709ef92ed0fb0f13b87cb70f317f88e550c416e75dfe6a8344e9f44a20563619`；
该普通路径没有验证出同等比例的加速。
结果见 `build/benchmarks/statistics-full-results.json`、`statistics-normal-full.json`，
对应日志及 50 帧 A/B 日志也在同目录。所有测试 MP4 都已在验证后自动清理。

新增 `pano_test_gles_resident_images --statistics-only`，在独立 reference/packed
会话中逐字节比较统计图和列边界。10 组覆盖单像素、奇数宽度、同字节数不同
形状、最大打包尺寸、三个尺寸边界的回退、错误输入后恢复、源 warp 图不变和
CPU 输出跨缓冲复用/会话销毁保留。独立测试通过，原 18 组 NN 打包、独立 RKNN
callback 和真实 MPP 异步 lookahead 也通过。

已将新测试加入完整 resident 套件，**没有跳过此前显存复用问题**：完整序列
现在无需加载 NN，就能在新统计测试中复现像素差异；独立执行通过。
`PAN_MESA_DEBUG=nocache` 下包含 RKNN 的完整组合通过。失败仍是待修复项，
目前只能确认与上下文/尺寸切换后的显存复用相关，不能宣称新优化修复了它。
日志 `build/benchmarks/statistics-final-{resident,callback,combined,combined-nocache,lookahead}.log`。


### 后续驱动对照的准备情况

失败已收敛到完整套件后新统计测试的第 0 组：columns=1、statistics=1×1，
最大码差 255。独立跑这一测试通过。PanoRect 在清屏前显式 invalidate 两个
颜色附件的实验仍失败，修改已撤回；日志 `pano-invalidate-combined.log`。

已从官方归档读取并校验 Mesa 25.2.8 源码，SHA-256 与
[官方发布说明](https://docs.mesa3d.org/relnotes/25.2.8.html) 一致；43,813,260 字节
下载包使用临时目录，读取后自动删除。缓存按 BO 大小及 flags 复用，上游
[731548ee6e80](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/731548ee6e800137b46c2cf71a890a4d4634fe16)
另修复了 import/unref 并发引用问题。该修复与此处复现是否相关尚未验证。

可考虑在单独前缀构建 Mesa 26.2.2 做同一程序的对照，不覆盖系统驱动；
版本和归档 hash 来自 [26.2.2 官方发布说明](https://docs.mesa3d.org/relnotes/26.2.2.html)。
上轮仅检查条件：板上有 Ninja 1.11.1，尚缺 Meson、Bison、Flex 和 libdrm/expat
等开发文件。下文记录本次实际构建和对照；上游修复存在不等于此问题已解决。

### Mesa 26.2.2 隔离对照及清理（2026-09-10）

从官方归档下载 68,533,264 字节的 Mesa 26.2.2 源码，核对 SHA-256：
`eeb29ca7e56cfaa8e8a79538dcf834e3b18e501c31bef5145e959ea437cc4216`。
本地传输使用临时目录，板上核对并解包后删除归档。安装构建依赖时仅新增包，
没有升级或删除已有包；Meson 1.12.0 放在独立 Python venv，LLVM/Clang 18.1.3
与 LLVM-SPIRV 18.1.8 用于 Panfrost 内部编译器。完整版本清单保存在板上
`build/mesa-sidecar/dependencies.txt`，Meson 配置在 `build-options.json`。

仅构建 Panfrost Gallium、GLES/EGL、GBM，关闭 Vulkan、GLX、X11/Wayland、
Rusticl 和测试，Release、无 LTO、Ninja `-j6`。安装前缀为
`/home/flange/PanoStitchKit/build/mesa-sidecar/runtime`，没有覆盖系统 `/usr`
驱动。单进程设置 `LD_LIBRARY_PATH=<prefix>/lib` 和
`__EGL_VENDOR_LIBRARY_FILENAMES=<prefix>/share/glvnd/egl_vendor.d/50_mesa.json`
选择隔离库。`eglinfo` 确认两边分别是 Mali-G610 上的 Mesa 25.2.8 和 26.2.2。
运行配置保存在 `build/benchmarks/mesa-env.json`；测试专用 shader cache 上限 128 MB。

**新版未修复复现问题，因此不作为默认运行环境：**

- 同一个 `pano_test_gles_resident_images`，两版均在完整序列后的统计第 0 组
  （columns=1、1×1）失败，最大码差 255。日志 `mesa-{old,new}-resident.log`。
- 新版独立统计 10 组和 NN 合并读回 18 组通过；新版 `PAN_MESA_DEBUG=nocache`
  下完整 resident + RKNN 组合通过，模式与旧版相同。
- 同轮 455 帧、3840×1920、50 fps、9.1 秒快速路径：新版程序耗时 12.964 秒、
  墙钟 13.193 秒；旧版 13.162 秒、墙钟 13.395 秒。每版仅一次完整对照，
  这点差异不能认定为稳定加速，也没有达到实时。
- 旧版整片 SHA-256 仍是 `ce307b4f...394c62`，自动验证通过。新版整片为
  `2b3c4e8688f1406c4f39cbba77a0aa3e1cd3ec14038ac1ed2b8597f2d85ffea2`，
  因与既有输出不同，测速报告明确标记验证失败；新版 50 帧也不同。
  已检查封装流信息，未对新版进行完整解码或画面精度验收。

结果保存在 `build/benchmarks/<UTC时间>-mesa-*-<唯一后缀>/`，三个临时视频
共 91,115,564 字节均自动删除。构建结束、安装完成并确认没有编译器运行后，
删除隔离源码、编译目录和测试 shader cache，共 **594,706,204 字节**。
清理清单 `build/cleanup/2026-09-10-mesa-sidecar.json` 记录目录文件数、字节数及
内容摘要；原素材、两份代表成片、RKNN 模型、当前 CLI 和隔离运行库共 19 个
受保护文件清理前后哈希一致。归档也已删除，无测速临时目录残留。

保留约 53 MB 的隔离运行库、Meson venv 和构建记录，供后续最小复现使用；
板上可用空间约 17 GB。没有停止 `rkwebscr` 远程桌面服务，系统默认仍用 25.2.8。
下一步应回到 SDK/内核的最小复现和流水线热点优化，不再把直接升级到 26.2.2
当作已验证的修复方案。

### 双眼 resample 合并调度实验（已撤回）

尝试把模型、seam、motion 和补偿统计的两眼分到同一 compute dispatch 的两个
Z workgroup，保留原采样、Gaussian、half 和 UNORM8 舍入。18 组准备小图与
10 组统计/边界对照逐字节一致；50 帧和 455 帧成片 hash 也与既有快速路径一致。

50 帧交错测试的原调度为 1.729/1.731 秒，双眼调度为 1.723/1.746 秒；完整
455 帧为双眼 13.059 秒、原调度 13.263 秒（墙钟 13.291/13.501 秒）。短测没有
稳定收益，单次整片约 1.5% 的差异不足以增加另一条 shader/调度路径，实验代码
及开关均已撤回。日志见 `build/benchmarks/paired-resample-*.log` 和
`<UTC时间>-paired{50,-full}-*/`，六份测试视频均自动清理。

### RGA 缓冲预导入独立测量

完整快速导出的 `output_rga_seconds` 约为 3.65 秒，即约 8 ms/帧。
现有入口每次 `wrapbuffer_fd` 后执行同步 `improcess`；根据 Rockchip 的
[缓冲处理说明](https://github.com/airockchip/librga/blob/main/docs/Rockchip_FAQ_RGA_CN.md)，
增加了自生成图像的独立测量，比较它与一次 `importbuffer_fd` 后复用 handle。

`tools/benchmark_rga_buffers.cpp` 使用不同的源 allocation，避免持久导入同一个
源影响 FD 对照；两组源像素相同。3840×1920 RGBA 转 BT.709 limited NV12，
输出逐字节一致。交错四轮，每轮 24 次：FD 为 3.940/3.940 ms，持久 handle
为 3.928/3.931 ms；初始导入两缓冲约 0.562 ms。没有实质速度收益，所以
没有给生产 API 增加缓存。日志 `build/benchmarks/rga-import-independent.log`。

```sh
cmake --build build/linux --target pano_benchmark_rga_buffers
build/linux/pano_benchmark_rga_buffers
```

该工具只需要 RGA、DMA heap 和 SDK，自生成输入，不写图像文件；所有缓冲和
handle 随进程释放。早期直接编译的临时程序也已清理。独立 RGA 比完整流水线
明显更快，提示后续检查并发资源争用，但这尚未定位到具体总线或调度原因。

### NPU 核分配对照

SDK 增加初始化时读取的 `PSK_RKNN_CORE_MASK`：1 为 core 0，3 为 cores 0/1，
7 为 cores 0/1/2；默认仍为 7，其他值在创建上下文前拒绝。对应公共 RKNN
核心枚举及 `rknn_set_core_mask`，模型图、FP16 精度和时序不变。运行日志输出
所选核，测速 JSON 保存环境配置。独立 NN benchmark 同时允许 mask 3。

五种 50 帧配置（单核、双核、三核、双核原生 FP16 输入、三核原生 FP16 输入）
均与旧快速路径文件哈希一致。短测双核约 1.704 秒、三核 1.758 秒，单核
1.777 秒；完整 455 帧、3840×1920、50 fps、9.1 秒交错对照如下：

| 核与输入配置 | 程序耗时 | 墙钟耗时 |
| --- | ---: | ---: |
| 双核，普通输入，第 1 次 | 13.042 秒 | 13.286 秒 |
| 三核，普通输入，对照 | 13.257 秒 | 13.485 秒 |
| 双核，原生 FP16 输入 | 13.041 秒 | 13.278 秒 |
| 双核，普通输入，第 2 次 | 13.072 秒 | 13.285 秒 |

四份完整成片的 SHA-256 都是 `ce307b4f...394c62`。双核在这份素材的两次完整
测量约减少 1.4–1.6%，不能据此承诺所有负载更快；继续保留三核默认值，双核
作为显式选择。实时系数仍约 0.70，尚未达到一分钟视频一分钟导出。
原生输入没有带来进一步的整片收益。日志和结果位于
`build/benchmarks/<UTC时间>-cores{50,-full}-*/`，测试视频均已自动清理。

双核下原生/普通输入 API 的交替、错误恢复、reset/replay，以及实际 MPP/NV15
异步 lookahead、未消费推理与未等待渲染时的 reset/销毁验证通过；无视频输出。
非法 mask 2 明确返回配置错误，测速脚本也完成失败清理。日志为
`rknn-core3-{native-input,lookahead}.log` 和 `*-cores-invalid-*/`。
此次核选择没有修复此前完整 resident 序列的显存复用错误，不作为其通过证明。

板上 `rkwebscr` 远程桌面录屏仍运行；暂停录屏的对照需用户同意后再执行，
当前所有结果都在该服务保持运行的环境下获得。

本轮双眼/RGA/核配置实验共 16 次导出调用（含一次预期的参数错误），15 份
临时视频合计 297,946,545 字节已自动清理，临时 RGA/NN 探针程序也已删除。
汇总 `build/benchmarks/paired-rga-core-summary.json` 逐项引用测量记录，最终
确认没有 `.work-*` 工作目录残留。新增源码、手动测量工具和小体积日志保留。

### NV12 平面输出实验与临时文件清理

Mesa 25.2.8 不提供 `GL_EXT_YUV_target`，NV12 整图只支持 external texture。
独立工具 `tools/test_gles_nv12_planes.cpp` 验证将同一 NV12 DMA allocation
分别导入为 R8 的 Y 平面和 GR88 的 UV 平面，在 framebuffer 上写入自生成字节。
2×2、258×66、3840×1920、66×34 各三组，共 12 组逐字节一致；额外 stride、
storage height 填充保持不变，覆盖非页对齐 UV 偏移。工具不含参考素材，
不生成视频或图像文件；临时直接编译程序在退出后清理。

```sh
cmake --build build/linux --target pano_test_gles_nv12_planes
build/linux/pano_test_gles_nv12_planes
```

该手动 target 仅在 RGA 及 EGL/GLES/libdrm 开发依赖齐备时出现，不进入默认
构建或 CTest，不给 SDK 增加必选的 GLES 链接依赖。探针日志为
`build/benchmarks/nv12-plane-probe.log` 和 `nv12-plane-cmake.log`。

随后实验将直接 mesh 的末级 fragment 投影分为全尺寸 Y 和半尺寸 UV 两次绘制，
省去 RGBA 输出分配及 RGA 转换，仍用 MPP 编解码、完整 FP16 NN 和增稳。
UV 在每个 2×2 cell 中心采样，BT.709 limited 转换舍入也与 RGA 不同；
这只是速度实验，未进行成片画质或原版 1:1 验收。

| 三核配置 | 程序耗时 | 墙钟耗时 |
| --- | ---: | ---: |
| 原 RGBA + RGA，50 帧，两次 | 1.712 / 1.725 秒 | 1.975 / 1.976 秒 |
| 直接 NV12，50 帧，两次 | 1.884 / 1.820 秒 | 2.124 / 2.070 秒 |
| 原 RGBA + RGA，完整 455 帧 | 13.239 秒 | 13.452 秒 |
| 直接 NV12，完整 455 帧 | 14.024 秒 | 14.284 秒 |

完整输出仍为 3840×1920、50 fps、9.1 秒。原路径完整 hash 为既有
`ce307b4f...394c62`；实验完整 hash 为
`cf6b563e0c2db771b615efcada3c612640e8d6ec46d891480a6c5ab1ae582e1b`。
RGA 计时从 3.653 秒降到近零，但 GPU 等待从 1.638 秒增至 6.003 秒，整片
反而慢约 5.9%。这些阶段存在重叠，不能把各计时直接相加；结果支持保留现有
GPU RGBA → RGA NV12 → MPP 路径。直接 NV12 的生产源码和开关均已撤回，
仅保留独立硬件能力探针及日志，避免增加无收益的实验分支。

六次交错测试都通过尺寸、帧率、帧数校验，原路径另通过既有成片 hash 校验；
实验两次短测 hash 一致。这些是容器元数据及文件校验，不是完整解码或画质验收。
测速记录为 `build/benchmarks/<UTC时间>-nv12-{50,full}-*/`。六份测试视频共
103,465,332 字节已自动删除，汇总 `nv12-summary.json` 确认没有 `.work-*`
残留。原 OSV、模型、必要构建、两份代表成片及历史研究对照文件保留。
后续验证继续使用临时目录，保留小体积日志、配置、hash 和清理结果。
撤回后重新构建并复测 12 组平面探针，导出程序二进制 SHA-256 为
`4bb079cf2deb5bf06d70cd3b4d7cde7814911bfecf1b98b8cae964d7eef9782b`，
与实验前生产版本一致；板上约 17 GiB 可用。用户级 `rkwebscr.service` 和
`rkwebscr-headless.service` 始终未被本轮操作停用，结束时仍在运行。

### 完整普通网络的 INT8 实验（2026-09-10）

先对完整 ONNX 图做自生成数据的独立测量：FP16 + FP32 输入为
13.049/13.151 ms，INT8 + FP32 输入为 12.441/12.420 ms；INT8 + UINT8
输入降到 6.446/6.440 ms，原生 INT8 缓冲为 6.430/6.445 ms。每组 20 次，
含输入传输、执行和输出，不含初始化及初始像素打包。三种输入传输与同一模型
FP32 API 的输出逐值一致；这不证明 INT8 与 FP16 网络结果一致。
原生 INT8 没有比 UINT8 输入更快，因此生产实验接口使用常规 UINT8 输入。
日志 `int8-synthetic-*/`、`int8-native-*/`；两个临时模型及数据均自动清理。

`tools/nn/calibrate_ordinary_int8.py` 在本机用当前 SDK 的实际准备像素校准。
临时预加载辅助库仅观察公开 `rknn_inputs_set`，不修改输入；每 30 帧取一组，
最多 16 组。455 帧采集全程原 FP16 成片 hash 为既有 `ce307b4f...394c62`。
两次独立采集的 32 份输入 tensor hash 全部一致。模型为完整 77 conv / 4 resize
来源图的 channel-wise w8a8 编译，未裁剪网络、丢帧或降低输出及 seam 尺寸。
这只覆盖一段室内素材，尚无跨场景校准和精度验收。

新增显式 `rknn_int8` SDK 后端、`initializeRknnInt8()` 和 CLI/TUI
`--rknn-int8-model`。原 `--rknn-model` 仍只接受未量化 FP16。精度类型和非有限
量化参数会检查；图片按原 alpha 门限打包为 UINT8，普通 float API 保留小数。
INT8 输出由公共运行时反量化成 NCHW float，再转为 SDK half flow。
`PSK_RKNN_NATIVE_INPUT=1` 仅限 FP16，INT8 模式会明确拒绝。

完整 455 帧、3840×1920、50 fps、9.1 秒的测量：

| 模型 / NPU mask | 程序耗时 | 墙钟耗时 |
| --- | ---: | ---: |
| INT8 / 7，第 1 次 | 13.123 秒 | 13.324 秒 |
| FP16 / 7，对照 | 13.338 秒 | 13.553 秒 |
| INT8 / 7，第 2 次 | 13.230 秒 | 13.480 秒 |
| INT8 / 1，第 1 次 | 12.822 秒 | 13.073 秒 |
| INT8 / 3 | 13.042 秒 | 13.267 秒 |
| INT8 / 1，第 2 次，后续另做完整解码 | 12.901 秒 | 13.124 秒 |

全部 INT8 完整视频 hash 均为
`0c7ace509eaa9f633375dbeb873cadd52cd898954a50466c8e2de46c53484064`。
单核相对此轮三核 FP16 约快 3–4%，但前轮双核 FP16 已达 13.042/13.072 秒，
所以增益有限，保留为显式实验选项，未替换 FP16，也未达到实时。

后续对 INT8 完整解码计数得到 455 帧，与保存的 FP16 快速成片逐帧比较：
PSNR Y=42.60、U=51.26、V=51.24、平均 44.07 dB，最低帧 38.08 dB。
抽查第 230 帧方向和色彩没有明显异常；检查图像已删除并保留 hash。
这既不是原版 DJI Studio 对照，也不能替代更多场景和接缝的精度验证。
日志为 `int8-quality-k8lqy06w/{export.log,psnr.log,result.json}`。

同轮 50 帧阶段计时（ms，均值；各阶段重叠，不能相加）：

| 阶段 | FP16 / 7 | INT8 / 7 |
| --- | ---: | ---: |
| AI model | 18.108 | 12.471 |
| 等待下一帧推理 | 0.758 | 0.207 |
| DMA 图像准备 | 10.300 | 11.239 |
| 常驻图像补偿统计 | 3.997 | 4.976 |
| CPU 补偿分析 | 5.571 | 5.192 |

等待推理的中位数两者都是 0.009 ms，表明 NN 大部分耗时已被 lookahead 隐藏。
降低 NN 延迟没有同比例降低整片耗时。后续优先检查 GPU 准备、GPU/CPU 补偿和
相关同步等待；当前数据不能把阶段耗时直接归因为某个 GPU kernel 或总线争用。
完整汇总为 `build/benchmarks/int8-profile-summary.json`。

部署的实验模型为 `build/ordinary-int8-experimental.rknn`，1,563,949 字节，SHA：
`03f5a297de77f95a07dcb8d3776d6145820255aa8e4f5ac88d660e359fee2525`。
新工具重新校准后的模型字节与早期手工实验不同，但采集 tensor hash 一致，
最终 TUI 455 帧成片 hash 仍与上述 INT8 结果完全一致。校准来源记录为
`int8-calibration-y7u218j4/result.json`，TUI 验证为 `*-int8-final-tui-*/result.json`。
早期临时模型仅保留其 hash，后续删除；最终模型和原 FP16 模型保留。

FP16 默认重新编译的 50 帧结果仍匹配旧 hash `40380199...c35c`。
INT8 与 FP16 各 8 组输入 API 交替、RGBA/BGRA、padding、alpha 门限、非法输入
恢复及 reset/replay 验证通过。INT8 实际 MPP/GLES 异步 lookahead 生命周期通过，
包括未消费推理及未等待渲染时的 reset/析构；这些测试不创建视频。
Mac SDK 编译、初始化契约测试及 10 项 TUI 测试通过。
此前完整 GLES resident 序列的显存复用问题仍未解决，不能用这些通过项代替它。

校准和编译工具把中间文件放在临时目录；坏 ONNX 导入、子导出失败均检查过
无输出文件及临时目录残留。编译好的模型原子发布且不覆盖已有文件。
使用说明和可复现命令见 `tools/nn/rknn-ordinary.md`。录屏服务继续运行。

本轮共 12 份临时测试视频、405,924,046 字节自动清理，原始校准输入和 NPY
副本、辅助 `.so`、临时编译模型均已删除；另删除早期重复模型 1,563,949 字节。
保留最终实验模型、FP16 模型及小体积测量记录。`int8-milestone-summary.json`
逐项引用视频记录，确认没有 `.work-*` / `.rknn-*` 残留，并保存原 OSV、两种
模型的 SHA-256。板上仍约 17 GiB 可用。

### GPU 工作组与 CPU 线程调度对照（2026-09-10）

AI 缩放与高斯滤波保持采样、25 项权重、FMA 和 half/UNORM 舍入公式，
仅把计算工作组从 16×16 改成 16×4 或 16×8。两种调度均通过 18 组
生成图像与原 16×16 路径的逐字节对照；六次 50 帧导出 hash 也相同。
16×8、16×16、16×8 交错整片测试分别为 13.167、13.261、13.334 秒，
墙钟分别为 13.395、13.491、13.552 秒，均保持完整 455 帧及原快速成片
hash `ce307b4f...394c62`。没有稳定收益，已撤回工作组开关、着色器调度和
相关测试改动。日志保留在 `build/benchmarks/*-resample-group*/`。
九份测试视频共 155,122,965 字节均已自动删除。

另测试共享 CPU 行工作池的并发上限 2、4、6、8。八次交错 50 帧测试
均通过既有 hash，2/4 线程更慢；6/8 线程的墙钟差异很小。继续以
6、8、6 线程交错导出完整 455 帧，程序耗时分别为 13.204、13.292、
13.278 秒，墙钟分别为 13.421、13.486、13.519 秒，完整成片 hash 相同。
降低到 6 线程未得到稳定墙钟收益，已撤回临时 `PSK_CPU_THREADS` 开关，
保持原共享线程池配置。每列统计累计顺序和算法未改动。这些测试保持
FP16 模型、NPU mask 7、3840×1920 / 50 fps / seam 960，录屏服务继续运行。
日志为 `build/benchmarks/*-cpu-workers*/`；测试视频全部自动清理。

恢复源码后重新构建板上导出程序，线程池并发/嵌套/异常恢复测试和 18 组
GPU 准备图像对照通过；实际 MPP/GLES/FP16 的 50 帧回归仍匹配原快速路径
hash `40380199...c35c`。本轮合计 21 份测试视频、322,545,315 字节自动清理，
确认没有 `.work-*` / `.rknn-*` / `.panostitch-*` 遗留。小体积汇总为
`build/benchmarks/scheduling-cleanup-summary.json`，包含每次记录、结果和
恢复后程序 hash；原始 OSV、FP16/INT8 模型及两份代表成片 hash 全部符合
既有值。板上可用空间约 17 GiB。这些回归不替代前述未解决的显存复用测试。

本机 `/private/tmp/psk-rknn-dependencies`、对应 `.tar` 传输包和
`/private/tmp/psk-rknn-official` 是已完成部署的重复中间文件。逐项检查
25 份依赖文件、归档中的全部成员及 5 份官方包/头文件/运行库，均与板上
`build/rknn-packages`、`build/rknn-runtime` 保留副本的大小和 SHA-256 一致；
确认没有打开的文件句柄后删除这三个路径，共 31 个文件、567,163,045 字节。
逐文件依据保存在本机 `build/cleanup/2026-09-10-local-staging.json`。
板上离线安装包、运行库和虚拟环境继续保留；当前 SDK 构建不引用这些临时路径。

### 固定 mask 与实际等待位置（2026-09-10）

新增 `PSK_PROFILE=1` 分段：`pano_masks`、`pano_mesh_targets`、
`pano_draw_setup` 和 `pano_draw_submit`，关闭时不采样时钟。50 帧中排除
首次上传后，两张 mask 的内容比较平均为 2.905 ms。临时引入与 Metal
类似的固定资源缓存，比较降到 0.0066 ms，整个 `dma_pano_rect` 从
4.198 降到 1.108 ms；但 `dma_prepare` 从 10.521 增到 13.565 ms。
GPU 图像读回等待基本抵消了减少的 CPU 比较时间。

缓存开、关、开的完整 455 帧导出为 13.206、13.219、13.299 秒，墙钟为
13.423、13.436、13.498 秒，均保持原快速路径 hash。缓存接口的 16 组
资源切换、普通调用原地修改、尺寸变化、非法输入与 reset 对照通过，
但整片没有稳定收益，已撤回该 API、缓存代码和相关测试，仅保留分段计时。
Mac SDK 和初始化契约重新构建通过。与单核 INT8 及补偿并行组合的五次
50 帧对照也未提速：补偿并行耗时 1.924–1.993 秒，对照 1.717–1.722 秒，
所有 INT8 文件 hash 相同。继续保持 `PSK_COMPENSATION_LOOKAHEAD` 默认关闭。

本轮异步 GPU timestamp 只取得前 128 个区间，池满丢弃 822 个；直接网格
区间报告约 0.011 ms，而两个 pack 区间包含较大等待。该驱动的批次归属
使这些区间不能用于断言纯 shader 耗时，也不能据此排除最终投影瓶颈。
日志 `*-pano-gpu-profile-*/export.log`。后续独立 GPU 测量用已完成的绘制
墙钟，并明确与整片导出速度区分。

### MPP AFBC 10-bit 到 EGL 的实际能力验证

板上 Mesa 25.2.8 宣告支持 `DRM_FORMAT_YUV420_10BIT`（YU10），modifier
`0x0800000000000041`，仅供 external texture。不是只有普通 NV15 才能导入。
查询程序的临时源码和二进制已删除，记录为
`build/benchmarks/afbc-egl-capability-a_li0fdl/`。

新增可选手动工具，直接使用 MPP 和公开 EGL API，不改变 SDK 解码默认值：

```sh
cmake --build build/linux --target pano_probe_mpp_afbc
build/linux/pano_probe_mpp_afbc /home/flange/test.OSV 0 3
build/linux/pano_probe_mpp_afbc /home/flange/test.OSV 1 3
```

工具分别用 linear 与 AFBC 模式解码相同的调用者素材包，保留解码帧直至
GPU 消费完成，再比较全尺寸 3840×3840 RGBA。范围限每路 1–8 帧、最大
4096×4096；不写视频、图像或原始帧文件。返回成功表示解码/导入/采样完成，
`byte_equivalent` 单独报告；加 `--require-exact` 才以逐字节相等作为退出门槛。

真实 HEVC AFBC 帧布局为 stride 4800×3856、可见 3840×3840、偏移 (0,4)。
使用单平面 YU10 和 AFBC sparse 16×16，pitch 为 MPP 字节行步长的 3/2，
按存储高度导入并在采样时加上 4 行偏移，避免 RGA 解压或 CPU 原图拷贝。
布局依据为 [FFmpeg Rockchip 的导出实现](https://github.com/nyanmisaka/ffmpeg-rockchip/blob/master/libavcodec/rkmppdec.c)
和 [MPP HEVC 的帧布局设置](https://github.com/rockchip-linux/mpp/blob/develop/mpp/codec/dec/h265/h265d_dpb.c)，
同时核对了本机对应公开源码；没有照搬旧 Wiki 中关于 Mesa 不支持 AFBC 的结论。

两路各三帧均完成采样。第一路 RGB 最大码差 6、PSNR 81.66 dB，第二路
最大码差 22、PSNR 71.42 dB；各约 2.42 万个 RGB 分量不同，alpha 均为 255。
这表明裁剪/导入路径可用，尚非逐位等价。每帧预热后做 10 次完整 GPU 绘制，
两种存储方式都约 2.7 ms；该测量不含解码、导入和读回，不证明 AFBC 已提速。
日志 `afbc-probe-eye{0,1}-final.log`。下一步将压缩布局及其裁剪信息显式接入
SDK，再在完整 MPP/GLES/NN/RGA 流水线中测量；当前未宣称 AFBC 拼接交付或实时达标。

最终严格模式对第一路一帧按预期返回差异错误，正常能力模式两路各三帧完成。
默认 NV15 生产路径重新导出 50 帧，仍符合原快速成片 hash。本轮 12 份
测速视频、167,663,150 字节均已自动删除；AFBC 原图比较仅在内存中进行。
无测速临时目录残留，原 OSV、FP16/INT8 模型 hash 未变，板上仍约 17 GiB
可用。汇总为 `build/benchmarks/pano-profile-afbc-cleanup-summary.json`。

### 旧中间产物补清与退出处理（2026-09-10）

补查板上项目目录之外的历史暂存文件，删除 9 个文件、516,049,761 字节：

- 两组 MPP/FFmpeg 解码对照 P010，共 353,894,400 字节。每组 SHA-256 一致，
  原始 `test.OSV` 保留，可重新解码。
- 已完成部署的 `rock5b-source.tar.gz`，150,178,374 字节。归档内 761 个文件
  逐项匹配本地保留的 Git blob 或文件，没有独有文件。
- 项目根目录的 `check0_base_optimize.onnx` 至 `check3_fuse_ops.onnx`，
  共 11,976,987 字节，是早期 RKNN 编译检查点。保留源 ONNX、最终 FP16/INT8
  模型及编译环境；现有编译工具已在独立临时目录生成检查点。

删除前核对类型、inode、大小、修改时间、SHA-256 及打开句柄；删除后核对
原素材、三份保留成片、源模型、部署模型和当前原生程序，哈希均未改变。
逐文件记录在本地及板上的 `build/cleanup/2026-09-10-rock5b-legacy.json`，
归档成员的完整保留依据在本地同目录的 `2026-09-10-rock5b-legacy-inventory.json`。
本地历史构建、参考捕获和未跟踪研究源码继续保留。

修复 TUI 收到 SIGTERM 后直接终止、跳过临时目录清理的问题。现在该信号
走正常取消流程，先结束独立导出进程组，再删除半成品；已存在的目标文件保留。
导出主进程退出后也清理遗留辅助进程，避免辅助进程持有 stdout 导致 TUI
无法结束。测速和校准脚本同样在主进程退出后终止该次进程组。

本机和 Rock 5B 均通过 12 项 TUI 测试、6 项测速清理测试，覆盖成功、失败、
校验失败、超时、SIGTERM，以及主进程退出后拒绝 SIGTERM 的辅助进程。
板上完整 455 帧 TUI 导出通过尺寸、帧率、帧数及原快速成片 SHA-256 检查，
hash 仍为 `ce307b4f...394c62`；本次 43,508,065 字节的测速成片随临时目录自动删除。
该回归验证封装元数据和文件 hash，不是新的画质或速度验收。
记录为 `build/benchmarks/*-cleanup-tui-full-*/result.json`，汇总为
`build/benchmarks/cleanup-milestone-summary.json`；没有测速、校准或 TUI
临时目录残留。强制 SIGKILL 或断电仍可能留下目录，继续在下一次启动工作时
核对使用情况后清理，不按年龄批量删除。

可复现清理回归：

```sh
python3 -B -m unittest discover -s examples/stitch-tui -p test_stitch.py -v
python3 -B -m unittest discover -s tools -p test_benchmark_export.py -v
```

### AFBC 接入完整 SDK 流水线（2026-09-10）

新增显式 `--dma-input afbc`，TUI 同样支持，既有默认值不变。MPP 配置通过
`afbc=true` 请求 AFBC V2，只允许与 `native_dma_buf=true` 同时使用；返回的
格式与请求不符直接报错。SDK 描述符增加 `afbc_yuv420_10bit` 格式、存储宽度
和可见矩形起点。验证 16×16 块、偶数裁剪、完整块头与 sparse body 所需大小，
并检查 MPP 块头步长与像素步长一致。线性格式拒绝压缩专用裁剪字段。

本素材 AFBC 块头/像素宽度均为 3840，存储为 3840×3856，左/顶裁剪为
0/4，分配大小为 30,539,520 字节；线性 NV15 每帧分配为 33,619,968 字节。
EGL 按存储宽高导入单平面 YU10、modifier `0x0800000000000041`，pitch 为
MPP luma 字节步长的 3/2。布局对照公开
[FFmpeg Rockchip 导出实现](https://github.com/nyanmisaka/ffmpeg-rockchip/blob/master/libavcodec/rkmppdec.c)
和 [MPP 缓冲布局](https://github.com/rockchip-linux/mpp/blob/develop/mpp/base/mpp_buf_slot.c)。
PanoRect、Cylinder 与快速投影均在可见区域内做边界判断及采样 clamp，再映射
至存储区域，保留 mask 的原坐标。帧身份、EGL 缓存身份均包含裁剪和存储宽度。
原有 MPP lease、lookahead 和 GPU fence 负责缓冲生命周期；原始图像没有
CPU 解压或拷贝。RGA 显式拒绝尚未实现的 AFBC 转换，只承担最终 RGBA → NV12。

FP16 模型、NPU mask 7、完整 455 帧、seam 960、快速投影及异步 GPU 不变，
录屏服务保持运行，交错整片结果如下（秒）：

| 次序 | 输入 | 导出墙钟 | 完整成片 SHA-256 |
| --- | --- | --- | --- |
| 1 | NV15 | 13.385 | `ce307b4f...394c62` |
| 2 | AFBC | 12.233 | `93561707...1586b9` |
| 3 | NV15 | 13.539 | `ce307b4f...394c62` |
| 4 | AFBC | 12.208 | `93561707...1586b9` |

两组均值的耗时下降约 9.2%，9.1 秒素材仍需约 12.2 秒，未达实时；没有用
降帧或减小输出尺寸换取速度。AFBC 完整 hash 为
`9356170721954b7f1aa85ae9fa3f81768d533738a43c52b3e79d36a4c91586b9`。
记录在 `build/benchmarks/*-afbc-compare-*-full-*/`。

另一次 AFBC 完整导出墙钟 12.178 秒，同样匹配上述 hash。随后软件完整解码
计数为 455 帧，并与保留的 NV15 FP16 快速成片逐帧比较：平均 PSNR 47.21 dB，
最低帧 45.50 dB。这是当前 SDK 两条输入路径的对照，非 DJI Studio 精度验收。
原始解码布局/采样的小差异和后续 NN、补偿、编码共同影响成片；不宣称逐位一致。
完整记录 `build/benchmarks/afbc-quality-v3hcf6mi/`，本次成片已自动删除。

Mac SDK 与初始化契约重新构建通过，描述符回归在本机和板上均通过；包括
压缩存储最小大小、截断、非法裁剪、线性格式误带裁剪、缓存身份及 lease。
两端 13 项 TUI 测试通过，板上实际 TUI 导出完整 455 帧也匹配上述 AFBC
hash，墙钟为 12.416 秒。真实 MPP/GLES/FP16 的四组生命周期回归通过：
NV15 异步快速投影、AFBC 异步快速投影、AFBC 异步 Cylinder、AFBC 同步
Cylinder。测试覆盖错误帧身份、改变裁剪的 pending 输入、未消费推理时
reset/析构、未等待渲染时 reset，以及拒绝将 AFBC 当 CPU P010 或 RGA 线性
输入。这些通过项不替代前文尚未解决的完整 GLES resident 显存复用回归。

本轮 8 份临时视频、269,269,094 字节全部自动删除，描述符临时测试程序也已
清理，仅保留小体积日志与测量 JSON。原 OSV、FP16/INT8 模型及两份代表成片
hash 未变，无 `.work-*` / `.panostitch-*` / `.rknn-*` 测速残留，板上可用
空间约 18.68 GB。汇总为 `build/benchmarks/afbc-sdk-milestone-summary.json`。


### AFBC 下的调度、补偿试验与持续清理（2026-09-10）

继续保持 3840×1920、50 fps、455 帧、seam 960，不修改频率或停止录屏服务。
先用 50 帧定位阶段等待：普通 FP16、显式 INT8、原生 FP16 输入的模型阶段
热均值分别约 17.15、14.78、10.99 ms，但 `dma_prepare` 从 9.15 ms 增至
10.26/10.43 ms，后处理与补偿等待也改变。这些阶段有重叠，不能相加或将
模型阶段节省量直接当作整片收益。原生 FP16 短测约 1.82 秒，对照约 1.87 秒。
补偿 lookahead 在原生 FP16 / 普通 FP16 / INT8 下分别为 1.929 / 2.274 /
2.019 秒，仍无正收益，默认继续关闭。阶段汇总见
`build/benchmarks/afbc-npu-profile-summary.json`。

尝试用 NEON 同时处理补偿统计的三个通道，保持逐行顺序及每次 FP32 加法后
的 FP16 舍入。Mac 与 Rock 5B 各通过 1920 组采集、16 组时域状态和 14 组
非法输入检查。生成图像的局部统计更快，但交错整片对照为：

| 次序 | 原计算方式（秒） | NEON 试验（秒） |
| --- | --- | --- |
| 1 | 12.132 | 12.155 |
| 2 | 12.230 | 12.165 |

全部匹配 AFBC 完整成片 hash `93561707...1586b9`。均值 12.181 对 12.160 秒，
没有足够证据确认整片提速，已撤回生产代码及 `PSK_EDGE_LIGHT_VECTOR` 选项，
重建恢复原程序。仅在忽略的测量目录保留小体积实验 patch 与日志，便于复查，
不留下额外 SDK 接口或默认开关。

恢复原程序后，再交错导出完整素材：普通 FP16 为 12.279 / 12.230 秒，
原生 FP16 输入为 12.312 / 12.307 秒，四份成片均匹配同一 AFBC 完整 hash。
50 帧的局部收益未在整片复现，`PSK_RKNN_NATIVE_INPUT` 继续默认关闭。

这轮 19 份测速视频共 **393,353,494 字节**，均在元数据和哈希检查后自动删除。
没有 `.work-*` / `.panostitch-*` / `.rknn-*` 遗留；板上可用空间约 18.68 GB，
整个测速记录目录仅约 2.56 MB。原 OSV、FP16/INT8 模型及两份代表成片的
SHA-256 均未改变，本地历史构建、参考捕获和未跟踪研究源码保留。本机也未
发现上述临时目录。两端再次通过 6 项测速清理测试，成功、失败、校验失败、
超时、取消及辅助进程退出路径均有覆盖。

后续每次测速继续用 `tools/benchmark_export.py` 的临时目录；短期 helper、
解码原始帧、校准样本和编译检查点也放在独立临时目录，消费结束立即清理。
保留小体积指标、日志和哈希。SIGKILL/断电的残留在续做时确认没有进程使用后
再清理，不按年龄批量删除研究资料。汇总已同步到本地及板上
`build/benchmarks/afbc-followup-cleanup-summary.json`。


### 串行 GPU 阶段诊断与输出流水线对照（2026-09-10）

新增显式 `PSK_GPU_PROFILE_SYNC=1`，默认关闭；不依赖时间戳扩展，也可与原
`PSK_GPU_PROFILE=1` 同时启用。每个已有 GPU scope 前后调用 `glFinish`，
用单调时钟记录提交至完成的墙钟，输出 `gpu_profile_sync ... wall_ms=...`。
这会串行化阶段，包含驱动开销，不能代表正常吞吐或纯 shader 指令耗时；
关闭时不读时钟、不增加 GPU 等待，测速工具记录该环境变量。

AFBC、直接 mesh、FP16、50 帧诊断（各阶段去掉首个样本）的热均值：

| 阶段 | 串行墙钟（ms） |
| --- | --- |
| 最终直接 mesh 投影 | 9.664 |
| PanoRect 双眼渲染 | 1.391 |
| 接缝混合 | 0.560 |
| 单眼模型图准备 | 0.535 / 0.494 |
| 单眼统计模糊 | 0.491 / 0.485 |
| 模型/接缝/运动图打包 | 0.462 |

诊断整次墙钟 2.171 秒，关闭时 1.873 秒，均匹配原 AFBC 50 帧 hash。
这纠正了此前将批次时间戳中的极短最终投影区间当作低开销阶段的风险。
日志及全部 19 类阶段统计见 `build/benchmarks/*-gpu-sync-afbc-50-s1-*/`。

两项试验均已撤回，不新增生产选项：

- 双线性网格：使用 RGBA32F 纹理线性过滤，板上具备所需的
  [GL_OES_texture_float_linear 扩展](https://registry.khronos.org/OpenGL/extensions/OES/OES_texture_float_linear.txt)。
  最终投影诊断均值降至 8.877 ms，但交错完整导出为原三角插值
  12.150 / 12.233 秒、试验 12.031 / 12.019 秒，均值仅减少约 1.4%。
  两种插值成片 hash 不同，未做画质验收，不交付该精度取舍。
- RGA/MPP 输出分线程：三组输出槽保留至编码完成，转换与编码之间增加
  有界队列。交错整片为原输出线程 12.211 / 12.163 秒、分线程
  12.239 / 12.173 秒，全部仍匹配 `93561707...1586b9`，未确认提速。
  RGA 总计仍约 2.53 秒，编码约 7.08 秒；GPU 等待从约 1.77 秒转为
  4.30 秒，等待发生的位置改变，没有改善本配置的总体吞吐。

两项小体积实验 patch 仅保留在忽略的测量目录，生产源码已恢复。后续重点是
减少 GPU 渲染与 CPU 补偿之间的依赖等待，不能将某段耗时下降直接作为整片
提速结论。所有实验保持 3840×1920、50 fps、455 帧、seam 960，录屏服务运行。

Mac SDK 和板上程序重新构建通过；同步诊断下 18 组小图打包与 10 组统计
读回的独立路径对照通过，包含尺寸复用、fallback、所有权和后续 GL 操作。
这不解决或替代前述完整 GLES resident 显存复用问题。板上 6 项测速清理
回归也通过。

原时间戳与同步墙钟同时开启的 50 帧检查也匹配原 hash。时间戳保留原有
128 区间容量限制（报告 128、池满跳过 822、disjoint 丢弃 0），同步墙钟
单独逐段记录。最后关闭全部诊断重新导出 455 帧，墙钟 12.080 秒，仍匹配
AFBC 完整 hash；本轮不宣称新的整片提速或实时达标。

17 份临时视频共 424,456,503 字节全部自动删除，无测速/校准/TUI 临时目录
残留。原素材、模型和代表成片 hash 未变，板上仍约 18.68 GB 可用；两项
录屏服务保持运行。记录仅保留小体积日志、指标与实验 patch，汇总为本地及
板上的 `build/benchmarks/gpu-sync-cleanup-summary.json`。


### 边缘统计的 GLES 算法探针（2026-09-10）

先补测 AFBC 下的完整补偿 lookahead：关闭为 12.127 / 12.300 秒，开启为
15.424 / 15.498 秒，四份 455 帧成片都匹配 AFBC 基线 hash，默认继续关闭。
短测不能替代完整调度验证，记录为 `build/benchmarks/*-afbc-comp-full-*/`。

新增可选手动目标 `pano_probe_gles_edge_statistics`，源码
`tools/probe_gles_edge_statistics.cpp`。只生成输入图像，不读取 OSV、模型或
参考捕获，不写图像/视频。Linux 上检测到 EGL/GLES 头文件和库即可显式构建，
无需 MPP/RGA；`EXCLUDE_FROM_ALL` 保持正常构建范围不变。

```sh
cmake --build build/linux --target pano_probe_gles_edge_statistics -j4
build/linux/pano_probe_gles_edge_statistics
```

探针移植 `DjiEdgeCompensationFrameInput` 的全部采集字段：双眼有效列计数、
匹配列计数、四条亮度曲线、双眼 64×16 直方图和双眼区域颜色/样本数。
第一遍扫描列计数，第二遍按眼、列和独立统计区域并行。每个区域的 FP32
加法后 FP16 舍入仍按原 y 顺序执行，不进行改变顺序的半精度并行归约。
输入使用与常驻统计图相同的 RGBA8 UNORM 格式，覆盖 RGBA/BGRA 和翻转行。

CPU 生成高度相关的小型查表：沿用已有 Metal reciprocal 实现，并对实际
浮点 t 值做整数 lower_bound，得到每个重叠高度、每个区域的精确行范围。
这只跳过不属于该区域的行，避免用近似除法改变边界。列 bin 先连续复制到
CPU 缓冲，再按连续列归并，避免逐标量访问映射内存。返回数据拥有独立存储。

144 组生成输入逐字段、逐位匹配独立的 CPU mask + 两次 light collector，
没有放宽容差。覆盖宽 32/65/128/1919/1920、高 1/7/64/146/384、奇数 padding、
四种 alpha 分布、阈值 0/.08/1，以及双眼分别扫过 0..146 / 0..384 每种重叠
高度。两次最终运行均通过，日志 `gpu-edge-packed.log`、`gpu-edge-final.log`。

1920×146 BGRA8、CPU/GPU 交错的十次热样本中位数（毫秒）：

| 输入 | CPU 融合采集 | GPU 采集、读回及 CPU 归并 |
| --- | --- | --- |
| 全有效 alpha | 4.110 / 4.131 | 2.445 / 2.388 |
| 带 alpha 边界 | 2.305 / 2.278 | 1.983 / 2.031 |

每次读回 791,040 字节；最后一次全有效输入的 dispatch+map 约 1.726 ms，
CPU 解包/归并约 0.668 ms。计时不含初始化、表生成及 CPU 图像上传，假设生产
接入时统计图已在 GPU；当前只是独立算法探针，尚未接入 SDK 成片流水线，
不宣称整片提速或完整 1:1 验收。最初单线程负责整列的版本约 9.29 ms，
拆分区域后约 5.20 ms；保留小体积源码快照和日志供后续复查。

下一步需要把这些统计接入常驻 GPU 补偿路径，缓存高度/阈值表，并验证与
ordinary 补偿并行后的完整关键路径、生命周期和成片 hash。不能直接将
本探针约 1.7 ms 的局部节省量相加到完整导出收益中。Mac SDK 重新配置及
构建通过，生产 SDK 和导出程序的算法/默认设置在本轮没有变化。

本轮四份调度对照视频共 174,052,540 字节已自动清理。新探针的可重建二进制
及目标文件共 579,408 字节也已核对无打开句柄后删除，源代码与 CMake 目标
保留。没有测速临时目录残留，素材、模型及代表成片 hash 未变，板上仍约
18.68 GB 可用；汇总为 `build/benchmarks/gpu-edge-cleanup-summary.json`。


### 常驻 GPU 边缘统计接入（2026-09-10）

`PSK_GLES_EDGE_STATISTICS=1` 显式启用，默认关闭。统计 shader、精确范围表
和解包逻辑抽到 `src/internal/gles_edge_statistics.hpp`，手动探针与 SDK 共用。
后端直接使用已存在的 RGBA8 blur 纹理，物理 RGBA、翻转行；不上传或读回
全幅 warp。高度/阈值表和输出 SSBO 各复用一份，宽 32..1920、高 1..384；
更大的公共 API 输入保留原 CPU 采集。最大输出 SSBO 791,040 字节，CPU bin
暂存 245,760 字节，表最大 40,032 字节，没有随帧数增长的缓存。

`prepareAiOverlap` 接受可选的边缘差异阈值；省略时不额外采集。返回的可选
`edge_statistics` 拥有独立存储，可交给 `processStatisticsForRender`。消费者
核对宽高、阈值和全部数组尺寸，然后保留 ordinary 分析与 edge solver 的
并行方式。normal resident、CPU 输入 resident 和 prepare-next 回调均接通；
补偿历史仍在完整 blend 成功后提交，失败/异常和 reset 不保留后台 GPU 引用。

144 组独立探针仍逐字段逐位匹配 CPU mask/light 原函数。新增
`pano_test_gles_resident_images --edge-statistics-only`，从生成的 DMA 图像
实际经过 PanoRect、warp、crop、blur，逐位比较 GPU 统计与读回小图的 CPU
独立采集：24 组尺寸/阈值包含上限、奇数尺寸、fallback、缓存重用及结果保活；
8 帧连续分析交替 use_lsc，与原补偿参数及 Cylinder payload 相同；56 个
错误元数据/数组输入都不推进历史。实际 RKNN prepare-next 的错误返回、异常、
不提交历史和 reset/replay 对照也通过。Mac SDK 构建及 9 项 edge/compensation
CTest 通过。这些独立用例不解决前述 Mesa 完整 resident 序列复用故障。

同轮交错实测，AFBC / async / direct mesh / FP16 core7 / seam960，输出保持
3840×1920、50 fps：

| 帧数 | CPU 边缘采集（秒） | GPU 边缘采集（秒） |
| --- | --- | --- |
| 50 | 1.869937 | 1.819734 |
| 455，第 1 轮 | 12.182041 | 11.917246 |
| 455，第 2 轮 | 12.381715 | 11.863043 |

完整导出均值 12.281878 → 11.890145 秒，时间减少约 3.2%。50 帧和 455 帧
分别仍匹配 `d3fa72af...25d0f1` 与 `93561707...1586b9`，没有缩图、减帧或
降低接缝宽度。仍未实时，也不代表原版 1:1 验收。记录为
`build/benchmarks/*-afbc-edge-gpu-*/`。环境开关加入测速 JSON，GPU 同步诊断
增加 `ai.edge.statistics`，CPU `resident_statistics` 包含新增读回/解包。

```sh
PSK_DMA_DIRECT_MESH=1 PSK_GLES_EDGE_STATISTICS=1 \
python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

最终构建的 AFBC/MPP 异步生命周期在默认调度和补偿 lookahead 两种方式均通过，
原有 10 组统计打包测试也通过。开启 GPU 边缘统计、沿用 NV15 标准 Cylinder
及同步投影的完整 455 帧输出仍为 `709ef92e...563619`（单次 16.493 秒，仅作
兼容性检查，不据此宣称该配置的 A/B 加速）。开启逐阶段同步诊断的 AFBC
50 帧也保持原 hash；边缘 GPU 阶段去除前两帧的串行墙钟均值约 0.778 ms，
包含提交、驱动及完成等待，不能当作正常调度的纯 kernel 耗时。

本轮 8 份临时视频共 221,744,427 字节全部自动删除；可重建探针二进制和
目标文件共 581,104 字节在核对无打开句柄后移除。没有 `.work-*` 残留，
素材、两份 RKNN 模型和代表成片 hash 未变，录屏服务仍运行，板上约
18.68 GB 可用。日志及汇总保存在本地和板上的
`build/benchmarks/gpu-edge-integration-summary.json`，不保留新的测量成片。

### GPU 边缘统计后的 NPU 组合与普通补偿探针（2026-09-10）

在 `420aa75` 上保持 AFBC / async / direct mesh / GPU edge / seam960，
重新交错测量完整 3840×1920、50 fps、455 帧素材：

| NN 输入 | 第 1 轮（秒） | 第 2 轮（秒） | 均值（秒） |
| --- | --- | --- | --- |
| FP16 模型，普通输入，core7 | 11.814859 | 11.967990 | 11.891425 |
| FP16 模型，原生输入，core7 | 12.303539 | 12.306254 | 12.304897 |
| 实验 INT8 模型，core1 | 11.705458 | 11.653798 | 11.679628 |

原生输入约慢 3.5%，仍默认关闭。FP16 两种输入的成片 hash 全部保持
`93561707...1586b9`；INT8 两次全片 hash 相同，为
`fe1c6e80d3799d72c87450c17be9fcaeec30daf56c774b92a614a4a80fa0f444`，
但它与 FP16 算法结果不同，约 1.8% 的时间缩短不作为精度验收或默认切换依据。
记录 `build/benchmarks/*-edge-npu-full-*/`。这里的文件验证为流元数据与 hash，
没有新增 INT8 画质或逐帧解码验收。

50 帧诊断去掉前两帧后，原生输入把 `ai_model` 从 16.508 降至 11.054 ms，
但 `dma_prepare` 9.451 → 10.606 ms、`ai_postprocess` 2.963 → 5.167 ms、
`resident_statistics` 5.115 → 6.538 ms；各区间含重叠和等待，不相加。
原生输入再叠加补偿 lookahead 的短测为 2.023 秒，未据此推广到默认调度。
普通补偿的 CPU histogram/color 在普通 FP16 诊断中约 1.482 / 0.956 ms，
因此下一步继续减少它们与 GPU 常驻图像之间的传输和采集工作。

新增手动目标 `pano_probe_gles_ordinary_statistics`，只生成图像和元数据，不读
OSV、模型或私人捕获；不写图像/视频，不进入默认构建。需要 EGL/GLES，
无需 MPP/RGA。Mac SDK 重新配置及构建通过，生产 SDK 算法和默认配置未变。

```sh
cmake --build build/linux --target pano_probe_gles_ordinary_statistics -j4
build/linux/pano_probe_gles_ordinary_statistics
```

探针将 ordinary histogram 与颜色统计放到 GLES，分四步：有效列计数、
直方图/比较 mask、颜色候选、紧凑打包及整数直方图归并。颜色候选分别按
比较 mask 采集，或在 overlap > .95 时接受整列；均保留原来的逐 y 次序和
每步 FP16 累积。未来 CPU gray/block 分析只需按列选择已有候选，可避免把
metadata 再上传给 GPU，也可省去 CPU 统计小图和比较 mask 的读取。此轮
只验证采集算法，尚未把该候选接口接入 SDK 的补偿状态机或成片路径。

高度查表保留 CPU 的阈值半精度舍入和 overlap 判定。匹配判据中的三次
half 除法比较改为与精确舍入中点的比较，并保留偶数尾数的 tie 规则。
对所有正有限 binary16 分母逐个检查临界点附近的 half 分子及两端值，
663,226 个判据与 CPU float 除法后 half 舍入一致；分子方向的两个判据均
单调，因此该检查覆盖可能改变真假结果的边界。没有采用近似 reciprocal。
GPU 初始化还核对两眼四通道的全部 256 个 UNORM8 值，共 2,048 项，要求
float 读取逐位等于 CPU byte/255，匹配 histogram 的 half 与 color 的 float
两种读取精度。其他驱动若不满足该条件，探针明确失败，不放宽容差。

168 组生成输入同时核对完整结果和紧凑结果：RGBA/BGRA、奇数 padding、
行翻转、宽 1/33/65/1919/1920、高 1/7/64/146/384、四种 alpha/灰度图案、
阈值对 0/0、.18/.22、1/1、1/0，以及两眼分别扫过 0..146 / 0..384 每个
重叠高度。有效列、matches、比较 mask、灰度和 bin、两种颜色候选的全部
counts/Y/Cr/Cb 均逐位匹配独立 CPU 函数。紧凑 bin 还匹配原 CPU reduce，
包括宽不足 64、奇数 block 和最后一块的余数。

1920×146 BGRA8、CPU/GPU 交错十次热样本的最终中位时间（毫秒）：

| 图案 | CPU histogram + 一种 color | GPU histogram + 两种 color + 紧凑读回 |
| --- | --- | --- |
| 全有效 alpha | 4.320 | 3.123 |
| 带 alpha 边界 | 2.416 | 2.414 |

最终紧凑读回 311,808 字节，解包约 0.31 ms；相比最初读回 668,160 字节，
少 356,352 字节。完整比较 mask 仅用于验证，正常探针计时保留在 GPU。
计时不含纹理上传、shader/context 和高度表建立，也不含 CPU gray/block/
solver；两种路径均假设这些状态分析在采集后另行执行。GPU 逐阶段强制同步
诊断约为 alpha .245、histogram 1.097、color 1.089、pack/reduce .175 ms，
只用于定位，不能把该串行诊断当作整片正常调度耗时。边界图案尚无确定的
局部收益，更不能从该探针宣称新的整片加速或实时达标。

本轮 10 份测量视频共 278,195,681 字节全部自动删除；一次 INT8 命令参数
误写在解析阶段退出，已改用 `--rknn-int8-model` 重跑，失败日志保留但不计入
性能样本。新探针二进制和目标文件共 359,984 字节在核对无打开句柄后移除。
没有 `.work-*` 残留，素材、模型和代表成片 hash 未变，两项录屏服务仍运行，
板上约 18.68 GB 可用。保留小日志、指标和源码快照；汇总为本地及板上的
`build/benchmarks/ordinary-gpu-summary.json`。下一步是接入常驻统计纹理和
ordinary CPU 状态分析，验证整片 hash、生命周期及实际导出收益。

### 普通补偿接入常驻 GPU 流水线（2026-09-10）

新增显式 `PSK_GLES_ORDINARY_STATISTICS=1`，默认关闭。与边缘统计相同，
直接从原有 RGBA8 blur 纹理采集。shader、半精度比值边界、高度/阈值表和
紧凑解包抽到 `src/internal/gles_ordinary_statistics.hpp`，SDK 与原探针共用。
程序/表/原始 SSBO/紧凑 SSBO 各复用一份；宽 1..1920、高 1..384，超出时
保留 CPU 采集。原始 SSBO 最大 3,617,280 字节，紧凑 SSBO 和 CPU 解包暂存
各最大 311,808 字节，表最大 3,080 字节，没有逐帧累积的缓存。第一次启用
会在同一 GLES 上下文验证两眼四通道的全部 byte/255 float 值，失败则返回
unsupported；临时验证纹理和缓冲在成功或失败路径都释放。

`GpuAiStatisticsRequest` 包含尺寸、ROI、两种采集阈值与 `retain_images`。
旧公共重载保持返回小图；内部 `forAnalyzer` 请求允许省略。只有两个补偿器
都获得预计算结果才不读取 CPU 统计图。单项关闭、阈值未请求或尺寸超界时，
仍保留原分析所需的图像。`processStatisticsForRender` 验证几何、阈值、
数组长度、有限值及计数范围；两个有效预计算输入齐全时才接受空 image views。

CPU 普通补偿从原 sum/count 做同一 FP32 平均计算，沿用原 boundary、gray、
solver 和历史更新；按 gray/block 判据选取 GPU 预先生成的颜色候选。
normal resident、CPU 输入 resident、prepare-next 回调均已接通，结果拥有
独立向量，不把 GL 引用交给 CPU worker。最终 blend 失败或回调失败/异常
均不提交候选历史。

共享探针仍通过 168 组原始及紧凑字段逐位对照、663,226 个 half 比值边界和
2,048 项 UNORM float 值检查。新增手动
`pano_test_gles_resident_images --ordinary-statistics-only`，实际执行生成
DMA 图像的 PanoRect → warp → crop → blur：24 组尺寸/阈值、边界形状和
fallback；8 帧连续分析同时对比原 CPU、保留小图和省略小图；128 个错误
metadata/数组/数值输入不推进历史，缺少一种结果时空图像被拒绝；四种独立
开关组合与 reset 后数据保活均通过。RKNN callback 的失败、异常及重放、
MPP/AFBC async 在默认和补偿 lookahead 下的生命周期通过。Mac SDK 构建
及 9 项 edge/compensation CTest 通过。这不解决前述 Mesa 完整 resident
序列的显存复用问题，也没有以独立测试替代该已知限制。

AFBC、async、直接 mesh、FP16 core7、GPU edge、seam960 的交错实测：

| 输出 | CPU ordinary（秒） | GPU ordinary（秒） |
| --- | --- | --- |
| 50 帧 | 1.819774 | 1.772389 |
| 455 帧，第 1 轮 | 11.866196 | 11.266438 |
| 455 帧，第 2 轮 | 11.960007 | 11.312378 |

完整均值 11.913102 → 11.289408 秒，缩短约 5.2%。全部仍为 3840×1920、
50 fps，两个完整 GPU 结果与控制组均匹配 `93561707...1586b9`；50 帧仍为
`d3fa72af...25d0f1`。不是降低分辨率/帧数/接缝宽度的结果，也不代表实时或
原版 1:1 验收。记录 `build/benchmarks/*-ordinary-gpu-integration-*/`。

以 1920×146 统计图为例，原 GPU edge 路径需要两图 2,242,560 字节加边缘
统计及边界；普通采集加入后用 311,808 字节紧凑结果替代这两图，少读回
1,930,752 字节。50 帧普通调度 profile 去掉前两帧后，`resident_statistics`
约 4.831 → 4.647 ms，`resident_analysis` 约 3.420 → 2.323 ms；新普通
boundary/gray、颜色选择、solve 分别约 .206/.038/.553 ms。与此同时
edge solver 的诊断区间从 .669 增至 2.049 ms，后续仍需检查 CPU 任务的
实际调度；这些区间含重叠与等待，不相加或等同于纯运算耗时。

开启逐阶段同步 GPU 诊断的 50 帧仍匹配原 hash，耗时 2.121 秒，只作诊断。
GPU ordinary 加上 GPU edge、沿用 NV15 标准 Cylinder 和同步投影的完整
455 帧仍为 `709ef92e...563619`（15.879 秒，仅作兼容性检查）。本轮新增
环境开关也记录在 `benchmark_export.py` JSON 中。

TUI 的同一完整配置也已运行，11.370 秒完成，455 帧 hash 与 CLI 相同。
同步诊断中 ordinary GPU 阶段（去除前两帧）串行墙钟约 1.505 ms，含提交、
驱动与完成等待，不作为正常 GPU kernel 时间。运行命令见部署文档的
“可选 GPU 普通补偿统计”。

本轮 11 份临时视频共 273,458,820 字节全部自动删除；新重建的探针二进制
和目标文件共 353,784 字节在核对无打开句柄后移除。清理工具 6 项回归通过。
没有 `.work-*` 残留，素材、模型、代表成片 hash 未变，录屏服务仍运行，板上
约 18.68 GB 可用。日志和汇总保存在本地及板上
`build/benchmarks/ordinary-gpu-integration-summary.json`，不保留新的测量成片。


### 紧凑统计后的 CPU 补偿调度（2026-09-10）

在 `e0cfa9c` 上，仅改变两份 GPU 预计算统计齐全后的 CPU 执行方式。50 帧
profile 中原 edge worker 有 35 帧在小核 CPU3 执行；调用线程顺序执行的
50 帧均落在 CPU4–7 大核。去除前两帧后，edge solver 均值从 1.839 降至
0.631 ms，完整 resident analysis 从 2.135 降至 1.729 ms。没有设置 affinity
或修改 governor；这是本次调度观察，不能将阶段之和当作整片收益。
反向把 ordinary 放到 worker 的 50 帧为 1.820 秒，慢于原调度 1.769 秒，未保留。

关闭 profile，保持 AFBC / async / direct mesh / 两项 GPU 统计 / RKNN FP16 /
seam960，完整输出仍为 3840×1920、50 fps、455 帧：

| CPU 补偿调度 | 第 1 轮（秒） | 第 2 轮（秒） | 均值（秒） |
| --- | --- | --- | --- |
| 原 edge worker + ordinary caller | 11.262337 | 11.268059 | 11.265198 |
| ordinary、edge 在 caller 顺序执行 | 10.916511 | 11.022013 | 10.969262 |

整片耗时减少约 2.6%。最终代码移除实验调度开关与 CPU 位置打印，只在两份
预计算结果均存在时顺序执行；CPU 图像采集及单项预计算继续原 worker 调度。
所有分支都在分析完成后构建候选帧，仅成功时提交历史。最终无实验开关 CLI
复测 10.974071 秒、TUI 11.119893 秒，所有完整成片 SHA-256 均为
`9356170721954b7f1aa85ae9fa3f81768d533738a43c52b3e79d36a4c91586b9`。
仍未达到 9.1 秒素材实时导出；此次文件验证是 ffprobe 元数据和 hash，未新增
逐帧解码、Main10、音频或原版 1:1 验收。

macOS SDK 构建和 9 项补偿/边缘回归通过。板端紧凑统计的 24 组尺寸/阈值、
8 帧历史、128 个错误输入、4 种开关组合通过；RKNN 回调错误/异常不提交历史、
reset 两帧重放，以及真实 MPP 在补偿 lookahead 关闭/开启时的生命周期通过。
这些独立测试不改变前述 Mesa 默认缓存下完整组合用例的未解决状态。
实验补丁与日志保留在 `build/benchmarks/cpst-schedule-experiment.patch`、
`*-cpst-schedule-*`、`cpst-caller-*.log`，完整汇总在本地及板上的
`build/benchmarks/cpst-caller-summary.json`。

### 持续清理复查（2026-09-10）

本轮 9 份测速视频共 273,380,697 字节，全部在元数据和 hash 验证后自动删除；
成功、失败、验证失败、超时、SIGTERM 及遗留子进程清理的 6 项工具测试通过。
板上和本地没有测速 `.work-*` 残留。本轮没有额外构建独立探针程序。

另核对旧源码/头文件传输包的 294 个成员，均有保留的部署文件或本地 Git blob，
确认无打开句柄后删除板上 46 个压缩包、764,613 字节。本机相同的两个传输包
也已删除，共 52,466 字节；18 个含未匹配历史成员的小包继续保留。清单分别为
`build/cleanup/2026-09-10-transfer-inventory.json`、`2026-09-10-transfer-cleanup.json`
和 `2026-09-10-local-transfer-cleanup.json`。没有解包产生新的副本。

原 OSV、FP16/INT8 模型与代表成片 hash 未变，原始捕获、研究源码和构建目录
继续保留。两项用户录屏服务仍运行，未进行启停；板上可用空间约 18.68 GB。
后续实验继续使用 `tools/benchmark_export.py`，只保留小体积日志、参数和指标。


### 最终投影实验与 GPU → RKNN 原生输入验证（2026-09-10）

在 `9bf86d6` 的双 GPU 统计、调用线程补偿基础上继续测量，保持 AFBC / async /
直接 mesh / FP16 / seam960 / 3840×1920 / 50 fps / 全部 455 帧。

两项投影实验均已撤回，生产 shader 和环境变量保持 `9bf86d6`：

- 无 edge 参数时将对应 shader uniform 编译为常量零。两轮原路径为
  10.818089、10.915861 秒，精简后为 11.067614、10.966171 秒，hash 一致但
  没有收益。50 帧串行 GPU 诊断中的投影均值为 9.641/9.750 ms。
- 网格插值合并三角分支、用选择表达式取顶点。50 帧投影诊断为
  9.640/9.634 ms，未提速；输出 hash 从 `d3fa72af...25d0f1` 变为
  `c0e3541ccfc37232b599220f8205f2dfc1cbb93a6cfd3c73d067901e6b35cf57`，
  检查明确失败，没有推进到全片或保留该代码。未将其当作等价优化。

重新测量 NPU 组合：50 帧普通输入/core7、原生输入/core7、原生/core3、
原生/core1 分别为 1.719026、1.717953、1.770001、1.768699 秒，hash 一致。
core7 原生输入的 model 阶段从约 16.669 降至 10.811 ms，但 GPU prepare /
postprocess 等等待增加。关闭 profile 后，完整交错测量如下：

| RKNN FP16 输入，core7 | 第 1 轮（秒） | 第 2 轮（秒） | 均值（秒） |
| --- | --- | --- | --- |
| 普通输入 | 10.768475 | 11.067596 | 10.918036 |
| 原生输入，CPU 写 DMA | 11.112323 | 11.106560 | 11.109441 |

均保持 `93561707...1586b9`，没有整片收益，原生输入继续默认关闭。未改变
NPU 核数、系统频率或 CPU 绑定，也未用单阶段时间替代完整导出耗时。

新增手动目标 `pano_probe_rknn_gles_input`，验证 GPU 直接写入 RKNN 分配的输入
DMA 缓冲。每眼 native NHWC FP16 为 552,960 字节、offset 0；以线性
RGBA8 1440×96、pitch 5,760 导入 EGL。compute shader 将两个原始 `[0,255]`
FP16 值打包到每个四字节 texel 中，保留原图的 UNORM8 与 alpha 判定，不提前
执行模型归一化。模型、图和输出格式均未改变，不需要浮点 DMA 纹理格式。

在板上 Mesa 25.2.8 / RKNN 2.3.2 下通过：

- 8 组生成 RGBA/BGRA、padded rows、零值/255/渐变/随机、alpha 0/127/128/255，
  每组 552,960 个输入 half 分量及 92,160 个模型输出 half 分量逐位一致。
- 销毁并重建 EGL，重新导入同一组 NPU 分配；另 8 组变化的输入从 GPU 完成
  直接进入 NPU，不经过 CPU 输入读回或 cache invalidate，模型输出仍逐位一致。
- INT8 模型明确被 FP16 布局检查拒绝。macOS SDK 构建通过，手动目标不会加入
  普通构建；探针源码不使用 OSV 或私有捕获，也不生成图片/张量/模型文件。

该结果验证互通和数据一致性，**还没有接入正式导出流程，也不是新的整片提速**。
下一步需将已有 resident RGBA8 模型纹理直接写入有独立生命周期的 NPU 输入槽，
保留原 UNORM8 舍入，处理推理与下一帧准备之间的缓冲复用，并验证异步完成、
reset 和全片性能。当前探针上传生成图像，使用 glFinish 建立 GPU → NPU 顺序；
生产路径尚未增加这种同步或改动现有 MPP/RGA 链。

编译/运行入口及契约见 `tools/nn/rknn-ordinary.md` 的 GLES 输入章节。探针日志
为 `build/benchmarks/rknn-gles-input-final-probe.log`，各投影和 NPU 测速记录分别
为 `*-direct-specialize-*`、`*-direct-select-*`、`*-compact-npu-*`；两个撤回实验
只留小体积 patch。汇总 `build/benchmarks/gles-rknn-interop-summary.json` 同步保留
在本地和板上。

本轮 18 份测速视频（含 hash 检查失败的一份）共 389,110,536 字节全部自动删除；
检查无打开句柄后，删除新探针二进制和目标文件共 190,592 字节。没有 `.work-*`
或 `.panostitch-*` 残留。原始素材、模型、代表成片、研究源码及既有构建目录保留，
两项用户录屏服务仍运行，板上可用约 18.68 GB。实时、Main10 输出、音频、原版
1:1 精度及前述 Mesa 完整组合用例问题仍未完成。

### 重复中间产物补清（2026-09-10）

再次核对本地和 Rock 5B，没有测速 `.work-*` 或 TUI `.panostitch-*` 残留。
删除前逐项比较大小及 SHA-256，并检查无打开句柄；本次删除：

- 本地 `compblend-math48-asan.bin`、`correct-math54-asan.bin`、
  `seam-math48-asan.bin`，共 283,817,024 字节。对应 `*-board.bin` 内容完全
  相同且继续保留；原始 Metal 捕获、历史构建及研究源码保留。
- 板上 `build/rknn-packages/dependencies/` 下重复的 RKNN Toolkit 2.3.2 wheel，
  36,415,792 字节。内容相同的顶层 wheel、其余离线依赖及已安装环境保留。

合计删除文件逻辑大小 320,232,816 字节，不将其等同于文件系统立即回收量。
两份清单为 `build/cleanup/2026-09-10-duplicate-local-outputs.json` 和
`2026-09-10-duplicate-wheel.json`，均同步到两端。板上原 OSV、FP16/INT8 模型
及代表成片再次通过 hash 检查，两项用户录屏服务仍运行，可用约 18.72 GB。

后续每轮实验继续用 `tools/benchmark_export.py` 管理测速视频；独立探针的
可重建程序和目标文件在验证完成、进程退出后清理。只保留小体积日志、参数、
hash、汇总及需要继续使用的对照数据，传输优先直接同步明确文件，避免新增归档。

### GPU → RKNN 输入接入 SDK（2026-09-10）

基于 `0b602b8` 将上节互通探针接入正式 resident GLES / RKNN FP16 / DMA
导出链，新增显式 `PSK_RKNN_GPU_INPUT=1`，默认关闭。`PSK_RKNN_NATIVE_INPUT`
须为 unset/0，INT8、非 resident GLES、非普通 source AI 配置明确报错。

保留两张 960×96 RGBA8 模型纹理的量化、方向与 alpha 判定，compute shader
直接写入 RKNN 分配的三组输入对，共 3,317,760 字节。每眼使用 1440×96
RGBA8 DMA 视图传输 NHWC FP16 位模式，不提前归一化。删除这条分支的两张
CPU 模型图及 host 输入张量，每帧少读回 737,280 字节模型图；seam/motion
小图和模型输出继续供现有 CPU 后处理使用，不称为全部算法零拷贝。

新增 opaque `DjiAiModelDmaInput`，复制共享同一次预约；只能 prepare 一次、
predict 一次。池满拒绝覆盖，预约可与单个推理调用并行，reset/析构仍需先
join。GPU native fence 保活输入与此前提交的 DMA 帧，推理线程等待 sync fd，
不调用 EGL。放弃最后一个输入句柄时也等待完成并归还预约，防止多个 GLES
会话的 completion 队列把三个输入槽永久占满。GPU 失败路径先完成已提交任务。
EGL 缓存仅保留 allocation fd，和输入预约解耦；关闭视频 allocation cache
也不让纹理缓存持有 NPU 预约。旧输入保活旧 RKNN context，但新模型拒绝消费。

生成图的 32 组输出 half bits 与普通 FP16 输入一致，seam/motion 逐字节一致，
覆盖 packed/unpacked、常规/特殊 motion grid、allocation cache 开关、复制、
池满恢复、重复调用、跨模型、GLES 与模型 reset。真实 MPP/AFBC 的同步、异步、
compensation lookahead 0/1 均通过三帧顺序、变更输入拒绝、未消费 pending 的
reset/析构及重新初始化测试。回调测试对照普通 CPU 输入的两帧结果，并覆盖
准备完成后返回错误/抛异常，补偿历史不提交、reset 后重放。

保持 3840×1920、50 fps、seam960、AFBC / async / direct mesh / 双 GPU 统计，
完整 455 帧、9.1 秒素材的交错测量：

| 模型输入 | 第 1 轮（秒） | 第 2 轮（秒） | 均值（秒） |
| --- | --- | --- | --- |
| 普通 FP32 输入转换 | 10.923334 | 10.921477 | 10.922406 |
| GPU DMA FP16 输入 | 11.154409 | 11.002232 | 11.078321 |

所有完整文件均匹配 `93561707...1586b9`。没有整片提速，因此不改变默认路径。
GPU 输入加 compensation lookahead=1 的 50/455 帧为 1.971323/13.258693 秒，
hash 一致但更慢，调度开关同样保持默认关闭。50 帧普通/GPU 输入 profile
去除前两帧后，model 约 16.868→10.537 ms，而 prepare 8.307→10.583 ms、
postprocess 2.842→7.466 ms、statistics 4.644→5.624 ms。这些区间包含调度和
等待且相互重叠，不相加、不以单阶段减少替代整片收益；后续需检查推理线程
与 CPU 后处理的实际调度，以及 GPU 提交的等待。

板端完整构建时发现既有 temporal fixture 缺少 `<cstdint>`，已单独修复提交
`b4cc369`，后续完整构建通过。macOS SDK 构建及 temporal、AI pipeline、
stitcher 三项测试通过，GPU compute 测试在该平台按现有能力检查跳过。
详细记录使用 `build/benchmarks/rknn-dma-sdk-*.log` 和 `*-rknn-dma-sdk-*/`，
测速视频继续自动清理。完整 Mesa 默认缓存组合用例、实时、Main10 输出、
音频及原版 1:1 精度仍未完成。

最终加入三会话放弃结果后重新申请全部输入槽的回归，并通过。板端三项 CTest
（temporal、GPU compute、stitcher）、原 FP16/INT8 混合输入回归、六项测速
清理测试以及最终 MPP 三种调度组合均通过。四种错误配置（非法开关值、
CPU-native 冲突、关闭 resident、INT8）均按预期拒绝，未留下临时产物。

最终 TUI 的 AFBC 快速整片为 11.103405 秒，455 帧 hash 仍为
`93561707...1586b9`；GPU 模型输入搭配 NV15、标准 Cylinder、同步输出的整片
为 15.294496 秒，保持 `709ef92e...563619`。此项仅作路径兼容检查。
本轮 11 份临时测速视频共 312,871,326 字节自动删除，未新建独立探针程序，
无 `.work-*`/`.panostitch-*` 残留。原始 OSV、模型及代表成片 hash 未变，
两项用户录屏服务仍运行，板上可用约 18.68 GB。完整汇总和小体积日志同步保留
在两端 `build/benchmarks/rknn-dma-sdk-summary.json` 及同目录；没有保留新测速成片。

## NN 后处理调度与计时修正（2026-09-10 续做）

Linux 追加可选 `PSK_PROFILE_THREAD=1`，仅在 `PSK_PROFILE=1` 时记录。
原 `profile stage=... ms=...` 前缀保留，追加 `thread_ms`、`start_cpu`、
`end_cpu`；线程时间不包含行工作池的其他线程，CPU 编号只是区间两端采样，
不能当作完整调度轨迹。AI 后处理进一步标记 validate/resize、mask、seam、
upscale、temporal、finish，默认关闭，不改变算法或 CPU 亲和性。

50 帧诊断发现，GPU 模型输入模式下部分后处理落在小核，增长主要体现为调用
线程的实际 CPU 时间。临时只将 NN 调用线程限定到板上允许使用的大核 4–7：
GPU 输入后处理热均值从 6.910 ms 降到 3.483 ms，但该阶段缩短未转化为整片
收益。实验保留原 affinity 并在作用域退出时恢复；没有调整系统频率、其他
工作线程或录屏服务。实验代码已撤回，只保存小体积 patch 和测量记录。

完整 455 帧、3840×1920、50 fps、seam 960、AFBC、直接 mesh、异步 GPU、
两项 GPU 补偿统计、RKNN FP16 core mask 7，按正序和倒序各一轮交错测量。
所有输出均为既有 `93561707...1586b9`，计时均使用本轮修正的阻塞等待入口：

| 输入及 NN 调度 | 第一次（秒） | 第二次（秒） | 平均（秒） |
| --- | ---: | ---: | ---: |
| 普通输入，原调度 | 10.847427 | 10.882283 | 10.864855 |
| GPU 输入，原调度 | 10.986859 | 11.026624 | 11.006742 |
| GPU 输入，仅后处理限定大核 | 11.042579 | 11.024317 | 11.033448 |
| GPU 输入，模型及后处理限定大核 | 11.051757 | 11.076382 | 11.064070 |

GPU 输入继续默认关闭；不保留 `PSK_NN_CPU_AFFINITY` 实验开关。计时修正
提交 `3046946` 消除了旧等待轮询的额外延迟，不能把新旧测速值之差称为算法
提速。撤回调度实验后的普通输入整片复测为 **10.956080 秒**，hash 相同；
9.1 秒素材仍未达到实时，Main10、音频、完整 Mesa 组合及 1:1 验收仍待完成。

两端完整构建通过；Mac 的 temporal、AI pipeline、stitcher，以及 Linux 的
portable temporal、GPU compute、stitcher 通过，Linux 回归开启线程诊断。
测速脚本的 8 项清理/计时回归在两端均通过。

本轮 19 份测速视频共 **432,624,505 字节**全部自动删除。最终清点发现早期
遗留的 `pano_test_gles_nv12_planes`、`pano_probe_mpp_afbc` 二进制及两个对象
文件，共 359,056 字节；确认没有进程使用后记录 hash 并删除。它们的
`EXCLUDE_FROM_ALL` 配置在两端已一致，普通构建不会生成；未新建独立探针。
清单为 `build/cleanup/2026-09-10-post-schedule-probes.json`，完整测量汇总为
两端 `build/benchmarks/post-schedule-summary.json`。没有 `.work-*` 或
`.panostitch-*` 残留，原 OSV、模型及代表成片再次通过 hash 校验，两项录屏
服务仍运行，可用空间约 **18.67 GB**。

## 两帧预取与补偿计算重叠（2026-09-10 续做）

DMA 同步和异步入口增加接收 N+1、N+2 的重载。首帧仍先准备 N+1，后续在
当前帧 CPU 补偿计算期间准备 N+2；推理及 temporal 始终在原串行工作线程
按序执行。两个 pending 项保留输入、几何和 PanoRect，消费时向前移动。
输入池仍为三槽，GPU PanoRect 也使用已有三槽上限，没有无界预取。
所有公告均取值快照，后续调用必须重复仍待处理的 N+1 描述符与 lease；
第二项传空可按序退回单帧预取。准备失败会使当前调用失败，推理错误在消费
对应帧时返回；失败、reset、析构均先等待两个 pending，再释放相关资源。

CLI/TUI 通过 `PSK_DMA_AI_LOOKAHEAD=2` 选择两帧预取，默认仍为 1；CLI
拒绝其他值。需要 resident ordinary AI 和并行 DMA 流程。可选
`PSK_CPST_BIG_CPU=1` 只在补偿工作线程计算期间，从其原允许 CPU 范围内
选择 `cpu_capacity` 最大的核，退出作用域后恢复原 mask；默认关闭。
没有固定核号，不改变系统频率或其他线程的 affinity。能力信息缺失、没有
异构差异或 affinity 不可用时保持原策略。Linux 将该接口定义为 CPU 异构
能力信息，见 [内核 ABI 说明](https://raw.githubusercontent.com/torvalds/linux/master/Documentation/ABI/testing/sysfs-devices-system-cpu)。

最终实现同轮交错测量，仍为 455 帧、3840×1920、50 fps、9.1 秒、seam 960、
AFBC、直接 mesh、异步 GPU、两项 GPU 补偿统计、RKNN FP16 core mask 7：

| 配置 | 第一次（秒） | 第二次（秒） | 平均（秒） |
| --- | ---: | ---: | ---: |
| 一帧预取、普通输入 | 10.924058 | 10.897266 | 10.910662 |
| 两帧预取、GPU 输入、补偿 CPU 偏好 | 10.712763 | 10.631193 | 10.671978 |

整片墙钟减少约 **2.2%**。同轮两帧/GPU 输入但不开 CPU 偏好的单次结果为
10.710245 秒；无法仅据此确认 CPU 偏好本身的稳定整片收益，继续默认关闭。
实验阶段它将补偿 CPU 热均值从约 4.7 ms 降到 1.8 ms，但不能将阶段差值
直接算作整片收益。普通 FP32 输入搭配两帧预取的早期两次整片为
11.352333、11.324762 秒，较原路径更慢，因此也不把两帧预取设为通用默认。

最终 TUI 完整导出 **10.907705 秒**。上述完整输出都保持
`9356170721954b7f1aa85ae9fa3f81768d533738a43c52b3e79d36a4c91586b9`。
NV15 输入的两帧/GPU 模型输入兼容检查导出 50 帧，保持 `40380199...c35c`。
RGA 转换后的 RGBA、NV12 输入分别对照一帧和两帧预取，各自 50 帧 hash
一致，验证三槽复用没有覆盖待处理输入；这些短测试不作为速度收益证据。
AFBC 关闭视频 allocation cache 后也保持 50 帧 hash 一致。
仍是 Main8、仅视频；实时、Main10 输出、音频和原版 1:1 验收未完成。
显式 TUI 命令见 [RKNN 输入说明](../tools/nn/rknn-ordinary.md#optional-resident-gles--rknn-input)。

验证范围：两端完整构建通过；Linux 的 CPU affinity、serial worker、portable
temporal、GPU compute、stitcher 五项 CTest 通过，Mac 四项通过，CPU affinity
测试按平台跳过。CPU 偏好实际验证了关闭、能力筛选、普通/异常退出
恢复以及受限 CPU mask。真实 MPP 生命周期覆盖 NV15/普通输入/同步，
AFBC/普通输入/异步，以及 AFBC/GPU 输入的同步和异步：三帧有序排空、
公告别名修改、非法/缺失/改变的第二公告、第二帧 GPU 准备失败、失败释放、
未消费两帧时 reset/析构与未等待渲染结果，以及重新初始化重放均通过。
GPU 输入 callback 的错误/异常不提交补偿历史、reset/replay 也通过。
旧 `PSK_COMPENSATION_LOOKAHEAD=1` 与两帧预取共存、按序退回单帧的生命周期
检查通过；CLI 非法预取深度在创建输出前拒绝。
完整 Mesa 默认缓存组合问题仍未关闭。

本轮同时撤回两个无收益的网格访存实验：SSBO 保持输出 hash，但 50 帧
非串行导出为 1.767163 秒，对照 1.698990 秒；每眼 RG32F 网格同样保持 hash，
为 1.766709 秒，对照 1.702561 秒。两项投影串行诊断均约 9.6 ms，没有
值得保留的阶段收益。Panfrost 编译器统计显示原最终片元着色器 898 条指令、
无 spill；这些是编译器估计，不能当作实测 GPU 时间。仅保留小体积 patch、
编译统计与测速日志，生产着色器恢复原实现。

本轮 36 份测速视频共 **853,256,530 字节**已自动清理；CPU 策略临时探针的
源码与二进制也随临时目录删除。原始 OSV、模型和代表成片继续保留。
详细命令、环境、哈希、帧数、性能及清理结果在两端
`build/benchmarks/deep-lookahead-summary.json`；本轮新增性能开关均保持显式选择。

## MPP 直接编码 RGBA DMA（2026-09-10 续做）

`MppHevc8Encoder::create(config, format)` 新增显式 `rgba8` 输入，原
`create(config)` 仍为 `nv12`，保留原配置结构布局及入口符号。RGBA 内存按 R、G、B、A 字节排列，RGB 是 full-range BT.709；
编码器忽略 alpha，输出仍为 limited-range BT.709、HEVC Main 8-bit 4:2:0。
配置、DMA format、64 字节 stride、16 行 storage height 必须匹配；RGBA
不接收 CPU NV12 planes。同步编码返回后才能复用输入，生产者 completion
仍由调用者先等待。没有 CPU 映射、像素上传或软件编码回退。

CLI/TUI 通过 `PSK_MPP_RGBA_INPUT=1` 选择，要求 `--dma-buf`，只接受 0/1。
GLES 输出 RGBA completion 完成后直接交 MPP，输出端跳过 RGA，并省去
三块 NV12 中转缓冲（3840×1920 共 33,177,600 字节）；编码器也不分配
此 DMA 路径不使用的 CPU NV12 上传缓冲。GPU/CPU 的 AI 张量与统计传输
仍存在，不能把该路径称为全算法完全零拷贝。

板上运行库版本字符串为 `b29e4b79`（2024-06-27），并非头文件提交。
该版本的 [MPP VEPU580 输入配置](https://github.com/rockchip-linux/mpp/blob/b29e4b79/mpp/hal/rkenc/h265e/hal_h265e_vepu580.c)
选择 RGBA 格式并调用 [BT.709 CSC 系数表](https://github.com/rockchip-linux/mpp/blob/b29e4b79/mpp/hal/rkenc/common/vepu5xx_common.c)。
保留已安装运行库，没有更换 MPP 或系统驱动。

同轮完整素材交错测量：455 帧、3840×1920、50 fps、9.1 秒、seam 960，
AFBC、直接 mesh、异步 GPU、RKNN FP16 GPU 输入、两帧预取、两项 GPU
补偿统计及 CPU 能力偏好全部相同，只改变编码输入：

| 编码输入 | 第一次（秒） | 第二次（秒） | 第三次（秒） | 平均（秒） |
| --- | ---: | ---: | ---: | ---: |
| RGA → NV12 → MPP | 10.634217 | 10.728475 | 10.683119 | 10.681937 |
| RGBA → MPP | 10.502054 | 10.534217 | 10.597887 | 10.544719 |

整片墙钟减少约 **1.3%**，不能把被移除的 RGA 阶段耗时直接算作整片收益。
最终 TUI 为 **10.734278 秒**。RGBA 完整成片 hash 稳定为
`c527b2515660e68371902db142d7d884d8e7f9988c199e68a7696e7b2d9f9ac2`；
默认 NV12 路径仍保持 `93561707...86b9`。50 帧串行与并行 RGBA 路径 hash
一致。仍未实时，Main10、音频与原版 1:1 验收仍待完成。

两条完整成片经 FFmpeg 解码逐帧比较，455 帧平均 PSNR **46.821008 dB**，
最低单帧 **45.294121 dB**。这个比较仅是 MPP CSC 对 RGA CSC，不是 DJI
原版精度；色块实测白色 U、红色 V 等存在 1 级舍入差异。因此不把这项
优化宣称为 bit-exact，不替换默认编码输入。

实机合成探针验证 258×130 的行尾/底部 padding、12 帧 alpha 变化、8 个
色块、BT.709 limited 元数据、输入格式/存储行数/大小拒绝、时间戳、重复
PTS 拒绝和 EOS。独立软件解码确认通道、范围和 alpha 不影响 RGB；两种
编码入口都通过。原 CPU NV12 30 帧移动梯度及 30000/1001 精确 MP4 时间戳
也通过。旧验证器的 NumPy 依赖改为纯 Python；前两次因验证脚本未部署和
缺 NumPy 而失败的记录保留，编码本身成功，临时视频均删除。

两端 SDK 构建通过，板上最终导出器及探针构建通过。探针
`pano_test_mpp_rgba` 为 `EXCLUDE_FROM_ALL`，验证后删除二进制及对象，
源码、复现方法和独立解码验证器保留。运行说明见
[MPP RGBA 入口](linux-mpp.md#可选-rgba-dma-编码输入2026-09-10)。
本轮 22 份基准输出加 1 份临时画面对照，共 **412,602,192 字节**已清理。
另删除板端探针二进制、对象及临时驱动脚本 196,699 字节，本机下载的源码与
临时脚本 231,578 字节；脚本内容及源码 hash 已归入汇总，原始输入和模型
校验保留，两项录屏服务仍运行，板端可用约 18.67 GB。
命令、环境、hash、帧数、PSNR、兼容性及清理记录在两端
`build/benchmarks/mpp-rgba-summary.json`。没有改动录屏服务或系统频率。

## 可选自适应旋转网格（2026-09-10 续做）

`PSK_DMA_ROTATION_GRID=16` 在直接 mesh 的最终投影阶段启用 GPU UV 网格。
默认 0 仍逐像素计算，只接受 0/8/16/32；非零要求 `--dma-buf` 和
`PSK_DMA_DIRECT_MESH=1`。SDK 独立检查环境值；CLI 在创建输出前拒绝非法
配置。需要 [GL_OES_texture_float_linear](https://registry.khronos.org/OpenGL/extensions/OES/OES_texture_float_linear.txt)，
缺失时返回明确的 unsupported 错误。未改变公共 API 或 ABI。

每帧 GPU 在 RGBA32F 小图上计算旋转后的 UV，按单元检查四角有效性、经度
跨界，以及中心和四条边中点的插值误差。五个探针均不超过输出尺寸 UV
坐标下的 0.1 像素才允许插值；周围未通过检查的节点也会触发保守回退。
最终片元采样安全标志，未通过时执行原逐像素投影，然后共用原接缝着色。
这是有限探针的启发式检查，**不是每个内部像素最大误差的数学保证**。
不改变 4K 输出、帧数、seam 960 或 NN 分辨率。step 16 在 3840×1920 时
使用 241×121×16 = 466,576 字节表，复用原纹理槽，每帧在同一 GPU 队列
重算并通过 barrier 交给片元阶段，无 CPU 图像传输。

最终实现三轮整片交错测量，均为 455 帧、3840×1920、50 fps、9.1 秒、
seam 960、AFBC、异步 GPU、RKNN FP16 GPU 输入、core mask 7、两帧预取、
两项 GPU 补偿统计、CPU 能力偏好与 MPP RGBA 编码：

| 全局旋转 | 第一次（秒） | 第二次（秒） | 第三次（秒） | 平均（秒） |
| --- | ---: | ---: | ---: | ---: |
| 原逐像素投影 | 10.557077 | 10.571306 | 10.606400 | 10.578261 |
| 自适应网格 step 16 | 10.103627 | 10.051883 | 10.077872 | 10.077794 |

整片墙钟减少约 **4.7%**，TUI 完整导出 **10.222119 秒**，仍未实时；尚未用
60 秒素材实测。step 32 单次为 10.421743 秒，未优于 step 16。独立 50 帧
串行 GPU 诊断丢弃前四帧后，最终片元热均值从 9.635 降到 6.816 ms，新增
网格计算为 0.487 ms；这些是诊断阶段计时，不作为整片收益替代。

控制输出保持 `c527b251...9f9ac2`，step 16 完整输出及 TUI 均为：

```text
7198aa227746208824d2bf4b5b5db588b1df30da0ae141625f877ed33e4e1cfe
```

FFmpeg 完整解码两份 455 帧成片对比：平均 PSNR **47.023213 dB**，首帧
48.92 dB，最低帧 45.377141 dB。这只比较当前逐像素投影与网格近似，
**不是 DJI 原版参考，也不是 bit-exact**。因此继续默认关闭。

在板上项目目录显式运行最新可选配置：

```sh
PSK_DMA_ROTATION_GRID=16 PSK_MPP_RGBA_INPUT=1 \
  PSK_DMA_AI_LOOKAHEAD=2 PSK_CPST_BIG_CPU=1 \
  PSK_RKNN_GPU_INPUT=1 PSK_RKNN_NATIVE_INPUT=0 \
  PSK_DMA_DIRECT_MESH=1 PSK_GLES_EDGE_STATISTICS=1 PSK_GLES_ORDINARY_STATISTICS=1 \
  python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

板端新增隔离测试 `build/linux/pano_test_gles_resident_images --rotation-grid-only`：
8/16/32 三种步长分别覆盖六个旋转、五种尺寸、非步长整数倍边界、极区/经度
跨界及无效矩阵后的恢复；平滑生成图像相对逐像素路径最大码差不超过 3。
每种情况首帧同步输出与缓存后的异步重放完全一致。step 16 还通过 29 帧
排队、两个等待者、槽复用、reset、析构和丢弃 completion 的生命周期检查。
真实 MPP/RKNN GPU 输入的两帧预取生命周期、GPU compute CTest、Linux 构建
及 Mac SDK 构建通过。50 帧串行和异步诊断输出 hash 相同；NV15 输入和
NV12 编码输出分支各通过 50 帧兼容性导出。这两项只检查元数据/文件 hash，
不代表新的画质验收。

原型曾在首次分配网格纹理时覆盖 trig 纹理绑定，使首帧回退采样错误；已改为
在独立纹理单元 11 分配并增加首帧/缓存重放检查。此前 `rotation-grid-50-*`
和 `rotation-grid-shared-*` 的网格视频不用于最终验收，仅保留实验日志。
合成测试最初错误预期零矩阵输出黑色，已按现有 API 改为验证拒绝及恢复，
没有放宽图像容差。禁用 float-linear 扩展的预期失败也已验证临时输出清理。
已有 Mesa 默认缓存完整组合用例问题仍未关闭；Main10、音频和原版 1:1 仍待完成。

本轮 26 份测速输出和 1 份临时画面对照，共 **702,930,734 字节**已删除；
两端各 4,984 字节的临时驱动脚本在保存源码和 SHA-256 后清理。测试复用
已有构建目标，未新增独立探针二进制。两端保留小体积日志与
`build/benchmarks/rotation-grid-summary.json`，记录命令、环境、计时、PSNR、
hash 和清理结果；原始 OSV、模型、资源及代表成片继续保留。

## 可选 NN 推理与后处理重叠（2026-09-10 续做）

`PSK_DMA_SPLIT_ESTIMATION=1` 将模型推理与模型输出解码/时域后处理分到两个
稳定工作线程。下一帧模型推理可与当前帧后处理重叠；每个线程内部仍逐帧
串行，seam 和 temporal 更新顺序不变。模型线程只访问模型及不可变几何，
不读取时域状态或帧计数。默认 0，SDK 和 CLI 均只接受 0/1；要求普通 source
AI、resident GLES 和 DMA 路径。CLI 启动日志记录实际选择，非法配置在创建
输出前拒绝。没有新增公共处理 API，也没有改变公共对象的数据成员布局。

原准备图像通过不可变 shared carrier 被两个阶段保活，使用已有至多三帧
输入上限；没有无限推理队列或新增 GPU 图像池。后处理任务持有并消费对应
预测 future。正常、失败和异常路径的 pending 析构先等待，重置/析构依次
join 后处理与预测工作线程，再释放模型、temporal、几何和 GPU 状态。
原同步 `estimatePrepared` 复用同样两个内部步骤，仍同步返回。

完整 455 帧、3840×1920、50 fps、9.1 秒、seam 960，RKNN FP16 core mask 7、
AFBC、GPU 模型输入、两帧预取、异步 GPU、两项 GPU 补偿统计、CPU 能力偏好、
MPP RGBA 编码和 rotation grid 16 均相同，仅改变此调度开关。两次交错序列
共四组对照：

| 调度 | 第一次（秒） | 第二次（秒） | 第三次（秒） | 第四次（秒） | 平均（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原模型/后处理同线程 | 10.069136 | 10.036420 | 10.086651 | 10.067008 | 10.064804 |
| 独立模型推理线程 | 9.932958 | 9.909959 | 9.972913 | 9.921230 | 9.934265 |

整片墙钟减少约 **1.3%**，最终 TUI **10.081864 秒**。所有完整输出保持
`7198aa227746208824d2bf4b5b5db588b1df30da0ae141625f877ed33e4e1cfe`，
与上一阶段已完整解码的网格成片一致。本项没有新增近似或改变 NN 数值，
但组合中已有 AFBC、快速投影及 MPP 色彩舍入差异；不能据此宣称原版 1:1。
仍是 Main8、仅视频，实时目标、Main10 输出和音频未完成，也未用 60 秒素材实测。

50 帧非串行 profile 丢弃前四帧后，等待估计的热均值从 1.230 降到
0.282 ms；模型调用墙钟约 12.535/12.453 ms，后处理约 5.880/6.301 ms。
调度改善等待而非加快模型计算，阶段时间相互重叠，不能累加成整片收益。
普通 CPU 模型输入的 50 帧为 1.628916/1.629437 秒，没有速度收益；
因此此开关保持显式选择，不作为通用默认。

关闭旋转网格的完整兼容检查有一次拆分调度为 **11.743156 秒**。随后交错
复测原调度 **10.531208、10.754208 秒**，拆分 **10.528375、10.536931 秒**，
均保持 `c527b251...9f9ac2`。最初偏慢没有稳定复现，原因尚未确定；不把这组
数据归为已确认的提速，也不将 grid 16 的四轮收益推广到逐像素投影。

MNN CPU 的 `ordinary-export-fused.mnn` 完整导出对照为 **21.738997 秒**，
拆分为 **21.681407 秒**，差距不足以确认整片提速；两份完整 hash 都是
`71bb8baa7aa39d2ca8bef1241cae33f4e9cb584e57811af45deef5ae0d06b43a`。
50 帧对照也一致。此处验证同一 MNN 后端在调度变化前后的成片一致性，
不是 MNN 与 RKNN 或 DJI 原版的数值对齐。

板上最新显式 TUI 配置：

```sh
PSK_DMA_SPLIT_ESTIMATION=1 PSK_DMA_ROTATION_GRID=16 PSK_MPP_RGBA_INPUT=1 \
  PSK_DMA_AI_LOOKAHEAD=2 PSK_CPST_BIG_CPU=1 \
  PSK_RKNN_GPU_INPUT=1 PSK_RKNN_NATIVE_INPUT=0 \
  PSK_DMA_DIRECT_MESH=1 PSK_GLES_EDGE_STATISTICS=1 PSK_GLES_ORDINARY_STATISTICS=1 \
  python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

新隔离测试 `pano_test_gles_resident_images --split-estimation-only --rknn-model
build/ordinary-fp16.rknn` 生成三帧输入，要求第二帧预测在第一帧后处理之前
完成，验证预测独立于时域推进。三帧 flow、seam cost、seam 行与原同步入口
完全一致；非法准备图、损坏模型输出、拒绝后恢复、重置及重新使用同步入口
也通过。真实 MPP 验证 NV15/CPU 输入/同步与 AFBC/GPU 输入/异步两组：
公告身份、三帧顺序排空、下一帧准备错误、失败后 pending 释放、reset、
析构、未消费结果和重放均通过。

Linux 与 Mac SDK 构建通过，两端各四项 CTest 通过（serial worker、portable
temporal、stitcher，以及 Linux GPU compute / Mac AI pipeline）。串行 DMA、
NV15 输入、NV12 编码及关闭旋转网格的兼容性导出保持各自已有 hash。
独立新用例不关闭已有 Mesa 默认缓存完整组合问题。测量参数、日志、hash、
线程诊断与清理记录保留在两端 `build/benchmarks/split-estimation-summary.json`。

本轮 **28 份测速视频、747,844,100 字节**均由基准工具自动清理，失败配置
检查未创建输出。没有遗留 `.work-*` 或 `.panostitch-*`，没有新增临时驱动
脚本或独立探针目标。只保留小体积日志、指标和现有测试程序；原 OSV、
FP16/INT8/ONNX/MNN 模型、资源和代表成片保留。两项录屏服务仍运行，
没有修改系统频率或驱动。

## SDK 固定 mask 默认复用（2026-09-10 续做）

DMA 帧调用现在为 SDK 私有、初始化后不变的 mask 建立作用域身份，GLES
在身份、纹理和尺寸匹配时跳过整份字节比较。`PSK_DMA_FIXED_MASKS=0` 恢复
原逐帧比较，默认 1，SDK 和 CLI 均只接受 0/1；CLI 显式设 1 要求 DMA。
启动日志输出 `fixed_masks`。不新增公共 API，不改变 mask、采样或像素运算。

身份使用每次初始化新建的 shared owner 控制块，缓存只保留 weak owner，
不只比较对象地址或底层数据地址。作用域只匹配当前私有 mask 对象，属于
调用线程并支持嵌套/异常恢复。任何普通可变 mask 调用都会撤销旧快速身份，
即使当时字节恰好相同；纹理重分配、尺寸变化和 session reset 同样使其失效。
所有帧任务在资源重置前 join。公共调用仍逐字节检测原地修改，缓存不会
强引用并延长已结束的 mask 资源寿命。

早期同类缓存未改善整片，是因为减少的 CPU 时间转成了 GPU 等待。现在
AFBC、GPU 输入、两帧预取、旋转网格和拆分估计已改变关键路径，重新对照
有稳定收益。50 帧 profile 去除前四帧后，`pano_masks` 热均值从 1.320
降到 0.006 ms，`dma_pano_rect` 从 2.089 降到 0.694 ms，`dma_prepare`
仅从 3.560 增到 3.678 ms。阶段变化只作诊断，以下整片计时用于验收：

| mask 处理 | 第一次（秒） | 第二次（秒） | 第三次（秒） | 第四次（秒） | 平均（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原逐帧字节比较 | 9.916870 | 9.925142 | 9.908021 | 10.026797 | 9.944208 |
| 固定资源身份复用 | 9.388382 | 9.405456 | 9.398089 | 9.412926 | 9.401213 |

仍是 455 帧、3840×1920、50 fps、9.1 秒、seam 960，RKNN FP16 core mask 7、
AFBC、GPU 模型输入、两帧预取、两项 GPU 补偿统计、CPU 能力偏好、异步 GPU、
MPP RGBA、rotation grid 16 和 split estimation 均保持相同。整片墙钟减少约
**5.5%**，最终 TUI **9.572500 秒**。全部完整输出保持：

```text
7198aa227746208824d2bf4b5b5db588b1df30da0ae141625f877ed33e4e1cfe
```

这次缓存没有新增近似，保留了上一阶段完整解码验证过的成片字节。原组合的
AFBC、快速投影、旋转网格及 MPP 舍入限制仍在，不能据此宣称 DJI 1:1。
仍未满足整片实时，Main10、音频和已有 Mesa 默认缓存完整组合问题未完成。
至少 60 秒 OSV 的端到端测量尚待补充；板上已知素材仍只有 9.1 秒，
没有以短片折算代替一分钟实测。

[上一节 TUI 命令](#可选-nn-推理与后处理重叠2026-09-10-续做) 自动使用该优化，
无需增加开关；设置 `PSK_DMA_FIXED_MASKS=0` 可做原路径对照。

实机 GPU compute 测试新增 **18 组逐字节一致**的 mask 渲染，覆盖首次/重复
复用、普通调用原地修改、另一个对象使用相同字节、嵌套与异常恢复、线程
隔离、非法输入、同一对象/数据/原始身份地址配新 owner、尺寸变化和 reset。
weak owner 过期检查确认不延长资源寿命。原可变 mask 测试同时通过。
真实 MPP 生命周期在 NV15/CPU 输入/同步及 AFBC/GPU 输入/异步两组通过，
包含两帧预取失败、排空、未消费结果、reset、析构和重放。非法 SDK/CLI
开关均正确拒绝，未创建输出。

最终默认模式的串行 DMA、NV15、普通模型输入、CPU 中间图像及原两阶段投影
各通过 50 帧 hash 对照；完整 MNN CPU 导出 **21.085816 秒**，455 帧 hash
保持 `71bb8baa...d06b43a`，不据单次测试宣称 MNN 提速。两端 SDK 构建通过；
Mac stitcher 测试通过，GPU compute 因没有 GLES/CUDA 后端跳过，未计作通过。
实机 GLES 测试才是本项运行验证依据。

本轮 **20 份临时视频、476,074,099 字节**均已自动删除，没有新增独立探针
目标或临时驱动脚本。原素材、模型、资源和代表成片保留，两项录屏服务运行。
两端 `build/benchmarks/fixed-mask-summary.json` 保留命令、环境、默认值、
阶段计时、整片 hash、验证范围和清理结果。

### 临时探针与 TUI 测速日志复查（2026-09-10）

清理本机 `/private/tmp` 中 17 个已完成实验的独立探针程序，共
**18,487,992 字节**。删除前核对文件类型、SHA-256 和打开句柄；诊断源码、
脚本及当前和历史构建目录保留。逐文件记录为
`build/cleanup/2026-09-10-local-temporary-probes.json`。

两端各通过 9 项测速工具测试，覆盖成功、失败、验证失败、超时、SIGTERM、
遗留子进程、计时器恢复及日志容量限制。板上另通过真实 TUI 的完整 455 帧
导出，尺寸 3840×1920、50 fps、hash 仍为 `7198aa22...e4e1cfe`。
**43,601,766 字节**的测试视频及工作目录已自动删除；20,257 字节的子日志
成功保留，可检查实际启动配置。记录为
`build/benchmarks/20260910T030615Z-cleanup-tui-455-73ymuqc0/`。

板上无测速临时目录残留，8 份受保护素材、模型与代表成片的大小和 SHA-256
均与既有清单一致；两项录屏服务继续运行，可用空间约 **18.67 GB**。
后续临时探针、帧转储和传输包也使用独立临时目录，验证后及时清理。

### Linux AAC 直接封装（2026-09-10 续做）

Linux CLI/TUI 默认将原始 AAC-LC 音轨直接封装进最终 MP4。SDK 新增音轨注册
重载和 `writeAudioPacket`，保持原配置布局和仅视频入口；支持标准 2-byte
AudioSpecificConfig 的 mono/stereo，至多 8 轨。包数据、时间戳和
SKIP_SAMPLES 原样保留，精确换算音频 time base，不调用音频编解码器。
负 DTS / priming、双轨、单/双声道、不同采样率、输入时间基转换、错误配置、
包序/溢出/边数据错误、4096 包 / 8 MiB 前缀缓存上限及原子失败清理均有回归。
`--no-audio` 可恢复旧导出；其他不支持的音轨明确报错。

音频先于首视频样本时先进入有界缓存，视频 hvcC 就绪后交错封装。写封装器
使用短锁，MPP 编码等待在锁外。视频提交到帧数上限后，继续读取尾部音频，
防止丢掉容器中排在最后视频包之后的 AAC。截取前 N 帧时保留起始时间早于
视频终点的完整 AAC 包，可能多出不足一包的音频，不对包内音频重编码裁切。
没有新中间视频、音频转储或额外 remux 阶段。

固定同份 455 帧、3840×1920、50 fps、9.1 秒、seam 960，AFBC / RKNN FP16 /
GPU 模型输入 / 两帧预取 / 大核补偿偏好 / MPP RGBA / rotation grid 16 /
拆分估计 / 默认固定 mask 配置不变。最后未包验证器的 TUI 墙钟：

| 导出 | 墙钟（秒） |
| --- | ---: |
| 视频 + AAC | 9.569828 |
| 仅视频对照 | 9.538185 |
| 视频 + AAC 重复 | 9.535332 |

本轮没有确认音频造成明显额外开销，也不据此声称提速。仍未达到实时，
尚无至少 60 秒 OSV 的实际验收。验证驱动的其他 `benchmark.wall_seconds`
包含包比对/解码，不能混作导出耗时；其单独 `export_wall_seconds` 不含验证。

完整含音频成片 43,969,000 字节、SHA-256
`971a2947326bbc5c577bdc2e05d58a0480366caa09962b05407f0af545d533a5`。
视频压缩包、PTS/DTS/duration 摘要与旧 `7198aa22...e4e1cfe` 仅视频成片一致，
整片视频经 FFmpeg 解码通过。原始音轨的 427 个 AAC 包及 side data 完整匹配，
48 kHz 双声道每通道 437,248 个 PCM 样本，解码 PCM SHA-256 为
`4d80efeb05fe37e803e3745ca240e426ff5ad6c8225f3cdd6b8b67ae308c6e34`，
与原音轨一致。音频时长 9.109333 秒。

前 50 帧（47 个 AAC 包）、前 1 帧（1 个 AAC 包）、串行 DMA 50 帧及 MNN
50 帧也通过原始包/时间戳/PCM 对比。MNN 加音轨前后的视频包摘要一致，
仅视频控制成片保持既有 `bd7579e9...94ade57`。两端封装 CTest 与 13 项 TUI
测试通过；不带 FFmpeg 的 stub 重载也完成编译、链接和 unsupported 检查。
测试过程中一项溢出 fixture 原先仍在 int64 范围内，已修正为实际溢出；
没有为通过测试而拒绝合法时间戳。

验证工具为 `tools/verify_audio_passthrough.py`，详细结果在两端
`build/benchmarks/aac-passthrough-summary.json`。本轮 10 份临时视频共
**236,033,629 字节**全部自动清理；临时驱动源码/hash 归档后删除，两端失败
测试遗留的 9 字节哨兵也已删除。原 OSV、模型、代表成片的 8 份 hash 均未变，
两项录屏服务仍运行，无测速临时目录残留，板上可用空间约 18.67 GB。
Main10 输出、原版 1:1、实时验收及已知 Mesa 完整组合测试问题仍未完成。


### AAC 接通后的瓶颈复测与撤回实验（2026-09-10）

以 `7bf656c` 为基线，继续固定 455 帧、3840×1920、50 fps、9.1 秒、seam 960，
默认包含原始 AAC；AFBC、RKNN FP16 / core mask 7、GPU 模型输入、两帧预取、
GPU 补偿统计、大核补偿偏好、异步 GPU、MPP RGBA、rotation grid 16、拆分估计
及默认固定 mask 均保持不变。每组先后测试关闭、开启、开启、关闭，颜色全匹配
复用另补开启、关闭、关闭、开启。以下列出每次整片墙钟，单位为秒：

| 实验 | 关闭 | 开启 | 结论 |
| --- | --- | --- | --- |
| 仅后处理线程偏好大核 | 9.431781 / 9.585192 | 9.463235 / 9.461668 | 波动内，无稳定收益 |
| 通用统计 shader 使用共享直方图 | 9.437046 / 9.416580 | 9.467836 / 9.427369 | 无稳定收益 |
| 仅直方图阶段使用共享存储 | 9.376676 / 9.446716 | 9.424978 / 9.465585 | 无稳定收益 |
| GPU 成对读取 RGB 并打包 FP16 | 9.339566 / 9.416626 | 9.438602 / 9.364178 | 无稳定收益 |
| 颜色候选按几何条件复用 | 9.315194 / 9.438905 | 9.400049 / 9.402194 | 无稳定收益 |
| 再复用重叠区全匹配的颜色候选 | 9.413152 / 9.416569 / 9.395242 / 9.426272 | 9.363105 / 9.392919 / 9.365306 / 9.508190 | 初次微小收益未稳定复现 |

28 次整片均通过既有含 AAC 成片 SHA-256
`971a2947326bbc5c577bdc2e05d58a0480366caa09962b05407f0af545d533a5`。
共享直方图和两种颜色复用均通过独立 CPU 统计精确对照：24 组尺寸/阈值、
8 帧时域状态、128 组错误输入及 4 种统计开关组合。成对 RGB 打包通过
32 组原始模型输出与辅助图精确对照，并覆盖三个会话、租约、reset 和析构。
这些测试只证明对应运行路径，不解决已有 Mesa 默认缓存完整组合测试问题。

CPU 诊断另测前 50 帧，丢弃前 4 帧后 46 个样本：seam 墙钟均值 17.489 ms，
模型 13.132 ms，resident statistics 9.617 ms，模型后处理 7.039 ms；这些阶段
存在等待与重叠，不能相加估算整片墙钟。另按全部 50 帧的线程端点 CPU 分组，
后处理两端均落在小核的 23 个样本均值 9.895 ms、均落在大核的 18 个样本
3.519 ms；端点 CPU 编号不能代表整段调度，实际亲和性实验仍未证明整片获益。

独立 GPU 诊断没有插入同步，查询池在异步运行中达到上限，ordinary statistics
只取得最初 5 帧的 4.771–5.053 ms。不能将这组数据称为 46 帧稳态采样，
也未把强制 GPU 同步下的计时当作正常导出速度。

上述六种原型与临时开关均已撤回。板上重新构建后，导出程序 SHA-256 恢复为
`b01058d946c9627f143ea5d8d3b8cdabc5dadeda2e5b0e96f9d5eccc791a91d0`。
命令、环境、每次结果、精确验证日志、原型补丁及清理审计保存在两端
`build/benchmarks/post-aac-performance-summary.json`。不将平均值内的微小波动
作为新的性能进展；完整实时、至少 60 秒原始 OSV 实测、Main10 输出与原版
1:1 仍待完成。

恢复基线后，自动计数整片为 **9.442172 / 9.431389 秒**，显式 `--frames 455`
为 **9.501417 / 9.394438 秒**，四份输出均保持同一 hash。这组对照没有证明
计数阶段是值得立即改动的瓶颈，未实现新的计数捷径，也未将显式帧数变成默认。

按用户要求，当前先收敛到约 9.3 秒级别的版本，暂停新优化实验；最后的恢复
验证为上述约 9.43–9.44 秒，测量仍有波动。本轮总计 **34 份临时视频、
1,415,308,644 字节**已自动删除，无测速工作目录残留，未新增独立临时探针
或驱动脚本。6 份恢复源码和导出二进制 hash 已核对；8 份素材、模型及代表
成片未变。两项录屏服务按 `systemctl --user` 检查均为 active，未操作服务。
板上可用空间约 18.67 GB。保留小型日志、JSON 和补丁供后续续做。
