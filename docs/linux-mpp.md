# Linux / Rockchip MPP 接入

## 当前状态（2026-09-10）

MPP 已接入完整普通 AI/EIS 的 MP4 导出，并通过 RGA 和 EGLImage 共享
DMA-BUF：解码原生 NV15 → RGA RGBA8 → GLES → RGA NV12 → MPP HEVC。
原始鱼眼和最终全景没有 CPU 像素拷贝；AI 重叠区仍有 GPU/CPU 交换。
另有显式 AFBC 解码直入 GLES、RGBA 输出直入 MPP 的路径；后者会改变
色彩转换舍入，见文末。三阶段固定缓冲池默认启用，详细入口、8-bit 输出范围和最新性能数据见
[Rock 5B 部署记录](rock5b-deployment.md)。系统 FFmpeg 不含 rkmpp 编解码器，
本链仍直接调用 MPP，FFmpeg 仅用于解复用及 MP4 封装。

以下为早期探针、P010 CPU 路径及逐步接入的历史记录。

已加入 `pano_mpp_decode_probe`：FFmpeg 只负责 OSV 解复用和 HEVC hvcC → Annex-B，
HEVC 解码直接调用 MPP，不经过 libavcodec 软件解码器。
独立探针用于验证格式；SDK 解码接口现已接入双路有序调度（见下节），已接入 OpenGL P010 转换与 PanoRect 输入验证，尚未接通完整拼接或编码。

实机：Rock 5B / RK3588，Ubuntu aarch64，`rockchip-mpp 1.3.9-1flange1`，
动态库 `/lib/aarch64-linux-gnu/librockchip_mpp.so.1`，设备 `/dev/mpp_service`。
编译头文件来自 Rockchip 官方仓库提交 `0986d01294d5c2449c14cf13af9b740368c33967`；
板上放在 `build/mpp-headers/inc`，没有替换系统运行库。

## 实测契约

- `/home/flange/test.OSV` 两路均为 3840×3840 HEVC Main10，50 fps，各 455 帧。
- MPP 实际输出 `MPP_FMT_YUV420SP_10BIT`（format 0x1），stride 4864×3840。
  这是紧凑 10-bit NV12 样式存储，不是每样本 16 位的 P010。
- 探针逐行展开到 P010 高位对齐，保留 10 位样本、UV 次序与有效图像尺寸，跳过行尾 padding。
- 首路首帧与 FFmpeg 软件解码 P010 `cmp` 一致；第二路连续三帧同样逐字节一致。
- 全片解码（不展开/写出 P010）第一路 2.557 秒、第二路 2.552 秒；
  两路均输出 `decoded=455 requested=0 eos=1`，确认排空至 EOS。
- 耗时只覆盖单路解码阶段，不是双路并行吞吐、P010 回读吞吐或完整拼接导出速度。

MPP 初始化、格式协商、DRM 缓冲组、输入反压和 EOS 有显式检查；
损坏帧、非预期格式和 30 秒无进展均报告失败，不静默使用软件路径。
现阶段探针有意拒绝中途尺寸变更，输出文件必须不存在；失败的调试文件可能不完整。

## 构建与运行

CMake 在 Linux 同时找到 FFmpeg、MPP 头文件和运行库后建立目标：

```sh
cmake -S . -B build/linux \
  -DPANOSTITCHKIT_MPP_INCLUDE_DIR="$PWD/build/mpp-headers/inc"
cmake --build build/linux --target pano_mpp_decode_probe -j6
# 第三个数字 0 表示全片，读取并验证 EOS；0/1 是 OSV 两路 HEVC 的流顺序。
build/linux/pano_mpp_decode_probe ~/test.OSV 0 0
build/linux/pano_mpp_decode_probe ~/test.OSV 1 0
# 可选紧密 P010 输出，用于逐像素对照。指定帧数时内部预取可能多解几帧，但只写请求帧数。
build/linux/pano_mpp_decode_probe ~/test.OSV 0 3 ~/camera0-three.p010
```

## SDK 双路调度接入

新增公开接口 `MppHevcDecoder`（`include/panostitchkit/mpp_video_decoder.hpp`）：

- 使用 SDK 的 `EncodedVideoSample` / hvcC 参数集，无需调用者转换 Annex-B。
- MPP PTS 使用实例内递增编号，输出时查回原始 rational PTS 与 duration；不损失时间精度。
- `DecodedVideoFrame::p010_frame` 持有只读 P010，与 Apple `pixel_buffer` 并存为可选运输形式。
- 复用 `OsvDualCameraFrameScheduler` 的登记、排序、双眼配对、EOS 与缺帧检查。
- 实际硬解错误、未知/重复输出编号、无效格式、缺帧 EOS、超时均失败闭合；不回退软件。
- 缓冲使用 `MPP_BUFFER_FLAGS_CACHABLE`，CPU 读取由 `mpp_buffer_sync_ro_begin/end` 包围；
  按行并行展开紧凑 10-bit，每四个样本读取五个字节，保留偶数宽度的双样本尾部。

板上运行：

```sh
cmake --build build/linux --target pano_osv_mpp_decode -j6
build/linux/pano_osv_mpp_decode ~/test.OSV --hash-first-three
```

完整双路 SDK 验收结果：`pairs=455 pending=0 eos=both`，两眼均无缺失或额外帧。
原始 PTS 保留为 `0/50000`、`1000/50000`、`2000/50000` 等，不转换为另一个时基。
可缓存版本两眼前 3 帧的 P010 FNV-1a 全字节哈希与软件解码全部相同。
纯格式单元测试覆盖全部 1024 个样本值、四样本组、双样本尾部和输入/输出 padding。
本机原有硬件编解码与双路调度回归通过；板上调度和格式单元测试通过。

双路 SDK 全片（包括 CPU P010 展开）非缓存并行版耗时 161.929 秒，
可缓存版本耗时 28.2557 秒（额外计算了前六张图的哈希）。更早的逐像素串行基线经线程栈
确认 CPU 展开占满单核后被主动停止，不是完整性能测量，也不能算作验收通过。
这与前面的单路纯 MPP 约 2.55 秒属于不同测量范围，不能混用。

日志保存在板上 `build/mpp-sdk-parallel.log` 与 `build/mpp-sdk-cached.log`。
调度工具每 50 对输出进度，并限制等待另一眼的 CPU P010 队列；异常交织超过限制时明确失败。
没有 MPP 开发依赖的构建保留该接口，并返回 unsupported，不要求 macOS 安装 MPP。

## 后续接入要求

1. OpenGL P010 输入与 PanoRect 纹理复用已接入；继续完整拼接的数据链。CPU 展开与上传仍存在，不能冒充 DMA-BUF 零拷贝。
2. MPP 编码仍未实现；需实机核验 RK3588 可编码的位深/格式，再建立准确能力声明。
   不得将 10-bit 解码能力当作 10-bit 编码能力，或在 Main10 API 内隐式降为 8-bit。
3. 完整 NN 与 OpenGL 各阶段仍需接通与数值验收；参见 [完整移植记录](linux-full-port.md)。

参考：Rockchip 官方 [MPP API 与示例](https://github.com/rockchip-linux/mpp/tree/0986d01294d5c2449c14cf13af9b740368c33967)，
[紧凑 10-bit 格式定义](https://github.com/rockchip-linux/mpp/blob/0986d01294d5c2449c14cf13af9b740368c33967/inc/mpp_frame.h)。

## 编码位深探针（2026-09-09）

新增 `pano_mpp_encode_header_probe`，只检查编码配置与生成的 VPS/SPS/PPS；
不提交视频帧，成功退出不代表该格式可编码。输出必须不存在。

```sh
cmake --build build/linux --target pano_mpp_encode_header_probe -j6
build/linux/pano_mpp_encode_header_probe nv12 build/nv12-header.hevc
build/linux/pano_mpp_encode_header_probe packed10 build/packed10-header.hevc
ffmpeg -loglevel trace -f hevc -i build/packed10-header.hevc \
  -c copy -bsf:v trace_headers -f null -
```

实机运行库对 NV12/Main 与 packed10/Main10 两种请求均返回配置成功、80 字节参数集。
但 FFmpeg `trace_headers` 对两份输出都解析出 `general_profile_idc=1`、
`bit_depth_luma_minus8=0`、`bit_depth_chroma_minus8=0`，即实际声明为 Main / 8-bit。
因此不能使用配置调用成功作为 Main10 硬编码能力证据。

已核验的官方 MPP 源码提交中，`mpp/codec/enc/h265/h265e_ps.c` 将 SPS 的
`m_bitDepthY` / `m_bitDepthC` 设为 8；`mpp/hal/rkenc/common/vepu5xx_common.c`
将 `MPP_FMT_YUV420SP_10BIT` 映射为无效编码输入格式 `VEPU5xx_FMT_BUTT`。
这与板上参数集证据一致，但探针尚未验证实际视频帧编码，也不泛化到所有 MPP 版本与硬件。
后续编码 API 必须核验实际 SPS 位深，对无法保留 Main10 的请求明确返回 unsupported；
任何 8-bit 导出都需作为显式独立模式，不能隐式替代原 Main10 输出。

## 实际帧编码验证（2026-09-09）

新增 `pano_mpp_encode_frame_probe nv12|packed10 NEW.hevc`，生成 128×128、
30 帧移动亮度梯度，不读取素材或模型。使用 DRM 可缓存缓冲区，提交前执行
CPU 同步结束，接收完整输出后复用缓冲区；逐帧验证 PTS，最后一帧验证 EOS。
输出以独占创建方式打开，不覆盖已有文件。每次输出等待上限 2 秒，实机运行
另用 `timeout 30s` 限制异常驱动调用。失败文件可能只含头部，应按退出码判断。

Rock 5B 当前运行库实测：

- NV12：30 帧全部返回，PTS 0..29、最后 EOS 正确；码流 1,075 字节。
  独立 FFmpeg 软件解码无错误；ffprobe 报告 HEVC Main、yuv420p、128×128、
  30 帧。`tools/verify_mpp_encoded_pattern.py` 验证 30 帧内容均不同，亮度
  平均绝对差 0.07681884765625、最大差 4，色度最大差 0。该比较是固定 QP
  合成模式的内容检查，不是无损或原版算法精度验收。
- packed10：配置与参数集仍成功，但首帧没有有效编码数据，探针以
  `missing encoded frame` 失败退出。输出只有 80 字节头部。这进一步说明
  当前路径不能交付保留位深的 Main10 编码；不是其他版本/硬件的通用结论。

板上源代码以安装的 `librockchip_mpp.so.1` 链接完成实测；CMake 已增加工具
目标。仅上传测试源代码，合成帧在板上生成；NV12 码流下载到本机作独立内容
检查，记录 `build/mpp-nv12-pattern-validation.log`。本轮证明 8-bit 帧编码
可用，没有实现 SDK 的独立 8-bit 编码 API、MP4 封装或 GPU 零拷贝导出，
也没有改变原 Main10 API 的位深契约。完整 MPP 导出仍待接入。

## 显式 8-bit SDK 编码接口（2026-09-09）

新增 `MppHevc8Encoder`（`panostitchkit/mpp_video_encoder.hpp`，也包含在总头文件中）。
配置宽高、帧率、GOP 和固定 QP；输入为带独立行步长的 `Nv12VideoFrameView`，
契约固定 8-bit、limited-range BT.709。CPU 上传到 MPP 缓冲区，没有 P010 转换
或软件回退。创建时实际解析 SPS，要求 Main/8-bit/4:2:0 后才返回成功。

`encode(frame, last)` 同步返回一个 `EncodedVideoSample`，数据为 4 字节长度
前缀访问单元；关键帧携带 VPS/SPS/PPS 和完整 hvcC。调用方在最后一帧传
`last=true`，确认输出 EOS 后 `finished()` 为真，禁止再提交。API 将内部
帧 ID 与实际包 PTS 校验后，原样返回调用方的有理数 PTS/DTS/duration；
时间戳严格递增，比较使用有界余数乘积，不溢出 int64，也不做浮点取整。
配置/输入错误不会提交帧；硬件错误后实例保持失败状态。

`pano_mpp_encode_sdk_probe` 在 Rock 5B 验证：30 帧、GOP 10 的 3 个关键帧，
带不同平面行填充的输入、1001/30000 时间戳保持、非法步长拒绝、重复 PTS
拒绝后仍可继续编码、EOS 后拒绝全部通过。最终时间戳实现重建后复跑通过。
独立解码报告 Main/yuv420p/tv/BT.709；30 帧内容不同，亮度平均绝对差
0.03960367838541667、最大差 4，色度差为零。没有 MPP 的 macOS 构建明确
返回 unsupported，未创建探针输出文件。

此 API 尚未接入现有 Main10-only `HevcMp4Muxer` 或拼接 example；后续必须
增加明确的 8-bit 封装选项，不能把 Main 样本当作 Main10 写入。原 Main10
编码接口、完整 AI/增稳/GLES warp 验收及端到端速度目标均未因此完成。

## 显式 Main/8-bit MP4 封装（2026-09-09）

`HevcMp4MuxerConfig::stream_format` 新增 `HevcMp4StreamFormat`，默认保持
`main10_420`；调用方必须显式选 `main_420_8bit` 才能写 Main/8-bit 访问单元。
两者均要求 4:2:0、4 字节 NAL 长度、limited-range BT.709，检查首个及后续
hvcC 的 profile/位深是否符合选择，不会降位深或由输入自动切换模式。
既有 `pixel_format` 字段仅约束默认 Main10 配置，8-bit 配置由 stream_format
决定编码流属性。临时文件、原子提交、覆盖和时间戳策略保持原有实现。

`panostitchkit_hevc_mp4_muxer_tests` 增加 8/10-bit 配置×输入的四种组合，
验证匹配时写入成功、不匹配时返回 unsupported 且不创建目标文件，并拒绝
未知枚举值。原 Main10 与原子文件操作回归在本机和 Rock 5B 均通过。

`pano_mpp_encode_sdk_probe NEW.mp4 --mp4` 在板上完成 MPP→SDK sample→MP4
的 30 帧验证。独立软件解码得到 Main/yuv420p、hvc1、BT.709 限幅范围，
内容检查与裸码流相同。`tools/verify_mpp_encoded_pattern.py FILE --mp4`
进一步逐包检查 PTS=DTS=i×1001、duration=1001，时间基 1/30000，帧率
30000/1001，总时长 30,030 ticks，全部精确。输出样例
`build/mpp-sdk-main8.mp4` 与日志 `build/mpp-sdk-main8-mp4-validation.log`
只用于本地/板上合成测试。

本轮完成的是编码与封装接通，尚未接到拼接 example 的实际素材路径，仍有
CPU 上传；不代表完整 AI/增稳算法、Main10 硬编码或实时导出目标已经完成。

## 基础拼接 example 接入实际素材（2026-09-09）

新增 `pano_mpp_encode_nv12 width height fps-num fps-den frames NEW.mp4`：读取
紧凑 NV12 标准输入，通过 `MppHevc8Encoder` 和显式 Main/8-bit muxer 输出
MP4。检查截断帧、额外输入、编码 EOS，finish 成功才原子提交。不覆盖已有
输出。MP4 轨道时间基选用帧率分子的足够大二次幂倍数，避免 FFmpeg 自动
改写过小时间基，同时保持每帧时刻精确；实际 50fps 使用 1/12800。

`examples/stitch-basic/stitch.py --encoder mpp` 接通实际 OSV 路径：FFmpeg
软件解码 → CPU 基础标定拼接 → FFmpeg 方向调整/BT.709 限幅 NV12 转换 →
SDK MPP HEVC 编码/MP4 → 流复制保留兼容音轨。新增进程和音频封装阶段纳入
取消/失败清理，不回退到软件编码。`--mpp-binary` 可指定编码工具。

Rock 5B `/home/flange/test.OSV` 验证：

- 1024×512、12 帧预览成功，50fps、Main/yuv420p，AAC 音轨保留，独立解码无错。
- 全部 455 帧导出为 3840×1920、50fps、Main/yuv420p，视频 9.1 秒，AAC
  音轨 9.088 秒。全片软件解码无错，逐包检查 PTS=DTS=i×256、duration=256、
  time_base=1/12800 精确，帧数无丢失。板上成片为
  `/home/flange/PanoStitchKit/build/test-basic-mpp-3840-full.mp4`。
- 完整命令实际耗时 208.412 秒，约 2.18fps，未达到实时导出目标。运行中一次
  CPU 采样中，软件解码约 298%、基础拼接约 233%、方向/转换约 197%，MPP
  编码进程约 3.4%。这是定位方向的进程统计，不是阶段耗时或 GPU 利用率证明。
- 单独输入一帧但声明两帧时，在第一帧编码后正确报截断，目标 MP4 未创建。
  Python 既有 5 项输入探测测试通过；预览首帧人工检查有完整全景内容。

基础输出明确不含完整 AI/EIS。全链仍未接入 MPP 解码和 GLES 拼接，保留 CPU
上传与多次转换；完整算法/速度目标继续按 `linux-full-port.md` 推进。

## MPP 解码到 GLES 缩放桥接（2026-09-09）

新增 `pano_osv_mpp_bgra_stream input.OSV eye-size frames`，直接解复用并解码
两路 Main10，利用 `OsvDualCameraFrameScheduler` 验证按时间戳配对、帧数和
双路 EOS。选定帧数后停止提交每路数据并排空解码器，不必解完整素材才能
导出预览。只接受 3840 方形、BT.709 video-range 眼图，拒绝软件 GLES
渲染器和隐式解码回退。

桥接复用 `renderPanoRectP010Bt709LimitedRows`，用恒等 2×2 网格和全不透明
掩码完成 P010→RGBA16F 转换与两眼线性缩放。全分辨率半浮点眼图留在 GPU
直到缩放完成，只回读目标 BGRA8，再按原视频 0/1 顺序输出 hstack。此恒等
网格不是素材标定/EIS/ordinary AI 网格，不代表完整 PanoRect 流程已完成。
MPP 紧凑格式展开、P010 上传及 BGRA 回读仍存在，不是 DMA-BUF 零拷贝。

基础 example 新增 `--decoder mpp-gles` 与 `--decoder-binary`；组合
`--decoder mpp-gles --encoder mpp` 可执行硬解、GLES 转换和硬编。默认软件
模式保持不变。线性缩放与原 FFmpeg 软件滤波不同，不承诺两种基础预览
逐像素相同，也不计入完整 1:1 算法验收。

Rock 5B 实测 12 帧 1024×512 预览成功，人工检查画面方向、两眼顺序和内容
完整。随后完整 455 帧输出为 3840×1920/50fps/Main/yuv420p，AAC 音轨保留。
逐包时间戳检查和独立全片软件解码均通过，解码帧数 455、dup/drop 都为 0。
成片 `/home/flange/PanoStitchKit/build/test-basic-mpp-gles-3840-full.mp4`。
实际命令耗时 164.576 秒，上一软件解码+MPP 编码路径为 208.412 秒；两次
滤波不同且非隔离性能实验，不能据此宣称算法等价或实时目标达成。

运行中一次 CPU 采样：桥接约 77.6%、CPU 基础拼接约 319%、后置转换约
183%、MPP 编码约 4.4%；原软件解码进程不再存在。最终源码重建后单帧桥接
复验输出 2,097,152 字节（512×512×8），双路 EOS 通过；Python 既有五项
输入测试通过。后续仍需减少 CPU 标定/后置转换，并继续完成严格 AI、UV
光栅和增稳移植，不能以本基础路径代替完整目标。

## 2026-09-09：AArch64 NEON Main10 解包

`src/internal/mpp_p010.hpp` 新增 AArch64 NEON 路径，每批把 20 字节
紧凑格式展开为 16 个 P010 分量；通过重叠的 16 字节和 8 字节读取，
保证不读取行尾之外的内存。短行和尾部继续使用原标量实现，非
AArch64 平台也使用标量实现。这里只改变整数解包计算，不改变
像素格式、同步、帧队列、时间戳或拼接算法；仍需 CPU P010 缓冲，
没有实现 DMA-BUF 零拷贝。

扩展 `panostitchkit_mpp_p010_tests`：每个 SIMD 通道覆盖全部 1024
个 10-bit 值，覆盖 0..130 的所有偶数宽度及 1024/3840 宽度、16 种
输入/输出偏移、精确源跨度、输出哨兵和尾部。独立按位打包作为
参考，同时校验新旧解包输出。本机与 Rock 5B CTest 通过，本机
ASan/UBSan 检查通过。

新增可独立编译的 `tools/benchmark_mpp_p010.cpp`。同一数学输入按
3840×3840 YUV420 的 22,118,400 个分量测试，交替先后顺序、三轮
取中位数，每轮各运行四次，并逐分量比较最终输出。M1 Max 单项
测得 2.36 ms → 1.52 ms（1.56×）；Rock 5B/GCC 测得
18.62 ms → 6.76 ms（2.75×）。这是解包内核基准，不是完整导出。

Rock 5B 实际素材 `/home/flange/test.OSV`，同样运行
`build/linux/pano_osv_mpp_decode /home/flange/test.OSV --hash-first-three`：
更新前 455 对帧耗时 28.4843 秒，更新后 26.7572 秒，单次对照缩短
约 6.1%。前三帧双目共六个 P010 哈希、PTS 全部相同；两次均
`pending=0 eos=both`。该对照未对所有帧计算哈希，也不是完整拼接
导出速度测试。日志在板端 `build/mpp-unpack-{before,after}.log`。

仅上传本项目三份源码，已在板端重建解码器和基础路径使用的
`pano_osv_mpp_bgra_stream`、`pano_stitch_basic_stream`。更新后的
MPP→GLES 单帧 512×512 双目输出验证为 2,097,152 字节，硬件
Mali-G610/Panfrost、双路 EOS 正常。完整普通 AI/EIS 的 1:1 和
一分钟视频一分钟导出目标继续未完成。

```sh
g++ -std=c++17 -O3 tools/benchmark_mpp_p010.cpp -o build/benchmark_mpp_p010
build/benchmark_mpp_p010
```

## 2026-09-09：有界 P010 缓冲区复用

扩展解包数学基准，比较固定存储与每轮重新分配清零：Rock 5B 本轮
测得复用约 10.23 ms、重新分配约 31.19 ms。该微基准使用连续输出
数组，用于确认内存分配成本，不代表 SDK 两个平面的精确分项计时。

新增 `src/internal/mpp_p010_pool.hpp`，MPP 解码器每实例最多缓存两
个已释放的 `P010Frame`，同尺寸再次使用时保留两个 vector 的存储，
避免反复分配与清零。每次解码仍覆盖全部 Y/UV 分量后才发布帧；
尺寸、PTS、duration、color、pixel format 会重新设置。仍被任何
消费者持有的共享帧绝不进入缓存，消费者可在另一线程释放帧，或
在解码器销毁后继续持有帧；归还逻辑使用弱引用，不延长解码器
或缓存的生命期。缓存的“两帧”上限不包含消费者仍持有的活跃帧。

新增 CTest `panostitchkit_mpp_p010_pool_tests`，验证共享持有期间
不复用、释放后存储复用、尺寸改变、四线程 4000 次 acquire/release
与内容检查、解码器销毁后的跨线程延迟释放。本机 ASan/UBSan、
ThreadSanitizer 及 CTest 通过；Rock 5B 解包与生命周期 CTest 通过。

已在板端编译部署。同一 455 对帧、9.1 秒 OSV 的
`--hash-first-three` 完整解码：仅 NEON 时为 26.7572 秒，加入缓存
后两次为 11.5591 秒与 8.29504 秒。两次的前三帧双目共六个哈希
和 PTS 都与旧版一致，均 `pending=0 eos=both`。两次结果有波动，
这是实际观测范围，不作为完整导出或普遍实时吞吐保证；也没有
声称对全部帧做过逐帧哈希对照。日志在板端
`build/mpp-pool-{after,repeat}.log`。

基础程序已重新链接。MPP→GLES 桥接运行 12 对 512×512 双目帧，
输出 25,165,824 字节、硬件 Mali-G610、双路 EOS 正常；首帧与
池化前保存的输出逐字节相同。结果为板端
`build/mpp-pool-bridge-512-12.bgra`。完整 ordinary AI/EIS 的 1:1
及一分钟视频一分钟导出目标继续未完成。

## 可选 RGBA DMA 编码输入（2026-09-10）

`MppHevc8Encoder::create(config)` 仍接收 NV12。新重载
`MppHevc8Encoder::create(config, DmaBufPixelFormat::rgba8)` 显式选择 RGBA，
不改变原配置结构布局和入口符号。RGBA 按 R、G、B、A 字节存储，
RGB 为 full-range BT.709，alpha 忽略；输出仍为 limited-range BT.709
HEVC Main 8-bit YUV420。RGBA 只接受已完成生产者设备操作的 DMA 输入，
不接收 CPU NV12 view。尺寸须匹配配置，stride 为可见行字节数向上对齐
64 字节，storage height 向上对齐 16 行；调用阻塞到编码返回后可复用。

在板上项目目录显式使用 TUI：

```sh
PSK_MPP_RGBA_INPUT=1 PSK_DMA_AI_LOOKAHEAD=2 PSK_CPST_BIG_CPU=1 \
  PSK_RKNN_GPU_INPUT=1 PSK_RKNN_NATIVE_INPUT=0 \
  PSK_DMA_DIRECT_MESH=1 PSK_GLES_EDGE_STATISTICS=1 PSK_GLES_ORDINARY_STATISTICS=1 \
  python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

`PSK_MPP_RGBA_INPUT` 仅接受 0/1，1 要求 `--dma-buf`；不设置时仍经 RGA
转换 NV12。完整 9.1 秒素材三轮平均 10.545 秒，对照 10.682 秒，减少约
1.3%；TUI 10.734 秒，仍未实时。MPP 与 RGA 的 CSC 舍入不同：两份成片
455 帧对比 PSNR 46.82 dB，hash 不同。这不是原版 1:1 验收，也未增加
Main10 输出或音频；详细数值见 [性能记录](rock5b-performance-handoff.md#mpp-直接编码-rgba-dma2026-09-10-续做)。

另可显式叠加 `PSK_DMA_ROTATION_GRID=16`：上述配置同轮完整导出平均从
10.578 降到 10.078 秒，TUI 为 10.222 秒。它是有误差的 GPU 投影近似，
默认关闭，样片相对逐像素投影 PSNR 为 47.02 dB；要求 float32 纹理线性
过滤支持。完整命令和限制见 [旋转网格说明](rock5b-performance-handoff.md#可选自适应旋转网格2026-09-10-续做)。

组合配置另可通过 `PSK_DMA_SPLIT_ESTIMATION=1` 重叠 NN 推理与 CPU 后处理，
保持成片 hash，默认关闭。RKNN/GPU 输入加 rotation grid 16 的四轮均值
为 9.934 秒，TUI 10.082 秒，仍未实时；MNN 完整导出也验证 hash 不变。
适用范围及最新命令见 [NN 调度说明](rock5b-performance-handoff.md#可选-nn-推理与后处理重叠2026-09-10-续做)。

DMA 现默认复用 SDK 固定 mask 身份，保留公共 mask 原地修改检测。
上述组合四轮完整导出平均 **9.401 秒**，TUI **9.573 秒**，成片 hash 不变。
无需新增命令参数，`PSK_DMA_FIXED_MASKS=0` 可回退；实机资源失效和 MPP
生命周期验证见 [固定 mask 说明](rock5b-performance-handoff.md#sdk-固定-mask-默认复用2026-09-10-续做)。

手动合成验证不需要素材、模型或 NumPy：

```sh
cmake --build build/linux --target pano_test_mpp_rgba -j4
python3 tools/benchmark_export.py --label mpp-rgba-pattern \
  --ffprobe "$PWD/tools/verify_mpp_rgba_pattern.py" \
  --expected-frames 12 --expected-width 258 --expected-height 130 --expected-fps 30 \
  -- build/linux/pano_test_mpp_rgba '{output}'
# 末尾加 --rga 可对照 RGBA → RGA NV12 → MPP。
```

验证器在基准工具删除临时视频前完整解码，检查 8 个色块、alpha 不变性和
BT.709 limited 元数据。探针还检查填充布局、无效输入、PTS 与 EOS。
该手动目标不参与默认构建；测完保留日志/JSON，删除探针二进制和其对象
文件，避免重复实验堆积产物。
