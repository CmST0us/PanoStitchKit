# 普通 NN warp 与补偿统计合并（2026-09-15）

实现：df41e54。将双眼 warp、边界计算、补偿 crop/blur、直方图和边缘统计放进同一
Metal command batch。整帧同步提交从 8 次降为 7 次。颜色统计仍依赖 CPU 求出的
可信块与边界，保留其独立提交；没有删除必要的读取同步。

## 实现与契约

- 复用已有有界 MetalCommandBatch，统计编码追加后一次完成，再读取统计向量与
  warp 边界。失败返回前同样收尾；活跃 warp / 统计视图的所有权规则不变。
- 统计接收 warp 的真实 Metal buffer，保持 GPU 读写依赖可见，不通过未完成的
  shared 数据创建别名或 CPU 拷贝。
- AiCompensationDriver 增加同步准备回调，ROI、DSP 尺寸和阈值仍由原驱动计算。
  回调只交付本帧准备与归约结果，时序状态、边缘求解和颜色求解保持原逻辑。
  中立配方接口没有 Metal 句柄；原生批次只出现在 Metal 实现。
- 只有 resident + GPU statistics 启用联合路径，CPU 统计和普通共享 collector
  沿用原路径。默认与 Speed 继续 RealTime=true、禁止帧重排。
- 不修改 shader 运算、模型、采样规则、分辨率、目标码率或帧率。

## 实测

Apple M1 Max / macOS，macos-dev Release，-O3 -DNDEBUG。同一 OSV 前 600 帧（12 秒），
普通 NN、7680×3840、50fps、60Mbps Main10、Speed + RealTime，既有 EIS/颜色补偿开启，
预取关闭。顺序运行，计时不并行构建、测试或转码。稳态按完成第 50→550 帧计算，
总耗时含进程启动与收尾。

| 版本 | 总耗时 | 稳态 |
| --- | ---: | ---: |
| 本轮修改前 | 16.857s | 42.416fps |
| 合并后首次 | 16.236s | 45.062fps |
| 合并后复测 | 14.879s | 45.035fps |
| 合并后时间线 | 14.938s | 44.802fps |

两轮未开时间线的稳态相对本轮基线提高约 6.2%。此前基线曾测到 43.93fps，因此
不能把不同运行条件下的差值视为固定收益。首次运行启动较慢，保留全部原始时间点。
完整导出仍未达到 12 秒 / 1:1，不能把约 45fps 称为实时达标。

时间线选择第 51–550 帧：500 帧共 3500 次 GPU duration，确认每帧 7 次提交。

| CPU 包含范围均值 | 上一轮时间线 | 本轮 |
| --- | ---: | ---: |
| frame.execute | 22.511ms | 21.651ms |
| warp + 补偿准备/统计提交等待 | 2.107 + 2.079ms | 3.118ms |

本轮联合范围包含原先两段工作，不能再与旧子范围叠加。颜色统计仍单独提交，
平均 0.315ms。回调错误 0。

## 验证

- 基线、合并后两轮、时间线均 600 个视频包。去掉 SEI 后全部编码包 framemd5
  与基线一致，hvcC 编码配置一致。不声称整个容器文件或 SEI 字节相同。
- 新增联合路径测试对照 CPU warp + prepare：统计图像逐字节相同，直方图向量、
  掩码边界一致；覆盖小尺寸 RGBA、大尺寸 BGRA，以及消费者失败后重试。
- 7 项相关测试通过：Metal resource_pool、recipe metal_compute、compensation_driver、
  metal_compensation、metal_ai_images、assembly.clip_transport、apple_video_bridge。
- default、可选预取、CPU 统计对照各导出 120 帧成功，检查均 120 包/120 帧、
  has_b_frames=0。这三项是运行与流结构检查，没有额外声称图像逐字节相同。
- macos-dev、modules、sdk-only 构建通过，四项架构边界检查通过；后两种配置在
  macOS 主机构建，不代表实体 Linux/RK3588 运行验证。
- 临时 MP4、构建和运行日志已清理；原始素材、模型及小型验证记录保留。

[测量与验证数据](ordinary-warp-statistics-batch-2026-09-15.json)；
[时间线](ordinary-warp-statistics-batch-2026-09-15.trace.json.gz)。
