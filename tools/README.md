# 工具导航

所有命令从仓库根目录执行。源码文件保留原路径，以兼容 CMake、Makefile、
测试 include 和研究记录中的复现命令。脚本的名称不代表它属于 SDK 运行时。

| 工具或文件模式 | 用途 |
| --- | --- |
| `pano_stitch_dji_osv_main10.mm` | 当前 OSV Main10 导出入口；使用默认 source 后端 |
| `pano_inspect.cpp` | 元数据查看 |
| `pano_*probe*`、`pano_benchmark_*` | 平台能力探测和性能测量 |
| `pano_stitch_dji_mnn_stream.cpp`、`pano_stitch_dji_eis_mnn_10bit_stream.cpp` | 旧版私有 Host 诊断工具 |
| `build_global_rotation_air.py` | 从本库 AIR 源文件构建全局旋转 shader |
| `snapshot_dji_algorithm_resources.py` | 创建按版本固定的数据快照 |
| `verify_sdk_without_studio.py` | 独立 SDK 运行验证辅助 |
| `research_*oracle*`、`prepare_eis_oracle_bundle.py` | 调用原版实现建立对照，可能需要指定版本私有二进制 |
| `research_*replay*` | 对已有输入重放 SDK 或阶段结果 |
| `research_stream_sequence_1211.py` | 原版或 SDK 连续帧研究运行器 |
| `research_sequence_digest_compare_1211.py` | 校验完整结束记录并比较逐帧摘要 |
| `research_*.hpp`、`*_native_*.inc` | 研究探针共用代码 |

正式安装由根目录 CMake 的 install 规则控制；并非此目录的所有工具都会安装。
长序列对照本轮已停止，运行记录保留在 `build/`；不把不完整运行当成通过。
对照范围和未决项见 [交付状态](../docs/delivery-status.md)。
