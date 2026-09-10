# 构建与模型维护

`build_global_rotation_air.py` 是 macOS CMake 必需的构建步骤：将 `src/metal/` 中的
AIR 源码编译为嵌入 SDK 的 Metal 库。输出均写入当前 CMake 构建目录。

`models/` 用于维护源模型的转换流程；正常 SDK 构建使用已经纳入仓库的转换模型。
