# Rockchip Linux ARM64 运行库

| 路径 | 内容 |
| --- | --- |
| `include/{mpp,rga,rknn}/` | 公开头文件 |
| `linux-aarch64/` | MPP、RGA、RKNN 用户态动态库 |
| `licenses/` | 上游许可证文本 |
| `SHA256SUMS` | 头文件、库与许可证的校验值 |

## 版本与要求

| 组件 | 要求 |
| --- | --- |
| MPP、RGA | glibc 2.38 或更高版本（取自 Ubuntu 24.04），以及兼容的 Rockchip 内核驱动 |
| RKNN runtime | 2.3.2 |

`include/rknn/rknn_custom_op.h` 来自上游 `v2.3.2` 标签。从同一标签取得的 `rknn_api.h` 与部署版本逐字节相同，因此确认它与部署的 `librknnrt.so` 匹配。

## 构建与安装

- `linux-rk3588` 预设默认使用本目录，并把动态库安装到 `lib/PanoStitchKit/`。
- 要改用系统中兼容的开发包，在新的构建目录中设置 `PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP=OFF`。
- 运行时不需要模型编译器、Python 或虚拟环境。
- 内核驱动、FFmpeg、Zlib、libc 和 libstdc++ 由系统提供。
