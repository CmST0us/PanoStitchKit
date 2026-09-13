# 外部 CMake 集成示例

先安装 SDK，再从任意目录编译本例：

```sh
cmake -S examples/sdk-consumer -B build/consumer -DCMAKE_PREFIX_PATH=/path/to/installed/PanoStitchKit
cmake --build build/consumer
build/consumer/sdk-consumer
```

这个小程序检验 SDK 链接和安装资源路径。完整视频拼接入口为安装目录中的
`bin/pano-export`；调用流程见 `docs/sdk.md`。
