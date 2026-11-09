# SDK 接入示例

一个使用 `find_package(PanoStitchKit)` 的最小外部工程。它链接 SDK、解析安装包中的资源路径，并探测本机设备。

```sh
cmake -S examples/sdk-consumer -B build/consumer -DCMAKE_PREFIX_PATH=/path/to/PanoStitchKit
cmake --build build/consumer
build/consumer/sdk-consumer
```

完整的拼接流程见 [SDK 集成](../../docs/sdk.md)。
