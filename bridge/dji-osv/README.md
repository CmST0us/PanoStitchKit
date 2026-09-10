# 迁移桥：DJI OSV 元数据 → 新相机 profile

这是一座**临时的桥**，不是目标架构的一部分。

新的 `plugins/cameras/dji` 只接受中立的 `RigInput`，因此不依赖旧 SDK。
但真实数据目前只有旧的 `readDjiVideoMetadata()` 能解析出来。这个 target
同时链接两边，把 `DjiVideoMetadata` 翻译成 `RigInput`。

它的存在让新模块第一次被真实数据驱动，而不是只跑替身。

## 何时删除

P2 把 OSV 容器解析迁成 `plugins/containers/osv` 之后，importer 会直接产出
`RigInput`，这座桥随之删除。它出现在依赖图上，本身就是"OSV importer 还没迁"
的标记。

## 为什么不放进 plugins/

`plugins/` 下的插件只允许依赖 Contracts / PluginSDK 与自己的平台库。
这个 target 依赖旧的 `panostitchkit`，把它塞进 `plugins/` 会让那条规则
出现一个说不清的例外。放在单独的 `bridge/` 目录，依赖方向的破例就是显式的、
可数的、且有明确退出条件。
