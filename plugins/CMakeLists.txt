# 能力插件。每个插件只依赖 Contracts / PluginSDK 与自己的平台库，
# 互相之间不 include 实现。
add_subdirectory(cameras/dji)
add_subdirectory(containers/isobmff)
add_subdirectory(recipes/studio1211)
