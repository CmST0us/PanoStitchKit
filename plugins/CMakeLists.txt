# 能力插件。每个插件只依赖 Contracts / PluginSDK 与自己的平台库，
# 互相之间不 include 实现。
# 容器读取先于相机插件：后者依赖前者的接口。
add_subdirectory(containers/dng)
add_subdirectory(containers/hevc)
add_subdirectory(containers/isobmff)
add_subdirectory(containers/mp4)
add_subdirectory(containers/osv)
add_subdirectory(cameras/dji)
add_subdirectory(recipes/studio1211)
add_subdirectory(recipes/studio1211-highprecision)
