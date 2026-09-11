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
# 传统（PISFlowAB）配方。它链 studio1211 取被冻结的数值入口；理由与
# HighPrecision 不链它的理由是同一条，见那个目录的 CMakeLists。
add_subdirectory(recipes/studio1211-traditional)
