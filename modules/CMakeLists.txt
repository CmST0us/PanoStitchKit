# 新架构的模块层。依赖方向严格向内：Core ← Contracts ← PluginSDK ←
# Platform ← Runtime ← Kit。任何反向依赖都是设计错误，不是可以临时绕过的
# 构建问题。
#
# 这些模块与旧的 panostitchkit target 并存到 P5。旧 target 在迁移期只作为
# 数值对照实现保留，新代码不调用它。

add_subdirectory(Core)
add_subdirectory(Contracts)
add_subdirectory(Platform)
add_subdirectory(Runtime)
add_subdirectory(Kit)
