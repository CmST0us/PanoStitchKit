# 平台 provider。原生依赖只属于各自的 target，不外溢到中立模块。
add_subdirectory(providers/host)
# Metal provider 在所有平台都能编译（运行期垫片走 dlopen），只在 Apple
# 上真正可用——这样"没有 Metal"是一个可返回的结果，而不是链接期失败。
add_subdirectory(providers/metal)
