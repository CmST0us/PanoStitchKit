# 运行资源

- `dji-studio/1.2.11-build28782/`：原始模型图与权重、标定配置、遮罩等算法数据。
- `models/ordinary-fp16.rknn`：RK3588 正式普通 NN FP16 模型。
- `models/ordinary-static-fused.mnn`：普通 NN 的 MNN 备用模型，需要显式启用 MNN 开发库。

模型通过普通 Git 文件提供；`.gitattributes` 禁用这些资源的 LFS 过滤。
配置和编译均校验 SHA256SUMS，缺失或错误内容会中断构建。
运行资源不要放入 `build/`，也不要在忽略目录保存唯一副本。

从 Git 提交正常 clone 得到的资源可承受 `git clean -xdf`；尚未 add/commit 的新文件
仍属于未跟踪文件，清理前应先保存当前变更。
