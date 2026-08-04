# DJI Studio 1.1.45（build 26798）算法资源

本目录保存从本机已安装的 DJI Studio 精确复制出的算法资源快照，用于在 PanoStitchKit 中核对并复现同版本的拼接与增稳资源输入。除下文明确标注的 EIS 可加载派生 bundle 外，数据文件内容未经转换、重命名或重新编码。

## 版本与来源

- 产品：DJI Studio
- Bundle ID：`com.light.studio`
- 版本：`1.1.45`
- Build：`26798`
- 来源应用：`/Applications/DJI Studio.app`
- 拼接资源来源：`Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/Stitcher-Mac.bundle/case_00`
- HighPrecision 拼接资源来源：`Contents/Frameworks/ml_fis.framework/Resources/{model,cfg}`

上述版本号来自源应用的 `Contents/Info.plist`。

## 目录内容

- `Stitcher-Mac.bundle/case_00/`
  - AI 拼接模型：MNN `.bin` 与全部 Core ML `.mlmodelc`
  - 投影映射：`remap_0.bin`、`remap_1.bin`
  - 动态蒙版模型：`dymask_parsing_model.mlpackage`
  - 历史兼容 MNN：`model_v1.0.1_96x960.bin`；1.1.45 当前正式路径尚无
    消费证据，不能把“随包存在”写成“运行时必定使用”
  - 拼接配置、镜头内外参、标定列表、静态蒙版和动态蒙版
  - 源目录中的其他算法配套资源（包括音频高光模型）
- `ml_fis.framework/Resources/model/`
  - HighPrecision 拼接所需的 Core ML 模型资源
- `ml_fis.framework/Resources/cfg/`
  - HighPrecision 拼接配置与状态资源
- `runtime/PanoPreview.full.bundle`
  - 从同版本 `PanoPreview` 的 arm64 slice 派生；只把 Mach-O filetype 从
    `MH_EXECUTE` 改为 `MH_BUNDLE` 并重新执行 ad-hoc codesign，EIS text/data
    与原 slice 保持不变。它保留原始依赖，只供版本锁定的可选 EIS Host 通过
    `dlopen` 调用 `EisInit`、DirectionLock D 与 EisAndHorizontal E。

为避免遗漏模型之间的配套依赖，本快照完整保留了 `case_00`、`model` 和 `cfg` 三个源目录，而不是只挑选当前已知会访问的文件。

## 完整性校验

`SHA256SUMS` 覆盖本目录内的全部 162 个算法资源/版本锁定运行时文件，路径相对于本目录。根目录的 `README.md` 与 `SHA256SUMS` 自身不参与哈希；模型包内部由 DJI 提供的 `Manifest.json` 属于算法资源，已纳入校验。

在本目录执行：

```sh
shasum -a 256 -c SHA256SUMS
```

SDK 的资源路径解析器只确认这套固定目录布局和对象类型，不会仅凭同名文件就
宣称内容已经验签。构建/部署前应运行上述全量校验；各私有 Host 还会在初始化时
复核它实际读取的模型、配置和运行时指纹。校验开始后到算法调用结束前，不得并发
替换、重写或重定向资源文件，否则任何“先校验、后按路径加载”的实现都存在
验证对象与实际加载对象不一致的竞态。

## 所有权与使用边界

这些资源来自 DJI Studio，相关模型、配置、标定与蒙版的知识产权及授权边界仍归原权利人所有。复制到本仓库仅用于经授权的本地兼容性研究、实现核对与版本复现；此操作不改变文件所有权，也不授予对外分发、再许可或商业使用权。提交或发布前应由项目维护者确认其授权范围。

除上述明确标注的、仅供本地兼容研究使用的 EIS 派生 bundle 外，本目录不包含 DJI 的 framework 可执行文件、动态库或 Metal shader library（`.metallib`）。资源文件本身不能替代同版本的其他私有运行时；若代码依赖 DJI 私有 framework 或 Metal 实现，仍需在合法授权和兼容环境中单独提供。该快照也不代表未公开的 Raw 模型协议已获得兼容支持。
