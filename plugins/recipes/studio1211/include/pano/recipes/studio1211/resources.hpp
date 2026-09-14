#pragma once

// 版本锁定的算法资源包布局，以及从它读出两张 PanoRect 遮罩。
//
// 这里只描述**可安全重定位的数据文件**。framework、dylib、metallib 不属于这个
// 资源包——它们是 DJI 的编译产物，而这条链只依赖被提取出来的**素材**。
//
// ## 没有默认根
//
// 旧实现在资源根为空时回退到构建期常量 `PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT`。
// 这里**不回退**：`Oq101Requirements::resourceRoot` 已经强制非空，而回退会让
// "这次用哪份素材"悄悄变成一个构建选项——同一台机器可以跑不同版本的资源，同一份
// 资源也可以在不同机器上跑，把两者绑在一起就是把配置藏进编译。
//
// ## 只有 1.2.11 的那一套
//
// 旧实现还留着 1.1.45 的入口，以及"先按 1.1.45 读、再交换两路并清掉 sRGB 采样"
// 这个两步写法。这里直接写 1.2.11 的结果：`..._r...` 绑 master、`..._l...` 绑
// slave、两路都按 UNORM 采样（不过 sRGB EOTF）。中间那一步没有消费者，留着它就是
// 留一条没人走的路。等价性由 `sdk.migration_pano_rect_masks` 逐字节钉住。

#include <string>

#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace pano::recipes::studio1211 {

struct Studio1211ResourcePaths {
    // 以下全部是**已存在对象的 canonical 绝对路径**。
    std::string root;
    std::string stitcherCaseRoot;
    std::string aiModelRoot;
    std::string remap0;
    std::string remap1;
    std::string legacyMnnModel;
    std::string highPrecisionModelRoot;
    std::string highPrecisionConfigRoot;
};

// 只校验固定目录布局与文件类型，**不把"同名文件存在"冒充版本指纹校验**——
// 指纹由 `tools/dev/verify-dji-resources-*` 负责。校验完成到使用结束之间，
// 调用方不得替换或修改资源树。
//
// 不搜索 /Applications、当前工作目录或环境变量，也不把其他版本当作回退。
Result<Studio1211ResourcePaths> resolveStudio1211Resources(
    const std::string& resourceRoot);

// 普通 Apple Core ML 模型；仅在选择该后端时校验，不影响其他平台资源包。
Result<std::string> resolveStudio1211OrdinaryModel(const std::string& resourceRoot);

// OQ101：`101_mask_fisheye_91_8_r` 绑 master、`..._l` 绑 slave，两路都不过
// sRGB EOTF。**两路绑反不会报错**，画面上下两半会互换遮罩。
Result<PanoRectMaskPair> loadOq101PanoRectMasks(const std::string& resourceRoot);

// OQ102：`102_mask_00` 绑 master、`102_mask_01` 绑 slave，尺寸是
// **1920×1920**（不是 OQ101 的 3840），两路都不过 sRGB EOTF。
//
// 与 OQ101 的绑定方向相反。旧实现在那里留了一句注释解释为什么：生产侧按 01/00
// 命名，而 PanoPipeline 在绑定纹理时又换了一次——两次相反的换向抵消之后，这一路
// 的文件名顺序与相机顺序是一致的，OQ101 那一路则不是。
Result<PanoRectMaskPair> loadOq102PanoRectMasks(const std::string& resourceRoot);

}  // namespace pano::recipes::studio1211
