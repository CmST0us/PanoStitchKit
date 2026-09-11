#pragma once

// P010（BT.709 non-constant-luminance、video range）→ RGBA16Float。
//
// 参数块来自 `pano/contracts/bt709.hpp`，与 CPU 路径**同一份取值**——这是契约
// 层存在的理由：两边各写一份"差不多的常量"，矩阵系数差在小数第七位，成片上
// 表现为整体轻微偏色，单帧目视检查发现不了。
//
// 上传路径有一处容易错：`GL_UNPACK_ROW_LENGTH` 以**像素**为单位，而 plane 的
// 行跨度以字节计。跨度不是元素大小的整数倍时无法换算，此时逐行打包成紧密
// 布局再上传。

#include <cstddef>

#include "pano/contracts/image16.hpp"
#include "pano/contracts/p010.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace pano::platforms::gles::kernels {

// 上传两个 plane 并转换，返回 RGBA16Float 纹理。调用方负责读回或继续在 GPU
// 上用它——PanoRect 等下游 operation 走的是后者，整幅眼图不需要落回 host。
Result<GlUint> uploadP010(GlesContext& context, GlesResourceCache& cache,
                          const std::string& slot, const ConstP010Image& input);

// 便利入口：上传、转换、读回。等价性对照与单步验证用它。
Result<Rgba16FloatBuffer> convertP010(GlesContext& context,
                                     GlesResourceCache& cache,
                                     const ConstP010Image& input);

}  // namespace pano::platforms::gles::kernels
