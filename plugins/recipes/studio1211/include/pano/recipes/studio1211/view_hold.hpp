#pragma once

// 经纬全景域的 ViewHold：把逐行（或逐切片）的姿态差折算成一张反向采样表。
//
// ViewHold 的作用是让画面"锁住"参考时刻的朝向：相机在曝光期间转了，输出仍按参考
// 姿态取景。滚动快门下**每一行的姿态都不同**，所以它必须是逐行的——按整帧一个姿态
// 处理会在快速转动时留下剪切形变，而那不报错。
//
// ## 坐标表与采样分开
//
// `buildViewHoldMap()` 只产出浮点源坐标，`applyViewHoldMap*()` 才采样。同一帧的
// 8 位与 16 位两条路共用一张表——姿态 warp 只算一次。合在一起写会让位深不同的两条
// 路各算一遍同样的三角函数。
//
// ## 两种样本布局，语义不同
//
//   normalizedEndpoints  首尾样本对应画面归一化坐标 0 与 1，中间线性插值。
//   sliceCenters         第 i 个样本对应第 i 个等分切片的**中心**。样本数等于输出
//                        高度时，第 y 行直接取第 y 个样本，不再二次插值。
//                        那条捷径当前**在数值上是冗余的**——但它是第二道保险，
//                        理由与实测数据写在 src/view_hold.cpp 里。
//
// ## 水平循环、垂直夹取
//
// 经纬图在经度方向是环形的，所以 x 采样要循环；纬度方向没有环形可言，超出就夹到
// 首末行。用同一种处理会让极点附近的像素从另一极取样。

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::studio1211 {

enum class ViewHoldSampleLayout : std::uint8_t {
    normalizedEndpoints,
    sliceCenters,
};

struct ViewHoldOptions {
    bool enabled = false;
    Quaternion referenceImuToWorld;
    // 逐行或逐切片的当前姿态。为空且 enabled 时是错误，不是"退化成不启用"。
    std::vector<Quaternion> currentImuToWorld;
    Quaternion panoramaToImu;
    // DNG 的扫描方向决定按时间排列的样本是从底到顶还是从顶到底。
    bool reverseScan = false;
    ViewHoldSampleLayout sampleLayout = ViewHoldSampleLayout::normalizedEndpoints;
};

// 源全景的浮点像素坐标。
struct ViewHoldSourceCoordinate {
    float x = 0.0F;
    float y = 0.0F;
};

struct ViewHoldMap {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<ViewHoldSourceCoordinate> sourceCoordinates;
};

// 建反向采样表。`enabled` 为 false 时表是恒等的——仍然产出，因为调用方按同一条
// 路径走，少一个分支。
Result<ViewHoldMap> buildViewHoldMap(std::size_t width, std::size_t height,
                                     const ViewHoldOptions& viewHold);

// 给定行取到的姿态。导出是为了让对照能单独钉住"切片中心不再二次插值"这条。
Quaternion viewHoldAttitudeForRow(const ViewHoldOptions& options, std::size_t row,
                                  std::size_t rowCount);

// 按采样表重采样。两条入口只差元素类型与量化上限，逻辑逐字相同——**采样在 double
// 上做、最后一步才量化**，中途落回 8/16 位会在双线性权重上丢精度。
//
// 采样表在这里**再校验一遍**（有限、在界内）。表是上一步产出的，理论上不会越界；
// 但这两条入口是公开的，调用方可能自己拼一张表，而越界读出来的是相邻行的内容，
// 不报错。
Result<platforms::host::ImageBuffer> applyViewHoldMap(
    const platforms::host::ImageSpan& source, const ViewHoldMap& map);

Result<platforms::host::Rgba16Buffer> applyViewHoldMapRgba16(
    const platforms::host::Rgba16Span& source, const ViewHoldMap& map);

}  // namespace pano::recipes::studio1211
