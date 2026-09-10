#pragma once

// 把旧的 DjiVideoMetadata 翻译成新相机 profile 需要的中立 RigInput。
//
// 这是迁移桥，见本目录 README。它是唯一允许从新代码指向旧库的依赖，
// OSV 容器解析迁移完成后删除。

#include "panostitchkit/video_metadata.hpp"
#include "pano/cameras/dji/camera_profile.hpp"

namespace pano::bridge {

// 缺少标定时明确失败：没有外参就没有 rig，用单位四元数代替会得到一张
// 两眼重叠的全景图，而且没有任何地方报错。
Result<cameras::dji::RigInput> makeRigInput(
    const panostitchkit::DjiVideoMetadata& metadata);

// 一步到位：解析元数据并解析 profile。
Result<cameras::dji::ResolvedProfile> resolveProfile(
    const panostitchkit::DjiVideoMetadata& metadata, ClipID clip);

}  // namespace pano::bridge
