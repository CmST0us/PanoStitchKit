#pragma once

// 把 OQ101 一帧的绑定资源装起来。
//
// 这是 P5 清单第 1、2 项的合流点。在它之前三样东西各自都有了，但**没有任何一层
// 能把它们拼成 `Oq101BindingResources`**：
//
//   * 遮罩来自资源根（`resources.hpp`），
//   * 网格与 texcoord 来自每帧几何驱动（`oq101_geometry.hpp`），
//   * 七张补偿表来自 `compensation_tables.hpp`，
//
// 而"把主机字节送进设备域"要同时握住那个域的分配器与映射口——那是组合根的事
// （`Machine::uploaderFor()`）。所以装配住在这里，不住在配方里：配方不该认识
// 设备号，也不该认识资源池。
//
// ## 每片段一次 vs 每帧一次
//
// 遮罩是每片段一次；网格与七张表是**每帧**的。所以这里分成两个入口：
// `uploadOq101ClipResources` 只做遮罩，`uploadOq101FrameResources` 把每帧那几样
// 填进同一份资源里。把遮罩也每帧上传一次不会报错——3840×3840 两张，每帧 30 MiB
// 的无谓传输。

#include <optional>
#include <string>

#include "pano/assembly/machine.hpp"
#include "pano/recipes/studio1211/compensation_pipeline.hpp"
#include "pano/recipes/studio1211/oq101_bindings.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::assembly {

// 片段级：两张遮罩。返回的资源里只有遮罩与相机号，网格那几样由逐帧入口补上。
//
// `productSchema` 决定读哪一组遮罩（"oq101" / "oq102"）——**两组的尺寸不同**
// （3840 与 1920），拿错一组会在解压长度校验上失败而不是静默出错，但错误信息会
// 指向"文件坏了"。
Result<recipes::studio1211::Oq101BindingResources> uploadOq101ClipResources(
    Machine& machine, BackendDeviceID device, const std::string& resourceRoot,
    const std::string& productSchema, CameraID masterCamera = CameraID{1},
    CameraID slaveCamera = CameraID{2});

// 逐帧：把网格与（可选的）七张补偿表填进 `resources`。
//
// `mesh` 是 `Oq101GeometryDriver::advance()` 给出的那一份。**网格与 texcoord 用
// 同一对面**：见 `Oq101BindingResources::masterTexcoord` 的注释，OQ101 的产品路径上
// 它们就是同一份数据。
//
// `compensation` 为空表示这条链不走 colorAdjust。给了就上传七张表——张数与槽位
// 顺序由 `compensation_tables.hpp` 决定，这里不重排。
Status uploadOq101FrameResources(
    Machine& machine, BackendDeviceID device,
    const recipes::studio1211::EisDualCameraCpuMesh& mesh,
    const std::optional<ColumnCompensationView>& compensation,
    recipes::studio1211::Oq101BindingResources& resources);

}  // namespace pano::assembly
