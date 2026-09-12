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
#include "pano/assembly/studio1211.hpp"
#include "pano/kit/session.hpp"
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
//
// **产品路径上不要用这个参数。** 七张表是每帧重叠带的统计解出来的，而那次分析
// 发生在 ai.compose 那一步中途（执行器一次 `run()` 的内部），调用方在这里还拿不到
// 它。产品路径用 `attachOq101Compensation`：表由柱面那一步的绑定自己取、自己上传。
// 这个参数留给单帧诊断与对照——它们手里本来就有一份算好的补偿。
Status uploadOq101FrameResources(
    Machine& machine, BackendDeviceID device,
    const recipes::studio1211::EisDualCameraCpuMesh& mesh,
    const std::optional<ColumnCompensationView>& compensation,
    recipes::studio1211::Oq101BindingResources& resources);

// 把**这个会话自己的**补偿交接口与上传口接到它的绑定资源上。
//
// 这是 colorAdjust 那条链在产品路径上的接法，与 `uploadOq101FrameResources` 的
// `compensation` 参数**二选一**：接了交接口之后那七张写死的表会被清掉，柱面那一步
// 每帧自己从交接口取本帧的分析结果。
//
// ## 为什么必须在会话建好之后，而且必须用会话自己的注册表
//
// 做分析的是 AI 那个 provider，而它是**每会话一个**的：实例在
// `PreparedComposition::makeFrameSession()` 里 `instantiateForSession()` 之后才
// 存在。从顶层注册表取到的是那个"造计划时问 supports() 用的样板"，不是这个会话
// 跑的那一个。取错了不会报错，只会让柱面那一步每帧都说"本帧没有可用的逐列补偿
// 分析结果"——那句话是对的，但它指不出真正的原因。
//
// `device` 必须是**柱面那一步落在的那台设备**：七张表要送进它的域。计划里那个
// stage 的 `BackendDeviceID` 就是答案，调用方从 `session.plan()` 读。
Status attachOq101Compensation(
    Machine& machine, BackendDeviceID device, const PanoramaSession& session,
    recipes::studio1211::Oq101BindingResources& resources);

}  // namespace pano::assembly
