#!/usr/bin/env python3
"""Generate the P0 asset inventory for the architecture refactor.

Every file under src/ and include/panostitchkit/ is classified by production
use, test coverage, DJI-binary dependency and its target module in the
refactor. The output is docs/validation/asset-inventory.md.

Run from the repository root:  python3 tools/dev/asset_inventory.py
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Target module for each source group, in match order. See docs/ROADMAP.md
# section 4; the first matching pattern wins.
MODULE_RULES: list[tuple[str, str, str]] = [
    (r"^(pis_flow_ai_ab|pis_flow_ab_sep|raw_stitcher|high_precision|"
     r"dji_eis_runtime)\b", "research/harness/dji-hosts", "P0"),
    (r"^high_precision_compensation\b", "research/harness/dji-hosts", "P0"),
    (r"^(math|int128|unorm16_half)\b", "modules/Core", "P1"),
    (r"^(status|image|image16)\b", "modules/Contracts", "P1"),
    (r"^(osv_frame_scheduler|bounded_channel|parallel_for_rows)\b",
     "modules/Runtime", "P1"),
    (r"^oq101_main10_stitcher\b", "modules/Kit + modules/Runtime", "P2"),
    (r"^stitcher\b", "recipes + research/harness (split)", "P0+P2"),
    (r"^(video_metadata|dji_model_resource|dji_studio_resources)\b",
     "plugins/cameras/dji", "P2"),
    (r"^(compensation_|edge_|exposure|mps_gaussian)", 
     "plugins/recipes/studio1211/photometric", "P2"),
    (r"^high_precision_", "plugins/recipes/studio1211-highprecision", "P4"),
    (r"^traditional_compensation\b", "plugins/recipes/traditional", "P4"),
    (r"^(pis_flow_ai|pis_flow_ab_sun_glare|flow|seam|multiband|nn_color|"
     r"sun_glare|rgba16_flow)", "plugins/recipes/studio1211", "P2"),
    (r"^(projection|pano_rect|eis)", 
     "plugins/recipes/studio1211/geometry", "P2"),
    (r"^(metal_gpu|metal_p010|metal_|global_rotation)",
     "platforms/providers/metal", "P2"),
    (r"^video_toolbox_codec\b", "platforms/providers/apple-video", "P2"),
    (r"^(osv_demuxer|hevc_)", "plugins/containers + plugins/sinks", "P2"),
    (r"^dng_metadata\b", "plugins/containers/dng", "P2"),
    (r"^(gpu_compute_cuda|hw_video_codec)",
     "platforms/providers/{cuda,vaapi}", "P3.5"),
    (r"^(gpu_compute|gpu_stage_validation|gles_|ai_.*_gles|dma_.*_gles)",
     "platforms/providers/opengl", "P3"),
    (r"^(mpp_|rga_)", "platforms/providers/rockchip-{mpp,rga}", "P3"),
    (r"^(dma_buf|egl_display)", "platforms/interop/dmabuf-egl", "P3"),
    (r"^(p010_bt709|high_capacity_cpu_scope)",
     "platforms/providers/host", "P2"),
    (r"^ml_fis_runtime_lease\b", "research/harness/dji-hosts", "P0"),
    (r"^configuration_generation\b", "plugins/cameras/dji", "P2"),
]

# Paths that prove a runtime dependency on DJI's own compiled binaries. These
# name executables, not the same-named framework subdirectories that hold
# extracted data: ml_fis.framework/Resources is a legitimate data resource.
# Matched against comment-stripped source, so documentation references to DJI
# function names do not count.
DJI_RUNTIME_MARKERS = [
    "PanoPreview.full.bundle", "ML_ImageStitcherInit",
    "Versions/A/DualStitcher", "libdInfer.dylib",
    "openmcv2.framework/openmcv2", "ml_fis.framework/ml_fis",
    "DJI Studio.app",
]

BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
LINE_COMMENT = re.compile(r"//.*$", re.M)


def strip_comments(body: str) -> str:
    """Comments naming a DJI symbol document the reimplementation; they are
    not a dependency. Only code counts."""
    return LINE_COMMENT.sub(" ", BLOCK_COMMENT.sub(" ", body))


@dataclass
class Asset:
    path: Path
    loc: int
    production: bool
    tests: list[str] = field(default_factory=list)
    dji_markers: list[str] = field(default_factory=list)
    module: str = "unclassified"
    phase: str = "-"

    @property
    def stem(self) -> str:
        return self.path.stem


def production_sources() -> set[str]:
    """Source files the shipped static library actually compiles."""
    text = "".join(
        (ROOT / name).read_text(encoding="utf-8")
        for name in ("cmake/Library.cmake", "cmake/MacOS.cmake")
    )
    return set(re.findall(r"src/([A-Za-z0-9_./]+\.(?:cpp|mm))", text))


def test_references() -> dict[str, list[str]]:
    """Map a header/source stem to the tests that include or name it."""
    references: dict[str, list[str]] = {}
    for test in sorted((ROOT / "tests").glob("test_*.*")):
        body = test.read_text(encoding="utf-8", errors="replace")
        for stem in re.findall(r'panostitchkit/([A-Za-z0-9_]+)\.hpp', body):
            references.setdefault(stem, []).append(test.name)
    return references


def classify(stem: str) -> tuple[str, str]:
    for pattern, module, phase in MODULE_RULES:
        if re.match(pattern, stem):
            return module, phase
    return "unclassified", "-"


def scan() -> list[Asset]:
    produced = production_sources()
    references = test_references()
    assets: list[Asset] = []
    roots = [
        (ROOT / "src", ("*.cpp", "*.mm", "*.hpp", "*.inc")),
        # 内部头文件同样是产品代码：其中不少是 header-only 的算法实现，
        # 不清点它们会低估待迁移的工作量。
        (ROOT / "src" / "internal", ("*.hpp", "*.inc")),
        (ROOT / "include" / "panostitchkit", ("*.hpp",)),
        (ROOT / "research/harness/dji-hosts/src", ("*.cpp", "*.hpp")),
        (ROOT / "research/harness/dji-hosts/include/panostitchkit/harness",
         ("*.hpp",)),
    ]
    for base, patterns in roots:
        for pattern in patterns:
            for path in sorted(base.glob(pattern)):
                body = path.read_text(encoding="utf-8", errors="replace")
                relative = path.relative_to(ROOT)
                module, phase = classify(path.stem)
                assets.append(Asset(
                    path=relative,
                    loc=body.count("\n") + 1,
                    production=(
                        not str(relative).startswith("research/")
                        and (str(relative).removeprefix("src/") in produced
                             or path.suffix == ".hpp")),
                    tests=sorted(set(references.get(path.stem, []))),
                    dji_markers=sorted(
                        marker for marker in DJI_RUNTIME_MARKERS
                        if marker in strip_comments(body)),
                    module=module,
                    phase=phase,
                ))
    return assets


# 已完成迁移的旧文件 → 新位置。每一项都必须有 tests/ 下带 migration label
# 的逐位等价对照；没有对照的不算迁移完成。
MIGRATED: dict[str, str] = {
    "src/edge_compensation.cpp": "plugins/recipes/studio1211",
    "src/hevc_annexb.cpp": "plugins/containers/hevc",
    "src/internal/dma_buf_identity.hpp": "platforms/interop/dmabuf-egl",
    "src/internal/mpp_p010.hpp": "platforms/providers/rockchip-mpp",
    "src/mpp_video_decoder.cpp": "platforms/providers/rockchip-mpp",
    "src/hevc_annexb.hpp": "plugins/containers/hevc",
    "src/rga_video.cpp": "platforms/interop/dmabuf-egl + platforms/providers/rockchip-rga",
    "include/panostitchkit/dma_buf_image.hpp": "platforms/interop/dmabuf-egl",
    "src/internal/egl_display_lease.hpp": "platforms/interop/dmabuf-egl"
                                          "（display lease 由 GLES provider 的"
                                          "上下文直接管理，不再单列）",
    "src/edge_light_portable.cpp": "platforms/providers/host + plugins/recipes/studio1211（编排入口）",
    "src/eis_rotation.cpp": "plugins/recipes/studio1211",
    "src/hevc_configuration.cpp": "plugins/containers/hevc",
    "src/rgba16_flow.cpp": "platforms/providers/host/src/rgba16_warp.cpp",
    "src/osv_demuxer_ffmpeg.cpp": "plugins/containers/osv",
    "src/hevc_mp4_muxer_ffmpeg.cpp": "plugins/containers/mp4",
    "src/hevc_mp4_muxer_stub.cpp": "plugins/containers/mp4（hevc_muxer_unavailable.cpp）",
    "src/osv_demuxer_stub.cpp": "plugins/containers/osv（demuxer_unavailable.cpp）",
    "src/unorm16_half.cpp": "modules/Core/src/half.cpp",
    "src/p010_bt709.cpp": "platforms/providers/host/src/p010_bt709.cpp",
    "src/compensation_alpha.cpp":
        "plugins/recipes/studio1211/src/compensation_alpha.cpp",
    "src/compensation_gains.cpp":
        "plugins/recipes/studio1211/src/compensation_gains.cpp",
    "src/compensation_histogram.cpp":
        "plugins/recipes/studio1211/src/compensation_histogram.cpp",
    "src/compensation_postprocess.cpp":
        "plugins/recipes/studio1211/src/compensation_postprocess.cpp",
    "src/compensation_frame.cpp":
        "plugins/recipes/studio1211/src/compensation_frame.cpp",
    "src/internal/eis_half_angle_math.hpp":
        "plugins/recipes/studio1211 heading_math.hpp",
    "src/internal/eis_heading_atan2.hpp":
        "plugins/recipes/studio1211 heading_math.hpp",
    "src/internal/nn_sha256.hpp": "modules/Core/include/pano/core/digest.hpp",
    "src/internal/bounded_channel.hpp":
        "modules/Runtime/include/pano/runtime/channel.hpp",
    "src/projection.cpp":
        "plugins/recipes/studio1211/src/projection.cpp",
    "src/pis_flow_ai_fixed16.cpp":
        "platforms/providers/host/src/ordinary_fixed16.cpp",
    "src/internal/nn_fixed16.hpp":
        "platforms/providers/host ordinary_fixed16.hpp",
    "src/parallel_for_rows.hpp":
        "platforms/providers/host/include/pano/platforms/host/parallel_for.hpp",
    "src/internal/metal_reciprocal.hpp":
        "platforms/providers/host/src/metal_compatible_math.cpp",
    "src/seam_blend_portable.cpp":
        "platforms/providers/host/src/seam_blend.cpp",
    "src/compensated_blend_portable.cpp":
        "platforms/providers/host/src/seam_blend.cpp",
    "src/compensation_correct_portable.cpp":
        "platforms/providers/host/src/compensation_correct.cpp",
    "src/mps_gaussian_portable.cpp":
        "platforms/providers/host/src/gaussian_blur.cpp",
    "src/compensation_prepare_portable.cpp":
        "platforms/providers/host/src/compensation_prepare.cpp",
    "src/internal/metal_float_sampler.hpp":
        "platforms/providers/host metal_compatible_math.hpp",
    "src/edge_mask_portable.cpp":
        "platforms/providers/host/src/edge_light.cpp",
    "src/video_metadata.cpp":
        "plugins/containers/isobmff + modules/Core wire + plugins/cameras/dji",
    "src/sun_glare.cpp":
        "platforms/providers/host/src/sun_glare.cpp",
    "src/eis_mesh.cpp":
        "plugins/recipes/studio1211/src/pano_mesh.cpp",
    "src/exposure.cpp":
        "plugins/recipes/studio1211 exposure.cpp + exposure_field.cpp",
    "src/flow.cpp":
        "plugins/recipes/studio1211/src/optical_flow.cpp",
    "src/pis_flow_ai.cpp":
        "plugins/recipes/studio1211/src/ai_flow.cpp",
    "src/dng_metadata.cpp":
        "plugins/containers/dng/src/metadata.cpp",
    "src/multiband.cpp":
        "plugins/recipes/studio1211/src/multiband.cpp",
    "src/nn_color.cpp":
        "plugins/recipes/studio1211/src/nn_color.cpp",
    "src/seam.cpp":
        "plugins/recipes/studio1211 seam.cpp + dynamic_seam.cpp",
    "src/image16.hpp":
        "platforms/providers/host/include/pano/platforms/host/image16.hpp",
    "src/pis_flow_ab_sun_glare.cpp":
        "plugins/recipes/studio1211/src/ab_sun_glare.cpp",
    "src/compensation_color_portable.cpp":
        "platforms/providers/host/src/color_statistics.cpp",
    "src/compensation_histogram_portable.cpp":
        "platforms/providers/host/src/histogram_statistics.cpp",
    "src/pis_flow_ai_portable.cpp":
        "platforms/providers/host/src/flow_resample.cpp",
    "src/pis_flow_ai_threshold_portable.cpp":
        "platforms/providers/host/src/flow_resample.cpp",
    "src/internal/edge_mask_byte_tables.hpp":
        "platforms/providers/host src/edge_mask_tables.hpp",
    "src/osv_frame_scheduler.cpp": "modules/Runtime/src/decode_scheduler.cpp",
}

# 部分迁移：文件的一部分已经迁走并通过等价对照，其余仍在旧实现里。
# 这些**不计入**已完成——按整文件计会高估进度。
# 按**已记录的决定**不迁移的文件，以及决定的出处。
#
# 与 PARTIALLY_MIGRATED 分开：那个是"迁了一部分，剩下的还要迁"，这个是"剩下的
# 部分按决定就留在旧实现里，直到 P5 整体退役"。两者混在一起时，燃尽数字里那
# 三万行看起来都像"还没干的活"，实际有相当一部分是**已经决定不干**的。
#
# 这不改变燃尽的口径——不退役旧实现就不算完，headline 仍按整份文件算。它只是把
# 剩余量分成"按决定保留"与"确实没迁"两类，让读的人知道差距在哪。
DEFERRED_BY_DECISION: dict[str, str] = {
    "src/gpu_compute.cpp": "会话外观与二十余个入口的转发属于组合层；"
                          "整份搬过去等于重建那个单体（ROADMAP P3）",
    "src/metal_gpu.cpp": "三个渲染 operation 与原生帧桥接均已迁出；"
                        "剩下的会话外观（池容量策略、缓存裁剪、传输计数）属于组合层",
    "src/pis_flow_ai_estimator.cpp": "跨 CoreML、GPU 处理与串行 worker 的编排，"
                                    "属于 P4 规模的组合，不按 operation 迁",
    "src/hw_video_codec_ffmpeg.cpp": "P3.5；板子上没有可验证的 CUDA/VAAPI 设备"
                                    "（ROADMAP D-3）",
    "src/gpu_compute_cuda.cpp": "P3.5；同上（ROADMAP D-3）",
    "src/stitcher.cpp": "每一族都已迁出并逐位对照（见下表的详细清单）；剩下的只有"
                       "对高精度那条独立子系统的转发，而分派已改为按接口注入它。"
                       "按三步迁移规则，旧实现的退休留到 P5",
}

PARTIALLY_MIGRATED: dict[str, str] = {
    "src/pis_flow_ai_sep.cpp": "CPST payload 的类型与自校验此前已随 pano_rect 迁出；"
                              "这次补上 alpha 高度对 Cylinder 源图几何的业务校验 → "
                              "plugins/recipes/studio1211/pano_rect。gamma 视图的"
                              "校验**不单独迁**——它就是一个 RGBA16Float 视图，"
                              "contracts 的 Rgba16FloatSpan::validate() 已覆盖其全部"
                              "检查（还多查首地址对齐），八种情形的接受/拒绝逐一对过。"
                              "Metal 原生帧那半边未迁",
    "src/eis_stabilizer.cpp": "姿态采样（行时间在 float 上连乘、曝光在 double 上算、"
                             "相位走整数除法、previous 为空时复制当前组）与时序前置"
                             "（含 3840×3840 的硬要求）→ "
                             "plugins/recipes/studio1211/eis_runtime，逐位对照；"
                             "Studio 视图矩阵的合成同样迁入，但旧的 studioView 是"
                             "文件私有的，只能经 stabilizer::matrices() 间接触及——"
                             "**逐位对照够不到它**，目前由性质断言约束（基变换对合、"
                             "不对易），这是写明的缺口。stabilizer 的状态机待迁",
    "src/oq101_main10_stitcher.cpp": "几何解析（选项 × 素材事实 → 十四个固定尺寸，"
                                    "以及那一串互相咬合的拒绝条件）→ "
                                    "plugins/recipes/studio1211/oq101_configuration，"
                                    "元数据由调用方先取出来，配方不认识 MP4。"
                                    "对照只比**接受/拒绝**（旧的 resolveInitialization "
                                    "是文件私有的，用公开 initialize() 当 oracle，"
                                    "它先解析配置后加载资源）；派生尺寸用咬合性质钉，"
                                    "底下的 seam 几何已有 38880 组逐位对照——这是"
                                    "写明的缺口。会话状态机与三条 processFrame 待迁，"
                                    "它们要落在应用层组合（Kit 的 Context/Session）",
    "src/gpu_stage_validation.cpp": "全局旋转的合法性判据与尺寸补全 → "
                                   "modules/Contracts/global_rotation，三个后端"
                                   "共用（此前 GlobalRotation3 有四份定义、行列式"
                                   "有三份实现，默认值还不一致）；网格、遮罩与逐列"
                                   "补偿的校验此前已作为 contracts 类型的成员迁出；"
                                   "Cylinder 的 EffectControl→textureScale 落在配方"
                                   "（算式逐字一致），标量范围检查落在两个 provider；"
                                   "PanoRect 的行区间检查落在 provider，写法不同但"
                                   "在 rowCount≠0 已先检查的前提下等价。整份已落位",
    "src/compensation_images.cpp": "传统补偿一帧的编排（构造时的 DSP 几何、"
                                  "extent 与曲线滤波系数；分析链的直方图采集 → "
                                  "归约 → 边界 → 灰度 → 块可信度 → 颜色统计 → "
                                  "求解）→ plugins/recipes/studio1211/"
                                  "compensation_pipeline。AI 那条带状态的 "
                                  "Analyzer 类未迁——它跨 GLES/Metal 与串行 worker，"
                                  "属于组合层",
    "src/math.cpp": "四元数的基本运算与 slerp、矩阵↔四元数、DJI 外参旋转"
                   "→ modules/Core + plugins/recipes/studio1211/quaternion_slerp；"
                   "DJI 版的向量旋转（先归一化、对角线写作 1-2yy-2zz）与 Core 的 "
                   "Quaternion::rotate() **不逐位相同**，已单列为 "
                   "rotateDjiCompatible 并在 ViewHold 与 EIS 两处换过去。"
                   "viewHoldCorrection 产品路径上没有调用方，不迁",
    "src/stitcher.cpp": "novelLinearShrinkMasterWeight → "
                       "plugins/recipes/studio1211/multiband_weights（另两条纵向"
                       "混合权重曲线此前已迁，这次补上穷举的直接对照）；"
                       "DJI 版四元数 slerp/归一化/求逆 → quaternion_slerp；"
                       "经纬 ViewHold 采样表与 8/16 位两条重采样入口 → view_hold；"
                       "全景 remap 表（含 DJI 外参旋转与鱼眼投影的坐标缩放）与"
                       "两条 warp 入口与 RGBA16 的线性融合 → panorama_remap"
                       "（multiband / AI-color 在 RGBA16 通路上明确拒绝，不退化）；"
                       "8 位的线性融合同样迁入，而 multiband / AI-color **不需要**"
                       "在这里重写——warp + multiband.hpp 里早已迁好的融合，其组合"
                       "与旧实现逐字节相同（第三次同类验证）；warp 之后的融合"
                       "（8/16 位五种线性模式）与它的标量增益 → warped_blend，"
                       "边界改由实际 alpha 扫描给出，与 remap 表的那条分开——"
                       "补偿与光流会在 warp 之后改写 alpha，两者此后不再一致，"
                       "multiband 再次由组合覆盖（第四次同类验证）；拼接编排"
                       "（simpleStitchSeams 的五步顺序、从鱼眼原图的全程入口、"
                       "按格式分叉的便捷入口与 RGBA16 那条）→ stitch，曝光增益场"
                       "的整条链 → exposure_field::computeExposureGainField——"
                       "两者都只有编排没有算法，对照钉的是**顺序**；产品配置解析"
                       "（两条 selector、设备类型、并行开关）与 seam 几何 → "
                       "studio_dispatch，38880 组几何穷举逐位相同；光流对齐的拼接"
                       "编排（seam 入口与从鱼眼原图的全程入口，含 seam 带的截取与"
                       "回填）→ flow_stitch，融合模式的路由 blendWarpedByMode 落在"
                       "stitch；AI 光流那一族（core/cap 的两级舍入、动态接缝的两次"
                       "坐标搬运、cap 的固定回填方向）→ ai_stitch；顶层的产品级"
                       "分派 → studio_stitch（1280 组配置逐一比较接受/拒绝，"
                       "走通的 508 组再逐字节对照；高精度那条链按接口注入，"
                       "它本身还没迁）；ViewHold 的构造（panoramaToImu 的乘法顺序"
                       "与 DJI 版归一化、矩阵→四元数的四条分支、扫描方向判定）→ "
                       "view_hold_builder + quaternion_slerp。旧实现的五个入口里"
                       "四个是转发壳，迁过来只留两对——容器解析留在调用方，"
                       "配方不认识 DNG 也不认识 MP4",
    "src/metal_p010.mm": "P010 ↔ RGBA16Float 的两个 compute kernel（MSL 逐字"
                        "搬运，BT.709 参数用 contracts/bt709.hpp 的同一份）→ "
                        "platforms/providers/metal/kernels/p010_convert；"
                        "provider 也因此补上了 compute dispatch（此前三个已迁 "
                        "kernel 都是 render pipeline）。会话外观、CVMetalTextureCache "
                        "的原生帧互操作、GPU decode 池与融合的 Global→P010 未迁"
                        "——它们都要经 VideoToolbox 的 CVPixelBuffer，属于原生帧"
                        "互操作那一片，是切片边界",
    "src/video_toolbox_codec.mm": "HEVC Main10 的**解码器与编码器**（都是 host "
                                 "P010 那一路）→ platforms/providers/apple-video；"
                                 "配置校验拆成不碰 VideoToolbox 的纯函数，任何平台"
                                 "都测；CF/CoreMedia 的支撑（所有权包装、时间换算、"
                                 "颜色标签、P010 属性）两边共用一份。"
                                 "capabilities 查询与编解码器的原生 CVPixelBuffer "
                                 "出入口未迁——后者要跟 Metal 的 P010 互操作一起迁，"
                                 "是切片边界不是遗漏",
    "src/pis_flow_ai_temporal_portable.cpp": "CPU 的 5x5 可分离滤波、边界接合"
                                             "与有状态时域滤波 → "
                                             "platforms/providers/host；GLES 路由"
                                             "待迁（属 P3）",
    "src/eis.cpp": "四元数运算、逐切片旋转表与方向锁定 → "
                   "plugins/recipes/studio1211；从相机元数据取样的两个便捷"
                   "重载留给组合层",
    "src/pano_rect.cpp": "遮罩解析、网格光栅化与三条渲染路径 → "
                        "plugins/recipes/studio1211；按版本从资源目录找遮罩的四个"
                        "便捷入口留给组合层",
    "src/eis_global_render.cpp": "矩阵合成 composeGlobalRotation → "
                                "plugins/recipes/studio1211；两个 CPU 渲染入口 → "
                                "platforms/providers/host；从研究 Runtime Host "
                                "矩阵桥接的 makeDjiOsmo360GlobalRotation 留给组合层",
    "src/gpu_compute.cpp": "后端发现（queryGpuComputeBackends 的探测部分）→ "
                          "platforms/providers/{gles,metal}/discovery.cpp，"
                          "并产出 modules/Platform 的 DeviceDescriptor；"
                          "会话外观与二十余个渲染入口的转发属于组合层，"
                          "整份搬过去等于重建那个单体",
    "src/metal_gpu.cpp": "运行期垫片、设备上下文、资源缓存、渲染通道与命令提交、"
                         "AIR 库注册，以及 globalRotation kernel → "
                         "platforms/providers/metal；PanoRect、CPST Cylinder 与"
                         "原生帧桥接（按像素格式参数化的有界池 + staging 搬运，"
                         "BGRA8Unorm 与 RGBA16Float 共用一份）已迁入。"
                         "融合的 CpstCylinder+GlobalRotation **不需要**第三条代码"
                         "路径：串接两个已迁 kernel 的输出与它逐位相同（见 "
                         "tests/test_migration_metal_fused.cpp），补上的只是 "
                         "transfer.hpp 里的读回入口。**剩下的只有会话外观本身**"
                         "——含池容量 {3,4} 的策略、缓存裁剪与传输计数，属于组合层。"
                         "（此前这条写的『补偿与统计各 stage、AI 重采样待迁』是错的："
                         "metal_gpu.cpp 里没有这些，AI 重采样在 pis_flow_ai_resample.mm）",
    "src/gpu_compute_gles.cpp": "运行期入口表、EGL 上下文、program 缓存、资源"
                                "缓存、host↔纹理搬运，以及 globalRotation 与 "
                                "P010→RGBA16Float 两个 kernel → "
                                "platforms/providers/gles；PanoRect 与 CPST Cylinder 两个网格 "
                                "operation、AI 重采样、DMA-BUF 导入（EGL 属性"
                                "构造、AFBC modifier、NV12/NV15 双平面偏移与有界"
                                "LRU 缓存）也已迁入（网格与逐列补偿的契约在 "
                                "modules/Contracts）；把基础着色器改写成外部纹理版本的 "
                                "externalSamplingSource 与裁剪/存储尺寸绑定也已迁入；"
                                "DMA-BUF 版 PanoRect **不需要**独立路径——"
                                "导入 + 外部采样改写 + 已迁 kernel 的组合与它逐字节"
                                "相同（见 tests/test_migration_gles_dmabuf_pano_rect.cpp）；"
                                "DMA-BUF 版 Cylinder、AI warp/overlap/prepare/blend 与 "
                                "ordinary 统计待迁",
}


def render(assets: list[Asset]) -> str:
    dji = [a for a in assets if a.dji_markers]
    untested = [a for a in assets
                if a.production and not a.tests and a.path.suffix != ".inc"]
    by_module: dict[str, list[Asset]] = {}
    for asset in assets:
        by_module.setdefault(asset.module, []).append(asset)

    lines = [
        "# 资产清单（P0）",
        "",
        "> 由 `tools/dev/asset_inventory.py` 生成，请勿手工编辑；",
        "> 改分类规则请改脚本的 `MODULE_RULES`。内容只依赖工作区文件，",
        "> 因此 `--check` 可以在 CI 里作为「清单已过期」的门。",
        "",
        "对应 [ROADMAP](../ROADMAP.md) P0 第 1 项：在移动任何代码之前，",
        "先记录每个文件的用途、生产引用、测试引用与迁移去向。",
        "",
        "## 汇总",
        "",
        "| 指标 | 数量 |",
        "| --- | --- |",
        f"| 受清点文件 | {len(assets)} |",
        f"| 合计行数 | {sum(a.loc for a in assets):,} |",
        f"| 进入产品库编译 | {sum(1 for a in assets if a.production)} |",
        f"| 有测试引用 | {sum(1 for a in assets if a.tests)} |",
        f"| **依赖 DJI 真实二进制** | **{len(dji)}** |",
        f"| 未分类 | {sum(1 for a in assets if a.module == 'unclassified')} |",
        "",
        "## DJI 二进制运行期依赖",
        "",
        "这些文件在运行期 `dlopen` DJI Studio 的真实编译产物，属于数值对照",
        "oracle，不是产品能力。P0 已把它们全部迁到 `research/harness/dji-hosts/`，",
        "默认不构建、不安装。下表若出现 `src/` 或 `include/` 下的路径即为回归。",
        "",
        "| 文件 | 行数 | 命中标记 | 测试引用 |",
        "| --- | ---: | --- | --- |",
    ]
    for asset in sorted(dji, key=lambda a: -a.loc):
        markers = ", ".join(f"`{m}`" for m in asset.dji_markers[:4])
        if len(asset.dji_markers) > 4:
            markers += f" 等 {len(asset.dji_markers)} 项"
        tests = ", ".join(asset.tests) or "—"
        lines.append(
            f"| `{asset.path}` | {asset.loc} | {markers} | {tests} |")

    lines += ["", "## 按目标模块", ""]
    for module in sorted(by_module):
        group = sorted(by_module[module], key=lambda a: -a.loc)
        phase = group[0].phase
        total = sum(a.loc for a in group)
        lines += [
            f"### {module}　`{phase}`　{len(group)} 文件 / {total:,} 行",
            "",
            "| 文件 | 行数 | 产品 | 测试引用 |",
            "| --- | ---: | :---: | --- |",
        ]
        for asset in group:
            mark = "✓" if asset.production else "—"
            tests = ", ".join(t.removeprefix("test_").removesuffix(".cpp")
                              .removesuffix(".mm") for t in asset.tests)
            lines.append(
                f"| `{asset.path.name}` | {asset.loc} | {mark} | "
                f"{tests or '—'} |")
        lines.append("")

    # 迁移燃尽：还有多少产品源码等待迁入新架构。
    production_sources = [
        a for a in assets
        if a.production and not str(a.path).startswith("research/")
        and (a.path.suffix in {".cpp", ".mm"}
             # header-only 的内部实现同样要迁移。
             or str(a.path).startswith("src/internal/"))
    ]
    migrated = [a for a in production_sources if str(a.path) in MIGRATED]
    partial = [a for a in production_sources
               if str(a.path) in PARTIALLY_MIGRATED]
    remaining = [a for a in production_sources if str(a.path) not in MIGRATED]
    remaining_lines = sum(a.loc for a in remaining)
    total_lines = sum(a.loc for a in production_sources)
    deferred = [a for a in remaining if str(a.path) in DEFERRED_BY_DECISION]
    deferred_lines = sum(a.loc for a in deferred)
    partial_remaining = [a for a in remaining
                         if str(a.path) in PARTIALLY_MIGRATED
                         and str(a.path) not in DEFERRED_BY_DECISION]
    partial_lines = sum(a.loc for a in partial_remaining)
    untouched_lines = remaining_lines - deferred_lines - partial_lines

    lines += [
        "## 迁移燃尽（P2–P4）",
        "",
        "每完成一项迁移，必须同时存在 `tests/` 下带 `migration` label 的逐位",
        "等价对照。没有对照的不算迁移完成——那只是新代码能编译。",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 产品源文件总数 | {len(production_sources)} |",
        f"| 已完整迁移 | {len(migrated)} |",
        f"| 部分迁移 | {len(partial)} |",
        f"| 待迁移 | {len(remaining)} |",
        f"| 产品源码总行数 | {total_lines:,} |",
        f"| 待迁移行数 | {remaining_lines:,} |",
        f"| 完成度（按行） | "
        f"{100.0 * (total_lines - remaining_lines) / total_lines:.1f}% |",
        "",
        "口径不变：**不退役旧实现就不算完**，上面按整份文件算。但那三万行里有相当",
        "一部分不是「还没干的活」，所以再分一层——否则读数字的人会把「已经决定保留」",
        "当成「落后」。",
        "",
        "| 剩余行数的去向 | 行数 | 说明 |",
        "| --- | ---: | --- |",
        f"| 按决定保留到 P5 | {deferred_lines:,} | 见下表，每条都指向 ROADMAP 里的决定 |",
        f"| 大文件的剩余部分 | {partial_lines:,} | 已迁走一部分，剩下的仍要迁 |",
        f"| 尚未开始 | {untouched_lines:,} | |",
        "",
        "### 按决定保留到 P5",
        "",
        "**行数是整份文件的大小，不是剩余部分的大小**——与上面的 headline 同一套",
        "保守口径。`metal_gpu.cpp` 的 4,499 行里绝大部分已经迁出，留下的只有会话",
        "外观；它仍按 4,499 计，因为旧实现一天不退役，那份文件就一天还在。这张表",
        "回答的是「这些文件为什么还在」，不是「还剩多少行要写」。",
        "",
        "| 文件 | 整份行数 | 决定 |",
        "| --- | ---: | --- |",
    ] + [
        f"| `{a.path}` | {a.loc} | {DEFERRED_BY_DECISION[str(a.path)]} |"
        for a in sorted(deferred, key=lambda x: -x.loc)
    ] + [
        "",
        "### 已迁移",
        "",
        "| 旧实现 | 新位置 |",
        "| --- | --- |",
    ]
    for asset in sorted(migrated, key=lambda a: str(a.path)):
        lines.append(f"| `{asset.path}` | {MIGRATED[str(asset.path)]} |")

    lines += [
        "",
        "### 部分迁移（仍计入待迁移）",
        "",
        "| 文件 | 已迁走的部分 |",
        "| --- | --- |",
    ]
    for asset in sorted(partial, key=lambda a: str(a.path)):
        lines.append(
            f"| `{asset.path}` | {PARTIALLY_MIGRATED[str(asset.path)]} |")

    lines += [
        "",
        "### 待迁移的前 20 大文件",
        "",
        "| 文件 | 行数 | 目标模块 | 阶段 |",
        "| --- | ---: | --- | --- |",
    ]
    for asset in sorted(remaining, key=lambda a: -a.loc)[:20]:
        lines.append(
            f"| `{asset.path.name}` | {asset.loc} | {asset.module} | "
            f"{asset.phase} |")
    lines.append("")

    lines += [
        "## 进入产品库但无测试引用",
        "",
        "迁移这些文件时没有回归网可依赖；P0 之后按需补齐契约测试。",
        "",
    ]
    for asset in sorted(untested, key=lambda a: -a.loc)[:30]:
        lines.append(f"- `{asset.path}` — {asset.loc} 行 → {asset.module}")
    if len(untested) > 30:
        lines.append(f"- …… 另有 {len(untested) - 30} 个文件")
    lines.append("")
    return "\n".join(lines)



# 浮点收缩的 pragma 是**源文件级别**的数值约束。
#
# 迁移时按命名空间切割源码很容易把它一起切掉——它就在 include 之后、
# namespace 之前。漏掉之后代码照常编译、结果差一个 ulp，只有逐位对照才会
# 发现。这一条已经在 seam.cpp 上真实发生过一次。
#
# 因此这里维护一张显式表：旧文件关闭了收缩的，列出它迁到了哪些新文件；
# 那些新文件必须同样带上 pragma。迁移这类文件时必须补这张表——漏补会让
# 检查报"未登记"，而不是默默放过。
FP_CONTRACT_PRAGMA = "fp contract(off)"

FP_CONTRACT_TARGETS: dict[str, list[str]] = {
    "src/compensation_alpha.cpp":
        ["plugins/recipes/studio1211/src/compensation_alpha.cpp"],
    "src/compensation_gains.cpp":
        ["plugins/recipes/studio1211/src/compensation_gains.cpp"],
    "src/compensation_histogram.cpp":
        ["plugins/recipes/studio1211/src/compensation_histogram.cpp"],
    "src/compensation_postprocess.cpp":
        ["plugins/recipes/studio1211/src/compensation_postprocess.cpp"],
    "src/edge_compensation.cpp":
        ["plugins/recipes/studio1211/src/edge_compensation.cpp"],
    "src/eis_rotation.cpp":
        ["plugins/recipes/studio1211/src/eis_rotation.cpp"],
    "src/pis_flow_ai_portable.cpp":
        ["platforms/providers/host/src/flow_resample.cpp"],
    "src/pis_flow_ai_threshold_portable.cpp":
        ["platforms/providers/host/src/flow_resample.cpp"],
    "src/seam.cpp": ["plugins/recipes/studio1211/src/seam.cpp",
                     "plugins/recipes/studio1211/src/dynamic_seam.cpp"],
    # 尚未迁移，登记在此以便迁移时不会漏掉。
    "src/compensation_images.cpp": [],
    "src/eis_stabilizer.cpp": [],
}


def carriesPragma(path: pathlib.Path) -> bool:
    return path.is_file() and FP_CONTRACT_PRAGMA in path.read_text(
        errors="ignore")


# 反过来的一面：**哪些新文件被允许带 `-ffp-contract=off` 的编译选项**。
#
# `FP_CONTRACT_TARGETS` 查的是"旧文件关了收缩、迁移目标却漏了 pragma"。它查不出
# 相反的错误——迁移目标**多**带了一个编译选项。那种错误同样会静默改变数值：
# `rgba16_warp.cpp` 就因为往 CMake 源码列表里插一行时连带插进了收缩列表（两处都
# 出现 seam_blend.cpp），导致 46/8976 个像素差 1。逐位对照抓到了它，但当时没有
# 任何自动检查会抓。
#
# 这张表记录每个 CMakeLists 里允许出现在 `-ffp-contract=off` 列表中的源文件。
# 多一个少一个都报错——两个方向都是错误。
FP_CONTRACT_COMPILE_OPTIONS: dict[str, set[str]] = {
    "platforms/providers/host/CMakeLists.txt": {
        "src/color_statistics.cpp",
        "src/compensation_correct.cpp",
        "src/compensation_prepare.cpp",
        "src/edge_light.cpp",
        "src/seam_blend.cpp",
    },
}


def checkFpContractCompileOptions(root: pathlib.Path) -> list[str]:
    problems: list[str] = []
    for relative, expected in FP_CONTRACT_COMPILE_OPTIONS.items():
        path = root / relative
        if not path.exists():
            problems.append(f"{relative} 不存在，无法核对浮点收缩的编译选项列表")
            continue
        text = path.read_text(encoding="utf-8")
        marker = "set_property(SOURCE"
        start = text.find(marker)
        if start < 0:
            actual: set[str] = set()
        else:
            end = text.find("-ffp-contract=off", start)
            if end < 0:
                actual = set()
            else:
                actual = {
                    line.strip()
                    for line in text[start + len(marker):end].splitlines()
                    if line.strip().endswith(".cpp")
                }
        for extra in sorted(actual - expected):
            problems.append(
                f"{relative} 把 {extra} 加进了 -ffp-contract=off 列表，"
                "但它不在允许的名单里")
        for missing in sorted(expected - actual):
            problems.append(
                f"{relative} 的 -ffp-contract=off 列表少了 {missing}")
    return problems


def checkFpContractPragmas(root: pathlib.Path) -> list[str]:
    problems: list[str] = []
    for source in sorted((root / "src").glob("*.cpp")):
        if not carriesPragma(source):
            continue
        key = f"src/{source.name}"
        if key not in FP_CONTRACT_TARGETS:
            problems.append(
                f"{key} 关闭了浮点收缩，但没有登记在 FP_CONTRACT_TARGETS 里")
            continue
        for target in FP_CONTRACT_TARGETS[key]:
            if not carriesPragma(root / target):
                problems.append(
                    f"{key} 关闭了浮点收缩，迁移目标 {target} 没有带上这条 pragma")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="fail if the generated file is out of date")
    arguments = parser.parse_args()

    problems = checkFpContractCompileOptions(ROOT) + checkFpContractPragmas(ROOT)
    for problem in problems:
        print(problem)

    target = ROOT / "docs" / "validation" / "asset-inventory.md"
    rendered = render(scan())
    if arguments.check:
        if problems:
            return 1
        current = target.read_text(encoding="utf-8") if target.exists() else ""
        if current != rendered:
            print(f"{target} is out of date; run tools/dev/asset_inventory.py")
            return 1
        print(f"{target} is up to date")
        return 0
    target.write_text(rendered, encoding="utf-8")
    print(f"wrote {target.relative_to(ROOT)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
