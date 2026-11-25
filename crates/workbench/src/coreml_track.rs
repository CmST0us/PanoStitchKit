// SPDX-License-Identifier: LicenseRef-Proprietary

//! CoreML 全类别（COCO 80 类）目标检测与 1728-D 空间分块神经 Re-ID 引擎。
//!
//! - 检测模型：`detector_yolo11n.mlmodelc`（`[1, 3, 640, 640] -> [1, 84, 8400]`，Apple Neural Engine FP16），
//!   覆盖人物、车辆、动物、运动装备、包袋、道具等全 80 类常见拍摄主体；
//! - 重识别模型：`reid_mobilenetv3.mlmodelc`（`[1, 3, 160, 160] -> [1, 1728]`，L2 归一化 Global + Top + Bottom
//!   空间分块特征），适用于任意类别主体，支持外观相似度校验、长时遮挡后全 360° 球面重捕获与防漂移。
//! - 非 Apple 平台或未部署模型目录时自动优雅降级，不阻塞纯外观球面跟踪路径。

use std::path::PathBuf;

use pano_provider_apple_coreml::{
    CoreMlComputeUnits, CoreMlDataType, CoreMlModel, CoreMlTensor, core_ml_available,
};

use crate::subject_track::{
    SphericalImageSource, ViewportCamera, build_tangent_basis, unproject_viewport_uv,
};

/// 检测模型输入分辨率（正方形 letterbox）。
pub const DET_INPUT_SIZE: usize = 640;
/// 检测模型网格候选总数（80×80 + 40×40 + 20×20）。
const DET_NUM_ANCHORS: usize = 8400;
/// 检测输出通道数（4 框坐标 + 80 类置信度）。
const DET_NUM_CHANNELS: usize = 84;
/// Re-ID 特征输入分辨率。
pub const REID_INPUT_SIZE: usize = 160;
/// Re-ID 归一化嵌入维度（Global 576 + Top 576 + Bottom 576）。
pub const REID_EMBED_DIM: usize = 1728;

/// COCO 80 类中文显示名称。
pub const COCO_LABELS_ZH: [&str; 80] = [
    "人物",
    "自行车",
    "汽车",
    "摩托车",
    "飞机",
    "公交车",
    "火车",
    "卡车",
    "船只",
    "交通灯",
    "消防栓",
    "停止标志",
    "停车表",
    "长椅",
    "鸟",
    "猫",
    "狗",
    "马",
    "羊",
    "牛",
    "大象",
    "熊",
    "斑马",
    "长颈鹿",
    "背包",
    "雨伞",
    "手提包",
    "领带",
    "行李箱",
    "飞盘",
    "双板滑雪",
    "单板滑雪",
    "运动球",
    "风筝",
    "棒球棒",
    "棒球手套",
    "滑板",
    "冲浪板",
    "网球拍",
    "瓶子",
    "红酒杯",
    "杯子",
    "叉子",
    "刀",
    "勺子",
    "碗",
    "香蕉",
    "苹果",
    "三明治",
    "橙子",
    "西兰花",
    "胡萝卜",
    "热狗",
    "披萨",
    "甜甜圈",
    "蛋糕",
    "椅子",
    "沙发",
    "盆栽",
    "床",
    "餐桌",
    "马桶",
    "电视",
    "笔记本",
    "鼠标",
    "遥控器",
    "键盘",
    "手机",
    "微波炉",
    "烤箱",
    "烤面包机",
    "水槽",
    "冰箱",
    "书本",
    "时钟",
    "花瓶",
    "剪刀",
    "泰迪熊",
    "吹风机",
    "牙刷",
];

/// 按 COCO 类别编号返回中文标签。
#[must_use]
pub fn coco_label_zh(class_id: u8) -> &'static str {
    COCO_LABELS_ZH
        .get(usize::from(class_id))
        .copied()
        .unwrap_or("自定义主体")
}

/// 粗粒度语义超类（供多角度/远距离跨子类兼容匹配，例如骑行者与单车、卡车与汽车）。
#[must_use]
pub fn coco_supercategory(class_id: u8) -> u8 {
    match class_id {
        0 => 0,       // 人物
        1..=8 => 1,   // 交通工具
        14..=23 => 2, // 动物
        24..=38 => 3, // 随身包袋与运动装备
        _ => 4,       // 其他物品
    }
}

/// 视口屏幕空间中的单条 AI 检测主体（归一化 `[0, 1]`）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DetectedObject {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub confidence: f32,
    pub class_id: u8,
}

/// 局部球面切平面视图中的单条检测候选（同时携带精确 3D 球面方向与视图内归一化裁剪坐标）。
#[derive(Debug, Clone, Copy)]
pub struct SphereDetection {
    pub dir: [f32; 3],
    pub ang_w_rad: f32,
    pub ang_h_rad: f32,
    pub class_id: u8,
    pub confidence: f32,
    /// 在当前 `640×640` 检测输入图上的归一化坐标 `[0, 1]`，可直接复用缓存提取 Re-ID 特征。
    pub crop_u0: f32,
    pub crop_v0: f32,
    pub crop_u1: f32,
    pub crop_v1: f32,
}

/// L2 归一化 1728 维神经 Re-ID 外观嵌入向量。
#[derive(Clone)]
pub struct ReIdEmbedding {
    pub data: Box<[f32; REID_EMBED_DIM]>,
}

impl ReIdEmbedding {
    /// 从模型原始输出构建并保证严格单位 L2 范数。
    #[must_use]
    pub fn from_slice(src: &[f32]) -> Option<Self> {
        if src.len() != REID_EMBED_DIM {
            return None;
        }
        let mut norm_sq = 0.0_f64;
        for &v in src {
            if !v.is_finite() {
                return None;
            }
            norm_sq += f64::from(v) * f64::from(v);
        }
        let norm = norm_sq.sqrt();
        if norm <= 1e-6 {
            return None;
        }
        let inv = (1.0 / norm) as f32;
        let mut data = Box::new([0.0_f32; REID_EMBED_DIM]);
        for (dst, &v) in data.iter_mut().zip(src.iter()) {
            *dst = v * inv;
        }
        Some(Self { data })
    }

    /// 两个单位向量的余弦相似度 `[-1.0, 1.0]`。
    #[must_use]
    pub fn cosine_sim(&self, other: &Self) -> f32 {
        let mut dot = 0.0_f32;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            dot += a * b;
        }
        dot.clamp(-1.0, 1.0)
    }
}

/// 多视角防漂移 Re-ID 特征库（永久锚点 + 多样化高置信度视角，上限 8 条）。
#[derive(Clone)]
pub struct ReIdGallery {
    anchor: ReIdEmbedding,
    views: Vec<ReIdEmbedding>,
}

impl ReIdGallery {
    #[must_use]
    pub fn new(anchor: ReIdEmbedding) -> Self {
        Self {
            anchor,
            views: Vec::with_capacity(8),
        }
    }

    /// 计算候选特征与锚点+多视角库的融合相似度（锚点占 55% 权重彻底防止长程漂移）。
    #[must_use]
    pub fn similarity(&self, cand: &ReIdEmbedding) -> f32 {
        let anchor_sim = self.anchor.cosine_sim(cand);
        if self.views.is_empty() {
            return anchor_sim;
        }
        let mut best_view = anchor_sim;
        for v in &self.views {
            best_view = best_view.max(v.cosine_sim(cand));
        }
        0.55 * anchor_sim + 0.45 * best_view
    }

    /// 仅当候选与永久锚点一致且提供了尚未收录的新角度时加入视角库。
    pub fn try_add_diverse(&mut self, cand: ReIdEmbedding) {
        if self.views.len() >= 7 {
            return;
        }
        let anchor_sim = self.anchor.cosine_sim(&cand);
        if anchor_sim < 0.56 {
            return;
        }
        let mut max_existing = anchor_sim;
        for v in &self.views {
            max_existing = max_existing.max(v.cosine_sim(&cand));
        }
        if max_existing < 0.88 {
            self.views.push(cand);
        }
    }
}

/// 在工作区、资源目录与可执行文件上层目录中自动定位 `resources/models/tracking` 目录。
#[must_use]
pub fn resolve_tracking_model_dir(resource_root: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("PANO_TRACKING_MODEL_DIR") {
        if !env_dir.trim().is_empty() {
            candidates.push(PathBuf::from(env_dir.trim()));
        }
    }
    if !resource_root.trim().is_empty() {
        let base = PathBuf::from(resource_root.trim());
        candidates.push(base.join("tracking"));
        candidates.push(base.join("models/tracking"));
        candidates.push(base.join("../models/tracking"));
        candidates.push(base.join("../../models/tracking"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("resources/models/tracking"));
        candidates.push(cwd.join("../resources/models/tracking"));
        candidates.push(cwd.join("../../resources/models/tracking"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            candidates.push(dir.join("resources/models/tracking"));
            candidates.push(dir.join("models/tracking"));
            cur = dir.parent();
        }
    }

    for cand in candidates {
        let det = cand.join("detector_yolo11n.mlmodelc");
        let reid = cand.join("reid_mobilenetv3.mlmodelc");
        if det.is_dir() && reid.is_dir() {
            if let Ok(abs) = std::fs::canonicalize(&cand) {
                return Some(abs);
            }
            if cand.is_absolute() {
                return Some(cand);
            }
        }
    }
    None
}

/// 检查当前设备与磁盘资源是否具备 CoreML 80 类检测 + Re-ID 加速能力。
#[must_use]
pub fn coreml_tracking_available(resource_root: &str) -> bool {
    core_ml_available() && resolve_tracking_model_dir(resource_root).is_some()
}

/// CoreML 检测 + Re-ID 推理会话（单线程串行持有，零稳态堆分配）。
pub struct CoreMlTrackingEngine {
    detector: CoreMlModel,
    reid: CoreMlModel,
    det_buf: Vec<f32>,
    reid_buf: Vec<f32>,
}

impl CoreMlTrackingEngine {
    /// 加载 `detector_yolo11n.mlmodelc` 与 `reid_mobilenetv3.mlmodelc` 到 Apple Neural Engine / GPU。
    #[must_use]
    pub fn load(resource_root: &str) -> Option<Self> {
        if !core_ml_available() {
            return None;
        }
        let dir = resolve_tracking_model_dir(resource_root)?;
        let det_dir = dir.join("detector_yolo11n.mlmodelc");
        let reid_dir = dir.join("reid_mobilenetv3.mlmodelc");

        let detector = CoreMlModel::open_compiled_dir(
            &det_dir,
            &[CoreMlTensor {
                name: "images".to_string(),
                shape: vec![1, 3, DET_INPUT_SIZE, DET_INPUT_SIZE],
                data_type: CoreMlDataType::Float32,
                trusted_finite: true,
            }],
            &[CoreMlTensor {
                name: "output".to_string(),
                shape: vec![1, DET_NUM_CHANNELS, DET_NUM_ANCHORS],
                data_type: CoreMlDataType::Float32,
                trusted_finite: false,
            }],
            CoreMlComputeUnits::All,
        )
        .ok()?;

        let reid = CoreMlModel::open_compiled_dir(
            &reid_dir,
            &[CoreMlTensor {
                name: "image".to_string(),
                shape: vec![1, 3, REID_INPUT_SIZE, REID_INPUT_SIZE],
                data_type: CoreMlDataType::Float32,
                trusted_finite: true,
            }],
            &[CoreMlTensor {
                name: "embedding".to_string(),
                shape: vec![1, REID_EMBED_DIM],
                data_type: CoreMlDataType::Float32,
                trusted_finite: false,
            }],
            CoreMlComputeUnits::All,
        )
        .ok()?;

        Some(Self {
            detector,
            reid,
            det_buf: vec![0.45_f32; 3 * DET_INPUT_SIZE * DET_INPUT_SIZE],
            reid_buf: vec![0.0_f32; 3 * REID_INPUT_SIZE * REID_INPUT_SIZE],
        })
    }

    /// 解析 YOLO11n `[1, 84, 8400]` 原始张量并执行按类别 NMS，输出 `640×640` 空间中的 `(x0, y0, x1, y1, score, class_id)`。
    fn decode_yolo_output(
        raw: &[f32],
        conf_thresh: f32,
        iou_thresh: f32,
        max_dets: usize,
    ) -> Vec<(f32, f32, f32, f32, f32, u8)> {
        if raw.len() < DET_NUM_CHANNELS * DET_NUM_ANCHORS {
            return Vec::new();
        }
        let mut cands: Vec<(f32, f32, f32, f32, f32, u8)> = Vec::new();
        for a in 0..DET_NUM_ANCHORS {
            let mut best_score = conf_thresh;
            let mut best_cls = 255u8;
            for c in 0..80usize {
                let sc = raw[(4 + c) * DET_NUM_ANCHORS + a];
                if sc > best_score {
                    best_score = sc;
                    best_cls = c as u8;
                }
            }
            if best_cls == 255 {
                continue;
            }
            let cx = raw[a];
            let cy = raw[DET_NUM_ANCHORS + a];
            let bw = raw[2 * DET_NUM_ANCHORS + a];
            let bh = raw[3 * DET_NUM_ANCHORS + a];
            if bw < 6.0 || bh < 6.0 {
                continue;
            }
            let x0 = (cx - bw * 0.5).clamp(0.0, DET_INPUT_SIZE as f32);
            let y0 = (cy - bh * 0.5).clamp(0.0, DET_INPUT_SIZE as f32);
            let x1 = (cx + bw * 0.5).clamp(0.0, DET_INPUT_SIZE as f32);
            let y1 = (cy + bh * 0.5).clamp(0.0, DET_INPUT_SIZE as f32);
            if x1 > x0 + 4.0 && y1 > y0 + 4.0 {
                cands.push((x0, y0, x1, y1, best_score, best_cls));
            }
        }

        cands.sort_by(|a, b| b.4.total_cmp(&a.4));
        let mut kept: Vec<(f32, f32, f32, f32, f32, u8)> = Vec::with_capacity(max_dets);
        for cand in cands {
            let suppressed = kept.iter().any(|k| {
                // 同类严格抑制；不同类仅高度重叠（>0.82）时抑制重复框
                let thresh = if k.5 == cand.5 { iou_thresh } else { 0.82 };
                box_iou((k.0, k.1, k.2, k.3), (cand.0, cand.1, cand.2, cand.3)) > thresh
            });
            if !suppressed {
                kept.push(cand);
                if kept.len() >= max_dets {
                    break;
                }
            }
        }
        kept
    }

    /// 在当前预览 `2560×1280` 等距帧与视口相机下，即时检测画面内全部 80 类 COCO 主体（`< 5ms`）。
    pub fn detect_in_viewport_erp(
        &mut self,
        erp_rgba: &[u8],
        erp_w: u32,
        erp_h: u32,
        cam: ViewportCamera,
        conf_thresh: f32,
    ) -> Vec<DetectedObject> {
        let ew = erp_w as usize;
        let eh = erp_h as usize;
        if ew < 4 || eh < 4 || erp_rgba.len() < ew * eh * 4 {
            return Vec::new();
        }

        // 计算保比例 letterbox 矩形（避免 16:9 / 9:16 拉伸降低检测精度）
        let asp = cam.aspect.clamp(0.35, 2.5);
        let (active_w, active_h) = if asp >= 1.0 {
            (
                DET_INPUT_SIZE,
                ((DET_INPUT_SIZE as f32 / asp).round() as usize).clamp(64, DET_INPUT_SIZE),
            )
        } else {
            (
                ((DET_INPUT_SIZE as f32 * asp).round() as usize).clamp(64, DET_INPUT_SIZE),
                DET_INPUT_SIZE,
            )
        };
        let pad_x = (DET_INPUT_SIZE - active_w) / 2;
        let pad_y = (DET_INPUT_SIZE - active_h) / 2;

        self.det_buf.fill(0.45);
        let plane = DET_INPUT_SIZE * DET_INPUT_SIZE;
        let inv_255 = 1.0_f32 / 255.0;
        let tau = std::f32::consts::TAU;
        let pi = std::f32::consts::PI;

        for ay in 0..active_h {
            let v_vp = (ay as f32 + 0.5) / active_h as f32;
            let dst_y = pad_y + ay;
            let row_off = dst_y * DET_INPUT_SIZE;
            for ax in 0..active_w {
                let u_vp = (ax as f32 + 0.5) / active_w as f32;
                let dir = unproject_viewport_uv(u_vp, v_vp, cam);
                let lon = dir[0].atan2(dir[2]);
                let lat = (-dir[1]).clamp(-1.0, 1.0).asin();
                let u_erp = (lon / tau + 0.5).rem_euclid(1.0);
                let v_erp = (0.5 - lat / pi).clamp(0.0005, 0.9995);

                let sx = ((u_erp * ew as f32) as usize).min(ew - 1);
                let sy = ((v_erp * eh as f32) as usize).min(eh - 1);
                let p_off = (sy * ew + sx) * 4;
                let d_idx = row_off + pad_x + ax;
                self.det_buf[d_idx] = f32::from(erp_rgba[p_off]) * inv_255;
                self.det_buf[plane + d_idx] = f32::from(erp_rgba[p_off + 1]) * inv_255;
                self.det_buf[2 * plane + d_idx] = f32::from(erp_rgba[p_off + 2]) * inv_255;
            }
        }

        let Ok(outputs) = self.detector.predict(&[&self.det_buf], None) else {
            return Vec::new();
        };
        let Some(raw) = outputs.first() else {
            return Vec::new();
        };

        let raw_dets = Self::decode_yolo_output(raw, conf_thresh, 0.45, 24);
        let mut out = Vec::with_capacity(raw_dets.len());
        let px_f = pad_x as f32;
        let py_f = pad_y as f32;
        let aw_f = active_w as f32;
        let ah_f = active_h as f32;

        for (x0, y0, x1, y1, score, cls) in raw_dets {
            let ux0 = ((x0 - px_f) / aw_f).clamp(0.0, 1.0);
            let uy0 = ((y0 - py_f) / ah_f).clamp(0.0, 1.0);
            let ux1 = ((x1 - px_f) / aw_f).clamp(0.0, 1.0);
            let uy1 = ((y1 - py_f) / ah_f).clamp(0.0, 1.0);
            let bw = ux1 - ux0;
            let bh = uy1 - uy0;
            if bw >= 0.02 && bh >= 0.02 {
                out.push(DetectedObject {
                    x: ux0,
                    y: uy0,
                    width: bw,
                    height: bh,
                    confidence: score,
                    class_id: cls,
                });
            }
        }
        out
    }

    /// 在 360° 球面任意朝向 `view_center` 提取 `640×640` 直线切平面视图并执行全 80 类检测。
    ///
    /// 检测后的 `640×640` 像素保留在 `self.det_buf` 中，随后对候选框调用
    /// [`Self::extract_reid_from_last_det_crop`] 可零重采样提取 1728-D Re-ID 特征。
    pub fn detect_on_sphere_view<S: SphericalImageSource>(
        &mut self,
        src: &S,
        view_center: [f32; 3],
        view_fov_deg: f32,
        conf_thresh: f32,
    ) -> Vec<SphereDetection> {
        let (e1, e2) = build_tangent_basis(view_center);
        let half_tan = (view_fov_deg.clamp(40.0, 128.0).to_radians() * 0.5).tan();
        let plane = DET_INPUT_SIZE * DET_INPUT_SIZE;
        let inv_n = 1.0_f32 / DET_INPUT_SIZE as f32;
        let inv_255 = 1.0_f32 / 255.0;

        for y in 0..DET_INPUT_SIZE {
            let ny = ((y as f32 + 0.5) * inv_n * 2.0 - 1.0) * half_tan;
            let row = y * DET_INPUT_SIZE;
            for x in 0..DET_INPUT_SIZE {
                let nx = ((x as f32 + 0.5) * inv_n * 2.0 - 1.0) * half_tan;
                let rx = view_center[0] + nx * e1[0] + ny * e2[0];
                let ry = view_center[1] + nx * e1[1] + ny * e2[1];
                let rz = view_center[2] + nx * e1[2] + ny * e2[2];
                let inv_l = (rx * rx + ry * ry + rz * rz).max(1e-12).sqrt().recip();
                let rgb = src.sample_rgb([rx * inv_l, ry * inv_l, rz * inv_l]);
                let idx = row + x;
                self.det_buf[idx] = (rgb[0] * inv_255).clamp(0.0, 1.0);
                self.det_buf[plane + idx] = (rgb[1] * inv_255).clamp(0.0, 1.0);
                self.det_buf[2 * plane + idx] = (rgb[2] * inv_255).clamp(0.0, 1.0);
            }
        }

        let Ok(outputs) = self.detector.predict(&[&self.det_buf], None) else {
            return Vec::new();
        };
        let Some(raw) = outputs.first() else {
            return Vec::new();
        };

        let raw_dets = Self::decode_yolo_output(raw, conf_thresh, 0.45, 20);
        let project_pt = |u: f32, v: f32| -> [f32; 3] {
            let nx = (u * 2.0 - 1.0) * half_tan;
            let ny = (v * 2.0 - 1.0) * half_tan;
            let rx = view_center[0] + nx * e1[0] + ny * e2[0];
            let ry = view_center[1] + nx * e1[1] + ny * e2[1];
            let rz = view_center[2] + nx * e1[2] + ny * e2[2];
            let inv_l = (rx * rx + ry * ry + rz * rz).max(1e-12).sqrt().recip();
            [rx * inv_l, ry * inv_l, rz * inv_l]
        };

        let mut out = Vec::with_capacity(raw_dets.len());
        let inv_sz = 1.0_f32 / DET_INPUT_SIZE as f32;
        for (x0, y0, x1, y1, score, cls) in raw_dets {
            let u0 = (x0 * inv_sz).clamp(0.0, 1.0);
            let v0 = (y0 * inv_sz).clamp(0.0, 1.0);
            let u1 = (x1 * inv_sz).clamp(0.0, 1.0);
            let v1 = (y1 * inv_sz).clamp(0.0, 1.0);
            let cu = 0.5 * (u0 + u1);
            let cv = 0.5 * (v0 + v1);
            let center = project_pt(cu, cv);
            let left = project_pt(u0, cv);
            let right = project_pt(u1, cv);
            let top = project_pt(cu, v0);
            let bot = project_pt(cu, v1);
            let dot = |a: [f32; 3], b: [f32; 3]| {
                (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0)
            };
            let ang_w = (dot(left, center).acos() + dot(right, center).acos()).clamp(0.05, 1.45);
            let ang_h = (dot(top, center).acos() + dot(bot, center).acos()).clamp(0.05, 1.45);

            out.push(SphereDetection {
                dir: center,
                ang_w_rad: ang_w,
                ang_h_rad: ang_h,
                class_id: cls,
                confidence: score,
                crop_u0: u0,
                crop_v0: v0,
                crop_u1: u1,
                crop_v1: v1,
            });
        }
        out
    }

    /// 直接从刚执行完检测的 `self.det_buf`（`640×640` NCHW）中双线性裁剪 `160×160` 并提取 1728-D Re-ID 嵌入。
    pub fn extract_reid_from_last_det_crop(
        &mut self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
    ) -> Option<ReIdEmbedding> {
        let su0 = (u0.min(u1) * DET_INPUT_SIZE as f32).clamp(0.0, (DET_INPUT_SIZE - 1) as f32);
        let su1 = (u0.max(u1) * DET_INPUT_SIZE as f32).clamp(su0 + 1.0, DET_INPUT_SIZE as f32);
        let sv0 = (v0.min(v1) * DET_INPUT_SIZE as f32).clamp(0.0, (DET_INPUT_SIZE - 1) as f32);
        let sv1 = (v0.max(v1) * DET_INPUT_SIZE as f32).clamp(sv0 + 1.0, DET_INPUT_SIZE as f32);

        let src_plane = DET_INPUT_SIZE * DET_INPUT_SIZE;
        let dst_plane = REID_INPUT_SIZE * REID_INPUT_SIZE;
        let inv_r = 1.0_f32 / REID_INPUT_SIZE as f32;
        let span_x = su1 - su0;
        let span_y = sv1 - sv0;

        for dy in 0..REID_INPUT_SIZE {
            let fy = (sv0 + (dy as f32 + 0.5) * inv_r * span_y - 0.5)
                .clamp(0.0, (DET_INPUT_SIZE - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(DET_INPUT_SIZE - 1);
            let ty = fy - y0 as f32;
            let r0 = y0 * DET_INPUT_SIZE;
            let r1 = y1 * DET_INPUT_SIZE;
            let d_row = dy * REID_INPUT_SIZE;

            for dx in 0..REID_INPUT_SIZE {
                let fx = (su0 + (dx as f32 + 0.5) * inv_r * span_x - 0.5)
                    .clamp(0.0, (DET_INPUT_SIZE - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(DET_INPUT_SIZE - 1);
                let tx = fx - x0 as f32;
                let w00 = (1.0 - tx) * (1.0 - ty);
                let w10 = tx * (1.0 - ty);
                let w01 = (1.0 - tx) * ty;
                let w11 = tx * ty;

                for c in 0..3usize {
                    let base = c * src_plane;
                    let val = self.det_buf[base + r0 + x0] * w00
                        + self.det_buf[base + r0 + x1] * w10
                        + self.det_buf[base + r1 + x0] * w01
                        + self.det_buf[base + r1 + x1] * w11;
                    self.reid_buf[c * dst_plane + d_row + dx] = val;
                }
            }
        }

        let outputs = self.reid.predict(&[&self.reid_buf], None).ok()?;
        let emb = outputs.first()?;
        ReIdEmbedding::from_slice(emb)
    }

    /// 直接在 360° 球面上按目标中心与角宽高采样 `160×160` 紧致切平面图并提取 1728-D Re-ID 嵌入。
    pub fn extract_reid_from_sphere<S: SphericalImageSource>(
        &mut self,
        src: &S,
        center: [f32; 3],
        ang_w_rad: f32,
        ang_h_rad: f32,
    ) -> Option<ReIdEmbedding> {
        let (e1, e2) = build_tangent_basis(center);
        let half_tan_x = (ang_w_rad * 0.54).clamp(0.03, 1.25).tan();
        let half_tan_y = (ang_h_rad * 0.54).clamp(0.03, 1.25).tan();
        let dst_plane = REID_INPUT_SIZE * REID_INPUT_SIZE;
        let inv_n = 1.0_f32 / REID_INPUT_SIZE as f32;
        let inv_255 = 1.0_f32 / 255.0;

        for y in 0..REID_INPUT_SIZE {
            let ny = ((y as f32 + 0.5) * inv_n * 2.0 - 1.0) * half_tan_y;
            let row = y * REID_INPUT_SIZE;
            for x in 0..REID_INPUT_SIZE {
                let nx = ((x as f32 + 0.5) * inv_n * 2.0 - 1.0) * half_tan_x;
                let rx = center[0] + nx * e1[0] + ny * e2[0];
                let ry = center[1] + nx * e1[1] + ny * e2[1];
                let rz = center[2] + nx * e1[2] + ny * e2[2];
                let inv_l = (rx * rx + ry * ry + rz * rz).max(1e-12).sqrt().recip();
                let rgb = src.sample_rgb([rx * inv_l, ry * inv_l, rz * inv_l]);
                let idx = row + x;
                self.reid_buf[idx] = (rgb[0] * inv_255).clamp(0.0, 1.0);
                self.reid_buf[dst_plane + idx] = (rgb[1] * inv_255).clamp(0.0, 1.0);
                self.reid_buf[2 * dst_plane + idx] = (rgb[2] * inv_255).clamp(0.0, 1.0);
            }
        }

        let outputs = self.reid.predict(&[&self.reid_buf], None).ok()?;
        let emb = outputs.first()?;
        ReIdEmbedding::from_slice(emb)
    }

    /// 在给定方向或全 360° 球面（4 个重叠 `110°` 水平视窗）中用「全类别检测 + 1728-D Re-ID」匹配最佳目标。
    #[allow(clippy::too_many_arguments)]
    pub fn match_target_on_sphere<S: SphericalImageSource>(
        &mut self,
        src: &S,
        pred_center: [f32; 3],
        pred_ang_w: f32,
        pred_ang_h: f32,
        target_class: Option<u8>,
        gallery: &ReIdGallery,
        full_360_search: bool,
    ) -> Option<(SphereDetection, ReIdEmbedding, f32)> {
        let mut views: Vec<([f32; 3], f32)> = Vec::with_capacity(5);
        if full_360_search {
            // 覆盖完整 360° 水平环带（4 个 112° 重叠切平面视窗），可在主体绕到相机背后后重新捕获！
            let pitch_rad = (-pred_center[1]).clamp(-0.85, 0.85).asin();
            let (sp, cp) = pitch_rad.sin_cos();
            let base_yaw = pred_center[0].atan2(pred_center[2]);
            for k in 0..4usize {
                let yaw = base_yaw + (k as f32) * (std::f32::consts::FRAC_PI_2);
                let (sy, cy) = yaw.sin_cos();
                views.push(([sy * cp, -sp, cy * cp], 112.0));
            }
        } else {
            let fov = (pred_ang_w.max(pred_ang_h).to_degrees() * 3.8).clamp(84.0, 114.0);
            views.push((pred_center, fov));
        }

        let mut best: Option<(SphereDetection, ReIdEmbedding, f32)> = None;
        let pred_sz = pred_ang_w.hypot(pred_ang_h).max(0.06);

        for (vc, vfov) in views {
            let dets = self.detect_on_sphere_view(src, vc, vfov, 0.24);
            for det in dets {
                // 若已知主体语义类别，则按类别一致性打分（同类满分，同超类轻微惩罚，异超类严格门槛）
                let class_bonus = match target_class {
                    Some(tc) if det.class_id == tc => 0.08_f32,
                    Some(tc) if coco_supercategory(det.class_id) == coco_supercategory(tc) => 0.0,
                    Some(_) => -0.22,
                    None => 0.0,
                };
                if target_class.is_some() && class_bonus < -0.15 && !full_360_search {
                    continue;
                }

                let ang_dist = (det.dir[0] * pred_center[0]
                    + det.dir[1] * pred_center[1]
                    + det.dir[2] * pred_center[2])
                    .clamp(-1.0, 1.0)
                    .acos();
                if !full_360_search && ang_dist > 0.72 {
                    continue;
                }

                let Some(emb) = self.extract_reid_from_last_det_crop(
                    det.crop_u0,
                    det.crop_v0,
                    det.crop_u1,
                    det.crop_v1,
                ) else {
                    continue;
                };
                let reid_sim = gallery.similarity(&emb);
                let min_reid = if full_360_search { 0.56 } else { 0.46 };
                if reid_sim < min_reid {
                    continue;
                }

                let det_sz = det.ang_w_rad.hypot(det.ang_h_rad).max(0.06);
                let sz_ratio = (det_sz / pred_sz).min(pred_sz / det_sz);
                let spatial_score = if full_360_search {
                    (-ang_dist * 0.35).exp()
                } else {
                    (-ang_dist * 2.2).exp()
                };
                let total_score = if full_360_search {
                    0.78 * reid_sim + 0.12 * sz_ratio + 0.10 * spatial_score + class_bonus
                } else {
                    0.60 * reid_sim + 0.25 * spatial_score + 0.15 * sz_ratio + class_bonus
                };

                if best.as_ref().is_none_or(|b| total_score > b.2) {
                    best = Some((det, emb, total_score));
                }
            }
        }
        best
    }
}

#[inline]
fn box_iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ix0 = a.0.max(b.0);
    let iy0 = a.1.max(b.1);
    let ix1 = a.2.min(b.2);
    let iy1 = a.3.min(b.3);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.2 - a.0).max(0.0) * (a.3 - a.1).max(0.0);
    let area_b = (b.2 - b.0).max(0.0) * (b.3 - b.1).max(0.0);
    let denom = area_a + area_b - inter;
    if denom > 1e-6 { inter / denom } else { 0.0 }
}

/// 在用户手动拉框时检查与检测框的 IoU，自动继承匹配目标的语义类别（IoU >= 0.42）。
#[must_use]
pub fn infer_class_for_user_box(
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    dets: &[DetectedObject],
) -> Option<u8> {
    let bx = (u0.min(u1), v0.min(v1), u0.max(u1), v0.max(v1));
    let mut best_iou = 0.42_f32;
    let mut best_cls = None;
    for d in dets {
        let iou = box_iou(bx, (d.x, d.y, d.x + d.width, d.y + d.height));
        if iou > best_iou {
            best_iou = iou;
            best_cls = Some(d.class_id);
        }
    }
    best_cls
}

/// 仅对工作区中已部署的 CoreML 模型执行端到端推理与性能自检。
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn reid_gallery_distinguishes_same_vs_different_embeddings() {
        let mut a = vec![0.0_f32; REID_EMBED_DIM];
        let mut a_sim = vec![0.0_f32; REID_EMBED_DIM];
        let mut b = vec![0.0_f32; REID_EMBED_DIM];
        for i in 0..REID_EMBED_DIM {
            a[i] = if i % 2 == 0 { 1.0 } else { 0.1 };
            a_sim[i] = if i % 2 == 0 { 0.95 } else { 0.15 };
            b[i] = if i % 2 == 0 { -0.5 } else { 1.0 };
        }
        let ea = ReIdEmbedding::from_slice(&a).expect("emb a");
        let eas = ReIdEmbedding::from_slice(&a_sim).expect("emb a_sim");
        let eb = ReIdEmbedding::from_slice(&b).expect("emb b");
        let mut gal = ReIdGallery::new(ea);
        assert!(gal.similarity(&eas) > 0.95);
        assert!(gal.similarity(&eb) < 0.25);
        gal.try_add_diverse(eas);
        assert!(gal.similarity(&eb) < 0.25);
    }

    #[test]
    fn coreml_detector_and_reid_load_and_run_on_apple_silicon() {
        if !coreml_tracking_available("") {
            return;
        }
        let mut engine = CoreMlTrackingEngine::load("").expect("load CoreML tracking models");
        // 构造合成 256×128 ERP 测一次检测 + 一次 Re-ID 推理延迟与数值有效性
        let erp = vec![128u8; 256 * 128 * 4];
        let t0 = Instant::now();
        let _dets = engine.detect_in_viewport_erp(&erp, 256, 128, ViewportCamera::default(), 0.25);
        let det_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let emb1 = engine
            .extract_reid_from_last_det_crop(0.2, 0.2, 0.6, 0.8)
            .expect("reid emb 1");
        let reid_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let emb2 = engine
            .extract_reid_from_last_det_crop(0.2, 0.2, 0.6, 0.8)
            .expect("reid emb 2");
        assert!(
            (emb1.cosine_sim(&emb2) - 1.0).abs() < 1e-4,
            "identical crop must yield cosine_sim == 1.0"
        );
        eprintln!("[coreml_track] detector={det_ms:.2}ms, reid={reid_ms:.2}ms (first call warmup)");
    }

    #[test]
    #[ignore = "requires local 8K30 OSV clip via PANO_BENCH_OSV"]
    fn real_osv_coreml_80class_detection_and_reid_benchmark() {
        let Ok(osv_path) = std::env::var("PANO_BENCH_OSV") else {
            return;
        };
        let path = std::path::Path::new(&osv_path);
        if !path.exists() || !coreml_tracking_available("") {
            return;
        }
        let metadata = pano_camera_dji::read_video_metadata(path).expect("read metadata");
        let swap_eyes = pano_assembly::studio1211_eye_roles_swapped(&metadata.product_schema);
        let pair0 = crate::extractor::VideoFrameExtractor::extract_sample_frame_with_swap(
            path, 0, swap_eyes,
        )
        .expect("extract frame 0")
        .expect("frame 0 present");
        let pair30 = crate::extractor::VideoFrameExtractor::extract_sample_frame_with_swap(
            path, 30, swap_eyes,
        )
        .expect("extract frame 30")
        .expect("frame 30 present");

        let mut pe = crate::preview::PreviewEngine::new(2560, 1280);
        let mut rgba0 = Vec::new();
        pe.set_decoded_frame(Some(pair0));
        let (w0, h0) = pe.render_preview_rgba_into(
            Some(&metadata),
            0.0,
            crate::preview::PreviewMode::Equirectangular,
            0,
            crate::preview::PreviewRenderOptions::default(),
            &mut rgba0,
        );
        let mut rgba30 = Vec::new();
        pe.set_decoded_frame(Some(pair30));
        let (w30, h30) = pe.render_preview_rgba_into(
            Some(&metadata),
            1.0,
            crate::preview::PreviewMode::Equirectangular,
            30,
            crate::preview::PreviewRenderOptions::default(),
            &mut rgba30,
        );

        let mut engine = CoreMlTrackingEngine::load("").expect("load CoreML tracking models");
        // 预热一次
        let _ = engine.detect_in_viewport_erp(&rgba0, w0, h0, ViewportCamera::default(), 0.25);

        let mut total_dets = 0usize;
        let mut best_view: Option<(f32, DetectedObject, ReIdEmbedding)> = None;
        let mut det_ms_sum = 0.0_f64;
        let mut reid_ms_sum = 0.0_f64;
        let mut reid_calls = 0usize;

        for &yaw in &[0.0_f32, 90.0, 180.0, -90.0] {
            let cam = ViewportCamera {
                yaw_deg: yaw,
                pitch_deg: 0.0,
                roll_deg: 0.0,
                fov_deg: 86.0,
                aspect: 16.0 / 9.0,
                render_mode: 0,
                ..ViewportCamera::default()
            };
            let t0 = Instant::now();
            let dets = engine.detect_in_viewport_erp(&rgba0, w0, h0, cam, 0.28);
            det_ms_sum += t0.elapsed().as_secs_f64() * 1000.0;
            for d in &dets {
                eprintln!(
                    "[coreml_osv] yaw={yaw:+.0}° det: {}({}) conf={:.2} box=({:.2},{:.2} {:.2}×{:.2})",
                    coco_label_zh(d.class_id),
                    d.class_id,
                    d.confidence,
                    d.x,
                    d.y,
                    d.width,
                    d.height
                );
            }
            if let Some(&top) = dets.first() {
                let tr = Instant::now();
                // 从 16:9 letterbox 的 640×640 det_buf 中直接裁剪
                let asp = cam.aspect;
                let active_h = (DET_INPUT_SIZE as f32 / asp).round();
                let pad_y = (DET_INPUT_SIZE as f32 - active_h) * 0.5;
                let cv0 = (pad_y + top.y * active_h) / DET_INPUT_SIZE as f32;
                let cv1 = (pad_y + (top.y + top.height) * active_h) / DET_INPUT_SIZE as f32;
                if let Some(emb) =
                    engine.extract_reid_from_last_det_crop(top.x, cv0, top.x + top.width, cv1)
                {
                    reid_ms_sum += tr.elapsed().as_secs_f64() * 1000.0;
                    reid_calls += 1;
                    if best_view
                        .as_ref()
                        .is_none_or(|b| top.confidence > b.1.confidence)
                    {
                        best_view = Some((yaw, top, emb));
                    }
                }
            }
            total_dets += dets.len();
        }
        eprintln!(
            "[coreml_osv] 4-view steady-state avg: detector={:.2}ms, reid={:.2}ms, total_dets={total_dets}",
            det_ms_sum / 4.0,
            if reid_calls > 0 {
                reid_ms_sum / reid_calls as f64
            } else {
                0.0
            }
        );
        assert!(
            total_dets > 0,
            "expected real 8K30 OSV footage to produce >=1 COCO detection"
        );

        if let Some((yaw, top0, emb0)) = best_view {
            let cam = ViewportCamera {
                yaw_deg: yaw,
                pitch_deg: 0.0,
                roll_deg: 0.0,
                fov_deg: 86.0,
                aspect: 16.0 / 9.0,
                render_mode: 0,
                ..ViewportCamera::default()
            };
            let dets30 = engine.detect_in_viewport_erp(&rgba30, w30, h30, cam, 0.25);
            let active_h = (DET_INPUT_SIZE as f32 / cam.aspect).round();
            let pad_y = (DET_INPUT_SIZE as f32 - active_h) * 0.5;
            let gal = ReIdGallery::new(emb0);
            let mut max_sim = -1.0_f32;
            for d in &dets30 {
                if d.class_id != top0.class_id {
                    continue;
                }
                let cv0 = (pad_y + d.y * active_h) / DET_INPUT_SIZE as f32;
                let cv1 = (pad_y + (d.y + d.height) * active_h) / DET_INPUT_SIZE as f32;
                if let Some(e) =
                    engine.extract_reid_from_last_det_crop(d.x, cv0, d.x + d.width, cv1)
                {
                    max_sim = max_sim.max(gal.similarity(&e));
                }
            }
            eprintln!(
                "[coreml_osv] cross-frame (+1s) Re-ID match for {} @ yaw={yaw:+.0}°: best_sim={max_sim:.3}",
                coco_label_zh(top0.class_id)
            );
            assert!(
                max_sim > 0.55,
                "expected same subject +1s later to match Re-ID > 0.55, got {max_sim:.3}"
            );
        }
    }
}
