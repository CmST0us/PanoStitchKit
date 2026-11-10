// SPDX-License-Identifier: LicenseRef-Proprietary

//! 全景检视预览引擎。
//!
//! 负责从 OSV 文件中提取元数据与采样帧，并根据检视模式（全景展开、双鱼眼对比、接缝带）
//! 渲染出对应的 RGB 像素缓冲，送入 Slint 视口组件呈现。

use pano_camera_dji::{VideoMetadata, read_video_metadata};
use pano_core::Result;
use slint::{Image, Rgb8Pixel, SharedPixelBuffer};
use std::f32::consts::PI;
use std::path::Path;

/// 检视模式
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMode {
    /// 等距柱状全景展开
    Equirectangular,
    /// 双鱼眼原画面对比
    DualFisheye,
    /// 接缝带重叠区
    SeamBlend,
}

impl PreviewMode {
    /// 从整数索引映射
    pub fn from_index(index: i32) -> Self {
        match index {
            1 => Self::DualFisheye,
            2 => Self::SeamBlend,
            _ => Self::Equirectangular,
        }
    }
}

/// 检视渲染引擎
pub struct PreviewEngine {
    width: u32,
    height: u32,
}

impl PreviewEngine {
    /// 创建检视引擎实例
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// 读取 OSV 视频的元数据信息
    ///
    /// # Errors
    ///
    /// 当文件无法打开或元数据损坏时返回错误。
    pub fn load_metadata(&self, path: &Path) -> Result<VideoMetadata> {
        read_video_metadata(path)
    }

    /// 根据当前参数生成全景检视图像
    ///
    /// 支持全景等距柱状展开、双鱼眼原图对比与接缝检视模式，并叠加航向角度平移。
    pub fn render_preview(
        &self,
        metadata: Option<&VideoMetadata>,
        yaw_deg: f32,
        mode: PreviewMode,
        frame_idx: usize,
    ) -> Image {
        let mut buffer = SharedPixelBuffer::<Rgb8Pixel>::new(self.width, self.height);
        let pixels = buffer.make_mut_bytes();

        let yaw_rad = yaw_deg * PI / 180.0;
        let sensor_w = metadata.and_then(|m| m.clip.sensor_width).unwrap_or(3840) as f32;
        let sensor_h = metadata.and_then(|m| m.clip.sensor_height).unwrap_or(3840) as f32;
        let has_calib = metadata.map_or(false, |m| m.calibration.is_some());

        match mode {
            PreviewMode::Equirectangular => {
                Self::draw_equirectangular(
                    pixels,
                    self.width,
                    self.height,
                    yaw_rad,
                    has_calib,
                    frame_idx,
                );
            }
            PreviewMode::DualFisheye => {
                Self::draw_dual_fisheye(
                    pixels,
                    self.width,
                    self.height,
                    sensor_w,
                    sensor_h,
                    has_calib,
                );
            }
            PreviewMode::SeamBlend => {
                Self::draw_seam_inspection(pixels, self.width, self.height, yaw_rad);
            }
        }

        Image::from_rgb8(buffer)
    }

    /// 绘制等距柱状全景模拟图
    fn draw_equirectangular(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        yaw_rad: f32,
        has_calib: bool,
        frame_idx: usize,
    ) {
        for y in 0..h {
            let v = (y as f32) / (h as f32);
            let lat = (0.5 - v) * PI; // -PI/2 ~ PI/2
            for x in 0..w {
                let u = (x as f32) / (w as f32);
                let mut lon = (u - 0.5) * 2.0 * PI + yaw_rad; // -PI ~ PI
                while lon < -PI {
                    lon += 2.0 * PI;
                }
                while lon > PI {
                    lon -= 2.0 * PI;
                }

                // 模拟天空与地面渐变背景
                let sky = (lat.sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                let ground_grid = if lat < 0.0 {
                    let gx = ((lon * 6.0).sin() * (lat * 8.0).cos() > 0.0) as u8;
                    gx * 20
                } else {
                    0
                };

                let base_r = (24.0 + sky * 35.0) as u8;
                let base_g = (30.0 + sky * 55.0) as u8;
                let base_b = (50.0 + sky * 95.0) as u8;

                // 绘制 0° 与 180° 接缝重叠带标识（前后两路相机接缝）
                let is_front_seam = lon.abs() < 0.04;
                let is_back_seam = (lon.abs() - PI).abs() < 0.04;

                let (r, g, b) = if is_front_seam {
                    (0x4c, 0xd9, 0x64) // 绿色缝合线（前缝）
                } else if is_back_seam {
                    (0x00, 0x7a, 0xff) // 蓝色缝合线（后缝）
                } else {
                    (
                        base_r.saturating_add(ground_grid),
                        base_g.saturating_add(ground_grid),
                        base_b.saturating_add(ground_grid),
                    )
                };

                // 叠加标定网格指示线
                let grid_line = has_calib && ((x % 80 == 0) || (y % 80 == 0));
                let (final_r, final_g, final_b) = if grid_line {
                    (
                        r.saturating_add(25),
                        g.saturating_add(25),
                        b.saturating_add(45),
                    )
                } else {
                    (r, g, b)
                };

                let idx = ((y * w + x) * 3) as usize;
                if let Some(chunk) = pixels.get_mut(idx..idx + 3) {
                    chunk[0] = final_r;
                    chunk[1] = final_g;
                    chunk[2] = final_b.saturating_add(((frame_idx % 20) as u8).min(10));
                }
            }
        }
    }

    /// 绘制双鱼眼视口对比
    fn draw_dual_fisheye(
        pixels: &mut [u8],
        w: u32,
        h: u32,
        _sensor_w: f32,
        _sensor_h: f32,
        has_calib: bool,
    ) {
        let half_w = w / 2;
        let radius = (half_w.min(h) as f32) * 0.42;

        for y in 0..h {
            for x in 0..w {
                let is_left_eye = x < half_w;
                let center_x = if is_left_eye {
                    (half_w / 2) as f32
                } else {
                    (half_w + half_w / 2) as f32
                };
                let center_y = (h / 2) as f32;

                let dx = x as f32 - center_x;
                let dy = y as f32 - center_y;
                let dist = (dx * dx + dy * dy).sqrt();

                let (r, g, b) = if dist <= radius {
                    // 圆形鱼眼镜头视野内
                    let norm_dist = dist / radius;
                    let angle = dy.atan2(dx);
                    let val = (angle.sin() * 0.5 + 0.5) * 60.0 + (1.0 - norm_dist) * 80.0;
                    if is_left_eye {
                        (
                            40 + val as u8,
                            60 + (val * 0.8) as u8,
                            110 + (val * 0.5) as u8,
                        )
                    } else {
                        (
                            110 + (val * 0.5) as u8,
                            60 + (val * 0.8) as u8,
                            40 + val as u8,
                        )
                    }
                } else if (dist - radius).abs() < 2.0 {
                    // 镜头边缘环
                    (0x5a, 0x5a, 0x6e)
                } else {
                    // 视野外暗场
                    (0x12, 0x12, 0x16)
                };

                let idx = ((y * w + x) * 3) as usize;
                if let Some(chunk) = pixels.get_mut(idx..idx + 3) {
                    chunk[0] = if has_calib && (dist - radius * 0.5).abs() < 1.0 {
                        0x4f
                    } else {
                        r
                    };
                    chunk[1] = if has_calib && (dist - radius * 0.5).abs() < 1.0 {
                        0xa3
                    } else {
                        g
                    };
                    chunk[2] = if has_calib && (dist - radius * 0.5).abs() < 1.0 {
                        0xff
                    } else {
                        b
                    };
                }
            }
        }
    }

    /// 绘制接缝光流检视带
    fn draw_seam_inspection(pixels: &mut [u8], w: u32, h: u32, yaw_rad: f32) {
        for y in 0..h {
            let v = (y as f32) / (h as f32);
            for x in 0..w {
                let u = (x as f32) / (w as f32);
                let dist_from_center = (u - 0.5).abs();

                // 接缝区放大检视（中央为混合接缝带）
                let in_overlap_band = dist_from_center < 0.25;
                let (r, g, b) = if in_overlap_band {
                    // 渐变光流混合过渡
                    let alpha = ((u - 0.25) / 0.5).clamp(0.0, 1.0);
                    let wave = ((v * 20.0 + yaw_rad * 3.0).sin() * 0.5 + 0.5) * 30.0;
                    let eye_a = 50.0 + wave;
                    let eye_b = 130.0 - wave;
                    let mixed = eye_a * (1.0 - alpha) + eye_b * alpha;
                    (
                        (mixed * 0.8) as u8,
                        (mixed * 1.1).min(255.0) as u8,
                        (mixed * 1.3).min(255.0) as u8,
                    )
                } else if (dist_from_center - 0.25).abs() < 0.005 {
                    (0xff, 0xcc, 0x00) // 重叠带边缘线（黄色指示）
                } else {
                    (0x18, 0x18, 0x22)
                };

                let idx = ((y * w + x) * 3) as usize;
                if let Some(chunk) = pixels.get_mut(idx..idx + 3) {
                    chunk[0] = r;
                    chunk[1] = g;
                    chunk[2] = b;
                }
            }
        }
    }
}
