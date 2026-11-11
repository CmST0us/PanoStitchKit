// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(
    unreachable_pub,
    dead_code,
    non_snake_case,
    clippy::all,
    clippy::pedantic
)]

//! 离屏探针：用 DJI 移植链算出 frame 0 的真实全局旋转矩阵 R_dji，并与 align_compare
//! 搜得的 empirical 最优旋转 R_emp 做数值比对，确定在 remap(equirectangular_ray) 约定下
//! 应当如何施加 R_dji（正向/转置/基变换共轭）。只读元数据，不改任何产品链路。
//!
//! 用法：`cargo run -p pano-workbench --example orientation_probe -- <输入.osv> [帧号]`

use std::error::Error;
use std::f32::consts::PI;

use pano_assembly::{make_oq101_frame_attitudes, make_oq101_geometry_sources};
use pano_camera_dji::read_video_metadata;
use pano_contracts::GlobalRotation3;
use pano_recipe_studio1211::eis_rotation::compose_eis_and_horizontal_rotation;
use pano_recipe_studio1211::eis_runtime::compose_studio_view_matrix;
use pano_recipe_studio1211::global_rotation::osmo360_global_rotation;
use pano_recipe_studio1211::oq101_configuration::Oq101Configuration;

type M = [[f32; 3]; 3];

fn mul(a: &M, b: &M) -> M {
    let mut r = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}
fn tr(a: &M) -> M {
    let mut r = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[j][i];
        }
    }
    r
}
fn rx(a: f32) -> M {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}
fn ry(a: f32) -> M {
    let (s, c) = a.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}
fn rz(a: f32) -> M {
    let (s, c) = a.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}
fn from_row_major(v: &[f32; 9]) -> M {
    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
}
fn frob(a: &M, b: &M) -> f32 {
    let mut s = 0f32;
    for i in 0..3 {
        for j in 0..3 {
            let d = a[i][j] - b[i][j];
            s += d * d;
        }
    }
    s.sqrt()
}
fn show(name: &str, m: &M) {
    eprintln!("{name}:");
    for row in m {
        eprintln!("  [{:8.5} {:8.5} {:8.5}]", row[0], row[1], row[2]);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("缺少输入 OSV 路径")?;
    let frame: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let metadata = read_video_metadata(std::path::Path::new(&input))?;

    let config = Oq101Configuration {
        input_width: 3840,
        input_height: 3840,
        mesh_width: 64,
        mesh_height: 64,
        ..Oq101Configuration::default()
    };
    let sources = make_oq101_geometry_sources(&metadata, &config)?;
    let attitudes = make_oq101_frame_attitudes(&metadata, &sources, frame)?;
    let eis = compose_eis_and_horizontal_rotation(
        &attitudes.global_attitude,
        &sources.setup.fine_tuning,
    )?;
    let studio_view = compose_studio_view_matrix(&sources.setup.direction, &eis);
    let identity = GlobalRotation3 {
        values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };
    let r_dji = osmo360_global_rotation(&studio_view, &identity)?;
    let rd = from_row_major(&r_dji.values);
    show("R_dji (osmo360_global_rotation, row-major)", &rd);

    // align_compare 搜得的 frame 0 最优欧拉角（工具约定：Y up, R=Rz(yaw)Ry(pitch)Rx(roll)）。
    let d = PI / 180.0;
    let re = mul(&rz(85.5 * d), &mul(&ry(-3.3 * d), &rx(0.0)));
    show("R_emp (align_compare best-fit)", &re);

    // 基变换 C = [[0,0,1],[0,-1,0],[1,0,0]]（global_rotation.rs 的 COORDINATE_CHANGE）。
    // 工具约定 dir_tool = C · ray_remap，故 remap 约定下的 empirical「直立→原生」旋转为
    // A_emp = C · R_emp^T · C。预览里要施加的 A 应满足 ray_native = A · ray_upright。
    let c: M = [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]];
    let a_emp = mul(&c, &mul(&tr(&re), &c));
    show("A_emp = C*R_emp^T*C (remap 约定, 直立→原生)", &a_emp);

    // 生成 24 个八面体旋转（每行每列恰一个 ±1、det=+1 的符号置换矩阵）。
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut octa: Vec<M> = Vec::new();
    for p in perms {
        for signs in 0..8 {
            let s = [
                if signs & 1 == 0 { 1.0 } else { -1.0 },
                if signs & 2 == 0 { 1.0 } else { -1.0 },
                if signs & 4 == 0 { 1.0 } else { -1.0 },
            ];
            let mut m = [[0f32; 3]; 3];
            for (row, &col) in p.iter().enumerate() {
                m[row][col] = s[row];
            }
            let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            if det > 0.0 {
                octa.push(m);
            }
        }
    }
    eprintln!("八面体旋转个数：{}", octa.len());

    // 搜索 B1·R_dji·B2 ≈ A_emp。
    let mut best: Vec<(f32, usize, usize)> = Vec::new();
    for (i, b1) in octa.iter().enumerate() {
        for (j, b2) in octa.iter().enumerate() {
            let a = mul(b1, &mul(&rd, b2));
            best.push((frob(&a_emp, &a), i, j));
        }
    }
    best.sort_by(|a, b| a.0.total_cmp(&b.0));
    eprintln!("---- B1·R_dji·B2 与 A_emp 的 Top5 距离 ----");
    for (dist, i, j) in best.iter().take(5) {
        eprintln!("  {dist:.6}  B1=#{i} B2=#{j}");
    }
    let (dist, i, j) = best[0];
    eprintln!("最佳：B1=#{i} B2=#{j} 距离 {dist:.6}");
    show("B1", &octa[i]);
    show("B2", &octa[j]);
    let a_dji = mul(&octa[i], &mul(&rd, &octa[j]));
    show("A_dji = B1*R_dji*B2 (预览应施加)", &a_dji);
    Ok(())
}
