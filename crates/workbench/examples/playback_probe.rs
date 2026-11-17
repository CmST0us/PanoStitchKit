// SPDX-License-Identifier: LicenseRef-Proprietary
#![allow(unreachable_pub, dead_code, clippy::all, clippy::pedantic)]

//! 无头验证流式播放会话：连续取 N 个 PTS 对齐帧对并核对画面内容真的在推进。
//!
//! 这不是产品链路的一部分。它直接驱动 [`extractor::DualEyeDecoder`]（与播放器同一
//! 会话形态），对每帧计算内容指纹，最后报告不同指纹的数量——播放"只有帧稳在动、
//! 画面不动"的缺陷在这里表现为指纹全部相同。
//!
//! 用法：`cargo run -p pano-workbench --example playback_probe -- <输入.osv> [帧数]`

use std::collections::HashSet;
use std::error::Error;

#[path = "../src/extractor.rs"]
mod extractor;

use extractor::DualEyeDecoder;
use pano_container_osv::{DemuxedPacket, Demuxer};

fn frame_hash(bytes: &[u16]) -> u64 {
    // FNV-1a：只用于"内容是否相同"的判据，不是加密散列。
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in bytes.iter().step_by(97) {
        hash ^= u64::from(*value);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("缺少输入 OSV 路径")?;
    let count: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(30);

    let mut demuxer = Demuxer::open(&input)?;
    let info = demuxer.info();
    let mut decoder = DualEyeDecoder::new(&info.camera_streams[1], &info.camera_streams[0])
        .ok_or("解码器创建失败")?;

    let mut hashes = HashSet::new();
    let mut produced = 0_usize;
    while produced < count {
        if let Some(pair) = decoder.next_pair() {
            let hash = frame_hash(&pair.master.luma);
            hashes.insert(hash);
            produced += 1;
            if produced <= 5 || produced == count {
                eprintln!("帧对 {produced}: hash={hash:016x}");
            }
            continue;
        }
        match demuxer.read_packet() {
            Ok(Some(DemuxedPacket::Camera(pkt))) => decoder.push(&pkt),
            Ok(Some(_)) => {}
            _ => break,
        }
    }
    eprintln!(
        "产出 {produced} 帧对，不同画面内容 {}/{}",
        hashes.len(),
        produced
    );
    if produced >= 2 && hashes.len() <= 1 {
        return Err("画面内容没有推进：播放会话冻结".into());
    }
    Ok(())
}
