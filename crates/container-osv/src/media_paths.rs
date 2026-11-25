// SPDX-License-Identifier: LicenseRef-Proprietary

//! DJI 分段章节自动发现与 `.LRF` / `.OSV` 伴生代理路径解析。

use std::path::{Path, PathBuf};

/// `.OSV` 与 `.LRF` 伴生媒体路径解析结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompanionMediaPaths {
    /// 用户原始传入的文件路径。
    pub requested_path: PathBuf,
    /// 交互式预览解码使用的路径（若命中 `.LRF` 代理则指向 `.LRF`，否则同原路径）。
    pub preview_path: PathBuf,
    /// 生产级全分辨率导出使用的路径（打开 `.LRF` 且同目录存在 `.OSV` 时自动指向 `.OSV`）。
    pub export_path: PathBuf,
    /// 读取 `djmd` 全景标定与 IMU 元数据的路径（优先使用高规格 `.OSV`）。
    pub metadata_path: PathBuf,
    /// 当前是否处于 `.LRF` 预览代理 + `.OSV` 导出的双文件联动模式。
    pub is_lrf_proxy: bool,
    /// 当前是否为无同名 `.OSV` 的独立 `.LRF` 素材（`lrf_self` 模式）。
    pub is_lrf_standalone: bool,
}

/// 查找同目录下指定扩展名（忽略大小写）的同名伴生文件。
#[must_use]
pub fn find_sibling_with_extension(path: &Path, target_ext: &str) -> Option<PathBuf> {
    let stem = path.file_stem()?.to_str()?;
    let parent = path.parent()?;
    let dir = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };

    for candidate_ext in [
        target_ext.to_ascii_uppercase(),
        target_ext.to_ascii_lowercase(),
    ] {
        let candidate = path.with_extension(&candidate_ext);
        if candidate != path && candidate.is_file() {
            return Some(candidate);
        }
    }

    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() || p == path {
            continue;
        }
        let Some(p_stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(p_ext) = p.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if p_stem.eq_ignore_ascii_case(stem) && p_ext.eq_ignore_ascii_case(target_ext) {
            return Some(p);
        }
    }
    None
}

/// 解析 `.OSV` / `.LRF` 伴生代理关系（对齐 DJI Studio `lrf` 代理与 `lrf_self` 独立模式）。
///
/// - 当传入 `.LRF` 且同目录存在同名 `.OSV` 时：预览走 `.LRF`，元数据与正式导出自动关联 `.OSV`；
/// - 当传入 `.LRF` 且不存在同名 `.OSV` 时：启用 `lrf_self` 独立预览与导出；
/// - 当传入超高清 `.OSV`（单眼宽 `> 4096`，如 `7680×7680` 16K 全景延时摄影）且同目录存在 `.LRF` 时：
///   预览自动采用 `.LRF` 代理流畅解码，导出保持 `.OSV` 原片。
#[must_use]
pub fn resolve_companion_media(path: &Path, eye_width_hint: Option<u32>) -> CompanionMediaPaths {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    if ext.eq_ignore_ascii_case("lrf") {
        if let Some(osv) = find_sibling_with_extension(path, "osv") {
            return CompanionMediaPaths {
                requested_path: path.to_path_buf(),
                preview_path: path.to_path_buf(),
                export_path: osv.clone(),
                metadata_path: osv,
                is_lrf_proxy: true,
                is_lrf_standalone: false,
            };
        }
        return CompanionMediaPaths {
            requested_path: path.to_path_buf(),
            preview_path: path.to_path_buf(),
            export_path: path.to_path_buf(),
            metadata_path: path.to_path_buf(),
            is_lrf_proxy: false,
            is_lrf_standalone: true,
        };
    }

    if ext.eq_ignore_ascii_case("osv")
        && eye_width_hint.is_some_and(|w| w > 4096)
        && let Some(lrf) = find_sibling_with_extension(path, "lrf")
    {
        return CompanionMediaPaths {
            requested_path: path.to_path_buf(),
            preview_path: lrf,
            export_path: path.to_path_buf(),
            metadata_path: path.to_path_buf(),
            is_lrf_proxy: true,
            is_lrf_standalone: false,
        };
    }

    CompanionMediaPaths {
        requested_path: path.to_path_buf(),
        preview_path: path.to_path_buf(),
        export_path: path.to_path_buf(),
        metadata_path: path.to_path_buf(),
        is_lrf_proxy: false,
        is_lrf_standalone: false,
    }
}

/// 返回素材的逻辑主路径：将多分段章节（`_001`、`_002`）与伴生 `.LRF` 归一到首段主文件，
/// 供工作台批量拖入时自动去重。
#[must_use]
pub fn canonical_clip_identity(path: &Path) -> PathBuf {
    let companion = resolve_companion_media(path, None);
    let segments = discover_chapter_segments(&companion.export_path);
    let first = segments
        .into_iter()
        .next()
        .unwrap_or(companion.export_path);
    std::fs::canonicalize(&first).unwrap_or(first)
}

/// 识别同目录下的 DJI 分段/循环录影连续章节文件（如 `DJI_20250801120000_0001_D_001.OSV`、`..._002.OSV`）。
///
/// 若当前文件不属于多分段命名，或同目录仅存在单段文件，则返回仅包含 `path` 自身的单元素向量。
#[must_use]
pub fn discover_chapter_segments(path: &Path) -> Vec<PathBuf> {
    let single = || vec![path.to_path_buf()];
    let Some(parent) = path.parent() else {
        return single();
    };
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return single();
    };
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return single();
    };
    let Some((group_key, this_chapter)) = parse_dji_chapter_stem(stem) else {
        return single();
    };
    let dir_to_read = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let Ok(entries) = std::fs::read_dir(dir_to_read) else {
        return single();
    };

    let mut chapters: Vec<(u32, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(p_ext) = p.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if !p_ext.eq_ignore_ascii_case(ext) {
            continue;
        }
        let Some(p_stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some((k, ch)) = parse_dji_chapter_stem(p_stem)
            && k == group_key
        {
            chapters.push((ch, p));
        }
    }
    if chapters.len() <= 1 {
        return single();
    }
    chapters.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    chapters.dedup_by_key(|item| item.0);

    let Some(pos) = chapters.iter().position(|(ch, _)| *ch == this_chapter) else {
        return single();
    };
    let mut start = pos;
    while start > 0 && chapters[start - 1].0 + 1 == chapters[start].0 {
        start -= 1;
    }
    let mut end = pos;
    while end + 1 < chapters.len() && chapters[end].0 + 1 == chapters[end + 1].0 {
        end += 1;
    }
    if start == end {
        return single();
    }
    chapters[start..=end].iter().map(|(_, p)| p.clone()).collect()
}

fn parse_dji_chapter_stem(stem: &str) -> Option<(String, u32)> {
    let parts: Vec<&str> = stem.split('_').collect();
    if parts.len() == 5 {
        let prefix = parts[0];
        let ts = parts[1];
        let clip_no = parts[2];
        let tag = parts[3];
        let chap_str = parts[4];
        if (prefix.eq_ignore_ascii_case("DJI") || prefix.eq_ignore_ascii_case("CAM"))
            && ts.len() == 14
            && ts.bytes().all(|b| b.is_ascii_digit())
            && clip_no.len() == 4
            && clip_no.bytes().all(|b| b.is_ascii_digit())
            && chap_str.len() == 3
            && chap_str.bytes().all(|b| b.is_ascii_digit())
        {
            let chap: u32 = chap_str.parse().ok()?;
            if chap >= 1 {
                let key = format!(
                    "{}_{}_{}",
                    prefix.to_ascii_uppercase(),
                    clip_no,
                    tag.to_ascii_uppercase()
                );
                return Some((key, chap));
            }
        }
    }
    let (prefix, last) = stem.rsplit_once('_')?;
    if last.len() == 3 && last.bytes().all(|b| b.is_ascii_digit()) {
        let chap: u32 = last.parse().ok()?;
        if chap >= 1
            && (prefix.ends_with("_D")
                || prefix.ends_with("_d")
                || prefix.ends_with("_S")
                || prefix.ends_with("_s")
                || prefix.starts_with("DJI_")
                || prefix.starts_with("dji_"))
        {
            return Some((prefix.to_ascii_uppercase(), chap));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_lrf_companion_and_chapter_identity() {
        let dir = std::env::temp_dir().join(format!("pano_media_paths_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let osv1 = dir.join("DJI_20250801120000_0007_D_001.OSV");
        let osv2 = dir.join("DJI_20250801120500_0007_D_002.OSV");
        let lrf1 = dir.join("DJI_20250801120000_0007_D_001.LRF");
        let standalone_lrf = dir.join("DJI_20250801130000_0009_D.LRF");
        let _ = std::fs::write(&osv1, b"x");
        let _ = std::fs::write(&osv2, b"x");
        let _ = std::fs::write(&lrf1, b"x");
        let _ = std::fs::write(&standalone_lrf, b"x");

        let segs = discover_chapter_segments(&osv2);
        assert_eq!(segs, vec![osv1.clone(), osv2.clone()]);

        let proxy = resolve_companion_media(&lrf1, None);
        assert!(proxy.is_lrf_proxy);
        assert!(!proxy.is_lrf_standalone);
        assert_eq!(proxy.preview_path, lrf1);
        assert_eq!(proxy.export_path, osv1);

        let hi_res = resolve_companion_media(&osv1, Some(7680));
        assert!(hi_res.is_lrf_proxy);
        assert_eq!(hi_res.preview_path, lrf1);
        assert_eq!(hi_res.export_path, osv1);

        let self_lrf = resolve_companion_media(&standalone_lrf, None);
        assert!(!self_lrf.is_lrf_proxy);
        assert!(self_lrf.is_lrf_standalone);
        assert_eq!(self_lrf.export_path, standalone_lrf);

        assert_eq!(canonical_clip_identity(&osv1), canonical_clip_identity(&osv2));
        assert_eq!(canonical_clip_identity(&osv1), canonical_clip_identity(&lrf1));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
