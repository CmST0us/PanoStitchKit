// SPDX-License-Identifier: LicenseRef-Proprietary

//! 时间轴磁吸对齐引擎（对齐播放头、片段起止边缘与书签点）。

/// 磁吸锚点类型。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnapKind {
    /// 未吸附。
    #[default]
    None = 0,
    /// 吸附到播放头。
    Playhead = 1,
    /// 吸附到其他片段边缘。
    ElementEdge = 2,
    /// 吸附到书签点。
    Bookmark = 3,
    /// 吸附到零点。
    TimelineStart = 4,
}

/// 单个候选磁吸点。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapCandidate {
    /// 候选时间点（秒）。
    pub time_secs: f64,
    /// 锚点类型。
    pub kind: SnapKind,
}

/// 磁吸计算结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapResult {
    /// 吸附后的最终时间（秒）。
    pub snapped_time_secs: f64,
    /// 命中的吸附线时间（秒，未命中时与输入相同）。
    pub indicator_time_secs: f64,
    /// 吸附类型（`SnapKind::None` 表示未吸附）。
    pub kind: SnapKind,
}

/// 对拖拽片段区间 `[target_start, target_start + duration]` 在阈值 `threshold_secs` 内执行双边磁吸。
#[must_use]
pub fn find_nearest_snap(
    target_start_secs: f64,
    duration_secs: f64,
    candidates: &[SnapCandidate],
    threshold_secs: f64,
) -> SnapResult {
    let mut best_dist = threshold_secs.max(0.0);
    let mut best_start = target_start_secs.max(0.0);
    let mut best_indicator = best_start;
    let mut best_kind = SnapKind::None;

    let end_secs = target_start_secs + duration_secs.max(0.0);
    for c in candidates {
        // 片段左边缘吸附
        let d_start = (target_start_secs - c.time_secs).abs();
        if d_start <= best_dist {
            best_dist = d_start;
            best_start = c.time_secs.max(0.0);
            best_indicator = c.time_secs.max(0.0);
            best_kind = c.kind;
        }
        // 片段右边缘吸附
        if duration_secs > 1e-4 {
            let d_end = (end_secs - c.time_secs).abs();
            if d_end <= best_dist {
                best_dist = d_end;
                best_start = (c.time_secs - duration_secs).max(0.0);
                best_indicator = c.time_secs.max(0.0);
                best_kind = c.kind;
            }
        }
    }

    SnapResult {
        snapped_time_secs: best_start,
        indicator_time_secs: best_indicator,
        kind: best_kind,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snaps_left_and_right_clip_edges() {
        let cands = [
            SnapCandidate {
                time_secs: 5.0,
                kind: SnapKind::Playhead,
            },
            SnapCandidate {
                time_secs: 12.0,
                kind: SnapKind::ElementEdge,
            },
        ];
        let r1 = find_nearest_snap(4.92, 3.0, &cands, 0.15);
        assert_eq!(r1.kind, SnapKind::Playhead);
        assert!((r1.snapped_time_secs - 5.0).abs() < 1e-6);

        let r2 = find_nearest_snap(9.05, 3.0, &cands, 0.15);
        assert_eq!(r2.kind, SnapKind::ElementEdge);
        assert!((r2.snapped_time_secs - 9.0).abs() < 1e-6);
        assert!((r2.indicator_time_secs - 12.0).abs() < 1e-6);
    }
}
