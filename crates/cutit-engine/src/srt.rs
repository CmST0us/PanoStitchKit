// SPDX-License-Identifier: LicenseRef-Proprietary

//! `.SRT` 与 `.ASS` 字幕解析及 `.SRT` 导出（1:1 对齐 OpenCut `subtitles/` 能力）。

use std::fmt::Write as _;

/// 单条字幕时间段与正文。
#[derive(Debug, Clone, PartialEq)]
pub struct SubtitleCue {
    /// 开始时间（秒）。
    pub start_secs: f64,
    /// 结束时间（秒）。
    pub end_secs: f64,
    /// 字幕文本（支持多行）。
    pub text: String,
}

fn parse_srt_timestamp(raw: &str) -> Option<f64> {
    let clean = raw.trim().replace(',', ".");
    let mut parts = clean.split(':');
    let h = parts.next()?.trim().parse::<f64>().ok()?;
    let m = parts.next()?.trim().parse::<f64>().ok()?;
    let s = parts.next()?.trim().parse::<f64>().ok()?;
    if h < 0.0 || m < 0.0 || s < 0.0 {
        return None;
    }
    Some(h * 3600.0 + m * 60.0 + s)
}

fn strip_ass_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_brace = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' {
            in_brace = true;
            continue;
        }
        if c == '}' {
            in_brace = false;
            continue;
        }
        if in_brace {
            continue;
        }
        if c == '\\' {
            if let Some(&n) = chars.peek() {
                if n == 'N' || n == 'n' {
                    let _ = chars.next();
                    out.push('\n');
                    continue;
                }
            }
        }
        out.push(c);
    }
    out.trim().to_string()
}

/// 自动识别 `.SRT` / `.VTT` / `.ASS` 文本内容并解析为字幕列表。
#[must_use]
pub fn parse_subtitles(content: &str) -> Vec<SubtitleCue> {
    let normalized = content
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");

    if normalized.contains("[Events]") && normalized.contains("Dialogue:") {
        let mut cues = Vec::new();
        for line in normalized.lines() {
            let Some(rest) = line.strip_prefix("Dialogue:") else {
                continue;
            };
            let fields: Vec<&str> = rest.splitn(10, ',').collect();
            if fields.len() < 10 {
                continue;
            }
            let (Some(start), Some(end)) = (
                parse_srt_timestamp(fields[1]),
                parse_srt_timestamp(fields[2]),
            ) else {
                continue;
            };
            if end <= start {
                continue;
            }
            let txt = strip_ass_tags(fields[9]);
            if !txt.is_empty() {
                cues.push(SubtitleCue {
                    start_secs: start,
                    end_secs: end,
                    text: txt,
                });
            }
        }
        return cues;
    }

    let mut cues = Vec::new();
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(time_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((lhs, rhs)) = lines[time_idx].split_once("-->") else {
            continue;
        };
        let rhs_clean = rhs.split_whitespace().next().unwrap_or(rhs);
        let (Some(start), Some(end)) = (parse_srt_timestamp(lhs), parse_srt_timestamp(rhs_clean))
        else {
            continue;
        };
        if end <= start {
            continue;
        }
        let text = lines[(time_idx + 1)..].join("\n");
        if !text.trim().is_empty() {
            cues.push(SubtitleCue {
                start_secs: start,
                end_secs: end,
                text,
            });
        }
    }
    cues
}

fn format_srt_timestamp(secs: f64) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

/// 将字幕列表序列化为标准 `.SRT` 文本。
#[must_use]
pub fn format_srt(cues: &[SubtitleCue]) -> String {
    let mut out = String::new();
    for (idx, cue) in cues.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let _ = writeln!(out, "{}", idx + 1);
        let _ = writeln!(
            out,
            "{} --> {}",
            format_srt_timestamp(cue.start_secs),
            format_srt_timestamp(cue.end_secs.max(cue.start_secs + 0.1))
        );
        let _ = writeln!(out, "{}", cue.text);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_roundtrip_and_ass_parse() {
        let srt = "1\n00:00:01,250 --> 00:00:04,500\nHello CutIt\nSecond line\n\n2\n00:00:05,000 --> 00:00:07,000\n360° 全景字幕\n";
        let cues = parse_subtitles(srt);
        assert_eq!(cues.len(), 2);
        assert!((cues[0].start_secs - 1.25).abs() < 1e-4);
        assert_eq!(cues[1].text, "360° 全景字幕");

        let re = format_srt(&cues);
        let cues2 = parse_subtitles(&re);
        assert_eq!(cues2.len(), 2);
        assert!((cues2[0].end_secs - 4.5).abs() < 1e-3);

        let ass = "[Events]\nDialogue: 0,0:00:02.00,0:00:04.50,Default,,0,0,0,,{\\b1}Hi\\NWorld\n";
        let acues = parse_subtitles(ass);
        assert_eq!(acues.len(), 1);
        assert_eq!(acues[0].text, "Hi\nWorld");
    }
}
