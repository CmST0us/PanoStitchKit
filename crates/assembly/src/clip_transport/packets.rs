// SPDX-License-Identifier: LicenseRef-Proprietary

//! Ordered, bounded read-ahead of compressed packets for file exports.

use pano_container_osv::{DemuxedPacket, Demuxer};
use pano_core::{Error, ErrorCode, Result, domain};
use std::sync::{Condvar, Mutex, PoisonError, mpsc};

use super::timing_microseconds;

pub(super) struct ClipReader<'a> {
    demuxer: &'a mut Demuxer,
    audio: &'a [i32],
    video_left: Option<usize>,
    video_end_us: Option<f64>,
    remaining_audio: Option<Vec<i32>>,
}

impl<'a> ClipReader<'a> {
    pub(super) fn new(demuxer: &'a mut Demuxer, audio: &'a [i32], max_pairs: usize) -> Self {
        Self {
            demuxer,
            audio,
            video_left: (max_pairs != 0).then(|| max_pairs.saturating_mul(2)),
            video_end_us: None,
            remaining_audio: None,
        }
    }

    pub(super) fn next(&mut self) -> Result<Option<DemuxedPacket>> {
        if self.video_left != Some(0) {
            let packet = self.demuxer.read_packet()?;
            if let (Some(left), Some(DemuxedPacket::Camera(video))) =
                (&mut self.video_left, &packet)
            {
                *left -= 1;
                if let Some(pts) = timing_microseconds(&video.original_timing) {
                    self.video_end_us = Some(self.video_end_us.map_or(pts, |end| end.max(pts)));
                }
            }
            return Ok(packet);
        }
        // Trims must still collect audio up to the last selected picture's PTS.
        let Some(end_us) = self.video_end_us.filter(|_| !self.audio.is_empty()) else {
            return Ok(None);
        };
        let remaining = self.remaining_audio.get_or_insert_with(|| {
            let ordered = self.demuxer.audio_pts_ordered(self.audio);
            self.demuxer.retain_streams(self.audio);
            if ordered {
                self.audio.to_vec()
            } else {
                Vec::new()
            }
        });
        while let Some(packet) = self.demuxer.read_packet()? {
            if let DemuxedPacket::Opaque(audio) = &packet
                && self.audio.contains(&audio.stream_index)
                && let Some(pts) = timing_microseconds(&audio.original_timing)
            {
                if pts <= end_us {
                    return Ok(Some(packet));
                }
                if !remaining.is_empty() {
                    remaining.retain(|&i| i != audio.stream_index);
                    if remaining.is_empty() {
                        break;
                    }
                }
            }
        }
        Ok(None)
    }
}

const READ_AHEAD_BYTES: usize = 128 * 1024 * 1024;
const READ_AHEAD_PACKETS: usize = 4096;

#[derive(Default)]
struct Budget {
    used: Mutex<usize>,
    space: Condvar,
}

impl Budget {
    fn reserve(&self, packet: &DemuxedPacket) -> Credit<'_> {
        let (payload, side_data) = match packet {
            DemuxedPacket::Camera(v) => {
                let sample = &v.sample;
                let sets = sample
                    .parameter_sets
                    .as_ref()
                    .map_or(0, |s| s.vps.len() + s.sps.len() + s.pps.len());
                let config = sample
                    .decoder_configuration_record
                    .as_ref()
                    .map_or(0, Vec::len);
                (sample.data.len() + sets + config, &v.side_data)
            }
            DemuxedPacket::Opaque(v) => (v.data.len(), &v.side_data),
        };
        let bytes = side_data
            .iter()
            .fold(payload, |n, s| n.saturating_add(s.data.len()))
            .min(READ_AHEAD_BYTES);
        let mut used = self
            .space
            .wait_while(
                self.used.lock().unwrap_or_else(PoisonError::into_inner),
                |used| bytes > READ_AHEAD_BYTES - *used,
            )
            .unwrap_or_else(PoisonError::into_inner);
        *used += bytes;
        Credit(self, bytes)
    }
}

struct Credit<'a>(&'a Budget, usize);
impl Drop for Credit<'_> {
    fn drop(&mut self) {
        *self.0.used.lock().unwrap_or_else(PoisonError::into_inner) -= self.1;
        self.0.space.notify_one();
    }
}

pub(super) fn with_read_ahead<T>(
    mut reader: ClipReader<'_>,
    consume: impl FnOnce(&mut dyn FnMut() -> Result<Option<DemuxedPacket>>) -> Result<T>,
) -> Result<T> {
    let budget = Budget::default();
    let budget_ref = &budget;
    let (tx, rx) = mpsc::sync_channel(READ_AHEAD_PACKETS);
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("osv-reader".into())
            .spawn_scoped(scope, move || {
                loop {
                    let next = reader.next();
                    let finished = !matches!(next, Ok(Some(_)));
                    let packet = next.map(|p| {
                        p.map(|p| {
                            let credit = budget_ref.reserve(&p);
                            (p, credit)
                        })
                    });
                    if tx.send(packet).is_err() || finished {
                        break;
                    }
                }
            })
            .map_err(|e| Error::new(domain::RUNTIME, ErrorCode::IoError, e.to_string()))?;
        let result = consume(&mut || {
            let packet = rx.recv().map_err(|_| {
                Error::new(
                    domain::RUNTIME,
                    ErrorCode::IoError,
                    "OSV reader stopped before EOF",
                )
            })??;
            Ok(packet.map(|(p, _credit)| p))
        });
        // Releasing buffered packets wakes a reader blocked on either budget.
        drop(rx);
        result
    })
}
