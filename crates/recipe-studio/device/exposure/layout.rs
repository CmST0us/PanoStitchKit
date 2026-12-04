// SPDX-License-Identifier: LicenseRef-Proprietary
//! Shared offsets, in 32-bit words, for the exposure work buffers.
pub const DSP: usize = 1920;
pub const HIST_WORDS: usize = 5120 + 2 * DSP;
pub const ORDINARY_SHAPES: usize = HIST_WORDS + 8 * DSP;
pub const EDGE_SHAPES: usize = ORDINARY_SHAPES + 64 * 51;
pub const COLUMN_TERMS: usize = EDGE_SHAPES + 64 * 35;
pub const PEAK_TILES: usize = COLUMN_TERMS + 5 * DSP;
// Each tile covers 30 columns and stores a count and up to 30 (position,strength) pairs.
pub const TILE_WORDS: usize = 61;
pub const FIXED_WORDS: usize = PEAK_TILES + 2 * 64 * TILE_WORDS;
