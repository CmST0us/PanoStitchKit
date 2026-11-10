// SPDX-License-Identifier: LicenseRef-Proprietary

//! 与编解码协议有关、但与任何一家硬件无关的那一部分。
//!
//! 它不链接 MPP、不链接 `VideoToolbox`，因此在任何机器上都编译、都能跑——队列语义（背压、
//! `FormatChanged` 的时机、flush 之后重新宣告）本来就与谁解的码无关。

pub mod decoded_frame_queue;

pub use decoded_frame_queue::{
    DecodedFrameQueue, HostDecodedFrame, MAX_PENDING_FRAMES, QueuedDecodedFrame, p010_descriptor,
};
