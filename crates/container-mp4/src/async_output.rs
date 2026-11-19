// SPDX-License-Identifier: LicenseRef-Proprietary

//! Seekable AVIO for a regular file. Muxing remains ordered on the producer.
//! Physical writes are drained by a worker from a bounded queue.

use core::ffi::{c_int, c_void};
use core::ptr::NonNull;
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use pano_sys_ffmpeg as ff;

// FFmpeg callbacks return negative errno values.
const IO_ERROR: c_int = -5;
const INVALID_ARGUMENT: c_int = -22;
const BLOCK: usize = 256 * 1024;
// Up to 32 MiB of compressed data, about four seconds at 60 Mbit/s.
const QUEUE_BLOCKS: usize = 128;

struct Block {
    offset: u64,
    bytes: Vec<u8>,
}

struct Queue {
    sender: SyncSender<Block>,
    block: Block,
    length: u64,
}

impl Queue {
    fn position(&self) -> u64 {
        self.block.offset + self.block.bytes.len() as u64
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if !self.block.bytes.is_empty() {
            let next = Block {
                offset: self.position(),
                bytes: Vec::new(),
            };
            self.sender
                .send(std::mem::replace(&mut self.block, next))
                .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
        }
        Ok(())
    }

    fn append(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            let n = data.len().min(BLOCK - self.block.bytes.len());
            self.block.bytes.extend_from_slice(&data[..n]);
            self.length = self.length.max(self.position());
            if self.block.bytes.len() == BLOCK {
                self.flush_block()?;
            }
            data = &data[n..];
        }
        Ok(())
    }
}

// FFmpeg 6 declared the write callback's input mutable. Newer headers
// declare it const. Infer the native ABI and borrow it read-only in both cases.
trait AvioWriteBuffer {
    fn into_input(self) -> *const u8;
}

impl AvioWriteBuffer for *const u8 {
    fn into_input(self) -> *const u8 {
        self
    }
}

impl AvioWriteBuffer for *mut u8 {
    fn into_input(self) -> *const u8 {
        self.cast_const()
    }
}

unsafe extern "C" fn write_packet<P: AvioWriteBuffer>(
    opaque: *mut c_void,
    buf: P,
    len: c_int,
) -> c_int {
    let buf = buf.into_input();
    if len == 0 {
        return 0;
    }
    if len < 0 || buf.is_null() {
        return INVALID_ARGUMENT;
    }
    // SAFETY: AVIO calls synchronously with its private Queue.
    let queue = unsafe { &mut *opaque.cast::<Queue>() };
    // SAFETY: the write callback borrows exactly len initialized bytes from AVIO.
    let buf = unsafe { std::slice::from_raw_parts(buf, len as usize) };
    queue.append(buf).map_or(IO_ERROR, |()| len)
}

unsafe extern "C" fn seek(opaque: *mut c_void, offset: i64, whence: c_int) -> i64 {
    // SAFETY: the opaque pointer remains owned and stable until AVIO is freed.
    let queue = unsafe { &mut *opaque.cast::<Queue>() };
    let base = match whence & !(ff::AVSEEK_FORCE as c_int) {
        n if n == ff::AVSEEK_SIZE as c_int => return queue.length as i64,
        0 => 0,
        1 => queue.position(),
        2 => queue.length,
        _ => return INVALID_ARGUMENT.into(),
    };
    let Some(pos) = base
        .checked_add_signed(offset)
        .filter(|&v| i64::try_from(v).is_ok())
    else {
        return INVALID_ARGUMENT.into();
    };
    if pos != queue.position() {
        if queue.flush_block().is_err() {
            return IO_ERROR.into();
        }
        queue.block.offset = pos;
    }
    pos as i64
}

pub(super) struct AsyncOutput {
    ctx: NonNull<ff::AVIOContext>,
    queue: Box<Queue>,
    worker: JoinHandle<io::Result<()>>,
}

impl AsyncOutput {
    pub(super) fn new(mut file: File) -> io::Result<Self> {
        let (sender, receiver) = sync_channel::<Block>(QUEUE_BLOCKS);
        let worker = thread::Builder::new()
            .name("mp4-writer".into())
            .spawn(move || {
                let mut position = 0;
                for block in receiver {
                    if block.offset != position {
                        file.seek(SeekFrom::Start(block.offset))?;
                    }
                    file.write_all(&block.bytes)?;
                    position = block.offset + block.bytes.len() as u64;
                }
                file.sync_data()
            })?;
        let mut queue = Box::new(Queue {
            sender,
            block: Block {
                offset: 0,
                bytes: Vec::new(),
            },
            length: 0,
        });
        let ctx = match Self::allocate_context(&mut queue) {
            Ok(ctx) => ctx,
            Err(e) => {
                drop(queue);
                let _ = worker.join();
                return Err(e);
            }
        };
        Ok(Self { ctx, queue, worker })
    }

    fn allocate_context(queue: &mut Queue) -> io::Result<NonNull<ff::AVIOContext>> {
        // SAFETY: allocate the AVIO buffer with FFmpeg's allocator. Its current
        // buffer must be freed separately, even if AVIO replaces the original.
        let buffer =
            NonNull::new(unsafe { ff::av_mallocz(BLOCK) }).ok_or(io::ErrorKind::OutOfMemory)?;
        // SAFETY: queue's allocation is stable. AVIO runs callbacks only on the muxer's thread.
        let raw = unsafe {
            ff::avio_alloc_context(
                buffer.as_ptr().cast(),
                BLOCK as c_int,
                1,
                std::ptr::from_mut(queue).cast(),
                None,
                Some(write_packet),
                Some(seek),
            )
        };
        let Some(ctx) = NonNull::new(raw) else {
            // SAFETY: allocation was not taken on failure.
            unsafe { ff::av_free(buffer.as_ptr()) };
            return Err(io::ErrorKind::OutOfMemory.into());
        };
        Ok(ctx)
    }

    pub(super) fn as_ptr(&self) -> *mut ff::AVIOContext {
        self.ctx.as_ptr()
    }

    pub(super) fn close(mut self) -> c_int {
        let mut raw = self.ctx.as_ptr();
        // SAFETY: sole owner, all callback state is still live during the flush.
        unsafe { ff::avio_flush(raw) };
        // SAFETY: AVIO is still live and the producer is its only owner.
        let ctx = unsafe { self.ctx.as_mut() };
        let status = ctx.error;
        let buffer = std::mem::replace(&mut ctx.buffer, std::ptr::null_mut());
        // SAFETY: FFmpeg's buffer is caller-owned; AVIO may have replaced it.
        unsafe { ff::av_free(buffer.cast()) };
        // SAFETY: callbacks have finished, and raw is freed exactly once.
        unsafe { ff::avio_context_free(&raw mut raw) };
        let flush = self.queue.flush_block();
        drop(self.queue);
        match self.worker.join() {
            Ok(Err(e)) => -e.raw_os_error().unwrap_or(5),
            Err(_) => IO_ERROR,
            Ok(Ok(())) if flush.is_err() => IO_ERROR,
            Ok(Ok(())) => status,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backward_header_patch_preserves_later_blocks() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::temp_dir().join("pano-mp4-async-test.mp4");
        let (temp, file) = super::super::create_temporary_output(path.to_str().ok_or("path")?)?;
        let mut output = AsyncOutput::new(file)?;
        let original = vec![17; 2 * BLOCK + 11];
        output.queue.append(&original)?;
        let opaque = (&raw mut *output.queue).cast();
        // SAFETY: this is the live, uniquely owned Queue supplied to AVIO.
        let size = unsafe { seek(opaque, 0, ff::AVSEEK_SIZE as c_int) };
        assert_eq!(size, original.len() as i64);
        // SAFETY: same live Queue; move into a block which has already been enqueued.
        assert_eq!(unsafe { seek(opaque, 4, 0) }, 4);
        output.queue.append(b"mdat")?;
        assert_eq!(output.close(), 0);
        let bytes = std::fs::read(&temp)?;
        std::fs::remove_file(temp)?;
        assert_eq!(bytes.len(), original.len());
        assert_eq!(&bytes[..4], &original[..4]);
        assert_eq!(&bytes[4..8], b"mdat");
        assert_eq!(&bytes[8..], &original[8..]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn final_drain_reports_disk_full() -> io::Result<()> {
        let mut output = AsyncOutput::new(File::options().write(true).open("/dev/full")?)?;
        output.queue.append(b"header")?;
        assert_eq!(
            io::Error::from_raw_os_error(-output.close()).kind(),
            io::ErrorKind::StorageFull
        );
        Ok(())
    }
}
