// SPDX-License-Identifier: LicenseRef-Proprietary

//! ISO base media file format 的只读盒子遍历与样本定位。
//!
//! 这里只做容器层的事：走盒子树、解样本表、把"第 n 个样本在文件的哪个字节
//! 范围"算出来。样本里装的是什么，容器不关心——这是它能被相机插件、编解码
//! provider 和工具共用的前提。
//!
//! 读取通过 [`RandomAccessSource`] 抽象，因为同一份解析要同时服务于内存里的
//! 一段字节和磁盘上的一个文件。它不做缓存：缓存策略属于调用方，不同调用方的
//! 取舍不同。
//!
//! 全程不信任输入。每一个长度、偏移和计数都对源的实际大小校验过——媒体
//! 文件是外部数据，损坏的样本表可以指向文件之外。

use core::cell::RefCell;
use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};

use pano_core::{Error, ErrorCode, Result, domain};

/// 把四个字符拼成盒子类型。大端，与文件里的字节序一致。
#[must_use]
pub const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_be_bytes([a, b, c, d])
}

/// 随机访问的字节源。
pub trait RandomAccessSource {
    /// 源的总字节数。
    fn size(&self) -> u64;

    /// 从 `offset` 起读满 `destination`。越界或读取失败返回 `false`，不部分读。
    fn read(&self, offset: u64, destination: &mut [u8]) -> bool;
}

/// 借用内存中一段字节的源。
#[derive(Clone, Copy, Debug)]
pub struct MemorySource<'a> {
    bytes: &'a [u8],
}

impl<'a> MemorySource<'a> {
    /// 以一段字节构造。
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
}

impl RandomAccessSource for MemorySource<'_> {
    fn size(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read(&self, offset: u64, destination: &mut [u8]) -> bool {
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(destination.len()) else {
            return false;
        };
        match self.bytes.get(start..end) {
            Some(source) => {
                destination.copy_from_slice(source);
                true
            }
            None => false,
        }
    }
}

/// 可 seek 的流上的源。
///
/// `size` 由调用方给出，读取前先对它校验；流本身可以是 `File`，也可以是
/// `&mut File` 这样的借用。
#[derive(Debug)]
pub struct FileSource<R> {
    stream: RefCell<R>,
    size: u64,
}

impl<R: Read + Seek> FileSource<R> {
    /// 以流和它的字节数构造。
    #[must_use]
    pub fn new(stream: R, size: u64) -> Self {
        Self {
            stream: RefCell::new(stream),
            size,
        }
    }

    /// 取回底层流。
    #[must_use]
    pub fn into_inner(self) -> R {
        self.stream.into_inner()
    }
}

impl<R: Read + Seek> RandomAccessSource for FileSource<R> {
    fn size(&self) -> u64 {
        self.size
    }

    fn read(&self, offset: u64, destination: &mut [u8]) -> bool {
        if !range_fits(offset, destination.len() as u64, self.size) {
            return false;
        }
        let Ok(mut stream) = self.stream.try_borrow_mut() else {
            return false;
        };
        if stream.seek(SeekFrom::Start(offset)).is_err() {
            return false;
        }
        // 读到文件尾但字节数够，仍然算成功——最后一个样本常常正好贴着尾部。
        stream.read_exact(destination).is_ok()
    }
}

/// 一个样本在文件里的位置，以及它来自哪条轨道的第几个样本。
///
/// `track` 是**源文件里的轨道序号**，不是被接受的轨道的序号——诊断时需要
/// 能指回原始文件。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleReference {
    /// 样本在源里的字节偏移。
    pub offset: u64,
    /// 样本字节数。
    pub size: u32,
    /// 源文件里的轨道序号。
    pub track: usize,
    /// 该轨道内的样本序号。
    pub sample: usize,
}

/// [`find_samples`] 的结果。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SampleIndex {
    /// 所有被接受轨道的样本，按轨道、再按样本顺序排列。
    pub samples: Vec<SampleReference>,
    /// 实际被接受的轨道数。
    pub track_count: usize,
}

const MOOV: u32 = fourcc(b'm', b'o', b'o', b'v');
const TRAK: u32 = fourcc(b't', b'r', b'a', b'k');
const MDIA: u32 = fourcc(b'm', b'd', b'i', b'a');
const MINF: u32 = fourcc(b'm', b'i', b'n', b'f');
const STBL: u32 = fourcc(b's', b't', b'b', b'l');
const STSD: u32 = fourcc(b's', b't', b's', b'd');
const STSZ: u32 = fourcc(b's', b't', b's', b'z');
const STZ2: u32 = fourcc(b's', b't', b'z', b'2');
const STSC: u32 = fourcc(b's', b't', b's', b'c');
const STCO: u32 = fourcc(b's', b't', b'c', b'o');
const CO64: u32 = fourcc(b'c', b'o', b'6', b'4');

fn malformed(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidFormat, message)
}

fn out_of_bounds(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::OutOfBounds, message)
}

fn unsupported(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::Unsupported, message)
}

/// `offset + length` 落在 `capacity` 内，且加法不溢出。
fn range_fits(offset: u64, length: u64, capacity: u64) -> bool {
    offset <= capacity && length <= capacity - offset
}

/// 从 `bytes` 的 `offset` 处读大端 u32；越界返回 `None`。
fn be32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let raw: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u32::from_be_bytes(raw))
}

/// 从 `bytes` 的 `offset` 处读大端 u64；越界返回 `None`。
fn be64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let raw: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u64::from_be_bytes(raw))
}

#[derive(Clone, Copy, Debug)]
struct BoxHeader {
    payload: u64,
    end: u64,
    kind: u32,
}

fn read_box<S: RandomAccessSource + ?Sized>(
    source: &S,
    offset: u64,
    parent_end: u64,
) -> Result<BoxHeader> {
    let mut header = [0_u8; 16];
    if !range_fits(offset, 8, parent_end) || !source.read(offset, &mut header[..8]) {
        return Err(out_of_bounds("ISO BMFF 盒子头被截断"));
    }

    let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let kind = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
    let mut header_size = 8_u64;
    let mut box_size = u64::from(size32);
    if size32 == 1 {
        // 扩展大小：真正的长度在头之后的 8 个字节里。
        if !range_fits(offset, 16, parent_end) || !source.read(offset + 8, &mut header[8..]) {
            return Err(out_of_bounds("扩展的 ISO BMFF 盒子头被截断"));
        }
        header_size = 16;
        box_size = u64::from_be_bytes([
            header[8], header[9], header[10], header[11], header[12], header[13], header[14],
            header[15],
        ]);
    } else if size32 == 0 {
        // 0 表示"一直到父盒子结束"。
        box_size = parent_end - offset;
    }
    if box_size < header_size
        || !range_fits(offset, box_size, parent_end)
        || !range_fits(offset, box_size, source.size())
    {
        return Err(malformed("ISO BMFF 盒子长度无效"));
    }
    Ok(BoxHeader {
        payload: offset + header_size,
        end: offset + box_size,
        kind,
    })
}

fn child_boxes<S: RandomAccessSource + ?Sized>(
    source: &S,
    begin: u64,
    end: u64,
) -> Result<Vec<BoxHeader>> {
    if begin > end || end > source.size() {
        return Err(out_of_bounds("ISO BMFF 子盒子范围落在源之外"));
    }
    let mut output = Vec::new();
    let mut offset = begin;
    while offset < end {
        if end - offset < 8 {
            return Err(malformed("尾部字节不足以构成一个盒子"));
        }
        let value = read_box(source, offset, end)?;
        // 长度为零的盒子会让遍历原地打转。
        if value.end <= offset {
            return Err(malformed("ISO BMFF 子盒子没有推进"));
        }
        output.push(value);
        offset = value.end;
    }
    Ok(output)
}

fn first_box(boxes: &[BoxHeader], kind: u32) -> Option<&BoxHeader> {
    boxes.iter().find(|candidate| candidate.kind == kind)
}

fn box_payload<S: RandomAccessSource + ?Sized>(source: &S, header: &BoxHeader) -> Result<Vec<u8>> {
    let length = header.end - header.payload;
    let Ok(length) = usize::try_from(length) else {
        return Err(out_of_bounds("ISO BMFF 盒子超出本进程可寻址的大小"));
    };
    let mut output = vec![0_u8; length];
    if !output.is_empty() && !source.read(header.payload, &mut output) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::IoError,
            "无法读取 ISO BMFF 盒子内容",
        ));
    }
    Ok(output)
}

fn find_sample_table<S: RandomAccessSource + ?Sized>(
    source: &S,
    track: &BoxHeader,
) -> Result<BoxHeader> {
    // trak → mdia → minf → stbl。缺任何一层都不是可用的轨道。
    let levels = [
        (MDIA, "轨道没有 mdia 盒子"),
        (MINF, "轨道没有 minf 盒子"),
        (STBL, "轨道没有 stbl 盒子"),
    ];
    let mut current = *track;
    for (kind, missing) in levels {
        let children = child_boxes(source, current.payload, current.end)?;
        let Some(found) = first_box(&children, kind) else {
            return Err(malformed(missing));
        };
        current = *found;
    }
    Ok(current)
}

/// 返回被接受的样本条目编号（1 起）。
fn accepted_descriptions<S: RandomAccessSource + ?Sized>(
    source: &S,
    stsd: &BoxHeader,
    accepted_types: &[u32],
) -> Result<BTreeSet<u32>> {
    let payload = box_payload(source, stsd)?;
    if payload.len() < 8 {
        return Err(malformed("stsd 内容被截断"));
    }
    let count = be32_at(&payload, 4).ok_or_else(|| malformed("stsd 内容被截断"))?;
    let mut offset = 8_usize;
    let mut accepted = BTreeSet::new();
    for index in 1..=count {
        let truncated = || malformed("stsd 样本条目被截断");
        if offset > payload.len() || payload.len() - offset < 8 {
            return Err(truncated());
        }
        let entry_size = be32_at(&payload, offset).ok_or_else(truncated)?;
        let entry_type = be32_at(&payload, offset + 4).ok_or_else(truncated)?;
        let entry_size = entry_size as usize;
        if entry_size < 8 || entry_size > payload.len() - offset {
            return Err(malformed("stsd 样本条目长度无效"));
        }
        if accepted_types.contains(&entry_type) {
            accepted.insert(index);
        }
        offset += entry_size;
    }
    Ok(accepted)
}

/// 预留 `count` 个元素的空间；失败时报告内存不足而不是中止进程。
fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut output = Vec::new();
    if output.try_reserve_exact(count).is_err() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InsufficientMemory,
            "ISO BMFF 样本表过大，无法分配",
        ));
    }
    Ok(output)
}

fn sample_sizes<S: RandomAccessSource + ?Sized>(
    source: &S,
    header: &BoxHeader,
) -> Result<Vec<u32>> {
    let payload = box_payload(source, header)?;

    if header.kind == STSZ {
        let truncated = || malformed("stsz 内容被截断");
        if payload.len() < 12 {
            return Err(truncated());
        }
        // 固定长度不为零时数组不存在，所有样本同一大小。
        let fixed_size = be32_at(&payload, 4).ok_or_else(truncated)?;
        let count = be32_at(&payload, 8).ok_or_else(truncated)?;
        let array_truncated = || malformed("stsz 样本长度数组被截断");
        if fixed_size == 0 && u64::from(count) * 4 > (payload.len() - 12) as u64 {
            return Err(array_truncated());
        }
        let mut output = reserved(count as usize)?;
        if fixed_size == 0 {
            for index in 0..count as usize {
                output.push(be32_at(&payload, 12 + index * 4).ok_or_else(array_truncated)?);
            }
        } else {
            output.resize(count as usize, fixed_size);
        }
        return Ok(output);
    }

    if header.kind != STZ2 || payload.len() < 12 {
        return Err(malformed("紧凑样本长度盒子被截断"));
    }
    let array_truncated = || malformed("stz2 样本长度数组被截断");
    let field_size = payload.get(7).copied().ok_or_else(array_truncated)?;
    let count = be32_at(&payload, 8).ok_or_else(array_truncated)?;
    let encoded_size = match field_size {
        4 => u64::from(count).div_ceil(2),
        8 => u64::from(count),
        16 => u64::from(count) * 2,
        _ => return Err(unsupported("stz2 使用了不支持的字段宽度")),
    };
    if encoded_size > (payload.len() - 12) as u64 {
        return Err(array_truncated());
    }
    let mut output = reserved(count as usize)?;
    for index in 0..count as usize {
        let byte = |position: usize| payload.get(position).copied().ok_or_else(array_truncated);
        let value = match field_size {
            4 => {
                let packed = byte(12 + index / 2)?;
                if index & 1 == 0 {
                    u32::from(packed >> 4)
                } else {
                    u32::from(packed & 0x0F)
                }
            }
            8 => u32::from(byte(12 + index)?),
            _ => (u32::from(byte(12 + index * 2)?) << 8) | u32::from(byte(13 + index * 2)?),
        };
        output.push(value);
    }
    Ok(output)
}

#[derive(Clone, Copy, Debug)]
struct SampleToChunk {
    first_chunk: u32,
    samples_per_chunk: u32,
    description: u32,
}

fn sample_to_chunk<S: RandomAccessSource + ?Sized>(
    source: &S,
    stsc: &BoxHeader,
) -> Result<Vec<SampleToChunk>> {
    let payload = box_payload(source, stsc)?;
    if payload.len() < 8 {
        return Err(malformed("stsc 内容被截断"));
    }
    let array_truncated = || malformed("stsc 条目数组被截断");
    let count = be32_at(&payload, 4).ok_or_else(array_truncated)?;
    if u64::from(count) * 12 > (payload.len() - 8) as u64 {
        return Err(array_truncated());
    }
    let mut output: Vec<SampleToChunk> = reserved(count as usize)?;
    for index in 0..count as usize {
        let entry = 8 + index * 12;
        let value = SampleToChunk {
            first_chunk: be32_at(&payload, entry).ok_or_else(array_truncated)?,
            samples_per_chunk: be32_at(&payload, entry + 4).ok_or_else(array_truncated)?,
            description: be32_at(&payload, entry + 8).ok_or_else(array_truncated)?,
        };
        // 条目必须严格递增：不递增的表会让下面的遍历读到错误的分组。
        let not_increasing = output
            .last()
            .is_some_and(|previous| value.first_chunk <= previous.first_chunk);
        if value.first_chunk == 0
            || value.samples_per_chunk == 0
            || value.description == 0
            || not_increasing
        {
            return Err(malformed("stsc 条目无效或未按 chunk 递增"));
        }
        output.push(value);
    }
    if output.first().is_none_or(|first| first.first_chunk != 1) {
        return Err(malformed("stsc 没有描述第一个 chunk"));
    }
    Ok(output)
}

fn chunk_offsets<S: RandomAccessSource + ?Sized>(
    source: &S,
    header: &BoxHeader,
) -> Result<Vec<u64>> {
    let payload = box_payload(source, header)?;
    if payload.len() < 8 {
        return Err(malformed("chunk 偏移盒子被截断"));
    }
    let array_truncated = || malformed("chunk 偏移数组被截断");
    let count = be32_at(&payload, 4).ok_or_else(array_truncated)?;
    let width: usize = if header.kind == CO64 { 8 } else { 4 };
    if u64::from(count) * width as u64 > (payload.len() - 8) as u64 {
        return Err(array_truncated());
    }
    let mut output = reserved(count as usize)?;
    for index in 0..count as usize {
        let entry = 8 + index * width;
        let value = if width == 8 {
            be64_at(&payload, entry)
        } else {
            be32_at(&payload, entry).map(u64::from)
        };
        output.push(value.ok_or_else(array_truncated)?);
    }
    Ok(output)
}

fn references_for_track<S: RandomAccessSource + ?Sized>(
    source: &S,
    stbl: &BoxHeader,
    track_index: usize,
    accepted_types: &[u32],
) -> Result<Vec<SampleReference>> {
    let children = child_boxes(source, stbl.payload, stbl.end)?;

    let stsd = first_box(&children, STSD);
    let stsz = first_box(&children, STSZ).or_else(|| first_box(&children, STZ2));
    let stsc = first_box(&children, STSC);
    let offsets = first_box(&children, STCO).or_else(|| first_box(&children, CO64));

    // 没有 stsd 的轨道不是"损坏"，只是不是我们要的轨道。
    let Some(stsd) = stsd else {
        return Ok(Vec::new());
    };
    let descriptions = accepted_descriptions(source, stsd, accepted_types)?;
    if descriptions.is_empty() {
        return Ok(Vec::new());
    }

    // 到这里已经确定是要找的轨道，缺表就是真的不支持了。
    let (Some(stsz), Some(stsc), Some(offsets)) = (stsz, stsc, offsets) else {
        return Err(unsupported("目标轨道没有经典样本表"));
    };

    let sizes = sample_sizes(source, stsz)?;
    let mapping = sample_to_chunk(source, stsc)?;
    let chunks = chunk_offsets(source, offsets)?;

    let mut output = Vec::new();
    let mut sample_index = 0_usize;
    let mut mapping_index = 0_usize;
    for (chunk_index, &chunk_offset) in chunks.iter().enumerate() {
        let one_based_chunk = (chunk_index + 1) as u32;
        while mapping
            .get(mapping_index + 1)
            .is_some_and(|next| next.first_chunk <= one_based_chunk)
        {
            mapping_index += 1;
        }
        // sample_to_chunk 保证 mapping 非空，且 mapping_index 只在下一项存在时推进。
        let Some(entry) = mapping.get(mapping_index) else {
            return Err(malformed("stsc 没有描述第一个 chunk"));
        };
        let mut sample_offset = chunk_offset;
        for _ in 0..entry.samples_per_chunk {
            let Some(&size) = sizes.get(sample_index) else {
                return Err(malformed("stsc 描述的样本数多于 stsz"));
            };
            if !range_fits(sample_offset, u64::from(size), source.size()) {
                return Err(out_of_bounds("样本落在媒体文件之外"));
            }
            if descriptions.contains(&entry.description) {
                output.push(SampleReference {
                    offset: sample_offset,
                    size,
                    track: track_index,
                    sample: sample_index,
                });
            }
            let Some(next) = sample_offset.checked_add(u64::from(size)) else {
                return Err(out_of_bounds("样本偏移溢出"));
            };
            sample_offset = next;
            sample_index += 1;
        }
    }
    // 少于 stsz 说明表不自洽；这会让后面的样本序号与时间轴错位。
    if sample_index != sizes.len() {
        return Err(malformed("stsc 描述的样本数少于 stsz"));
    }
    Ok(output)
}

/// 找出所有 stsd 样本条目类型落在 `accepted_types` 里的轨道，返回它们的样本。
///
/// `max_tracks` 限制接受多少条这样的轨道；超出的被忽略而不是报错——多出来的
/// 轨道通常是同一份数据的另一种封装，取前几条与参考实现一致。
///
/// # Errors
///
/// 盒子树或样本表损坏时返回 [`ErrorCode::InvalidFormat`] 或
/// [`ErrorCode::OutOfBounds`]；目标轨道没有经典样本表、或文件里没有任何目标
/// 类型的轨道时返回 [`ErrorCode::Unsupported`]；读取失败时返回
/// [`ErrorCode::IoError`]。
pub fn find_samples<S: RandomAccessSource + ?Sized>(
    source: &S,
    accepted_types: &[u32],
    max_tracks: usize,
) -> Result<SampleIndex> {
    let top_level = child_boxes(source, 0, source.size())?;

    let mut index = SampleIndex::default();
    let mut source_track_index = 0_usize;
    for top in top_level.iter().filter(|candidate| candidate.kind == MOOV) {
        let moov_children = child_boxes(source, top.payload, top.end)?;
        for track in moov_children
            .iter()
            .filter(|candidate| candidate.kind == TRAK)
        {
            let Ok(stbl) = find_sample_table(source, track) else {
                // 结构不完整的轨道跳过，但序号仍然推进：诊断要能指回
                // 原始文件里的第几条轨道。
                source_track_index += 1;
                continue;
            };
            let references =
                references_for_track(source, &stbl, source_track_index, accepted_types)?;
            if !references.is_empty() && index.track_count < max_tracks {
                index.track_count += 1;
                index.samples.extend(references);
            }
            source_track_index += 1;
        }
    }
    if index.track_count == 0 {
        return Err(unsupported("文件里没有目标类型的轨道"));
    }
    Ok(index)
}

/// 按引用读出样本字节。
///
/// # Errors
///
/// 引用落在源之外或读取失败时返回 [`ErrorCode::IoError`]。
pub fn read_sample<S: RandomAccessSource + ?Sized>(
    source: &S,
    reference: &SampleReference,
) -> Result<Vec<u8>> {
    let mut bytes = vec![0_u8; reference.size as usize];
    if !bytes.is_empty() && !source.read(reference.offset, &mut bytes) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::IoError,
            "无法读取样本内容",
        ));
    }
    Ok(bytes)
}

/// Identify classic audio tracks whose presentation times follow sample order.
/// An unknown layout, fragmented movie, composition offsets or complex edit
/// list cannot certify an early stop while trimming audio.
/// # Errors
/// Returns an error if a required box cannot be read.
pub fn ordered_audio_tracks(source: &impl RandomAccessSource) -> Result<Vec<u32>> {
    let tag = u32::from_be_bytes;
    let top = child_boxes(source, 0, source.size())?;
    let movies: Vec<_> = top.iter().filter(|b| b.kind == MOOV).collect();
    let [movie] = movies.as_slice() else {
        return Ok(Vec::new());
    };
    let children = child_boxes(source, movie.payload, movie.end)?;
    if first_box(&top, tag(*b"moof")).is_some() || first_box(&children, tag(*b"mvex")).is_some() {
        return Ok(Vec::new());
    }
    let mut ids = Vec::new();
    for track in children.iter().filter(|b| b.kind == TRAK) {
        let boxes = child_boxes(source, track.payload, track.end)?;
        let Some(mdia) = first_box(&boxes, MDIA) else {
            continue;
        };
        let media = child_boxes(source, mdia.payload, mdia.end)?;
        let Some(handler) = first_box(&media, tag(*b"hdlr")) else {
            continue;
        };
        let mut h = [0; 12];
        if handler.end - handler.payload < 12
            || !source.read(handler.payload, &mut h)
            || &h[8..] != b"soun"
        {
            continue;
        }
        let stbl = find_sample_table(source, track)?;
        let st = child_boxes(source, stbl.payload, stbl.end)?;
        if first_box(&st, tag(*b"ctts")).is_some() {
            continue;
        }
        let Some(stts) = first_box(&st, tag(*b"stts")) else {
            continue;
        };
        let mut timing = [0u8; 8];
        if stts.end - stts.payload < 8
            || !source.read(stts.payload, &mut timing)
            || timing[..4] != [0; 4]
        {
            continue;
        }
        let count = u64::from(be32_at(&timing, 4).unwrap_or(0));
        if count == 0
            || stts.end - stts.payload != 8 + 8 * count
            || !(0..count).all(|i| {
                source.read(stts.payload + 8 + 8 * i, &mut timing)
                    && be32_at(&timing, 0).is_some_and(|n| n > 0)
                    && be32_at(&timing, 4).is_some_and(|n| n > 0 && n <= i32::MAX as u32)
            })
        {
            continue;
        }
        if let Some(edts) = first_box(&boxes, tag(*b"edts")) {
            let edits = child_boxes(source, edts.payload, edts.end)?;
            let Some(elst) = first_box(&edits, tag(*b"elst")) else {
                continue;
            };
            // Only a single forward, unit-rate edit. Other valid files use the EOF scan.
            let mut e = [0u8; 20];
            if elst.end - elst.payload != 20
                || !source.read(elst.payload, &mut e)
                || e[..8] != [0, 0, 0, 0, 0, 0, 0, 1]
                || e[12] & 0x80 != 0
                || e[16..] != [0, 1, 0, 0]
            {
                continue;
            }
        }
        let Some(header) = first_box(&boxes, tag(*b"tkhd")) else {
            continue;
        };
        let mut tk = [0u8; 24];
        if header.end - header.payload >= 24 && source.read(header.payload, &mut tk) {
            let offset = match tk[0] {
                0 => 12,
                1 => 20,
                _ => continue,
            };
            if let Some(id) = be32_at(&tk, offset) {
                ids.push(id);
            }
        }
    }
    Ok(ids)
}

/// Google / ISO BMFF Spherical Video V2 (`sv3d`) 或 XMP `GPano` 声明的球面投影类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SphericalProjection {
    /// 2:1 等距柱状投影（`equi` 或 `GPano:ProjectionType="equirectangular"`）。
    Equirectangular,
    /// 立方体贴图（`cbmp`）。
    Cubemap,
    /// 自定义网格（`mshp`）。
    Mesh,
}

/// 容器内检测到的球面全景视频元数据摘要。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SphericalMetadata {
    /// 是否显式携带 `sv3d` 或 `GSpherical` / `GPano` 全景标签。
    pub is_spherical: bool,
    /// 球面投影类型。
    pub projection: Option<SphericalProjection>,
    /// `st3d` 立体模式（`0 = 单声道/单目 2D`, `1 = 上下`, `2 = 左右`）。
    pub stereo_mode: Option<u8>,
}

const SV3D: u32 = fourcc(b's', b'v', b'3', b'd');
const ST3D: u32 = fourcc(b's', b't', b'3', b'd');
const PROJ: u32 = fourcc(b'p', b'r', b'o', b'j');
const EQUI: u32 = fourcc(b'e', b'q', b'u', b'i');
const CBMP: u32 = fourcc(b'c', b'b', b'm', b'p');
const MSHP: u32 = fourcc(b'm', b's', b'h', b'p');
const UUID_BOX: u32 = fourcc(b'u', b'u', b'i', b'd');
const UDTA: u32 = fourcc(b'u', b'd', b't', b'a');

const GSPHERICAL_UUID: [u8; 16] = [
    0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd,
];

fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn scan_xmp_spherical(bytes: &[u8], out: &mut SphericalMetadata) {
    if contains_ascii_case_insensitive(bytes, b"equirectangular")
        || contains_ascii_case_insensitive(bytes, b"GSpherical:Spherical")
        || contains_ascii_case_insensitive(bytes, b"GPano:UsePanoramaViewer")
    {
        out.is_spherical = true;
        if out.projection.is_none() && contains_ascii_case_insensitive(bytes, b"equirectangular") {
            out.projection = Some(SphericalProjection::Equirectangular);
        }
    }
}

/// 扫描 ISO BMFF 容器中的 Spherical Video V2 (`sv3d` / `st3d`) 与 XMP `GSpherical` / `GPano` 标签。
///
/// 遇到非标准或截断的扩展盒子时静默跳过而不报错，供上层快速识别已拼接的全景 `.MP4` / `.MOV`。
#[must_use]
pub fn detect_spherical_metadata<S: RandomAccessSource + ?Sized>(source: &S) -> SphericalMetadata {
    let mut out = SphericalMetadata::default();
    let Ok(top_level) = child_boxes(source, 0, source.size()) else {
        return out;
    };

    for top in &top_level {
        if top.kind == UUID_BOX && top.end - top.payload <= 256 * 1024 {
            if let Ok(payload) = box_payload(source, top) {
                if payload.len() >= 16 && payload[..16] == GSPHERICAL_UUID {
                    out.is_spherical = true;
                }
                scan_xmp_spherical(&payload, &mut out);
            }
        } else if top.kind == MOOV {
            let Ok(moov_children) = child_boxes(source, top.payload, top.end) else {
                continue;
            };
            for mc in &moov_children {
                if (mc.kind == UDTA || mc.kind == UUID_BOX) && mc.end - mc.payload <= 256 * 1024 {
                    if let Ok(payload) = box_payload(source, mc) {
                        scan_xmp_spherical(&payload, &mut out);
                    }
                } else if mc.kind == TRAK {
                    if let Ok(trak_children) = child_boxes(source, mc.payload, mc.end) {
                        for tc in &trak_children {
                            if tc.kind == UUID_BOX && tc.end - tc.payload <= 256 * 1024 {
                                if let Ok(payload) = box_payload(source, tc) {
                                    if payload.len() >= 16 && payload[..16] == GSPHERICAL_UUID {
                                        out.is_spherical = true;
                                    }
                                    scan_xmp_spherical(&payload, &mut out);
                                }
                            }
                        }
                    }
                    let Ok(stbl) = find_sample_table(source, mc) else {
                        continue;
                    };
                    let Ok(stbl_children) = child_boxes(source, stbl.payload, stbl.end) else {
                        continue;
                    };
                    let Some(stsd) = first_box(&stbl_children, STSD) else {
                        continue;
                    };
                    if stsd.end - stsd.payload < 16 || stsd.end - stsd.payload > 512 * 1024 {
                        continue;
                    }
                    let Ok(payload) = box_payload(source, stsd) else {
                        continue;
                    };
                    let Some(entry_count) = be32_at(&payload, 4) else {
                        continue;
                    };
                    let mut offset = 8_usize;
                    for _ in 0..entry_count {
                        let Some(entry_size) = be32_at(&payload, offset).map(|v| v as usize) else {
                            break;
                        };
                        if entry_size < 86 || offset + entry_size > payload.len() {
                            break;
                        }
                        // VisualSampleEntry 固定头部为 86 字节（8 字节 BoxHeader + 78 字节视觉头），其后为扩展子盒子。
                        let ext_slice = &payload[offset + 86..offset + entry_size];
                        let mem = MemorySource::new(ext_slice);
                        if let Ok(ext_boxes) = child_boxes(&mem, 0, mem.size()) {
                            for ext in &ext_boxes {
                                if ext.kind == ST3D && ext.end - ext.payload >= 5 {
                                    if let Ok(b) = box_payload(&mem, ext) {
                                        out.stereo_mode = b.get(4).copied();
                                    }
                                } else if ext.kind == SV3D {
                                    out.is_spherical = true;
                                    if let Ok(sv_children) =
                                        child_boxes(&mem, ext.payload, ext.end)
                                    {
                                        if let Some(proj) = first_box(&sv_children, PROJ) {
                                            if let Ok(proj_children) =
                                                child_boxes(&mem, proj.payload, proj.end)
                                            {
                                                for pc in &proj_children {
                                                    match pc.kind {
                                                        EQUI => {
                                                            out.projection = Some(
                                                                SphericalProjection::Equirectangular,
                                                            );
                                                        }
                                                        CBMP => {
                                                            out.projection =
                                                                Some(SphericalProjection::Cubemap);
                                                        }
                                                        MSHP => {
                                                            out.projection =
                                                                Some(SphericalProjection::Mesh);
                                                        }
                                                        _ => {}
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        offset += entry_size;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    fn atom(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut bytes = ((data.len() + 8) as u32).to_be_bytes().to_vec();
        bytes.extend(tag);
        bytes.extend(data);
        bytes
    }
    fn tracks(extra_table: &[u8], extra_track: &[u8], extra_movie: &[u8], delta: u32) -> Vec<u32> {
        let mut timing = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 10];
        timing.extend(delta.to_be_bytes());
        let mut table = atom(b"stts", &timing);
        table.extend(extra_table);
        let mut handler = vec![0; 8];
        handler.extend(b"soun");
        let mut media = atom(b"hdlr", &handler);
        media.extend(atom(b"minf", &atom(b"stbl", &table)));
        let mut header = vec![0; 24];
        header[15] = 7;
        let mut track = atom(b"tkhd", &header);
        track.extend(atom(b"mdia", &media));
        track.extend(extra_track);
        let mut movie = atom(b"trak", &track);
        movie.extend(extra_movie);
        ordered_audio_tracks(&MemorySource::new(&atom(b"moov", &movie))).unwrap()
    }
    #[test]
    fn accepts_only_ordered_classic_audio() {
        assert_eq!(tracks(&[], &[], &[], 1024), vec![7]);
        assert!(tracks(&atom(b"ctts", &[]), &[], &[], 1024).is_empty());
        assert!(tracks(&[], &[], &atom(b"mvex", &[]), 1024).is_empty());
        assert!(tracks(&[], &[], &[], u32::MAX).is_empty());
        let mut edit = vec![0; 20];
        edit[7] = 1;
        edit[17] = 1;
        assert_eq!(
            tracks(&[], &atom(b"edts", &atom(b"elst", &edit)), &[], 1024),
            vec![7]
        );
        edit[7] = 2;
        assert!(tracks(&[], &atom(b"edts", &atom(b"elst", &edit)), &[], 1024).is_empty());
    }
}
