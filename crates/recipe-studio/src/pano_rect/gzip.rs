// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PanoRect` 遮罩文件用的 gzip 解码（RFC 1951 / RFC 1952）。
//!
//! C++ 用 zlib 的 `gzopen` / `gzread` 读遮罩。工作区没有 zlib 依赖，这里按 `gzread`
//! 的可观察行为写一份纯 Rust 实现，只服务于遮罩加载：
//!
//! - 文件不以 gzip 魔数开头时按原样读取（zlib 的透明读取）；
//! - 一个成员结束后，紧跟的若是新的 gzip 魔数就继续解下一个成员，否则把剩余字节当作
//!   尾随垃圾忽略；
//! - 每个成员的 CRC32 与 ISIZE 都要核对，头部的 FHCRC 也核对；
//! - 错误信息沿用 zlib 的措辞，便于与 C++ 的诊断对照。
//!
//! 解码结果不会超过调用方给出的上限：超出时立刻报告"还有更多数据"，不会为一个损坏或
//! 被替换的文件分配任意大的内存。

/// 解码在哪一步停下。
pub(super) enum Outcome {
    /// 所有成员都完整解完且校验通过。
    Complete(Vec<u8>),
    /// 解出的数据超过了上限。
    Overflow,
    /// 解码失败；携带失败前已产生的字节数与 zlib 风格的消息。
    Failed {
        produced: usize,
        message: &'static str,
    },
}

/// 输入在流结束前耗尽。
pub(super) const END_OF_FILE: &str = "unexpected end of file";

/// CRC-32（IEEE 802.3，反射多项式 0xEDB88320）。
struct Crc32 {
    table: [u32; 256],
}

impl Crc32 {
    fn new() -> Self {
        let mut table = [0_u32; 256];
        for (index, entry) in (0_u32..).zip(table.iter_mut()) {
            let mut value = index;
            for _ in 0..8 {
                value = if value & 1 != 0 {
                    0xedb8_8320 ^ (value >> 1)
                } else {
                    value >> 1
                };
            }
            *entry = value;
        }
        Self { table }
    }

    fn update(&self, crc: u32, bytes: &[u8]) -> u32 {
        let mut value = !crc;
        for &byte in bytes {
            value = self.table[((value ^ u32::from(byte)) & 0xff) as usize] ^ (value >> 8);
        }
        !value
    }
}

/// 小端位读取器。
struct Bits<'a> {
    input: &'a [u8],
    position: usize,
    buffer: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    const fn new(input: &'a [u8], position: usize) -> Self {
        Self {
            input,
            position,
            buffer: 0,
            count: 0,
        }
    }

    fn need(&mut self, bits: u32) -> Result<(), &'static str> {
        while self.count < bits {
            let Some(&byte) = self.input.get(self.position) else {
                return Err(END_OF_FILE);
            };
            self.position += 1;
            self.buffer |= u64::from(byte) << self.count;
            self.count += 8;
        }
        Ok(())
    }

    fn take(&mut self, bits: u32) -> Result<u32, &'static str> {
        if bits == 0 {
            return Ok(0);
        }
        self.need(bits)?;
        let value = (self.buffer & ((1_u64 << bits) - 1)) as u32;
        self.buffer >>= bits;
        self.count -= bits;
        Ok(value)
    }

    /// 丢弃不足一字节的位，回到字节边界。
    fn align(&mut self) {
        let drop = self.count % 8;
        self.buffer >>= drop;
        self.count -= drop;
    }

    /// 读取对齐后的下一个字节（先消耗缓冲中的整字节）。
    fn byte(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(8)? as u8)
    }

    /// 已经完整消耗的输入字节位置（缓冲中的整字节退回）。
    const fn consumed(&self) -> usize {
        self.position - (self.count / 8) as usize
    }
}

/// 规范 Huffman 码：按长度计数与按码序排列的符号。
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableKind {
    Codes,
    Lengths,
    Distances,
}

impl Huffman {
    /// 按 zlib `inflate_table` 的规则建表：超额订阅一律拒绝；不完整的码只在
    /// 字面量/距离表且只有一个长度为 1 的码时允许；全空的表允许建，但解码时会失败。
    fn new(lengths: &[u8], kind: TableKind) -> Option<Self> {
        let mut counts = [0_u16; 16];
        for &length in lengths {
            counts[usize::from(length)] += 1;
        }
        let max = (1..16)
            .rev()
            .find(|&length| counts[length] != 0)
            .unwrap_or(0);
        let mut offsets = [0_u16; 16];
        if max != 0 {
            let mut left: i32 = 1;
            for &count in &counts[1..16] {
                left <<= 1;
                left -= i32::from(count);
                if left < 0 {
                    return None;
                }
            }
            if left > 0 && (kind == TableKind::Codes || max != 1) {
                return None;
            }
        }
        counts[0] = 0;
        for length in 1..16 {
            offsets[length] = offsets[length - 1] + counts[length - 1];
        }
        let mut symbols = vec![0_u16; lengths.len()];
        for (symbol, &length) in (0_u16..).zip(lengths) {
            if length != 0 {
                let slot = &mut offsets[usize::from(length)];
                symbols[usize::from(*slot)] = symbol;
                *slot += 1;
            }
        }
        Some(Self { counts, symbols })
    }

    /// 逐位解码一个符号。码表里没有的码返回 `None`。
    fn decode(&self, bits: &mut Bits<'_>) -> Result<Option<u16>, &'static str> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for length in 1..16 {
            code |= bits.take(1)? as i32;
            let count = i32::from(self.counts[length]);
            if code - count < first {
                return Ok(self.symbols.get((index + (code - first)) as usize).copied());
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Ok(None)
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// 一次解码的输出端：只接受到 `limit` 为止。
struct Sink {
    output: Vec<u8>,
    member_start: usize,
    limit: usize,
}

enum Stop {
    Error(&'static str),
    Overflow,
}

impl From<&'static str> for Stop {
    fn from(message: &'static str) -> Self {
        Self::Error(message)
    }
}

impl Sink {
    fn push(&mut self, byte: u8) -> Result<(), Stop> {
        if self.output.len() >= self.limit {
            return Err(Stop::Overflow);
        }
        self.output.push(byte);
        Ok(())
    }

    fn copy(&mut self, distance: usize, length: usize) -> Result<(), Stop> {
        // 距离只能回指本成员已产生的数据；zlib 的窗口不跨成员。
        if distance > self.output.len() - self.member_start {
            return Err(Stop::Error("invalid distance too far back"));
        }
        for _ in 0..length {
            let byte = self.output[self.output.len() - distance];
            self.push(byte)?;
        }
        Ok(())
    }
}

fn fixed_tables() -> Option<(Huffman, Huffman)> {
    let mut lengths = [0_u8; 288];
    lengths[..144].fill(8);
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    lengths[280..].fill(8);
    let literal = Huffman::new(&lengths, TableKind::Lengths)?;
    let distance = Huffman::new(&[5_u8; 32], TableKind::Distances)?;
    Some((literal, distance))
}

fn dynamic_tables(bits: &mut Bits<'_>) -> Result<(Huffman, Huffman), Stop> {
    let literal_count = bits.take(5)? as usize + 257;
    let distance_count = bits.take(5)? as usize + 1;
    let code_count = bits.take(4)? as usize + 4;
    if literal_count > 286 || distance_count > 30 {
        return Err(Stop::Error("too many length or distance symbols"));
    }
    let mut code_lengths = [0_u8; 19];
    for &slot in CODE_LENGTH_ORDER.iter().take(code_count) {
        code_lengths[slot] = bits.take(3)? as u8;
    }
    let Some(codes) = Huffman::new(&code_lengths, TableKind::Codes) else {
        return Err(Stop::Error("invalid code lengths set"));
    };
    let total = literal_count + distance_count;
    let mut lengths = vec![0_u8; total];
    let mut index = 0;
    while index < total {
        let Some(symbol) = codes.decode(bits)? else {
            return Err(Stop::Error("invalid code lengths set"));
        };
        if symbol < 16 {
            lengths[index] = symbol as u8;
            index += 1;
            continue;
        }
        let (value, repeat) = match symbol {
            16 => {
                if index == 0 {
                    return Err(Stop::Error("invalid bit length repeat"));
                }
                (lengths[index - 1], 3 + bits.take(2)? as usize)
            }
            17 => (0, 3 + bits.take(3)? as usize),
            _ => (0, 11 + bits.take(7)? as usize),
        };
        if index + repeat > total {
            return Err(Stop::Error("invalid bit length repeat"));
        }
        lengths[index..index + repeat].fill(value);
        index += repeat;
    }
    if lengths[256] == 0 {
        return Err(Stop::Error("invalid code -- missing end-of-block"));
    }
    let Some(literal) = Huffman::new(&lengths[..literal_count], TableKind::Lengths) else {
        return Err(Stop::Error("invalid literal/lengths set"));
    };
    let Some(distance) = Huffman::new(&lengths[literal_count..], TableKind::Distances) else {
        return Err(Stop::Error("invalid distances set"));
    };
    Ok((literal, distance))
}

fn inflate_block(
    bits: &mut Bits<'_>,
    sink: &mut Sink,
    literal: &Huffman,
    distance: &Huffman,
) -> Result<(), Stop> {
    loop {
        let Some(symbol) = literal.decode(bits)? else {
            return Err(Stop::Error("invalid literal/length code"));
        };
        if symbol < 256 {
            sink.push(symbol as u8)?;
            continue;
        }
        if symbol == 256 {
            return Ok(());
        }
        let slot = usize::from(symbol - 257);
        if slot >= LENGTH_BASE.len() {
            return Err(Stop::Error("invalid literal/length code"));
        }
        let length =
            usize::from(LENGTH_BASE[slot]) + bits.take(u32::from(LENGTH_EXTRA[slot]))? as usize;
        let Some(code) = distance.decode(bits)? else {
            return Err(Stop::Error("invalid distance code"));
        };
        let code = usize::from(code);
        if code >= DISTANCE_BASE.len() {
            return Err(Stop::Error("invalid distance code"));
        }
        let offset =
            usize::from(DISTANCE_BASE[code]) + bits.take(u32::from(DISTANCE_EXTRA[code]))? as usize;
        sink.copy(offset, length)?;
    }
}

/// 解一个 deflate 流，返回流结束后的字节位置。
fn inflate(input: &[u8], start: usize, sink: &mut Sink) -> Result<usize, Stop> {
    let mut bits = Bits::new(input, start);
    loop {
        let last = bits.take(1)?;
        match bits.take(2)? {
            0 => {
                bits.align();
                let length = bits.take(16)?;
                let complement = bits.take(16)?;
                if length != (!complement & 0xffff) {
                    return Err(Stop::Error("invalid stored block lengths"));
                }
                for _ in 0..length {
                    let byte = bits.byte()?;
                    sink.push(byte)?;
                }
            }
            1 => {
                let Some((literal, distance)) = fixed_tables() else {
                    return Err(Stop::Error("invalid literal/lengths set"));
                };
                inflate_block(&mut bits, sink, &literal, &distance)?;
            }
            2 => {
                let (literal, distance) = dynamic_tables(&mut bits)?;
                inflate_block(&mut bits, sink, &literal, &distance)?;
            }
            _ => return Err(Stop::Error("invalid block type")),
        }
        if last != 0 {
            bits.align();
            return Ok(bits.consumed());
        }
    }
}

fn read_u8(input: &[u8], position: &mut usize) -> Result<u8, Stop> {
    let Some(&byte) = input.get(*position) else {
        return Err(Stop::Error(END_OF_FILE));
    };
    *position += 1;
    Ok(byte)
}

fn read_u16(input: &[u8], position: &mut usize) -> Result<u16, Stop> {
    let low = read_u8(input, position)?;
    let high = read_u8(input, position)?;
    Ok(u16::from_le_bytes([low, high]))
}

fn read_u32(input: &[u8], position: &mut usize) -> Result<u32, Stop> {
    let low = read_u16(input, position)?;
    let high = read_u16(input, position)?;
    Ok(u32::from(low) | (u32::from(high) << 16))
}

/// 解析 gzip 成员头，返回 deflate 数据的起点。
fn member_header(input: &[u8], start: usize, crc: &Crc32) -> Result<usize, Stop> {
    let mut position = start + 2;
    if read_u8(input, &mut position)? != 8 {
        return Err(Stop::Error("unknown compression method"));
    }
    let flags = read_u8(input, &mut position)?;
    if flags & 0xe0 != 0 {
        return Err(Stop::Error("unknown header flags set"));
    }
    // MTIME、XFL、OS。
    for _ in 0..6 {
        read_u8(input, &mut position)?;
    }
    if flags & 0x04 != 0 {
        let length = usize::from(read_u16(input, &mut position)?);
        for _ in 0..length {
            read_u8(input, &mut position)?;
        }
    }
    for flag in [0x08_u8, 0x10] {
        if flags & flag != 0 {
            while read_u8(input, &mut position)? != 0 {}
        }
    }
    if flags & 0x02 != 0 {
        let expected = crc.update(0, &input[start..position]) & 0xffff;
        if u32::from(read_u16(input, &mut position)?) != expected {
            return Err(Stop::Error("header crc mismatch"));
        }
    }
    Ok(position)
}

/// 按 `gzread` 的语义解码整个文件，最多产生 `limit` 字节。
pub(super) fn decode(input: &[u8], limit: usize) -> Outcome {
    // 不是 gzip 的文件按原样读取。只有一个字节的文件同样按原样处理：zlib 至少要看到
    // 两个字节才认定是 gzip。
    if !(input.len() > 1 && input[0] == 0x1f && input[1] == 0x8b) {
        if input.len() > limit {
            return Outcome::Overflow;
        }
        return Outcome::Complete(input.to_vec());
    }
    let crc = Crc32::new();
    let mut sink = Sink {
        output: Vec::with_capacity(limit),
        member_start: 0,
        limit,
    };
    let mut position = 0;
    loop {
        sink.member_start = sink.output.len();
        let result = member_header(input, position, &crc)
            .and_then(|start| inflate(input, start, &mut sink))
            .and_then(|end| {
                let mut trailer = end;
                let expected_crc = read_u32(input, &mut trailer)?;
                let expected_size = read_u32(input, &mut trailer)?;
                let member = &sink.output[sink.member_start..];
                if crc.update(0, member) != expected_crc {
                    return Err(Stop::Error("incorrect data check"));
                }
                if (member.len() & 0xffff_ffff) as u32 != expected_size {
                    return Err(Stop::Error("incorrect length check"));
                }
                Ok(trailer)
            });
        match result {
            Ok(next) => position = next,
            Err(Stop::Overflow) => return Outcome::Overflow,
            Err(Stop::Error(message)) => {
                return Outcome::Failed {
                    produced: sink.output.len(),
                    message,
                };
            }
        }
        // 下一个成员必须以魔数开头；否则剩余字节是尾随垃圾，忽略。
        let next_is_member =
            input.len() > position + 1 && input[position] == 0x1f && input[position + 1] == 0x8b;
        if !next_is_member {
            return Outcome::Complete(sink.output);
        }
    }
}
