//! Verify the three ZIP32 members emitted by this exporter in a single
//! forward pass. No extraction, path resolution or archive-sized buffers.
//! The model consumer is bounded by the expected scene, even if the ZIP
//! advertises an unreasonable length or compression ratio.
use super::{CONTENT_TYPES_XML, RELS_XML};
use flate2::{Decompress, FlushDecompress, Status};
use std::io::{self, BufRead, BufReader, Error, ErrorKind, Read, Take};

pub(super) fn invalid(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

pub(super) fn expect(input: &mut dyn BufRead, mut expected: &[u8], label: &str) -> io::Result<()> {
    while !expected.is_empty() {
        let b = input.fill_buf()?;
        let n = b.len().min(expected.len());
        if n == 0 || b[..n] != expected[..n] {
            return Err(invalid(format!("missing or inconsistent {label}")));
        }
        input.consume(n);
        expected = &expected[n..];
    }
    Ok(())
}

fn word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
}

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

// Require a DEFLATE end marker as well as the declared sizes and CRC.
// A short final block can otherwise look like an ordinary EOF.
struct CheckedStream<R> {
    input: Take<R>,
    codec: Decompress,
    crc: crc32fast::Hasher,
    length: u64,
    finished: bool,
}

impl<R: BufRead> Read for CheckedStream<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.finished || dst.is_empty() {
            return Ok(0);
        }
        loop {
            let data = self.input.fill_buf()?;
            let (i, o) = (self.codec.total_in(), self.codec.total_out());
            let status = self.codec.decompress(data, dst, FlushDecompress::None)?;
            let consumed = (self.codec.total_in() - i) as usize;
            let n = (self.codec.total_out() - o) as usize;
            self.input.consume(consumed);
            if self.codec.total_out() > self.length {
                return Err(invalid("ZIP member exceeds its declared size"));
            }
            self.finished = status == Status::StreamEnd;
            if n != 0 || self.finished {
                self.crc.update(&dst[..n]);
                return Ok(n);
            }
            if consumed == 0 {
                return Err(invalid("truncated ZIP member"));
            }
        }
    }
}

struct Entry {
    name: &'static str,
    local: [u8; 30],
    offset: u64,
}

fn member<T>(
    input: &mut impl BufRead,
    entries: &mut Vec<Entry>,
    offset: &mut u64,
    name: &'static str,
    check: impl FnOnce(&mut dyn BufRead) -> io::Result<T>,
) -> io::Result<T> {
    let mut local = [0; 30];
    input.read_exact(&mut local)?;
    if &local[..4] != b"PK\x03\x04"
        || word(&local, 4) != 20
        || word(&local, 6) != 0
        || word(&local, 8) != 8
        || word(&local, 26) as usize != name.len()
        || word(&local, 28) != 0
    {
        return Err(invalid(format!("invalid local ZIP header for {name}")));
    }
    expect(input, name.as_bytes(), "ZIP member name")?;
    let compressed = dword(&local, 18) as u64;
    let length = dword(&local, 22) as u64;
    let mut stream = BufReader::with_capacity(
        128 * 1024,
        CheckedStream {
            input: input.take(compressed),
            codec: Decompress::new(false),
            crc: crc32fast::Hasher::new(),
            length,
            finished: false,
        },
    );
    let report = check(&mut stream)?;
    if !stream.fill_buf()?.is_empty() {
        return Err(invalid(format!("extra data in {name}")));
    }
    let s = stream.into_inner();
    if !s.finished || s.input.limit() != 0 || s.codec.total_out() != length || s.crc.finalize() != dword(&local, 14) {
        return Err(invalid(format!("invalid size or CRC in {name}")));
    }
    entries.push(Entry {
        name,
        local,
        offset: *offset,
    });
    *offset += (local.len() + name.len()) as u64 + compressed;
    Ok(report)
}

pub(super) fn verify<T>(
    mut input: impl BufRead,
    model: impl FnOnce(&mut dyn BufRead) -> io::Result<T>,
) -> io::Result<T> {
    let mut entries = Vec::with_capacity(3);
    let mut offset = 0;
    for (name, xml) in [("[Content_Types].xml", CONTENT_TYPES_XML), ("_rels/.rels", RELS_XML)] {
        member(&mut input, &mut entries, &mut offset, name, |r| {
            expect(r, xml.as_bytes(), name)
        })?;
    }
    let result = member(&mut input, &mut entries, &mut offset, "3D/3dmodel.model", model)?;
    let mut size = 0;
    for entry in entries {
        let mut central = [0; 46];
        input.read_exact(&mut central)?;
        if &central[..4] != b"PK\x01\x02"
            || central[6..32] != entry.local[4..]
            || central[32..38] != [0; 6]
            || dword(&central, 42) as u64 != entry.offset
        {
            return Err(invalid(format!("invalid ZIP directory entry for {}", entry.name)));
        }
        expect(&mut input, entry.name.as_bytes(), "central directory name")?;
        size += (central.len() + entry.name.len()) as u32;
    }
    let mut end = [0; 22];
    input.read_exact(&mut end)?;
    if &end[..4] != b"PK\x05\x06"
        || end[4..8] != [0; 4]
        || word(&end, 8) != 3
        || word(&end, 10) != 3
        || dword(&end, 12) != size
        || dword(&end, 16) as u64 != offset
        || word(&end, 20) != 0
        || !input.fill_buf()?.is_empty()
    {
        return Err(invalid("invalid ZIP end record or trailing bytes"));
    }
    Ok(result)
}
