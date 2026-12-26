//! OpenEXR scanline ZIP. The predictor works on two consecutive byte
//! streams (even positions, then odd positions). There is one zlib
//! stream per block. The block is stored verbatim if ZIP would grow it.
use super::{invalid, Layout};
use flate2::{Compression, Decompress, FlushDecompress, Status};
use rayon::prelude::*;
use std::io::{self, Seek, SeekFrom, Write};

pub(super) const LINES: usize = 16;

/// Bound in-flight raw, predictor and compressed buffers, independent of
/// frame height. A very wide image or a single-thread build works one block
/// at a time. The codec's internal zlib state is separate.
pub(super) fn batch_size(block_bytes: usize, blocks: usize) -> usize {
    let memory_cap = (48usize << 20) / block_bytes / 3;
    let useful = if block_bytes < 8192 { 1 } else { 8 };
    blocks
        .min(useful)
        .min(rayon::current_num_threads())
        .min(memory_cap)
        .max(1)
}

fn encode(bytes: &[u8], scratch: &mut Vec<u8>) -> io::Result<Vec<u8>> {
    use flate2::write::ZlibEncoder;
    scratch.resize(bytes.len(), 0);
    let (even, odd) = scratch.split_at_mut(bytes.len() / 2);
    for (i, pair) in bytes.chunks_exact(2).enumerate() {
        even[i] = pair[0];
        odd[i] = pair[1];
    }
    let mut prev = scratch[0];
    for v in &mut scratch[1..] {
        let next = *v;
        *v = next.wrapping_sub(prev).wrapping_add(128);
        prev = next;
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(scratch)?;
    encoder.finish()
}

pub(super) fn decode(block: &mut [u8], stored: usize, scratch: &mut Vec<u8>) -> io::Result<()> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "LightMix EXR: invalid ZIP block");
    let size = block.len();
    // One extra byte allows the decoder to consume the checksum and
    // distinguishes an oversized expansion without growing the buffer.
    if scratch.len() < size + 1 {
        scratch.try_reserve_exact(size + 1 - scratch.len()).map_err(|_| bad())?;
        scratch.resize(size + 1, 0);
    }
    let mut inflater = Decompress::new(true);
    let status = inflater
        .decompress(&block[..stored], &mut scratch[..=size], FlushDecompress::Finish)
        .map_err(|_| bad())?;
    if status != Status::StreamEnd || inflater.total_in() != stored as u64 || inflater.total_out() != size as u64 {
        return Err(bad());
    }
    let mut prev = scratch[0];
    for x in &mut scratch[1..size] {
        prev = prev.wrapping_add(*x).wrapping_sub(128);
        *x = prev;
    }
    let (even, odd) = scratch[..size].split_at(size / 2);
    for (i, pair) in block.chunks_exact_mut(2).enumerate() {
        pair[0] = even[i];
        pair[1] = odd[i];
    }
    Ok(())
}

pub(super) fn write(layout: &Layout<'_>, mut out: impl Write + Seek) -> io::Result<()> {
    let rows = layout.height.min(LINES);
    let size = layout
        .row_size
        .checked_mul(rows)
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| invalid("EXR ZIP block too large"))?;
    let blocks = layout.height.div_ceil(LINES);
    let mut offsets = vec![0u8; blocks * 8];
    let table = layout.header.len() as u64;
    if out.stream_position()? != 0 {
        return Err(invalid("EXR output must start at offset zero"));
    }
    out.write_all(&layout.header)?;
    out.write_all(&offsets)?;
    let mut pos = table + offsets.len() as u64;
    let batch = batch_size(size, blocks);
    let pack = |i: usize| -> io::Result<Vec<u8>> {
        let y = i * LINES;
        let mut pixels = Vec::with_capacity(size);
        for r in y..(y + LINES).min(layout.height) {
            layout.append_row(r, &mut pixels);
        }
        let packed = encode(&pixels, &mut Vec::with_capacity(size))?;
        Ok(if packed.len() < pixels.len() { packed } else { pixels })
    };
    let mut emit = |i: usize, body: &[u8]| -> io::Result<()> {
        offsets[i * 8..i * 8 + 8].copy_from_slice(&pos.to_le_bytes());
        out.write_all(&((i * LINES) as u32).to_le_bytes())?;
        out.write_all(&(body.len() as u32).to_le_bytes())?;
        out.write_all(body)?;
        pos += 8 + body.len() as u64;
        Ok(())
    };
    for start in (0..blocks).step_by(batch) {
        let end = (start + batch).min(blocks);
        if end == start + 1 {
            emit(start, &pack(start)?)?;
        } else {
            let packed: Vec<_> = (start..end).into_par_iter().map(pack).collect();
            for (k, body) in packed.into_iter().enumerate() {
                emit(start + k, &body?)?;
            }
        }
    }
    // Backfill the variable-size block positions without retaining all
    // compressed data in memory or moving the final stream position.
    out.seek(SeekFrom::Start(table))?;
    out.write_all(&offsets)?;
    out.seek(SeekFrom::Start(pos))?;
    out.flush()
}
